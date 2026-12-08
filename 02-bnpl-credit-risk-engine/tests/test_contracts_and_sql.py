"""Tests for Pydantic/Pandera contracts, DuckDB staging audit, and point-in-time zero-leakage SQL."""

from __future__ import annotations

from pathlib import Path
import sys

import duckdb
import pandas as pd
import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.contracts import (
    ContractValidationError,
    validate_clean_applications,
    validate_clean_borrowers,
    validate_feature_mart,
)
from src.pipeline import DEFAULT_DB_PATH, SQL_DIR


def _sample_clean_borrower_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "borrower_id": "BRW-000001",
                "city_tier": "Jabodetabek",
                "income_bracket": "Rp 8-15 Jt",
                "employment_type": "Salaried Private",
                "monthly_income_idr": 10_500_000.0,
                "ecommerce_tenure_months": 24,
                "monthly_gmv_idr": 1_800_000.0,
                "slik_kol_status": 1,
                "active_fintech_loans": 1,
                "bureau_inquiries_90d": 1,
                "age_years": 30,
            }
        ]
    )


def _sample_clean_application_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "application_id": "APP-0000001",
                "borrower_id": "BRW-000001",
                "application_date": "2024-08-01",
                "outcome_known_date": "2024-11-29",
                "principal_idr": 5_000_000.0,
                "tenor_months": 6,
                "loan_purpose": "Electronics & Gadgets",
                "dti_ratio": 0.28,
                "bnpl_utilization": 0.35,
                "payday_repayment_alignment": 0.85,
                "default_90dpd": 0,
                "dpd_max_observed": 0,
            }
        ]
    )


def test_contracts_reject_invalid_idr_ratios_and_enums() -> None:
    bad_borrower = _sample_clean_borrower_df()
    bad_borrower.loc[0, "city_tier"] = "Unknown City"
    with pytest.raises(ContractValidationError):
        validate_clean_borrowers(bad_borrower)

    null_borrower = _sample_clean_borrower_df()
    null_borrower.loc[0, "borrower_id"] = None
    with pytest.raises(ContractValidationError):
        validate_clean_borrowers(null_borrower)

    bad_idr_app = _sample_clean_application_df()
    bad_idr_app.loc[0, "principal_idr"] = -250_000.0
    with pytest.raises(ContractValidationError):
        validate_clean_applications(bad_idr_app)

    bad_dti_app = _sample_clean_application_df()
    bad_dti_app.loc[0, "dti_ratio"] = 1.25
    with pytest.raises(ContractValidationError):
        validate_clean_applications(bad_dti_app)


def test_mart_contract_rejects_inconsistent_prior_counts() -> None:
    con = duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)
    try:
        sample_mart = con.execute("SELECT * FROM mart_credit_applications LIMIT 10").fetchdf()
    finally:
        con.close()

    validate_feature_mart(sample_mart)

    broken = sample_mart.copy()
    broken.loc[0, "prior_matured_loan_count"] = 0
    broken.loc[0, "prior_default_count"] = 2
    with pytest.raises(ContractValidationError):
        validate_feature_mart(broken)


def test_data_quality_audit_and_volume() -> None:
    con = duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)
    try:
        audit = con.execute("SELECT * FROM data_quality_audit").fetchdf().iloc[0]
        mart_stats = con.execute(
            """
            SELECT
                COUNT(*) AS n_apps,
                COUNT(DISTINCT borrower_id) AS n_borrowers,
                AVG(CAST(default_90dpd AS DOUBLE)) AS default_rate
            FROM mart_credit_applications
            """
        ).fetchdf().iloc[0]
    finally:
        con.close()

    assert int(audit["raw_application_rows"]) > int(audit["clean_applications_retained"])
    assert int(audit["clean_applications_retained"]) >= 45_000
    assert int(audit["duplicates_removed"]) > 0
    assert int(audit["invalid_idr_removed"]) > 0
    assert int(audit["invalid_keys_or_dates_removed"]) > 0
    assert int(audit["invalid_ratios_removed"]) > 0
    bucket_sum = (
        int(audit["duplicates_removed"])
        + int(audit["invalid_keys_or_dates_removed"])
        + int(audit["invalid_idr_removed"])
        + int(audit["invalid_ratios_removed"])
        + int(audit["clean_applications_retained"])
    )
    assert bucket_sum == int(audit["raw_application_rows"])

    assert int(mart_stats["n_apps"]) == int(audit["clean_applications_retained"])
    assert int(mart_stats["n_borrowers"]) >= 25_000
    assert 0.11 <= float(mart_stats["default_rate"]) <= 0.15


def test_point_in_time_sql_zero_leakage(tmp_path: Path) -> None:
    """Mutating or adding future defaults must not alter earlier loan feature vectors."""
    db_file = tmp_path / "pit_leakage_test.duckdb"
    borrowers = _sample_clean_borrower_df()

    apps_baseline = pd.DataFrame(
        [
            {
                "application_id": "APP-T1",
                "borrower_id": "BRW-000001",
                "application_date": "2024-08-01",
                "outcome_known_date": "2024-11-29",
                "ingested_at": "2024-08-01T10:00:00",
                "principal_idr": 3_000_000.0,
                "tenor_months": 3,
                "loan_purpose": "Household & Groceries",
                "dti_ratio": 0.20,
                "bnpl_utilization": 0.25,
                "payday_repayment_alignment": 0.90,
                "default_90dpd": 1,
                "dpd_max_observed": 105,
            },
            {
                "application_id": "APP-T2",
                "borrower_id": "BRW-000001",
                "application_date": "2024-10-15",
                "outcome_known_date": "2025-02-12",
                "ingested_at": "2024-10-15T10:00:00",
                "principal_idr": 4_500_000.0,
                "tenor_months": 6,
                "loan_purpose": "Electronics & Gadgets",
                "dti_ratio": 0.30,
                "bnpl_utilization": 0.40,
                "payday_repayment_alignment": 0.80,
                "default_90dpd": 0,
                "dpd_max_observed": 10,
            },
            {
                "application_id": "APP-T3",
                "borrower_id": "BRW-000001",
                "application_date": "2025-03-01",
                "outcome_known_date": "2025-06-29",
                "ingested_at": "2025-03-01T10:00:00",
                "principal_idr": 6_000_000.0,
                "tenor_months": 6,
                "loan_purpose": "Working Capital Micro",
                "dti_ratio": 0.35,
                "bnpl_utilization": 0.50,
                "payday_repayment_alignment": 0.70,
                "default_90dpd": 0,
                "dpd_max_observed": 0,
            },
        ]
    )

    sql_01 = (SQL_DIR / "01_staging_cleaning.sql").read_text(encoding="utf-8")
    sql_02 = (SQL_DIR / "02_intermediate_features.sql").read_text(encoding="utf-8")

    con = duckdb.connect(str(db_file))
    try:
        con.register("rb", borrowers)
        con.register("ra", apps_baseline)
        con.execute("CREATE OR REPLACE TABLE raw_borrowers AS SELECT * FROM rb")
        con.execute("CREATE OR REPLACE TABLE raw_applications AS SELECT * FROM ra")
        con.execute(sql_01)
        con.execute(sql_02)
        before_df = (
            con.execute("SELECT * FROM int_borrower_point_in_time_features ORDER BY application_id")
            .fetchdf()
            .set_index("application_id")
        )

        # Verify APP-T2 sees APP-T1 as prior application, but NOT its unmatured default (known 2024-11-29 > 2024-10-15)
        assert int(before_df.loc["APP-T2", "prior_loan_count"]) == 1
        assert int(before_df.loc["APP-T2", "prior_matured_loan_count"]) == 0
        assert int(before_df.loc["APP-T2", "prior_default_count"]) == 0

        # Verify APP-T3 sees both prior loans and APP-T1's matured default
        assert int(before_df.loc["APP-T3", "prior_loan_count"]) == 2
        assert int(before_df.loc["APP-T3", "prior_matured_loan_count"]) == 2
        assert int(before_df.loc["APP-T3", "prior_default_count"]) == 1

        # Mutate APP-T3's future outcome to default and append a 4th future loan
        apps_mutated = apps_baseline.copy()
        apps_mutated.loc[apps_mutated["application_id"] == "APP-T3", "default_90dpd"] = 1
        apps_mutated.loc[apps_mutated["application_id"] == "APP-T3", "dpd_max_observed"] = 140
        apps_mutated = pd.concat(
            [
                apps_mutated,
                pd.DataFrame(
                    [
                        {
                            "application_id": "APP-T4",
                            "borrower_id": "BRW-000001",
                            "application_date": "2025-07-15",
                            "outcome_known_date": "2025-11-12",
                            "ingested_at": "2025-07-15T10:00:00",
                            "principal_idr": 8_000_000.0,
                            "tenor_months": 12,
                            "loan_purpose": "Working Capital Micro",
                            "dti_ratio": 0.50,
                            "bnpl_utilization": 0.80,
                            "payday_repayment_alignment": 0.40,
                            "default_90dpd": 1,
                            "dpd_max_observed": 135,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

        con.register("ra_mut", apps_mutated)
        con.execute("CREATE OR REPLACE TABLE raw_applications AS SELECT * FROM ra_mut")
        con.execute(sql_01)
        con.execute(sql_02)
        after_df = (
            con.execute("SELECT * FROM int_borrower_point_in_time_features ORDER BY application_id")
            .fetchdf()
            .set_index("application_id")
        )

        for app_id in ("APP-T1", "APP-T2", "APP-T3"):
            pd.testing.assert_series_equal(before_df.loc[app_id], after_df.loc[app_id])
    finally:
        con.close()


def test_temporal_split_and_unseen_oot_borrowers() -> None:
    con = duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)
    try:
        df = con.execute(
            "SELECT application_date, split_cohort, borrower_id, new_vs_repeat_borrower FROM mart_credit_applications"
        ).fetchdf()
    finally:
        con.close()

    train_df = df[df["split_cohort"] == "TRAIN_CV"]
    oot_df = df[df["split_cohort"] == "OOT_TEST"]

    assert pd.to_datetime(train_df["application_date"]).max() < pd.to_datetime(oot_df["application_date"]).min()

    train_borrowers = set(train_df["borrower_id"].unique())
    oot_new = oot_df[oot_df["new_vs_repeat_borrower"] == "New Borrower"]
    assert len(oot_new) > 1000
    assert oot_new["borrower_id"].isin(train_borrowers).sum() == 0
