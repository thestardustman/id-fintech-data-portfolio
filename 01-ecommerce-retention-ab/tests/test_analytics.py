"""Automated unit and pipeline verification tests for 01-ecommerce-retention-ab."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.ab_testing import (
    analyze_experiment,
    check_srm,
    compute_promo_roi,
    run_gmv_ttest,
    run_retention_test,
    run_segment_breakdown,
)
from src.etl import run_pipeline
from src.metrics import (
    format_idr,
    get_cohort_matrix,
    get_executive_kpis,
    get_funnel_data,
    get_rfm_summary,
)


@pytest.fixture(scope="module")
def warehouse_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a fresh isolated DuckDB warehouse for deterministic test execution."""
    db_file = tmp_path_factory.mktemp("duckdb_warehouse") / "test_analytics.duckdb"
    run_pipeline(db_file)
    return db_file


def test_etl_schema_and_data_hygiene(warehouse_db: Path) -> None:
    """Verify all SQL tables/views exist, >100k clean paid rows, and zero duplicates/nulls."""
    with duckdb.connect(str(warehouse_db), read_only=True) as con:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        expected = {
            "raw_users",
            "raw_orders",
            "raw_funnel_events",
            "raw_ab_assignments",
            "clean_orders",
            "clean_funnel_events",
            "data_quality_audit",
            "cohort_retention_monthly",
            "cohort_kpi_summary",
            "rfm_user_segments",
            "rfm_segment_summary",
            "funnel_conversion_summary",
        }
        assert expected.issubset(tables)

        clean_cnt = con.execute("SELECT COUNT(*) FROM clean_orders").fetchone()[0]
        distinct_ids = con.execute("SELECT COUNT(DISTINCT order_id) FROM clean_orders").fetchone()[0]
        bad_rows = con.execute(
            """
            SELECT COUNT(*) FROM clean_orders
            WHERE user_id IS NULL OR gross_amount_idr <= 0 OR order_status != 'paid'
            """
        ).fetchone()[0]
        audit = con.execute("SELECT * FROM data_quality_audit").fetchone()

    assert clean_cnt > 100_000
    assert clean_cnt == distinct_ids
    assert bad_rows == 0
    assert audit[1] > 0  # duplicate_rows_removed > 0
    assert audit[2] > 0  # invalid_or_unpaid_removed > 0


def test_cohort_retention_bounds_and_right_censoring(warehouse_db: Path) -> None:
    """Verify retention bounds [0, 1], M0 = 1.0, and incomplete Jan 2026 exclusion."""
    cohort_df = get_cohort_matrix(warehouse_db)
    assert not cohort_df.empty
    assert ((cohort_df["retention_rate"] >= 0.0) & (cohort_df["retention_rate"] <= 1.0)).all()

    m0 = cohort_df[cohort_df["months_since_cohort"] == 0]
    assert np.allclose(m0["retention_rate"], 1.0)

    # Jan 2026 ends on 2026-01-15 (incomplete month) -> must be flagged non-complete
    jan_2026 = cohort_df[pd.to_datetime(cohort_df["activity_month"]) == pd.Timestamp("2026-01-01")]
    assert not jan_2026.empty
    assert (jan_2026["is_complete_month"] == False).all()  # noqa: E712
    assert (jan_2026["is_mature_cell"] == False).all()  # noqa: E712

    # Headline 30d retention KPI must strictly match mature M1 weighted ratio
    kpis = get_executive_kpis(warehouse_db)
    mature_m1 = cohort_df[(cohort_df["months_since_cohort"] == 1) & (cohort_df["is_mature_cell"])]
    expected_m1 = mature_m1["retained_users"].sum() / mature_m1["cohort_size"].sum() * 100.0
    assert kpis["retention_30d_pct"] == pytest.approx(expected_m1, rel=1e-4)
    assert 15.0 < kpis["retention_30d_pct"] < 55.0


def test_rfm_completeness_and_deterministic_ties(warehouse_db: Path) -> None:
    """Verify 100% MECE segment coverage, valid NTILE(4) bounds, and deterministic tie-breaking."""
    with duckdb.connect(str(warehouse_db), read_only=True) as con:
        rfm = con.execute("SELECT * FROM rfm_user_segments").fetchdf()
        clean_users = con.execute("SELECT COUNT(DISTINCT user_id) FROM clean_orders").fetchone()[0]

    assert len(rfm) == clean_users
    assert rfm["rfm_segment"].isna().sum() == 0
    valid_segments = {"Champions", "Loyal", "At-Risk High-Value", "Potential Loyalists", "Hibernating"}
    assert set(rfm["rfm_segment"].unique()).issubset(valid_segments)

    for col in ["r_score", "f_score", "m_score"]:
        assert set(rfm[col].unique()) == {1, 2, 3, 4}

    summary = get_rfm_summary(warehouse_db)
    assert summary["user_count"].sum() == clean_users
    assert summary["user_share_pct"].sum() == pytest.approx(100.0, abs=0.1)


def test_funnel_monotonicity_and_zero_division_safety(warehouse_db: Path) -> None:
    """Verify View >= Cart >= Checkout >= Paid and zero-division safety on empty slices."""
    funnel = get_funnel_data(warehouse_db).sort_values("step_order")
    assert len(funnel) == 4
    sessions = funnel["sessions"].tolist()
    assert sessions[0] >= sessions[1] >= sessions[2] >= sessions[3] > 0
    assert ((funnel["step_conversion_rate"] >= 0.0) & (funnel["step_conversion_rate"] <= 1.0)).all()
    assert ((funnel["cumulative_conversion_rate"] >= 0.0) & (funnel["cumulative_conversion_rate"] <= 1.0)).all()

    # Empty filter slice must return 0.0 rates without ZeroDivisionError
    empty_funnel = get_funnel_data(warehouse_db, city_tiers=[])
    assert len(empty_funnel) == 4
    assert (empty_funnel["sessions"] == 0).all()
    assert (empty_funnel["step_conversion_rate"] == 0.0).all()

    empty_kpis = get_executive_kpis(warehouse_db, start_month=date(2029, 1, 1), end_month=date(2029, 2, 1))
    assert empty_kpis["total_gmv_idr"] == 0
    assert empty_kpis["retention_30d_pct"] == 0.0


def test_srm_detection_pass_and_fail() -> None:
    """Verify SRM passes on 50/50 split and flags skewed 52/48 split at N=20,000."""
    balanced = check_srm(10_012, 9_988, expected_ratio=0.5, alpha=0.001)
    assert balanced["srm_detected"] is False
    assert balanced["p_value"] > 0.05

    skewed = check_srm(10_400, 9_600, expected_ratio=0.5, alpha=0.001)
    assert skewed["srm_detected"] is True
    assert skewed["p_value"] < 0.001


def test_chi_square_retention_accuracy() -> None:
    """Verify Chi-Square / Z-test accuracy on known lifted vs. identical synthetic arms."""
    ctrl = np.array([1] * 280 + [0] * 720)
    treat_lift = np.array([1] * 360 + [0] * 640)
    res_sig = run_retention_test(ctrl, treat_lift, alpha=0.05)
    assert res_sig["absolute_lift"] == pytest.approx(0.08, abs=1e-6)
    assert res_sig["p_value"] < 0.001
    assert res_sig["significant"] is True

    treat_null = np.array([1] * 282 + [0] * 718)
    res_null = run_retention_test(ctrl, treat_null, alpha=0.05)
    assert res_null["p_value"] > 0.05
    assert res_null["significant"] is False


def test_welch_ttest_idr_accuracy() -> None:
    """Verify Welch's t-test accurately detects mean IDR revenue shift with unequal variance."""
    rng = np.random.default_rng(123)
    ctrl_gmv = rng.normal(loc=200_000, scale=40_000, size=2_000)
    treat_gmv = rng.normal(loc=235_000, scale=65_000, size=2_000)

    res = run_gmv_ttest(ctrl_gmv, treat_gmv, alpha=0.05)
    assert res["diff_idr"] == pytest.approx(float(treat_gmv.mean() - ctrl_gmv.mean()), rel=1e-6)
    assert res["ci_low_idr"] < res["diff_idr"] < res["ci_high_idr"]
    assert res["p_value"] < 0.001
    assert res["significant"] is True


def test_rupiah_roi_and_decision_transitions() -> None:
    """Verify exact IDR ROI math, break-even metrics, and SHIP / HOLD / KILL transitions."""
    ship_res = compute_promo_roi(
        n_treatment=10_000,
        n_redeemed=3_000,
        incremental_gmv_per_user_idr=60_000.0,
        incremental_retained_users=600.0,
        avg_margin_per_retained_user_idr=80_000.0,
        voucher_value_idr=20_000.0,
        take_rate=0.15,
        srm_detected=False,
        retention_p_value=0.0001,
        retention_lift=0.06,
        sample_size_adequate=True,
    )
    # Inc GMV = 600M; Margin @15% = 90M; Cost = 3000 * 20k = 60M; Net Profit = +30M; ROI = +50%
    assert ship_res["total_incremental_gmv_idr"] == pytest.approx(600_000_000.0)
    assert ship_res["incremental_gross_margin_idr"] == pytest.approx(90_000_000.0)
    assert ship_res["total_cashback_cost_idr"] == pytest.approx(60_000_000.0)
    assert ship_res["net_incremental_profit_idr"] == pytest.approx(30_000_000.0)
    assert ship_res["promo_roi_pct"] == pytest.approx(50.0)
    assert ship_res["break_even_take_rate_pct"] == pytest.approx(10.0)
    assert ship_res["break_even_voucher_idr"] == pytest.approx(30_000.0)
    assert ship_res["verdict"] == "SHIP"

    # Raising voucher to Rp 35k flips unit economics negative -> HOLD
    hold_res = compute_promo_roi(
        n_treatment=10_000,
        n_redeemed=3_000,
        incremental_gmv_per_user_idr=60_000.0,
        incremental_retained_users=600.0,
        avg_margin_per_retained_user_idr=80_000.0,
        voucher_value_idr=35_000.0,
        take_rate=0.15,
        srm_detected=False,
        retention_p_value=0.0001,
        retention_lift=0.06,
        sample_size_adequate=True,
    )
    assert hold_res["net_incremental_profit_idr"] < 0
    assert hold_res["verdict"] == "HOLD"

    # SRM violation hard-blocksSHIP -> KILL
    kill_res = compute_promo_roi(
        n_treatment=10_000,
        n_redeemed=3_000,
        incremental_gmv_per_user_idr=60_000.0,
        incremental_retained_users=600.0,
        avg_margin_per_retained_user_idr=80_000.0,
        voucher_value_idr=20_000.0,
        take_rate=0.15,
        srm_detected=True,
        retention_p_value=0.0001,
        retention_lift=0.06,
        sample_size_adequate=True,
    )
    assert kill_res["verdict"] == "KILL"


def test_bonferroni_multiple_testing_and_warehouse_experiment(warehouse_db: Path) -> None:
    """Verify Bonferroni alpha = alpha / k and end-to-end warehouse A/B verdict."""
    with duckdb.connect(str(warehouse_db), read_only=True) as con:
        ab_df = con.execute("SELECT * FROM raw_ab_assignments").fetchdf()

    seg_df = run_segment_breakdown(ab_df, segment_col="city_tier", alpha=0.05)
    assert len(seg_df) == 3
    assert np.allclose(seg_df["bonferroni_alpha"], 0.05 / 3.0)

    exp = analyze_experiment(ab_df, voucher_value_idr=20_000.0, take_rate=0.15)
    assert exp["srm"]["srm_detected"] is False
    assert exp["retention"]["significant"] is True
    assert exp["roi"]["verdict"] == "SHIP"


def test_idr_formatting_helpers() -> None:
    """Verify exact and compact Indonesian Rupiah formatting."""
    assert format_idr(225_000) == "Rp 225.000"
    assert format_idr(-15_250) == "-Rp 15.250"
    assert format_idr(1_450_000_000, compact=True) == "Rp 1,45 M"
    assert format_idr(-42_300_000, compact=True) == "-Rp 42,30 Jt"
    assert format_idr(None) == "Rp 0"
