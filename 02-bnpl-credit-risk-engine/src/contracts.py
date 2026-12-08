"""Pydantic v2 data contracts for raw ingestion and feature-mart boundaries."""

from __future__ import annotations

from datetime import date
from typing import Dict, Iterable, List, Literal, Type

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError, SchemaErrors
from pydantic import BaseModel, ConfigDict, Field, ValidationError

CITY_TIERS = ("Jabodetabek", "Tier-1 Metro", "Tier-2 & Regional")
INCOME_BRACKETS = ("< Rp 4,5 Jt", "Rp 4,5-8 Jt", "Rp 8-15 Jt", "> Rp 15 Jt")
EMPLOYMENT_TYPES = (
    "Salaried Private",
    "Civil Servant / BUMN",
    "SME / Merchant",
    "Gig / Informal",
)
LOAN_PURPOSES = (
    "Electronics & Gadgets",
    "Household & Groceries",
    "Fashion & Lifestyle",
    "Education & Health",
    "Working Capital Micro",
)
BORROWER_SEGMENTS = ("New Borrower", "Repeat Borrower")
SPLIT_COHORTS = ("TRAIN_CV", "OOT_TEST")


class ContractValidationError(ValueError):
    """Raised when a DataFrame violates a data contract boundary."""


class RawBorrowerContract(BaseModel):
    model_config = ConfigDict(extra="ignore")

    borrower_id: str = Field(pattern=r"^BRW-\d{6}$")
    city_tier: Literal["Jabodetabek", "Tier-1 Metro", "Tier-2 & Regional"]
    income_bracket: Literal["< Rp 4,5 Jt", "Rp 4,5-8 Jt", "Rp 8-15 Jt", "> Rp 15 Jt"]
    employment_type: Literal[
        "Salaried Private",
        "Civil Servant / BUMN",
        "SME / Merchant",
        "Gig / Informal",
    ]
    monthly_income_idr: float = Field(gt=0.0, le=200_000_000.0)
    ecommerce_tenure_months: int = Field(ge=0, le=180)
    monthly_gmv_idr: float = Field(ge=0.0, le=500_000_000.0)
    slik_kol_status: int = Field(ge=1, le=5)
    active_fintech_loans: int = Field(ge=0, le=15)
    bureau_inquiries_90d: int = Field(ge=0, le=30)
    age_years: int = Field(ge=21, le=65)


class RawApplicationContract(BaseModel):
    model_config = ConfigDict(extra="ignore")

    application_id: str = Field(min_length=4)
    borrower_id: str = Field(pattern=r"^BRW-\d{6}$")
    application_date: date
    outcome_known_date: date
    principal_idr: float = Field(gt=0.0, le=50_000_000.0)
    tenor_months: Literal[3, 6, 9, 12]
    loan_purpose: Literal[
        "Electronics & Gadgets",
        "Household & Groceries",
        "Fashion & Lifestyle",
        "Education & Health",
        "Working Capital Micro",
    ]
    dti_ratio: float = Field(ge=0.0, le=1.0)
    bnpl_utilization: float = Field(ge=0.0, le=1.0)
    payday_repayment_alignment: float = Field(ge=0.0, le=1.0)
    default_90dpd: Literal[0, 1]
    dpd_max_observed: int = Field(ge=0, le=180)


class FeatureMartContract(BaseModel):
    model_config = ConfigDict(extra="ignore")

    application_id: str = Field(min_length=4)
    borrower_id: str = Field(pattern=r"^BRW-\d{6}$")
    application_date: date
    outcome_known_date: date
    origination_month: date
    split_cohort: Literal["TRAIN_CV", "OOT_TEST"]
    principal_idr: float = Field(gt=0.0, le=50_000_000.0)
    tenor_months: Literal[3, 6, 9, 12]
    loan_purpose: Literal[
        "Electronics & Gadgets",
        "Household & Groceries",
        "Fashion & Lifestyle",
        "Education & Health",
        "Working Capital Micro",
    ]
    dti_ratio: float = Field(ge=0.0, le=1.0)
    bnpl_utilization: float = Field(ge=0.0, le=1.0)
    payday_repayment_alignment: float = Field(ge=0.0, le=1.0)
    city_tier: Literal["Jabodetabek", "Tier-1 Metro", "Tier-2 & Regional"]
    income_bracket: Literal["< Rp 4,5 Jt", "Rp 4,5-8 Jt", "Rp 8-15 Jt", "> Rp 15 Jt"]
    employment_type: Literal[
        "Salaried Private",
        "Civil Servant / BUMN",
        "SME / Merchant",
        "Gig / Informal",
    ]
    monthly_income_idr: float = Field(gt=0.0, le=200_000_000.0)
    age_years: int = Field(ge=21, le=65)
    ecommerce_tenure_months: int = Field(ge=0, le=180)
    monthly_gmv_idr: float = Field(ge=0.0)
    slik_kol_status: int = Field(ge=1, le=5)
    active_fintech_loans: int = Field(ge=0, le=15)
    bureau_inquiries_90d: int = Field(ge=0, le=30)
    prior_loan_count: int = Field(ge=0)
    prior_matured_loan_count: int = Field(ge=0)
    prior_default_count: int = Field(ge=0)
    prior_default_rate: float = Field(ge=0.0, le=1.0)
    prior_avg_principal_idr: float = Field(ge=0.0)
    prior_total_principal_idr: float = Field(ge=0.0)
    days_since_last_application: int = Field(ge=-1)
    prior_max_dpd: int = Field(ge=0, le=180)
    is_payday_window: Literal[0, 1]
    new_vs_repeat_borrower: Literal["New Borrower", "Repeat Borrower"]
    monthly_installment_est_idr: float = Field(gt=0.0)
    installment_to_income_ratio: float = Field(gt=0.0)
    principal_to_gmv_ratio: float = Field(gt=0.0)
    default_90dpd: Literal[0, 1]
    dpd_max_observed: int = Field(ge=0, le=180)


def _check_required_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    if df.empty:
        raise ContractValidationError(f"{name}: DataFrame is empty.")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ContractValidationError(f"{name}: missing required columns {missing}.")


def _validate_sample_with_pydantic(
    df: pd.DataFrame,
    model_cls: Type[BaseModel],
    name: str,
    sample_size: int = 100,
) -> None:
    sample_df = df.head(sample_size)
    records = sample_df.to_dict(orient="records")
    for idx, rec in enumerate(records):
        try:
            model_cls.model_validate(rec)
        except ValidationError as exc:
            raise ContractValidationError(f"{name}: Pydantic error at row {idx}: {exc}") from exc


def _collect_failures(checks: Dict[str, pd.Series]) -> List[str]:
    errors: List[str] = []
    for label, ok_mask in checks.items():
        bad_count = int((~ok_mask.fillna(False)).sum())
        if bad_count > 0:
            errors.append(f"{label} ({bad_count} violating rows)")
    return errors


BORROWER_PANDERA_SCHEMA = pa.DataFrameSchema(
    {
        "borrower_id": pa.Column(str, pa.Check.str_matches(r"^BRW-\d{6}$"), unique=True, coerce=True),
        "city_tier": pa.Column(str, pa.Check.isin(CITY_TIERS), coerce=True),
        "income_bracket": pa.Column(str, pa.Check.isin(INCOME_BRACKETS), coerce=True),
        "employment_type": pa.Column(str, pa.Check.isin(EMPLOYMENT_TYPES), coerce=True),
        "monthly_income_idr": pa.Column(float, pa.Check.in_range(0.01, 200_000_000.0), coerce=True),
        "monthly_gmv_idr": pa.Column(float, pa.Check.ge(0.0), coerce=True),
        "slik_kol_status": pa.Column(int, pa.Check.in_range(1, 5), coerce=True),
        "active_fintech_loans": pa.Column(int, pa.Check.in_range(0, 15), coerce=True),
        "bureau_inquiries_90d": pa.Column(int, pa.Check.in_range(0, 30), coerce=True),
        "age_years": pa.Column(int, pa.Check.in_range(21, 65), coerce=True),
    },
    strict=False,
)

APPLICATION_PANDERA_SCHEMA = pa.DataFrameSchema(
    {
        "application_id": pa.Column(str, pa.Check.str_length(min_value=4), unique=True, coerce=True),
        "borrower_id": pa.Column(str, pa.Check.str_matches(r"^BRW-\d{6}$"), coerce=True),
        "principal_idr": pa.Column(float, pa.Check.in_range(0.01, 50_000_000.0), coerce=True),
        "tenor_months": pa.Column(int, pa.Check.isin([3, 6, 9, 12]), coerce=True),
        "loan_purpose": pa.Column(str, pa.Check.isin(LOAN_PURPOSES), coerce=True),
        "dti_ratio": pa.Column(float, pa.Check.in_range(0.0, 1.0), coerce=True),
        "bnpl_utilization": pa.Column(float, pa.Check.in_range(0.0, 1.0), coerce=True),
        "payday_repayment_alignment": pa.Column(float, pa.Check.in_range(0.0, 1.0), coerce=True),
        "default_90dpd": pa.Column(int, pa.Check.isin([0, 1]), coerce=True),
        "dpd_max_observed": pa.Column(int, pa.Check.in_range(0, 180), coerce=True),
    },
    strict=False,
)

MART_PANDERA_SCHEMA = pa.DataFrameSchema(
    {
        "application_id": pa.Column(str, pa.Check.str_length(min_value=4), unique=True, coerce=True),
        "borrower_id": pa.Column(str, pa.Check.str_matches(r"^BRW-\d{6}$"), coerce=True),
        "split_cohort": pa.Column(str, pa.Check.isin(SPLIT_COHORTS), coerce=True),
        "new_vs_repeat_borrower": pa.Column(str, pa.Check.isin(BORROWER_SEGMENTS), coerce=True),
        "principal_idr": pa.Column(float, pa.Check.in_range(0.01, 50_000_000.0), coerce=True),
        "dti_ratio": pa.Column(float, pa.Check.in_range(0.0, 1.0), coerce=True),
        "bnpl_utilization": pa.Column(float, pa.Check.in_range(0.0, 1.0), coerce=True),
        "prior_loan_count": pa.Column(int, pa.Check.ge(0), coerce=True),
        "prior_matured_loan_count": pa.Column(int, pa.Check.ge(0), coerce=True),
        "prior_default_count": pa.Column(int, pa.Check.ge(0), coerce=True),
        "prior_default_rate": pa.Column(float, pa.Check.in_range(0.0, 1.0), coerce=True),
        "is_payday_window": pa.Column(int, pa.Check.isin([0, 1]), coerce=True),
        "default_90dpd": pa.Column(int, pa.Check.isin([0, 1]), coerce=True),
    },
    strict=False,
)


def _run_pandera(df: pd.DataFrame, schema: pa.DataFrameSchema, name: str) -> None:
    try:
        schema.validate(df, lazy=True)
    except (SchemaError, SchemaErrors) as exc:
        raise ContractValidationError(f"{name} Pandera schema failed: {exc}") from exc


def validate_clean_borrowers(df: pd.DataFrame) -> pd.DataFrame:
    """Validate stg_borrowers against RawBorrowerContract."""
    required = list(RawBorrowerContract.model_fields.keys())
    _check_required_columns(df, required, "stg_borrowers")

    checks = {
        "borrower_id pattern": df["borrower_id"].astype(str).str.match(r"^BRW-\d{6}$"),
        "borrower_id unique": ~df["borrower_id"].duplicated(keep=False),
        "city_tier enum": df["city_tier"].isin(CITY_TIERS),
        "income_bracket enum": df["income_bracket"].isin(INCOME_BRACKETS),
        "employment_type enum": df["employment_type"].isin(EMPLOYMENT_TYPES),
        "monthly_income_idr in (0, 200M]": (df["monthly_income_idr"] > 0) & (df["monthly_income_idr"] <= 200_000_000),
        "monthly_gmv_idr >= 0": df["monthly_gmv_idr"] >= 0,
        "slik_kol_status in [1, 5]": df["slik_kol_status"].between(1, 5),
        "active_fintech_loans in [0, 15]": df["active_fintech_loans"].between(0, 15),
        "bureau_inquiries_90d in [0, 30]": df["bureau_inquiries_90d"].between(0, 30),
        "age_years in [21, 65]": df["age_years"].between(21, 65),
    }
    errors = _collect_failures(checks)
    if errors:
        raise ContractValidationError(f"stg_borrowers contract failed: {'; '.join(errors)}")

    _run_pandera(df, BORROWER_PANDERA_SCHEMA, "stg_borrowers")
    _validate_sample_with_pydantic(df, RawBorrowerContract, "stg_borrowers")
    return df


def validate_clean_applications(df: pd.DataFrame) -> pd.DataFrame:
    """Validate stg_applications against RawApplicationContract."""
    required = list(RawApplicationContract.model_fields.keys())
    _check_required_columns(df, required, "stg_applications")

    checks = {
        "application_id non-null & unique": df["application_id"].notna() & ~df["application_id"].duplicated(keep=False),
        "borrower_id pattern": df["borrower_id"].astype(str).str.match(r"^BRW-\d{6}$"),
        "application_date non-null": df["application_date"].notna(),
        "outcome_known_date non-null": df["outcome_known_date"].notna(),
        "principal_idr in (0, 50M]": (df["principal_idr"] > 0) & (df["principal_idr"] <= 50_000_000),
        "tenor_months in {3,6,9,12}": df["tenor_months"].isin([3, 6, 9, 12]),
        "loan_purpose enum": df["loan_purpose"].isin(LOAN_PURPOSES),
        "dti_ratio in [0, 1]": df["dti_ratio"].between(0.0, 1.0),
        "bnpl_utilization in [0, 1]": df["bnpl_utilization"].between(0.0, 1.0),
        "payday_repayment_alignment in [0, 1]": df["payday_repayment_alignment"].between(0.0, 1.0),
        "default_90dpd in {0, 1}": df["default_90dpd"].isin([0, 1]),
        "dpd_max_observed in [0, 180]": df["dpd_max_observed"].between(0, 180),
    }
    errors = _collect_failures(checks)
    if errors:
        raise ContractValidationError(f"stg_applications contract failed: {'; '.join(errors)}")

    _run_pandera(df, APPLICATION_PANDERA_SCHEMA, "stg_applications")
    _validate_sample_with_pydantic(df, RawApplicationContract, "stg_applications")
    return df


def validate_feature_mart(df: pd.DataFrame) -> pd.DataFrame:
    """Validate mart_credit_applications against FeatureMartContract."""
    required = list(FeatureMartContract.model_fields.keys())
    _check_required_columns(df, required, "mart_credit_applications")

    null_counts = df[required].isna().sum()
    null_cols = [col for col, cnt in null_counts.items() if cnt > 0]
    if null_cols:
        raise ContractValidationError(f"mart_credit_applications contract failed: nulls in {null_cols}")

    checks = {
        "application_id unique": ~df["application_id"].duplicated(keep=False),
        "split_cohort enum": df["split_cohort"].isin(SPLIT_COHORTS),
        "city_tier enum": df["city_tier"].isin(CITY_TIERS),
        "income_bracket enum": df["income_bracket"].isin(INCOME_BRACKETS),
        "employment_type enum": df["employment_type"].isin(EMPLOYMENT_TYPES),
        "loan_purpose enum": df["loan_purpose"].isin(LOAN_PURPOSES),
        "new_vs_repeat_borrower enum": df["new_vs_repeat_borrower"].isin(BORROWER_SEGMENTS),
        "principal_idr in (0, 50M]": (df["principal_idr"] > 0) & (df["principal_idr"] <= 50_000_000),
        "monthly_income_idr > 0": df["monthly_income_idr"] > 0,
        "monthly_gmv_idr >= 0": df["monthly_gmv_idr"] >= 0,
        "dti_ratio in [0, 1]": df["dti_ratio"].between(0.0, 1.0),
        "bnpl_utilization in [0, 1]": df["bnpl_utilization"].between(0.0, 1.0),
        "prior_loan_count >= 0": df["prior_loan_count"] >= 0,
        "prior_matured_loan_count <= prior_loan_count": df["prior_matured_loan_count"] <= df["prior_loan_count"],
        "prior_default_count <= prior_matured_loan_count": df["prior_default_count"] <= df["prior_matured_loan_count"],
        "prior_default_rate in [0, 1]": df["prior_default_rate"].between(0.0, 1.0),
        "prior_avg_principal_idr >= 0": df["prior_avg_principal_idr"] >= 0,
        "is_payday_window in {0, 1}": df["is_payday_window"].isin([0, 1]),
        "default_90dpd in {0, 1}": df["default_90dpd"].isin([0, 1]),
        "finite numeric features": pd.Series(
            np.isfinite(df["installment_to_income_ratio"].to_numpy(dtype=float))
            & np.isfinite(df["principal_to_gmv_ratio"].to_numpy(dtype=float)),
            index=df.index,
        ),
    }
    errors = _collect_failures(checks)
    if errors:
        raise ContractValidationError(f"mart_credit_applications contract failed: {'; '.join(errors)}")

    _run_pandera(df, MART_PANDERA_SCHEMA, "mart_credit_applications")
    _validate_sample_with_pydantic(df, FeatureMartContract, "mart_credit_applications")
    return df
