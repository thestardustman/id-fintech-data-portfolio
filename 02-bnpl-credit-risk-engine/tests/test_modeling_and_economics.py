"""Automated model, calibration, SHAP, and Hypothesis property-based invariant tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from hypothesis import given, settings, strategies as st
import joblib
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.economics import (
    classify_applicant,
    compute_threshold_profit,
    find_optimal_threshold,
    sweep_profit_curve,
)
from src.modeling import compute_ece, evaluate_predictions, score_single_applicant
from src.pipeline import DEFAULT_ARTIFACTS_PATH, DEFAULT_SUMMARY_PATH


def test_model_artifacts_and_evaluation_metrics() -> None:
    artifacts = joblib.load(DEFAULT_ARTIFACTS_PATH)
    summary = json.loads(DEFAULT_SUMMARY_PATH.read_text(encoding="utf-8"))

    metrics = summary["model_metrics"]
    lr_oot = metrics["Logistic Regression (Scorecard)"]["oot_test"]
    xgb_uncal_oot = metrics["XGBoost (Uncalibrated)"]["oot_test"]
    cal_key = [k for k in metrics if "Calibrated" in k][0]
    xgb_cal_oot = metrics[cal_key]["oot_test"]

    assert lr_oot["roc_auc"] > 0.72
    assert xgb_cal_oot["roc_auc"] > 0.75
    assert xgb_cal_oot["roc_auc"] > lr_oot["roc_auc"]
    assert xgb_cal_oot["pr_auc"] > lr_oot["pr_auc"]

    # Post-hoc calibration must improve Brier Score and keep 10-bin ECE and NLL tightly bounded
    assert xgb_cal_oot["brier_score"] <= xgb_uncal_oot["brier_score"] + 1e-6
    assert xgb_cal_oot["ece"] < 0.015
    assert xgb_cal_oot["ece"] <= xgb_uncal_oot["ece"] + 0.002
    assert xgb_cal_oot["nll"] <= xgb_uncal_oot["nll"] + 0.003
    assert xgb_cal_oot["nll"] < lr_oot["nll"]

    # Slice audit covers all 3 mandatory dimensions
    slice_df = artifacts["slice_audit_df"]
    assert set(slice_df["slice_dimension"].unique()) == {
        "city_tier",
        "income_bracket",
        "new_vs_repeat_borrower",
    }

    # Optimal Rupiah threshold beats naive 0.50
    econ = summary["optimal_economics"]
    assert econ["incremental_profit_vs_naive_idr"] > 0.0

    # Single-applicant scoring & OJK SHAP reason codes
    sample_applicant = {
        "principal_idr": 5_000_000.0,
        "tenor_months": 6,
        "monthly_income_idr": 9_000_000.0,
        "age_years": 31,
        "ecommerce_tenure_months": 24,
        "monthly_gmv_idr": 1_500_000.0,
        "slik_kol_status": 1,
        "active_fintech_loans": 1,
        "bureau_inquiries_90d": 1,
        "dti_ratio": 0.25,
        "bnpl_utilization": 0.30,
        "payday_repayment_alignment": 0.85,
        "prior_loan_count": 1,
        "prior_matured_loan_count": 1,
        "prior_default_count": 0,
        "prior_default_rate": 0.0,
        "prior_avg_principal_idr": 3_500_000.0,
        "days_since_last_application": 120,
        "prior_max_dpd": 0,
        "is_payday_window": 1,
        "installment_to_income_ratio": 0.11,
        "principal_to_gmv_ratio": 3.33,
        "city_tier": "Jabodetabek",
        "income_bracket": "Rp 8-15 Jt",
        "employment_type": "Salaried Private",
        "loan_purpose": "Electronics & Gadgets",
        "new_vs_repeat_borrower": "Repeat Borrower",
    }
    pd_score, reasons = score_single_applicant(sample_applicant, artifacts)
    assert 0.0 <= pd_score <= 1.0
    assert len(reasons) == 6
    verdict, _ = classify_applicant(pd_score, econ["optimal_threshold"])
    assert verdict in {"APPROVE", "MANUAL REVIEW", "REJECT"}


@given(
    probs=st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False), min_size=10, max_size=80),
    labels=st.lists(st.integers(min_value=0, max_value=1), min_size=10, max_size=80),
)
@settings(max_examples=40, deadline=None)
def test_hypothesis_calibration_metrics_bounded(probs: list[float], labels: list[int]) -> None:
    n = min(len(probs), len(labels))
    p_arr = np.asarray(probs[:n], dtype=float)
    y_arr = np.asarray(labels[:n], dtype=int)

    ece, rel_df = compute_ece(y_arr, p_arr, n_bins=10)
    metrics = evaluate_predictions(y_arr, p_arr)

    assert 0.0 <= ece <= 1.0
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert np.isfinite(metrics["nll"])
    assert int(rel_df["count"].sum()) == n


@given(
    n=st.integers(min_value=10, max_value=60),
    seed=st.integers(min_value=1, max_value=10_000),
    threshold=st.floats(min_value=0.05, max_value=0.80, allow_nan=False),
    lgd_low=st.floats(min_value=0.10, max_value=0.50, allow_nan=False),
    lgd_delta=st.floats(min_value=0.0, max_value=0.45, allow_nan=False),
    yield_low=st.floats(min_value=0.02, max_value=0.20, allow_nan=False),
    yield_delta=st.floats(min_value=0.0, max_value=0.20, allow_nan=False),
)
@settings(max_examples=50, deadline=None)
def test_hypothesis_monotonic_lgd_and_yield_invariants(
    n: int,
    seed: int,
    threshold: float,
    lgd_low: float,
    lgd_delta: float,
    yield_low: float,
    yield_delta: float,
) -> None:
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 2, size=n)
    y_prob = rng.uniform(0.01, 0.99, size=n)
    principals = rng.uniform(1_000_000.0, 15_000_000.0, size=n)

    lgd_high = lgd_low + lgd_delta
    yield_high = yield_low + yield_delta

    res_lgd_low = compute_threshold_profit(y_true, y_prob, principals, threshold, net_yield=yield_low, lgd=lgd_low)
    res_lgd_high = compute_threshold_profit(y_true, y_prob, principals, threshold, net_yield=yield_low, lgd=lgd_high)
    assert res_lgd_high["expected_net_profit_idr"] <= res_lgd_low["expected_net_profit_idr"] + 1e-6

    res_yield_high = compute_threshold_profit(y_true, y_prob, principals, threshold, net_yield=yield_high, lgd=lgd_low)
    assert res_yield_high["expected_net_profit_idr"] >= res_lgd_low["expected_net_profit_idr"] - 1e-6

    # Zero-approval invariant
    zero_cutoff = float(np.min(y_prob)) - 1e-6
    res_zero = compute_threshold_profit(y_true, y_prob, principals, zero_cutoff, net_yield=yield_low, lgd=lgd_low)
    assert res_zero["approved_count"] == 0
    assert res_zero["expected_net_profit_idr"] == 0.0
