"""Rupiah unit economics, threshold profit curve, and underwriting decision policy."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

DEFAULT_NET_YIELD = 0.14
DEFAULT_LGD = 0.72
DEFAULT_MAX_NPL_CAP = 0.08
DEFAULT_REVIEW_BAND_WIDTH = 0.04


def format_idr(amount: float) -> str:
    """Format a Rupiah amount using Indonesian shorthand (M = Miliar, Jt = Juta)."""
    if amount is None or (isinstance(amount, float) and np.isnan(amount)):
        return "Rp 0"
    sign = "-" if amount < 0 else ""
    val = abs(float(amount))
    if val >= 1_000_000_000:
        return f"{sign}Rp {val / 1_000_000_000:,.2f} M".replace(",", "X").replace(".", ",").replace("X", ".")
    if val >= 1_000_000:
        return f"{sign}Rp {val / 1_000_000:,.2f} Jt".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{sign}Rp {val:,.0f}".replace(",", ".")


def compute_threshold_profit(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    principals: np.ndarray | pd.Series,
    threshold: float,
    net_yield: float = DEFAULT_NET_YIELD,
    lgd: float = DEFAULT_LGD,
) -> Dict[str, float]:
    """Compute portfolio approval volume, NPL, and expected net profit (IDR) at PD cutoff t."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_prob, dtype=float)
    amt_arr = np.asarray(principals, dtype=float)

    n_total = len(y_arr)
    approved_mask = p_arr < float(threshold)
    approved_count = int(np.sum(approved_mask))

    if approved_count == 0 or n_total == 0:
        return {
            "threshold": float(round(threshold, 4)),
            "approved_count": 0,
            "approval_rate": 0.0,
            "approved_principal_idr": 0.0,
            "approved_defaults": 0,
            "approved_npl_rate": 0.0,
            "gross_interest_revenue_idr": 0.0,
            "credit_loss_idr": 0.0,
            "expected_net_profit_idr": 0.0,
            "profit_per_approved_idr": 0.0,
            "risk_adjusted_yield": 0.0,
        }

    y_app = y_arr[approved_mask]
    amt_app = amt_arr[approved_mask]

    approved_principal = float(np.sum(amt_app))
    approved_defaults = int(np.sum(y_app))
    gross_rev = float(np.sum((1.0 - y_app) * amt_app * float(net_yield)))
    credit_loss = float(np.sum(y_app * amt_app * float(lgd)))
    net_profit = gross_rev - credit_loss

    return {
        "threshold": float(round(threshold, 4)),
        "approved_count": approved_count,
        "approval_rate": float(approved_count / n_total),
        "approved_principal_idr": approved_principal,
        "approved_defaults": approved_defaults,
        "approved_npl_rate": float(approved_defaults / approved_count),
        "gross_interest_revenue_idr": gross_rev,
        "credit_loss_idr": credit_loss,
        "expected_net_profit_idr": net_profit,
        "profit_per_approved_idr": float(net_profit / approved_count),
        "risk_adjusted_yield": float(net_profit / approved_principal) if approved_principal > 0 else 0.0,
    }


def sweep_profit_curve(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    principals: np.ndarray | pd.Series,
    net_yield: float = DEFAULT_NET_YIELD,
    lgd: float = DEFAULT_LGD,
    t_min: float = 0.05,
    t_max: float = 0.60,
    step: float = 0.01,
) -> pd.DataFrame:
    """Evaluate Rupiah portfolio economics across PD cutoffs t in [t_min, t_max]."""
    thresholds = np.round(np.arange(t_min, t_max + step * 0.5, step), 4)
    rows = [
        compute_threshold_profit(y_true, y_prob, principals, float(t), net_yield=net_yield, lgd=lgd)
        for t in thresholds
    ]
    return pd.DataFrame(rows)


def find_optimal_threshold(
    curve_df: pd.DataFrame,
    max_npl_cap: float = DEFAULT_MAX_NPL_CAP,
    net_yield: float = DEFAULT_NET_YIELD,
    lgd: float = DEFAULT_LGD,
) -> Dict[str, Any]:
    """Select threshold t* maximizing IDR net profit under the portfolio NPL cap."""
    if curve_df.empty:
        raise ValueError("Profit curve DataFrame cannot be empty.")

    eligible = curve_df[
        (curve_df["approved_count"] > 0) & (curve_df["approved_npl_rate"] <= float(max_npl_cap))
    ]
    cap_satisfied = not eligible.empty
    candidates = eligible if cap_satisfied else curve_df[curve_df["approved_count"] > 0]
    if candidates.empty:
        candidates = curve_df

    best_idx = candidates["expected_net_profit_idr"].idxmax()
    optimal_row = candidates.loc[best_idx].to_dict()

    naive_idx = (curve_df["threshold"] - 0.50).abs().idxmin()
    naive_row = curve_df.loc[naive_idx].to_dict()

    incremental_profit = float(optimal_row["expected_net_profit_idr"]) - float(naive_row["expected_net_profit_idr"])
    npl_reduction_pp = (float(naive_row["approved_npl_rate"]) - float(optimal_row["approved_npl_rate"])) * 100.0
    breakeven_pd = float(net_yield / (net_yield + lgd)) if (net_yield + lgd) > 0 else 0.0

    return {
        "optimal_threshold": float(optimal_row["threshold"]),
        "cap_satisfied": bool(cap_satisfied),
        "max_npl_cap": float(max_npl_cap),
        "optimal_row": optimal_row,
        "naive_50_row": naive_row,
        "incremental_profit_vs_naive_idr": incremental_profit,
        "npl_reduction_pp": npl_reduction_pp,
        "breakeven_pd": breakeven_pd,
    }


def expected_loan_pnl_idr(
    pd_score: float,
    principal_idr: float,
    net_yield: float = DEFAULT_NET_YIELD,
    lgd: float = DEFAULT_LGD,
) -> float:
    """Compute expected Rupiah net contribution for a single loan at predicted PD."""
    pd_clamped = float(np.clip(pd_score, 0.0, 1.0))
    return float(principal_idr) * ((1.0 - pd_clamped) * float(net_yield) - pd_clamped * float(lgd))


def classify_applicant(
    pd_score: float,
    optimal_threshold: float,
    review_band_width: float = DEFAULT_REVIEW_BAND_WIDTH,
) -> Tuple[str, float]:
    """Assign APPROVE / MANUAL REVIEW / REJECT verdict and margin to cutoff."""
    auto_approve_cutoff = max(0.03, float(optimal_threshold) - float(review_band_width))
    if pd_score < auto_approve_cutoff:
        return "APPROVE", float(optimal_threshold - pd_score)
    if pd_score < float(optimal_threshold):
        return "MANUAL REVIEW", float(optimal_threshold - pd_score)
    return "REJECT", float(optimal_threshold - pd_score)
