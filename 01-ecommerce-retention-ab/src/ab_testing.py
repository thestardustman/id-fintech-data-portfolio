"""Statistical A/B testing engine (SRM, Chi-Square, Welch's T-Test, Bonferroni & IDR ROI)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats


def check_srm(
    n_control: int,
    n_treatment: int,
    expected_ratio: float = 0.5,
    alpha: float = 0.001,
) -> Dict[str, Any]:
    """Run Chi-Square goodness-of-fit test for Sample Ratio Mismatch (SRM)."""
    total = int(n_control) + int(n_treatment)
    if total <= 0:
        return {
            "n_control": 0,
            "n_treatment": 0,
            "expected_ratio": expected_ratio,
            "observed_ratio": 0.0,
            "chi2_stat": 0.0,
            "p_value": 1.0,
            "srm_detected": True,
        }

    expected = np.array([total * (1.0 - expected_ratio), total * expected_ratio], dtype=float)
    observed = np.array([float(n_control), float(n_treatment)], dtype=float)
    chi2_stat, p_value = stats.chisquare(f_obs=observed, f_exp=expected)

    return {
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "expected_ratio": float(expected_ratio),
        "observed_ratio": float(n_treatment / total),
        "chi2_stat": float(chi2_stat),
        "p_value": float(p_value),
        "srm_detected": bool(p_value < alpha),
    }


def required_sample_size_per_arm(
    baseline_rate: float,
    mde_abs: float = 0.02,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Compute pre-registered per-arm sample size to guard against underpowered peeking."""
    p1 = float(np.clip(baseline_rate, 1e-4, 1.0 - 1e-4))
    p2 = float(np.clip(p1 + mde_abs, 1e-4, 1.0 - 1e-4))
    p_bar = 0.5 * (p1 + p2)

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    numerator = (
        z_alpha * np.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * np.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    denom = max((p2 - p1) ** 2, 1e-12)
    return int(np.ceil(numerator / denom))


def run_retention_test(
    control_retained: np.ndarray | pd.Series,
    treatment_retained: np.ndarray | pd.Series,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Evaluate 30-day retention lift via Chi-Square contingency and two-proportion Z-test."""
    ctrl = np.asarray(control_retained, dtype=int)
    treat = np.asarray(treatment_retained, dtype=int)

    n_c, n_t = len(ctrl), len(treat)
    if n_c == 0 or n_t == 0:
        return {
            "n_control": n_c,
            "n_treatment": n_t,
            "control_rate": 0.0,
            "treatment_rate": 0.0,
            "absolute_lift": 0.0,
            "relative_lift_pct": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "z_stat": 0.0,
            "chi2_stat": 0.0,
            "p_value": 1.0,
            "power": 0.0,
            "significant": False,
        }

    k_c = int(ctrl.sum())
    k_t = int(treat.sum())
    p_c = k_c / n_c
    p_t = k_t / n_t
    diff = p_t - p_c

    contingency = np.array([[k_c, n_c - k_c], [k_t, n_t - k_t]], dtype=float)
    # Guard against degenerate all-0 or all-1 columns
    if contingency.sum(axis=0).min() == 0:
        chi2_stat, p_val = 0.0, 1.0
    else:
        chi2_stat, p_val, _, _ = stats.chi2_contingency(contingency, correction=False)

    p_pool = (k_c + k_t) / (n_c + n_t)
    se_pool = float(np.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n_c + 1.0 / n_t), 1e-12)))
    z_stat = diff / se_pool

    se_unpooled = float(np.sqrt(max(p_c * (1.0 - p_c) / n_c + p_t * (1.0 - p_t) / n_t, 1e-12)))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_low = diff - z_crit * se_unpooled
    ci_high = diff + z_crit * se_unpooled

    # Achieved statistical power for observed effect size
    z_alt = abs(diff) / se_unpooled
    achieved_power = float(
        stats.norm.sf(z_crit - z_alt) + stats.norm.cdf(-z_crit - z_alt)
    )

    rel_lift_pct = (diff / p_c * 100.0) if p_c > 0 else 0.0
    return {
        "n_control": n_c,
        "n_treatment": n_t,
        "control_retained": k_c,
        "treatment_retained": k_t,
        "control_rate": float(p_c),
        "treatment_rate": float(p_t),
        "absolute_lift": float(diff),
        "relative_lift_pct": float(rel_lift_pct),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "z_stat": float(z_stat),
        "chi2_stat": float(chi2_stat),
        "p_value": float(p_val),
        "power": float(np.clip(achieved_power, 0.0, 1.0)),
        "significant": bool(p_val < alpha),
    }


def run_gmv_ttest(
    control_values: np.ndarray | pd.Series,
    treatment_values: np.ndarray | pd.Series,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Run Welch's two-sample t-test and compute 95% CI on IDR revenue difference."""
    ctrl = np.asarray(control_values, dtype=float)
    treat = np.asarray(treatment_values, dtype=float)

    n_c, n_t = len(ctrl), len(treat)
    if n_c < 2 or n_t < 2:
        return {
            "n_control": n_c,
            "n_treatment": n_t,
            "control_mean_idr": float(ctrl.mean()) if n_c > 0 else 0.0,
            "treatment_mean_idr": float(treat.mean()) if n_t > 0 else 0.0,
            "diff_idr": 0.0,
            "relative_lift_pct": 0.0,
            "ci_low_idr": 0.0,
            "ci_high_idr": 0.0,
            "t_stat": 0.0,
            "p_value": 1.0,
            "significant": False,
        }

    mean_c = float(np.mean(ctrl))
    mean_t = float(np.mean(treat))
    diff = mean_t - mean_c

    var_c = float(np.var(ctrl, ddof=1))
    var_t = float(np.var(treat, ddof=1))
    se = float(np.sqrt(max(var_c / n_c + var_t / n_t, 1e-12)))

    t_stat, p_val = stats.ttest_ind(treat, ctrl, equal_var=False)
    if np.isnan(t_stat) or np.isnan(p_val):
        t_stat, p_val = 0.0, 1.0

    # Welch-Satterthwaite degrees of freedom for exact CI
    num = (var_c / n_c + var_t / n_t) ** 2
    den = ((var_c / n_c) ** 2 / max(n_c - 1, 1)) + ((var_t / n_t) ** 2 / max(n_t - 1, 1))
    df_welch = num / den if den > 0 else max(n_c + n_t - 2, 1)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_welch))

    rel_lift_pct = (diff / mean_c * 100.0) if mean_c > 0 else 0.0
    return {
        "n_control": n_c,
        "n_treatment": n_t,
        "control_mean_idr": mean_c,
        "treatment_mean_idr": mean_t,
        "diff_idr": float(diff),
        "relative_lift_pct": float(rel_lift_pct),
        "ci_low_idr": float(diff - t_crit * se),
        "ci_high_idr": float(diff + t_crit * se),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "significant": bool(p_val < alpha),
    }


def compute_promo_roi(
    n_treatment: int,
    n_redeemed: int,
    incremental_gmv_per_user_idr: float,
    incremental_retained_users: float,
    avg_margin_per_retained_user_idr: float,
    voucher_value_idr: float = 20_000.0,
    take_rate: float = 0.15,
    ltv_multiplier: float = 1.0,
    upfront_grant_mode: bool = False,
    srm_detected: bool = False,
    retention_p_value: float = 1.0,
    retention_lift: float = 0.0,
    sample_size_adequate: bool = True,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compute Rupiah promo unit economics and emit SHIP / HOLD / KILL executive verdict."""
    total_incremental_gmv_idr = float(n_treatment) * float(incremental_gmv_per_user_idr) * float(ltv_multiplier)
    incremental_gross_margin_idr = total_incremental_gmv_idr * float(take_rate)
    retained_margin_proxy_idr = (
        float(incremental_retained_users)
        * float(avg_margin_per_retained_user_idr)
        * float(ltv_multiplier)
    )

    subsidized_units = int(n_treatment) if upfront_grant_mode else int(n_redeemed)
    total_cashback_cost_idr = float(subsidized_units) * float(voucher_value_idr)
    net_incremental_profit_idr = incremental_gross_margin_idr - total_cashback_cost_idr
    promo_roi_pct = (
        (net_incremental_profit_idr / total_cashback_cost_idr) * 100.0
        if total_cashback_cost_idr > 0
        else 0.0
    )

    break_even_take_rate_pct = (
        (total_cashback_cost_idr / total_incremental_gmv_idr) * 100.0
        if total_incremental_gmv_idr > 0
        else float("inf")
    )
    break_even_voucher_idr = (
        incremental_gross_margin_idr / subsidized_units
        if subsidized_units > 0
        else 0.0
    )

    if srm_detected:
        verdict = "KILL"
        verdict_reason = "Sample Ratio Mismatch (SRM) detected (p < 0.001). Randomization compromised; do not ship."
    elif retention_lift <= 0 or retention_p_value >= alpha:
        verdict = "KILL"
        verdict_reason = (
            f"No statistically significant positive retention lift (p={retention_p_value:.4f} >= {alpha})."
        )
    elif not sample_size_adequate:
        verdict = "HOLD"
        verdict_reason = "Positive signal, but experiment is underpowered (< pre-registered N per arm). Keep running."
    elif net_incremental_profit_idr <= 0:
        verdict = "HOLD"
        verdict_reason = (
            "Statistically significant retention lift, but cashback subsidy exceeds gross margin. "
            "Raise min-spend threshold or lower voucher amount."
        )
    else:
        verdict = "SHIP"
        verdict_reason = (
            "SRM-clean, powered, statistically significant retention & GMV lift with positive Net Rupiah Profit."
        )

    return {
        "total_incremental_gmv_idr": float(total_incremental_gmv_idr),
        "incremental_gross_margin_idr": float(incremental_gross_margin_idr),
        "retained_margin_proxy_idr": float(retained_margin_proxy_idr),
        "subsidized_units": subsidized_units,
        "total_cashback_cost_idr": float(total_cashback_cost_idr),
        "net_incremental_profit_idr": float(net_incremental_profit_idr),
        "promo_roi_pct": float(promo_roi_pct),
        "break_even_take_rate_pct": float(break_even_take_rate_pct),
        "break_even_voucher_idr": float(break_even_voucher_idr),
        "verdict": verdict,
        "verdict_reason": verdict_reason,
    }


def run_segment_breakdown(
    ab_df: pd.DataFrame,
    segment_col: str = "city_tier",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Evaluate retention lift across segments with Bonferroni multiple-testing adjustment."""
    if ab_df.empty or segment_col not in ab_df.columns:
        return pd.DataFrame()

    segments = sorted(ab_df[segment_col].dropna().unique().tolist())
    k_tests = max(len(segments), 1)
    bonferroni_alpha = alpha / k_tests

    rows: List[Dict[str, Any]] = []
    for seg in segments:
        sub = ab_df[ab_df[segment_col] == seg]
        ctrl = sub[sub["variant"] == "control"]
        treat = sub[sub["variant"] != "control"]

        ret = run_retention_test(ctrl["retained_30d"], treat["retained_30d"], alpha=bonferroni_alpha)
        gmv = run_gmv_ttest(ctrl["gmv_30d_idr"], treat["gmv_30d_idr"], alpha=bonferroni_alpha)
        rows.append({
            segment_col: seg,
            "n_control": ret["n_control"],
            "n_treatment": ret["n_treatment"],
            "control_ret_pct": round(ret["control_rate"] * 100.0, 2),
            "treatment_ret_pct": round(ret["treatment_rate"] * 100.0, 2),
            "lift_pp": round(ret["absolute_lift"] * 100.0, 2),
            "raw_p_value": ret["p_value"],
            "bonferroni_alpha": bonferroni_alpha,
            "bonferroni_significant": bool(ret["p_value"] < bonferroni_alpha),
            "inc_gmv_per_user_idr": round(gmv["diff_idr"], 0),
        })

    return pd.DataFrame(rows)


def analyze_experiment(
    ab_df: pd.DataFrame,
    voucher_value_idr: float = 20_000.0,
    take_rate: float = 0.15,
    ltv_multiplier: float = 1.0,
    upfront_grant_mode: bool = False,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Full end-to-end A/B experiment audit: SRM, power, retention, ITT GMV, ROI & segments."""
    ctrl = ab_df[ab_df["variant"] == "control"]
    treat = ab_df[ab_df["variant"] != "control"]

    srm = check_srm(len(ctrl), len(treat), expected_ratio=0.5, alpha=0.001)
    retention = run_retention_test(ctrl["retained_30d"], treat["retained_30d"], alpha=alpha)

    # Primary monetization metric: Intent-to-Treat GMV per assigned user (no selection bias)
    gmv_itt = run_gmv_ttest(ctrl["gmv_30d_idr"], treat["gmv_30d_idr"], alpha=alpha)
    # Secondary diagnostic: AOV / 30d spend conditional on retaining/paying
    ctrl_payers = ctrl[ctrl["gmv_30d_idr"] > 0]["gmv_30d_idr"]
    treat_payers = treat[treat["gmv_30d_idr"] > 0]["gmv_30d_idr"]
    gmv_conditional = run_gmv_ttest(ctrl_payers, treat_payers, alpha=alpha)

    req_n = required_sample_size_per_arm(retention["control_rate"], mde_abs=0.02, alpha=alpha, power=0.80)
    sample_adequate = min(len(ctrl), len(treat)) >= req_n

    n_redeemed = int(treat["voucher_redeemed"].sum()) if "voucher_redeemed" in treat.columns else 0
    incremental_retained_users = retention["absolute_lift"] * len(treat)
    avg_margin_retained = float(treat_payers.mean() * take_rate) if len(treat_payers) > 0 else 0.0

    roi = compute_promo_roi(
        n_treatment=len(treat),
        n_redeemed=n_redeemed,
        incremental_gmv_per_user_idr=gmv_itt["diff_idr"],
        incremental_retained_users=incremental_retained_users,
        avg_margin_per_retained_user_idr=avg_margin_retained,
        voucher_value_idr=voucher_value_idr,
        take_rate=take_rate,
        ltv_multiplier=ltv_multiplier,
        upfront_grant_mode=upfront_grant_mode,
        srm_detected=srm["srm_detected"],
        retention_p_value=retention["p_value"],
        retention_lift=retention["absolute_lift"],
        sample_size_adequate=sample_adequate,
        alpha=alpha,
    )

    segments = run_segment_breakdown(ab_df, segment_col="city_tier", alpha=alpha)
    experiment_days = int(ab_df["experiment_days"].max()) if "experiment_days" in ab_df.columns and not ab_df.empty else 30

    return {
        "srm": srm,
        "retention": retention,
        "gmv_itt": gmv_itt,
        "gmv_conditional": gmv_conditional,
        "required_n_per_arm": req_n,
        "sample_size_adequate": sample_adequate,
        "experiment_days": experiment_days,
        "n_redeemed": n_redeemed,
        "redemption_rate_pct": (n_redeemed / len(treat) * 100.0) if len(treat) > 0 else 0.0,
        "roi": roi,
        "segments": segments,
    }
