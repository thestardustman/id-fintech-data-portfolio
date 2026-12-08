"""Static interactive GitHub Pages HTML report and high-DPI PNG figure exporter."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.economics import (
    DEFAULT_LGD,
    DEFAULT_MAX_NPL_CAP,
    DEFAULT_NET_YIELD,
    classify_applicant,
    expected_loan_pnl_idr,
    format_idr,
)
from src.modeling import score_single_applicant

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_DIR.parent
DEFAULT_HTML_REPORT_PATH = REPO_ROOT / "docs" / "02-bnpl-credit-risk-engine" / "index.html"
DEFAULT_ASSETS_DIR = PROJECT_DIR / "assets"

# Swiss editorial / technical paper palette
BG_PAPER = "#F0EFEA"
SURFACE = "#FAF9F6"
RULE = "#D4D1C8"
RULE_DARK = "#C4C0B6"
GRID = "#E6E3DC"
INK = "#1A1B1E"
MUTED = "#52525B"
STONE = "#8B8880"
PINE = "#2D5A4C"
OXIDE = "#9E3A33"
OCHRE = "#9A6B2F"
STEEL = "#3B5B78"

VERDICT_DISPLAY = {
    "APPROVE": "Approve",
    "MANUAL REVIEW": "Manual Review",
    "REJECT": "Reject",
}

SAMPLE_APPLICANTS: Dict[str, Dict[str, Any]] = {
    "prime": {
        "title": "Prime Jabodetabek Salaried",
        "city_tier": "Jabodetabek",
        "income_bracket": "Rp 8-15 Jt",
        "monthly_income_idr": 12_000_000.0,
        "employment_type": "Salaried Private",
        "loan_purpose": "Electronics & Gadgets",
        "principal_idr": 4_500_000.0,
        "tenor_months": 6,
        "dti_ratio": 0.22,
        "bnpl_utilization": 0.25,
        "slik_kol_status": 1,
        "active_fintech_loans": 1,
        "bureau_inquiries_90d": 1,
        "payday_repayment_alignment": 0.90,
        "prior_loan_count": 2,
        "prior_matured_loan_count": 2,
        "prior_default_count": 0,
        "ecommerce_tenure_months": 36,
        "monthly_gmv_idr": 2_200_000.0,
        "age_years": 32,
    },
    "borderline": {
        "title": "Borderline SME Repeat",
        "city_tier": "Tier-1 Metro",
        "income_bracket": "Rp 4,5-8 Jt",
        "monthly_income_idr": 6_200_000.0,
        "employment_type": "SME / Merchant",
        "loan_purpose": "Working Capital Micro",
        "principal_idr": 6_500_000.0,
        "tenor_months": 9,
        "dti_ratio": 0.41,
        "bnpl_utilization": 0.60,
        "slik_kol_status": 1,
        "active_fintech_loans": 2,
        "bureau_inquiries_90d": 2,
        "payday_repayment_alignment": 0.62,
        "prior_loan_count": 1,
        "prior_matured_loan_count": 1,
        "prior_default_count": 0,
        "ecommerce_tenure_months": 16,
        "monthly_gmv_idr": 1_100_000.0,
        "age_years": 29,
    },
    "high-risk": {
        "title": "High-Risk Stacked BNPL",
        "city_tier": "Tier-2 & Regional",
        "income_bracket": "< Rp 4,5 Jt",
        "monthly_income_idr": 3_600_000.0,
        "employment_type": "Gig / Informal",
        "loan_purpose": "Electronics & Gadgets",
        "principal_idr": 8_500_000.0,
        "tenor_months": 12,
        "dti_ratio": 0.58,
        "bnpl_utilization": 0.86,
        "slik_kol_status": 3,
        "active_fintech_loans": 5,
        "bureau_inquiries_90d": 6,
        "payday_repayment_alignment": 0.30,
        "prior_loan_count": 2,
        "prior_matured_loan_count": 2,
        "prior_default_count": 1,
        "ecommerce_tenure_months": 5,
        "monthly_gmv_idr": 450_000.0,
        "age_years": 25,
    },
}


def build_applicant_feature_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Derive model-ready features from raw applicant inputs without post-origination leakage."""
    principal = float(raw["principal_idr"])
    tenor = int(raw["tenor_months"])
    income = max(float(raw["monthly_income_idr"]), 1.0)
    gmv = float(raw["monthly_gmv_idr"])
    payday_align = float(raw["payday_repayment_alignment"])

    prior_loans = max(0, int(raw.get("prior_loan_count", 0)))
    prior_matured = min(prior_loans, max(0, int(raw.get("prior_matured_loan_count", prior_loans))))
    prior_defaults = min(prior_matured, max(0, int(raw.get("prior_default_count", 0))))
    prior_def_rate = (prior_defaults / prior_matured) if prior_matured > 0 else 0.0

    inst_est = (principal * (1.0 + 0.025 * tenor)) / max(tenor, 1)
    prior_avg_principal = float(
        raw.get("prior_avg_principal_idr", principal * 0.85 if prior_loans > 0 else 0.0)
    )
    days_since_last = int(raw.get("days_since_last_application", 90 if prior_loans > 0 else -1))
    prior_max_dpd = int(
        raw.get("prior_max_dpd", 110 if prior_defaults > 0 else (12 if prior_matured > 0 else 0))
    )
    is_payday = int(raw.get("is_payday_window", 1 if payday_align >= 0.70 else 0))

    return {
        "principal_idr": principal,
        "tenor_months": tenor,
        "monthly_income_idr": income,
        "age_years": int(raw["age_years"]),
        "ecommerce_tenure_months": int(raw["ecommerce_tenure_months"]),
        "monthly_gmv_idr": gmv,
        "slik_kol_status": int(raw["slik_kol_status"]),
        "active_fintech_loans": int(raw["active_fintech_loans"]),
        "bureau_inquiries_90d": int(raw["bureau_inquiries_90d"]),
        "dti_ratio": float(raw["dti_ratio"]),
        "bnpl_utilization": float(raw["bnpl_utilization"]),
        "payday_repayment_alignment": payday_align,
        "prior_loan_count": prior_loans,
        "prior_matured_loan_count": prior_matured,
        "prior_default_count": prior_defaults,
        "prior_default_rate": float(prior_def_rate),
        "prior_avg_principal_idr": prior_avg_principal,
        "days_since_last_application": days_since_last,
        "prior_max_dpd": prior_max_dpd,
        "is_payday_window": is_payday,
        "installment_to_income_ratio": float(inst_est / income),
        "principal_to_gmv_ratio": float(principal / max(gmv, 250_000.0)),
        "city_tier": str(raw["city_tier"]),
        "income_bracket": str(raw["income_bracket"]),
        "employment_type": str(raw["employment_type"]),
        "loan_purpose": str(raw["loan_purpose"]),
        "new_vs_repeat_borrower": "Repeat Borrower" if prior_loans > 0 else "New Borrower",
    }


def score_sample_dossiers(
    artifacts: Dict[str, Any],
    summary: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Score the three canonical underwriting dossiers (Approve, Manual Review, Reject)."""
    cutoff = float(summary["optimal_economics"]["optimal_threshold"])
    dossiers: List[Dict[str, Any]] = []
    for key in ("prime", "borderline", "high-risk"):
        raw = SAMPLE_APPLICANTS[key]
        features = build_applicant_feature_dict(raw)
        pd_score, reasons = score_single_applicant(features, artifacts)
        verdict, margin = classify_applicant(pd_score, cutoff)
        pnl_idr = expected_loan_pnl_idr(
            pd_score,
            features["principal_idr"],
            net_yield=DEFAULT_NET_YIELD,
            lgd=DEFAULT_LGD,
        )
        dossiers.append(
            {
                "key": key,
                "title": raw["title"],
                "features": features,
                "pd_score": pd_score,
                "verdict": verdict,
                "margin_to_cutoff": margin,
                "expected_pnl_idr": pnl_idr,
                "cutoff": cutoff,
                "reasons": reasons,
            }
        )
    return dossiers


def _style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(color=INK, family="'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif", size=12),
        height=height,
        margin=dict(l=54, r=28, t=46, b=46),
        legend=dict(
            bgcolor="rgba(250, 249, 246, 0.94)",
            bordercolor=RULE,
            borderwidth=1,
            font=dict(color=INK, size=11),
        ),
    )
    fig.update_xaxes(
        gridcolor=GRID,
        zerolinecolor=RULE_DARK,
        tickfont=dict(color=MUTED, family="'IBM Plex Mono', monospace", size=11),
        title_font=dict(color=INK, family="'IBM Plex Sans', sans-serif"),
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=GRID,
        zerolinecolor=RULE_DARK,
        tickfont=dict(color=MUTED, family="'IBM Plex Mono', monospace", size=11),
        title_font=dict(color=INK, family="'IBM Plex Sans', sans-serif"),
        automargin=True,
    )
    return fig


def _build_plotly_divs(
    artifacts: Dict[str, Any],
    summary: Dict[str, Any],
    vintage_df: pd.DataFrame,
    dossiers: List[Dict[str, Any]],
) -> Dict[str, str]:
    curve_df = artifacts["profit_curve_df"]
    econ = summary["optimal_economics"]
    opt_t = float(econ["optimal_threshold"])
    opt_profit_m = float(econ["optimal_row"]["expected_net_profit_idr"]) / 1e9
    max_npl_pct = float(econ["max_npl_cap"]) * 100.0

    # 1. Profit curve (first chart embeds Plotly CDN)
    fig_profit = go.Figure()
    fig_profit.add_trace(
        go.Scatter(
            x=curve_df["threshold"],
            y=curve_df["expected_net_profit_idr"] / 1e9,
            mode="lines",
            name="Expected Net Profit (Rp M)",
            line=dict(color=INK, width=2.8),
            hovertemplate="PD Cutoff: %{x:.2f}<br>Net Profit: Rp %{y:.2f} M<extra></extra>",
        )
    )
    fig_profit.add_hline(y=0.0, line_dash="dot", line_color=STONE)
    fig_profit.add_vline(
        x=opt_t,
        line_dash="dash",
        line_color=PINE,
        annotation_text=f"Opt t*={opt_t:.2f}",
        annotation_position="top left",
        annotation_font=dict(color=PINE, size=11, family="'IBM Plex Mono', monospace"),
    )
    fig_profit.add_vline(
        x=0.50,
        line_dash="dash",
        line_color=OXIDE,
        annotation_text="Naive 0.50",
        annotation_position="top right",
        annotation_font=dict(color=OXIDE, size=11, family="'IBM Plex Mono', monospace"),
    )
    fig_profit.add_trace(
        go.Scatter(
            x=[opt_t],
            y=[opt_profit_m],
            mode="markers",
            name=f"Policy Optimum (t*={opt_t:.2f})",
            marker=dict(color=PINE, size=9, line=dict(color=SURFACE, width=2)),
        )
    )
    fig_profit.update_layout(
        title="Expected Net Portfolio Profit (Rp Miliar) vs. PD Cutoff",
        xaxis_title="PD Approval Cutoff (Approve if PD < t)",
        yaxis_title="Expected Net Profit (Rp Miliar)",
    )
    _style_plotly(fig_profit, height=370)

    # 2. Approval & NPL Tradeoff
    fig_tradeoff = make_subplots(specs=[[{"secondary_y": True}]])
    fig_tradeoff.add_trace(
        go.Scatter(
            x=curve_df["threshold"],
            y=curve_df["approval_rate"] * 100.0,
            name="Approval Rate (%)",
            line=dict(color=STEEL, width=2.4),
            hovertemplate="Cutoff %{x:.2f}<br>Approval: %{y:.1f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_tradeoff.add_trace(
        go.Scatter(
            x=curve_df["threshold"],
            y=curve_df["approved_npl_rate"] * 100.0,
            name="Approved 90+ DPD (%)",
            line=dict(color=OXIDE, width=2.4),
            hovertemplate="Cutoff %{x:.2f}<br>Approved NPL: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_tradeoff.add_hline(y=max_npl_pct, line_dash="dot", line_color=OCHRE, secondary_y=True)
    fig_tradeoff.add_annotation(
        x=0.14,
        y=max_npl_pct,
        xref="x",
        yref="y2",
        text=f"NPL Cap ({max_npl_pct:.1f}%)",
        showarrow=False,
        yshift=10,
        font=dict(color=OCHRE, size=11, family="'IBM Plex Mono', monospace"),
    )
    fig_tradeoff.update_layout(title="Approval Rate vs. Approved 90+ DPD Trade-Off")
    fig_tradeoff.update_xaxes(title_text="PD Approval Cutoff (t)")
    fig_tradeoff.update_yaxes(title_text="Approval Rate (%)", secondary_y=False)
    fig_tradeoff.update_yaxes(title_text="Approved 90+ DPD (%)", secondary_y=True)
    _style_plotly(fig_tradeoff, height=370)

    # 3. 18-Month Vintage Trend
    vdf = vintage_df.copy()
    vdf["month_str"] = pd.to_datetime(vdf["origination_month"]).dt.strftime("%Y-%m")
    fig_vintage = make_subplots(specs=[[{"secondary_y": True}]])
    bar_colors = [STONE if s == "TRAIN_CV" else INK for s in vdf["split_cohort"]]
    fig_vintage.add_trace(
        go.Bar(
            x=vdf["month_str"],
            y=vdf["total_principal_idr"] / 1e9,
            name="Origination Volume (Rp M)",
            marker_color=bar_colors,
        ),
        secondary_y=False,
    )
    fig_vintage.add_trace(
        go.Scatter(
            x=vdf["month_str"],
            y=vdf["default_rate"] * 100.0,
            name="Observed 90+ DPD (%)",
            mode="lines+markers",
            line=dict(color=OXIDE, width=2.4),
            marker=dict(size=6),
        ),
        secondary_y=True,
    )
    fig_vintage.update_layout(
        title="18-Month Origination Volume (Rp Miliar) & 90+ DPD Vintage (Dark = OOT Test Months)",
    )
    fig_vintage.update_xaxes(title_text="Origination Month")
    fig_vintage.update_yaxes(title_text="Volume (Rp Miliar)", secondary_y=False)
    fig_vintage.update_yaxes(title_text="90+ DPD Rate (%)", secondary_y=True)
    _style_plotly(fig_vintage, height=330)

    # 4. Calibration Reliability Curve
    palette = {
        "Logistic Regression": STONE,
        "XGBoost (Uncalibrated)": OXIDE,
        "XGBoost (Calibrated)": PINE,
    }
    fig_rel = go.Figure()
    fig_rel.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration (y = x)",
            line=dict(color=RULE_DARK, dash="dash", width=1.4),
        )
    )
    for name, rel_df in artifacts["reliability_curves"].items():
        fig_rel.add_trace(
            go.Scatter(
                x=rel_df["mean_pred_pd"],
                y=rel_df["observed_default_rate"],
                mode="lines+markers",
                name=name,
                line=dict(color=palette.get(name, INK), width=2.4),
                marker=dict(size=6.5),
            )
        )
    fig_rel.update_layout(
        title="OOT Calibration Reliability Curve (10 Bins)",
        xaxis_title="Mean Predicted PD",
        yaxis_title="Observed 90+ DPD Rate",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    _style_plotly(fig_rel, height=390)
    fig_rel.update_layout(margin=dict(l=54, r=20, t=46, b=82))

    # 5. ROC Curve
    fig_roc = go.Figure()
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(color=RULE_DARK, dash="dash", width=1.4),
        )
    )
    for name, cdata in artifacts["discrimination_curves"].items():
        fig_roc.add_trace(
            go.Scatter(
                x=cdata["fpr"],
                y=cdata["tpr"],
                mode="lines",
                name=name,
                line=dict(color=palette.get(name, INK), width=2.4),
            )
        )
    fig_roc.update_layout(
        title="OOT ROC Discrimination Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    _style_plotly(fig_roc, height=390)
    fig_roc.update_layout(margin=dict(l=54, r=20, t=46, b=82))

    # 6. Precision-Recall Curve
    fig_pr = go.Figure()
    for name, cdata in artifacts["discrimination_curves"].items():
        fig_pr.add_trace(
            go.Scatter(
                x=cdata["recall"],
                y=cdata["precision"],
                mode="lines",
                name=name,
                line=dict(color=palette.get(name, INK), width=2.4),
            )
        )
    fig_pr.update_layout(
        title="OOT Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    _style_plotly(fig_pr, height=390)
    fig_pr.update_layout(margin=dict(l=54, r=20, t=46, b=82))

    # 7. Slice audit bar charts (one per slice dimension)
    slice_df = artifacts["slice_audit_df"]
    slice_divs: Dict[str, str] = {}
    for dim in ("city_tier", "income_bracket", "new_vs_repeat_borrower"):
        sub = slice_df[slice_df["slice_dimension"] == dim]
        fig_s = go.Figure()
        fig_s.add_trace(
            go.Bar(
                x=sub["slice_value"],
                y=sub["mean_pred_pd"] * 100.0,
                name="Predicted Mean PD (%)",
                marker_color=INK,
            )
        )
        fig_s.add_trace(
            go.Bar(
                x=sub["slice_value"],
                y=sub["actual_default_rate"] * 100.0,
                name="Observed 90+ DPD (%)",
                marker_color=PINE,
            )
        )
        fig_s.update_layout(
            barmode="group",
            title=f"Predicted vs. Observed Default Rate ({dim})",
            xaxis_title="Subgroup Slice",
            yaxis_title="Rate (%)",
        )
        _style_plotly(fig_s, height=310)
        slice_divs[f"slice_{dim}"] = fig_s.to_html(
            full_html=False,
            include_plotlyjs=False,
            div_id=f"chart-slice-{dim}",
            config={"displayModeBar": False, "responsive": True},
        )

    # 8. Global Top-10 SHAP Importance
    top_shap = artifacts["global_shap_df"].head(10).iloc[::-1]
    fig_global_shap = go.Figure(
        go.Bar(
            x=top_shap["mean_abs_shap"],
            y=top_shap["label"],
            orientation="h",
            marker_color=INK,
            text=[f"{v:.3f}" for v in top_shap["mean_abs_shap"]],
            textposition="outside",
            outsidetextfont=dict(color=INK, family="'IBM Plex Mono', monospace", size=11),
            cliponaxis=False,
        )
    )
    max_g = float(top_shap["mean_abs_shap"].max())
    fig_global_shap.update_layout(
        title="Global Top-10 TreeSHAP Risk Drivers (Mean |SHAP| Log-Odds)",
        xaxis_title="Mean |SHAP Value|",
        yaxis_title="",
    )
    _style_plotly(fig_global_shap, height=360)
    fig_global_shap.update_xaxes(range=[0, max_g * 1.18])

    # 9. Three Applicant Dossier SHAP Charts
    dossier_divs: Dict[str, str] = {}
    for d in dossiers:
        rdf = pd.DataFrame(d["reasons"]).iloc[::-1]
        colors = [OXIDE if v > 0 else PINE for v in rdf["shap_log_odds"]]
        max_abs = max(float(rdf["shap_log_odds"].abs().max()), 0.25)
        fig_d = go.Figure(
            go.Bar(
                x=rdf["shap_log_odds"],
                y=rdf["label"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.2f}" for v in rdf["shap_log_odds"]],
                textposition="auto",
                insidetextfont=dict(color=SURFACE, family="'IBM Plex Mono', monospace", size=10),
                outsidetextfont=dict(color=INK, family="'IBM Plex Mono', monospace", size=10),
                cliponaxis=False,
                hovertext=rdf["reason_text"],
            )
        )
        fig_d.add_vline(x=0.0, line_color=MUTED, line_width=1)
        fig_d.update_layout(
            title=dict(text=f"SHAP Impact — {d['title']}", font=dict(size=13)),
            xaxis_title="SHAP Log-Odds Impact",
            yaxis_title="",
        )
        min_v = float(rdf["shap_log_odds"].min())
        max_v = float(rdf["shap_log_odds"].max())
        left_lim = min(min_v * 1.22, -max_abs * 0.25)
        right_lim = max(max_v * 1.28, max_abs * 0.20)
        _style_plotly(fig_d, height=280)
        fig_d.update_xaxes(range=[left_lim, right_lim])
        dossier_divs[f"dossier_{d['key']}"] = fig_d.to_html(
            full_html=False,
            include_plotlyjs=False,
            div_id=f"chart-dossier-{d['key']}",
            config={"displayModeBar": False, "responsive": True},
        )

    divs: Dict[str, str] = {
        "profit": fig_profit.to_html(
            full_html=False,
            include_plotlyjs="cdn",
            div_id="chart-profit",
            config={"displayModeBar": False, "responsive": True},
        ),
        "tradeoff": fig_tradeoff.to_html(
            full_html=False,
            include_plotlyjs=False,
            div_id="chart-tradeoff",
            config={"displayModeBar": False, "responsive": True},
        ),
        "vintage": fig_vintage.to_html(
            full_html=False,
            include_plotlyjs=False,
            div_id="chart-vintage",
            config={"displayModeBar": False, "responsive": True},
        ),
        "reliability": fig_rel.to_html(
            full_html=False,
            include_plotlyjs=False,
            div_id="chart-reliability",
            config={"displayModeBar": False, "responsive": True},
        ),
        "roc": fig_roc.to_html(
            full_html=False,
            include_plotlyjs=False,
            div_id="chart-roc",
            config={"displayModeBar": False, "responsive": True},
        ),
        "pr": fig_pr.to_html(
            full_html=False,
            include_plotlyjs=False,
            div_id="chart-pr",
            config={"displayModeBar": False, "responsive": True},
        ),
        "global_shap": fig_global_shap.to_html(
            full_html=False,
            include_plotlyjs=False,
            div_id="chart-global-shap",
            config={"displayModeBar": False, "responsive": True},
        ),
    }
    divs.update(slice_divs)
    divs.update(dossier_divs)
    return divs


def generate_html_report(
    artifacts: Dict[str, Any],
    summary: Dict[str, Any],
    vintage_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    dossiers: List[Dict[str, Any]],
    html_path: Path = DEFAULT_HTML_REPORT_PATH,
) -> Path:
    """Render standalone interactive Swiss-style HTML model validation report."""
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)

    divs = _build_plotly_divs(artifacts, summary, vintage_df, dossiers)
    ov = summary["portfolio_overview"]
    split = summary["split_stats"]
    econ = summary["optimal_economics"]
    opt_row = econ["optimal_row"]
    naive_row = econ["naive_50_row"]
    cal_key = next(k for k in summary["model_metrics"] if "Calibrated" in k)
    cal_oot = summary["model_metrics"][cal_key]["oot_test"]

    # Model comparison rows
    model_rows_html = []
    for m_name, splits in summary["model_metrics"].items():
        for split_label, key in (("Train/CV", "train"), ("OOT Test", "oot_test")):
            m = splits[key]
            row_cls = ' class="highlight-row"' if ("Calibrated" in m_name and key == "oot_test") else ""
            model_rows_html.append(
                f"<tr{row_cls}>"
                f"<td>{html.escape(m_name)}</td>"
                f"<td>{split_label}</td>"
                f"<td class='num'>{m['roc_auc']:.4f}</td>"
                f"<td class='num'>{m['pr_auc']:.4f}</td>"
                f"<td class='num'>{m['brier_score']:.4f}</td>"
                f"<td class='num'>{m['ece']:.4f}</td>"
                f"<td class='num'>{m['nll']:.4f}</td>"
                f"<td class='num'>{m['mean_pred_pd'] * 100:.2f}%</td>"
                f"<td class='num'>{m['observed_default_rate'] * 100:.2f}%</td>"
                f"</tr>"
            )

    # Slice audit panels
    slice_df = artifacts["slice_audit_df"]
    slice_labels = {
        "city_tier": "City Tier",
        "income_bracket": "UMR Income Bracket",
        "new_vs_repeat_borrower": "New vs. Repeat Borrower",
    }
    slice_panels_html = []
    for idx, dim in enumerate(("city_tier", "income_bracket", "new_vs_repeat_borrower")):
        sub = slice_df[slice_df["slice_dimension"] == dim]
        rows_str = []
        for _, r in sub.iterrows():
            rows_str.append(
                "<tr>"
                f"<td>{html.escape(str(r['slice_value']))}</td>"
                f"<td class='num'>{int(r['count']):,}</td>"
                f"<td class='num'>{r['roc_auc']:.4f}</td>"
                f"<td class='num'>{r['brier_score']:.4f}</td>"
                f"<td class='num'>{r['ece']:.4f}</td>"
                f"<td class='num'>{r['approval_rate'] * 100:.1f}%</td>"
                f"<td class='num'>{r['mean_pred_pd'] * 100:.2f}%</td>"
                f"<td class='num'>{r['actual_default_rate'] * 100:.2f}%</td>"
                f"<td class='num'>{r['calibration_gap_pp']:+.2f} pp</td>"
                "</tr>"
            )
        active_cls = " active" if idx == 0 else ""
        slice_panels_html.append(
            f"""
            <div class="slice-panel{active_cls}" id="panel-{dim}">
                <div class="grid-2-slice">
                    <div class="card">
                        <table>
                            <thead>
                                <tr>
                                    <th>Slice</th><th class="num">Apps</th><th class="num">ROC-AUC</th>
                                    <th class="num">Brier</th><th class="num">ECE</th>
                                    <th class="num">Appr %</th><th class="num">Pred PD</th>
                                    <th class="num">Obs Def</th><th class="num">Cal Gap</th>
                                </tr>
                            </thead>
                            <tbody>{''.join(rows_str)}</tbody>
                        </table>
                    </div>
                    <div class="card">{divs[f'slice_{dim}']}</div>
                </div>
            </div>
            """
        )

    # Applicant dossier cards
    dossier_cards_html = []
    for d in dossiers:
        f = d["features"]
        pill_cls = {
            "APPROVE": "pill-approve",
            "MANUAL REVIEW": "pill-review",
            "REJECT": "pill-reject",
        }[d["verdict"]]
        verdict_label = VERDICT_DISPLAY[d["verdict"]]
        reason_items = []
        for item in d["reasons"]:
            arrow = "&#9650;" if item["shap_log_odds"] > 0 else "&#9660;"
            cls = "risk-up" if item["shap_log_odds"] > 0 else "risk-down"
            reason_items.append(
                f"<li><span class='{cls}'>{arrow} <code>{item['shap_log_odds']:+.3f}</code></span> "
                f"{html.escape(item['reason_text'])}</li>"
            )
        dossier_cards_html.append(
            f"""
            <div class="card dossier-card">
                <div class="dossier-head">
                    <div>
                        <div class="dossier-title">{html.escape(d['title'])}</div>
                        <div class="dossier-meta">
                            {html.escape(f['city_tier'])} · {html.escape(f['employment_type'])} ·
                            Principal <span class="mono">{format_idr(f['principal_idr'])}</span> (<span class="mono">{f['tenor_months']} mo</span>) ·
                            DTI <span class="mono">{f['dti_ratio'] * 100:.0f}%</span> · Util <span class="mono">{f['bnpl_utilization'] * 100:.0f}%</span> · SLIK <span class="mono">Kol-{f['slik_kol_status']}</span>
                        </div>
                    </div>
                    <span class="verdict-pill {pill_cls}">{verdict_label}</span>
                </div>
                <div class="dossier-metrics">
                    <div><span>Calibrated PD</span><strong class="mono">{d['pd_score'] * 100:.2f}%</strong></div>
                    <div><span>Policy Cutoff</span><strong class="mono">{d['cutoff'] * 100:.1f}%</strong></div>
                    <div><span>Margin to Cutoff</span><strong class="mono">{d['margin_to_cutoff'] * 100:+.2f} pp</strong></div>
                    <div><span>Expected Loan P&amp;L</span><strong class="mono">{format_idr(d['expected_pnl_idr'])}</strong></div>
                </div>
                {divs[f"dossier_{d['key']}"]}
                <div class="reasons-block">
                    <div class="reasons-title">Plain-English OJK Reason Codes</div>
                    <ul class="reasons-list">{''.join(reason_items)}</ul>
                </div>
            </div>
            """
        )

    audit_rec = audit_df.iloc[0].to_dict()
    audit_row_html = (
        f"<tr>"
        f"<td class='num'>{int(audit_rec['raw_application_rows']):,}</td>"
        f"<td class='num'>{int(audit_rec['duplicates_removed']):,}</td>"
        f"<td class='num'>{int(audit_rec['invalid_keys_or_dates_removed']):,}</td>"
        f"<td class='num'>{int(audit_rec['invalid_idr_removed']):,}</td>"
        f"<td class='num'>{int(audit_rec['invalid_ratios_removed']):,}</td>"
        f"<td class='num'>{int(audit_rec['clean_applications_retained']):,}</td>"
        f"<td class='num'>{float(audit_rec['clean_retention_pct']):.2f}%</td>"
        f"</tr>"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Indonesian BNPL Credit Risk &amp; Rupiah Profit Validation Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
<style>
  :root {{
    --bg: {BG_PAPER};
    --surface: {SURFACE};
    --border: {RULE};
    --border-strong: {INK};
    --grid: {GRID};
    --text: {INK};
    --muted: {MUTED};
    --accent: {PINE};
    --warn: {OCHRE};
    --danger: {OXIDE};
    --font-sans: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}
  .mono, code {{
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
  }}
  .topnav {{
    position: sticky;
    top: 0;
    z-index: 50;
    background: rgba(240, 239, 234, 0.96);
    border-bottom: 1px solid var(--border);
    backdrop-filter: blur(6px);
  }}
  .topnav-inner {{
    max-width: 1280px;
    margin: 0 auto;
    padding: 0.72rem 1.25rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    flex-wrap: wrap;
  }}
  .brand {{
    font-family: var(--font-mono);
    font-weight: 600;
    font-size: 0.84rem;
    letter-spacing: -0.01em;
    color: var(--text);
  }}
  .navlinks {{
    display: flex;
    gap: 1.1rem;
    flex-wrap: wrap;
    font-size: 0.82rem;
  }}
  .navlinks a {{
    color: var(--muted);
    text-decoration: none;
    font-weight: 500;
  }}
  .navlinks a:hover {{ color: var(--text); text-decoration: underline; text-underline-offset: 4px; }}
  .container {{
    max-width: 1280px;
    margin: 0 auto;
    padding: 1.65rem 1.25rem 3.25rem 1.25rem;
  }}
  h1 {{
    margin: 0 0 0.35rem 0;
    font-size: 1.72rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--text);
  }}
  .subtitle {{
    color: var(--muted);
    font-size: 0.94rem;
    margin-bottom: 1.1rem;
    max-width: 960px;
  }}
  .decision-banner {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 2px solid var(--accent);
    border-radius: 2px;
    padding: 0.9rem 1.15rem;
    margin-bottom: 1.05rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    font-variant-numeric: tabular-nums;
  }}
  .verdict-pill {{
    display: inline-block;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    padding: 0.22rem 0.58rem;
    border-radius: 2px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    white-space: nowrap;
  }}
  .pill-approve {{
    color: var(--accent);
    border: 1px solid var(--accent);
    background: rgba(45, 90, 76, 0.06);
  }}
  .pill-review {{
    color: var(--warn);
    border: 1px solid var(--warn);
    background: rgba(154, 107, 47, 0.06);
  }}
  .pill-reject {{
    color: var(--danger);
    border: 1px solid var(--danger);
    background: rgba(158, 58, 51, 0.06);
  }}
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    background: var(--surface);
    border-top: 1.5px solid var(--border-strong);
    border-bottom: 1px solid var(--border);
    border-left: 1px solid var(--border);
    border-right: 1px solid var(--border);
    margin-bottom: 1.8rem;
  }}
  .kpi-cell {{
    padding: 0.9rem 1rem;
    border-right: 1px solid var(--border);
  }}
  .kpi-cell:last-child {{
    border-right: none;
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 2px;
    padding: 0.95rem 1.05rem;
    box-shadow: none;
    min-width: 0;
    overflow: hidden;
  }}
  .kpi-label {{
    font-family: var(--font-mono);
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin-bottom: 0.28rem;
  }}
  .kpi-value {{
    font-family: var(--font-mono);
    font-size: 1.38rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
    color: var(--text);
  }}
  .kpi-sub {{
    font-size: 0.76rem;
    color: var(--muted);
    margin-top: 0.28rem;
    font-variant-numeric: tabular-nums;
  }}
  section {{
    margin-top: 2.15rem;
  }}
  h2 {{
    font-size: 1.16rem;
    font-weight: 700;
    margin: 0 0 0.22rem 0;
    letter-spacing: -0.015em;
  }}
  .section-desc {{
    font-size: 0.85rem;
    color: var(--muted);
    margin-bottom: 0.85rem;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1rem;
  }}
  .grid-2-slice {{
    display: grid;
    grid-template-columns: 1.2fr 1fr;
    gap: 1rem;
    align-items: start;
  }}
  .grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    font-variant-numeric: tabular-nums;
    border-top: 1.5px solid var(--border-strong);
    border-bottom: 1.5px solid var(--border-strong);
  }}
  th, td {{
    padding: 0.5rem 0.58rem;
    border-bottom: 1px solid var(--grid);
    text-align: left;
  }}
  th {{
    font-family: var(--font-mono);
    font-size: 0.71rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    background: transparent;
    border-bottom: 1px solid var(--border-strong);
  }}
  td.num {{
    text-align: right;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
  }}
  th.num {{ text-align: right; }}
  tr.highlight-row {{
    background: #EAE6DC;
    font-weight: 600;
  }}
  .tab-bar {{
    display: flex;
    gap: 1.25rem;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }}
  .tab-btn {{
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 0.45rem 0.15rem;
    margin-bottom: -1px;
    font-family: var(--font-sans);
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--muted);
    cursor: pointer;
  }}
  .tab-btn:hover {{ color: var(--text); }}
  .tab-btn.active {{
    color: var(--text);
    border-bottom-color: var(--border-strong);
  }}
  .slice-panel table {{
    font-size: 0.77rem;
  }}
  .slice-panel th, .slice-panel td {{
    padding: 0.44rem 0.4rem;
    white-space: nowrap;
  }}
  .slice-panel {{
    visibility: hidden;
    height: 0;
    overflow: hidden;
  }}
  .slice-panel.active {{
    visibility: visible;
    height: auto;
    overflow: visible;
  }}
  .dossier-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.6rem;
    margin-bottom: 0.65rem;
  }}
  .dossier-title {{ font-weight: 700; font-size: 0.96rem; }}
  .dossier-meta {{ font-size: 0.75rem; color: var(--muted); margin-top: 0.18rem; }}
  .dossier-metrics {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.45rem;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 2px;
    padding: 0.55rem 0.7rem;
    margin-bottom: 0.65rem;
    font-variant-numeric: tabular-nums;
  }}
  .dossier-metrics span {{
    display: block;
    font-family: var(--font-mono);
    font-size: 0.68rem;
    color: var(--muted);
    text-transform: uppercase;
  }}
  .dossier-metrics strong {{ font-size: 0.9rem; font-family: var(--font-mono); }}
  .reasons-block {{ margin-top: 0.35rem; }}
  .reasons-title {{
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.35rem;
  }}
  .reasons-list {{ margin: 0; padding-left: 1rem; font-size: 0.78rem; color: var(--text); }}
  .reasons-list li {{ margin-bottom: 0.25rem; }}
  .risk-up {{ color: var(--danger); font-weight: 600; }}
  .risk-down {{ color: var(--accent); font-weight: 600; }}
  footer {{
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
    font-size: 0.79rem;
    color: var(--muted);
  }}
  @media (max-width: 1080px) {{
    .kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .kpi-cell {{ border-bottom: 1px solid var(--border); }}
    .grid-2, .grid-2-slice, .grid-3 {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<nav class="topnav">
  <div class="topnav-inner">
    <div class="brand">02 · Indonesian BNPL Credit Risk &amp; Profit Engine</div>
    <div class="navlinks">
      <a href="#summary">Summary</a>
      <a href="#economics">Profit &amp; NPL</a>
      <a href="#calibration">Calibration &amp; ROC</a>
      <a href="#slice-audit">Slice Audit</a>
      <a href="#shap-dossiers">SHAP &amp; Dossiers</a>
      <a href="#governance">Data Audit</a>
    </div>
  </div>
</nav>

<main class="container">
  <section id="summary" style="margin-top: 0;">
    <h1>Indonesian BNPL Credit Risk &amp; Rupiah Profit Model Validation Report</h1>
    <div class="subtitle">
      Point-in-time DuckDB behavioral warehouse, entity-grouped post-hoc probability calibration, Rupiah expected loss optimization, and OJK-compliant TreeSHAP reason codes.
    </div>

    <div class="decision-banner">
      <div>
        <span class="verdict-pill pill-approve">Policy optimum · PD &lt; {econ['optimal_threshold']:.2f}</span>
        <strong style="margin-left: 0.65rem;">OOT Net Profit <span class="mono">{format_idr(opt_row['expected_net_profit_idr'])}</span></strong>
        <span style="color: var(--muted); margin-left: 0.45rem;">
          (<span class="mono">+{format_idr(econ['incremental_profit_vs_naive_idr'])}</span> vs. naive <span class="mono">0.50</span> cutoff · Approved NPL <span class="mono">{opt_row['approved_npl_rate'] * 100:.2f}%</span> under <span class="mono">{econ['max_npl_cap'] * 100:.1f}%</span> cap)
        </span>
      </div>
      <div>
        Approval Rate: <strong class="mono">{opt_row['approval_rate'] * 100:.1f}%</strong> ·
        Break-Even PD: <strong class="mono">{econ['breakeven_pd'] * 100:.1f}%</strong>
      </div>
    </div>

    <div class="kpi-strip">
      <div class="kpi-cell">
        <div class="kpi-label">Clean Portfolio</div>
        <div class="kpi-value">{ov['clean_applications']:,}</div>
        <div class="kpi-sub"><span class="mono">{ov['unique_borrowers']:,}</span> borrowers · Mean <span class="mono">{format_idr(ov['avg_principal_idr'])}</span></div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">OOT Holdout Split</div>
        <div class="kpi-value">{split['oot_test_rows']:,}</div>
        <div class="kpi-sub"><span class="mono">{split['oot_unseen_new_borrowers']:,}</span> unseen new borrowers (disjoint)</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Calibrated OOT AUC</div>
        <div class="kpi-value">{cal_oot['roc_auc']:.4f}</div>
        <div class="kpi-sub">PR-AUC <span class="mono">{cal_oot['pr_auc']:.4f}</span> · NLL <span class="mono">{cal_oot['nll']:.4f}</span></div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Optimal Net Profit</div>
        <div class="kpi-value">{format_idr(opt_row['expected_net_profit_idr'])}</div>
        <div class="kpi-sub"><span class="mono">+{format_idr(econ['incremental_profit_vs_naive_idr'])}</span> vs. naive <span class="mono">0.50</span> (<span class="mono">{format_idr(naive_row['expected_net_profit_idr'])}</span>)</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Approved 90+ DPD</div>
        <div class="kpi-value">{opt_row['approved_npl_rate'] * 100:.2f}%</div>
        <div class="kpi-sub"><span class="mono">-{econ['npl_reduction_pp']:.2f} pp</span> vs. naive <span class="mono">0.50</span> (<span class="mono">{naive_row['approved_npl_rate'] * 100:.2f}%</span>)</div>
      </div>
    </div>
  </section>

  <section id="economics">
    <h2>1. Rupiah Profit Curve &amp; Portfolio NPL Trade-Off</h2>
    <div class="section-desc">
      OOT expected net profit evaluated across PD cutoffs t in [0.05, 0.60] at Net Yield = 14.0%, LGD = 72.0%, and max portfolio NPL cap = 8.0%.
    </div>
    <div class="grid-2">
      <div class="card">{divs['profit']}</div>
      <div class="card">{divs['tradeoff']}</div>
    </div>
    <div class="card">{divs['vintage']}</div>
  </section>

  <section id="calibration">
    <h2>2. Calibration Reliability &amp; Discrimination Audit</h2>
    <div class="section-desc">
      All scalers, encoders, and post-hoc calibrators were fit strictly inside entity-grouped 5-fold CV on Months 1-15 (TRAIN_CV). Calibrator method ({html.escape(summary['calibration_method'])}) was selected on an internal TRAIN_CV temporal split before evaluating OOT Months 16-18.
    </div>
    <div class="card" style="margin-bottom: 1rem; overflow-x: auto;">
      <table>
        <thead>
          <tr>
            <th>Model</th><th>Split</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th>
            <th class="num">Brier</th><th class="num">ECE (10-bin)</th><th class="num">NLL</th>
            <th class="num">Mean Pred PD</th><th class="num">Obs Default</th>
          </tr>
        </thead>
        <tbody>{''.join(model_rows_html)}</tbody>
      </table>
    </div>
    <div class="grid-3">
      <div class="card">{divs['reliability']}</div>
      <div class="card">{divs['roc']}</div>
      <div class="card">{divs['pr']}</div>
    </div>
  </section>

  <section id="slice-audit">
    <h2>3. Subgroup Slice Audit (OOT Test — Calibrated XGBoost)</h2>
    <div class="section-desc">
      Discrimination, calibration, approval rate, and observed 90+ DPD default rate audited across Indonesian regional, income, and borrower-tenure slices.
    </div>
    <div class="tab-bar">
      {''.join(
          f'<button class="tab-btn{" active" if i == 0 else ""}" data-target="panel-{dim}" data-chart="chart-slice-{dim}">{label}</button>'
          for i, (dim, label) in enumerate(slice_labels.items())
      )}
    </div>
    {''.join(slice_panels_html)}
  </section>

  <section id="shap-dossiers">
    <h2>4. Global TreeSHAP Drivers &amp; Sample Applicant Underwriting Dossiers</h2>
    <div class="section-desc">
      Additive SHAP log-odds contributions aggregated back to business underwriting features and translated into OJK-compliant plain-English reason codes.
    </div>
    <div class="card" style="margin-bottom: 1rem;">{divs['global_shap']}</div>
    <div class="grid-3">
      {''.join(dossier_cards_html)}
    </div>
  </section>

  <section id="governance">
    <h2>5. Warehouse Data Quality Audit &amp; Provenance</h2>
    <div class="section-desc">
      Staging SQL rules (`sql/01_staging_cleaning.sql`) deduplicate raw applications and filter invalid IDR amounts, out-of-range ratios, and unreferenced keys.
    </div>
    <div class="card" style="overflow-x: auto;">
      <table>
        <thead>
          <tr>
            <th class="num">Raw Rows</th><th class="num">Duplicates Removed</th>
            <th class="num">Invalid Keys/Dates</th><th class="num">Invalid IDR</th>
            <th class="num">Invalid Ratios/Domain</th><th class="num">Clean Retained</th>
            <th class="num">Retention %</th>
          </tr>
        </thead>
        <tbody>{audit_row_html}</tbody>
      </table>
    </div>
  </section>

  <footer>
    Zero-PII synthetic simulation (<code>SEED = 42</code>) calibrated to Indonesian BNPL / P2P lending benchmarks (OJK POJK 10/POJK.05/2022, SEOJK 19/SEOJK.06/2023, SLIK Collectibility Kol 1-5). Generated deterministically by <code>src/reporting.py</code>.
  </footer>
</main>

<script>
  document.querySelectorAll('.tab-btn').forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      document.querySelectorAll('.tab-btn').forEach(function(b) {{ b.classList.remove('active'); }});
      document.querySelectorAll('.slice-panel').forEach(function(p) {{ p.classList.remove('active'); }});
      btn.classList.add('active');
      var panel = document.getElementById(btn.dataset.target);
      if (panel) {{ panel.classList.add('active'); }}
      var chartEl = document.getElementById(btn.dataset.chart);
      if (chartEl && window.Plotly) {{
        setTimeout(function() {{ window.Plotly.Plots.resize(chartEl); }}, 20);
      }}
    }});
  }});
</script>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")
    return html_path


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_PAPER,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": RULE_DARK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "text.color": INK,
            "font.family": "sans-serif",
            "font.size": 10,
        }
    )


def export_static_pngs(
    artifacts: Dict[str, Any],
    summary: Dict[str, Any],
    dossiers: List[Dict[str, Any]],
    assets_dir: Path = DEFAULT_ASSETS_DIR,
) -> Dict[str, Path]:
    """Export 4 high-DPI Swiss-editorial Matplotlib figures into assets/ for README embedding."""
    _configure_matplotlib()
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    curve_df = artifacts["profit_curve_df"]
    econ = summary["optimal_economics"]
    opt_t = float(econ["optimal_threshold"])
    opt_profit_m = float(econ["optimal_row"]["expected_net_profit_idr"]) / 1e9
    max_npl_pct = float(econ["max_npl_cap"]) * 100.0

    # 1. profit_npl_curve.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=220, facecolor=BG_PAPER)
    ax1.plot(curve_df["threshold"], curve_df["expected_net_profit_idr"] / 1e9, color=INK, lw=2.3, label="Expected Net Profit")
    ax1.axvline(opt_t, color=PINE, ls="--", lw=1.6, label=f"Optimal t*={opt_t:.2f}")
    ax1.axvline(0.50, color=OXIDE, ls="--", lw=1.6, label="Naive t=0.50")
    ax1.scatter([opt_t], [opt_profit_m], color=PINE, zorder=5, s=52)
    ax1.set_title("Expected Net Portfolio Profit (Rp Miliar) vs. PD Cutoff", fontweight="bold", pad=10)
    ax1.set_xlabel("PD Approval Cutoff (Approve if PD < t)")
    ax1.set_ylabel("Expected Net Profit (Rp Miliar)")
    ax1.grid(True, alpha=0.85)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8.5)

    ax2.plot(curve_df["threshold"], curve_df["approval_rate"] * 100.0, color=STEEL, lw=2.2, label="Approval Rate (%)")
    ax2.set_xlabel("PD Approval Cutoff (t)")
    ax2.set_ylabel("Approval Rate (%)", color=STEEL)
    ax2.tick_params(axis="y", labelcolor=STEEL)
    ax2.grid(True, alpha=0.85)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(curve_df["threshold"], curve_df["approved_npl_rate"] * 100.0, color=OXIDE, lw=2.2, label="Approved 90+ DPD (%)")
    ax2_r.axhline(max_npl_pct, color=OCHRE, ls=":", lw=1.8, label=f"NPL Cap ({max_npl_pct:.1f}%)")
    ax2_r.set_ylabel("Approved 90+ DPD Rate (%)", color=OXIDE)
    ax2_r.tick_params(axis="y", labelcolor=OXIDE)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("Approval Volume vs. Approved 90+ DPD Trade-Off", fontweight="bold", pad=10)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8.5)

    fig.tight_layout(pad=1.6)
    p_profit = assets_dir / "profit_npl_curve.png"
    fig.savefig(p_profit, dpi=220, facecolor=BG_PAPER)
    plt.close(fig)

    # 2. calibration_discrimination.png
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=220, facecolor=BG_PAPER)
    palette = {
        "Logistic Regression": STONE,
        "XGBoost (Uncalibrated)": OXIDE,
        "XGBoost (Calibrated)": PINE,
    }
    ax1.plot([0, 1], [0, 1], ls="--", color=RULE_DARK, lw=1.4, label="Perfect (y = x)")
    for name, rel_df in artifacts["reliability_curves"].items():
        ax1.plot(rel_df["mean_pred_pd"], rel_df["observed_default_rate"], marker="o", ms=4.5, lw=2.0, color=palette[name], label=name)
    ax1.set_title("OOT Calibration Reliability", fontweight="bold", pad=10)
    ax1.set_xlabel("Mean Predicted PD")
    ax1.set_ylabel("Observed 90+ DPD Rate")
    ax1.grid(True, alpha=0.85)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8)

    ax2.plot([0, 1], [0, 1], ls="--", color=RULE_DARK, lw=1.4, label="Random")
    for name, cdata in artifacts["discrimination_curves"].items():
        ax2.plot(cdata["fpr"], cdata["tpr"], lw=2.0, color=palette[name], label=name)
    ax2.set_title("OOT ROC Curve", fontweight="bold", pad=10)
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.grid(True, alpha=0.85)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8)

    for name, cdata in artifacts["discrimination_curves"].items():
        ax3.plot(cdata["recall"], cdata["precision"], lw=2.0, color=palette[name], label=name)
    ax3.set_title("OOT Precision-Recall Curve", fontweight="bold", pad=10)
    ax3.set_xlabel("Recall")
    ax3.set_ylabel("Precision")
    ax3.grid(True, alpha=0.85)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.legend(loc="upper right", frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8)

    fig.tight_layout(pad=1.5)
    p_cal = assets_dir / "calibration_discrimination.png"
    fig.savefig(p_cal, dpi=220, facecolor=BG_PAPER)
    plt.close(fig)

    # 3. slice_audit_and_shap.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=220, facecolor=BG_PAPER)
    slice_df = artifacts["slice_audit_df"]
    sub_slices = slice_df[slice_df["slice_dimension"].isin(["city_tier", "new_vs_repeat_borrower"])].copy()
    x_pos = np.arange(len(sub_slices))
    w = 0.36
    ax1.bar(x_pos - w / 2, sub_slices["mean_pred_pd"] * 100.0, width=w, color=INK, label="Predicted Mean PD (%)")
    ax1.bar(x_pos + w / 2, sub_slices["actual_default_rate"] * 100.0, width=w, color=PINE, label="Observed 90+ DPD (%)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(sub_slices["slice_value"], rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylabel("Default / PD Rate (%)")
    ax1.set_title("OOT Subgroup Calibration: City Tier & Borrower History", fontweight="bold", pad=10)
    ax1.grid(True, axis="y", alpha=0.85)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8.5)

    top_shap = artifacts["global_shap_df"].head(10).iloc[::-1]
    y_pos = np.arange(len(top_shap))
    ax2.barh(y_pos, top_shap["mean_abs_shap"], color=INK, height=0.65)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top_shap["label"], fontsize=8.5)
    ax2.set_xlabel("Mean |SHAP Value| (Log-Odds)")
    ax2.set_title("Global Top-10 TreeSHAP Risk Drivers", fontweight="bold", pad=10)
    max_s = float(top_shap["mean_abs_shap"].max())
    ax2.set_xlim(0, max_s * 1.18)
    for idx_b, val in enumerate(top_shap["mean_abs_shap"]):
        ax2.text(val + max_s * 0.02, idx_b, f"{val:.3f}", va="center", fontsize=8, color=MUTED)
    ax2.grid(True, axis="x", alpha=0.85)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(pad=1.6)
    p_slice = assets_dir / "slice_audit_and_shap.png"
    fig.savefig(p_slice, dpi=220, facecolor=BG_PAPER)
    plt.close(fig)

    # 4. applicant_dossiers_shap.png
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220, facecolor=BG_PAPER)
    verdict_colors = {"APPROVE": PINE, "MANUAL REVIEW": OCHRE, "REJECT": OXIDE}
    for ax, d in zip(axes, dossiers):
        rdf = pd.DataFrame(d["reasons"]).iloc[::-1]
        vals = rdf["shap_log_odds"].to_numpy(dtype=float)
        labels = rdf["label"].tolist()
        colors = [OXIDE if v > 0 else PINE for v in vals]
        y_idx = np.arange(len(vals))
        max_abs = max(float(np.max(np.abs(vals))), 0.25)

        ax.barh(y_idx, vals, color=colors, height=0.62)
        ax.axvline(0.0, color=MUTED, lw=1.0)
        ax.set_yticks(y_idx)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlim(-max_abs * 1.44, max_abs * 1.44)
        for i_bar, v in enumerate(vals):
            offset = max_abs * 0.05 if v >= 0 else -max_abs * 0.05
            ha = "left" if v >= 0 else "right"
            ax.text(v + offset, i_bar, f"{v:+.2f}", va="center", ha=ha, fontsize=7.8, color=INK)

        v_color = verdict_colors[d["verdict"]]
        v_label = VERDICT_DISPLAY[d["verdict"]]
        ax.set_title(
            f"{d['title']}\nPD: {d['pd_score'] * 100:.2f}% | {v_label} | P&L: {format_idr(d['expected_pnl_idr'])}",
            fontsize=9.2,
            fontweight="bold",
            color=v_color,
            pad=10,
        )
        ax.set_xlabel("SHAP Log-Odds (+ Risk, - Mitigant)", fontsize=8.5)
        ax.grid(True, axis="x", alpha=0.8)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(pad=1.5)
    p_dossiers = assets_dir / "applicant_dossiers_shap.png"
    fig.savefig(p_dossiers, dpi=220, facecolor=BG_PAPER)
    plt.close(fig)

    return {
        "profit_npl_curve": p_profit,
        "calibration_discrimination": p_cal,
        "slice_audit_and_shap": p_slice,
        "applicant_dossiers_shap": p_dossiers,
    }


def generate_all_reports(
    artifacts: Dict[str, Any],
    summary: Dict[str, Any],
    vintage_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    html_path: Path = DEFAULT_HTML_REPORT_PATH,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
) -> Dict[str, Path]:
    """Generate the GitHub Pages interactive HTML report and 4 high-DPI README PNGs."""
    dossiers = score_sample_dossiers(artifacts, summary)
    out_html = generate_html_report(
        artifacts=artifacts,
        summary=summary,
        vintage_df=vintage_df,
        audit_df=audit_df,
        dossiers=dossiers,
        html_path=html_path,
    )
    png_paths = export_static_pngs(
        artifacts=artifacts,
        summary=summary,
        dossiers=dossiers,
        assets_dir=assets_dir,
    )
    return {"html_report": out_html, **png_paths}
