"""Indonesian E-Commerce Retention, RFM, Funnel & Cashback A/B Executive Dashboard."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.ab_testing import analyze_experiment
from src.etl import DEFAULT_DB_PATH
from src.metrics import (
    ensure_warehouse,
    format_idr,
    get_ab_test_data,
    get_cohort_matrix,
    get_data_quality_audit,
    get_executive_kpis,
    get_filter_options,
    get_funnel_data,
    get_rfm_summary,
)

st.set_page_config(
    page_title="ID E-Commerce Retention & Cashback A/B BI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dieter Rams / Swiss-inspired high-contrast BI styling
st.markdown(
    """
    <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.3rem;
            font-variant-numeric: tabular-nums;
        }
        .verdict-banner {
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin: 0.9rem 0 1.25rem 0;
            border: 1px solid;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .verdict-ship {
            background-color: #ECFDF5;
            border-color: #10B981;
            color: #065F46;
        }
        .verdict-hold {
            background-color: #FFFBEB;
            border-color: #F59E0B;
            color: #92400E;
        }
        .verdict-kill {
            background-color: #FEF2F2;
            border-color: #EF4444;
            color: #991B1B;
        }
        .verdict-pill {
            font-size: 0.85rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            padding: 0.35rem 0.75rem;
            border-radius: 4px;
            color: #FFFFFF;
            display: inline-block;
            margin-right: 0.65rem;
        }
        .pill-ship { background-color: #059669; }
        .pill-hold { background-color: #D97706; }
        .pill-kill { background-color: #DC2626; }
        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.01em;
            margin-top: 0.75rem;
            margin-bottom: 0.25rem;
        }
        .section-caption {
            font-size: 0.82rem;
            color: #64748B;
            margin-bottom: 0.75rem;
        }
        .stat-box {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.9rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Initializing DuckDB analytical warehouse...")
def bootstrap_warehouse() -> Path:
    """Auto-build deterministic DuckDB warehouse on first run."""
    return ensure_warehouse(DEFAULT_DB_PATH)


def render_kpi_card(label: str, value: str, subtext: str) -> str:
    """Return HTML markup for a Swiss-grid KPI card."""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{subtext}</div>'
        f"</div>"
    )


def build_cohort_heatmap(cohort_df: pd.DataFrame) -> go.Figure:
    """Render Cohort Retention Heatmap masking incomplete right-censored cells."""
    df = cohort_df.copy()
    df["cohort_label"] = pd.to_datetime(df["cohort_month"]).dt.strftime("%Y-%m")
    # Mask immature cells so incomplete trailing month never renders fake 0%
    df["mature_pct"] = np.where(df["is_mature_cell"], df["retention_rate"] * 100.0, np.nan)

    pivot = df.pivot(index="cohort_label", columns="months_since_cohort", values="mature_pct")
    pivot = pivot.sort_index(ascending=True)
    # Drop trailing all-NaN cohorts from heatmap rows while preserving mature rows
    pivot = pivot.dropna(how="all")

    if pivot.empty:
        fig = go.Figure()
        fig.update_layout(height=320, template="plotly_white")
        return fig

    text_vals = pivot.map(lambda v: f"{v:.0f}%" if pd.notna(v) else "")
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[f"M+{int(c)}" for c in pivot.columns],
            y=pivot.index.tolist(),
            text=text_vals.values,
            texttemplate="%{text}",
            textfont={"size": 10},
            colorscale=[
                [0.0, "#F1F5F9"],
                [0.25, "#BAE6FD"],
                [0.55, "#38BDF8"],
                [1.0, "#0284C7"],
            ],
            zmin=0,
            zmax=100,
            hovertemplate="Cohort %{y} · %{x}<br>Retention: %{z:.1f}%<extra></extra>",
            colorbar=dict(title="Retention %", ticksuffix="%", len=0.85),
        )
    )
    fig.update_layout(
        height=390,
        margin=dict(l=75, r=15, t=12, b=50),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#0F172A", size=11),
        xaxis=dict(title="Months Since First Paid Order", tickfont=dict(color="#334155"), automargin=True),
        yaxis=dict(title="Cohort", autorange="reversed", tickfont=dict(color="#334155"), automargin=True),
    )
    return fig


def build_rfm_chart(rfm_df: pd.DataFrame) -> go.Figure:
    """Render RFM Segment user share vs. GMV share grouped horizontal bar chart."""
    ordered = rfm_df.sort_values("total_gmv_idr", ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=ordered["rfm_segment"],
            x=ordered["gmv_share_pct"],
            name="GMV Share (%)",
            orientation="h",
            marker_color="#0F172A",
            text=[f"{v:.1f}%" for v in ordered["gmv_share_pct"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            y=ordered["rfm_segment"],
            x=ordered["user_share_pct"],
            name="User Share (%)",
            orientation="h",
            marker_color="#94A3B8",
            text=[f"{v:.1f}%" for v in ordered["user_share_pct"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        height=390,
        margin=dict(l=135, r=45, t=28, b=45),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", size=11),
        xaxis=dict(
            title="Share of Total (%)",
            range=[0, max(55, ordered[["gmv_share_pct", "user_share_pct"]].max().max() * 1.24)],
            tickfont=dict(color="#334155"),
            gridcolor="#E2E8F0",
            automargin=True,
        ),
        yaxis=dict(tickfont=dict(color="#0F172A"), automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(color="#0F172A")),
    )
    return fig


def build_funnel_chart(funnel_df: pd.DataFrame) -> go.Figure:
    """Render monotonic View -> Cart -> Checkout -> Paid Plotly funnel."""
    ordered = funnel_df.sort_values("step_order")
    fig = go.Figure(
        go.Funnel(
            y=ordered["step_label"],
            x=ordered["sessions"],
            textinfo="value+percent previous+percent initial",
            textfont=dict(color="#FFFFFF", size=11),
            marker=dict(color=["#0F172A", "#1E293B", "#334155", "#059669"]),
            connector=dict(line=dict(color="#CBD5E1", width=1)),
        )
    )
    fig.update_layout(
        height=360,
        margin=dict(l=125, r=15, t=12, b=15),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", size=11),
        yaxis=dict(tickfont=dict(color="#0F172A"), automargin=True),
    )
    return fig


def build_ab_comparison_chart(exp_results: Dict) -> go.Figure:
    """Render Control vs Treatment Retention % and ITT GMV/User side-by-side comparison."""
    ret = exp_results["retention"]
    gmv = exp_results["gmv_itt"]

    fig = go.Figure()
    arms = ["Control (No Promo)", "Treatment (Cashback)"]
    ret_vals = [ret["control_rate"] * 100.0, ret["treatment_rate"] * 100.0]

    fig.add_trace(
        go.Bar(
            x=arms,
            y=ret_vals,
            marker_color=["#64748B", "#059669"],
            text=[f"{v:.2f}%" for v in ret_vals],
            textposition="outside",
            textfont=dict(color="#0F172A", size=12),
            width=0.45,
        )
    )
    fig.update_layout(
        height=300,
        margin=dict(l=55, r=15, t=42, b=40),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", size=11),
        xaxis=dict(tickfont=dict(color="#0F172A"), automargin=True),
        yaxis=dict(title="30-Day Retention (%)", range=[0, max(ret_vals) * 1.28], tickfont=dict(color="#334155"), gridcolor="#E2E8F0", automargin=True),
        title=dict(
            text=f"30-Day Retention Lift: +{ret['absolute_lift']*100:.2f} pp (p={ret['p_value']:.2e}) | ITT GMV Diff: +{format_idr(gmv['diff_idr'])}/user",
            font=dict(size=12, color="#0F172A"),
        ),
    )
    return fig


def main() -> None:
    db_path = bootstrap_warehouse()
    filter_opts = get_filter_options(db_path)
    audit = get_data_quality_audit(db_path)

    # ---- SIDEBAR FILTERS ----
    st.sidebar.markdown("### Filters & Controls")
    months: List[date] = filter_opts["months"]
    month_labels = [pd.Timestamp(m).strftime("%Y-%m") for m in months]
    if len(months) >= 2:
        selected_range = st.sidebar.select_slider(
            "Order Month Range",
            options=month_labels,
            value=(month_labels[0], month_labels[-1]),
        )
        start_month = months[month_labels.index(selected_range[0])]
        end_month = months[month_labels.index(selected_range[1])]
    else:
        start_month = months[0] if months else None
        end_month = months[-1] if months else None

    selected_cities = st.sidebar.multiselect(
        "City Tier (Indonesia)",
        options=filter_opts["city_tiers"],
        default=filter_opts["city_tiers"],
    )
    selected_rfm = st.sidebar.multiselect(
        "RFM Segment",
        options=filter_opts["rfm_segments"],
        default=filter_opts["rfm_segments"],
    )

    with st.sidebar.expander("Data Quality & Pipeline Audit", expanded=False):
        if audit:
            st.caption(
                f"**Raw Orders:** {int(audit['raw_order_rows']):,}  \n"
                f"**Duplicates Removed:** {int(audit['duplicate_rows_removed']):,}  \n"
                f"**Invalid / Unpaid Removed:** {int(audit['invalid_or_unpaid_removed']):,}  \n"
                f"**Clean Paid Orders:** {int(audit['clean_paid_orders']):,} ({audit['clean_row_retention_pct']:.2f}%)"
            )
        st.caption("Warehouse: Embedded DuckDB (`01–04 .sql`) · Currency: IDR (Rp)")

    # ---- QUERY FILTERED METRICS ----
    kpis = get_executive_kpis(
        db_path=db_path,
        start_month=start_month,
        end_month=end_month,
        city_tiers=selected_cities,
        rfm_segments=selected_rfm,
    )
    ab_df = get_ab_test_data(db_path=db_path, city_tiers=selected_cities)

    # Default simulator values read early so top 5-second Verdict Banner reflects live state
    voucher_val = st.session_state.get("sim_voucher", 20_000)
    take_rate_pct = st.session_state.get("sim_take_rate", 15.0)
    ltv_mult = st.session_state.get("sim_ltv_mult", 1.0)
    upfront_mode = st.session_state.get("sim_subsidy_mode", "Redeemed Vouchers Only") == "Upfront Grant (All Treatment)"

    exp = analyze_experiment(
        ab_df=ab_df,
        voucher_value_idr=float(voucher_val),
        take_rate=float(take_rate_pct) / 100.0,
        ltv_multiplier=float(ltv_mult),
        upfront_grant_mode=upfront_mode,
    )

    # ---- EXECUTIVE HEADER ----
    st.markdown(
        """
        <div style="display:flex; justify-content:space-between; align-items:flex-end; border-bottom:1px solid #E2E8F0; padding-bottom:0.75rem; margin-bottom:1rem;">
            <div>
                <h1 style="margin:0; font-size:1.55rem; font-weight:800; color:#0F172A; letter-spacing:-0.02em;">
                    Indonesian E-Commerce Retention, Funnel &amp; Cashback A/B Intelligence
                </h1>
                <div style="font-size:0.86rem; color:#475569; margin-top:0.2rem;">
                    Unit Economics in Indonesian Rupiah (IDR) · Jabodetabek, Tier-1 Metro &amp; Regional Marketplace Segments
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- 4 TOP EXECUTIVE KPI CARDS ----
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            render_kpi_card(
                "Total Clean GMV (IDR)",
                format_idr(kpis["total_gmv_idr"], compact=True),
                f"{format_idr(kpis['total_gmv_idr'])} · {kpis['total_orders']:,} paid orders",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        max_m = pd.Timestamp(kpis["max_complete_month"]).strftime("%Y-%m") if kpis["max_complete_month"] else "N/A"
        st.markdown(
            render_kpi_card(
                "30-Day Retention (Mature)",
                f"{kpis['retention_30d_pct']:.1f}%",
                f"Excludes right-censored month (> {max_m})",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card(
                "60-Day Cohort Churn",
                f"{kpis['churn_60d_pct']:.1f}%",
                f"Active buyers in slice: {kpis['active_users']:,}",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card(
                "Average Order Value (AOV)",
                format_idr(kpis["aov_idr"]),
                f"Est. Net Margin: {format_idr(kpis['total_margin_idr'], compact=True)}",
            ),
            unsafe_allow_html=True,
        )

    # ---- 5-SECOND A/B DECISION BANNER ----
    roi = exp["roi"]
    ret = exp["retention"]
    srm = exp["srm"]
    verdict = roi["verdict"]
    banner_cls = {"SHIP": "verdict-ship", "HOLD": "verdict-hold", "KILL": "verdict-kill"}[verdict]
    pill_cls = {"SHIP": "pill-ship", "HOLD": "pill-hold", "KILL": "pill-kill"}[verdict]
    srm_label = "SRM PASS (50/50)" if not srm["srm_detected"] else "SRM FAIL"

    st.markdown(
        f"""
        <div class="verdict-banner {banner_cls}">
            <div style="flex: 1 1 560px;">
                <span class="verdict-pill {pill_cls}">DECISION: {verdict} CASHBACK RP {int(voucher_val/1000)}K</span>
                <strong>{roi['verdict_reason']}</strong>
                <div style="font-size:0.82rem; margin-top:0.35rem;">
                    {srm_label} (p={srm['p_value']:.3f}) · 30d Retention Lift: <strong>+{ret['absolute_lift']*100:.2f} pp</strong>
                    (p={ret['p_value']:.2e}, Power={ret['power']*100:.1f}%) · Subsidy Cost: <strong>{format_idr(roi['total_cashback_cost_idr'], compact=True)}</strong>
                </div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:0.72rem; text-transform:uppercase; font-weight:700; letter-spacing:0.05em;">Net Incremental Profit</div>
                <div style="font-size:1.35rem; font-weight:800; font-variant-numeric:tabular-nums;">
                    {format_idr(roi['net_incremental_profit_idr'], compact=True)}
                    <span style="font-size:0.85rem; font-weight:600;">({roi['promo_roi_pct']:+.1f}% ROI)</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if kpis["total_orders"] == 0:
        st.warning("No paid orders match the current sidebar filter combination. Broaden City Tier, RFM Segment, or Date Range.")

    # ---- SECTION 1: COHORT HEATMAP & RFM SEGMENTATION ----
    col_cohort, col_rfm = st.columns([1.25, 1.0], gap="medium")

    with col_cohort:
        st.markdown('<div class="section-title">Monthly Cohort Retention Matrix</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Right-censoring guard: incomplete Jan 2026 cells are masked so headline retention stays unbiased.</div>',
            unsafe_allow_html=True,
        )
        cohort_df = get_cohort_matrix(
            db_path=db_path,
            start_month=start_month,
            end_month=end_month,
            city_tiers=selected_cities,
            rfm_segments=selected_rfm,
        )
        if cohort_df.empty:
            st.info("No cohort observations for current filters.")
        else:
            st.plotly_chart(build_cohort_heatmap(cohort_df), width="stretch", theme=None)

    with col_rfm:
        st.markdown('<div class="section-title">RFM Value Segmentation (IDR)</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Deterministic NTILE(4) buckets comparing user population share vs. GMV contribution.</div>',
            unsafe_allow_html=True,
        )
        rfm_df = get_rfm_summary(db_path=db_path, city_tiers=selected_cities, rfm_segments=selected_rfm)
        if rfm_df.empty:
            st.info("No RFM user segments match current filters.")
        else:
            st.plotly_chart(build_rfm_chart(rfm_df), width="stretch", theme=None)

    if not rfm_df.empty:
        with st.expander("RFM Actionable CRM Playbook & Segment Economics", expanded=False):
            disp_rfm = rfm_df.copy()
            disp_rfm["Total GMV"] = disp_rfm["total_gmv_idr"].apply(lambda v: format_idr(v, compact=True))
            disp_rfm["Avg LTV (IDR)"] = disp_rfm["avg_monetary_idr"].apply(format_idr)
            st.dataframe(
                disp_rfm[
                    [
                        "rfm_segment",
                        "user_count",
                        "user_share_pct",
                        "Total GMV",
                        "gmv_share_pct",
                        "avg_recency_days",
                        "avg_frequency_orders",
                        "Avg LTV (IDR)",
                        "recommended_crm_action",
                    ]
                ].rename(
                    columns={
                        "rfm_segment": "Segment",
                        "user_count": "Users",
                        "user_share_pct": "User %",
                        "gmv_share_pct": "GMV %",
                        "avg_recency_days": "Avg Recency (d)",
                        "avg_frequency_orders": "Avg Orders",
                        "recommended_crm_action": "Recommended CRM Action",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    # ---- SECTION 2: CONVERSION FUNNEL & A/B DEEP-DIVE ----
    st.markdown("---")
    col_funnel, col_ab = st.columns([0.95, 1.25], gap="medium")

    with col_funnel:
        st.markdown('<div class="section-title">E-Commerce Conversion Funnel</div>', unsafe_allow_html=True)
        funnel_df = get_funnel_data(
            db_path=db_path,
            start_month=start_month,
            end_month=end_month,
            city_tiers=selected_cities,
        )
        if funnel_df.empty or funnel_df["sessions"].sum() == 0:
            st.info("No funnel sessions match the selected Date Range / City Tier.")
        else:
            ordered_f = funnel_df.sort_values("step_order")
            non_top = ordered_f[ordered_f["step_order"] > 1]
            bottleneck = non_top.loc[non_top["step_dropoff_rate"].idxmax()] if not non_top.empty else None
            overall_cvr = ordered_f.iloc[-1]["cumulative_conversion_rate"] * 100.0
            if bottleneck is not None:
                st.markdown(
                    f'<div class="section-caption">View-to-Paid CVR: <strong>{overall_cvr:.2f}%</strong> · '
                    f'Biggest Drop-Off: <strong>{bottleneck["step_label"]}</strong> ({bottleneck["step_dropoff_rate"]*100:.1f}% drop)</div>',
                    unsafe_allow_html=True,
                )
            st.plotly_chart(build_funnel_chart(ordered_f), width="stretch", theme=None)

    with col_ab:
        st.markdown('<div class="section-title">Cashback Promo A/B Test &amp; Rupiah ROI Simulator</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Stress-test voucher cost, platform take rate, and LTV horizon; verdict updates dynamically.</div>',
            unsafe_allow_html=True,
        )
        s1, s2 = st.columns(2)
        with s1:
            st.slider(
                "Cashback Voucher Value (IDR)",
                min_value=5_000,
                max_value=45_000,
                step=2_500,
                value=20_000,
                key="sim_voucher",
                format="Rp %d",
            )
            st.slider(
                "Platform Gross Take Rate (%)",
                min_value=8.0,
                max_value=24.0,
                step=0.5,
                value=15.0,
                key="sim_take_rate",
                format="%.1f%%",
            )
        with s2:
            st.slider(
                "LTV Horizon Multiplier (30d → 90d)",
                min_value=1.0,
                max_value=2.5,
                step=0.1,
                value=1.0,
                key="sim_ltv_mult",
                format="%.1fx",
            )
            st.selectbox(
                "Subsidy Accounting Mode",
                options=["Redeemed Vouchers Only", "Upfront Grant (All Treatment)"],
                key="sim_subsidy_mode",
            )

        if ab_df.empty:
            st.info("No A/B test users in selected City Tier.")
        else:
            st.plotly_chart(build_ab_comparison_chart(exp), width="stretch", theme=None)

    # ---- SECTION 3: STATISTICAL RIGOR, UNIT ECONOMICS & BONFERRONI SEGMENTS ----
    if not ab_df.empty:
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.markdown(
                render_kpi_card(
                    "Incremental GMV (ITT)",
                    format_idr(roi["total_incremental_gmv_idr"], compact=True),
                    f"+{format_idr(exp['gmv_itt']['diff_idr'])}/assigned user (p={exp['gmv_itt']['p_value']:.2e})",
                ),
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                render_kpi_card(
                    "Incremental Gross Margin",
                    format_idr(roi["incremental_gross_margin_idr"], compact=True),
                    f"At {take_rate_pct:.1f}% take rate ({ltv_mult:.1f}x horizon)",
                ),
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                render_kpi_card(
                    "Cashback Subsidy Burn",
                    format_idr(roi["total_cashback_cost_idr"], compact=True),
                    f"{roi['subsidized_units']:,} vouchers @ {format_idr(voucher_val)}",
                ),
                unsafe_allow_html=True,
            )
        with r4:
            st.markdown(
                render_kpi_card(
                    "Break-Even Guardrails",
                    f"{roi['break_even_take_rate_pct']:.1f}% Take Rate",
                    f"Max Voucher Cap: {format_idr(roi['break_even_voucher_idr'])}",
                ),
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-title" style="margin-top:1.1rem;">Experiment Validity &amp; Bonferroni City-Tier Breakdown</div>', unsafe_allow_html=True)
        col_rigor, col_seg = st.columns([0.85, 1.35], gap="medium")

        with col_rigor:
            gmv_cond = exp["gmv_conditional"]
            gmv_itt = exp["gmv_itt"]
            power_status = "Adequate" if exp["sample_size_adequate"] else "Underpowered (Peeking Risk)"
            st.markdown(
                f"""
                <div class="stat-box">
                    <div style="font-weight:700; margin-bottom:0.5rem; font-size:0.9rem;">Statistical Rigor Audit</div>
                    <div style="font-size:0.82rem; line-height:1.65; color:#334155;">
                        • <strong>SRM Check (α=0.001):</strong> {'PASS' if not srm['srm_detected'] else 'FAIL'}
                          ({srm['n_control']:,} ctrl / {srm['n_treatment']:,} treat, p={srm['p_value']:.4f})<br>
                        • <strong>Sample Adequacy (MDE 2pp):</strong> {power_status}
                          (Req {exp['required_n_per_arm']:,}/arm, Window={exp['experiment_days']}d)<br>
                        • <strong>95% CI Retention Lift:</strong> [{ret['ci_low']*100:+.2f} pp, {ret['ci_high']*100:+.2f} pp]<br>
                        • <strong>Primary ITT GMV/User Lift:</strong> {format_idr(gmv_itt['diff_idr'])}
                          (95% CI [{format_idr(gmv_itt['ci_low_idr'])}, {format_idr(gmv_itt['ci_high_idr'])}])<br>
                        • <strong>Diagnostic Payer-Only Spend:</strong> {format_idr(gmv_cond['diff_idr'])}
                          (p={gmv_cond['p_value']:.2e}; conditional on paying)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_seg:
            seg_df = exp["segments"].copy()
            if not seg_df.empty:
                seg_df["Inc GMV / User"] = seg_df["inc_gmv_per_user_idr"].apply(format_idr)
                seg_df["p-value"] = seg_df["raw_p_value"].apply(lambda p: f"{p:.2e}")
                seg_df["Bonf. Sig."] = seg_df["bonferroni_significant"].map({True: "Yes", False: "No"})
                st.dataframe(
                    seg_df[
                        [
                            "city_tier",
                            "n_control",
                            "n_treatment",
                            "control_ret_pct",
                            "treatment_ret_pct",
                            "lift_pp",
                            "p-value",
                            "Bonf. Sig.",
                            "Inc GMV / User",
                        ]
                    ].rename(
                        columns={
                            "city_tier": "City Tier",
                            "n_control": "Ctrl N",
                            "n_treatment": "Treat N",
                            "control_ret_pct": "Ctrl %",
                            "treatment_ret_pct": "Treat %",
                            "lift_pp": "Lift (pp)",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )


if __name__ == "__main__":
    main()
