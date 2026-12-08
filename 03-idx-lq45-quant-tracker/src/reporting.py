"""Static interactive GitHub Pages HTML tearsheet and high-DPI PNG figure exporter."""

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

from src.data_generator import format_idr

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_DIR.parent
DEFAULT_HTML_REPORT_PATH = REPO_ROOT / "docs" / "03-idx-lq45-quant-tracker" / "index.html"
DEFAULT_ASSETS_DIR = PROJECT_DIR / "assets"

# Swiss editorial / technical research paper palette
BG_PAPER = "#F0EFEA"
SURFACE = "#FAF9F6"
RULE = "#D4D1C8"
RULE_DARK = "#C4C0B6"
GRID = "#E6E3DC"
INK = "#1A1B1E"
MUTED = "#52525B"
STONE = "#8B8880"
PINE = "#2D5A4C"
STEEL = "#3B5B78"
OCHRE = "#9A6B2F"
OXIDE = "#9E3A33"

FACTOR_LABELS = {
    "composite": "Composite (40/35/25)",
    "momentum": "12-1M Momentum",
    "low_vol": "Low-Volatility / Downside",
    "liquidity": "Liquidity / Turnover",
}

SHORT_SECTOR_LABELS = {
    "Financials & Big Banks": "Financials & Banks",
    "Consumer & Retail": "Consumer & Retail",
    "Telco & Digital": "Telco & Digital",
    "Energy & Commodities": "Energy & Commodities",
    "Industrials & Basic Materials": "Industrials & Materials",
    "Infrastructure & Property": "Infra & Property",
}


def _style_plotly(fig: go.Figure, height: int = 370) -> go.Figure:
    fig.update_layout(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(color=INK, family="'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif", size=12),
        height=height,
        margin=dict(l=54, r=28, t=48, b=46),
        hovermode="x unified",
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
    flagship_daily: pd.DataFrame,
    quintile_summary_df: pd.DataFrame,
    spread_daily_df: pd.DataFrame,
    rolling_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    year_df: pd.DataFrame,
    sector_df: pd.DataFrame,
    cost_sens_df: pd.DataFrame,
    summary: Dict[str, Any],
) -> Dict[str, str]:
    dates_str = pd.to_datetime(flagship_daily["trade_date"]).dt.strftime("%Y-%m-%d")

    # 1. Cumulative Wealth (Rp Miliar NAV) — embeds Plotly CDN
    fig_wealth = go.Figure()
    fig_wealth.add_trace(
        go.Scatter(
            x=dates_str,
            y=flagship_daily["nav_gross_idr"] / 1e9,
            name="Composite Gross (0 bps)",
            line=dict(color=STEEL, width=1.8, dash="dot"),
            hovertemplate="Gross NAV: Rp %{y:,.1f} M<extra></extra>",
        )
    )
    fig_wealth.add_trace(
        go.Scatter(
            x=dates_str,
            y=flagship_daily["nav_net_idr"] / 1e9,
            name="Composite Net (25 bps)",
            line=dict(color=PINE, width=2.6),
            hovertemplate="Net NAV: Rp %{y:,.1f} M<extra></extra>",
        )
    )
    fig_wealth.add_trace(
        go.Scatter(
            x=dates_str,
            y=flagship_daily["nav_benchmark_idr"] / 1e9,
            name="LQ45 Cap-Weighted Benchmark",
            line=dict(color=INK, width=2.0),
            hovertemplate="Benchmark NAV: Rp %{y:,.1f} M<extra></extra>",
        )
    )
    fig_wealth.update_layout(
        title="Cumulative Portfolio NAV (Start = Rp 100,00 M)",
        xaxis_title="Trade Date",
        yaxis_title="Portfolio NAV (Rp Miliar)",
    )
    _style_plotly(fig_wealth, height=380)

    # 2. Underwater Drawdown Curves
    fig_dd = go.Figure()
    fig_dd.add_trace(
        go.Scatter(
            x=dates_str,
            y=flagship_daily["drawdown_benchmark"] * 100.0,
            name="LQ45 Benchmark DD (%)",
            line=dict(color=OXIDE, width=1.8),
            fill="tozeroy",
            fillcolor="rgba(158, 58, 51, 0.08)",
            hovertemplate="Bench DD: %{y:.2f}%<extra></extra>",
        )
    )
    fig_dd.add_trace(
        go.Scatter(
            x=dates_str,
            y=flagship_daily["drawdown_net"] * 100.0,
            name="Composite Net DD (%)",
            line=dict(color=PINE, width=2.1),
            fill="tozeroy",
            fillcolor="rgba(45, 90, 76, 0.10)",
            hovertemplate="Net DD: %{y:.2f}%<extra></extra>",
        )
    )
    fig_dd.update_layout(
        title="Underwater Drawdown Profile (%)",
        xaxis_title="Trade Date",
        yaxis_title="Drawdown from Peak (%)",
    )
    _style_plotly(fig_dd, height=340)

    # 3. Tabbed Factor Quintile Charts (Q1..Q5 Return & Sharpe)
    quintile_divs: Dict[str, str] = {}
    for factor_key, label in FACTOR_LABELS.items():
        q_sub = quintile_summary_df[
            (quintile_summary_df["factor"] == factor_key)
            & (quintile_summary_df["bucket"].isin(["Q1", "Q2", "Q3", "Q4", "Q5"]))
        ].copy()
        fig_q = make_subplots(specs=[[{"secondary_y": True}]])
        fig_q.add_trace(
            go.Bar(
                x=q_sub["bucket"],
                y=q_sub["gross_ann_return"] * 100.0,
                name="Gross CAGR (%)",
                marker_color=STONE,
                hovertemplate="%{x} Gross CAGR: %{y:.2f}%<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_q.add_trace(
            go.Bar(
                x=q_sub["bucket"],
                y=q_sub["net_ann_return"] * 100.0,
                name="Net CAGR (% @ 25 bps)",
                marker_color=PINE,
                hovertemplate="%{x} Net CAGR: %{y:.2f}%<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_q.add_trace(
            go.Scatter(
                x=q_sub["bucket"],
                y=q_sub["net_sharpe"],
                name="Net Sharpe Ratio",
                mode="lines+markers",
                line=dict(color=INK, width=2.2),
                marker=dict(size=7, color=INK),
                hovertemplate="%{x} Net Sharpe: %{y:.3f}<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_q.update_layout(
            title=f"{label} — Quintile Q1 (Low) to Q5 (High)",
            barmode="group",
            hovermode="closest",
        )
        fig_q.update_yaxes(title_text="Annualized Return (%)", secondary_y=False)
        fig_q.update_yaxes(title_text="Net Sharpe Ratio", secondary_y=True)
        _style_plotly(fig_q, height=360)
        fig_q.update_layout(hovermode="closest")
        quintile_divs[factor_key] = fig_q.to_html(
            full_html=False,
            include_plotlyjs=False,
            div_id=f"chart-quintile-{factor_key}",
            config={"displayModeBar": False},
        )

    # 4. Q5 - Q1 Spread Comparison & Cumulative Spread Curves
    spread_rows = quintile_summary_df[quintile_summary_df["bucket"] == "Q5-Q1"].copy()
    spread_rows["label"] = spread_rows["factor"].map(FACTOR_LABELS)
    fig_spread_bar = make_subplots(specs=[[{"secondary_y": True}]])
    fig_spread_bar.add_trace(
        go.Bar(
            x=spread_rows["label"],
            y=spread_rows["gross_ann_return"] * 100.0,
            name="Q5-Q1 Gross Spread (%)",
            marker_color=STONE,
            hovertemplate="%{x}<br>Gross Spread: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_spread_bar.add_trace(
        go.Bar(
            x=spread_rows["label"],
            y=spread_rows["net_ann_return"] * 100.0,
            name="Q5-Q1 Net Spread (%)",
            marker_color=STEEL,
            hovertemplate="%{x}<br>Net Spread: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_spread_bar.add_trace(
        go.Scatter(
            x=spread_rows["label"],
            y=spread_rows["net_sharpe"],
            name="Net Spread Sharpe",
            mode="markers+lines",
            line=dict(color=OXIDE, width=2.0),
            marker=dict(size=8, color=OXIDE),
            hovertemplate="%{x}<br>Net Spread Sharpe: %{y:.3f}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_spread_bar.update_layout(title="Long-Short Q5 - Q1 Factor Spread (Gross vs. Net)", barmode="group")
    fig_spread_bar.update_yaxes(title_text="Annualized Spread Return (%)", secondary_y=False)
    fig_spread_bar.update_yaxes(title_text="Spread Sharpe", secondary_y=True)
    _style_plotly(fig_spread_bar, height=360)
    fig_spread_bar.update_layout(hovermode="closest")

    fig_spread_curve = go.Figure()
    factor_colors = {"composite": PINE, "momentum": STEEL, "low_vol": OCHRE, "liquidity": STONE}
    for f_key, f_lbl in FACTOR_LABELS.items():
        sub_s = spread_daily_df[spread_daily_df["factor"] == f_key]
        fig_spread_curve.add_trace(
            go.Scatter(
                x=pd.to_datetime(sub_s["trade_date"]).dt.strftime("%Y-%m-%d"),
                y=(sub_s["wealth_spread_net"] - 1.0) * 100.0,
                name=f"{f_lbl} Net Q5-Q1",
                line=dict(color=factor_colors[f_key], width=2.4 if f_key == "composite" else 1.7),
                hovertemplate=f"{f_lbl}: %{{y:+.2f}}%<extra></extra>",
            )
        )
    fig_spread_curve.add_hline(y=0.0, line_dash="dot", line_color=RULE_DARK)
    fig_spread_curve.update_layout(
        title="Cumulative Net Q5 - Q1 Long-Short Spread Return (%)",
        xaxis_title="Trade Date",
        yaxis_title="Cumulative Spread (%)",
    )
    _style_plotly(fig_spread_curve, height=360)

    # 5. Rolling 126-Day Risk Metrics
    roll_dates = pd.to_datetime(rolling_df["trade_date"]).dt.strftime("%Y-%m-%d")
    fig_roll = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            "126-Day Rolling Annualized Sharpe Ratio",
            "126-Day Rolling Annualized Volatility (%)",
            "126-Day Rolling Tracking Error (%)",
        ),
    )
    fig_roll.add_trace(
        go.Scatter(x=roll_dates, y=rolling_df["rolling_sharpe_net"], name="Composite Net Sharpe", line=dict(color=PINE, width=2.2)),
        row=1, col=1,
    )
    fig_roll.add_trace(
        go.Scatter(x=roll_dates, y=rolling_df["rolling_sharpe_bench"], name="LQ45 Bench Sharpe", line=dict(color=INK, width=1.6, dash="dot")),
        row=1, col=1,
    )
    fig_roll.add_hline(y=0.0, line_dash="dot", line_color=RULE_DARK, row=1, col=1)

    fig_roll.add_trace(
        go.Scatter(x=roll_dates, y=rolling_df["rolling_vol_net"] * 100.0, name="Composite Net Vol (%)", line=dict(color=STEEL, width=2.1)),
        row=2, col=1,
    )
    fig_roll.add_trace(
        go.Scatter(x=roll_dates, y=rolling_df["rolling_vol_bench"] * 100.0, name="LQ45 Bench Vol (%)", line=dict(color=OXIDE, width=1.7, dash="dot")),
        row=2, col=1,
    )

    fig_roll.add_trace(
        go.Scatter(x=roll_dates, y=rolling_df["rolling_tracking_error"] * 100.0, name="Tracking Error (%)", line=dict(color=OCHRE, width=2.1)),
        row=3, col=1,
    )
    fig_roll.update_yaxes(title_text="Sharpe", row=1, col=1)
    fig_roll.update_yaxes(title_text="Ann. Vol (%)", row=2, col=1)
    fig_roll.update_yaxes(title_text="TE (%)", row=3, col=1)
    _style_plotly(fig_roll, height=580)

    # 6. Macro Regime & Calendar Year Performance Bars
    fig_regime = go.Figure()
    fig_regime.add_trace(
        go.Bar(
            x=regime_df["slice_name"],
            y=regime_df["net_ann_return"] * 100.0,
            name="Composite Net CAGR (%)",
            marker_color=PINE,
            hovertemplate="%{x}<br>Composite Net: %{y:.2f}%<extra></extra>",
        )
    )
    fig_regime.add_trace(
        go.Bar(
            x=regime_df["slice_name"],
            y=regime_df["bench_ann_return"] * 100.0,
            name="LQ45 Benchmark CAGR (%)",
            marker_color=INK,
            hovertemplate="%{x}<br>Benchmark: %{y:.2f}%<extra></extra>",
        )
    )
    fig_regime.update_layout(
        title="Annualized Return by Indonesian Macro Regime",
        yaxis_title="Annualized Return (%)",
        barmode="group",
        hovermode="closest",
    )
    _style_plotly(fig_regime, height=360)
    fig_regime.update_layout(hovermode="closest")

    fig_year = go.Figure()
    fig_year.add_trace(
        go.Bar(
            x=year_df["slice_name"],
            y=year_df["net_ann_return"] * 100.0,
            name="Composite Net Return (%)",
            marker_color=PINE,
            hovertemplate="%{x}<br>Composite Net: %{y:.2f}%<extra></extra>",
        )
    )
    fig_year.add_trace(
        go.Bar(
            x=year_df["slice_name"],
            y=year_df["bench_ann_return"] * 100.0,
            name="LQ45 Benchmark Return (%)",
            marker_color=STONE,
            hovertemplate="%{x}<br>Benchmark: %{y:.2f}%<extra></extra>",
        )
    )
    fig_year.update_layout(
        title="Calendar-Year Return Comparison (2022-2025)",
        yaxis_title="Annual Return (%)",
        barmode="group",
        hovermode="closest",
    )
    _style_plotly(fig_year, height=360)
    fig_year.update_layout(hovermode="closest")

    # 7. Sector Weights & Euler Risk Contribution
    sec_plot = sector_df.copy()
    sec_plot["short_sec"] = sec_plot["sector"].map(SHORT_SECTOR_LABELS)
    fig_sector = go.Figure()
    fig_sector.add_trace(
        go.Bar(
            y=sec_plot["short_sec"],
            x=sec_plot["latest_portfolio_weight"] * 100.0,
            name="Portfolio Weight (%)",
            orientation="h",
            marker_color=PINE,
            hovertemplate="%{y}<br>Portfolio Weight: %{x:.2f}%<extra></extra>",
        )
    )
    fig_sector.add_trace(
        go.Bar(
            y=sec_plot["short_sec"],
            x=sec_plot["latest_benchmark_weight"] * 100.0,
            name="LQ45 Benchmark Weight (%)",
            orientation="h",
            marker_color=STONE,
            hovertemplate="%{y}<br>Benchmark Weight: %{x:.2f}%<extra></extra>",
        )
    )
    fig_sector.add_trace(
        go.Bar(
            y=sec_plot["short_sec"],
            x=sec_plot["risk_contribution_pct"] * 100.0,
            name="Variance Risk Share (%)",
            orientation="h",
            marker_color=STEEL,
            hovertemplate="%{y}<br>Risk Share: %{x:.2f}%<extra></extra>",
        )
    )
    fig_sector.update_layout(
        title="Sector Weight vs. Euler Variance Risk Contribution (%)",
        xaxis_title="Share (%)",
        barmode="group",
        hovermode="closest",
    )
    _style_plotly(fig_sector, height=380)
    fig_sector.update_layout(hovermode="closest")

    # 8. Transaction Cost Sensitivity (0-100 bps)
    bench_cagr_pct = float(cost_sens_df["bench_ann_return"].iloc[0]) * 100.0
    fig_cost = make_subplots(specs=[[{"secondary_y": True}]])
    fig_cost.add_trace(
        go.Scatter(
            x=cost_sens_df["cost_bps"],
            y=cost_sens_df["net_ann_return"] * 100.0,
            name="Net CAGR (%)",
            mode="lines+markers",
            line=dict(color=PINE, width=2.5),
            marker=dict(size=7, color=PINE),
            hovertemplate="Cost: %{x:.0f} bps<br>Net CAGR: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_cost.add_hline(
        y=bench_cagr_pct,
        line_dash="dot",
        line_color=OXIDE,
        annotation_text=f"LQ45 Bench ({bench_cagr_pct:.2f}%)",
        annotation_position="bottom left",
        annotation_font=dict(color=OXIDE, size=11, family="'IBM Plex Mono', monospace"),
        secondary_y=False,
    )
    fig_cost.add_trace(
        go.Scatter(
            x=cost_sens_df["cost_bps"],
            y=cost_sens_df["net_sharpe"],
            name="Net Sharpe Ratio",
            mode="lines+markers",
            line=dict(color=STEEL, width=2.2, dash="dash"),
            marker=dict(size=6, color=STEEL),
            hovertemplate="Cost: %{x:.0f} bps<br>Net Sharpe: %{y:.3f}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_cost.add_vline(
        x=25.0,
        line_dash="dash",
        line_color=INK,
        annotation_text="IDX Baseline (25 bps)",
        annotation_position="top right",
        annotation_font=dict(color=INK, size=11, family="'IBM Plex Mono', monospace"),
    )
    fig_cost.update_layout(title="One-Way Transaction Cost Sensitivity (0-100 bps)")
    fig_cost.update_xaxes(title_text="One-Way Transaction Cost + Slippage (bps)")
    fig_cost.update_yaxes(title_text="Net Annualized Return (%)", secondary_y=False)
    fig_cost.update_yaxes(title_text="Net Sharpe Ratio", secondary_y=True)
    _style_plotly(fig_cost, height=380)

    return {
        "wealth": fig_wealth.to_html(full_html=False, include_plotlyjs="cdn", div_id="chart-wealth", config={"displayModeBar": False}),
        "drawdown": fig_dd.to_html(full_html=False, include_plotlyjs=False, div_id="chart-dd", config={"displayModeBar": False}),
        **{f"q_{k}": v for k, v in quintile_divs.items()},
        "spread_bar": fig_spread_bar.to_html(full_html=False, include_plotlyjs=False, div_id="chart-spread-bar", config={"displayModeBar": False}),
        "spread_curve": fig_spread_curve.to_html(full_html=False, include_plotlyjs=False, div_id="chart-spread-curve", config={"displayModeBar": False}),
        "rolling_risk": fig_roll.to_html(full_html=False, include_plotlyjs=False, div_id="chart-rolling", config={"displayModeBar": False}),
        "regime": fig_regime.to_html(full_html=False, include_plotlyjs=False, div_id="chart-regime", config={"displayModeBar": False}),
        "year": fig_year.to_html(full_html=False, include_plotlyjs=False, div_id="chart-year", config={"displayModeBar": False}),
        "sector": fig_sector.to_html(full_html=False, include_plotlyjs=False, div_id="chart-sector", config={"displayModeBar": False}),
        "cost": fig_cost.to_html(full_html=False, include_plotlyjs=False, div_id="chart-cost", config={"displayModeBar": False}),
    }


def generate_html_report(
    flagship_res: Dict[str, Any],
    standalone_metrics: Dict[str, Dict[str, Any]],
    quintile_summary_df: pd.DataFrame,
    spread_daily_df: pd.DataFrame,
    rolling_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    year_df: pd.DataFrame,
    attribution: Dict[str, Any],
    cost_sens_df: pd.DataFrame,
    rebalance_sens_df: pd.DataFrame,
    audit_record: Dict[str, Any],
    summary: Dict[str, Any],
    html_path: Path = DEFAULT_HTML_REPORT_PATH,
) -> Path:
    """Build self-contained Swiss-editorial GitHub Pages HTML tearsheet."""
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)

    divs = _build_plotly_divs(
        flagship_daily=flagship_res["daily_df"],
        quintile_summary_df=quintile_summary_df,
        spread_daily_df=spread_daily_df,
        rolling_df=rolling_df,
        regime_df=regime_df,
        year_df=year_df,
        sector_df=attribution["sector_attribution"],
        cost_sens_df=cost_sens_df,
        summary=summary,
    )

    nm = flagship_res["net_metrics"]
    gm = flagship_res["gross_metrics"]
    bm = flagship_res["benchmark_metrics"]
    u_info = summary["universe_overview"]
    exp = attribution["weighted_exposures"]

    # Standalone & flagship comparison rows
    strategy_rows_html: List[str] = []
    comp_items = [
        ("Composite Tilted (Net 25 bps)", nm, True),
        ("Composite Tilted (Gross 0 bps)", gm, False),
        ("12-1M Momentum Tilted (Net)", standalone_metrics["momentum"]["net_metrics"], False),
        ("Low-Volatility Tilted (Net)", standalone_metrics["low_vol"]["net_metrics"], False),
        ("Liquidity Tilted (Net)", standalone_metrics["liquidity"]["net_metrics"], False),
        ("LQ45 Cap-Weighted Benchmark", bm, False),
    ]
    for label, m, highlight in comp_items:
        cls = ' class="highlight-row"' if highlight else ""
        strategy_rows_html.append(
            f"<tr{cls}>"
            f"<td>{html.escape(label)}</td>"
            f"<td class='num'>{m['annualized_return']*100:.2f}%</td>"
            f"<td class='num'>{m['annualized_volatility']*100:.2f}%</td>"
            f"<td class='num'>{m['sharpe_ratio']:.3f}</td>"
            f"<td class='num'>{m['sortino_ratio']:.3f}</td>"
            f"<td class='num'>{m['calmar_ratio']:.3f}</td>"
            f"<td class='num'>{m['max_drawdown']*100:.2f}%</td>"
            f"<td class='num'>{m['max_drawdown_duration_days']}d</td>"
            f"<td class='num'>{m['tracking_error']*100:.2f}%</td>"
            f"<td class='num'>{m['information_ratio']:.3f}</td>"
            f"<td class='num'>{m['annualized_turnover']*100:.1f}%</td>"
            f"</tr>"
        )

    # Quintile & Spread summary rows
    quintile_rows_html: List[str] = []
    for row in quintile_summary_df.to_dict(orient="records"):
        is_spread = row["bucket"] == "Q5-Q1"
        cls = ' class="highlight-row"' if is_spread else ""
        quintile_rows_html.append(
            f"<tr{cls}>"
            f"<td>{html.escape(FACTOR_LABELS[row['factor']])}</td>"
            f"<td class='mono'>{html.escape(row['bucket'])}</td>"
            f"<td class='num'>{row['gross_ann_return']*100:.2f}%</td>"
            f"<td class='num'>{row['net_ann_return']*100:.2f}%</td>"
            f"<td class='num'>{row['ann_volatility']*100:.2f}%</td>"
            f"<td class='num'>{row['gross_sharpe']:.3f}</td>"
            f"<td class='num'>{row['net_sharpe']:.3f}</td>"
            f"<td class='num'>{row['max_drawdown']*100:.2f}%</td>"
            f"<td class='num'>{row['annualized_turnover']*100:.1f}%</td>"
            f"</tr>"
        )

    # Regime & calendar-year table rows
    regime_rows_html: List[str] = []
    for row in regime_df.to_dict(orient="records"):
        regime_rows_html.append(
            f"<tr>"
            f"<td>{html.escape(row['slice_name'])}</td>"
            f"<td class='mono'>{html.escape(row['start_date'])} to {html.escape(row['end_date'])}</td>"
            f"<td class='num'>{row['trading_days']}</td>"
            f"<td class='num'>{row['net_ann_return']*100:.2f}%</td>"
            f"<td class='num'>{row['bench_ann_return']*100:.2f}%</td>"
            f"<td class='num'>{row['active_ann_return']*100:+.2f}%</td>"
            f"<td class='num'>{row['net_sharpe']:.3f}</td>"
            f"<td class='num'>{row['information_ratio']:.3f}</td>"
            f"<td class='num'>{row['net_max_drawdown']*100:.2f}%</td>"
            f"</tr>"
        )

    # Rebalance cadence rows
    reb_rows_html: List[str] = []
    for row in rebalance_sens_df.to_dict(orient="records"):
        cls = ' class="highlight-row"' if row["rebalance"] == "monthly" else ""
        reb_rows_html.append(
            f"<tr{cls}>"
            f"<td class='mono'>{html.escape(row['rebalance'].title())}</td>"
            f"<td class='num'>{row['gross_ann_return']*100:.2f}%</td>"
            f"<td class='num'>{row['net_ann_return']*100:.2f}%</td>"
            f"<td class='num'>{row['net_ann_vol']*100:.2f}%</td>"
            f"<td class='num'>{row['net_sharpe']:.3f}</td>"
            f"<td class='num'>{row['information_ratio']:.3f}</td>"
            f"<td class='num'>{row['annualized_turnover']*100:.1f}%</td>"
            f"<td class='num'>{row['annualized_cost_drag_bps']:.1f} bps</td>"
            f"</tr>"
        )

    # Latest holdings rows (Top 10 + Bottom 5 Active)
    holdings_rows_html: List[str] = []
    for row in attribution["top_holdings"]:
        holdings_rows_html.append(
            f"<tr>"
            f"<td class='mono'>{html.escape(row['ticker'])}</td>"
            f"<td>{html.escape(row['sector'])}</td>"
            f"<td class='mono'>{html.escape(row['liquidity_tier'])}</td>"
            f"<td class='num'>{row['portfolio_weight']*100:.2f}%</td>"
            f"<td class='num'>{row['benchmark_weight']*100:.2f}%</td>"
            f"<td class='num'>{row['active_weight']*100:+.2f}%</td>"
            f"<td class='num'>{row['z_composite']:+.2f}</td>"
            f"<td class='num'>{row['z_momentum']:+.2f}</td>"
            f"<td class='num'>{row['z_low_vol']:+.2f}</td>"
            f"<td class='num'>{row['z_liquidity']:+.2f}</td>"
            f"</tr>"
        )

    # Audit row
    audit_row_html = (
        f"<tr>"
        f"<td class='num'>{audit_record['raw_price_rows']:,}</td>"
        f"<td class='num'>{audit_record['duplicates_removed']:,}</td>"
        f"<td class='num'>{audit_record['unreferenced_tickers_removed']:,}</td>"
        f"<td class='num'>{audit_record['invalid_ohlc_removed']:,}</td>"
        f"<td class='num'>{audit_record['invalid_volume_removed']:,}</td>"
        f"<td class='num'>{audit_record['clean_rows_retained']:,}</td>"
        f"<td class='num'>{audit_record['clean_retention_pct']:.2f}%</td>"
        f"</tr>"
    )

    active_cagr_pp = (nm["annualized_return"] - bm["annualized_return"]) * 100.0
    breakeven_row = cost_sens_df[cost_sens_df["excess_ann_return"] > 0.0]
    max_positive_bps = float(breakeven_row["cost_bps"].max()) if not breakeven_row.empty else 0.0

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>03 · IDX LQ45 Quantitative Factor &amp; Portfolio Risk Engine</title>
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
    --steel: {STEEL};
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
    gap: 1.15rem;
    flex-wrap: wrap;
    font-size: 0.82rem;
  }}
  .navlinks a {{
    color: var(--muted);
    text-decoration: none;
    font-weight: 500;
  }}
  .navlinks a:hover {{
    color: var(--text);
    text-decoration: underline;
    text-underline-offset: 4px;
  }}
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
    max-width: 980px;
  }}
  .summary-banner {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 2px solid var(--accent);
    padding: 0.88rem 1.15rem;
    margin-bottom: 1.05rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    font-variant-numeric: tabular-nums;
  }}
  .tag-mono {{
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 0.18rem 0.5rem;
    border: 1px solid var(--border-strong);
    color: var(--text);
    background: var(--bg);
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
  .kpi-cell:last-child {{ border-right: none; }}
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
  section {{ margin-top: 2.2rem; }}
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
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 0.95rem 1.05rem;
    min-width: 0;
    overflow: hidden;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1rem;
    margin-bottom: 1rem;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.81rem;
    font-variant-numeric: tabular-nums;
    border-top: 1.5px solid var(--border-strong);
    border-bottom: 1.5px solid var(--border-strong);
  }}
  th, td {{
    padding: 0.48rem 0.54rem;
    border-bottom: 1px solid var(--grid);
    text-align: left;
  }}
  th {{
    font-family: var(--font-mono);
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    border-bottom: 1px solid var(--border-strong);
  }}
  td.num, th.num {{
    text-align: right;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
  }}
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
  .q-panel {{
    visibility: hidden;
    height: 0;
    overflow: hidden;
  }}
  .q-panel.active {{
    visibility: visible;
    height: auto;
    overflow: visible;
  }}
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
    .grid-2 {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<nav class="topnav">
  <div class="topnav-inner">
    <div class="brand">03 · IDX LQ45 Quantitative Factor &amp; Risk Engine</div>
    <div class="navlinks">
      <a href="#summary">Summary</a>
      <a href="#wealth">Wealth &amp; Drawdown</a>
      <a href="#factors">Factor Quintiles</a>
      <a href="#risk-regimes">Rolling Risk &amp; Regimes</a>
      <a href="#attribution">Attribution &amp; Cost</a>
      <a href="#audit">Data Audit</a>
    </div>
  </div>
</nav>

<main class="container">
  <section id="summary" style="margin-top: 0;">
    <h1>IDX LQ45 Quantitative Factor &amp; Portfolio Risk Tearsheet</h1>
    <div class="subtitle">
      Point-in-time DuckDB factor warehouse (strict <code>t-1</code> lags, ADTV &ge; Rp 5,00 M screen, 5th/95th winsorization), composite 40/35/25 tilting, and IDR transaction-cost backtesting across 45 IDX blue-chip constituents.
    </div>

    <div class="summary-banner">
      <div>
        <span class="tag-mono">Composite · Monthly · 25 bps</span>
        <strong style="margin-left: 0.65rem;">Net CAGR <span class="mono">{nm['annualized_return']*100:.2f}%</span></strong>
        <span style="color: var(--muted); margin-left: 0.45rem;">
          (<span class="mono">{active_cagr_pp:+.2f} pp</span> vs. LQ45 Benchmark <span class="mono">{bm['annualized_return']*100:.2f}%</span> · Info Ratio <span class="mono">{nm['information_ratio']:.3f}</span>)
        </span>
      </div>
      <div>
        Ending NAV: <strong class="mono">{format_idr(nm['final_nav_idr'])}</strong> ·
        Held: <strong class="mono">{attribution['held_count']}</strong> (Eff. N <span class="mono">{attribution['effective_n']:.1f}</span>)
      </div>
    </div>

    <div class="kpi-strip">
      <div class="kpi-cell">
        <div class="kpi-label">Net CAGR (25 bps)</div>
        <div class="kpi-value">{nm['annualized_return']*100:.2f}%</div>
        <div class="kpi-sub">Gross <span class="mono">{gm['annualized_return']*100:.2f}%</span> · Bench <span class="mono">{bm['annualized_return']*100:.2f}%</span></div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Net Sharpe / IR</div>
        <div class="kpi-value">{nm['sharpe_ratio']:.3f}</div>
        <div class="kpi-sub">IR <span class="mono">{nm['information_ratio']:.3f}</span> · Bench Sharpe <span class="mono">{bm['sharpe_ratio']:.3f}</span></div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Max Drawdown</div>
        <div class="kpi-value">{nm['max_drawdown']*100:.2f}%</div>
        <div class="kpi-sub">Dur <span class="mono">{nm['max_drawdown_duration_days']}d</span> · Bench <span class="mono">{bm['max_drawdown']*100:.2f}%</span></div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Turnover &amp; Cost Drag</div>
        <div class="kpi-value">{nm['annualized_turnover']*100:.1f}%</div>
        <div class="kpi-sub"><span class="mono">{nm['annualized_cost_drag_bps']:.1f} bps/yr</span> · Cum <span class="mono">{format_idr(nm['cumulative_cost_idr'])}</span></div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Investable Panel</div>
        <div class="kpi-value">{u_info['live_trading_days']:,}d</div>
        <div class="kpi-sub"><span class="mono">{u_info['constituents']}</span> stocks · <span class="mono">{audit_record['clean_retention_pct']:.2f}%</span> staging clean</div>
      </div>
    </div>
  </section>

  <section id="wealth">
    <h2>1. Cumulative Wealth &amp; Underwater Drawdown Curves</h2>
    <div class="section-desc">
      Live backtest span ({u_info['live_start_date']} to {u_info['live_end_date']}) after 252-day lookback warmup, starting at Rp 100,00 M NAV with 15% single-constituent weight cap.
    </div>
    <div class="grid-2">
      <div class="card">{divs['wealth']}</div>
      <div class="card">{divs['drawdown']}</div>
    </div>
    <div class="card" style="overflow-x: auto;">
      <table>
        <thead>
          <tr>
            <th>Strategy (Monthly Rebalance)</th>
            <th class="num">CAGR</th><th class="num">Ann. Vol</th><th class="num">Sharpe</th>
            <th class="num">Sortino</th><th class="num">Calmar</th><th class="num">Max DD</th>
            <th class="num">DD Dur</th><th class="num">TE</th><th class="num">Info Ratio</th>
            <th class="num">Turnover</th>
          </tr>
        </thead>
        <tbody>{''.join(strategy_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <section id="factors">
    <h2>2. Factor Quintile Decomposition &amp; Q5 - Q1 Spreads</h2>
    <div class="section-desc">
      Cross-sectional quintiles assigned daily from point-in-time winsorized z-scores (Q1 = lowest factor exposure, Q5 = highest), evaluated with monthly rebalancing and 25 bps one-way IDX costs.
    </div>
    <div class="tab-bar">
      {''.join(
          f'<button class="tab-btn{" active" if i == 0 else ""}" data-target="qpanel-{fk}" data-chart="chart-quintile-{fk}">{lbl}</button>'
          for i, (fk, lbl) in enumerate(FACTOR_LABELS.items())
      )}
    </div>
    {''.join(
        f'<div id="qpanel-{fk}" class="q-panel{" active" if i == 0 else ""}"><div class="card" style="margin-bottom: 1rem;">{divs["q_" + fk]}</div></div>'
        for i, fk in enumerate(FACTOR_LABELS.keys())
    )}
    <div class="grid-2">
      <div class="card">{divs['spread_bar']}</div>
      <div class="card">{divs['spread_curve']}</div>
    </div>
    <div class="card" style="overflow-x: auto;">
      <table>
        <thead>
          <tr>
            <th>Factor</th><th>Bucket</th><th class="num">Gross CAGR</th><th class="num">Net CAGR</th>
            <th class="num">Ann. Vol</th><th class="num">Gross Sharpe</th><th class="num">Net Sharpe</th>
            <th class="num">Max DD</th><th class="num">Turnover p.a.</th>
          </tr>
        </thead>
        <tbody>{''.join(quintile_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <section id="risk-regimes">
    <h2>3. Rolling Risk Metrics &amp; Indonesian Macro Regimes</h2>
    <div class="section-desc">
      126-day (6-month) rolling risk diagnostics alongside sub-period attribution across Indonesian monetary and election regimes (BI rate benchmark rf = 5.5% p.a.).
    </div>
    <div class="card" style="margin-bottom: 1rem;">{divs['rolling_risk']}</div>
    <div class="grid-2">
      <div class="card">{divs['regime']}</div>
      <div class="card">{divs['year']}</div>
    </div>
    <div class="card" style="overflow-x: auto;">
      <table>
        <thead>
          <tr>
            <th>Macro Regime</th><th>Window</th><th class="num">Days</th>
            <th class="num">Net CAGR</th><th class="num">Bench CAGR</th><th class="num">Active</th>
            <th class="num">Net Sharpe</th><th class="num">Info Ratio</th><th class="num">Net Max DD</th>
          </tr>
        </thead>
        <tbody>{''.join(regime_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <section id="attribution">
    <h2>4. Sector Risk Attribution, Cost Sensitivity &amp; Holdings Snapshot</h2>
    <div class="section-desc">
      Euler variance risk decomposition across the 6 IDX sectors, transaction cost break-even sweep (positive excess return up to {max_positive_bps:.0f} bps one-way), rebalance cadence comparison, and latest rebalance snapshot ({attribution['as_of_date']}).
    </div>
    <div class="grid-2">
      <div class="card">{divs['sector']}</div>
      <div class="card">{divs['cost']}</div>
    </div>
    <div class="grid-2">
      <div class="card" style="overflow-x: auto;">
        <div class="kpi-label" style="margin-bottom: 0.5rem;">Rebalance Cadence Sensitivity (Composite Tilted, 25 bps)</div>
        <table>
          <thead>
            <tr>
              <th>Cadence</th><th class="num">Gross</th><th class="num">Net</th>
              <th class="num">Vol</th><th class="num">Sharpe</th><th class="num">IR</th>
              <th class="num">Turnover</th><th class="num">Cost Drag</th>
            </tr>
          </thead>
          <tbody>{''.join(reb_rows_html)}</tbody>
        </table>
      </div>
      <div class="card">
        <div class="kpi-label" style="margin-bottom: 0.5rem;">Latest Portfolio Risk &amp; Factor Profile ({attribution['as_of_date']})</div>
        <table>
          <tbody>
            <tr><td>Held Constituents / Effective N</td><td class="num">{attribution['held_count']} / {attribution['effective_n']:.1f}</td></tr>
            <tr><td>Herfindahl-Hirschman Index (HHI)</td><td class="num">{attribution['hhi']:.4f}</td></tr>
            <tr><td>Weighted Composite Z-Score</td><td class="num">{exp['z_composite']:+.3f}</td></tr>
            <tr><td>Weighted 12-1M Momentum Z-Score</td><td class="num">{exp['z_momentum']:+.3f}</td></tr>
            <tr><td>Weighted Low-Volatility Z-Score</td><td class="num">{exp['z_low_vol']:+.3f}</td></tr>
            <tr><td>Weighted Liquidity Z-Score</td><td class="num">{exp['z_liquidity']:+.3f}</td></tr>
            <tr><td>Ex-Post Covariance Vol (Ann.)</td><td class="num">{attribution['annualized_ex_post_cov_vol']*100:.2f}%</td></tr>
          </tbody>
        </table>
      </div>
    </div>
    <div class="card" style="overflow-x: auto;">
      <div class="kpi-label" style="margin-bottom: 0.5rem;">Top-10 Portfolio Holdings ({attribution['as_of_date']})</div>
      <table>
        <thead>
          <tr>
            <th>Ticker</th><th>Sector</th><th>Liquidity Tier</th>
            <th class="num">Port Wt</th><th class="num">Bench Wt</th><th class="num">Active Wt</th>
            <th class="num">z_comp</th><th class="num">z_mom</th><th class="num">z_low_vol</th><th class="num">z_liq</th>
          </tr>
        </thead>
        <tbody>{''.join(holdings_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <section id="audit">
    <h2>5. Point-in-Time Warehouse Data Quality Audit</h2>
    <div class="section-desc">
      Staging rules in <code>sql/01_staging_cleaning.sql</code> deduplicate <code>(trade_date, ticker)</code>, filter invalid OHLC or negative volumes, drop unreferenced tickers, and enforce an ADTV &ge; Rp 5,00 M trailing liquidity screen in <code>sql/02_intermediate_features.sql</code>.
    </div>
    <div class="card" style="overflow-x: auto;">
      <table>
        <thead>
          <tr>
            <th class="num">Raw Price Rows</th><th class="num">Duplicates Removed</th>
            <th class="num">Unknown Tickers</th><th class="num">Invalid OHLC</th>
            <th class="num">Negative Volume</th><th class="num">Clean Retained</th>
            <th class="num">Retention %</th>
          </tr>
        </thead>
        <tbody>{audit_row_html}</tbody>
      </table>
    </div>
  </section>

  <footer>
    Deterministic IDX LQ45 simulation (<code>SEED = 42</code>, 45 constituents across 6 Indonesian sectors, 25 bps one-way IDX brokerage + levy + slippage baseline). Generated by <code>src/reporting.py</code>.
  </footer>
</main>

<script>
  document.querySelectorAll('.tab-btn').forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      document.querySelectorAll('.tab-btn').forEach(function(b) {{ b.classList.remove('active'); }});
      document.querySelectorAll('.q-panel').forEach(function(p) {{ p.classList.remove('active'); }});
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
    flagship_res: Dict[str, Any],
    quintile_summary_df: pd.DataFrame,
    rolling_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    attribution: Dict[str, Any],
    cost_sens_df: pd.DataFrame,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
) -> Dict[str, Path]:
    """Export 4 high-DPI Swiss-editorial Matplotlib figures into assets/ for README embedding."""
    _configure_matplotlib()
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    daily = flagship_res["daily_df"].copy()
    dates = pd.to_datetime(daily["trade_date"])

    # 1. wealth_drawdown_curves.png
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.6, 7.2), dpi=220, facecolor=BG_PAPER, sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})
    ax1.plot(dates, daily["nav_gross_idr"] / 1e9, color=STEEL, lw=1.6, ls="--", label="Composite Gross (0 bps)")
    ax1.plot(dates, daily["nav_net_idr"] / 1e9, color=PINE, lw=2.3, label="Composite Net (25 bps)")
    ax1.plot(dates, daily["nav_benchmark_idr"] / 1e9, color=INK, lw=1.8, label="LQ45 Benchmark")
    ax1.set_title("Cumulative NAV (Start = Rp 100,00 M) & Underwater Drawdown Profile", fontweight="bold", pad=10)
    ax1.set_ylabel("Portfolio NAV (Rp Miliar)")
    ax1.grid(True, alpha=0.85)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8.8)

    ax2.plot(dates, daily["drawdown_benchmark"] * 100.0, color=OXIDE, lw=1.6, label="LQ45 Benchmark DD (%)")
    ax2.fill_between(dates, daily["drawdown_benchmark"] * 100.0, 0.0, color=OXIDE, alpha=0.10)
    ax2.plot(dates, daily["drawdown_net"] * 100.0, color=PINE, lw=1.9, label="Composite Net DD (%)")
    ax2.fill_between(dates, daily["drawdown_net"] * 100.0, 0.0, color=PINE, alpha=0.12)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Trade Date")
    ax2.grid(True, alpha=0.85)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8.8, loc="lower left")

    fig.tight_layout(pad=1.4)
    p_wealth = assets_dir / "wealth_drawdown_curves.png"
    fig.savefig(p_wealth, dpi=220, facecolor=BG_PAPER)
    plt.close(fig)

    # 2. factor_quintiles_spread.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=220, facecolor=BG_PAPER)
    comp_q = quintile_summary_df[
        (quintile_summary_df["factor"] == "composite")
        & (quintile_summary_df["bucket"].isin(["Q1", "Q2", "Q3", "Q4", "Q5"]))
    ]
    x_q = np.arange(len(comp_q))
    w = 0.36
    ax1.bar(x_q - w / 2, comp_q["gross_ann_return"] * 100.0, width=w, color=STONE, label="Gross CAGR (%)")
    ax1.bar(x_q + w / 2, comp_q["net_ann_return"] * 100.0, width=w, color=PINE, label="Net CAGR (25 bps)")
    ax1.set_xticks(x_q)
    ax1.set_xticklabels(comp_q["bucket"])
    ax1.set_ylabel("Annualized Return (%)")
    ax1.set_title("Composite Factor Quintiles (Q1 Low to Q5 High)", fontweight="bold", pad=10)
    ax1.grid(True, axis="y", alpha=0.85)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8.5, loc="upper left")

    ax1_r = ax1.twinx()
    ax1_r.plot(x_q, comp_q["net_sharpe"], color=INK, marker="o", lw=2.0, label="Net Sharpe")
    ax1_r.set_ylabel("Net Sharpe Ratio")
    ax1_r.spines["top"].set_visible(False)

    sp = quintile_summary_df[quintile_summary_df["bucket"] == "Q5-Q1"].copy()
    x_s = np.arange(len(sp))
    ax2.bar(x_s - w / 2, sp["gross_ann_return"] * 100.0, width=w, color=STONE, label="Gross Q5-Q1 (%)")
    ax2.bar(x_s + w / 2, sp["net_ann_return"] * 100.0, width=w, color=STEEL, label="Net Q5-Q1 (%)")
    ax2.axhline(0.0, color=RULE_DARK, lw=1.0)
    ax2.set_xticks(x_s)
    ax2.set_xticklabels([FACTOR_LABELS[f].split(" ")[0] for f in sp["factor"]], fontsize=9)
    ax2.set_ylabel("Annualized Spread Return (%)")
    ax2.set_title("Long-Short Q5 - Q1 Factor Spreads", fontweight="bold", pad=10)
    ax2.grid(True, axis="y", alpha=0.85)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8.5)

    fig.tight_layout(pad=1.6)
    p_fac = assets_dir / "factor_quintiles_spread.png"
    fig.savefig(p_fac, dpi=220, facecolor=BG_PAPER)
    plt.close(fig)

    # 3. rolling_risk_and_regimes.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9), dpi=220, facecolor=BG_PAPER)
    r_dates = pd.to_datetime(rolling_df["trade_date"])
    ax1.plot(r_dates, rolling_df["rolling_sharpe_net"], color=PINE, lw=2.0, label="Composite Net Sharpe")
    ax1.plot(r_dates, rolling_df["rolling_sharpe_bench"], color=INK, lw=1.5, ls="--", label="LQ45 Bench Sharpe")
    ax1.axhline(0.0, color=RULE_DARK, lw=1.0)
    ax1.set_title("126-Day Rolling Annualized Sharpe Ratio", fontweight="bold", pad=10)
    ax1.set_ylabel("Rolling Sharpe (rf = 5.5%)")
    ax1.set_xlabel("Trade Date")
    ax1.grid(True, alpha=0.85)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8.5)

    x_reg = np.arange(len(regime_df))
    ax2.bar(x_reg - w / 2, regime_df["net_ann_return"] * 100.0, width=w, color=PINE, label="Composite Net CAGR")
    ax2.bar(x_reg + w / 2, regime_df["bench_ann_return"] * 100.0, width=w, color=INK, label="LQ45 Bench CAGR")
    ax2.axhline(0.0, color=RULE_DARK, lw=1.0)
    ax2.set_xticks(x_reg)
    ax2.set_xticklabels([s.replace(" & ", "\n& ") for s in regime_df["slice_name"]], fontsize=8)
    ax2.set_ylabel("Annualized Return (%)")
    ax2.set_title("Performance Across Indonesian Macro Regimes", fontweight="bold", pad=10)
    ax2.grid(True, axis="y", alpha=0.85)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8.5)

    fig.tight_layout(pad=1.6)
    p_roll = assets_dir / "rolling_risk_and_regimes.png"
    fig.savefig(p_roll, dpi=220, facecolor=BG_PAPER)
    plt.close(fig)

    # 4. sector_attribution_and_cost_sensitivity.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9), dpi=220, facecolor=BG_PAPER)
    sec_df = attribution["sector_attribution"].iloc[::-1]
    y_sec = np.arange(len(sec_df))
    h = 0.27
    ax1.barh(y_sec + h, sec_df["latest_portfolio_weight"] * 100.0, height=h, color=PINE, label="Portfolio Wt (%)")
    ax1.barh(y_sec, sec_df["latest_benchmark_weight"] * 100.0, height=h, color=STONE, label="Benchmark Wt (%)")
    ax1.barh(y_sec - h, sec_df["risk_contribution_pct"] * 100.0, height=h, color=STEEL, label="Risk Share (%)")
    ax1.set_yticks(y_sec)
    ax1.set_yticklabels([SHORT_SECTOR_LABELS[s] for s in sec_df["sector"]], fontsize=8.5)
    ax1.set_xlabel("Share (%)")
    ax1.set_title("Sector Weight vs. Variance Risk Contribution", fontweight="bold", pad=10)
    ax1.grid(True, axis="x", alpha=0.85)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8)

    bench_cagr_pct = float(cost_sens_df["bench_ann_return"].iloc[0]) * 100.0
    ax2.plot(cost_sens_df["cost_bps"], cost_sens_df["net_ann_return"] * 100.0, color=PINE, marker="o", lw=2.2, label="Composite Net CAGR (%)")
    ax2.axhline(bench_cagr_pct, color=OXIDE, ls=":", lw=1.8, label=f"LQ45 Bench ({bench_cagr_pct:.2f}%)")
    ax2.axvline(25.0, color=INK, ls="--", lw=1.4, label="IDX Baseline (25 bps)")
    ax2.set_xlabel("One-Way Transaction Cost + Slippage (bps)")
    ax2.set_ylabel("Net Annualized Return (%)", color=PINE)
    ax2.tick_params(axis="y", labelcolor=PINE)
    ax2.set_title("Transaction Cost Sensitivity (0-100 bps)", fontweight="bold", pad=10)
    ax2.grid(True, alpha=0.85)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(cost_sens_df["cost_bps"], cost_sens_df["net_sharpe"], color=STEEL, ls="--", marker="s", ms=4.5, lw=1.8, label="Net Sharpe")
    ax2_r.set_ylabel("Net Sharpe Ratio", color=STEEL)
    ax2_r.tick_params(axis="y", labelcolor=STEEL)
    ax2_r.spines["top"].set_visible(False)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor=SURFACE, edgecolor=RULE, fontsize=8)

    fig.tight_layout(pad=1.6)
    p_attr = assets_dir / "sector_attribution_and_cost_sensitivity.png"
    fig.savefig(p_attr, dpi=220, facecolor=BG_PAPER)
    plt.close(fig)

    return {
        "wealth_drawdown_curves": p_wealth,
        "factor_quintiles_spread": p_fac,
        "rolling_risk_and_regimes": p_roll,
        "sector_attribution_and_cost_sensitivity": p_attr,
    }


def generate_all_reports(
    flagship_res: Dict[str, Any],
    standalone_metrics: Dict[str, Dict[str, Any]],
    quintile_summary_df: pd.DataFrame,
    spread_daily_df: pd.DataFrame,
    rolling_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    year_df: pd.DataFrame,
    attribution: Dict[str, Any],
    cost_sens_df: pd.DataFrame,
    rebalance_sens_df: pd.DataFrame,
    audit_record: Dict[str, Any],
    summary: Dict[str, Any],
    html_path: Path = DEFAULT_HTML_REPORT_PATH,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
) -> Dict[str, Path]:
    """Generate the GitHub Pages interactive HTML tearsheet and 4 high-DPI README PNGs."""
    out_html = generate_html_report(
        flagship_res=flagship_res,
        standalone_metrics=standalone_metrics,
        quintile_summary_df=quintile_summary_df,
        spread_daily_df=spread_daily_df,
        rolling_df=rolling_df,
        regime_df=regime_df,
        year_df=year_df,
        attribution=attribution,
        cost_sens_df=cost_sens_df,
        rebalance_sens_df=rebalance_sens_df,
        audit_record=audit_record,
        summary=summary,
        html_path=html_path,
    )
    png_paths = export_static_pngs(
        flagship_res=flagship_res,
        quintile_summary_df=quintile_summary_df,
        rolling_df=rolling_df,
        regime_df=regime_df,
        attribution=attribution,
        cost_sens_df=cost_sens_df,
        assets_dir=assets_dir,
    )
    return {"html_report": out_html, **png_paths}
