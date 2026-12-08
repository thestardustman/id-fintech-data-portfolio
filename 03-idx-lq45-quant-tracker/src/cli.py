"""CLI backtester and holdings/risk inspector for the IDX LQ45 Factor Engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Sequence

import duckdb
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.backtest import (
    DEFAULT_COST_BPS,
    DEFAULT_INITIAL_NAV_IDR,
    DEFAULT_TILT_STRENGTH,
    compute_regime_performance,
    compute_sector_and_holdings_attribution,
    run_backtest,
)
from src.contracts import FACTORS, PORTFOLIO_MODES, REBALANCE_CADENCES
from src.data_generator import format_idr

DEFAULT_DB_PATH = PROJECT_DIR / "data" / "idx_lq45_quant.duckdb"


def load_factor_panel(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load mart_factor_panel from the DuckDB warehouse."""
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(
            f"DuckDB warehouse not found at {db_path}. Run `python -m src.pipeline` first."
        )
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        panel_df = con.execute("SELECT * FROM mart_factor_panel ORDER BY trade_date ASC, ticker ASC").fetchdf()
    finally:
        con.close()
    return panel_df


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="IDX LQ45 Quantitative Factor & Portfolio Risk Engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. Backtest subcommand
    p_bt = sub.add_parser("backtest", help="Run a factor portfolio backtest")
    p_bt.add_argument("--factor", choices=FACTORS, default="composite")
    p_bt.add_argument("--mode", choices=PORTFOLIO_MODES, default="tilted")
    p_bt.add_argument("--rebalance", choices=REBALANCE_CADENCES, default="monthly")
    p_bt.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    p_bt.add_argument("--top-k", type=int, default=None)
    p_bt.add_argument("--tilt-strength", type=float, default=DEFAULT_TILT_STRENGTH)
    p_bt.add_argument("--initial-nav-idr", type=float, default=DEFAULT_INITIAL_NAV_IDR)
    p_bt.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p_bt.add_argument("--json", action="store_true", help="Output backtest metrics as JSON")

    # 2. Inspect subcommand
    p_ins = sub.add_parser("inspect", help="Inspect top/bottom holdings, factor exposures, and sector risk")
    p_ins.add_argument("--factor", choices=FACTORS, default="composite")
    p_ins.add_argument("--mode", choices=("tilted", "top-k", "quintile-long"), default="tilted")
    p_ins.add_argument("--rebalance", choices=REBALANCE_CADENCES, default="monthly")
    p_ins.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS)
    p_ins.add_argument("--top-k", type=int, default=None)
    p_ins.add_argument("--tilt-strength", type=float, default=DEFAULT_TILT_STRENGTH)
    p_ins.add_argument("--as-of", type=str, default=None, help="Rebalance snapshot date YYYY-MM-DD")
    p_ins.add_argument("--n-holdings", type=int, default=10)
    p_ins.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p_ins.add_argument("--json", action="store_true", help="Output inspection report as JSON")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    panel_df = load_factor_panel(args.db)

    if args.command == "backtest":
        res = run_backtest(
            panel_df,
            factor=args.factor,
            mode=args.mode,
            rebalance=args.rebalance,
            cost_bps=args.cost_bps,
            top_k=args.top_k,
            tilt_strength=args.tilt_strength,
            initial_nav_idr=args.initial_nav_idr,
        )
        regime_df, year_df = compute_regime_performance(res["daily_df"])
        payload: Dict[str, Any] = {
            "config": res["config"],
            "net_metrics": res["net_metrics"],
            "gross_metrics": res["gross_metrics"],
            "benchmark_metrics": res["benchmark_metrics"],
            "regime_performance": regime_df.to_dict(orient="records"),
            "yearly_performance": year_df.to_dict(orient="records"),
        }
        if args.json:
            print(json.dumps(payload, indent=2, default=str, allow_nan=False))
            return 0

        nm = res["net_metrics"]
        gm = res["gross_metrics"]
        bm = res["benchmark_metrics"]
        print("=== IDX LQ45 Factor Backtest ===")
        print(
            f"Config           : factor={args.factor} | mode={args.mode} | "
            f"rebalance={args.rebalance} | cost={args.cost_bps:.1f} bps"
        )
        if args.top_k is not None:
            print(f"Top-K Constraint : {args.top_k} constituents")
        print(
            f"Window           : {res['daily_df']['trade_date'].iloc[0]} to "
            f"{res['daily_df']['trade_date'].iloc[-1]} ({nm['trading_days']:,} days)"
        )
        print(
            f"Net CAGR / Vol   : {nm['annualized_return'] * 100:.2f}% / {nm['annualized_volatility'] * 100:.2f}% "
            f"(Gross CAGR: {gm['annualized_return'] * 100:.2f}% | Bench CAGR: {bm['annualized_return'] * 100:.2f}%)"
        )
        print(
            f"Sharpe / Sortino : {nm['sharpe_ratio']:.3f} / {nm['sortino_ratio']:.3f} "
            f"(Bench Sharpe: {bm['sharpe_ratio']:.3f})"
        )
        print(
            f"Max DD / Calmar  : {nm['max_drawdown'] * 100:.2f}% ({nm['max_drawdown_duration_days']}d) / "
            f"{nm['calmar_ratio']:.3f}"
        )
        print(
            f"TE / Info Ratio  : {nm['tracking_error'] * 100:.2f}% / {nm['information_ratio']:.3f} "
            f"(Monthly Hit Rate: {nm['monthly_hit_rate_vs_bench'] * 100:.1f}%)"
        )
        print(
            f"Turnover / Cost  : {nm['annualized_turnover'] * 100:.1f}% p.a. | "
            f"Drag={nm['annualized_cost_drag_bps']:.1f} bps/yr | Cum Cost={format_idr(nm['cumulative_cost_idr'])}"
        )
        print(f"Ending NAV       : {format_idr(nm['final_nav_idr'])} (Start: {format_idr(args.initial_nav_idr)})")
        return 0

    if args.command == "inspect":
        res = run_backtest(
            panel_df,
            factor=args.factor,
            mode=args.mode,
            rebalance=args.rebalance,
            cost_bps=args.cost_bps,
            top_k=args.top_k,
            tilt_strength=args.tilt_strength,
        )
        attr = compute_sector_and_holdings_attribution(
            panel_df,
            res["holdings_df"],
            as_of_date=args.as_of,
            top_n=max(1, int(args.n_holdings)),
        )
        payload = {
            "config": res["config"],
            "as_of_date": attr["as_of_date"],
            "held_count": attr["held_count"],
            "hhi": attr["hhi"],
            "effective_n": attr["effective_n"],
            "annualized_ex_post_cov_vol": attr["annualized_ex_post_cov_vol"],
            "weighted_exposures": attr["weighted_exposures"],
            "sector_attribution": attr["sector_attribution"].to_dict(orient="records"),
            "top_holdings": attr["top_holdings"],
            "bottom_active_holdings": attr["bottom_active_holdings"],
        }
        if args.json:
            print(json.dumps(payload, indent=2, default=str, allow_nan=False))
            return 0

        exp = attr["weighted_exposures"]
        print("=== IDX LQ45 Portfolio Holdings & Risk Inspection ===")
        print(
            f"Snapshot Date    : {attr['as_of_date']} | Held={attr['held_count']} | "
            f"Effective N={attr['effective_n']:.1f} | HHI={attr['hhi']:.4f} | "
            f"Cov Vol={attr['annualized_ex_post_cov_vol'] * 100:.2f}%"
        )
        print(
            f"Factor Exposures : z_comp={exp['z_composite']:+.2f} | z_mom={exp['z_momentum']:+.2f} | "
            f"z_low_vol={exp['z_low_vol']:+.2f} | z_liq={exp['z_liquidity']:+.2f}"
        )
        print("\nTop Portfolio Holdings:")
        for row in attr["top_holdings"]:
            print(
                f"  {row['ticker']} | {row['sector']:29s} | W={row['portfolio_weight']*100:5.2f}% | "
                f"Bench={row['benchmark_weight']*100:5.2f}% | Active={row['active_weight']*100:+5.2f}% | "
                f"z_comp={row['z_composite']:+.2f}"
            )
        print("\nBottom Active Weights (Underweights):")
        for row in attr["bottom_active_holdings"]:
            print(
                f"  {row['ticker']} | {row['sector']:29s} | W={row['portfolio_weight']*100:5.2f}% | "
                f"Bench={row['benchmark_weight']*100:5.2f}% | Active={row['active_weight']*100:+5.2f}% | "
                f"z_comp={row['z_composite']:+.2f}"
            )
        print("\nSector Weights & Variance Risk Contribution:")
        for row in attr["sector_attribution"].to_dict(orient="records"):
            print(
                f"  {row['sector']:29s} | Port={row['latest_portfolio_weight']*100:5.2f}% | "
                f"Bench={row['latest_benchmark_weight']*100:5.2f}% | "
                f"Active={row['latest_active_weight']*100:+5.2f}% | "
                f"RiskContrib={row['risk_contribution_pct']*100:5.2f}%"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
