"""End-to-end IDX LQ45 DuckDB factor warehouse, risk backtester, and tearsheet pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import duckdb

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.backtest import (
    DEFAULT_COST_BPS,
    DEFAULT_INITIAL_NAV_IDR,
    DEFAULT_TILT_STRENGTH,
    compute_regime_performance,
    compute_rolling_metrics,
    compute_sector_and_holdings_attribution,
    run_backtest,
    run_cost_sensitivity,
    run_quintile_analysis,
    run_rebalance_sensitivity,
)
from src.contracts import (
    validate_clean_benchmark,
    validate_clean_metadata,
    validate_clean_prices,
    validate_factor_mart,
)
from src.data_generator import SEED, format_idr, load_or_generate_market_data
from src.reporting import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_HTML_REPORT_PATH,
    generate_all_reports,
)

SQL_DIR = PROJECT_DIR / "sql"
DATA_DIR = PROJECT_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "idx_lq45_quant.duckdb"
DEFAULT_SUMMARY_PATH = DATA_DIR / "backtest_summary.json"

SQL_FILES = (
    "01_staging_cleaning.sql",
    "02_intermediate_features.sql",
    "03_marts_factor_returns.sql",
)


def _execute_sql_file(con: duckdb.DuckDBPyConnection, sql_path: Path) -> None:
    sql_text = sql_path.read_text(encoding="utf-8")
    con.execute(sql_text)


def run_full_pipeline(
    db_path: Path = DEFAULT_DB_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    html_path: Path = DEFAULT_HTML_REPORT_PATH,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    seed: int = SEED,
    prices_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    benchmark_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build DuckDB warehouse, validate contracts, execute factor backtests, and export tearsheet/PNGs."""
    db_path = Path(db_path)
    summary_path = Path(summary_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    raw_meta, raw_prices, raw_bench = load_or_generate_market_data(
        prices_path=prices_path,
        metadata_path=metadata_path,
        benchmark_path=benchmark_path,
        seed=seed,
    )

    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        con.register("raw_meta_df", raw_meta)
        con.register("raw_prices_df", raw_prices)
        con.register("raw_bench_df", raw_bench)
        con.execute("CREATE OR REPLACE TABLE raw_security_metadata AS SELECT * FROM raw_meta_df")
        con.execute("CREATE OR REPLACE TABLE raw_daily_prices AS SELECT * FROM raw_prices_df")
        con.execute("CREATE OR REPLACE TABLE raw_benchmark AS SELECT * FROM raw_bench_df")
        con.unregister("raw_meta_df")
        con.unregister("raw_prices_df")
        con.unregister("raw_bench_df")

        for filename in SQL_FILES:
            _execute_sql_file(con, SQL_DIR / filename)

        stg_meta_df = con.execute("SELECT * FROM stg_security_metadata").fetchdf()
        stg_prices_df = con.execute("SELECT * FROM stg_daily_prices").fetchdf()
        stg_bench_df = con.execute("SELECT * FROM stg_benchmark").fetchdf()
        mart_panel_df = con.execute("SELECT * FROM mart_factor_panel ORDER BY trade_date ASC, ticker ASC").fetchdf()
        audit_df = con.execute("SELECT * FROM data_quality_audit").fetchdf()
    finally:
        con.close()

    # Enforce Pydantic + Pandera contracts across staging and mart boundaries
    validate_clean_metadata(stg_meta_df)
    validate_clean_prices(stg_prices_df)
    validate_clean_benchmark(stg_bench_df)
    validate_factor_mart(mart_panel_df)

    # Flagship Composite Factor backtest (Monthly, 25 bps one-way IDX costs)
    flagship_res = run_backtest(
        mart_panel_df,
        factor="composite",
        mode="tilted",
        rebalance="monthly",
        cost_bps=DEFAULT_COST_BPS,
        tilt_strength=DEFAULT_TILT_STRENGTH,
        initial_nav_idr=DEFAULT_INITIAL_NAV_IDR,
    )

    # Standalone single-factor tilted strategies
    standalone_metrics: Dict[str, Dict[str, Any]] = {}
    for f_key in ("momentum", "low_vol", "liquidity"):
        f_res = run_backtest(
            mart_panel_df,
            factor=f_key,
            mode="tilted",
            rebalance="monthly",
            cost_bps=DEFAULT_COST_BPS,
            tilt_strength=DEFAULT_TILT_STRENGTH,
            initial_nav_idr=DEFAULT_INITIAL_NAV_IDR,
        )
        standalone_metrics[f_key] = {
            "net_metrics": f_res["net_metrics"],
            "gross_metrics": f_res["gross_metrics"],
        }

    # Quintile (Q1..Q5 & Q5-Q1), rolling risk, regime slices, attribution, and sensitivity sweeps
    quintile_summary_df, spread_daily_df = run_quintile_analysis(
        mart_panel_df,
        rebalance="monthly",
        cost_bps=DEFAULT_COST_BPS,
    )
    rolling_df = compute_rolling_metrics(flagship_res["daily_df"], window=126)
    regime_df, year_df = compute_regime_performance(flagship_res["daily_df"])
    attribution = compute_sector_and_holdings_attribution(
        mart_panel_df,
        flagship_res["holdings_df"],
        top_n=10,
    )
    cost_sens_df = run_cost_sensitivity(
        mart_panel_df,
        factor="composite",
        mode="tilted",
        rebalance="monthly",
        tilt_strength=DEFAULT_TILT_STRENGTH,
    )
    rebalance_sens_df = run_rebalance_sensitivity(
        mart_panel_df,
        factor="composite",
        mode="tilted",
        cost_bps=DEFAULT_COST_BPS,
        tilt_strength=DEFAULT_TILT_STRENGTH,
    )

    raw_audit = audit_df.iloc[0].to_dict()
    audit_record = {
        k: (float(v) if k == "clean_retention_pct" else int(v))
        for k, v in raw_audit.items()
    }

    daily_df = flagship_res["daily_df"]
    summary: Dict[str, Any] = {
        "universe_overview": {
            "constituents": int(stg_meta_df["ticker"].nunique()),
            "sectors": int(stg_meta_df["sector"].nunique()),
            "total_staging_days": int(stg_bench_df["trade_date"].nunique()),
            "live_trading_days": int(len(daily_df)),
            "live_start_date": str(daily_df["trade_date"].iloc[0]),
            "live_end_date": str(daily_df["trade_date"].iloc[-1]),
            "investable_panel_rows": int(len(mart_panel_df)),
            "avg_constituents_passing_screen": float(
                mart_panel_df.groupby("trade_date")["ticker"].count().mean()
            ),
            "initial_nav_idr": float(DEFAULT_INITIAL_NAV_IDR),
        },
        "data_quality_audit": audit_record,
        "flagship_composite": {
            "config": flagship_res["config"],
            "net_metrics": flagship_res["net_metrics"],
            "gross_metrics": flagship_res["gross_metrics"],
            "benchmark_metrics": flagship_res["benchmark_metrics"],
        },
        "standalone_factors": standalone_metrics,
        "quintile_summary": quintile_summary_df.to_dict(orient="records"),
        "regime_performance": regime_df.to_dict(orient="records"),
        "yearly_performance": year_df.to_dict(orient="records"),
        "cost_sensitivity": cost_sens_df.to_dict(orient="records"),
        "rebalance_sensitivity": rebalance_sens_df.to_dict(orient="records"),
        "latest_attribution": {
            "as_of_date": attribution["as_of_date"],
            "held_count": attribution["held_count"],
            "hhi": attribution["hhi"],
            "effective_n": attribution["effective_n"],
            "annualized_ex_post_cov_vol": attribution["annualized_ex_post_cov_vol"],
            "weighted_exposures": attribution["weighted_exposures"],
            "sector_attribution": attribution["sector_attribution"].to_dict(orient="records"),
            "top_holdings": attribution["top_holdings"],
            "bottom_active_holdings": attribution["bottom_active_holdings"],
        },
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, default=str, allow_nan=False),
        encoding="utf-8",
    )

    report_outputs = generate_all_reports(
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
        assets_dir=assets_dir,
    )
    summary["report_outputs"] = {k: str(v) for k, v in report_outputs.items()}
    return summary


def main() -> None:
    summary = run_full_pipeline()
    u = summary["universe_overview"]
    audit = summary["data_quality_audit"]
    nm = summary["flagship_composite"]["net_metrics"]
    gm = summary["flagship_composite"]["gross_metrics"]
    bm = summary["flagship_composite"]["benchmark_metrics"]

    print("=== IDX LQ45 Quant Factor & Risk Pipeline Complete ===")
    print(
        f"Raw rows: {audit['raw_price_rows']:,} -> Clean staging: {audit['clean_rows_retained']:,} "
        f"({audit['clean_retention_pct']:.2f}% retained) | Live days: {u['live_trading_days']:,}"
    )
    print(
        f"Composite Net (25 bps): CAGR={nm['annualized_return']*100:.2f}% | "
        f"Vol={nm['annualized_volatility']*100:.2f}% | Sharpe={nm['sharpe_ratio']:.3f} | "
        f"IR={nm['information_ratio']:.3f} | MaxDD={nm['max_drawdown']*100:.2f}%"
    )
    print(
        f"Composite Gross       : CAGR={gm['annualized_return']*100:.2f}% | "
        f"Sharpe={gm['sharpe_ratio']:.3f} | Turnover={nm['annualized_turnover']*100:.1f}% p.a."
    )
    print(
        f"LQ45 Benchmark        : CAGR={bm['annualized_return']*100:.2f}% | "
        f"Vol={bm['annualized_volatility']*100:.2f}% | Sharpe={bm['sharpe_ratio']:.3f} | "
        f"MaxDD={bm['max_drawdown']*100:.2f}%"
    )
    print(f"Ending Net NAV        : {format_idr(nm['final_nav_idr'])} (Cum Cost: {format_idr(nm['cumulative_cost_idr'])})")
    print(f"HTML Tearsheet        : {summary['report_outputs']['html_report']}")
    print(f"Static PNG Assets     : {Path(summary['report_outputs']['wealth_drawdown_curves']).parent}")


if __name__ == "__main__":
    main()
