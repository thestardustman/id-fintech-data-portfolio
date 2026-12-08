"""Tests for portfolio math, drawdown/turnover invariants, cost monotonicity, and Euler risk attribution."""

from __future__ import annotations

from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.backtest import (
    TRADING_DAYS_PER_YEAR,
    compute_max_drawdown_stats,
    compute_performance_metrics,
    compute_sector_and_holdings_attribution,
    run_backtest,
    run_cost_sensitivity,
    run_rebalance_sensitivity,
)
from src.data_generator import SEED, generate_raw_market_data

SQL_DIR = PROJECT_DIR / "sql"


@pytest.fixture(scope="module")
def factor_panel_df() -> pd.DataFrame:
    raw_meta, raw_prices, raw_bench = generate_raw_market_data(seed=SEED)
    con = duckdb.connect(":memory:")
    try:
        con.register("raw_meta_df", raw_meta)
        con.register("raw_prices_df", raw_prices)
        con.register("raw_bench_df", raw_bench)
        con.execute("CREATE TABLE raw_security_metadata AS SELECT * FROM raw_meta_df")
        con.execute("CREATE TABLE raw_daily_prices AS SELECT * FROM raw_prices_df")
        con.execute("CREATE TABLE raw_benchmark AS SELECT * FROM raw_bench_df")
        con.unregister("raw_meta_df")
        con.unregister("raw_prices_df")
        con.unregister("raw_bench_df")
        for sql_name in (
            "01_staging_cleaning.sql",
            "02_intermediate_features.sql",
            "03_marts_factor_returns.sql",
        ):
            con.execute((SQL_DIR / sql_name).read_text(encoding="utf-8"))
        return con.execute("SELECT * FROM mart_factor_panel ORDER BY trade_date ASC, ticker ASC").fetchdf()
    finally:
        con.close()


def test_drawdown_and_performance_math_exact() -> None:
    # Day 0: +10% -> 1.10 (peak 1.10, dd 0)
    # Day 1: -10% -> 0.99 (dd -0.10, dur 1)
    # Day 2: -10% -> 0.891 (dd -0.19, dur 2)
    # Day 3: +15% -> 1.02465 (still < 1.10, dur 3)
    # Day 4: +10% -> 1.127115 (new peak, dd 0)
    rets = np.array([0.10, -0.10, -0.10, 0.15, 0.10], dtype=float)
    dd, max_dd, max_dur = compute_max_drawdown_stats(rets)
    assert max_dd == pytest.approx(-0.19, abs=1e-12)
    assert max_dur == 3
    assert dd[-1] == pytest.approx(0.0, abs=1e-12)

    bench = np.array([0.05, -0.04, -0.03, 0.06, 0.04], dtype=float)
    metrics = compute_performance_metrics(
        returns=rets,
        benchmark_returns=bench,
        turnover_series=np.zeros_like(rets),
        cost_drag_series=np.zeros_like(rets),
        initial_nav_idr=100_000_000_000.0,
        rf_annual=0.055,
        cost_bps=0.0,
    )
    expected_total = float(np.prod(1.0 + rets) - 1.0)
    expected_ann = (1.0 + expected_total) ** (TRADING_DAYS_PER_YEAR / 5.0) - 1.0
    expected_vol = float(np.std(rets, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    expected_te = float(np.std(rets - bench, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))

    assert metrics["total_return"] == pytest.approx(expected_total, rel=1e-12)
    assert metrics["annualized_return"] == pytest.approx(expected_ann, rel=1e-12)
    assert metrics["annualized_volatility"] == pytest.approx(expected_vol, rel=1e-12)
    assert metrics["tracking_error"] == pytest.approx(expected_te, rel=1e-12)
    assert metrics["calmar_ratio"] == pytest.approx(expected_ann / 0.19, rel=1e-12)


def test_zero_turnover_on_non_rebalance_days_and_cost_monotonicity(factor_panel_df: pd.DataFrame) -> None:
    res_25 = run_backtest(
        factor_panel_df,
        factor="composite",
        mode="tilted",
        rebalance="monthly",
        cost_bps=25.0,
    )
    daily = res_25["daily_df"]
    non_reb = daily[daily["is_rebalance"] == 0]
    assert (non_reb["one_way_turnover"] == 0.0).all()
    assert (non_reb["cost_drag"] == 0.0).all()

    # Exact gross vs 0 bps equivalence and strict monotonic net return decay with cost_bps
    cost_df = run_cost_sensitivity(
        factor_panel_df,
        factor="composite",
        mode="tilted",
        rebalance="monthly",
        cost_grid=(0.0, 25.0, 60.0),
    )
    r0 = float(cost_df.loc[cost_df["cost_bps"] == 0.0, "net_ann_return"].iloc[0])
    r25 = float(cost_df.loc[cost_df["cost_bps"] == 25.0, "net_ann_return"].iloc[0])
    r60 = float(cost_df.loc[cost_df["cost_bps"] == 60.0, "net_ann_return"].iloc[0])
    assert r0 == pytest.approx(res_25["gross_metrics"]["annualized_return"], abs=1e-12)
    assert r0 > r25 > r60


def test_rebalance_turnover_monotonicity_and_sector_risk_sum(factor_panel_df: pd.DataFrame) -> None:
    reb_df = run_rebalance_sensitivity(
        factor_panel_df,
        factor="composite",
        mode="tilted",
        cost_bps=25.0,
    )
    to_map = dict(zip(reb_df["rebalance"], reb_df["annualized_turnover"]))
    assert to_map["weekly"] > to_map["monthly"] > to_map["quarterly"] > 0.0

    # Euler sector variance risk contributions must sum to 1.0
    res = run_backtest(
        factor_panel_df,
        factor="composite",
        mode="tilted",
        rebalance="monthly",
        cost_bps=25.0,
    )
    attr = compute_sector_and_holdings_attribution(factor_panel_df, res["holdings_df"], top_n=10)
    sec_df = attr["sector_attribution"]
    assert float(sec_df["risk_contribution_pct"].sum()) == pytest.approx(1.0, abs=1e-6)
    assert float(sec_df["latest_portfolio_weight"].sum()) == pytest.approx(1.0, abs=1e-6)
    assert float(sec_df["latest_benchmark_weight"].sum()) == pytest.approx(1.0, abs=1e-6)

    # Top-K mode with k=10 respects holding count
    topk_res = run_backtest(
        factor_panel_df,
        factor="momentum",
        mode="top-k",
        rebalance="monthly",
        cost_bps=25.0,
        top_k=10,
    )
    topk_attr = compute_sector_and_holdings_attribution(factor_panel_df, topk_res["holdings_df"], top_n=5)
    assert topk_attr["held_count"] == 10
