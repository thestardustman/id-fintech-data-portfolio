"""Tests for Pydantic/Pandera contracts, DuckDB staging hygiene, strict point-in-time zero-leakage SQL, and local loader."""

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

from src.contracts import (
    MIN_ADTV_IDR,
    ContractValidationError,
    validate_backtest_output,
    validate_clean_benchmark,
    validate_clean_metadata,
    validate_clean_prices,
    validate_factor_mart,
)
from src.data_generator import SEED, generate_raw_market_data, load_market_data_from_files

SQL_DIR = PROJECT_DIR / "sql"


def _build_in_memory_warehouse(raw_meta: pd.DataFrame, raw_prices: pd.DataFrame, raw_bench: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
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
    return con


def test_contracts_accept_clean_warehouse_and_reject_violations() -> None:
    raw_meta, raw_prices, raw_bench = generate_raw_market_data(seed=SEED)
    con = _build_in_memory_warehouse(raw_meta, raw_prices, raw_bench)
    try:
        stg_meta = con.execute("SELECT * FROM stg_security_metadata").fetchdf()
        stg_prices = con.execute("SELECT * FROM stg_daily_prices").fetchdf()
        stg_bench = con.execute("SELECT * FROM stg_benchmark").fetchdf()
        mart_df = con.execute("SELECT * FROM mart_factor_panel ORDER BY trade_date, ticker").fetchdf()
        audit_df = con.execute("SELECT * FROM data_quality_audit").fetchdf()
    finally:
        con.close()

    validate_clean_metadata(stg_meta)
    validate_clean_prices(stg_prices)
    validate_clean_benchmark(stg_bench)
    validate_factor_mart(mart_df)

    # Staging cleaning must drop injected invalid rows
    audit = audit_df.iloc[0]
    assert int(audit["raw_price_rows"]) > int(audit["clean_rows_retained"])
    assert int(audit["duplicates_removed"]) > 0
    assert int(audit["unreferenced_tickers_removed"]) > 0
    assert int(audit["invalid_ohlc_removed"]) > 0
    assert int(audit["invalid_volume_removed"]) > 0

    # Liquidity screen must strictly enforce ADTV >= 5B IDR
    assert (mart_df["adtv_20d_idr_lag"] >= MIN_ADTV_IDR).all()

    # Negative rejection checks
    bad_meta = stg_meta.copy()
    bad_meta.loc[0, "sector"] = "Crypto Mining"
    with pytest.raises(ContractValidationError):
        validate_clean_metadata(bad_meta)

    bad_prices = stg_prices.head(50).copy()
    bad_prices.loc[0, "high_idr"] = bad_prices.loc[0, "low_idr"] * 0.5
    with pytest.raises(ContractValidationError):
        validate_clean_prices(bad_prices)

    bad_bench = stg_bench.copy()
    bad_bench.loc[0, "market_regime"] = "Unknown Regime"
    with pytest.raises(ContractValidationError):
        validate_clean_benchmark(bad_bench)

    bad_mart = mart_df.head(50).copy()
    bad_mart.loc[0, "q_composite"] = 9
    with pytest.raises(ContractValidationError):
        validate_factor_mart(bad_mart)

    bad_daily = pd.DataFrame(
        {
            "trade_date": [pd.Timestamp("2024-01-02").date()],
            "gross_return": [0.01],
            "net_return": [0.01],
            "benchmark_return": [0.01],
            "one_way_turnover": [0.0],
            "cost_drag": [0.0],
            "wealth_gross": [1.01],
            "wealth_net": [1.01],
            "wealth_benchmark": [1.01],
            "drawdown_net": [0.05],  # Invalid > 0 drawdown
            "drawdown_benchmark": [0.0],
            "is_rebalance": [1],
        }
    )
    with pytest.raises(ContractValidationError):
        validate_backtest_output(bad_daily, {"factor": "composite"})


def test_strict_point_in_time_zero_leakage_sql() -> None:
    """Perturbing close_idr & volume_shares on date T and > T must NOT alter any signal on dates <= T."""
    raw_meta, raw_prices, raw_bench = generate_raw_market_data(seed=SEED)

    con_base = _build_in_memory_warehouse(raw_meta, raw_prices, raw_bench)
    try:
        base_mart = con_base.execute("SELECT * FROM mart_factor_panel ORDER BY trade_date, ticker").fetchdf()
    finally:
        con_base.close()

    unique_dates = sorted(base_mart["trade_date"].unique())
    cutoff_t = unique_dates[350]
    next_t = unique_dates[351]

    # Perturb prices and volumes strictly on >= cutoff_t for 5 liquid tickers
    perturbed_prices = raw_prices.copy()
    p_dates = pd.to_datetime(perturbed_prices["trade_date"]).dt.date
    target_tickers = ["BBCA", "BBRI", "TLKM", "ASII", "ADRO"]
    mask_future = (p_dates >= pd.Timestamp(cutoff_t).date()) & (perturbed_prices["ticker"].isin(target_tickers))
    perturbed_prices.loc[mask_future, "close_idr"] *= 1.45
    perturbed_prices.loc[mask_future, "high_idr"] *= 1.45
    perturbed_prices.loc[mask_future, "low_idr"] *= 1.45
    perturbed_prices.loc[mask_future, "open_idr"] *= 1.45
    perturbed_prices.loc[mask_future, "volume_shares"] *= 3.0

    con_pert = _build_in_memory_warehouse(raw_meta, perturbed_prices, raw_bench)
    try:
        pert_mart = con_pert.execute("SELECT * FROM mart_factor_panel ORDER BY trade_date, ticker").fetchdf()
    finally:
        con_pert.close()

    signal_cols = [
        "trade_date",
        "ticker",
        "lag_free_float_mcap_idr",
        "adtv_20d_idr_lag",
        "vol_60d_lag",
        "downside_dev_60d_lag",
        "raw_mom_12_1",
        "raw_low_vol",
        "raw_liquidity",
        "z_momentum",
        "z_low_vol",
        "z_liquidity",
        "z_composite",
        "q_momentum",
        "q_low_vol",
        "q_liquidity",
        "q_composite",
    ]

    base_le_t = base_mart[base_mart["trade_date"] <= cutoff_t][signal_cols].reset_index(drop=True)
    pert_le_t = pert_mart[pert_mart["trade_date"] <= cutoff_t][signal_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_le_t, pert_le_t, check_exact=False, rtol=1e-12, atol=1e-12)

    # Confirm signals on next_t actually react to the date T perturbation
    base_next = base_mart[(base_mart["trade_date"] == next_t) & (base_mart["ticker"].isin(target_tickers))]
    pert_next = pert_mart[(pert_mart["trade_date"] == next_t) & (pert_mart["ticker"].isin(target_tickers))]
    assert not np.allclose(
        base_next["adtv_20d_idr_lag"].to_numpy(),
        pert_next["adtv_20d_idr_lag"].to_numpy(),
    )


def test_local_csv_and_parquet_loader(tmp_path: Path) -> None:
    raw_meta, raw_prices, raw_bench = generate_raw_market_data(seed=SEED)
    # Build clean subset via staging first
    con = _build_in_memory_warehouse(raw_meta, raw_prices, raw_bench)
    try:
        stg_meta = con.execute("SELECT * FROM stg_security_metadata").fetchdf()
        stg_prices = con.execute(
            "SELECT trade_date, ticker, open_idr, high_idr, low_idr, close_idr, volume_shares FROM stg_daily_prices"
        ).fetchdf()
    finally:
        con.close()

    meta_csv = tmp_path / "meta.csv"
    prices_pq = tmp_path / "prices.parquet"
    stg_meta.to_csv(meta_csv, index=False)
    stg_prices.to_parquet(prices_pq, index=False)

    loaded_meta, loaded_prices, synthesized_bench = load_market_data_from_files(
        prices_path=prices_pq,
        metadata_path=meta_csv,
        benchmark_path=None,
    )
    assert len(loaded_meta) == len(stg_meta)
    assert len(loaded_prices) == len(stg_prices)
    assert len(synthesized_bench) == stg_prices["trade_date"].nunique()
    assert (synthesized_bench["benchmark_level"] > 0.0).all()
