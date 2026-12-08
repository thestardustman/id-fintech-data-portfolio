# Data Directory

This directory stores the embedded DuckDB analytical warehouse (`idx_lq45_quant.duckdb`) and verified backtest output summary (`backtest_summary.json`) generated deterministically by `src/pipeline.py`.

## Dataset Specification (Deterministic IDX LQ45 Panel)
- **Random Seed:** `42` (`numpy.random.default_rng(42)`)
- **Date Window:** `2021-01-04` through `2025-12-30` (5 calendar years; first 252 trading days serve as the lookback warmup for 12-1M momentum, 60-day volatility, and 20-day ADTV, yielding ~4 full years of live investable factor backtests from `2022` through `2025`).
- **Universe (`raw_security_metadata`):** `45` IDX LQ45 constituents across 6 Indonesian sectors (`Financials & Big Banks`, `Consumer & Retail`, `Telco & Digital`, `Energy & Commodities`, `Industrials & Basic Materials`, `Infrastructure & Property`) and 3 liquidity tiers (`Tier-1 Blue Chip`, `Tier-2 Core Liquid`, `Tier-3 Mid Liquid`).
- **Macro Regimes (`raw_benchmark`):** Free-float market-cap weighted LQ45 benchmark (15% single-stock cap, base `1000.0`) annotated across 4 Indonesian macro regimes:
  1. `Post-Pandemic Recovery` (`2021-01-04` to `2022-03-31`)
  2. `BI Rate Hike & Commodity Boom` (`2022-04-01` to `2023-06-30`)
  3. `Election & IDR Volatility` (`2023-07-01` to `2024-06-30`)
  4. `Rate-Cut Rotation & Consolidation` (`2024-07-01` to `2025-12-30`)
- **Raw Hygiene Injection:** ~1.5% intentional defects (duplicate `(trade_date, ticker)` rows, negative/zero prices, inverted `high < low`, negative volumes, and unknown tickers) are injected into `raw_daily_prices` so `sql/01_staging_cleaning.sql` audits and cleans them.

## Optional Local Market Data Loader
`src/data_generator.py` provides `load_market_data_from_files(prices_path, metadata_path, benchmark_path=None)` supporting `.csv` and `.parquet` inputs if local IDX market data is supplied.

## Regeneration
```bash
python -m src.pipeline
```
