# 03: IDX LQ45 Quantitative Factor & Portfolio Risk Engine

**Live Interactive HTML Tearsheet:** [https://thestardustman.github.io/id-fintech-data-portfolio/03-idx-lq45-quant-tracker/](https://thestardustman.github.io/id-fintech-data-portfolio/03-idx-lq45-quant-tracker/)

A point-in-time DuckDB factor warehouse, multi-factor portfolio risk engine, static interactive GitHub Pages HTML tearsheet, and CLI backtester calibrated to **Indonesia Stock Exchange (IDX) LQ45** blue-chip equities in **Indonesian Rupiah (IDR / Rp)**. Built to answer three institutional portfolio analytics questions:

1. **How do we enforce strict point-in-time zero-leakage factor construction** across 45 IDX constituents, daily OHLCV hygiene, and an `ADTV >= Rp 5,00 M` trailing liquidity screen?
2. **Which equity factors (`12-1M Momentum`, `Low-Volatility / Downside Risk`, `Liquidity / Turnover`, and `Composite 40/35/25`) survive realistic IDX transaction costs** (`25 bps` one-way brokerage, exchange levy, and slippage) across Indonesian macro regimes?
3. **What rebalance cadence and weighting scheme balances alpha capture against turnover drag** and sector variance concentration?

---

## Executive Snapshot (Verified Outputs)

| Metric / Audit Check | Observed Output | Interpretation |
|---|---|---|
| **Staging Hygiene (`01_staging_cleaning.sql`)** | `57,824` clean rows / `58,695` raw | `98.52%` retained; dropped `291` duplicates, `232` invalid OHLC, `174` neg. volume, `174` unknown tickers |
| **Live Investable Panel (`mart_factor_panel`)** | `1,042` days / `45` stocks | `2021-12-23` to `2025-12-30` (`45,870` rows; `44.0` avg stocks passing `ADTV >= Rp 5,00 M`) |
| **LQ45 Cap-Weighted Benchmark** | `8.79%` CAGR / `15.00%` Vol | `Sharpe 0.270`, `MaxDD -24.02%` (`630d`), `Rp 141,69 M` ending NAV from `Rp 100,00 M` |
| **Composite Tilted (Gross 0 bps)** | `12.04%` CAGR / `14.80%` Vol | `Sharpe 0.470`, `IR 0.987`, `MaxDD -21.76%` (`410d`), `Rp 160,00 M` ending NAV |
| **Composite Tilted (Net 25 bps)** | **`10.83%` CAGR** / `14.81%` Vol | **`Sharpe 0.397`**, **`IR 0.614`**, `TE 2.97%`, `MaxDD -22.11%`, `63.3%` monthly hit rate |
| **Turnover & Transaction Cost Drag** | `217.4%` p.a. / `108.7 bps/yr` | `Rp 4,99 M` cumulative cost; net NAV **`Rp 152,97 M`** (`+Rp 11,28 M` over benchmark) |
| **Standalone Factors (Net 25 bps)** | Mom `10.61%` / LowVol `9.79%` / Liq `8.89%` | Low-Vol achieves lowest `MaxDD -20.51%` (`14.39%` vol); Momentum carries highest `231.4%` turnover |
| **Q5 - Q1 Spreads (Gross / Net)** | Comp `+7.11%` / `+3.23%` | Pure L/S `Momentum` (`833.0%` turnover) decays from `+3.63%` gross to `-0.61%` net at `25 bps` |
| **Cost & Cadence Sensitivity** | Monthly peak (`10.83%` Net) | Beats benchmark up to `60 bps` one-way (`9.15%`); `Weekly` loses to drag (`10.09%`), `Quarterly` decays (`9.15%`) |

---

## Validation Figures

Explore the interactive tearsheet with Plotly hover tooltips and factor quintile tabs at [https://thestardustman.github.io/id-fintech-data-portfolio/03-idx-lq45-quant-tracker/](https://thestardustman.github.io/id-fintech-data-portfolio/03-idx-lq45-quant-tracker/), or review the high-DPI exports below:

### 1. Cumulative Portfolio NAV & Underwater Drawdown Profile
![Cumulative NAV and Drawdown Curves](assets/wealth_drawdown_curves.png)

### 2. Composite Factor Quintiles (`Q1`–`Q5`) & Long-Short `Q5 - Q1` Spreads
![Factor Quintiles and Long-Short Spreads](assets/factor_quintiles_spread.png)

### 3. 126-Day Rolling Sharpe Ratio & Indonesian Macro Regime Attribution
![Rolling Risk and Macro Regimes](assets/rolling_risk_and_regimes.png)

### 4. Sector Risk Attribution & One-Way Transaction Cost Sensitivity
![Sector Attribution and Cost Sensitivity](assets/sector_attribution_and_cost_sensitivity.png)

---

## Architecture & Safeguards

```text
id-fintech-data-portfolio/
├── docs/03-idx-lq45-quant-tracker/
│   └── index.html                    # GitHub Pages interactive Plotly tearsheet
└── 03-idx-lq45-quant-tracker/
    ├── assets/                       # High-DPI static PNG exports for README
    ├── data/
    │   ├── idx_lq45_quant.duckdb     # Embedded analytical warehouse
    │   ├── backtest_summary.json     # Verified performance, slice & attribution JSON
    │   └── README.md
    ├── sql/                          # Uppercase, CTE-first DuckDB SQL models
    │   ├── 01_staging_cleaning.sql   # Dedup, OHLC/volume checks & data_quality_audit
    │   ├── 02_intermediate_features.sql # Strict t-1 lag signals & Rp 5 M ADTV screen
    │   └── 03_marts_factor_returns.sql  # Winsorization, z-scores, quintiles & calendar flags
    ├── src/
    │   ├── contracts.py              # Pydantic v2 + Pandera boundary schemas
    │   ├── data_generator.py         # Deterministic LQ45 simulator (SEED=42) & CSV/Parquet loader
    │   ├── backtest.py               # Portfolio weighting, drift, costs, risk & Euler attribution
    │   ├── reporting.py              # Static interactive HTML tearsheet & PNG exporter
    │   ├── cli.py                    # CLI backtest & holdings/risk inspector
    │   └── pipeline.py               # End-to-end warehouse, backtest & report runner
    ├── tests/
    │   ├── test_contracts_and_sql.py # Schema rejection, zero-leakage SQL & loader checks
    │   ├── test_backtest_math.py     # Exact drawdown/Sharpe/turnover & risk-sum tests
    │   └── test_reporting_and_cli.py # HTML/PNG checks & CLI command verification
    ├── Dockerfile
    └── requirements.txt
```

### Analytical Controls
- **Data Contracts (`src/contracts.py`):** Validates `stg_security_metadata`, `stg_daily_prices`, `stg_benchmark`, `mart_factor_panel`, and backtest outputs with Pydantic v2 and Pandera schemas (`adtv_20d_idr_lag >= 5B`, z-scores in `[-3, 3]`, valid OHLC inequalities, finite ratios).
- **Point-in-Time Zero-Leakage SQL (`sql/02_intermediate_features.sql`):** All factor inputs attached to `trade_date = t` strictly use `LAG(..., >= 1)` or `ROWS BETWEEN N PRECEDING AND 1 PRECEDING` (`12-1M` momentum `t-22 / t-252`, `60d` annualized volatility and downside deviation, `20d` ADTV and Amihud illiquidity, `t-1` free-float market cap).
- **Cross-Sectional Standardization (`sql/03_marts_factor_returns.sql`):** Winsorizes raw signals at the `[5th, 95th]` daily percentiles, standardizes cross-sectionally and clamps to `[-3.0, 3.0]`, blends `0.40 * z_momentum + 0.35 * z_low_vol + 0.25 * z_liquidity` into `z_composite`, and assigns `NTILE(5)` quintiles.
- **Portfolio Construction & Cost Model (`src/backtest.py`):** Applies exponential tilting (`w_bench * exp(0.75 * z)`) with a `15%` single-stock cap, daily return-adjusted weight drift between rebalances, linear two-way transaction cost drag (`two_way_turnover * cost_bps / 10,000`), and Euler covariance sector variance decomposition.

---

## Design Trade-Offs & Limitations

- **Tilted Cap-Weighted vs. Dollar-Neutral Long-Short:** Pure dollar-neutral `Q5 - Q1` portfolios generate `513%–833%` annualized turnover; at `25 bps` one-way IDX costs, standalone `Momentum Q5 - Q1` turns negative (`-0.61%` net vs. `+3.63%` gross). Anchoring weights to free-float market cap with `0.75` composite tilting limits turnover to `217.4%` p.a. (`108.7 bps/yr` drag) while preserving positive net alpha (`+2.03 pp` over benchmark).
- **Linear Transaction Cost Assumption vs. Market Impact:** The `25 bps` one-way fee + slippage model approximates Indonesian institutional brokerage (`~15 bps`), IDX/KPEI/KSEI levy + final PPh sell tax, and bid-ask spread for `Rp 100 M` AUM. Larger institutional tickets in `Tier-3 Mid Liquid` stocks would face non-linear square-root market impact and IDX auto-rejection (`ARA/ARB`) fill limits.
- **Static Tearsheet + CLI vs. Hosted Dashboard Server:** Exporting a static Plotly HTML tearsheet (`docs/03-idx-lq45-quant-tracker/index.html`) paired with `src/cli.py` removes hosting cold starts on GitHub Pages, while shifting parameter sensitivity runs (`--factor`, `--rebalance`, `--cost-bps`, `--top-k`) to the CLI.
- **Simulated Equity Panel (`SEED = 42`):** Price/volume dynamics use stationary GARCH(1,1) clustering, sector regime tilts, and AR(1) fundamental drift rather than live IDX feed licensing. Swapping in real historical CSV/Parquet OHLCV data is supported directly via `load_market_data_from_files()`.

---

## Quickstart

### Local Execution & CLI
```bash
cd 03-idx-lq45-quant-tracker
pip install -r requirements.txt

# 1. Build DuckDB warehouse, run factor backtests, export HTML tearsheet & PNGs
python -m src.pipeline

# 2. Run all 8 contract, zero-leakage SQL, math, reporting & CLI tests
pytest -v

# 3. Run custom CLI backtests
python -m src.cli backtest --factor composite --rebalance monthly --cost-bps 25
python -m src.cli backtest --factor momentum --mode top-k --top-k 12 --rebalance quarterly --cost-bps 15 --json

# 4. Inspect holdings, factor exposures, and sector variance risk contributions
python -m src.cli inspect --factor composite --n-holdings 10
```

### Docker Execution
```bash
cd 03-idx-lq45-quant-tracker
docker build -t idx-lq45-quant-tracker .
docker run --rm idx-lq45-quant-tracker python -m src.cli backtest --factor composite --rebalance monthly
```

---

## References & Calibration Notes

- **Indonesian Market Structure:** 45 IDX LQ45 constituents across 6 sectors, IDX equity tick-size schedule (`Rp 1` to `Rp 25`), `15%` single-constituent index weight cap, `5.5%` Bank Indonesia (BI-Rate) risk-free proxy, and 4 macro windows (`Post-Pandemic Recovery`, `BI Rate Hike & Commodity Boom`, `Election & IDR Volatility`, `Rate-Cut Rotation & Consolidation`).
- **Factor & Risk Literature:** 12-1M cross-sectional momentum (*Jegadeesh & Titman, JoF 1993*), low-volatility anomaly (*Blitz & van Vliet, JPM 2007*), Amihud illiquidity ratio (*Amihud, JFM 2002*), and Euler variance risk decomposition (*Meucci, 2007*).
