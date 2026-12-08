"""Deterministic IDX LQ45 market data simulator (SEED=42) and local CSV/Parquet loader."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SEED = 42
START_DATE = "2021-01-04"
END_DATE = "2025-12-30"

REGIME_SCHEDULE: Tuple[Tuple[str, str, str, float, float], ...] = (
    # (start_date, end_date, regime_name, daily_mkt_drift, vol_multiplier)
    ("2021-01-04", "2022-03-31", "Post-Pandemic Recovery", 0.00048, 1.00),
    ("2022-04-01", "2023-06-30", "BI Rate Hike & Commodity Boom", 0.00024, 1.08),
    ("2023-07-01", "2024-06-30", "Election & IDR Volatility", -0.00005, 1.24),
    ("2024-07-01", "2025-12-30", "Rate-Cut Rotation & Consolidation", 0.00042, 0.96),
)

SECTOR_REGIME_TILTS: Dict[str, Dict[str, float]] = {
    "Post-Pandemic Recovery": {
        "Financials & Big Banks": 0.00018,
        "Consumer & Retail": 0.00012,
        "Telco & Digital": 0.00022,
        "Energy & Commodities": 0.00015,
        "Industrials & Basic Materials": 0.00008,
        "Infrastructure & Property": -0.00008,
    },
    "BI Rate Hike & Commodity Boom": {
        "Financials & Big Banks": 0.00020,
        "Consumer & Retail": -0.00010,
        "Telco & Digital": -0.00018,
        "Energy & Commodities": 0.00045,
        "Industrials & Basic Materials": 0.00012,
        "Infrastructure & Property": -0.00025,
    },
    "Election & IDR Volatility": {
        "Financials & Big Banks": 0.00005,
        "Consumer & Retail": 0.00015,
        "Telco & Digital": 0.00012,
        "Energy & Commodities": 0.00002,
        "Industrials & Basic Materials": -0.00012,
        "Infrastructure & Property": -0.00018,
    },
    "Rate-Cut Rotation & Consolidation": {
        "Financials & Big Banks": 0.00022,
        "Consumer & Retail": 0.00018,
        "Telco & Digital": 0.00008,
        "Energy & Commodities": -0.00006,
        "Industrials & Basic Materials": 0.00014,
        "Infrastructure & Property": 0.00024,
    },
}

# 45 IDX LQ45 constituents:
# (ticker, company_name, sector, liquidity_tier, init_price_idr, shares_bn, free_float, beta, idio_vol_daily, base_adtv_bn)
LQ45_UNIVERSE: Tuple[Tuple[str, str, str, str, float, float, float, float, float, float], ...] = (
    # Financials & Big Banks (8)
    ("BBCA", "Bank Central Asia Tbk", "Financials & Big Banks", "Tier-1 Blue Chip", 6850.0, 123.27, 0.43, 0.88, 0.0115, 620.0),
    ("BBRI", "Bank Rakyat Indonesia Tbk", "Financials & Big Banks", "Tier-1 Blue Chip", 4180.0, 151.56, 0.46, 1.05, 0.0135, 580.0),
    ("BMRI", "Bank Mandiri (Persero) Tbk", "Financials & Big Banks", "Tier-1 Blue Chip", 3150.0, 93.33, 0.40, 1.02, 0.0130, 490.0),
    ("BBNI", "Bank Negara Indonesia Tbk", "Financials & Big Banks", "Tier-1 Blue Chip", 3080.0, 37.30, 0.40, 1.12, 0.0145, 240.0),
    ("BRIS", "Bank Syariah Indonesia Tbk", "Financials & Big Banks", "Tier-2 Core Liquid", 1720.0, 46.13, 0.19, 1.18, 0.0185, 88.0),
    ("BBTN", "Bank Tabungan Negara Tbk", "Financials & Big Banks", "Tier-2 Core Liquid", 1640.0, 14.03, 0.40, 1.24, 0.0195, 42.0),
    ("ARTO", "Bank Jago Tbk", "Financials & Big Banks", "Tier-3 Mid Liquid", 3900.0, 13.86, 0.28, 1.44, 0.0295, 36.0),
    ("BFIN", "BFI Finance Indonesia Tbk", "Financials & Big Banks", "Tier-3 Mid Liquid", 1080.0, 15.97, 0.41, 1.16, 0.0210, 7.8),
    # Consumer & Retail (10)
    ("ICBP", "Indofood CBP Sukses Makmur Tbk", "Consumer & Retail", "Tier-1 Blue Chip", 9450.0, 11.66, 0.19, 0.74, 0.0120, 135.0),
    ("INDF", "Indofood Sukses Makmur Tbk", "Consumer & Retail", "Tier-1 Blue Chip", 6725.0, 8.78, 0.50, 0.80, 0.0128, 110.0),
    ("KLBF", "Kalbe Farma Tbk", "Consumer & Retail", "Tier-1 Blue Chip", 1520.0, 46.88, 0.43, 0.78, 0.0125, 118.0),
    ("UNVR", "Unilever Indonesia Tbk", "Consumer & Retail", "Tier-2 Core Liquid", 4850.0, 38.15, 0.15, 0.76, 0.0148, 82.0),
    ("AMRT", "Sumber Alfaria Trijaya Tbk", "Consumer & Retail", "Tier-1 Blue Chip", 1680.0, 41.52, 0.47, 0.84, 0.0140, 128.0),
    ("ACES", "Aspirasi Hidup Indonesia Tbk", "Consumer & Retail", "Tier-2 Core Liquid", 1180.0, 17.15, 0.40, 1.06, 0.0180, 38.0),
    ("MAPI", "Mitra Adiperkasa Tbk", "Consumer & Retail", "Tier-2 Core Liquid", 1040.0, 16.60, 0.49, 1.10, 0.0185, 52.0),
    ("MYOR", "Mayora Indah Tbk", "Consumer & Retail", "Tier-2 Core Liquid", 2420.0, 22.36, 0.16, 0.78, 0.0138, 28.0),
    ("CPIN", "Charoen Pokphand Indonesia Tbk", "Consumer & Retail", "Tier-2 Core Liquid", 5825.0, 16.40, 0.44, 0.94, 0.0165, 66.0),
    ("JPFA", "Japfa Comfeed Indonesia Tbk", "Consumer & Retail", "Tier-3 Mid Liquid", 1410.0, 11.73, 0.44, 1.15, 0.0215, 8.2),
    # Telco & Digital (6)
    ("TLKM", "Telkom Indonesia (Persero) Tbk", "Telco & Digital", "Tier-1 Blue Chip", 3420.0, 99.06, 0.48, 0.86, 0.0122, 410.0),
    ("ISAT", "Indosat Ooredoo Hutchison Tbk", "Telco & Digital", "Tier-2 Core Liquid", 2150.0, 32.25, 0.17, 0.98, 0.0168, 72.0),
    ("EXCL", "XL Axiata Tbk", "Telco & Digital", "Tier-2 Core Liquid", 2480.0, 13.13, 0.34, 0.95, 0.0165, 54.0),
    ("MTEL", "Dayamitra Telekomunikasi Tbk", "Telco & Digital", "Tier-2 Core Liquid", 760.0, 83.55, 0.28, 0.82, 0.0145, 34.0),
    ("TOWR", "Sarana Menara Nusantara Tbk", "Telco & Digital", "Tier-2 Core Liquid", 1045.0, 51.01, 0.42, 0.84, 0.0148, 46.0),
    ("GOTO", "GoTo Gojek Tokopedia Tbk", "Telco & Digital", "Tier-2 Core Liquid", 185.0, 1184.36, 0.72, 1.48, 0.0315, 195.0),
    # Energy & Commodities (10)
    ("ADRO", "Alamtri Resources Indonesia Tbk", "Energy & Commodities", "Tier-1 Blue Chip", 1620.0, 31.99, 0.41, 1.08, 0.0185, 225.0),
    ("ITMG", "Indo Tambangraya Megah Tbk", "Energy & Commodities", "Tier-2 Core Liquid", 18400.0, 1.13, 0.35, 1.02, 0.0190, 95.0),
    ("PTBA", "Bukit Asam Tbk", "Energy & Commodities", "Tier-2 Core Liquid", 2460.0, 11.52, 0.34, 1.04, 0.0182, 78.0),
    ("PGAS", "Perusahaan Gas Negara Tbk", "Energy & Commodities", "Tier-2 Core Liquid", 1490.0, 24.24, 0.43, 1.08, 0.0188, 68.0),
    ("MEDC", "Medco Energi Internasional Tbk", "Energy & Commodities", "Tier-2 Core Liquid", 780.0, 25.14, 0.27, 1.22, 0.0225, 62.0),
    ("AKRA", "AKR Corporindo Tbk", "Energy & Commodities", "Tier-2 Core Liquid", 980.0, 20.07, 0.38, 0.96, 0.0172, 48.0),
    ("AMMN", "Amman Mineral Internasional Tbk", "Energy & Commodities", "Tier-1 Blue Chip", 3850.0, 72.52, 0.21, 1.26, 0.0235, 260.0),
    ("BRPT", "Barito Pacific Tbk", "Energy & Commodities", "Tier-2 Core Liquid", 1040.0, 93.75, 0.29, 1.38, 0.0275, 115.0),
    ("PGEO", "Pertamina Geothermal Energy Tbk", "Energy & Commodities", "Tier-3 Mid Liquid", 1120.0, 41.40, 0.16, 1.14, 0.0215, 29.0),
    ("ESSA", "ESSA Industries Indonesia Tbk", "Energy & Commodities", "Tier-3 Mid Liquid", 640.0, 17.23, 0.45, 1.28, 0.0255, 8.6),
    # Industrials & Basic Materials (6)
    ("ASII", "Astra International Tbk", "Industrials & Basic Materials", "Tier-1 Blue Chip", 5675.0, 40.48, 0.50, 0.96, 0.0135, 315.0),
    ("UNTR", "United Tractors Tbk", "Industrials & Basic Materials", "Tier-1 Blue Chip", 22450.0, 3.73, 0.40, 0.94, 0.0155, 155.0),
    ("INKP", "Indah Kiat Pulp & Paper Tbk", "Industrials & Basic Materials", "Tier-2 Core Liquid", 9650.0, 5.47, 0.46, 1.14, 0.0195, 68.0),
    ("SMGR", "Semen Indonesia (Persero) Tbk", "Industrials & Basic Materials", "Tier-2 Core Liquid", 6850.0, 6.75, 0.49, 1.08, 0.0178, 56.0),
    ("INTP", "Indocement Tunggal Prakarsa Tbk", "Industrials & Basic Materials", "Tier-2 Core Liquid", 9850.0, 3.68, 0.49, 1.02, 0.0170, 38.0),
    ("MDKA", "Merdeka Copper Gold Tbk", "Industrials & Basic Materials", "Tier-2 Core Liquid", 2680.0, 24.47, 0.45, 1.32, 0.0245, 112.0),
    # Infrastructure & Property (5)
    ("JSMR", "Jasa Marga (Persero) Tbk", "Infrastructure & Property", "Tier-2 Core Liquid", 4280.0, 7.26, 0.30, 0.92, 0.0158, 39.0),
    ("CTRA", "Ciputra Development Tbk", "Infrastructure & Property", "Tier-2 Core Liquid", 1045.0, 18.54, 0.47, 1.18, 0.0195, 32.0),
    ("BSDE", "Bumi Serpong Damai Tbk", "Infrastructure & Property", "Tier-2 Core Liquid", 1120.0, 21.17, 0.35, 1.16, 0.0192, 27.0),
    ("PWON", "Pakuwon Jati Tbk", "Infrastructure & Property", "Tier-3 Mid Liquid", 480.0, 48.16, 0.31, 1.14, 0.0188, 8.4),
    ("SMRA", "Summarecon Agung Tbk", "Infrastructure & Property", "Tier-3 Mid Liquid", 720.0, 16.51, 0.49, 1.26, 0.0225, 7.9),
)


def format_idr(value: float) -> str:
    """Format an Indonesian Rupiah amount using standard Indonesian scale abbreviations."""
    abs_val = abs(float(value))
    sign = "-" if value < 0 else ""
    if abs_val >= 1e12:
        return f"{sign}Rp {abs_val / 1e12:,.2f} T"
    if abs_val >= 1e9:
        return f"{sign}Rp {abs_val / 1e9:,.2f} M"
    if abs_val >= 1e6:
        return f"{sign}Rp {abs_val / 1e6:,.2f} Jt"
    return f"{sign}Rp {abs_val:,.0f}"


def _build_trading_calendar(start_date: str = START_DATE, end_date: str = END_DATE) -> pd.DatetimeIndex:
    all_bdays = pd.bdate_range(start=start_date, end=end_date)
    # Exclude fixed Indonesian national holidays (Jan 1, Aug 17, Dec 25)
    mask = ~(
        ((all_bdays.month == 1) & (all_bdays.day == 1))
        | ((all_bdays.month == 8) & (all_bdays.day == 17))
        | ((all_bdays.month == 12) & (all_bdays.day == 25))
    )
    return all_bdays[mask]


def _assign_regime_series(dates: pd.DatetimeIndex) -> List[Tuple[str, float, float]]:
    out: List[Tuple[str, float, float]] = []
    for dt in dates:
        d_str = dt.strftime("%Y-%m-%d")
        matched = None
        for s, e, name, drift, vol_mult in REGIME_SCHEDULE:
            if s <= d_str <= e:
                matched = (name, drift, vol_mult)
                break
        if matched is None:
            _, _, name, drift, vol_mult = REGIME_SCHEDULE[-1]
            matched = (name, drift, vol_mult)
        out.append(matched)
    return out


def _cap_weights(weights: np.ndarray, cap: float = 0.15) -> np.ndarray:
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    total = w.sum()
    if total <= 0:
        return np.full(len(w), 1.0 / len(w))
    w = w / total
    for _ in range(15):
        over = w > cap + 1e-12
        if not np.any(over):
            break
        excess = np.sum(w[over] - cap)
        w[over] = cap
        under = ~over
        if np.sum(w[under]) <= 0:
            break
        w[under] += excess * (w[under] / np.sum(w[under]))
    return w / w.sum()


def _round_idx_tick(price: float) -> float:
    """Round price to valid IDX equity tick size while staying >= 50 IDR."""
    p = max(float(price), 50.0)
    if p < 200.0:
        tick = 1.0
    elif p < 500.0:
        tick = 2.0
    elif p < 2000.0:
        tick = 5.0
    elif p < 5000.0:
        tick = 10.0
    else:
        tick = 25.0
    return float(max(50.0, round(p / tick) * tick))


def generate_raw_market_data(
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministically simulate IDX LQ45 security metadata, daily OHLCV (with ~1.5% defects), and benchmark."""
    rng = np.random.default_rng(seed)
    dates = _build_trading_calendar()
    n_days = len(dates)
    n_stocks = len(LQ45_UNIVERSE)

    # 1. Security metadata
    raw_ff_mcap = np.array([row[4] * (row[5] * 1e9) * row[6] for row in LQ45_UNIVERSE], dtype=float)
    init_cap_weights = _cap_weights(raw_ff_mcap, cap=0.15)

    meta_rows = []
    for idx, row in enumerate(LQ45_UNIVERSE):
        ticker, name, sector, tier, init_p, shares_bn, ff_pct, _, _, _ = row
        meta_rows.append(
            {
                "ticker": ticker,
                "company_name": name,
                "sector": sector,
                "liquidity_tier": tier,
                "shares_outstanding": float(shares_bn * 1e9),
                "free_float_pct": float(ff_pct),
                "base_cap_weight_hint": float(round(init_cap_weights[idx], 6)),
            }
        )
    metadata_df = pd.DataFrame(meta_rows)

    tickers = [r[0] for r in LQ45_UNIVERSE]
    sectors = [r[2] for r in LQ45_UNIVERSE]
    tiers = [r[3] for r in LQ45_UNIVERSE]
    init_prices = np.array([r[4] for r in LQ45_UNIVERSE], dtype=float)
    shares_arr = np.array([r[5] * 1e9 for r in LQ45_UNIVERSE], dtype=float)
    ff_arr = np.array([r[6] for r in LQ45_UNIVERSE], dtype=float)
    betas = np.array([r[7] for r in LQ45_UNIVERSE], dtype=float)
    idio_vols = np.array([r[8] for r in LQ45_UNIVERSE], dtype=float)
    base_adtv_idr = np.array([r[9] * 1e9 for r in LQ45_UNIVERSE], dtype=float)

    tier_quality_alpha = np.array(
        [0.00015 if t == "Tier-1 Blue Chip" else (0.00005 if t == "Tier-2 Core Liquid" else -0.00018) for t in tiers],
        dtype=float,
    )
    low_vol_alpha = -0.00032 * np.maximum(betas - 1.0, 0.0) - 0.009 * np.maximum(idio_vols - 0.015, 0.0)

    regime_info = _assign_regime_series(dates)
    unique_sectors = sorted(set(sectors))
    sector_to_idx = {s: i for i, s in enumerate(unique_sectors)}
    stock_sector_idx = np.array([sector_to_idx[s] for s in sectors], dtype=int)

    # 2. Simulate stationary GARCH(1,1) market + sector + persistent AR(1) momentum returns
    h_t = 0.0080 ** 2
    alpha_g = 0.07
    beta_g = 0.85
    omega = (0.0080 ** 2) * (1.0 - alpha_g - beta_g)

    # Persistent stock-level fundamental trend (drives 12-1M momentum)
    stock_trend = rng.normal(0.0, 0.00028, size=n_stocks)
    prices = np.zeros((n_days, n_stocks), dtype=float)
    opens = np.zeros((n_days, n_stocks), dtype=float)
    highs = np.zeros((n_days, n_stocks), dtype=float)
    lows = np.zeros((n_days, n_stocks), dtype=float)
    volumes = np.zeros((n_days, n_stocks), dtype=float)
    clean_returns = np.zeros((n_days, n_stocks), dtype=float)

    prices[0] = init_prices.copy()
    opens[0] = init_prices.copy()
    highs[0] = np.array([_round_idx_tick(p * 1.012) for p in init_prices])
    lows[0] = np.array([_round_idx_tick(p * 0.988) for p in init_prices])
    volumes[0] = np.round(base_adtv_idr / init_prices)

    prev_regime = regime_info[0][0]
    for t in range(1, n_days):
        regime_name, mkt_drift, vol_mult = regime_info[t]
        if regime_name != prev_regime:
            # Momentum partial reset at Indonesian macro regime pivots
            stock_trend = 0.35 * stock_trend + rng.normal(0.0, 0.00025, size=n_stocks)
            prev_regime = regime_name

        mkt_z = rng.standard_normal()
        z_innov = np.sqrt(h_t) * mkt_z
        mkt_ret = mkt_drift + z_innov * vol_mult
        h_t = omega + alpha_g * (z_innov ** 2) + beta_g * h_t

        # Sector shocks + regime sector tilts
        sector_shocks = rng.normal(0.0, 0.0032 * vol_mult, size=len(unique_sectors))
        sec_tilts = np.array([SECTOR_REGIME_TILTS[regime_name][s] for s in unique_sectors], dtype=float)
        sector_component = (sector_shocks + sec_tilts)[stock_sector_idx]

        # AR(1) fundamental drift update (half-life ~100 trading days)
        stock_trend = 0.992 * stock_trend + rng.normal(0.0, 0.000095, size=n_stocks)

        # Idiosyncratic shock + occasional retail left-tail jump on high-vol Tier-3 stocks
        idio_z = rng.standard_normal(size=n_stocks)
        jump = np.where(
            rng.random(n_stocks) < (0.005 * np.where(betas > 1.18, 2.0, 0.5)),
            rng.normal(-0.018, 0.010, size=n_stocks),
            0.0,
        )

        daily_r = (
            betas * mkt_ret
            + sector_component
            + stock_trend
            + low_vol_alpha
            + tier_quality_alpha
            + 0.78 * idio_vols * vol_mult * idio_z
            + jump
        )
        daily_r = np.clip(daily_r, -0.18, 0.18)

        raw_close = prices[t - 1] * (1.0 + daily_r)
        tick_close = np.array([_round_idx_tick(p) for p in raw_close], dtype=float)
        actual_r = (tick_close / prices[t - 1]) - 1.0

        prices[t] = tick_close
        clean_returns[t] = actual_r

        gap = rng.normal(0.0, 0.0025, size=n_stocks)
        open_p = np.array([_round_idx_tick(p) for p in prices[t - 1] * (1.0 + gap)], dtype=float)
        intraday_spread = np.abs(actual_r) * 0.65 + idio_vols * rng.uniform(0.45, 1.15, size=n_stocks)
        high_p = np.maximum(open_p, tick_close) * (1.0 + intraday_spread * 0.55)
        low_p = np.minimum(open_p, tick_close) * np.maximum(0.85, 1.0 - intraday_spread * 0.55)

        opens[t] = open_p
        highs[t] = np.maximum(np.maximum(open_p, tick_close), np.array([_round_idx_tick(p) for p in high_p]))
        lows[t] = np.minimum(np.minimum(open_p, tick_close), np.array([_round_idx_tick(p) for p in low_p]))

        # Volume correlates with absolute return + lognormal noise + occasional illiquid lull for Tier-3
        vol_noise = np.exp(rng.normal(0.0, 0.28, size=n_stocks))
        quiet_mult = np.ones(n_stocks, dtype=float)
        if 420 <= t <= 510 or 860 <= t <= 930:
            # Temporary liquidity drought for select Tier-3 names so SQL ADTV >= 5B screen filters them
            tier3_mask = np.array([tr == "Tier-3 Mid Liquid" for tr in tiers])
            quiet_mult = np.where(tier3_mask, 0.42, 1.0)

        target_turnover = base_adtv_idr * quiet_mult * (1.0 + 14.0 * np.abs(actual_r)) * vol_noise
        volumes[t] = np.maximum(10_000.0, np.round(target_turnover / tick_close))

    # 3. Free-float market-cap weighted benchmark (15% single-stock cap, base=1000.0)
    bench_levels = np.zeros(n_days, dtype=float)
    bench_rets = np.zeros(n_days, dtype=float)
    bench_levels[0] = 1000.0
    bench_rets[0] = np.nan
    for t in range(1, n_days):
        lag_ff_mcap = prices[t - 1] * shares_arr * ff_arr
        w_bench = _cap_weights(lag_ff_mcap, cap=0.15)
        b_ret = float(np.sum(w_bench * clean_returns[t]))
        bench_rets[t] = b_ret
        bench_levels[t] = bench_levels[t - 1] * (1.0 + b_ret)

    benchmark_df = pd.DataFrame(
        {
            "trade_date": dates.date,
            "benchmark_level": np.round(bench_levels, 4),
            "market_regime": [r[0] for r in regime_info],
        }
    )

    # 4. Assemble clean price panel, then inject ~1.5% realistic defects for SQL staging audit
    date_col = np.repeat(dates.date, n_stocks)
    ticker_col = np.tile(tickers, n_days)
    clean_prices_df = pd.DataFrame(
        {
            "trade_date": date_col,
            "ticker": ticker_col,
            "open_idr": opens.ravel(),
            "high_idr": highs.ravel(),
            "low_idr": lows.ravel(),
            "close_idr": prices.ravel(),
            "volume_shares": volumes.ravel(),
        }
    )

    n_clean = len(clean_prices_df)
    rng_defect = np.random.default_rng(seed + 101)

    # Corrupt ~0.4% OHLC rows (negative close or high < low)
    n_bad_ohlc = max(20, int(0.004 * n_clean))
    bad_ohlc_idx = rng_defect.choice(n_clean, size=n_bad_ohlc, replace=False)
    half = n_bad_ohlc // 2
    clean_prices_df.loc[bad_ohlc_idx[:half], "close_idr"] = -100.0
    clean_prices_df.loc[bad_ohlc_idx[half:], "high_idr"] = clean_prices_df.loc[bad_ohlc_idx[half:], "low_idr"] * 0.85

    # Corrupt ~0.3% volume rows (negative volume)
    remaining = np.setdiff1d(np.arange(n_clean), bad_ohlc_idx)
    n_bad_vol = max(15, int(0.003 * n_clean))
    bad_vol_idx = rng_defect.choice(remaining, size=n_bad_vol, replace=False)
    clean_prices_df.loc[bad_vol_idx, "volume_shares"] = -500.0

    # Append ~0.5% duplicate (trade_date, ticker) rows + ~0.3% unknown tickers
    n_dups = max(25, int(0.005 * n_clean))
    dup_rows = clean_prices_df.iloc[rng_defect.choice(remaining, size=n_dups, replace=False)].copy()
    dup_rows["volume_shares"] = dup_rows["volume_shares"] * 0.9

    n_unknown = max(15, int(0.003 * n_clean))
    unk_rows = clean_prices_df.iloc[rng_defect.choice(remaining, size=n_unknown, replace=False)].copy()
    unk_rows["ticker"] = rng_defect.choice(["ZZZZ", "XXXX"], size=n_unknown)

    raw_prices_df = pd.concat([clean_prices_df, dup_rows, unk_rows], ignore_index=True)
    # Shuffle slightly so staging deduplication & ordering must work properly
    shuffle_perm = rng_defect.permutation(len(raw_prices_df))
    raw_prices_df = raw_prices_df.iloc[shuffle_perm].reset_index(drop=True)

    return metadata_df, raw_prices_df, benchmark_df


def _read_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Market data file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file extension '{path.suffix}'. Use .csv or .parquet.")


def load_market_data_from_files(
    prices_path: Path,
    metadata_path: Path,
    benchmark_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load IDX market data from local CSV/Parquet files, synthesizing cap-weighted benchmark if omitted."""
    metadata_df = _read_table(metadata_path)
    prices_df = _read_table(prices_path)
    prices_df["trade_date"] = pd.to_datetime(prices_df["trade_date"]).dt.date

    if benchmark_path is not None:
        benchmark_df = _read_table(benchmark_path)
        benchmark_df["trade_date"] = pd.to_datetime(benchmark_df["trade_date"]).dt.date
        return metadata_df, prices_df, benchmark_df

    # Compute cap-weighted benchmark from supplied clean prices & metadata
    merged = prices_df.merge(
        metadata_df[["ticker", "shares_outstanding", "free_float_pct"]],
        on="ticker",
        how="inner",
    ).sort_values(["ticker", "trade_date"])
    merged["ff_mcap"] = merged["close_idr"] * merged["shares_outstanding"] * merged["free_float_pct"]
    merged["lag_ff_mcap"] = merged.groupby("ticker")["ff_mcap"].shift(1)
    merged["ret"] = merged.groupby("ticker")["close_idr"].pct_change()

    dates = sorted(merged["trade_date"].unique())
    level = 1000.0
    bench_rows = []
    for idx, d in enumerate(dates):
        if idx == 0:
            bench_rows.append(
                {
                    "trade_date": d,
                    "benchmark_level": level,
                    "market_regime": _assign_regime_series(pd.DatetimeIndex([pd.Timestamp(d)]))[0][0],
                }
            )
            continue
        day_sub = merged[merged["trade_date"] == d].dropna(subset=["lag_ff_mcap", "ret"])
        w = _cap_weights(day_sub["lag_ff_mcap"].to_numpy(dtype=float), cap=0.15)
        b_ret = float(np.sum(w * day_sub["ret"].to_numpy(dtype=float)))
        level = level * (1.0 + b_ret)
        regime = _assign_regime_series(pd.DatetimeIndex([pd.Timestamp(d)]))[0][0]
        bench_rows.append({"trade_date": d, "benchmark_level": round(level, 4), "market_regime": regime})

    return metadata_df, prices_df, pd.DataFrame(bench_rows)


def load_or_generate_market_data(
    prices_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    benchmark_path: Optional[Path] = None,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load local CSV/Parquet files if both prices_path and metadata_path are provided, else simulate SEED=42."""
    if prices_path is not None and metadata_path is not None:
        return load_market_data_from_files(prices_path, metadata_path, benchmark_path=benchmark_path)
    return generate_raw_market_data(seed=seed)
