"""IDX LQ45 factor & portfolio risk backtest engine."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.contracts import (
    FACTORS,
    MARKET_REGIMES,
    PORTFOLIO_MODES,
    REBALANCE_CADENCES,
    SECTORS,
    validate_backtest_output,
)

TRADING_DAYS_PER_YEAR = 252
DEFAULT_RF_ANNUAL = 0.055
DEFAULT_COST_BPS = 25.0
DEFAULT_INITIAL_NAV_IDR = 100_000_000_000.0
DEFAULT_TILT_STRENGTH = 0.75
MAX_SINGLE_WEIGHT = 0.15

FACTOR_Z_COL = {
    "composite": "z_composite",
    "momentum": "z_momentum",
    "low_vol": "z_low_vol",
    "liquidity": "z_liquidity",
}

FACTOR_Q_COL = {
    "composite": "q_composite",
    "momentum": "q_momentum",
    "low_vol": "q_low_vol",
    "liquidity": "q_liquidity",
}

REBALANCE_FLAG_COL = {
    "weekly": "is_week_start",
    "monthly": "is_month_start",
    "quarterly": "is_quarter_start",
}


def _cap_and_normalize_weights(raw_weights: np.ndarray, max_weight: float = MAX_SINGLE_WEIGHT) -> np.ndarray:
    """Normalize positive weights to sum to 1.0 with an iterative single-name cap."""
    w = np.maximum(np.asarray(raw_weights, dtype=float), 0.0)
    n = len(w)
    if n == 0:
        return w
    total = float(w.sum())
    if total <= 0.0:
        w = np.full(n, 1.0 / n, dtype=float)
    else:
        w = w / total

    effective_cap = max(float(max_weight), (1.0 / n) + 1e-12)
    for _ in range(25):
        over = w > effective_cap
        if not np.any(over):
            break
        excess = float(np.sum(w[over] - effective_cap))
        w[over] = effective_cap
        under = ~over
        under_sum = float(np.sum(w[under]))
        if under_sum <= 0.0:
            break
        w[under] += excess * (w[under] / under_sum)
    # Final exact normalization without exceeding effective_cap
    under = w < effective_cap - 1e-12
    if np.any(under):
        residual = 1.0 - float(np.sum(w))
        w[under] += residual * (w[under] / float(np.sum(w[under])))
    return w


def compute_benchmark_weights(day_df: pd.DataFrame, max_weight: float = MAX_SINGLE_WEIGHT) -> pd.Series:
    """Compute IDX LQ45 lagged free-float market-cap weights capped at 15%."""
    raw = day_df["lag_free_float_mcap_idr"].to_numpy(dtype=float)
    capped = _cap_and_normalize_weights(raw, max_weight=max_weight)
    return pd.Series(capped, index=day_df["ticker"].tolist(), dtype=float)


def compute_target_weights(
    day_df: pd.DataFrame,
    factor: str = "composite",
    mode: str = "tilted",
    tilt_strength: float = DEFAULT_TILT_STRENGTH,
    top_k: Optional[int] = None,
    max_weight: float = MAX_SINGLE_WEIGHT,
) -> pd.Series:
    """Compute target portfolio weights for a single rebalance date."""
    if factor not in FACTORS:
        raise ValueError(f"Unsupported factor '{factor}'. Expected one of {FACTORS}.")
    if mode not in PORTFOLIO_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Expected one of {PORTFOLIO_MODES}.")

    z_col = FACTOR_Z_COL[factor]
    q_col = FACTOR_Q_COL[factor]
    ordered = day_df.sort_values([z_col, "ticker"], ascending=[False, True]).reset_index(drop=True)
    tickers = ordered["ticker"].tolist()

    if mode == "tilted":
        bench_w = _cap_and_normalize_weights(
            ordered["lag_free_float_mcap_idr"].to_numpy(dtype=float),
            max_weight=max_weight,
        )
        z_vals = ordered[z_col].to_numpy(dtype=float)
        tilted = bench_w * np.exp(float(tilt_strength) * z_vals)
        if top_k is not None and top_k > 0 and top_k < len(ordered):
            mask = np.zeros(len(ordered), dtype=bool)
            mask[:top_k] = True
            tilted = np.where(mask, tilted, 0.0)
        weights = _cap_and_normalize_weights(tilted, max_weight=max_weight)
        return pd.Series(weights, index=tickers, dtype=float)

    if mode == "top-k":
        k = int(top_k) if (top_k is not None and top_k > 0) else 15
        k = min(k, len(ordered))
        raw = np.zeros(len(ordered), dtype=float)
        raw[:k] = 1.0 / k
        weights = _cap_and_normalize_weights(raw, max_weight=max_weight)
        return pd.Series(weights, index=tickers, dtype=float)

    if mode == "quintile-long":
        mask = ordered[q_col].to_numpy(dtype=int) == 5
        raw = np.where(mask, 1.0, 0.0)
        weights = _cap_and_normalize_weights(raw, max_weight=max_weight)
        return pd.Series(weights, index=tickers, dtype=float)

    # mode == "long-short" (Q5 long +1.0, Q1 short -1.0)
    q_vals = ordered[q_col].to_numpy(dtype=int)
    n5 = int(np.sum(q_vals == 5))
    n1 = int(np.sum(q_vals == 1))
    w = np.zeros(len(ordered), dtype=float)
    if n5 > 0:
        w[q_vals == 5] = 1.0 / n5
    if n1 > 0:
        w[q_vals == 1] = -1.0 / n1
    return pd.Series(w, index=tickers, dtype=float)


def compute_max_drawdown_stats(returns: np.ndarray) -> Tuple[np.ndarray, float, int]:
    """Compute daily underwater drawdown series, max drawdown, and max drawdown duration in trading days."""
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return np.array([], dtype=float), 0.0, 0
    wealth = np.cumprod(1.0 + r)
    wealth_with_init = np.concatenate(([1.0], wealth))
    running_peak = np.maximum.accumulate(wealth_with_init)[1:]
    drawdown = (wealth / running_peak) - 1.0
    max_dd = float(np.min(drawdown))

    max_dur = 0
    cur_dur = 0
    for dd in drawdown:
        if dd < -1e-12:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
        else:
            cur_dur = 0
    return drawdown, max_dd, int(max_dur)


def compute_performance_metrics(
    returns: np.ndarray,
    benchmark_returns: np.ndarray,
    turnover_series: Optional[np.ndarray] = None,
    cost_drag_series: Optional[np.ndarray] = None,
    initial_nav_idr: float = DEFAULT_INITIAL_NAV_IDR,
    rf_annual: float = DEFAULT_RF_ANNUAL,
    cost_bps: float = DEFAULT_COST_BPS,
    factor: str = "composite",
    mode: str = "tilted",
    rebalance: str = "monthly",
) -> Dict[str, Any]:
    """Compute annualized return, volatility, Sharpe, Sortino, Calmar, drawdown, TE, IR, and turnover stats."""
    r = np.asarray(returns, dtype=float)
    b = np.asarray(benchmark_returns, dtype=float)
    n_days = len(r)
    if n_days == 0:
        raise ValueError("Cannot compute performance metrics on empty return series.")

    wealth = np.cumprod(1.0 + r)
    total_return = float(wealth[-1] - 1.0)
    ann_return = float((1.0 + total_return) ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)

    ann_vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if n_days > 1 else 0.0
    mean_ann = float(np.mean(r) * TRADING_DAYS_PER_YEAR)
    sharpe = float((mean_ann - rf_annual) / ann_vol) if ann_vol > 1e-12 else 0.0

    rf_daily = rf_annual / TRADING_DAYS_PER_YEAR
    downside_diff = np.minimum(r - rf_daily, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sortino = float((mean_ann - rf_annual) / downside_dev) if downside_dev > 1e-12 else 0.0

    _, max_dd, max_dd_dur = compute_max_drawdown_stats(r)
    calmar = float(ann_return / abs(max_dd)) if max_dd < -1e-12 else 0.0

    active_r = r - b
    te = float(np.std(active_r, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if n_days > 1 else 0.0
    ir = float((np.mean(active_r) * TRADING_DAYS_PER_YEAR) / te) if te > 1e-12 else 0.0

    b_var = float(np.var(b, ddof=1)) if n_days > 1 else 0.0
    beta = float(np.cov(r, b, ddof=1)[0, 1] / b_var) if b_var > 1e-16 else 0.0
    ann_alpha = float(((np.mean(r) - rf_daily) - beta * (np.mean(b) - rf_daily)) * TRADING_DAYS_PER_YEAR)

    t_ser = np.zeros(n_days, dtype=float) if turnover_series is None else np.asarray(turnover_series, dtype=float)
    c_ser = np.zeros(n_days, dtype=float) if cost_drag_series is None else np.asarray(cost_drag_series, dtype=float)

    ann_turnover = float(np.sum(t_ser) * (TRADING_DAYS_PER_YEAR / n_days))
    ann_cost_drag_bps = float(np.mean(c_ser) * TRADING_DAYS_PER_YEAR * 10_000.0)

    # Track cumulative IDR transaction cost paid against prevailing NAV
    prev_wealth = np.concatenate(([1.0], wealth[:-1]))
    cum_cost_idr = float(np.sum(prev_wealth * initial_nav_idr * c_ser))
    final_nav_idr = float(initial_nav_idr * wealth[-1])

    return {
        "factor": factor,
        "mode": mode,
        "rebalance": rebalance,
        "cost_bps": float(cost_bps),
        "trading_days": int(n_days),
        "total_return": total_return,
        "annualized_return": ann_return,
        "annualized_volatility": max(ann_vol, 1e-9),
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "max_drawdown": max_dd,
        "max_drawdown_duration_days": max_dd_dur,
        "tracking_error": te,
        "information_ratio": ir,
        "beta_to_benchmark": beta,
        "annualized_alpha": ann_alpha,
        "annualized_turnover": ann_turnover,
        "annualized_cost_drag_bps": ann_cost_drag_bps,
        "cumulative_cost_idr": cum_cost_idr,
        "final_nav_idr": final_nav_idr,
    }


def _drift_weights(
    active_weights: Dict[str, float],
    day_returns: Dict[str, float],
    long_short: bool = False,
) -> Dict[str, float]:
    """Advance portfolio weights by realized daily returns."""
    if not active_weights:
        return {}
    if not long_short:
        grown = {t: w * (1.0 + day_returns.get(t, 0.0)) for t, w in active_weights.items() if abs(w) > 0.0}
        tot = sum(grown.values())
        if tot <= 0.0:
            return active_weights
        return {t: w / tot for t, w in grown.items()}

    longs = {t: w * (1.0 + day_returns.get(t, 0.0)) for t, w in active_weights.items() if w > 0.0}
    shorts = {t: abs(w) * (1.0 + day_returns.get(t, 0.0)) for t, w in active_weights.items() if w < 0.0}
    l_sum = sum(longs.values())
    s_sum = sum(shorts.values())
    out: Dict[str, float] = {}
    if l_sum > 0.0:
        for t, w in longs.items():
            out[t] = w / l_sum
    if s_sum > 0.0:
        for t, w in shorts.items():
            out[t] = -w / s_sum
    return out


def run_backtest(
    panel_df: pd.DataFrame,
    factor: str = "composite",
    mode: str = "tilted",
    rebalance: str = "monthly",
    cost_bps: float = DEFAULT_COST_BPS,
    top_k: Optional[int] = None,
    tilt_strength: float = DEFAULT_TILT_STRENGTH,
    initial_nav_idr: float = DEFAULT_INITIAL_NAV_IDR,
    rf_annual: float = DEFAULT_RF_ANNUAL,
) -> Dict[str, Any]:
    """Run a point-in-time portfolio backtest over mart_factor_panel."""
    if factor not in FACTORS:
        raise ValueError(f"Invalid factor '{factor}'. Choose from {FACTORS}.")
    if mode not in PORTFOLIO_MODES:
        raise ValueError(f"Invalid mode '{mode}'. Choose from {PORTFOLIO_MODES}.")
    if rebalance not in REBALANCE_CADENCES:
        raise ValueError(f"Invalid rebalance '{rebalance}'. Choose from {REBALANCE_CADENCES}.")
    if cost_bps < 0.0:
        raise ValueError("cost_bps must be >= 0.")

    df = panel_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["trade_date", "ticker"]).reset_index(drop=True)

    reb_flag_col = REBALANCE_FLAG_COL[rebalance]
    long_short = mode == "long-short"

    grouped_days = list(df.groupby("trade_date", sort=True))
    n_days = len(grouped_days)
    if n_days == 0:
        raise ValueError("panel_df is empty.")

    daily_records: List[Dict[str, Any]] = []
    holdings_records: List[Dict[str, Any]] = []
    prev_drifted_weights: Dict[str, float] = {}

    for day_idx, (dt, day_df) in enumerate(grouped_days):
        day_tickers = day_df["ticker"].tolist()
        day_ret_map = dict(zip(day_tickers, day_df["daily_return"].to_numpy(dtype=float)))
        bench_ret = float(day_df["benchmark_return"].iloc[0])
        regime = str(day_df["market_regime"].iloc[0])
        is_reb = 1 if (day_idx == 0 or int(day_df[reb_flag_col].iloc[0]) == 1) else 0

        if is_reb == 1:
            target_series = compute_target_weights(
                day_df,
                factor=factor,
                mode=mode,
                tilt_strength=tilt_strength,
                top_k=top_k,
            )
            active_weights = {t: float(w) for t, w in target_series.items() if abs(float(w)) > 1e-12}
            if day_idx == 0:
                two_way_turnover = 0.0
            else:
                all_names = set(prev_drifted_weights.keys()) | set(active_weights.keys())
                two_way_turnover = float(
                    sum(abs(active_weights.get(t, 0.0) - prev_drifted_weights.get(t, 0.0)) for t in all_names)
                )
            one_way_turnover = 0.5 * two_way_turnover
            cost_drag = two_way_turnover * (float(cost_bps) / 10_000.0)

            bench_w = compute_benchmark_weights(day_df)
            meta_lookup = day_df.set_index("ticker")
            for t in day_tickers:
                pw = active_weights.get(t, 0.0)
                bw = float(bench_w.get(t, 0.0))
                if abs(pw) > 1e-12 or bw > 1e-12:
                    row_m = meta_lookup.loc[t]
                    holdings_records.append(
                        {
                            "trade_date": dt.date(),
                            "ticker": t,
                            "company_name": str(row_m["company_name"]),
                            "sector": str(row_m["sector"]),
                            "liquidity_tier": str(row_m["liquidity_tier"]),
                            "portfolio_weight": pw,
                            "benchmark_weight": bw,
                            "active_weight": pw - bw,
                            "z_momentum": float(row_m["z_momentum"]),
                            "z_low_vol": float(row_m["z_low_vol"]),
                            "z_liquidity": float(row_m["z_liquidity"]),
                            "z_composite": float(row_m["z_composite"]),
                            "vol_60d_lag": float(row_m["vol_60d_lag"]),
                            "adtv_20d_idr_lag": float(row_m["adtv_20d_idr_lag"]),
                        }
                    )
        else:
            # Re-align drifted weights to tradable securities present on date dt
            if not long_short:
                avail = {t: prev_drifted_weights[t] for t in day_tickers if t in prev_drifted_weights}
                tot = sum(avail.values())
                active_weights = {t: w / tot for t, w in avail.items()} if tot > 0.0 else {}
            else:
                l_avail = {t: w for t, w in prev_drifted_weights.items() if t in day_ret_map and w > 0.0}
                s_avail = {t: w for t, w in prev_drifted_weights.items() if t in day_ret_map and w < 0.0}
                l_tot = sum(l_avail.values())
                s_tot = sum(abs(v) for v in s_avail.values())
                active_weights = {}
                if l_tot > 0.0:
                    for t, w in l_avail.items():
                        active_weights[t] = w / l_tot
                if s_tot > 0.0:
                    for t, w in s_avail.items():
                        active_weights[t] = w / s_tot
            one_way_turnover = 0.0
            cost_drag = 0.0

        gross_ret = float(sum(w * day_ret_map.get(t, 0.0) for t, w in active_weights.items()))
        net_ret = float(gross_ret - cost_drag)
        prev_drifted_weights = _drift_weights(active_weights, day_ret_map, long_short=long_short)

        daily_records.append(
            {
                "trade_date": dt.date(),
                "market_regime": regime,
                "gross_return": gross_ret,
                "net_return": net_ret,
                "benchmark_return": bench_ret,
                "active_return_net": net_ret - bench_ret,
                "one_way_turnover": one_way_turnover,
                "cost_drag": cost_drag,
                "is_rebalance": is_reb,
            }
        )

    daily_df = pd.DataFrame(daily_records)
    gross_r = daily_df["gross_return"].to_numpy(dtype=float)
    net_r = daily_df["net_return"].to_numpy(dtype=float)
    bench_r = daily_df["benchmark_return"].to_numpy(dtype=float)
    to_ser = daily_df["one_way_turnover"].to_numpy(dtype=float)
    cost_ser = daily_df["cost_drag"].to_numpy(dtype=float)

    daily_df["wealth_gross"] = np.cumprod(1.0 + gross_r)
    daily_df["wealth_net"] = np.cumprod(1.0 + net_r)
    daily_df["wealth_benchmark"] = np.cumprod(1.0 + bench_r)
    daily_df["nav_gross_idr"] = daily_df["wealth_gross"] * initial_nav_idr
    daily_df["nav_net_idr"] = daily_df["wealth_net"] * initial_nav_idr
    daily_df["nav_benchmark_idr"] = daily_df["wealth_benchmark"] * initial_nav_idr

    dd_gross, _, _ = compute_max_drawdown_stats(gross_r)
    dd_net, _, _ = compute_max_drawdown_stats(net_r)
    dd_bench, _, _ = compute_max_drawdown_stats(bench_r)
    daily_df["drawdown_gross"] = dd_gross
    daily_df["drawdown_net"] = dd_net
    daily_df["drawdown_benchmark"] = dd_bench

    net_summary = compute_performance_metrics(
        net_r,
        bench_r,
        turnover_series=to_ser,
        cost_drag_series=cost_ser,
        initial_nav_idr=initial_nav_idr,
        rf_annual=rf_annual,
        cost_bps=cost_bps,
        factor=factor,
        mode=mode,
        rebalance=rebalance,
    )
    gross_summary = compute_performance_metrics(
        gross_r,
        bench_r,
        turnover_series=to_ser,
        cost_drag_series=np.zeros_like(cost_ser),
        initial_nav_idr=initial_nav_idr,
        rf_annual=rf_annual,
        cost_bps=0.0,
        factor=factor,
        mode=mode,
        rebalance=rebalance,
    )
    bench_summary = compute_performance_metrics(
        bench_r,
        bench_r,
        turnover_series=np.zeros_like(to_ser),
        cost_drag_series=np.zeros_like(cost_ser),
        initial_nav_idr=initial_nav_idr,
        rf_annual=rf_annual,
        cost_bps=0.0,
        factor=factor,
        mode=mode,
        rebalance=rebalance,
    )

    # Monthly hit rate vs benchmark (net)
    monthly_df = daily_df.copy()
    monthly_df["ym"] = pd.to_datetime(monthly_df["trade_date"]).dt.to_period("M")
    m_port = monthly_df.groupby("ym")["net_return"].apply(lambda s: float(np.prod(1.0 + s) - 1.0))
    m_bench = monthly_df.groupby("ym")["benchmark_return"].apply(lambda s: float(np.prod(1.0 + s) - 1.0))
    net_summary["monthly_hit_rate_vs_bench"] = float((m_port > m_bench).mean()) if len(m_port) > 0 else 0.0

    validate_backtest_output(daily_df, net_summary)

    return {
        "config": {
            "factor": factor,
            "mode": mode,
            "rebalance": rebalance,
            "cost_bps": float(cost_bps),
            "top_k": top_k,
            "tilt_strength": float(tilt_strength),
            "initial_nav_idr": float(initial_nav_idr),
            "rf_annual": float(rf_annual),
        },
        "daily_df": daily_df,
        "holdings_df": pd.DataFrame(holdings_records),
        "net_metrics": net_summary,
        "gross_metrics": gross_summary,
        "benchmark_metrics": bench_summary,
    }


def run_quintile_analysis(
    panel_df: pd.DataFrame,
    rebalance: str = "monthly",
    cost_bps: float = DEFAULT_COST_BPS,
    rf_annual: float = DEFAULT_RF_ANNUAL,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate Q1..Q5 and Q5-Q1 long-short spread across all 4 factors."""
    df = panel_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["trade_date", "ticker"]).reset_index(drop=True)
    reb_flag_col = REBALANCE_FLAG_COL[rebalance]
    grouped_days = list(df.groupby("trade_date", sort=True))

    summary_rows: List[Dict[str, Any]] = []
    spread_daily_rows: List[Dict[str, Any]] = []

    for factor in FACTORS:
        q_col = FACTOR_Q_COL[factor]
        q_returns: Dict[int, List[float]] = {q: [] for q in range(1, 6)}
        q_turnovers: Dict[int, List[float]] = {q: [] for q in range(1, 6)}
        prev_w: Dict[int, Dict[str, float]] = {q: {} for q in range(1, 6)}
        bench_rets: List[float] = []
        dates_list: List[Any] = []

        for day_idx, (dt, day_df) in enumerate(grouped_days):
            dates_list.append(dt.date())
            bench_rets.append(float(day_df["benchmark_return"].iloc[0]))
            is_reb = day_idx == 0 or int(day_df[reb_flag_col].iloc[0]) == 1
            tickers = day_df["ticker"].tolist()
            ret_map = dict(zip(tickers, day_df["daily_return"].to_numpy(dtype=float)))
            q_arr = day_df[q_col].to_numpy(dtype=int)

            for q in range(1, 6):
                if is_reb:
                    q_tickers = [t for t, qv in zip(tickers, q_arr) if qv == q]
                    w_target = {t: 1.0 / len(q_tickers) for t in q_tickers} if q_tickers else {}
                    if day_idx == 0:
                        two_way_to = 0.0
                    else:
                        all_t = set(prev_w[q].keys()) | set(w_target.keys())
                        two_way_to = float(sum(abs(w_target.get(t, 0.0) - prev_w[q].get(t, 0.0)) for t in all_t))
                    w_active = w_target
                    q_turnovers[q].append(0.5 * two_way_to)
                else:
                    avail = {t: prev_w[q][t] for t in tickers if t in prev_w[q]}
                    tot = sum(avail.values())
                    w_active = {t: v / tot for t, v in avail.items()} if tot > 0 else {}
                    q_turnovers[q].append(0.0)

                r_q = float(sum(w * ret_map.get(t, 0.0) for t, w in w_active.items()))
                q_returns[q].append(r_q)
                prev_w[q] = _drift_weights(w_active, ret_map, long_short=False)

        b_arr = np.asarray(bench_rets, dtype=float)
        for q in range(1, 6):
            r_arr = np.asarray(q_returns[q], dtype=float)
            to_arr = np.asarray(q_turnovers[q], dtype=float)
            cost_arr = 2.0 * to_arr * (cost_bps / 10_000.0)
            m_gross = compute_performance_metrics(r_arr, b_arr, to_arr, np.zeros_like(cost_arr), rf_annual=rf_annual, cost_bps=0.0, factor=factor, mode="quintile-long", rebalance=rebalance)
            m_net = compute_performance_metrics(r_arr - cost_arr, b_arr, to_arr, cost_arr, rf_annual=rf_annual, cost_bps=cost_bps, factor=factor, mode="quintile-long", rebalance=rebalance)
            summary_rows.append(
                {
                    "factor": factor,
                    "bucket": f"Q{q}",
                    "gross_ann_return": m_gross["annualized_return"],
                    "net_ann_return": m_net["annualized_return"],
                    "ann_volatility": m_net["annualized_volatility"],
                    "gross_sharpe": m_gross["sharpe_ratio"],
                    "net_sharpe": m_net["sharpe_ratio"],
                    "max_drawdown": m_net["max_drawdown"],
                    "annualized_turnover": m_net["annualized_turnover"],
                }
            )

        # Q5 - Q1 Long-Short spread
        ls_res = run_backtest(
            df,
            factor=factor,
            mode="long-short",
            rebalance=rebalance,
            cost_bps=cost_bps,
            rf_annual=rf_annual,
        )
        ls_daily = ls_res["daily_df"]
        ls_gross = ls_res["gross_metrics"]
        ls_net = ls_res["net_metrics"]
        summary_rows.append(
            {
                "factor": factor,
                "bucket": "Q5-Q1",
                "gross_ann_return": ls_gross["annualized_return"],
                "net_ann_return": ls_net["annualized_return"],
                "ann_volatility": ls_net["annualized_volatility"],
                "gross_sharpe": ls_gross["sharpe_ratio"],
                "net_sharpe": ls_net["sharpe_ratio"],
                "max_drawdown": ls_net["max_drawdown"],
                "annualized_turnover": ls_net["annualized_turnover"],
            }
        )
        for row in ls_daily.to_dict(orient="records"):
            spread_daily_rows.append(
                {
                    "trade_date": row["trade_date"],
                    "factor": factor,
                    "gross_spread_return": float(row["gross_return"]),
                    "net_spread_return": float(row["net_return"]),
                    "wealth_spread_gross": float(row["wealth_gross"]),
                    "wealth_spread_net": float(row["wealth_net"]),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(spread_daily_rows)


def compute_rolling_metrics(
    daily_df: pd.DataFrame,
    window: int = 126,
    rf_annual: float = DEFAULT_RF_ANNUAL,
) -> pd.DataFrame:
    """Compute rolling annualized Sharpe, volatility, tracking error, and Information Ratio."""
    df = daily_df[["trade_date", "net_return", "benchmark_return", "active_return_net"]].copy()
    rf_daily = rf_annual / TRADING_DAYS_PER_YEAR
    sqrt_252 = np.sqrt(TRADING_DAYS_PER_YEAR)

    roll_vol_net = df["net_return"].rolling(window).std(ddof=1) * sqrt_252
    roll_vol_bench = df["benchmark_return"].rolling(window).std(ddof=1) * sqrt_252
    roll_mean_net = (df["net_return"].rolling(window).mean() - rf_daily) * TRADING_DAYS_PER_YEAR
    roll_mean_bench = (df["benchmark_return"].rolling(window).mean() - rf_daily) * TRADING_DAYS_PER_YEAR

    roll_te = df["active_return_net"].rolling(window).std(ddof=1) * sqrt_252
    roll_active_mean = df["active_return_net"].rolling(window).mean() * TRADING_DAYS_PER_YEAR

    out = pd.DataFrame(
        {
            "trade_date": df["trade_date"],
            "rolling_vol_net": roll_vol_net,
            "rolling_vol_bench": roll_vol_bench,
            "rolling_sharpe_net": roll_mean_net / roll_vol_net.replace(0.0, np.nan),
            "rolling_sharpe_bench": roll_mean_bench / roll_vol_bench.replace(0.0, np.nan),
            "rolling_tracking_error": roll_te,
            "rolling_ir": roll_active_mean / roll_te.replace(0.0, np.nan),
        }
    )
    return out.dropna().reset_index(drop=True)


def compute_regime_performance(
    daily_df: pd.DataFrame,
    rf_annual: float = DEFAULT_RF_ANNUAL,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Slice performance by Indonesian macro regime and by calendar year."""
    df = daily_df.copy()
    df["year"] = pd.to_datetime(df["trade_date"]).dt.year.astype(str)

    def _slice_table(group_col: str, order: Optional[Sequence[str]] = None) -> pd.DataFrame:
        rows = []
        keys = list(order) if order is not None else sorted(df[group_col].unique().tolist())
        for key in keys:
            sub = df[df[group_col] == key]
            if sub.empty:
                continue
            net_m = compute_performance_metrics(
                sub["net_return"].to_numpy(dtype=float),
                sub["benchmark_return"].to_numpy(dtype=float),
                sub["one_way_turnover"].to_numpy(dtype=float),
                sub["cost_drag"].to_numpy(dtype=float),
                rf_annual=rf_annual,
            )
            bench_m = compute_performance_metrics(
                sub["benchmark_return"].to_numpy(dtype=float),
                sub["benchmark_return"].to_numpy(dtype=float),
                rf_annual=rf_annual,
            )
            rows.append(
                {
                    "slice_name": key,
                    "trading_days": int(len(sub)),
                    "start_date": str(sub["trade_date"].iloc[0]),
                    "end_date": str(sub["trade_date"].iloc[-1]),
                    "net_ann_return": net_m["annualized_return"],
                    "bench_ann_return": bench_m["annualized_return"],
                    "active_ann_return": net_m["annualized_return"] - bench_m["annualized_return"],
                    "net_ann_vol": net_m["annualized_volatility"],
                    "bench_ann_vol": bench_m["annualized_volatility"],
                    "net_sharpe": net_m["sharpe_ratio"],
                    "bench_sharpe": bench_m["sharpe_ratio"],
                    "information_ratio": net_m["information_ratio"],
                    "net_max_drawdown": net_m["max_drawdown"],
                    "bench_max_drawdown": bench_m["max_drawdown"],
                }
            )
        return pd.DataFrame(rows)

    regime_df = _slice_table("market_regime", order=MARKET_REGIMES)
    year_df = _slice_table("year")
    return regime_df, year_df


def compute_sector_and_holdings_attribution(
    panel_df: pd.DataFrame,
    holdings_df: pd.DataFrame,
    as_of_date: Optional[str] = None,
    top_n: int = 10,
) -> Dict[str, Any]:
    """Compute sector weights, covariance-based Euler risk contributions, and latest holdings snapshot."""
    if holdings_df.empty:
        raise ValueError("holdings_df is empty.")

    h = holdings_df.copy()
    h["trade_date"] = pd.to_datetime(h["trade_date"])

    if as_of_date is not None:
        target_ts = pd.Timestamp(as_of_date)
        eligible_dates = h[h["trade_date"] <= target_ts]["trade_date"]
        if eligible_dates.empty:
            raise ValueError(f"No rebalance holdings found on or before {as_of_date}.")
        snap_date = eligible_dates.max()
    else:
        snap_date = h["trade_date"].max()

    snap = h[h["trade_date"] == snap_date].copy()
    snap = snap.sort_values(["portfolio_weight", "ticker"], ascending=[False, True]).reset_index(drop=True)

    # Full-sample constituent return covariance for Euler variance risk contribution
    ret_pivot = (
        panel_df.pivot(index="trade_date", columns="ticker", values="daily_return")
        .fillna(0.0)
    )
    all_tickers = ret_pivot.columns.tolist()
    cov_matrix = (ret_pivot.cov().to_numpy(dtype=float)) * TRADING_DAYS_PER_YEAR

    w_map = dict(zip(snap["ticker"], snap["portfolio_weight"]))
    b_map = dict(zip(snap["ticker"], snap["benchmark_weight"]))
    w_vec = np.array([w_map.get(t, 0.0) for t in all_tickers], dtype=float)
    b_vec = np.array([b_map.get(t, 0.0) for t in all_tickers], dtype=float)

    port_var = float(w_vec @ cov_matrix @ w_vec)
    marginal_contrib = cov_matrix @ w_vec
    ticker_risk_share = (
        (w_vec * marginal_contrib) / port_var
        if port_var > 1e-14
        else np.full(len(all_tickers), 1.0 / len(all_tickers))
    )
    risk_share_map = dict(zip(all_tickers, ticker_risk_share))

    # Sector average weight across all rebalance snapshots + latest variance risk contribution
    avg_sec = (
        h.groupby(["trade_date", "sector"])[["portfolio_weight", "benchmark_weight"]]
        .sum()
        .reset_index()
        .groupby("sector")[["portfolio_weight", "benchmark_weight"]]
        .mean()
    )

    ticker_sector_map = dict(zip(snap["ticker"], snap["sector"]))
    sector_rows: List[Dict[str, Any]] = []
    for sec in SECTORS:
        latest_sub = snap[snap["sector"] == sec]
        latest_pw = float(latest_sub["portfolio_weight"].sum())
        latest_bw = float(latest_sub["benchmark_weight"].sum())
        avg_pw = float(avg_sec.loc[sec, "portfolio_weight"]) if sec in avg_sec.index else 0.0
        avg_bw = float(avg_sec.loc[sec, "benchmark_weight"]) if sec in avg_sec.index else 0.0
        sec_risk = float(sum(risk_share_map.get(t, 0.0) for t in all_tickers if ticker_sector_map.get(t) == sec))
        sector_rows.append(
            {
                "sector": sec,
                "avg_portfolio_weight": avg_pw,
                "avg_benchmark_weight": avg_bw,
                "avg_active_weight": avg_pw - avg_bw,
                "latest_portfolio_weight": latest_pw,
                "latest_benchmark_weight": latest_bw,
                "latest_active_weight": latest_pw - latest_bw,
                "risk_contribution_pct": sec_risk,
            }
        )
    sector_df = pd.DataFrame(sector_rows)

    # Portfolio concentration & weighted factor exposures
    pw_arr = snap["portfolio_weight"].to_numpy(dtype=float)
    hhi = float(np.sum(pw_arr ** 2))
    eff_n = float(1.0 / hhi) if hhi > 1e-12 else 0.0
    weighted_exposures = {
        "z_momentum": float(np.sum(pw_arr * snap["z_momentum"].to_numpy(dtype=float))),
        "z_low_vol": float(np.sum(pw_arr * snap["z_low_vol"].to_numpy(dtype=float))),
        "z_liquidity": float(np.sum(pw_arr * snap["z_liquidity"].to_numpy(dtype=float))),
        "z_composite": float(np.sum(pw_arr * snap["z_composite"].to_numpy(dtype=float))),
    }

    held_snap = snap[snap["portfolio_weight"].abs() > 1e-9].copy()
    top_holdings = held_snap.head(top_n).to_dict(orient="records")
    bottom_holdings = (
        snap.sort_values(["active_weight", "ticker"], ascending=[True, True])
        .head(top_n)
        .to_dict(orient="records")
    )

    return {
        "as_of_date": snap_date.strftime("%Y-%m-%d"),
        "held_count": int(len(held_snap)),
        "hhi": hhi,
        "effective_n": eff_n,
        "annualized_ex_post_cov_vol": float(np.sqrt(max(port_var, 0.0))),
        "weighted_exposures": weighted_exposures,
        "sector_attribution": sector_df,
        "top_holdings": top_holdings,
        "bottom_active_holdings": bottom_holdings,
    }


def run_cost_sensitivity(
    panel_df: pd.DataFrame,
    factor: str = "composite",
    mode: str = "tilted",
    rebalance: str = "monthly",
    cost_grid: Iterable[float] = (0.0, 10.0, 15.0, 25.0, 40.0, 60.0, 80.0, 100.0),
    tilt_strength: float = DEFAULT_TILT_STRENGTH,
    top_k: Optional[int] = None,
    rf_annual: float = DEFAULT_RF_ANNUAL,
) -> pd.DataFrame:
    """Sweep one-way transaction costs (bps) and measure net return, Sharpe, and IR decay."""
    rows: List[Dict[str, Any]] = []
    for bps in cost_grid:
        res = run_backtest(
            panel_df,
            factor=factor,
            mode=mode,
            rebalance=rebalance,
            cost_bps=float(bps),
            top_k=top_k,
            tilt_strength=tilt_strength,
            rf_annual=rf_annual,
        )
        m = res["net_metrics"]
        b = res["benchmark_metrics"]
        rows.append(
            {
                "cost_bps": float(bps),
                "net_ann_return": m["annualized_return"],
                "bench_ann_return": b["annualized_return"],
                "excess_ann_return": m["annualized_return"] - b["annualized_return"],
                "net_sharpe": m["sharpe_ratio"],
                "information_ratio": m["information_ratio"],
                "annualized_cost_drag_bps": m["annualized_cost_drag_bps"],
                "cumulative_cost_idr": m["cumulative_cost_idr"],
                "final_nav_idr": m["final_nav_idr"],
            }
        )
    return pd.DataFrame(rows)


def run_rebalance_sensitivity(
    panel_df: pd.DataFrame,
    factor: str = "composite",
    mode: str = "tilted",
    cost_bps: float = DEFAULT_COST_BPS,
    tilt_strength: float = DEFAULT_TILT_STRENGTH,
    top_k: Optional[int] = None,
    rf_annual: float = DEFAULT_RF_ANNUAL,
) -> pd.DataFrame:
    """Compare weekly, monthly, and quarterly rebalance cadences under identical transaction costs."""
    rows: List[Dict[str, Any]] = []
    for cadence in REBALANCE_CADENCES:
        res = run_backtest(
            panel_df,
            factor=factor,
            mode=mode,
            rebalance=cadence,
            cost_bps=cost_bps,
            top_k=top_k,
            tilt_strength=tilt_strength,
            rf_annual=rf_annual,
        )
        g = res["gross_metrics"]
        m = res["net_metrics"]
        rows.append(
            {
                "rebalance": cadence,
                "gross_ann_return": g["annualized_return"],
                "net_ann_return": m["annualized_return"],
                "net_ann_vol": m["annualized_volatility"],
                "net_sharpe": m["sharpe_ratio"],
                "information_ratio": m["information_ratio"],
                "max_drawdown": m["max_drawdown"],
                "annualized_turnover": m["annualized_turnover"],
                "annualized_cost_drag_bps": m["annualized_cost_drag_bps"],
            }
        )
    return pd.DataFrame(rows)
