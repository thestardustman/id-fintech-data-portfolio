-- 03_marts_factor_returns.sql
-- Cross-sectional winsorization (5th/95th pct), z-scoring, composite factor scoring,
-- deterministic quintile assignments, calendar rebalance flags, and quintile return marts.

CREATE OR REPLACE TABLE mart_factor_panel AS
WITH INVESTABLE AS (
    SELECT *
    FROM int_point_in_time_signals
    WHERE passes_liquidity_screen = 1
),
QUANTILE_BOUNDS AS (
    SELECT
        trade_date,
        PERCENTILE_CONT(0.05) WITHIN GROUP (ORDER BY raw_mom_12_1) AS mom_p05,
        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY raw_mom_12_1) AS mom_p95,
        PERCENTILE_CONT(0.05) WITHIN GROUP (ORDER BY raw_low_vol) AS lv_p05,
        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY raw_low_vol) AS lv_p95,
        PERCENTILE_CONT(0.05) WITHIN GROUP (ORDER BY raw_liquidity) AS liq_p05,
        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY raw_liquidity) AS liq_p95
    FROM INVESTABLE
    GROUP BY trade_date
),
WINSORIZED AS (
    SELECT
        i.*,
        LEAST(GREATEST(i.raw_mom_12_1, b.mom_p05), b.mom_p95) AS w_momentum,
        LEAST(GREATEST(i.raw_low_vol, b.lv_p05), b.lv_p95) AS w_low_vol,
        LEAST(GREATEST(i.raw_liquidity, b.liq_p05), b.liq_p95) AS w_liquidity
    FROM INVESTABLE AS i
    INNER JOIN QUANTILE_BOUNDS AS b
        ON i.trade_date = b.trade_date
),
Z_SCORED_BASE AS (
    SELECT
        *,
        LEAST(GREATEST(
            COALESCE(
                (w_momentum - AVG(w_momentum) OVER (PARTITION BY trade_date))
                / NULLIF(STDDEV_SAMP(w_momentum) OVER (PARTITION BY trade_date), 0.0),
                0.0
            ),
            -3.0
        ), 3.0) AS z_momentum,
        LEAST(GREATEST(
            COALESCE(
                (w_low_vol - AVG(w_low_vol) OVER (PARTITION BY trade_date))
                / NULLIF(STDDEV_SAMP(w_low_vol) OVER (PARTITION BY trade_date), 0.0),
                0.0
            ),
            -3.0
        ), 3.0) AS z_low_vol,
        LEAST(GREATEST(
            COALESCE(
                (w_liquidity - AVG(w_liquidity) OVER (PARTITION BY trade_date))
                / NULLIF(STDDEV_SAMP(w_liquidity) OVER (PARTITION BY trade_date), 0.0),
                0.0
            ),
            -3.0
        ), 3.0) AS z_liquidity
    FROM WINSORIZED
),
COMPOSITE_RAW AS (
    SELECT
        *,
        0.40 * z_momentum + 0.35 * z_low_vol + 0.25 * z_liquidity AS raw_composite
    FROM Z_SCORED_BASE
),
COMPOSITE_Z AS (
    SELECT
        *,
        LEAST(GREATEST(
            COALESCE(
                (raw_composite - AVG(raw_composite) OVER (PARTITION BY trade_date))
                / NULLIF(STDDEV_SAMP(raw_composite) OVER (PARTITION BY trade_date), 0.0),
                0.0
            ),
            -3.0
        ), 3.0) AS z_composite
    FROM COMPOSITE_RAW
),
TRADING_CALENDAR AS (
    SELECT
        trade_date,
        CASE
            WHEN DATE_TRUNC('week', trade_date) IS DISTINCT FROM LAG(DATE_TRUNC('week', trade_date)) OVER (ORDER BY trade_date)
                THEN 1
            ELSE 0
        END AS is_week_start,
        CASE
            WHEN DATE_TRUNC('month', trade_date) IS DISTINCT FROM LAG(DATE_TRUNC('month', trade_date)) OVER (ORDER BY trade_date)
                THEN 1
            ELSE 0
        END AS is_month_start,
        CASE
            WHEN DATE_TRUNC('quarter', trade_date) IS DISTINCT FROM LAG(DATE_TRUNC('quarter', trade_date)) OVER (ORDER BY trade_date)
                THEN 1
            ELSE 0
        END AS is_quarter_start
    FROM (SELECT DISTINCT trade_date FROM INVESTABLE) AS d
)
SELECT
    c.trade_date,
    c.ticker,
    c.company_name,
    c.sector,
    c.liquidity_tier,
    c.market_regime,
    c.close_idr,
    c.daily_return,
    c.benchmark_return,
    c.lag_free_float_mcap_idr,
    c.adtv_20d_idr_lag,
    c.vol_60d_lag,
    c.downside_dev_60d_lag,
    c.raw_mom_12_1,
    c.raw_low_vol,
    c.raw_liquidity,
    c.z_momentum,
    c.z_low_vol,
    c.z_liquidity,
    c.z_composite,
    NTILE(5) OVER (PARTITION BY c.trade_date ORDER BY c.z_momentum ASC, c.ticker ASC) AS q_momentum,
    NTILE(5) OVER (PARTITION BY c.trade_date ORDER BY c.z_low_vol ASC, c.ticker ASC) AS q_low_vol,
    NTILE(5) OVER (PARTITION BY c.trade_date ORDER BY c.z_liquidity ASC, c.ticker ASC) AS q_liquidity,
    NTILE(5) OVER (PARTITION BY c.trade_date ORDER BY c.z_composite ASC, c.ticker ASC) AS q_composite,
    cal.is_week_start,
    cal.is_month_start,
    cal.is_quarter_start
FROM COMPOSITE_Z AS c
INNER JOIN TRADING_CALENDAR AS cal
    ON c.trade_date = cal.trade_date
ORDER BY c.trade_date ASC, c.ticker ASC;


CREATE OR REPLACE TABLE mart_factor_quintile_daily AS
WITH STACKED AS (
    SELECT trade_date, market_regime, benchmark_return, 'composite' AS factor_name, q_composite AS quintile, daily_return FROM mart_factor_panel
    UNION ALL
    SELECT trade_date, market_regime, benchmark_return, 'momentum' AS factor_name, q_momentum AS quintile, daily_return FROM mart_factor_panel
    UNION ALL
    SELECT trade_date, market_regime, benchmark_return, 'low_vol' AS factor_name, q_low_vol AS quintile, daily_return FROM mart_factor_panel
    UNION ALL
    SELECT trade_date, market_regime, benchmark_return, 'liquidity' AS factor_name, q_liquidity AS quintile, daily_return FROM mart_factor_panel
),
PIVOTED AS (
    SELECT
        trade_date,
        factor_name,
        ANY_VALUE(market_regime) AS market_regime,
        ANY_VALUE(benchmark_return) AS benchmark_return,
        AVG(CASE WHEN quintile = 1 THEN daily_return ELSE NULL END) AS q1_return,
        AVG(CASE WHEN quintile = 2 THEN daily_return ELSE NULL END) AS q2_return,
        AVG(CASE WHEN quintile = 3 THEN daily_return ELSE NULL END) AS q3_return,
        AVG(CASE WHEN quintile = 4 THEN daily_return ELSE NULL END) AS q4_return,
        AVG(CASE WHEN quintile = 5 THEN daily_return ELSE NULL END) AS q5_return
    FROM STACKED
    GROUP BY trade_date, factor_name
)
SELECT
    trade_date,
    factor_name,
    market_regime,
    benchmark_return,
    q1_return,
    q2_return,
    q3_return,
    q4_return,
    q5_return,
    q5_return - q1_return AS q5_minus_q1_return
FROM PIVOTED
ORDER BY factor_name ASC, trade_date ASC;
