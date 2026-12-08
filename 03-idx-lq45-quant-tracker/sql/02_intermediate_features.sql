-- 02_intermediate_features.sql
-- Strict point-in-time factor feature engineering.
-- Every factor signal attached to trade_date = t strictly uses observations from <= t - 1
-- (LAG >= 1 or ROWS BETWEEN N PRECEDING AND 1 PRECEDING) so zero day-t price, volume,
-- or return information leaks into weights applied to day-t daily_return.

CREATE OR REPLACE TABLE int_point_in_time_signals AS
WITH LAGGED_METRICS AS (
    SELECT
        p.trade_date,
        p.ticker,
        m.company_name,
        m.sector,
        m.liquidity_tier,
        p.close_idr,
        p.turnover_idr,
        p.daily_return,
        COUNT(p.close_idr) OVER (
            PARTITION BY p.ticker
            ORDER BY p.trade_date
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS obs_count_lag,
        LAG(p.free_float_mcap_idr, 1) OVER (
            PARTITION BY p.ticker
            ORDER BY p.trade_date
        ) AS lag_free_float_mcap_idr,
        (
            LAG(p.close_idr, 22) OVER (PARTITION BY p.ticker ORDER BY p.trade_date)
            / NULLIF(LAG(p.close_idr, 252) OVER (PARTITION BY p.ticker ORDER BY p.trade_date), 0.0)
        ) - 1.0 AS raw_mom_12_1,
        STDDEV_SAMP(p.daily_return) OVER (
            PARTITION BY p.ticker
            ORDER BY p.trade_date
            ROWS BETWEEN 60 PRECEDING AND 1 PRECEDING
        ) * SQRT(252.0) AS vol_60d_lag,
        SQRT(
            AVG(
                CASE
                    WHEN p.daily_return < 0.0 THEN p.daily_return * p.daily_return
                    ELSE 0.0
                END
            ) OVER (
                PARTITION BY p.ticker
                ORDER BY p.trade_date
                ROWS BETWEEN 60 PRECEDING AND 1 PRECEDING
            )
        ) * SQRT(252.0) AS downside_dev_60d_lag,
        AVG(p.turnover_idr) OVER (
            PARTITION BY p.ticker
            ORDER BY p.trade_date
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
        ) AS adtv_20d_idr_lag,
        AVG(
            ABS(p.daily_return) / NULLIF(p.turnover_idr / 1000000000.0, 0.0)
        ) OVER (
            PARTITION BY p.ticker
            ORDER BY p.trade_date
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
        ) AS amihud_20d_lag
    FROM stg_daily_prices AS p
    INNER JOIN stg_security_metadata AS m
        ON p.ticker = m.ticker
)
SELECT
    l.trade_date,
    l.ticker,
    l.company_name,
    l.sector,
    l.liquidity_tier,
    b.market_regime,
    l.close_idr,
    l.daily_return,
    b.benchmark_return,
    l.obs_count_lag,
    l.lag_free_float_mcap_idr,
    l.adtv_20d_idr_lag,
    l.amihud_20d_lag,
    l.vol_60d_lag,
    l.downside_dev_60d_lag,
    l.raw_mom_12_1,
    -0.5 * l.vol_60d_lag - 0.5 * l.downside_dev_60d_lag AS raw_low_vol,
    LN(GREATEST(l.adtv_20d_idr_lag, 1.0))
        - 0.5 * LN(GREATEST(COALESCE(l.amihud_20d_lag, 0.0) * 10000.0 + 1.0, 1.0)) AS raw_liquidity,
    CASE
        WHEN l.obs_count_lag >= 252
         AND l.lag_free_float_mcap_idr > 0.0
         AND l.adtv_20d_idr_lag >= 5000000000.0
         AND l.raw_mom_12_1 IS NOT NULL
         AND l.vol_60d_lag > 0.0
         AND l.downside_dev_60d_lag >= 0.0
         AND l.daily_return IS NOT NULL
         AND b.benchmark_return IS NOT NULL
            THEN 1
        ELSE 0
    END AS passes_liquidity_screen
FROM LAGGED_METRICS AS l
INNER JOIN stg_benchmark AS b
    ON l.trade_date = b.trade_date
ORDER BY l.trade_date ASC, l.ticker ASC;
