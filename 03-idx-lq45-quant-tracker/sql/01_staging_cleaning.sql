-- 01_staging_cleaning.sql
-- Staging hygiene, deduplication, OHLC/volume validation, and audit tracking for IDX LQ45 data.

CREATE OR REPLACE TABLE stg_security_metadata AS
WITH DEDUP_META AS (
    SELECT
        UPPER(TRIM(CAST(ticker AS VARCHAR))) AS ticker,
        TRIM(CAST(company_name AS VARCHAR)) AS company_name,
        TRIM(CAST(sector AS VARCHAR)) AS sector,
        TRIM(CAST(liquidity_tier AS VARCHAR)) AS liquidity_tier,
        CAST(shares_outstanding AS DOUBLE) AS shares_outstanding,
        CAST(free_float_pct AS DOUBLE) AS free_float_pct,
        CAST(base_cap_weight_hint AS DOUBLE) AS base_cap_weight_hint,
        ROW_NUMBER() OVER (
            PARTITION BY UPPER(TRIM(CAST(ticker AS VARCHAR)))
            ORDER BY shares_outstanding DESC
        ) AS rn
    FROM raw_security_metadata
    WHERE ticker IS NOT NULL
      AND LENGTH(TRIM(CAST(ticker AS VARCHAR))) = 4
      AND sector IN (
          'Financials & Big Banks',
          'Consumer & Retail',
          'Telco & Digital',
          'Energy & Commodities',
          'Industrials & Basic Materials',
          'Infrastructure & Property'
      )
      AND liquidity_tier IN (
          'Tier-1 Blue Chip',
          'Tier-2 Core Liquid',
          'Tier-3 Mid Liquid'
      )
      AND shares_outstanding > 0.0
      AND free_float_pct > 0.0
      AND free_float_pct <= 1.0
)
SELECT
    ticker,
    company_name,
    sector,
    liquidity_tier,
    shares_outstanding,
    free_float_pct,
    base_cap_weight_hint
FROM DEDUP_META
WHERE rn = 1;


CREATE OR REPLACE TABLE stg_benchmark AS
WITH DEDUP_BENCH AS (
    SELECT
        CAST(trade_date AS DATE) AS trade_date,
        CAST(benchmark_level AS DOUBLE) AS benchmark_level,
        TRIM(CAST(market_regime AS VARCHAR)) AS market_regime,
        ROW_NUMBER() OVER (
            PARTITION BY CAST(trade_date AS DATE)
            ORDER BY benchmark_level DESC
        ) AS rn
    FROM raw_benchmark
    WHERE trade_date IS NOT NULL
      AND benchmark_level > 0.0
      AND market_regime IN (
          'Post-Pandemic Recovery',
          'BI Rate Hike & Commodity Boom',
          'Election & IDR Volatility',
          'Rate-Cut Rotation & Consolidation'
      )
)
SELECT
    trade_date,
    benchmark_level,
    (benchmark_level / NULLIF(LAG(benchmark_level, 1) OVER (ORDER BY trade_date), 0.0)) - 1.0 AS benchmark_return,
    market_regime
FROM DEDUP_BENCH
WHERE rn = 1
ORDER BY trade_date ASC;


CREATE OR REPLACE TABLE stg_daily_prices AS
WITH TYPED_RAW AS (
    SELECT
        CAST(p.trade_date AS DATE) AS trade_date,
        UPPER(TRIM(CAST(p.ticker AS VARCHAR))) AS ticker,
        CAST(p.open_idr AS DOUBLE) AS open_idr,
        CAST(p.high_idr AS DOUBLE) AS high_idr,
        CAST(p.low_idr AS DOUBLE) AS low_idr,
        CAST(p.close_idr AS DOUBLE) AS close_idr,
        CAST(p.volume_shares AS DOUBLE) AS volume_shares,
        CASE WHEN m.ticker IS NOT NULL THEN 1 ELSE 0 END AS is_known_ticker
    FROM raw_daily_prices AS p
    LEFT JOIN stg_security_metadata AS m
        ON UPPER(TRIM(CAST(p.ticker AS VARCHAR))) = m.ticker
),
VALIDATED_ROWS AS (
    SELECT
        trade_date,
        ticker,
        open_idr,
        high_idr,
        low_idr,
        close_idr,
        volume_shares,
        ROW_NUMBER() OVER (
            PARTITION BY trade_date, ticker
            ORDER BY close_idr DESC, volume_shares DESC
        ) AS rn
    FROM TYPED_RAW
    WHERE trade_date IS NOT NULL
      AND ticker IS NOT NULL
      AND is_known_ticker = 1
      AND open_idr > 0.0
      AND high_idr > 0.0
      AND low_idr > 0.0
      AND close_idr > 0.0
      AND high_idr >= low_idr
      AND close_idr >= low_idr
      AND close_idr <= high_idr
      AND volume_shares >= 0.0
)
SELECT
    v.trade_date,
    v.ticker,
    v.open_idr,
    v.high_idr,
    v.low_idr,
    v.close_idr,
    v.volume_shares,
    v.close_idr * v.volume_shares AS turnover_idr,
    v.close_idr * m.shares_outstanding * m.free_float_pct AS free_float_mcap_idr,
    (v.close_idr / NULLIF(LAG(v.close_idr, 1) OVER (PARTITION BY v.ticker ORDER BY v.trade_date), 0.0)) - 1.0 AS daily_return
FROM VALIDATED_ROWS AS v
INNER JOIN stg_security_metadata AS m
    ON v.ticker = m.ticker
WHERE v.rn = 1
ORDER BY v.trade_date ASC, v.ticker ASC;


CREATE OR REPLACE TABLE data_quality_audit AS
WITH RAW_CLASSIFIED AS (
    SELECT
        CAST(p.trade_date AS DATE) AS trade_date,
        UPPER(TRIM(CAST(p.ticker AS VARCHAR))) AS ticker,
        CASE WHEN m.ticker IS NULL THEN 1 ELSE 0 END AS bad_ticker,
        CASE
            WHEN p.open_idr <= 0.0
              OR p.high_idr <= 0.0
              OR p.low_idr <= 0.0
              OR p.close_idr <= 0.0
              OR p.high_idr < p.low_idr
              OR p.close_idr < p.low_idr
              OR p.close_idr > p.high_idr
                THEN 1
            ELSE 0
        END AS bad_ohlc,
        CASE WHEN p.volume_shares < 0.0 THEN 1 ELSE 0 END AS bad_volume
    FROM raw_daily_prices AS p
    LEFT JOIN stg_security_metadata AS m
        ON UPPER(TRIM(CAST(p.ticker AS VARCHAR))) = m.ticker
),
VALID_COUNT AS (
    SELECT COUNT(*) AS valid_pre_dedup_rows
    FROM RAW_CLASSIFIED
    WHERE trade_date IS NOT NULL
      AND ticker IS NOT NULL
      AND bad_ticker = 0
      AND bad_ohlc = 0
      AND bad_volume = 0
),
CLEAN_COUNT AS (
    SELECT COUNT(*) AS clean_rows_retained
    FROM stg_daily_prices
)
SELECT
    COUNT(*) AS raw_price_rows,
    SUM(CASE WHEN bad_ticker = 1 THEN 1 ELSE 0 END) AS unreferenced_tickers_removed,
    SUM(CASE WHEN bad_ticker = 0 AND bad_ohlc = 1 THEN 1 ELSE 0 END) AS invalid_ohlc_removed,
    SUM(CASE WHEN bad_ticker = 0 AND bad_ohlc = 0 AND bad_volume = 1 THEN 1 ELSE 0 END) AS invalid_volume_removed,
    (SELECT valid_pre_dedup_rows FROM VALID_COUNT) - (SELECT clean_rows_retained FROM CLEAN_COUNT) AS duplicates_removed,
    (SELECT clean_rows_retained FROM CLEAN_COUNT) AS clean_rows_retained,
    ROUND(
        100.0 * CAST((SELECT clean_rows_retained FROM CLEAN_COUNT) AS DOUBLE) / NULLIF(CAST(COUNT(*) AS DOUBLE), 0.0),
        2
    ) AS clean_retention_pct
FROM RAW_CLASSIFIED;
