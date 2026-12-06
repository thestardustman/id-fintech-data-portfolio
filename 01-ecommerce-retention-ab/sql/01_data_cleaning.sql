-- ============================================================================
-- 01_data_cleaning.sql
-- Purpose : Deduplicate raw marketplace orders, enforce IDR financial
--           hygiene, filter valid paid orders, standardize funnel steps, and
--           publish a transparent Data Quality Audit view for BI consumers.
-- Engine  : DuckDB (standalone)
-- ============================================================================

CREATE OR REPLACE TABLE clean_orders AS
WITH deduplicated_orders AS (
    SELECT
        order_id,
        user_id,
        order_timestamp,
        updated_at,
        order_status,
        product_category,
        payment_method,
        gross_amount_idr,
        take_rate,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY updated_at DESC NULLS LAST, order_timestamp DESC NULLS LAST
        ) AS row_num
    FROM raw_orders
    WHERE order_id IS NOT NULL
),
validated_orders AS (
    SELECT
        order_id,
        user_id,
        CAST(order_timestamp AS TIMESTAMP) AS order_timestamp,
        CAST(DATE_TRUNC('month', order_timestamp) AS DATE) AS order_month,
        LOWER(TRIM(order_status)) AS order_status,
        TRIM(product_category) AS product_category,
        TRIM(payment_method) AS payment_method,
        CAST(ROUND(gross_amount_idr, 0) AS BIGINT) AS gross_amount_idr,
        CAST(take_rate AS DOUBLE) AS take_rate,
        CAST(ROUND(gross_amount_idr * take_rate, 0) AS BIGINT) AS net_margin_idr
    FROM deduplicated_orders
    WHERE row_num = 1
      AND user_id IS NOT NULL
      AND order_timestamp IS NOT NULL
      AND gross_amount_idr IS NOT NULL
      AND gross_amount_idr > 0
      AND LOWER(TRIM(order_status)) = 'paid'
)
SELECT
    v.order_id,
    v.user_id,
    v.order_timestamp,
    v.order_month,
    v.order_status,
    v.product_category,
    v.payment_method,
    v.gross_amount_idr,
    v.take_rate,
    v.net_margin_idr,
    COALESCE(u.city_tier, 'Unknown') AS city_tier,
    COALESCE(u.acquisition_channel, 'Unknown') AS acquisition_channel,
    COALESCE(u.preferred_payment, 'Unknown') AS preferred_payment,
    CAST(u.signup_date AS DATE) AS signup_date
FROM validated_orders AS v
INNER JOIN raw_users AS u
    ON v.user_id = u.user_id;


CREATE OR REPLACE TABLE clean_funnel_events AS
WITH normalized_events AS (
    SELECT
        session_id,
        user_id,
        CAST(event_time AS TIMESTAMP) AS event_time,
        CAST(event_time AS DATE) AS event_date,
        CAST(DATE_TRUNC('month', event_time) AS DATE) AS event_month,
        COALESCE(city_tier, 'Unknown') AS city_tier,
        COALESCE(acquisition_channel, 'Unknown') AS acquisition_channel,
        LOWER(TRIM(funnel_step)) AS funnel_step,
        CASE LOWER(TRIM(funnel_step))
            WHEN 'view' THEN 1
            WHEN 'cart' THEN 2
            WHEN 'checkout' THEN 3
            WHEN 'paid' THEN 4
            ELSE NULL
        END AS step_order
    FROM raw_funnel_events
    WHERE session_id IS NOT NULL
      AND user_id IS NOT NULL
      AND event_time IS NOT NULL
)
SELECT
    session_id,
    user_id,
    event_time,
    event_date,
    event_month,
    city_tier,
    acquisition_channel,
    funnel_step,
    step_order
FROM normalized_events
WHERE step_order IS NOT NULL;


CREATE OR REPLACE VIEW data_quality_audit AS
WITH raw_stats AS (
    SELECT
        COUNT(*) AS raw_order_rows,
        COUNT(DISTINCT order_id) AS distinct_order_ids
    FROM raw_orders
    WHERE order_id IS NOT NULL
),
clean_stats AS (
    SELECT
        COUNT(*) AS clean_paid_orders,
        COALESCE(SUM(gross_amount_idr), 0) AS total_clean_gmv_idr
    FROM clean_orders
)
SELECT
    r.raw_order_rows,
    (r.raw_order_rows - r.distinct_order_ids) AS duplicate_rows_removed,
    (r.distinct_order_ids - c.clean_paid_orders) AS invalid_or_unpaid_removed,
    c.clean_paid_orders,
    ROUND(
        100.0 * c.clean_paid_orders / NULLIF(r.raw_order_rows, 0),
        2
    ) AS clean_row_retention_pct,
    c.total_clean_gmv_idr
FROM raw_stats AS r
CROSS JOIN clean_stats AS c;
