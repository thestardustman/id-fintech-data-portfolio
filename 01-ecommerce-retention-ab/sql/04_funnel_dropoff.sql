-- ============================================================================
-- 04_funnel_dropoff.sql
-- Purpose : Compute monotonic step-by-step conversion and drop-off rates
--           (View -> Cart -> Checkout -> Paid) by City Tier and Acquisition
--           Channel with strict NULLIF zero-division guards.
-- Engine  : DuckDB (standalone)
-- ============================================================================

CREATE OR REPLACE TABLE funnel_conversion_summary AS
WITH step_spine AS (
    SELECT 1 AS step_order, 'view' AS funnel_step, 'Product View' AS step_label
    UNION ALL
    SELECT 2 AS step_order, 'cart' AS funnel_step, 'Add to Cart' AS step_label
    UNION ALL
    SELECT 3 AS step_order, 'checkout' AS funnel_step, 'Checkout Initiated' AS step_label
    UNION ALL
    SELECT 4 AS step_order, 'paid' AS funnel_step, 'Order Paid' AS step_label
),
session_max_step AS (
    SELECT
        session_id,
        city_tier,
        acquisition_channel,
        MAX(step_order) AS max_step_reached
    FROM clean_funnel_events
    GROUP BY session_id, city_tier, acquisition_channel
),
segment_spine AS (
    SELECT DISTINCT
        city_tier,
        acquisition_channel
    FROM session_max_step
),
step_counts AS (
    SELECT
        seg.city_tier,
        seg.acquisition_channel,
        sp.step_order,
        sp.funnel_step,
        sp.step_label,
        COUNT(DISTINCT CASE
            WHEN sms.max_step_reached >= sp.step_order THEN sms.session_id
            ELSE NULL
        END) AS sessions
    FROM segment_spine AS seg
    CROSS JOIN step_spine AS sp
    LEFT JOIN session_max_step AS sms
        ON seg.city_tier = sms.city_tier
       AND seg.acquisition_channel = sms.acquisition_channel
    GROUP BY
        seg.city_tier,
        seg.acquisition_channel,
        sp.step_order,
        sp.funnel_step,
        sp.step_label
),
funnel_rates AS (
    SELECT
        city_tier,
        acquisition_channel,
        step_order,
        funnel_step,
        step_label,
        sessions,
        FIRST_VALUE(sessions) OVER (
            PARTITION BY city_tier, acquisition_channel
            ORDER BY step_order
        ) AS top_of_funnel_sessions,
        LAG(sessions) OVER (
            PARTITION BY city_tier, acquisition_channel
            ORDER BY step_order
        ) AS prev_step_sessions
    FROM step_counts
)
SELECT
    city_tier,
    acquisition_channel,
    step_order,
    funnel_step,
    step_label,
    sessions,
    COALESCE(prev_step_sessions, sessions) AS prev_step_sessions,
    COALESCE(
        ROUND(
            CAST(sessions AS DOUBLE) / NULLIF(COALESCE(prev_step_sessions, sessions), 0),
            6
        ),
        0.0
    ) AS step_conversion_rate,
    COALESCE(
        ROUND(
            1.0 - (CAST(sessions AS DOUBLE) / NULLIF(COALESCE(prev_step_sessions, sessions), 0)),
            6
        ),
        0.0
    ) AS step_dropoff_rate,
    COALESCE(
        ROUND(
            CAST(sessions AS DOUBLE) / NULLIF(top_of_funnel_sessions, 0),
            6
        ),
        0.0
    ) AS cumulative_conversion_rate
FROM funnel_rates
ORDER BY city_tier, acquisition_channel, step_order;
