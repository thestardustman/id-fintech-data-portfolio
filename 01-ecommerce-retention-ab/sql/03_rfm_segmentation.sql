-- ============================================================================
-- 03_rfm_segmentation.sql
-- Purpose : Score active buyers on Recency, Frequency, and Monetary (IDR)
--           using deterministic multi-key NTILE(4) tie-breaking and assign
--           100% mutually-exclusive, collectively-exhaustive (MECE) segments.
-- Engine  : DuckDB (standalone)
-- ============================================================================

CREATE OR REPLACE TABLE rfm_user_segments AS
WITH snapshot_anchor AS (
    SELECT CAST(MAX(order_timestamp) AS DATE) AS snapshot_date
    FROM clean_orders
),
user_metrics AS (
    SELECT
        o.user_id,
        MAX(o.city_tier) AS city_tier,
        MAX(o.acquisition_channel) AS acquisition_channel,
        MAX(o.preferred_payment) AS preferred_payment,
        DATEDIFF('day', CAST(MAX(o.order_timestamp) AS DATE), sa.snapshot_date) AS recency_days,
        COUNT(DISTINCT o.order_id) AS frequency_orders,
        SUM(o.gross_amount_idr) AS monetary_idr,
        SUM(o.net_margin_idr) AS total_margin_idr,
        CAST(MIN(o.order_timestamp) AS DATE) AS first_order_date,
        CAST(MAX(o.order_timestamp) AS DATE) AS last_order_date
    FROM clean_orders AS o
    CROSS JOIN snapshot_anchor AS sa
    GROUP BY o.user_id, sa.snapshot_date
),
rfm_scored AS (
    SELECT
        user_id,
        city_tier,
        acquisition_channel,
        preferred_payment,
        recency_days,
        frequency_orders,
        monetary_idr,
        total_margin_idr,
        first_order_date,
        last_order_date,
        -- Deterministic tie-breakers ensure repeatable bucket assignment for
        -- identical single-order frequencies or same-day recencies.
        NTILE(4) OVER (
            ORDER BY recency_days DESC, monetary_idr ASC, user_id ASC
        ) AS r_score,
        NTILE(4) OVER (
            ORDER BY frequency_orders ASC, monetary_idr ASC, recency_days DESC, user_id ASC
        ) AS f_score,
        NTILE(4) OVER (
            ORDER BY monetary_idr ASC, frequency_orders ASC, user_id ASC
        ) AS m_score
    FROM user_metrics
)
SELECT
    user_id,
    city_tier,
    acquisition_channel,
    preferred_payment,
    recency_days,
    frequency_orders,
    monetary_idr,
    total_margin_idr,
    first_order_date,
    last_order_date,
    r_score,
    f_score,
    m_score,
    (r_score + f_score + m_score) AS rfm_total_score,
    CASE
        WHEN r_score = 4 AND f_score >= 3 AND m_score >= 3 THEN 'Champions'
        WHEN r_score >= 3 AND f_score >= 3 THEN 'Loyal'
        WHEN r_score <= 2 AND (m_score >= 3 OR f_score >= 3) THEN 'At-Risk High-Value'
        WHEN r_score >= 3 AND f_score <= 2 THEN 'Potential Loyalists'
        ELSE 'Hibernating'
    END AS rfm_segment
FROM rfm_scored;


CREATE OR REPLACE VIEW rfm_segment_summary AS
WITH totals AS (
    SELECT
        COUNT(*) AS total_users,
        SUM(monetary_idr) AS total_gmv_idr
    FROM rfm_user_segments
)
SELECT
    s.rfm_segment,
    COUNT(*) AS user_count,
    ROUND(100.0 * COUNT(*) / NULLIF(t.total_users, 0), 2) AS user_share_pct,
    SUM(s.monetary_idr) AS total_gmv_idr,
    ROUND(100.0 * SUM(s.monetary_idr) / NULLIF(t.total_gmv_idr, 0), 2) AS gmv_share_pct,
    ROUND(AVG(s.recency_days), 1) AS avg_recency_days,
    ROUND(AVG(s.frequency_orders), 2) AS avg_frequency_orders,
    CAST(ROUND(AVG(s.monetary_idr), 0) AS BIGINT) AS avg_monetary_idr,
    CASE s.rfm_segment
        WHEN 'Champions' THEN 'VIP tier perks, early access 11.11/12.12, zero blanket subsidy'
        WHEN 'Loyal' THEN 'Cross-category bundles & PayLater/E-Wallet loyalty points'
        WHEN 'At-Risk High-Value' THEN 'Targeted Rp 20k cashback win-back push within 7 days'
        WHEN 'Potential Loyalists' THEN 'Second-order free-shipping nudge to lock habit'
        ELSE 'Low-cost automated push / reactivation flash voucher only'
    END AS recommended_crm_action
FROM rfm_user_segments AS s
CROSS JOIN totals AS t
GROUP BY s.rfm_segment, t.total_users, t.total_gmv_idr
ORDER BY total_gmv_idr DESC;
