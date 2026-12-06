-- ============================================================================
-- 02_cohort_retention.sql
-- Purpose : Build monthly acquisition-order cohort retention matrix using
--           DATE_TRUNC, COUNT(DISTINCT user_id), LAG/LEAD velocity metrics,
--           and explicit right-censoring protection so incomplete trailing
--           months never distort headline 30-day retention KPIs.
-- Engine  : DuckDB (standalone)
-- ============================================================================

CREATE OR REPLACE TABLE cohort_retention_monthly AS
WITH dataset_horizon AS (
    SELECT
        CAST(MAX(order_timestamp) AS DATE) AS max_order_date,
        CASE
            WHEN CAST(MAX(order_timestamp) AS DATE) >= LAST_DAY(CAST(MAX(order_timestamp) AS DATE))
                THEN CAST(DATE_TRUNC('month', MAX(order_timestamp)) AS DATE)
            ELSE CAST(DATE_TRUNC('month', MAX(order_timestamp)) - INTERVAL 1 MONTH AS DATE)
        END AS max_complete_month
    FROM clean_orders
),
user_cohorts AS (
    SELECT
        user_id,
        CAST(DATE_TRUNC('month', MIN(order_timestamp)) AS DATE) AS cohort_month
    FROM clean_orders
    GROUP BY user_id
),
user_monthly_activity AS (
    SELECT DISTINCT
        o.user_id,
        uc.cohort_month,
        o.order_month AS activity_month,
        DATEDIFF('month', uc.cohort_month, o.order_month) AS months_since_cohort
    FROM clean_orders AS o
    INNER JOIN user_cohorts AS uc
        ON o.user_id = uc.user_id
    WHERE DATEDIFF('month', uc.cohort_month, o.order_month) >= 0
),
cohort_sizes AS (
    SELECT
        cohort_month,
        COUNT(DISTINCT user_id) AS cohort_size
    FROM user_cohorts
    GROUP BY cohort_month
),
cohort_counts AS (
    SELECT
        a.cohort_month,
        a.months_since_cohort,
        a.activity_month,
        cs.cohort_size,
        COUNT(DISTINCT a.user_id) AS retained_users,
        ROUND(
            CAST(COUNT(DISTINCT a.user_id) AS DOUBLE) / NULLIF(cs.cohort_size, 0),
            6
        ) AS retention_rate
    FROM user_monthly_activity AS a
    INNER JOIN cohort_sizes AS cs
        ON a.cohort_month = cs.cohort_month
    GROUP BY
        a.cohort_month,
        a.months_since_cohort,
        a.activity_month,
        cs.cohort_size
),
cohort_with_windows AS (
    SELECT
        cc.cohort_month,
        cc.months_since_cohort,
        cc.activity_month,
        cc.cohort_size,
        cc.retained_users,
        cc.retention_rate,
        LAG(cc.retention_rate) OVER (
            PARTITION BY cc.cohort_month
            ORDER BY cc.months_since_cohort
        ) AS prev_month_retention_rate,
        LEAD(cc.retention_rate) OVER (
            PARTITION BY cc.cohort_month
            ORDER BY cc.months_since_cohort
        ) AS next_month_retention_rate,
        ROUND(
            cc.retention_rate - LAG(cc.retention_rate) OVER (
                PARTITION BY cc.cohort_month
                ORDER BY cc.months_since_cohort
            ),
            6
        ) AS mom_retention_delta,
        dh.max_order_date,
        dh.max_complete_month,
        (cc.activity_month <= dh.max_complete_month) AS is_complete_month,
        (
            cc.cohort_month <= dh.max_complete_month
            AND cc.activity_month <= dh.max_complete_month
        ) AS is_mature_cell
    FROM cohort_counts AS cc
    CROSS JOIN dataset_horizon AS dh
)
SELECT
    cohort_month,
    months_since_cohort,
    activity_month,
    cohort_size,
    retained_users,
    retention_rate,
    prev_month_retention_rate,
    next_month_retention_rate,
    mom_retention_delta,
    max_order_date,
    max_complete_month,
    is_complete_month,
    is_mature_cell
FROM cohort_with_windows
ORDER BY cohort_month, months_since_cohort;


CREATE OR REPLACE VIEW cohort_kpi_summary AS
WITH m1_mature AS (
    SELECT
        SUM(retained_users) AS mature_m1_retained_users,
        SUM(cohort_size) AS mature_m1_cohort_users,
        COUNT(*) AS mature_m1_cohort_count,
        MAX(max_complete_month) AS max_complete_month,
        MAX(max_order_date) AS max_order_date
    FROM cohort_retention_monthly
    WHERE months_since_cohort = 1
      AND is_mature_cell = TRUE
),
m2_mature AS (
    SELECT
        SUM(retained_users) AS mature_m2_retained_users,
        SUM(cohort_size) AS mature_m2_cohort_users
    FROM cohort_retention_monthly
    WHERE months_since_cohort = 2
      AND is_mature_cell = TRUE
)
SELECT
    m1.max_order_date,
    m1.max_complete_month,
    m1.mature_m1_cohort_count,
    m1.mature_m1_cohort_users,
    m1.mature_m1_retained_users,
    COALESCE(
        CAST(m1.mature_m1_retained_users AS DOUBLE) / NULLIF(m1.mature_m1_cohort_users, 0),
        0.0
    ) AS retention_30d_rate,
    COALESCE(
        1.0 - (CAST(m2.mature_m2_retained_users AS DOUBLE) / NULLIF(m2.mature_m2_cohort_users, 0)),
        0.0
    ) AS churn_60d_rate
FROM m1_mature AS m1
CROSS JOIN m2_mature AS m2;
