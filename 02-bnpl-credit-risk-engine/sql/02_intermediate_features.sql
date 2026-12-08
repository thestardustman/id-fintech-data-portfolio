-- 02_intermediate_features.sql
-- Point-in-time safe borrower behavioral aggregations.
-- Strict temporal guards prevent any future application or unmatured default outcome
-- from leaking into an earlier application's feature vector:
--   1. Application history joins strictly require prior.application_date < curr.application_date
--   2. Outcome history (defaults, DPD) strictly requires prior.outcome_known_date < curr.application_date

CREATE OR REPLACE TABLE int_borrower_point_in_time_features AS
WITH PRIOR_HISTORY AS (
    SELECT
        curr.application_id,
        COUNT(prior.application_id) AS prior_loan_count,
        COALESCE(AVG(prior.principal_idr), 0.0) AS prior_avg_principal_idr,
        COALESCE(SUM(prior.principal_idr), 0.0) AS prior_total_principal_idr,
        COALESCE(DATEDIFF('day', MAX(prior.application_date), curr.application_date), -1) AS days_since_last_application,
        COUNT(
            CASE
                WHEN prior.outcome_known_date < curr.application_date THEN 1
                ELSE NULL
            END
        ) AS prior_matured_loan_count,
        COALESCE(
            SUM(
                CASE
                    WHEN prior.outcome_known_date < curr.application_date THEN prior.default_90dpd
                    ELSE 0
                END
            ),
            0
        ) AS prior_default_count,
        COALESCE(
            MAX(
                CASE
                    WHEN prior.outcome_known_date < curr.application_date THEN prior.dpd_max_observed
                    ELSE NULL
                END
            ),
            0
        ) AS prior_max_dpd
    FROM stg_applications AS curr
    LEFT JOIN stg_applications AS prior
        ON prior.borrower_id = curr.borrower_id
       AND prior.application_date < curr.application_date
    GROUP BY curr.application_id, curr.application_date
)
SELECT
    curr.application_id,
    ph.prior_loan_count,
    ph.prior_matured_loan_count,
    ph.prior_default_count,
    COALESCE(
        CAST(ph.prior_default_count AS DOUBLE) / NULLIF(CAST(ph.prior_matured_loan_count AS DOUBLE), 0.0),
        0.0
    ) AS prior_default_rate,
    ph.prior_avg_principal_idr,
    ph.prior_total_principal_idr,
    ph.days_since_last_application,
    ph.prior_max_dpd,
    CASE
        WHEN EXTRACT(DAY FROM curr.application_date) >= 25
          OR EXTRACT(DAY FROM curr.application_date) <= 3
            THEN 1
        ELSE 0
    END AS is_payday_window,
    CASE
        WHEN ph.prior_loan_count > 0 THEN 'Repeat Borrower'
        ELSE 'New Borrower'
    END AS new_vs_repeat_borrower
FROM stg_applications AS curr
INNER JOIN PRIOR_HISTORY AS ph
    ON curr.application_id = ph.application_id;
