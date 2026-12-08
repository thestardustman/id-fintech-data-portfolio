-- 01_staging_cleaning.sql
-- Deduplicate raw BNPL applications, enforce IDR & ratio hygiene, validate dates,
-- and publish stg_borrowers, stg_applications, and data_quality_audit.

CREATE OR REPLACE TABLE stg_borrowers AS
WITH DEDUPED_BORROWERS AS (
    SELECT
        TRIM(CAST(borrower_id AS VARCHAR)) AS borrower_id,
        TRIM(CAST(city_tier AS VARCHAR)) AS city_tier,
        TRIM(CAST(income_bracket AS VARCHAR)) AS income_bracket,
        TRIM(CAST(employment_type AS VARCHAR)) AS employment_type,
        CAST(monthly_income_idr AS DOUBLE) AS monthly_income_idr,
        CAST(ecommerce_tenure_months AS INTEGER) AS ecommerce_tenure_months,
        CAST(monthly_gmv_idr AS DOUBLE) AS monthly_gmv_idr,
        CAST(slik_kol_status AS INTEGER) AS slik_kol_status,
        CAST(active_fintech_loans AS INTEGER) AS active_fintech_loans,
        CAST(bureau_inquiries_90d AS INTEGER) AS bureau_inquiries_90d,
        CAST(age_years AS INTEGER) AS age_years,
        ROW_NUMBER() OVER (
            PARTITION BY TRIM(CAST(borrower_id AS VARCHAR))
            ORDER BY monthly_income_idr DESC
        ) AS rn
    FROM raw_borrowers
    WHERE borrower_id IS NOT NULL
      AND TRIM(CAST(borrower_id AS VARCHAR)) <> ''
)
SELECT
    borrower_id,
    city_tier,
    income_bracket,
    employment_type,
    monthly_income_idr,
    ecommerce_tenure_months,
    monthly_gmv_idr,
    slik_kol_status,
    active_fintech_loans,
    bureau_inquiries_90d,
    age_years
FROM DEDUPED_BORROWERS
WHERE rn = 1
  AND monthly_income_idr > 0
  AND monthly_gmv_idr >= 0
  AND slik_kol_status BETWEEN 1 AND 5
  AND active_fintech_loans >= 0
  AND bureau_inquiries_90d >= 0
  AND age_years BETWEEN 21 AND 65;

CREATE OR REPLACE TABLE stg_applications AS
WITH RANKED_APPS AS (
    SELECT
        TRIM(CAST(application_id AS VARCHAR)) AS application_id,
        TRIM(CAST(borrower_id AS VARCHAR)) AS borrower_id,
        TRY_CAST(application_date AS DATE) AS application_date,
        TRY_CAST(outcome_known_date AS DATE) AS outcome_known_date,
        TRY_CAST(ingested_at AS TIMESTAMP) AS ingested_at,
        CAST(principal_idr AS DOUBLE) AS principal_idr,
        CAST(tenor_months AS INTEGER) AS tenor_months,
        TRIM(CAST(loan_purpose AS VARCHAR)) AS loan_purpose,
        CAST(dti_ratio AS DOUBLE) AS dti_ratio,
        CAST(bnpl_utilization AS DOUBLE) AS bnpl_utilization,
        CAST(payday_repayment_alignment AS DOUBLE) AS payday_repayment_alignment,
        CAST(default_90dpd AS INTEGER) AS default_90dpd,
        CAST(dpd_max_observed AS INTEGER) AS dpd_max_observed,
        ROW_NUMBER() OVER (
            PARTITION BY TRIM(CAST(application_id AS VARCHAR))
            ORDER BY TRY_CAST(ingested_at AS TIMESTAMP) DESC NULLS LAST, principal_idr DESC NULLS LAST
        ) AS rn
    FROM raw_applications
)
SELECT
    r.application_id,
    r.borrower_id,
    r.application_date,
    r.outcome_known_date,
    r.ingested_at,
    r.principal_idr,
    r.tenor_months,
    r.loan_purpose,
    r.dti_ratio,
    r.bnpl_utilization,
    r.payday_repayment_alignment,
    r.default_90dpd,
    r.dpd_max_observed
FROM RANKED_APPS AS r
INNER JOIN stg_borrowers AS b
    ON r.borrower_id = b.borrower_id
WHERE r.rn = 1
  AND r.application_id IS NOT NULL
  AND r.application_id <> ''
  AND r.borrower_id IS NOT NULL
  AND r.borrower_id <> ''
  AND r.application_date BETWEEN DATE '2024-07-01' AND DATE '2025-12-31'
  AND r.outcome_known_date IS NOT NULL
  AND r.principal_idr > 0
  AND r.principal_idr <= 50000000
  AND r.tenor_months IN (3, 6, 9, 12)
  AND r.dti_ratio BETWEEN 0.0 AND 1.0
  AND r.bnpl_utilization BETWEEN 0.0 AND 1.0
  AND r.payday_repayment_alignment BETWEEN 0.0 AND 1.0
  AND r.default_90dpd IN (0, 1)
  AND r.dpd_max_observed BETWEEN 0 AND 180;

CREATE OR REPLACE TABLE data_quality_audit AS
WITH CLASSIFIED AS (
    SELECT
        application_id,
        borrower_id,
        TRY_CAST(application_date AS DATE) AS parsed_app_date,
        TRY_CAST(outcome_known_date AS DATE) AS parsed_outcome_date,
        principal_idr,
        tenor_months,
        dti_ratio,
        bnpl_utilization,
        payday_repayment_alignment,
        default_90dpd,
        dpd_max_observed,
        ROW_NUMBER() OVER (
            PARTITION BY TRIM(CAST(application_id AS VARCHAR))
            ORDER BY TRY_CAST(ingested_at AS TIMESTAMP) DESC NULLS LAST, principal_idr DESC NULLS LAST
        ) AS rn
    FROM raw_applications
),
TAGGED AS (
    SELECT
        CASE
            WHEN c.application_id IS NULL OR TRIM(CAST(c.application_id AS VARCHAR)) = ''
                 OR c.borrower_id IS NULL OR TRIM(CAST(c.borrower_id AS VARCHAR)) = ''
                 OR b.borrower_id IS NULL
                 OR c.parsed_app_date IS NULL
                 OR c.parsed_outcome_date IS NULL
                 OR c.parsed_app_date < DATE '2024-07-01'
                 OR c.parsed_app_date > DATE '2025-12-31'
                THEN 'invalid_key_or_date'
            WHEN c.rn > 1
                THEN 'duplicate_application_id'
            WHEN c.principal_idr IS NULL OR c.principal_idr <= 0 OR c.principal_idr > 50000000
                THEN 'invalid_principal_idr'
            WHEN c.dti_ratio IS NULL OR c.dti_ratio < 0.0 OR c.dti_ratio > 1.0
                 OR c.bnpl_utilization IS NULL OR c.bnpl_utilization < 0.0 OR c.bnpl_utilization > 1.0
                 OR c.payday_repayment_alignment IS NULL OR c.payday_repayment_alignment < 0.0 OR c.payday_repayment_alignment > 1.0
                 OR c.tenor_months NOT IN (3, 6, 9, 12)
                 OR c.default_90dpd NOT IN (0, 1)
                 OR c.dpd_max_observed < 0 OR c.dpd_max_observed > 180
                THEN 'invalid_ratio_or_domain'
            ELSE 'clean_retained'
        END AS audit_status
    FROM CLASSIFIED AS c
    LEFT JOIN stg_borrowers AS b
        ON TRIM(CAST(c.borrower_id AS VARCHAR)) = b.borrower_id
)
SELECT
    COUNT(*) AS raw_application_rows,
    SUM(CASE WHEN audit_status = 'duplicate_application_id' THEN 1 ELSE 0 END) AS duplicates_removed,
    SUM(CASE WHEN audit_status = 'invalid_key_or_date' THEN 1 ELSE 0 END) AS invalid_keys_or_dates_removed,
    SUM(CASE WHEN audit_status = 'invalid_principal_idr' THEN 1 ELSE 0 END) AS invalid_idr_removed,
    SUM(CASE WHEN audit_status = 'invalid_ratio_or_domain' THEN 1 ELSE 0 END) AS invalid_ratios_removed,
    SUM(CASE WHEN audit_status = 'clean_retained' THEN 1 ELSE 0 END) AS clean_applications_retained,
    ROUND(
        100.0 * SUM(CASE WHEN audit_status = 'clean_retained' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        2
    ) AS clean_retention_pct
FROM TAGGED;
