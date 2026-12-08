-- 03_marts_credit_scoring.sql
-- Final modeling feature mart (mart_credit_applications) and executive vintage/segment
-- risk summary (mart_portfolio_risk_summary).

CREATE OR REPLACE TABLE mart_credit_applications AS
WITH ENRICHED AS (
    SELECT
        a.application_id,
        a.borrower_id,
        a.application_date,
        a.outcome_known_date,
        DATE_TRUNC('month', a.application_date)::DATE AS origination_month,
        CASE
            WHEN a.application_date < DATE '2025-10-01' THEN 'TRAIN_CV'
            ELSE 'OOT_TEST'
        END AS split_cohort,
        a.principal_idr,
        a.tenor_months,
        a.loan_purpose,
        a.dti_ratio,
        a.bnpl_utilization,
        a.payday_repayment_alignment,
        b.city_tier,
        b.income_bracket,
        b.employment_type,
        b.monthly_income_idr,
        b.age_years,
        b.ecommerce_tenure_months,
        b.monthly_gmv_idr,
        b.slik_kol_status,
        b.active_fintech_loans,
        b.bureau_inquiries_90d,
        p.prior_loan_count,
        p.prior_matured_loan_count,
        p.prior_default_count,
        p.prior_default_rate,
        p.prior_avg_principal_idr,
        p.prior_total_principal_idr,
        p.days_since_last_application,
        p.prior_max_dpd,
        p.is_payday_window,
        p.new_vs_repeat_borrower,
        (a.principal_idr * (1.0 + 0.025 * a.tenor_months)) / CAST(a.tenor_months AS DOUBLE) AS monthly_installment_est_idr,
        a.default_90dpd,
        a.dpd_max_observed
    FROM stg_applications AS a
    INNER JOIN stg_borrowers AS b
        ON a.borrower_id = b.borrower_id
    INNER JOIN int_borrower_point_in_time_features AS p
        ON a.application_id = p.application_id
)
SELECT
    application_id,
    borrower_id,
    application_date,
    outcome_known_date,
    origination_month,
    split_cohort,
    principal_idr,
    tenor_months,
    loan_purpose,
    dti_ratio,
    bnpl_utilization,
    payday_repayment_alignment,
    city_tier,
    income_bracket,
    employment_type,
    monthly_income_idr,
    age_years,
    ecommerce_tenure_months,
    monthly_gmv_idr,
    slik_kol_status,
    active_fintech_loans,
    bureau_inquiries_90d,
    prior_loan_count,
    prior_matured_loan_count,
    prior_default_count,
    prior_default_rate,
    prior_avg_principal_idr,
    prior_total_principal_idr,
    days_since_last_application,
    prior_max_dpd,
    is_payday_window,
    new_vs_repeat_borrower,
    monthly_installment_est_idr,
    monthly_installment_est_idr / NULLIF(monthly_income_idr, 0.0) AS installment_to_income_ratio,
    principal_idr / NULLIF(GREATEST(monthly_gmv_idr, 250000.0), 0.0) AS principal_to_gmv_ratio,
    default_90dpd,
    dpd_max_observed
FROM ENRICHED;

CREATE OR REPLACE TABLE mart_portfolio_risk_summary AS
SELECT
    origination_month,
    split_cohort,
    city_tier,
    income_bracket,
    new_vs_repeat_borrower,
    COUNT(*) AS application_count,
    SUM(principal_idr) AS total_principal_idr,
    AVG(principal_idr) AS avg_principal_idr,
    SUM(default_90dpd) AS default_count,
    AVG(CAST(default_90dpd AS DOUBLE)) AS default_rate,
    AVG(dti_ratio) AS avg_dti_ratio,
    AVG(bnpl_utilization) AS avg_bnpl_utilization,
    AVG(CASE WHEN slik_kol_status >= 2 THEN 1.0 ELSE 0.0 END) AS pct_slik_kol2_plus
FROM mart_credit_applications
GROUP BY
    origination_month,
    split_cohort,
    city_tier,
    income_bracket,
    new_vs_repeat_borrower
ORDER BY
    origination_month ASC,
    city_tier ASC,
    income_bracket ASC,
    new_vs_repeat_borrower ASC;
