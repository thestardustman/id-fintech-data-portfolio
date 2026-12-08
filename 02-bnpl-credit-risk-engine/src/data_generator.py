"""Deterministic zero-PII Indonesian BNPL & P2P lending dataset generator."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Tuple

import numpy as np
import pandas as pd

SEED = 42

START_DATE = date(2024, 7, 1)
OOT_START_DATE = date(2025, 10, 1)
END_DATE = date(2025, 12, 31)

CITY_TIERS = ("Jabodetabek", "Tier-1 Metro", "Tier-2 & Regional")
INCOME_BRACKETS = ("< Rp 4,5 Jt", "Rp 4,5-8 Jt", "Rp 8-15 Jt", "> Rp 15 Jt")
EMPLOYMENT_TYPES = (
    "Salaried Private",
    "Civil Servant / BUMN",
    "SME / Merchant",
    "Gig / Informal",
)
LOAN_PURPOSES = (
    "Electronics & Gadgets",
    "Household & Groceries",
    "Fashion & Lifestyle",
    "Education & Health",
    "Working Capital Micro",
)

N_BORROWERS = 27_500
N_OOT_NEW_BORROWERS = 3_800


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _generate_borrowers(rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate 26,000 synthetic Indonesian borrowers with zero PII."""
    borrower_ids = [f"BRW-{i:06d}" for i in range(1, N_BORROWERS + 1)]

    city_tier = rng.choice(CITY_TIERS, size=N_BORROWERS, p=[0.42, 0.33, 0.25])

    income_bracket = np.empty(N_BORROWERS, dtype=object)
    monthly_income_idr = np.zeros(N_BORROWERS, dtype=float)

    tier_income_probs = {
        "Jabodetabek": [0.18, 0.36, 0.31, 0.15],
        "Tier-1 Metro": [0.28, 0.40, 0.23, 0.09],
        "Tier-2 & Regional": [0.44, 0.36, 0.15, 0.05],
    }
    income_ranges = {
        "< Rp 4,5 Jt": (2_500_000.0, 4_450_000.0),
        "Rp 4,5-8 Jt": (4_500_000.0, 7_950_000.0),
        "Rp 8-15 Jt": (8_000_000.0, 14_900_000.0),
        "> Rp 15 Jt": (15_000_000.0, 42_000_000.0),
    }

    for tier, probs in tier_income_probs.items():
        mask = city_tier == tier
        count = int(np.sum(mask))
        sampled_brackets = rng.choice(INCOME_BRACKETS, size=count, p=probs)
        income_bracket[mask] = sampled_brackets

    for bracket, (low, high) in income_ranges.items():
        mask = income_bracket == bracket
        count = int(np.sum(mask))
        if bracket == "> Rp 15 Jt":
            draws = low + rng.exponential(scale=6_500_000.0, size=count)
            draws = np.clip(draws, low, high)
        else:
            draws = rng.uniform(low, high, size=count)
        monthly_income_idr[mask] = np.round(draws / 50_000.0) * 50_000.0

    employment_type = rng.choice(
        EMPLOYMENT_TYPES,
        size=N_BORROWERS,
        p=[0.46, 0.12, 0.24, 0.18],
    )
    age_years = rng.integers(21, 61, size=N_BORROWERS)
    ecommerce_tenure_months = np.clip(
        rng.gamma(shape=2.4, scale=11.0, size=N_BORROWERS).astype(int) + 1,
        1,
        96,
    )

    # Monthly marketplace GMV loosely scales with income and tenure
    gmv_factor = rng.lognormal(mean=-1.65, sigma=0.55, size=N_BORROWERS)
    monthly_gmv_idr = np.round(
        np.clip(monthly_income_idr * gmv_factor, 150_000.0, 25_000_000.0) / 10_000.0
    ) * 10_000.0

    # Latent borrower risk propensity drives correlated bureau + behavioral signals
    latent_risk = rng.normal(0.0, 0.65, size=N_BORROWERS)
    emp_risk_shift = np.where(
        employment_type == "Civil Servant / BUMN",
        -0.35,
        np.where(
            employment_type == "Salaried Private",
            -0.10,
            np.where(employment_type == "SME / Merchant", 0.15, 0.35),
        ),
    )
    latent_risk = latent_risk + emp_risk_shift

    kol_score = latent_risk + rng.normal(0.0, 0.7, size=N_BORROWERS)
    slik_kol_status = np.where(
        kol_score < 0.72,
        1,
        np.where(
            kol_score < 1.32,
            2,
            np.where(kol_score < 1.85, 3, np.where(kol_score < 2.35, 4, 5)),
        ),
    )

    lam_loans = np.exp(0.15 + 0.45 * np.clip(latent_risk, -1.5, 2.0))
    active_fintech_loans = np.clip(rng.poisson(lam=lam_loans), 0, 9)
    lam_inq = np.exp(0.10 + 0.50 * np.clip(latent_risk, -1.5, 2.0))
    bureau_inquiries_90d = np.clip(rng.poisson(lam=lam_inq), 0, 14)

    borrowers_df = pd.DataFrame(
        {
            "borrower_id": borrower_ids,
            "city_tier": city_tier.astype(object),
            "income_bracket": income_bracket.astype(object),
            "employment_type": employment_type.astype(object),
            "monthly_income_idr": monthly_income_idr.astype(float),
            "ecommerce_tenure_months": ecommerce_tenure_months.astype(int),
            "monthly_gmv_idr": monthly_gmv_idr.astype(float),
            "slik_kol_status": slik_kol_status.astype(int),
            "active_fintech_loans": active_fintech_loans.astype(int),
            "bureau_inquiries_90d": bureau_inquiries_90d.astype(int),
            "age_years": age_years.astype(int),
        }
    )
    return borrowers_df, latent_risk


def _build_loan_schedule(rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly ordered application dates per borrower across 18 months."""
    train_days = (OOT_START_DATE - START_DATE).days  # 457 days (Months 1-15)
    oot_days = (END_DATE - OOT_START_DATE).days + 1  # 92 days (Months 16-18)
    total_days = (END_DATE - START_DATE).days + 1    # 549 days

    borrower_indices = []
    app_day_offsets = []

    # Group A: borrowers who originate their first loan in Months 1-15
    n_train_cohort = N_BORROWERS - N_OOT_NEW_BORROWERS
    loan_counts_a = rng.choice([1, 2, 3, 4], size=n_train_cohort, p=[0.35, 0.37, 0.20, 0.08])

    for b_idx in range(n_train_cohort):
        k = int(loan_counts_a[b_idx])
        first_day = int(rng.integers(0, train_days - 30))
        days = [first_day]
        curr_day = first_day
        for _ in range(k - 1):
            gap = int(rng.integers(25, 165))
            next_day = curr_day + gap
            if next_day < total_days:
                days.append(next_day)
                curr_day = next_day
            else:
                break
        for d in days:
            borrower_indices.append(b_idx)
            app_day_offsets.append(d)

    # Group B: 3,500 unseen borrowers whose first loan originates strictly in Months 16-18 (OOT)
    loan_counts_b = rng.choice([1, 2], size=N_OOT_NEW_BORROWERS, p=[0.84, 0.16])
    for offset_idx in range(N_OOT_NEW_BORROWERS):
        b_idx = n_train_cohort + offset_idx
        k = int(loan_counts_b[offset_idx])
        first_day = int(train_days + rng.integers(0, oot_days - 20))
        days = [first_day]
        if k == 2:
            gap = int(rng.integers(20, 55))
            if first_day + gap < total_days:
                days.append(first_day + gap)
        for d in days:
            borrower_indices.append(b_idx)
            app_day_offsets.append(d)

    return np.asarray(borrower_indices, dtype=int), np.asarray(app_day_offsets, dtype=int)


def generate_raw_bnpl_data(seed: int = SEED) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic Indonesian BNPL borrower and application tables (~5% dirty rows)."""
    rng = np.random.default_rng(seed)

    borrowers_df, latent_risk = _generate_borrowers(rng)
    b_indices, day_offsets = _build_loan_schedule(rng)

    # Sort globally by borrower then chronological day offset for causal DGP simulation
    order = np.lexsort((day_offsets, b_indices))
    b_indices = b_indices[order]
    day_offsets = day_offsets[order]
    n_clean = len(b_indices)

    app_dates = np.array([START_DATE + timedelta(days=int(d)) for d in day_offsets])
    outcome_dates = np.array([d + timedelta(days=120) for d in app_dates])

    # Borrower attributes aligned to applications
    b_city = borrowers_df["city_tier"].to_numpy()[b_indices]
    b_inc_bracket = borrowers_df["income_bracket"].to_numpy()[b_indices]
    b_emp = borrowers_df["employment_type"].to_numpy()[b_indices]
    b_income = borrowers_df["monthly_income_idr"].to_numpy()[b_indices]
    b_tenure = borrowers_df["ecommerce_tenure_months"].to_numpy()[b_indices]
    b_kol = borrowers_df["slik_kol_status"].to_numpy()[b_indices]
    b_active = borrowers_df["active_fintech_loans"].to_numpy()[b_indices]
    b_inq = borrowers_df["bureau_inquiries_90d"].to_numpy()[b_indices]
    b_latent = latent_risk[b_indices]

    # Loan principal calibrated around ~Rp 5.000.000 mean
    income_scale = np.clip((b_income / 6_500_000.0) ** 0.25, 0.75, 1.45)
    raw_principal = 4_750_000.0 * income_scale * rng.lognormal(mean=-0.04, sigma=0.42, size=n_clean)
    principal_idr = np.round(np.clip(raw_principal, 1_000_000.0, 15_000_000.0) / 50_000.0) * 50_000.0

    tenor_months = rng.choice([3, 6, 9, 12], size=n_clean, p=[0.36, 0.34, 0.16, 0.14])
    loan_purpose = rng.choice(LOAN_PURPOSES, size=n_clean, p=[0.30, 0.24, 0.18, 0.13, 0.15])

    # Behavioral risk ratios correlated with latent propensity
    dti_base = 0.24 + 0.08 * np.clip(b_latent, -1.2, 2.0) + rng.normal(0.0, 0.11, size=n_clean)
    dti_ratio = np.round(np.clip(dti_base, 0.04, 0.88), 4)

    util_base = 0.36 + 0.12 * np.clip(b_latent, -1.2, 2.0) + rng.normal(0.0, 0.18, size=n_clean)
    bnpl_utilization = np.round(np.clip(util_base, 0.02, 0.98), 4)

    payday_base = 0.72 - 0.11 * np.clip(b_latent, -1.2, 2.0) + rng.normal(0.0, 0.16, size=n_clean)
    payday_repayment_alignment = np.round(np.clip(payday_base, 0.08, 1.00), 4)

    # Static + non-linear interaction risk score (without sequential history yet)
    city_effect = np.where(b_city == "Jabodetabek", -0.14, np.where(b_city == "Tier-1 Metro", 0.04, 0.22))
    income_effect = np.where(
        b_inc_bracket == "> Rp 15 Jt",
        -0.40,
        np.where(
            b_inc_bracket == "Rp 8-15 Jt",
            -0.20,
            np.where(b_inc_bracket == "Rp 4,5-8 Jt", 0.05, 0.26),
        ),
    )
    emp_effect = np.where(
        b_emp == "Civil Servant / BUMN",
        -0.38,
        np.where(b_emp == "Salaried Private", -0.12, np.where(b_emp == "SME / Merchant", 0.18, 0.40)),
    )
    installment_est = (principal_idr * (1.0 + 0.025 * tenor_months)) / tenor_months
    inst_to_inc = installment_est / b_income

    # Non-linear threshold & interaction risk structure (realistic Indonesian BNPL underwriting)
    int_dti_kol = np.where((dti_ratio > 0.40) & (b_kol >= 2), 1.65, 0.0)
    int_stacking = np.where((bnpl_utilization > 0.68) & (b_active >= 3), 1.45, 0.0)
    int_gig_tenor = np.where((b_emp == "Gig / Informal") & (tenor_months >= 9), 1.25, 0.0)
    int_inq_util = np.where((b_inq >= 3) & (bnpl_utilization > 0.62), 0.95, 0.0)
    int_young_high_ticket = np.where((borrowers_df["age_years"].to_numpy()[b_indices] <= 26) & (inst_to_inc > 0.25), 0.90, 0.0)
    int_clean_repeat_discount = np.where((b_kol == 1) & (dti_ratio < 0.32) & (payday_repayment_alignment > 0.72), -0.65, 0.0)

    # Mild temporal macro drift over the 18-month horizon
    macro_drift = 0.16 * np.clip((day_offsets - 300.0) / 249.0, 0.0, 1.0)

    base_logit = (
        -3.20
        + 0.42 * b_latent
        + 1.35 * (dti_ratio ** 2) * 2.2
        + 1.15 * (bnpl_utilization ** 2) * 1.8
        + 0.28 * (b_kol - 1)
        + 0.10 * b_active
        + 0.08 * b_inq
        - 0.75 * payday_repayment_alignment
        - 0.010 * b_tenure
        + 0.05 * (tenor_months - 3) / 3.0
        + 0.95 * np.clip(inst_to_inc, 0.0, 1.0)
        + city_effect
        + income_effect
        + emp_effect
        + int_dti_kol
        + int_stacking
        + int_gig_tenor
        + int_inq_util
        + int_young_high_ticket
        + int_clean_repeat_discount
        + macro_drift
    )

    # Sequential causal draw: prior matured defaults affect subsequent loan default odds
    default_90dpd = np.zeros(n_clean, dtype=int)
    dpd_max_observed = np.zeros(n_clean, dtype=int)

    prev_b = -1
    prior_matured_outcomes: list[tuple[date, int]] = []
    prior_total = 0

    for i in range(n_clean):
        b = int(b_indices[i])
        curr_date = app_dates[i]
        if b != prev_b:
            prev_b = b
            prior_matured_outcomes = []
            prior_total = 0

        matured_defaults = sum(1 for (od, y) in prior_matured_outcomes if od < curr_date and y == 1)
        matured_count = sum(1 for (od, _) in prior_matured_outcomes if od < curr_date)

        # Clean repeat borrowers get a small trust discount; matured prior defaults carry a sharp penalty
        hist_adj = 0.0
        if matured_defaults > 0:
            hist_adj = 1.10 + 0.35 * min(matured_defaults, 3)
        elif matured_count >= 1:
            hist_adj = -0.30

        # Slight first-time thin-file uncertainty
        if prior_total == 0:
            hist_adj += 0.08

        prob = float(_sigmoid(base_logit[i] + hist_adj))
        y = int(rng.random() < prob)
        default_90dpd[i] = y
        if y == 1:
            dpd_max_observed[i] = int(rng.integers(90, 155))
        else:
            dpd_max_observed[i] = int(rng.choice([0, 0, 0, 5, 12, 22, 35], p=[0.62, 0.12, 0.08, 0.07, 0.05, 0.04, 0.02]))

        prior_matured_outcomes.append((outcome_dates[i], y))
        prior_total += 1

    # Shuffle clean order before assigning IDs and injecting ~5% dirty records
    perm = rng.permutation(n_clean)
    app_ids = [f"APP-{i:07d}" for i in range(1, n_clean + 1)]
    ingested_base = [
        f"{app_dates[idx].isoformat()}T{int(rng.integers(8, 22)):02d}:{int(rng.integers(0, 60)):02d}:00"
        for idx in perm
    ]

    clean_apps = pd.DataFrame(
        {
            "application_id": app_ids,
            "borrower_id": borrowers_df["borrower_id"].to_numpy()[b_indices[perm]].astype(object),
            "application_date": [app_dates[idx].isoformat() for idx in perm],
            "outcome_known_date": [outcome_dates[idx].isoformat() for idx in perm],
            "ingested_at": ingested_base,
            "principal_idr": principal_idr[perm].astype(float),
            "tenor_months": tenor_months[perm].astype(int),
            "loan_purpose": loan_purpose[perm].astype(object),
            "dti_ratio": dti_ratio[perm].astype(float),
            "bnpl_utilization": bnpl_utilization[perm].astype(float),
            "payday_repayment_alignment": payday_repayment_alignment[perm].astype(float),
            "default_90dpd": default_90dpd[perm].astype(int),
            "dpd_max_observed": dpd_max_observed[perm].astype(int),
        }
    )

    # Inject ~5% realistic dirty rows (~2,350 rows) that 01_staging_cleaning.sql must catch & audit
    n_dup = int(0.018 * n_clean)
    n_bad_idr = int(0.010 * n_clean)
    n_null_date = int(0.010 * n_clean)
    n_bad_ratio = int(0.012 * n_clean)

    dup_rows = clean_apps.sample(n=n_dup, random_state=seed).copy()
    dup_rows["ingested_at"] = "2024-07-01T00:00:00"  # older ingestion timestamp loses dedup tie-break

    bad_idr_rows = clean_apps.sample(n=n_bad_idr, random_state=seed + 1).copy()
    bad_idr_rows["application_id"] = [f"APP-BADIDR-{i:05d}" for i in range(n_bad_idr)]
    bad_idr_rows["principal_idr"] = rng.choice([-500_000.0, 0.0, 75_000_000.0], size=n_bad_idr)

    null_date_rows = clean_apps.sample(n=n_null_date, random_state=seed + 2).copy()
    null_date_rows["application_id"] = [f"APP-BADDT-{i:05d}" for i in range(n_null_date)]
    half = n_null_date // 2
    null_date_rows.iloc[:half, null_date_rows.columns.get_loc("borrower_id")] = None
    null_date_rows.iloc[half:, null_date_rows.columns.get_loc("application_date")] = "2026-02-15"

    bad_ratio_rows = clean_apps.sample(n=n_bad_ratio, random_state=seed + 3).copy()
    bad_ratio_rows["application_id"] = [f"APP-BADRAT-{i:05d}" for i in range(n_bad_ratio)]
    bad_ratio_rows["dti_ratio"] = rng.choice([-0.15, 1.35, 1.80], size=n_bad_ratio)

    raw_applications = pd.concat(
        [clean_apps, dup_rows, bad_idr_rows, null_date_rows, bad_ratio_rows],
        ignore_index=True,
    )
    raw_applications = raw_applications.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return borrowers_df, raw_applications
