# Data Directory

This folder stores the embedded analytical DuckDB warehouse (`bnpl_credit_risk.duckdb`), trained model artifacts (`model_artifacts.joblib`), and evaluation summary (`evaluation_summary.json`) generated deterministically by `src/pipeline.py`.

## Dataset Specification (Deterministic Indonesian BNPL Simulation)
- **Random Seed:** `42` (`numpy.random.default_rng(42)`)
- **Date Window:** `2024-07-01` through `2025-12-31` (18 origination months; Months 1-15 `TRAIN_CV`, Months 16-18 `OOT_TEST`).
- **Borrowers (`raw_borrowers`):** `26,000` synthetic Indonesian borrowers across `Jabodetabek` (42%), `Tier-1 Metro` (33%), and `Tier-2 & Regional` (25%) with zero real PII.
- **Applications (`raw_applications`):** `46,000+` clean applications (with ~5% intentional dirty rows injected prior to `01_staging_cleaning.sql` deduplication and IDR hygiene).
- **Target Label:** `default_90dpd` (binary 90+ Days Past Due default flag), calibrated to an ~11%-15% default rate across UMR income tiers, employment segments, SLIK Kol statuses, DTI ratios, and BNPL utilization.

## Provenance & Benchmark Calibration
- **Zero-PII Guarantee:** All borrower, bureau, and loan application records are deterministically simulated in `src/data_generator.py`.
- **Regulatory & Market Calibration:** Ticket sizes (`Rp 1.000.000-Rp 15.000.000`, mean ~`Rp 5.000.000`), tenors (`3-12` months), net yield margins (`14%`), and credit bureau (`SLIK Kol 1-5`) + fintech loan stacking features reflect public OJK POJK 10/2022 and SEOJK 19/2023 guidelines alongside Indonesian consumer credit benchmarks.

To regenerate the warehouse and retrain models from scratch:
```bash
python src/pipeline.py
```
