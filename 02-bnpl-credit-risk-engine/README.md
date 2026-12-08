# 02: Indonesian BNPL Credit Risk & Rupiah Profit Engine

**Live Interactive Model Validation Report:** [https://thestardustman.github.io/id-fintech-data-portfolio/02-bnpl-credit-risk-engine/](https://thestardustman.github.io/id-fintech-data-portfolio/02-bnpl-credit-risk-engine/)

An end-to-end credit underwriting warehouse, probability calibration pipeline, Rupiah expected loss optimizer, static interactive HTML validation report, and CLI scorer calibrated to **Indonesian Buy Now, Pay Later (BNPL) and P2P micro-lending unit economics (IDR / Rp)**. Built to answer three Credit Risk and Analytics questions:

1. **How do we engineer repeat-borrower behavioral features with zero future leakage** across 18 origination months?
2. **Do post-hoc calibrated XGBoost probabilities improve discrimination and calibration across Indonesian borrower slices** (`city_tier`, `income_bracket`, unseen `New Borrower` vs. `Repeat Borrower`)?
3. **What probability cutoff `t*` maximizes Net Portfolio Profit in IDR under an 8.0% portfolio 90+ DPD cap**, and how much Rupiah loss does it prevent versus naive `0.50` approval thresholding?

---

## Executive Snapshot (Verified Outputs)

| Metric / Audit Check | Observed Output | Business Interpretation |
|---|---|---|
| **Clean Applications / Borrowers** | `49,760` loans / `27,500` borrowers | Retained `95.24%` of `52,246` raw rows (`data_quality_audit`) |
| **Mean Principal & 90+ DPD Rate** | `Rp 5,11 Jt` / `11.37%` default | `Rp 254,19 M` total volume; `44.7%` repeat borrower share |
| **OOT Split & Unseen Entities** | `41,698` Train/CV / `8,062` OOT Test | Months 16-18 (`2025-10` to `2025-12`); `3,800` OOT new borrowers 100% disjoint from Train/CV |
| **Logistic Regression (OOT Test)** | `ROC-AUC 0.8446` / `PR-AUC 0.5336` | `Brier 0.0774`, `ECE 0.0087`, `NLL 0.2670` (interpretable baseline) |
| **XGBoost Uncalibrated (OOT Test)** | `ROC-AUC 0.8552` / `PR-AUC 0.5727` | `Brier 0.0737`, `ECE 0.0094`, `NLL 0.2568` |
| **XGBoost Calibrated - Isotonic (OOT)** | `ROC-AUC 0.8575` / `PR-AUC 0.5773` | `Brier 0.0733`, `ECE 0.0087`, `NLL 0.2552` (calibrator selected inside `TRAIN_CV`) |
| **Optimal Rupiah Cutoff (`t* = 0.14`)** | **`Rp 3,25 M`** OOT Net Profit | `79.9%` approval (`6,441` loans), `4.83%` NPL (under `8.0%` cap) |
| **Incremental Gain vs. Naive `0.50`** | **`+Rp 565,48 Jt`** (`-3.38 pp` NPL) | Naive `0.50` earns `Rp 2,68 M` at `8.21%` NPL (breaches `8.0%` cap) |

---

## Validation Figures

Explore the full interactive report with Plotly hover tooltips and subgroup tabs at [https://thestardustman.github.io/id-fintech-data-portfolio/02-bnpl-credit-risk-engine/](https://thestardustman.github.io/id-fintech-data-portfolio/02-bnpl-credit-risk-engine/), or review the high-DPI exports below:

### 1. Rupiah Profit Curve & Approval vs. 90+ DPD Trade-Off
![Rupiah Profit and NPL Curve](assets/profit_npl_curve.png)

### 2. OOT Calibration Reliability, ROC & Precision-Recall Curves
![Calibration and Discrimination Curves](assets/calibration_discrimination.png)

### 3. Subgroup Slice Audit & Global TreeSHAP Risk Drivers
![Subgroup Slice Audit and Global SHAP](assets/slice_audit_and_shap.png)

### 4. Sample Applicant Underwriting Dossiers (`APPROVE`, `MANUAL REVIEW`, `REJECT`)
![Sample Applicant Underwriting Dossiers](assets/applicant_dossiers_shap.png)

---

## Architecture & Analytical Safeguards

```text
id-fintech-data-portfolio/
├── docs/02-bnpl-credit-risk-engine/
│   └── index.html                    # GitHub Pages interactive Plotly validation report
└── 02-bnpl-credit-risk-engine/
    ├── assets/                       # High-DPI static PNG exports for README
    ├── data/
    │   ├── bnpl_credit_risk.duckdb   # Embedded analytical warehouse
    │   ├── evaluation_summary.json   # Verified OOT & slice audit metrics
    │   └── model_artifacts.joblib    # Fitted pipelines, calibrator & SHAP explainer
    ├── sql/                          # Uppercase, CTE-first DuckDB SQL models
    │   ├── 01_staging_cleaning.sql   # Dedup, IDR/ratio hygiene & data_quality_audit
    │   ├── 02_intermediate_features.sql # Point-in-time borrower history (strict < cutoffs)
    │   └── 03_marts_credit_scoring.sql  # mart_credit_applications & mart_portfolio_risk_summary
    ├── src/
    │   ├── contracts.py              # Pydantic v2 + Pandera boundary schemas
    │   ├── data_generator.py         # Deterministic Indonesian BNPL simulator (SEED = 42)
    │   ├── economics.py              # Rupiah P&L curve, t* optimizer & 3-tier policy
    │   ├── modeling.py               # Temporal+entity CV, calibration, slice audit & SHAP
    │   ├── reporting.py              # Static interactive HTML report & PNG exporter
    │   ├── cli.py                    # Single-applicant & batch CSV/Parquet CLI scorer
    │   └── pipeline.py               # End-to-end warehouse, training & report runner
    ├── tests/
    │   ├── test_contracts_and_sql.py # Schema rejection & point-in-time zero-leakage SQL tests
    │   ├── test_modeling_and_economics.py # Artifact checks & Hypothesis monotonic invariants
    │   └── test_reporting_and_cli.py # HTML report, PNG exports & CLI scoring tests
    ├── Dockerfile
    └── requirements.txt
```

### Engineering Controls
- **Data Contracts (`src/contracts.py`):** Validates `stg_borrowers`, `stg_applications`, and `mart_credit_applications` using both Pydantic v2 `BaseModel` field constraints and Pandera `DataFrameSchema` checks (IDR bounds, ratio intervals `[0, 1]`, enum categories, and consistent prior default counts).
- **Point-in-Time Zero-Leakage SQL (`sql/02_intermediate_features.sql`):** Joins prior loans strictly on `prior.application_date < curr.application_date`, and gates historical default counts and max DPD on `prior.outcome_known_date < curr.application_date` so unmatured applications never leak future defaults backward.
- **Temporal + Entity-Aware Validation (`src/modeling.py`):** Splits train (`2024-07` to `2025-09`) from out-of-time test (`2025-10` to `2025-12`). Fits imputers, scalers, one-hot encoders, and `CalibratedClassifierCV` strictly inside 5-fold `StratifiedGroupKFold` grouped by `borrower_id` (`n_jobs=1` for deterministic reproducibility). Selects between `isotonic` and `sigmoid` calibration on an internal `TRAIN_CV` holdout (`Months 1-12 -> 13-15`) so `OOT_TEST` stays untouched until final evaluation.
- **Rupiah Profit Optimization (`src/economics.py`):** Evaluates net profit over $t \in [0.05, 0.60]$ at `NetYield = 14%` and `LGD = 72%`, constraining `approved_npl_rate <= 8.0%`. Maps individual applicants into `APPROVE`, `MANUAL REVIEW`, or `REJECT` with aggregated plain-English OJK SHAP reason codes.

---

## Design Trade-Offs & Limitations

- **Isotonic Calibration Step Functions vs. Tail Log-Loss:** Isotonic regression improves OOT discrimination (`ROC-AUC 0.8552 -> 0.8575`), proper scoring rules (`Brier 0.0737 -> 0.0733`, `NLL 0.2568 -> 0.2552`), and calibration error (`ECE 0.0094 -> 0.0087`) on `41,698` training rows. Because isotonic maps probabilities into piecewise-constant steps, tail bins with sparse defaults can push extreme probability estimates toward `0.0` or `1.0`, making `NLL` sensitive to single tail surprises on smaller validation sets.
- **Static HTML Validation Report + CLI vs. Hosted Dashboard Server:** Replacing a stateful Python dashboard server with a static Plotly HTML report (`docs/02-bnpl-credit-risk-engine/index.html`) plus a batch/single CLI scorer eliminates cold starts and server hosting overhead on GitHub Pages while keeping model inspection and batch scoring reproducible. The trade-off is that interactive parameter stress-testing (`LGD`, `NetYield` sliders) moves from live browser controls into CLI arguments (`--cutoff`, `--net-yield`, `--lgd`).
- **Embedded DuckDB vs. Production Feature Store:** Running SQL transforms in embedded DuckDB keeps local setup and container builds self-contained with zero external database servers. The trade-off is single-writer locking and batch-only scoring; a production Indonesian BNPL stack would serve online SLIK and behavioral features from Redis/Feast backed by PostgreSQL or BigQuery.
- **Static Unit Economics (`NetYield = 14%`, `LGD = 72%`) & Synthetic Assumptions:** The optimizer applies uniform portfolio yield and LGD across tenors (`3-12` months), and all borrower/bureau records are deterministically simulated (`SEED = 42`) with zero real PII. Real lending books experience tenor-dependent cost of funds, early repayment fee compression, and non-linear recovery curves across `Jabodetabek` versus `Tier-2 & Regional` geographies.

---

## Quickstart

### Local Execution & CLI Scoring
```bash
cd 02-bnpl-credit-risk-engine
pip install -r requirements.txt

# 1. Build DuckDB warehouse, train calibrated models, export HTML report & PNG figures
python -m src.pipeline

# 2. Run all 12 unit, point-in-time SQL zero-leakage, Hypothesis & CLI tests
pytest -v

# 3. Score a single applicant via CLI (presets: prime, borderline, high-risk, or custom flags)
python -m src.cli score --preset high-risk
python -m src.cli score --preset prime --dti-ratio 0.42 --slik-kol-status 2 --json

# 4. Batch-score a CSV or Parquet application file
python -m src.cli batch --input sample_apps.csv --output scored_apps.csv
```

### Docker Execution
```bash
cd 02-bnpl-credit-risk-engine
docker build -t id-bnpl-credit-risk-engine .
docker run --rm id-bnpl-credit-risk-engine python -m src.cli score --preset borderline
```

---

## Data Source, Provenance & Regulatory References

- **Zero-PII Synthetic Data:** All `27,500` borrowers and `52,246` raw applications are deterministically simulated in [`src/data_generator.py`](src/data_generator.py) (`numpy.random.default_rng(42)`). Zero real customer or bureau data is stored or queried.
- **OJK & Indonesian Market Calibration:**
  - Ticket sizes (`Rp 1.000.000-Rp 15.000.000`, mean `Rp 5,11 Jt`), `3-12` month tenors, and `14%` net fee/interest yield reflect OJK **POJK 10/POJK.05/2022** and **SEOJK 19/SEOJK.06/2023** consumer financing limits.
  - Collectibility tiers (`SLIK Kol 1-5`), active fintech loan stacking (`active_fintech_loans`), UMR income bands (`< Rp 4,5 Jt` to `> Rp 15 Jt`), and payday (`25th-3rd`) repayment signals reflect Indonesian P2P/BNPL credit bureau underwriting practices.
- **Methodology References:** Proper scoring rules and probability calibration (*Zadrozny & Elkan, KDD 2002*; *Niculescu-Mizil & Caruana, ICML 2005*), expected profit thresholding in credit scoring (*Hand, 2009*; *Verbraken et al., IEEE TKDE 2014*), and TreeSHAP additive feature attributions (*Lundberg et al., Nature Machine Intelligence 2020*).
