# 01: Indonesian E-Commerce Retention, RFM, Funnel & Cashback A/B Analytics

**Live Interactive Dashboard:** [https://thestardustman-id-ecommerce-retention-ab.streamlit.app/](https://thestardustman-id-ecommerce-retention-ab.streamlit.app/)

An analytics warehouse, statistical experimentation engine, and interactive BI dashboard modeled on **Indonesian marketplace and superapp unit economics (IDR / Rp)**. Built to answer three Product and Growth questions:

1. **Where do buyers churn, and which cohorts retain** once right-censoring bias from incomplete trailing months is removed?
2. **Which user segments drive GMV concentration** (`Champions` vs. `At-Risk High-Value` vs. `Hibernating`), and where does the `View -> Cart -> Checkout -> Paid` funnel drop off?
3. **Should Product ship or kill a Rp 20.000 Cashback Promo** based on statistical validity (SRM, Chi-Square, Welch's t-test, Bonferroni) and **Net Incremental Rupiah Profit**?

---

## Executive Snapshot (Verified Outputs)

| Metric / Experiment Check | Observed Output | Business Interpretation |
|---|---|---|
| **Clean Paid Orders / Active Users** | `101,936` orders / `35,000` users | Deduplicated from `107,186` raw rows (`data_quality_audit`) |
| **Total Clean GMV & AOV** | `Rp 23,05 M` (`Rp 226.121` AOV) | Indonesian basket sizes across Jabodetabek, Tier-1 & Tier-2 |
| **30-Day Retention (Mature Cohorts)** | `39.1%` | Excludes incomplete Jan 2026 trailing month (`> 2025-12`) |
| **Funnel View-to-Paid CVR** | `15.13%` | Largest drop-off at **Add to Cart (`60.1%` drop)** |
| **A/B SRM Check (`α = 0.001`)** | **PASS** (`10,000` vs `10,000`, `p = 1.000`) | Balanced 50/50 split; randomization verified |
| **30-Day Retention Lift** | **`+4.32 pp`** (`29.25%` -> `33.57%`, `p = 4.67e-11`) | `100.0%` statistical power, 95% CI `[+3.03 pp, +5.61 pp]` |
| **Incremental GMV (ITT)** | **`Rp 488,32 Jt`** (`+Rp 48.832` / assigned user) | Welch's t-test `p = 3.77e-42` (intent-to-treat) |
| **Net Incremental Profit & Verdict** | **`Rp 12,91 Jt` (`+21.4%` ROI) -> `SHIP`** | At `15.0%` take rate and `Rp 20.000` voucher (`Rp 60,34 Jt` subsidy) |

---

## Dashboard Gallery

Explore the live app at [https://thestardustman-id-ecommerce-retention-ab.streamlit.app/](https://thestardustman-id-ecommerce-retention-ab.streamlit.app/), or review the static captures below:

### 1. Executive KPIs, 5-Second Ship/Kill Verdict, Cohort Matrix & RFM Share
![Executive Overview](assets/dashboard_overview.png)

### 2. Conversion Funnel & Interactive Cashback Promo ROI Simulator
![Funnel and A/B Simulator](assets/cohort_rfm_funnel.png)

### 3. Statistical Rigor Audit & Bonferroni City-Tier Breakdown
![Statistical Rigor and Bonferroni Breakdown](assets/ab_test_roi.png)

---

## Architecture & SQL Highlights

```text
01-ecommerce-retention-ab/
├── assets/                     # Verified dashboard screenshots
├── data/                       # Embedded DuckDB warehouse (ecommerce_analytics.duckdb)
├── sql/                        # Standalone DuckDB SQL transforms (uppercase, CTE-first)
│   ├── 01_data_cleaning.sql    # ROW_NUMBER dedup, IDR hygiene, data_quality_audit view
│   ├── 02_cohort_retention.sql # DATE_TRUNC, LAG/LEAD deltas, right-censoring guard
│   ├── 03_rfm_segmentation.sql # Deterministic multi-key NTILE(4) -> 5 MECE CRM segments
│   └── 04_funnel_dropoff.sql   # Monotonic session progression + NULLIF zero-div safety
├── src/
│   ├── etl.py                  # Deterministic Indonesian dataset generator (seed=42) + SQL runner
│   ├── ab_testing.py           # SRM, Power, Chi-Square, Welch's T-Test, Bonferroni & Rp ROI
│   └── metrics.py              # Read-only DuckDB query layer, filter guards & IDR formatters
├── tests/
│   └── test_analytics.py       # 10 pytest unit & pipeline integrity tests
├── app.py                      # Streamlit Executive Dashboard
├── Dockerfile                  # Reproducible Python 3.11 container
└── requirements.txt
```

### Analytical Safeguards
- **Cohort Right-Censoring Protection (`02_cohort_retention.sql`):** Detects when `MAX(order_timestamp)` falls mid-month (`2026-01-15 < LAST_DAY('2026-01-15')`), sets `max_complete_month = '2025-12-01'`, and excludes immature cells from headline 30-day retention and the heatmap.
- **Deterministic RFM Tie-Breaking (`03_rfm_segmentation.sql`):** Single-order buyers are ordered deterministically inside `NTILE(4)` (`frequency_orders ASC, monetary_idr ASC, recency_days DESC, user_id ASC`) so repeat runs assign identical buckets with 100% MECE coverage.
- **SRM, Peeking & Multiple-Testing Guardrails (`src/ab_testing.py`):** Blocks `SHIP` on Sample Ratio Mismatch (`α = 0.001`), checks pre-registered sample size per arm, evaluates **intent-to-treat GMV per assigned user** via Welch's t-test, and applies **Bonferroni correction** (`α / 3`) across `Jabodetabek`, `Tier-1 Metro`, and `Tier-2 & Regional` slices.

---

## Design Trade-Offs & Limitations

- **Embedded DuckDB vs. PostgreSQL / Cloud Warehouses:** DuckDB provides fast analytical scans and zero-infrastructure execution in local setups and Streamlit Cloud. The trade-off is single-writer locking and the absence of multi-tenant role-based access control. In a high-concurrency production stack, transactional ingestion would land in PostgreSQL or an event stream, feeding scheduled dbt models on BigQuery or Snowflake.
- **Synthetic Benchmark Assumptions:** All tables are deterministically simulated (`SEED = 42`) from public Indonesian market benchmarks with zero real PII. Real promo rollouts introduce dynamics not modeled here, including voucher cannibalization among organic repeat buyers, novelty decay after initial launch, supply-side stockouts during Twin-Date peaks, and payback horizons extending beyond 30 days.
- **Streamlit Free-Tier Cold Starts:** Streamlit Community Cloud puts idle apps to sleep (~10-15 seconds to wake on first click). Top-level KPIs and screenshots are surfaced above in this README so recruiters can review results immediately without waiting on container boot.

---

## Quickstart

### Local Execution
```bash
cd 01-ecommerce-retention-ab
pip install -r requirements.txt

# 1. Build DuckDB warehouse & execute all 4 SQL models
python src/etl.py

# 2. Run automated unit & pipeline test suite
pytest -v

# 3. Launch interactive Streamlit dashboard (auto-bootstraps DB if absent)
streamlit run app.py
```

### Docker Execution
```bash
cd 01-ecommerce-retention-ab
docker build -t id-ecommerce-retention-ab .
docker run -p 8501:8501 id-ecommerce-retention-ab
```

---

## Data Source, Provenance & References

- **Synthetic / Zero-PII Guarantee:** All user, order, funnel, and experiment records are **100% deterministically simulated** in [`src/etl.py`](src/etl.py) (`numpy.random.default_rng(42)`). The warehouse contains **zero real customer PII** and runs offline.
- **Schema Inspiration:** Table structure (orders, payments, user geography, order statuses, and deduplication patterns) adapts the public *Brazilian E-Commerce Public Dataset by Olist* ([Kaggle: `olistbr/brazilian-ecommerce`](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)), extended with session-level funnel events and randomized promo experiment tables for Indonesian superapp workflows.
- **Indonesian Market Calibration Benchmarks:** IDR AOV ranges (`Rp 195.000-Rp 245.000`), platform take rates (`8%-17%` by category), payment mix (`E-Wallet / GoPay / OVO / ShopeePay`, `Virtual Account`, `QRIS`, `COD`, `PayLater`), `Jabodetabek / Tier-1 Metro / Tier-2 & Regional` tiers, and payday (`25th-1st`) plus Twin-Date (`10.10`, `11.11`, `12.12`) seasonality reflect public industry benchmarks from Google, Temasek & Bain (*e-Conomy SEA*), Momentum Works (*Ecommerce in Southeast Asia*), and Bank Indonesia digital payment/QRIS statistics.
- **Experimentation Methodology References:** Sample Ratio Mismatch (`α = 0.001`), peeking/power guardrails, intent-to-treat (ITT) revenue testing, and Bonferroni multiple-testing adjustments follow *Trustworthy Online Controlled Experiments* (Kohavi, Tang & Xu, Cambridge University Press, 2020) and *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments* (Fabijan et al., KDD 2019).
