# Indonesian Fintech & E-Commerce Data Analytics Portfolio

Production-grade analytics engineering, experimentation, risk modeling, and quantitative BI projects built around **Indonesian digital economy unit economics (IDR / Rp)**. Designed for Data Analyst, Analytics Engineer, and Product BI roles across Jakarta tech ecosystems (**Tokopedia, GoTo, Traveloka, Shopee, Telkomsel, Blibli**).

## Portfolio Status

| # | Project | Focus Area | Core Stack | Status |
|---|---|---|---|---|
| 01 | [`01-ecommerce-retention-ab`](./01-ecommerce-retention-ab/) | E-Commerce Retention, Cohort Hygiene, RFM, Funnel Drop-Off & Cashback A/B Test ROI | DuckDB, SQL, Python, SciPy, Streamlit, Plotly, Pytest | In Progress |
| 02 | `02-bnpl-credit-risk-engine` | BNPL Credit Risk Scoring, Vintage Delinquency & Expected Loss Modeling | Python, SQL, Scikit-Learn | Planned |
| 03 | `03-idx-lq45-quant-tracker` | IDX LQ45 Quantitative Factor & Portfolio Risk Tracker | Python, Time-Series, Financial BI | Planned |

---

## Architecture Principles

- **Modular Engineering:** Clean separation between SQL warehouse transformations (`sql/`), Python statistical/metrics engines (`src/`), automated tests (`tests/`), and interactive BI presentation (`app.py`).
- **Indonesian Market Realism:** All GMV, AOV, promo subsidies, take rates, and ROI figures are modeled in **Indonesian Rupiah (IDR / Rp)** with Jabodetabek, Tier-1 Metro, and Tier-2 Regional segmentation.
- **Zero-Friction Reproducibility:** Embedded DuckDB pipelines and pinned `requirements.txt` + `Dockerfile` setups requiring zero external cloud keys or remote servers.
