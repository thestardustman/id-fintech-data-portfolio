# Indonesian Fintech & E-Commerce Data Analytics Portfolio

Analytics engineering, experimentation, credit risk modeling, and quantitative BI projects built around **Indonesian digital economy unit economics (IDR / Rp)** for Data Analyst, Analytics Engineer, and Product BI roles across Jakarta tech companies (**Tokopedia, GoTo, Traveloka, Shopee, Telkomsel, Blibli**).

## Portfolio Status

| # | Project | Focus Area | Core Stack | Live Demo | Status |
|---|---|---|---|---|---|
| 01 | [`01-ecommerce-retention-ab`](./01-ecommerce-retention-ab/) | E-Commerce Retention, Cohort Hygiene, RFM, Funnel Drop-Off & Cashback A/B Test ROI | DuckDB, SQL, Python, SciPy, Streamlit, Plotly, Pytest | [Live App](https://thestardustman-id-ecommerce-retention-ab.streamlit.app/) | Complete |
| 02 | [`02-bnpl-credit-risk-engine`](./02-bnpl-credit-risk-engine/) | BNPL Credit Risk Scoring, Point-in-Time Features, Probability Calibration & Rupiah Profit Optimization | DuckDB, SQL, Pydantic, Pandera, XGBoost, SHAP, Scikit-Learn, Plotly, Pytest, Hypothesis | [Live Report](https://thestardustman.github.io/id-fintech-data-portfolio/02-bnpl-credit-risk-engine/) | Complete |
| 03 | [`03-idx-lq45-quant-tracker`](./03-idx-lq45-quant-tracker/) | IDX LQ45 Quantitative Factor Research, Point-in-Time DuckDB Warehouse & Portfolio Risk Engine | DuckDB, SQL, Python, Pydantic, Pandera, Plotly, Matplotlib, Pytest | [Live Tearsheet](https://thestardustman.github.io/id-fintech-data-portfolio/03-idx-lq45-quant-tracker/) | Complete |

---

## Engineering Conventions

- **Modular Structure:** SQL warehouse transforms (`sql/`), Python statistical and metrics modules (`src/`), automated tests (`tests/`), and the BI layer (`app.py`) live in separate modules.
- **Indonesian Market Economics:** GMV, AOV, promo subsidies, take rates, and ROI figures are denominated in **Indonesian Rupiah (IDR / Rp)** with Jabodetabek, Tier-1 Metro, and Tier-2 Regional segmentation.
- **Local Reproducibility:** Embedded DuckDB pipelines, pinned `requirements.txt`, and `Dockerfile` configurations run locally with no external cloud keys or database servers.
