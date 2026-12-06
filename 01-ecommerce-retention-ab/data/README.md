# Data Directory

This folder stores the embedded analytical DuckDB warehouse (`ecommerce_analytics.duckdb`) built deterministically by `src/etl.py`.

## Dataset Specification (Deterministic Indonesian Marketplace Simulation)
- **Random Seed:** `42` (`numpy.random.default_rng(42)`)
- **Date Window:** `2025-01-01` through `2026-01-15` (12 complete calendar months + 1 intentionally incomplete trailing month `2026-01` to test right-censoring protection).
- **Users (`raw_users`):** `35,000` Indonesian marketplace users across `Jabodetabek` (42%), `Tier-1 Metro` (33%), and `Tier-2 & Regional` (25%).
- **Orders (`raw_orders`):** `107,186` raw order rows (yielding `101,936` deduplicated valid paid orders in `clean_orders`) with Indonesian Rupiah (IDR) AOV around `Rp 226.121`, payday/Ramadan/Harbolnas (`10.10`, `11.11`, `12.12`) seasonality, and ~5% realistic dirty records (duplicates, cancellations, nulls, non-positive amounts).
- **Funnel Events (`raw_funnel_events`):** `200,000` browsing sessions across `view -> cart -> checkout -> paid`.
- **A/B Test (`raw_ab_assignments`):** `20,000` randomized users (`control` vs `treatment_cashback_rp20k`) evaluated over a completed 30-day window (`2025-11-01` to `2025-11-30`).

## Provenance & Attribution
- **Zero-PII Synthetic Data:** Generated deterministically by `src/etl.py`; contains no real personal data.
- **Schema Inspiration:** Relational order/payment/geography pattern inspired by the public *Brazilian E-Commerce Public Dataset by Olist* (Kaggle: `olistbr/brazilian-ecommerce`), extended with Indonesian funnel and A/B test tables.
- **Market Benchmark Calibration:** IDR unit economics, E-Wallet/QRIS/VA/COD/PayLater shares, and Twin-Date (`10.10`/`11.11`/`12.12`) seasonality calibrated from public Google–Temasek–Bain (*e-Conomy SEA*), Momentum Works (*Ecommerce in Southeast Asia*), and Bank Indonesia digital payment benchmarks.

To regenerate the warehouse from scratch:
```bash
python src/etl.py
```
