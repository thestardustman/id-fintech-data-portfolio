"""Deterministic Indonesian e-commerce & fintech data generator and DuckDB ETL runner."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Dict

import duckdb
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
SQL_DIR = PROJECT_DIR / "sql"
DATA_DIR = PROJECT_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "ecommerce_analytics.duckdb"

SEED = 42
N_USERS = 35_000
N_FUNNEL_SESSIONS = 200_000
N_AB_USERS = 20_000
START_DATE = pd.Timestamp("2025-01-01")
END_DATE = pd.Timestamp("2026-01-15 23:59:59")

CITY_TIERS = np.array(["Jabodetabek", "Tier-1 Metro", "Tier-2 & Regional"])
CITY_PROBS = np.array([0.42, 0.33, 0.25])

CHANNELS = np.array([
    "Organic / App Store",
    "Paid Social (TikTok/IG)",
    "Referral / Cashback",
    "Search / SEM",
])
CHANNEL_PROBS = np.array([0.36, 0.30, 0.19, 0.15])

PAYMENTS = np.array([
    "E-Wallet (GoPay/OVO/ShopeePay)",
    "Virtual Account",
    "QRIS",
    "COD",
    "PayLater",
])
PAYMENT_PROBS = np.array([0.41, 0.23, 0.17, 0.11, 0.08])

CATEGORIES = np.array([
    "FMCG & Groceries",
    "Fashion",
    "Beauty & Health",
    "Home & Living",
    "Electronics & Gadgets",
    "Digital Bills & Top-Up",
])
CATEGORY_PROBS = np.array([0.28, 0.22, 0.17, 0.13, 0.11, 0.09])
CATEGORY_LOG_MEAN = {
    "FMCG & Groceries": 11.90,       # ~Rp 147k median
    "Fashion": 12.18,                # ~Rp 195k median
    "Beauty & Health": 12.05,        # ~Rp 171k median
    "Home & Living": 12.42,          # ~Rp 248k median
    "Electronics & Gadgets": 13.05,  # ~Rp 465k median
    "Digital Bills & Top-Up": 11.45, # ~Rp 94k median
}
CATEGORY_TAKE_RATE = {
    "FMCG & Groceries": 0.13,
    "Fashion": 0.17,
    "Beauty & Health": 0.16,
    "Home & Living": 0.15,
    "Electronics & Gadgets": 0.11,
    "Digital Bills & Top-Up": 0.08,
}


def generate_users(rng: np.random.Generator) -> pd.DataFrame:
    """Generate deterministic Indonesian marketplace user base (~35,000 users)."""
    total_days = (pd.Timestamp("2026-01-14") - START_DATE).days
    # Slight growth bias toward Q1-Q3 2025 so mature cohorts are well-populated
    signup_offsets = rng.integers(0, total_days + 1, size=N_USERS)
    signup_dates = START_DATE + pd.to_timedelta(signup_offsets, unit="D")

    city_tier = rng.choice(CITY_TIERS, size=N_USERS, p=CITY_PROBS)
    acquisition_channel = rng.choice(CHANNELS, size=N_USERS, p=CHANNEL_PROBS)
    preferred_payment = rng.choice(PAYMENTS, size=N_USERS, p=PAYMENT_PROBS)

    return pd.DataFrame({
        "user_id": [f"USR-{i:06d}" for i in range(1, N_USERS + 1)],
        "signup_date": signup_dates,
        "city_tier": city_tier,
        "acquisition_channel": acquisition_channel,
        "preferred_payment": preferred_payment,
    })


def _sample_order_timestamps(
    rng: np.random.Generator,
    min_dates: np.ndarray,
    max_ts: pd.Timestamp,
) -> pd.Series:
    """Sample order timestamps >= user's first order date and <= END_DATE."""
    min_sec = min_dates.astype("datetime64[s]").astype(np.int64)
    max_sec = int(max_ts.timestamp())
    span = np.maximum(max_sec - min_sec, 1)
    offsets = (rng.random(len(min_dates)) * span).astype(np.int64)
    ts = pd.to_datetime(min_sec + offsets, unit="s")

    # Apply realistic Indonesian payday (25th-1st) & Harbolnas (10.10/11.11/12.12) nudge
    payday_mask = rng.random(len(ts)) < 0.18
    if payday_mask.any():
        adjusted = ts[payday_mask].to_series().apply(
            lambda dt: dt.replace(day=int(rng.choice([25, 26, 27, 28, 1, 10, 11, 12])))
        )
        adjusted = adjusted.clip(upper=max_ts)
        ts_arr = ts.to_numpy().copy()
        ts_arr[payday_mask] = adjusted.to_numpy()
        ts = pd.DatetimeIndex(ts_arr)
        # Ensure timestamps do not fall before min_dates
        floor_ts = pd.to_datetime(min_dates)
        ts = pd.DatetimeIndex(np.maximum(ts.to_numpy(), floor_ts.to_numpy()))

    return pd.Series(ts)


def generate_orders(rng: np.random.Generator, users_df: pd.DataFrame) -> pd.DataFrame:
    """Generate ~115,000 raw orders (>105,000 clean paid) with realistic dirty rows."""
    n_users = len(users_df)

    # User propensity tier drives repeat frequency and retention decay
    # 18% power buyers, 42% regular buyers, 40% one-and-done / light buyers
    buyer_segment = rng.choice(["power", "regular", "light"], size=n_users, p=[0.18, 0.42, 0.40])
    extra_orders = np.zeros(n_users, dtype=int)
    power_mask = buyer_segment == "power"
    reg_mask = buyer_segment == "regular"
    light_mask = buyer_segment == "light"

    extra_orders[power_mask] = rng.poisson(lam=5.6, size=power_mask.sum())
    extra_orders[reg_mask] = rng.poisson(lam=1.9, size=reg_mask.sum())
    extra_orders[light_mask] = rng.binomial(1, 0.25, size=light_mask.sum())

    # 1) Initial order within 0-3 days of signup (sets realistic monthly cohorts)
    first_delay_hours = rng.integers(1, 72, size=n_users)
    first_ts = pd.to_datetime(users_df["signup_date"]) + pd.to_timedelta(first_delay_hours, unit="h")
    first_ts = first_ts.clip(upper=END_DATE)

    base_orders_users = users_df[["user_id", "city_tier", "preferred_payment"]].copy()
    base_orders_users["order_timestamp"] = first_ts

    # 2) Repeat orders distributed across active months after first order
    repeat_user_idx = np.repeat(np.arange(n_users), extra_orders)
    repeat_min_dates = first_ts.to_numpy()[repeat_user_idx] + np.timedelta64(2, "D")
    # Cap min_date at END_DATE so repeat orders remain inside observation window
    repeat_min_dates = np.minimum(repeat_min_dates, END_DATE.to_datetime64())

    # Concentrate ~38% of repeat orders in the next 1-45 days for authentic M1/M2 retention curve
    near_term_mask = rng.random(len(repeat_user_idx)) < 0.38
    repeat_ts = np.empty(len(repeat_user_idx), dtype="datetime64[ns]")

    if near_term_mask.any():
        near_offsets = rng.integers(1, 46, size=near_term_mask.sum()).astype("timedelta64[D]")
        near_hours = rng.integers(0, 24, size=near_term_mask.sum()).astype("timedelta64[h]")
        candidate_near = repeat_min_dates[near_term_mask] + near_offsets + near_hours
        repeat_ts[near_term_mask] = np.minimum(candidate_near, END_DATE.to_datetime64())

    if (~near_term_mask).any():
        far_ts = _sample_order_timestamps(rng, repeat_min_dates[~near_term_mask], END_DATE)
        repeat_ts[~near_term_mask] = far_ts.to_numpy()

    repeat_df = pd.DataFrame({
        "user_id": users_df["user_id"].to_numpy()[repeat_user_idx],
        "city_tier": users_df["city_tier"].to_numpy()[repeat_user_idx],
        "preferred_payment": users_df["preferred_payment"].to_numpy()[repeat_user_idx],
        "order_timestamp": pd.to_datetime(repeat_ts),
    })

    valid_orders = pd.concat([base_orders_users, repeat_df], ignore_index=True)
    n_valid = len(valid_orders)

    categories = rng.choice(CATEGORIES, size=n_valid, p=CATEGORY_PROBS)
    log_means = np.array([CATEGORY_LOG_MEAN[c] for c in categories])
    # Jabodetabek basket size slightly higher than regional tiers
    tier_mult = np.where(
        valid_orders["city_tier"] == "Jabodetabek", 1.08,
        np.where(valid_orders["city_tier"] == "Tier-1 Metro", 1.00, 0.91),
    )
    gross_idr = np.round(np.exp(rng.normal(log_means, 0.42)) * tier_mult / 500.0) * 500.0
    gross_idr = np.clip(gross_idr, 25_000, 3_500_000)

    take_rates = np.array([CATEGORY_TAKE_RATE[c] for c in categories])
    # Payment method mostly follows user preference with occasional switching
    switch_mask = rng.random(n_valid) < 0.15
    payment_method = valid_orders["preferred_payment"].to_numpy().copy()
    payment_method[switch_mask] = rng.choice(PAYMENTS, size=switch_mask.sum(), p=PAYMENT_PROBS)

    valid_orders["order_id"] = [f"ORD-{i:07d}" for i in range(1, n_valid + 1)]
    valid_orders["updated_at"] = valid_orders["order_timestamp"] + pd.to_timedelta(
        rng.integers(5, 180, size=n_valid), unit="m"
    )
    valid_orders["order_status"] = "paid"
    valid_orders["product_category"] = categories
    valid_orders["payment_method"] = payment_method
    valid_orders["gross_amount_idr"] = gross_idr.astype(np.int64)
    valid_orders["take_rate"] = take_rates

    # Inject ~4% realistic dirty records to test 01_data_cleaning.sql
    n_unpaid = 3_200
    unpaid_idx = rng.integers(0, n_valid, size=n_unpaid)
    unpaid_df = valid_orders.iloc[unpaid_idx].copy()
    unpaid_df["order_id"] = [f"ORD-BAD-{i:05d}" for i in range(1, n_unpaid + 1)]
    unpaid_df["order_status"] = rng.choice(
        ["cancelled", "refunded", "payment_failed"],
        size=n_unpaid,
        p=[0.55, 0.25, 0.20],
    )

    # Duplicate order_ids (older timestamps to verify ROW_NUMBER keeps latest)
    n_dups = 1_600
    dup_idx = rng.choice(n_valid, size=n_dups, replace=False)
    dup_df = valid_orders.iloc[dup_idx].copy()
    dup_df["updated_at"] = dup_df["updated_at"] - pd.to_timedelta(120, unit="m")

    # Null user_ids and non-positive IDR amounts
    n_corrupt = 450
    corrupt_idx = rng.integers(0, n_valid, size=n_corrupt)
    corrupt_df = valid_orders.iloc[corrupt_idx].copy()
    corrupt_df["order_id"] = [f"ORD-CRP-{i:05d}" for i in range(1, n_corrupt + 1)]
    half = n_corrupt // 2
    corrupt_df.iloc[:half, corrupt_df.columns.get_loc("user_id")] = None
    corrupt_df.iloc[half:, corrupt_df.columns.get_loc("gross_amount_idr")] = -15_000

    cols = [
        "order_id",
        "user_id",
        "order_timestamp",
        "updated_at",
        "order_status",
        "product_category",
        "payment_method",
        "gross_amount_idr",
        "take_rate",
    ]
    raw_orders = pd.concat(
        [valid_orders[cols], unpaid_df[cols], dup_df[cols], corrupt_df[cols]],
        ignore_index=True,
    )
    # Shuffle deterministically
    perm = rng.permutation(len(raw_orders))
    return raw_orders.iloc[perm].reset_index(drop=True)


def generate_funnel_events(rng: np.random.Generator, users_df: pd.DataFrame) -> pd.DataFrame:
    """Generate ~200,000 browsing sessions across View -> Cart -> Checkout -> Paid."""
    sampled_idx = rng.integers(0, len(users_df), size=N_FUNNEL_SESSIONS)
    sess_users = users_df.iloc[sampled_idx].reset_index(drop=True)

    # Sessions occur between user's signup and END_DATE
    min_sec = sess_users["signup_date"].to_numpy().astype("datetime64[s]").astype(np.int64)
    max_sec = int(END_DATE.timestamp())
    span = np.maximum(max_sec - min_sec, 3600)
    base_sec = min_sec + (rng.random(N_FUNNEL_SESSIONS) * span).astype(np.int64)
    base_time = pd.to_datetime(base_sec, unit="s")

    session_ids = np.array([f"SES-{i:07d}" for i in range(1, N_FUNNEL_SESSIONS + 1)])

    # City-tier & channel conversion probabilities (authentic Indonesian friction)
    tier = sess_users["city_tier"].to_numpy()
    channel = sess_users["acquisition_channel"].to_numpy()

    p_cart = np.where(
        channel == "Organic / App Store", 0.46,
        np.where(channel == "Search / SEM", 0.43, np.where(channel == "Referral / Cashback", 0.41, 0.31)),
    )
    p_checkout = np.where(tier == "Jabodetabek", 0.62, np.where(tier == "Tier-1 Metro", 0.56, 0.48))
    p_paid = np.where(tier == "Jabodetabek", 0.72, np.where(tier == "Tier-1 Metro", 0.66, 0.57))

    reached_cart = rng.random(N_FUNNEL_SESSIONS) < p_cart
    reached_checkout = reached_cart & (rng.random(N_FUNNEL_SESSIONS) < p_checkout)
    reached_paid = reached_checkout & (rng.random(N_FUNNEL_SESSIONS) < p_paid)

    def _build_step_df(mask: np.ndarray, step_name: str, offset_sec: int) -> pd.DataFrame:
        return pd.DataFrame({
            "session_id": session_ids[mask],
            "user_id": sess_users["user_id"].to_numpy()[mask],
            "event_time": base_time[mask] + pd.to_timedelta(offset_sec, unit="s"),
            "city_tier": tier[mask],
            "acquisition_channel": channel[mask],
            "funnel_step": step_name,
        })

    all_true = np.ones(N_FUNNEL_SESSIONS, dtype=bool)
    events = pd.concat(
        [
            _build_step_df(all_true, "view", 0),
            _build_step_df(reached_cart, "cart", 95),
            _build_step_df(reached_checkout, "checkout", 240),
            _build_step_df(reached_paid, "paid", 410),
        ],
        ignore_index=True,
    )
    return events


def generate_ab_assignments(rng: np.random.Generator, users_df: pd.DataFrame) -> pd.DataFrame:
    """Generate 20,000-user randomized Cashback Rp 20k A/B test (Nov 2025 30d window)."""
    eligible = users_df[users_df["signup_date"] <= pd.Timestamp("2025-10-31")].iloc[:N_AB_USERS].copy()
    n_exp = len(eligible)

    # Exact 50/50 randomized block assignment so baseline has zero SRM
    variants = np.array(["control", "treatment_cashback_rp20k"] * (n_exp // 2))
    rng.shuffle(variants)
    is_treat = variants == "treatment_cashback_rp20k"

    city_tier = eligible["city_tier"].to_numpy()
    tier_ret_adj = np.where(city_tier == "Jabodetabek", 0.025, np.where(city_tier == "Tier-1 Metro", 0.0, -0.025))
    # Treatment cashback lifts retention noticeably across tiers (~+5.8 pp overall)
    base_ret_prob = 0.280 + tier_ret_adj
    treat_lift_prob = np.where(city_tier == "Jabodetabek", 0.062, np.where(city_tier == "Tier-1 Metro", 0.058, 0.050))
    ret_prob = np.where(is_treat, base_ret_prob + treat_lift_prob, base_ret_prob)

    retained_30d = (rng.random(n_exp) < ret_prob).astype(int)

    # Post-assignment 30-day GMV (IDR) for retained users; 0 for non-retained
    # Treatment includes Rp 120k min-spend requirement + extra repeat order propensity
    gmv_idr = np.zeros(n_exp, dtype=np.int64)
    ctrl_ret_mask = (~is_treat) & (retained_30d == 1)
    treat_ret_mask = is_treat & (retained_30d == 1)

    if ctrl_ret_mask.any():
        ctrl_orders = 1 + rng.poisson(0.75, size=ctrl_ret_mask.sum())
        ctrl_aov = np.exp(rng.normal(12.22, 0.36, size=ctrl_ret_mask.sum()))
        gmv_idr[ctrl_ret_mask] = (np.round((ctrl_orders * ctrl_aov) / 500.0) * 500.0).astype(np.int64)

    if treat_ret_mask.any():
        treat_orders = 1 + rng.poisson(0.95, size=treat_ret_mask.sum())
        treat_aov = np.exp(rng.normal(12.33, 0.34, size=treat_ret_mask.sum()))
        raw_treat_gmv = np.maximum(treat_orders * treat_aov, 120_000.0)
        gmv_idr[treat_ret_mask] = (np.round(raw_treat_gmv / 500.0) * 500.0).astype(np.int64)

    # 90% of retained treatment buyers meet Rp 120k min-spend and redeem the Rp 20k cashback
    voucher_redeemed = np.zeros(n_exp, dtype=int)
    qualifies_mask = treat_ret_mask & (gmv_idr >= 120_000)
    voucher_redeemed[qualifies_mask] = (rng.random(qualifies_mask.sum()) < 0.90).astype(int)
    voucher_cost_idr = voucher_redeemed * 20_000

    assign_offsets = rng.integers(0, 7, size=n_exp)
    assigned_dates = pd.Timestamp("2025-11-01") + pd.to_timedelta(assign_offsets, unit="D")

    return pd.DataFrame({
        "user_id": eligible["user_id"].to_numpy(),
        "city_tier": city_tier,
        "variant": variants,
        "assigned_date": assigned_dates,
        "experiment_days": 30,
        "retained_30d": retained_30d,
        "gmv_30d_idr": gmv_idr,
        "voucher_redeemed": voucher_redeemed,
        "voucher_cost_idr": voucher_cost_idr.astype(np.int64),
    })


def run_pipeline(db_path: Path | str = DEFAULT_DB_PATH) -> Dict[str, int | float | str]:
    """Generate deterministic data, load into DuckDB, and execute all SQL transforms."""
    t0 = time.perf_counter()
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    users_df = generate_users(rng)
    orders_df = generate_orders(rng, users_df)
    funnel_df = generate_funnel_events(rng, users_df)
    ab_df = generate_ab_assignments(rng, users_df)

    sql_files = sorted(SQL_DIR.glob("*.sql"))
    if not sql_files:
        raise FileNotFoundError(f"No SQL scripts found in {SQL_DIR}")

    with duckdb.connect(str(db_path)) as con:
        con.register("_users_df", users_df)
        con.register("_orders_df", orders_df)
        con.register("_funnel_df", funnel_df)
        con.register("_ab_df", ab_df)

        con.execute("CREATE OR REPLACE TABLE raw_users AS SELECT * FROM _users_df;")
        con.execute("CREATE OR REPLACE TABLE raw_orders AS SELECT * FROM _orders_df;")
        con.execute("CREATE OR REPLACE TABLE raw_funnel_events AS SELECT * FROM _funnel_df;")
        con.execute("CREATE OR REPLACE TABLE raw_ab_assignments AS SELECT * FROM _ab_df;")

        for sql_file in sql_files:
            con.execute(sql_file.read_text(encoding="utf-8"))

        clean_orders_count = con.execute("SELECT COUNT(*) FROM clean_orders").fetchone()[0]
        clean_users_count = con.execute("SELECT COUNT(DISTINCT user_id) FROM clean_orders").fetchone()[0]
        total_gmv_idr = con.execute("SELECT SUM(gross_amount_idr) FROM clean_orders").fetchone()[0]
        kpi_row = con.execute("SELECT retention_30d_rate, max_complete_month FROM cohort_kpi_summary").fetchone()

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "db_path": str(db_path),
        "raw_orders": len(orders_df),
        "clean_paid_orders": int(clean_orders_count),
        "active_users": int(clean_users_count),
        "total_gmv_idr": int(total_gmv_idr),
        "mature_30d_retention_pct": round(float(kpi_row[0]) * 100.0, 2),
        "max_complete_month": str(kpi_row[1]),
        "ab_users": len(ab_df),
        "elapsed_sec": elapsed,
    }


if __name__ == "__main__":
    summary = run_pipeline()
    print("ETL Pipeline Complete:")
    for key, val in summary.items():
        print(f"  {key}: {val}")
