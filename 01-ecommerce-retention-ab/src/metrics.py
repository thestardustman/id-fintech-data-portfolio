"""DuckDB query layer, filter-safe KPI aggregations, and Indonesian Rupiah formatters."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import pandas as pd

from src.etl import DEFAULT_DB_PATH, run_pipeline


def format_idr(amount: float | int | None, compact: bool = False) -> str:
    """Format numeric amounts into Indonesian Rupiah (Rp 225.000 or Rp 24,85 M)."""
    if amount is None or pd.isna(amount):
        return "Rp 0"

    val = float(amount)
    sign = "-" if val < 0 else ""
    abs_val = abs(val)

    if compact:
        if abs_val >= 1_000_000_000_000:
            formatted = f"{abs_val / 1_000_000_000_000:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
            return f"{sign}Rp {formatted} T"
        if abs_val >= 1_000_000_000:
            formatted = f"{abs_val / 1_000_000_000:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
            return f"{sign}Rp {formatted} M"
        if abs_val >= 1_000_000:
            formatted = f"{abs_val / 1_000_000:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
            return f"{sign}Rp {formatted} Jt"
        if abs_val >= 10_000:
            formatted = f"{abs_val / 1_000:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")
            return f"{sign}Rp {formatted} Rb"

    whole = int(round(abs_val))
    dotted = f"{whole:,}".replace(",", ".")
    return f"{sign}Rp {dotted}"


def ensure_warehouse(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Ensure DuckDB warehouse exists; bootstrap deterministically if missing."""
    target = Path(db_path)
    if not target.exists():
        run_pipeline(target)
    return target


def _build_filter_clause(
    start_month: Optional[date] = None,
    end_month: Optional[date] = None,
    city_tiers: Optional[List[str]] = None,
    rfm_segments: Optional[List[str]] = None,
    alias: str = "o",
    rfm_alias: str = "r",
) -> Tuple[str, List[Any]]:
    """Build parameterized SQL WHERE clause for consistent dashboard slicing."""
    clauses: List[str] = ["1=1"]
    params: List[Any] = []

    if start_month is not None:
        clauses.append(f"{alias}.order_month >= ?")
        params.append(start_month)
    if end_month is not None:
        clauses.append(f"{alias}.order_month <= ?")
        params.append(end_month)

    if city_tiers is not None:
        if len(city_tiers) == 0:
            clauses.append("1=0")
        else:
            placeholders = ", ".join(["?"] * len(city_tiers))
            clauses.append(f"{alias}.city_tier IN ({placeholders})")
            params.extend(city_tiers)

    if rfm_segments is not None:
        if len(rfm_segments) == 0:
            clauses.append("1=0")
        else:
            placeholders = ", ".join(["?"] * len(rfm_segments))
            clauses.append(f"{rfm_alias}.rfm_segment IN ({placeholders})")
            params.extend(rfm_segments)

    return " AND ".join(clauses), params


def get_filter_options(db_path: Path | str = DEFAULT_DB_PATH) -> Dict[str, List[Any]]:
    """Return available monthly dates, city tiers, and RFM segments."""
    path = ensure_warehouse(db_path)
    with duckdb.connect(str(path), read_only=True) as con:
        months = [
            row[0]
            for row in con.execute(
                "SELECT DISTINCT order_month FROM clean_orders ORDER BY order_month"
            ).fetchall()
        ]
        city_tiers = [
            row[0]
            for row in con.execute(
                "SELECT DISTINCT city_tier FROM clean_orders ORDER BY city_tier"
            ).fetchall()
        ]
        rfm_segments = [
            row[0]
            for row in con.execute(
                "SELECT DISTINCT rfm_segment FROM rfm_user_segments ORDER BY rfm_segment"
            ).fetchall()
        ]
    return {
        "months": months,
        "city_tiers": city_tiers,
        "rfm_segments": rfm_segments,
    }


def get_data_quality_audit(db_path: Path | str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Return raw vs. cleaned order hygiene counts."""
    path = ensure_warehouse(db_path)
    with duckdb.connect(str(path), read_only=True) as con:
        df = con.execute("SELECT * FROM data_quality_audit").fetchdf()
    if df.empty:
        return {}
    return df.iloc[0].to_dict()


def get_executive_kpis(
    db_path: Path | str = DEFAULT_DB_PATH,
    start_month: Optional[date] = None,
    end_month: Optional[date] = None,
    city_tiers: Optional[List[str]] = None,
    rfm_segments: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute top-line GMV, AOV, active buyers, and right-censoring-safe retention & churn."""
    path = ensure_warehouse(db_path)
    where_sql, params = _build_filter_clause(start_month, end_month, city_tiers, rfm_segments)

    order_sql = f"""
        SELECT
            COALESCE(SUM(o.gross_amount_idr), 0) AS total_gmv_idr,
            COALESCE(SUM(o.net_margin_idr), 0) AS total_margin_idr,
            COUNT(DISTINCT o.order_id) AS total_orders,
            COUNT(DISTINCT o.user_id) AS active_users,
            COALESCE(AVG(o.gross_amount_idr), 0.0) AS avg_order_value_idr
        FROM clean_orders AS o
        INNER JOIN rfm_user_segments AS r
            ON o.user_id = r.user_id
        WHERE {where_sql}
    """

    # Compute mature 30d retention & 60d churn respecting active filters
    cohort_df = get_cohort_matrix(
        db_path=path,
        start_month=start_month,
        end_month=end_month,
        city_tiers=city_tiers,
        rfm_segments=rfm_segments,
    )

    with duckdb.connect(str(path), read_only=True) as con:
        row = con.execute(order_sql, params).fetchone()

    total_gmv_idr = int(row[0] or 0)
    total_margin_idr = int(row[1] or 0)
    total_orders = int(row[2] or 0)
    active_users = int(row[3] or 0)
    aov_idr = float(row[4] or 0.0)

    if cohort_df.empty:
        ret_30d_pct = 0.0
        churn_60d_pct = 0.0
        max_complete_month = None
    else:
        m1 = cohort_df[(cohort_df["months_since_cohort"] == 1) & (cohort_df["is_mature_cell"])]
        m2 = cohort_df[(cohort_df["months_since_cohort"] == 2) & (cohort_df["is_mature_cell"])]

        m1_den = m1["cohort_size"].sum() if not m1.empty else 0
        m1_num = m1["retained_users"].sum() if not m1.empty else 0
        ret_30d_pct = (m1_num / m1_den * 100.0) if m1_den > 0 else 0.0

        m2_den = m2["cohort_size"].sum() if not m2.empty else 0
        m2_num = m2["retained_users"].sum() if not m2.empty else 0
        churn_60d_pct = ((1.0 - (m2_num / m2_den)) * 100.0) if m2_den > 0 else 0.0
        max_complete_month = cohort_df["max_complete_month"].max()

    return {
        "total_gmv_idr": total_gmv_idr,
        "total_margin_idr": total_margin_idr,
        "total_orders": total_orders,
        "active_users": active_users,
        "aov_idr": aov_idr,
        "retention_30d_pct": float(ret_30d_pct),
        "churn_60d_pct": float(churn_60d_pct),
        "max_complete_month": max_complete_month,
    }


def get_cohort_matrix(
    db_path: Path | str = DEFAULT_DB_PATH,
    start_month: Optional[date] = None,
    end_month: Optional[date] = None,
    city_tiers: Optional[List[str]] = None,
    rfm_segments: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Return cohort retention table dynamically sliced with right-censoring protection."""
    path = ensure_warehouse(db_path)

    # Fast path when unfiltered: serve precomputed SQL table directly
    if start_month is None and end_month is None and city_tiers is None and rfm_segments is None:
        with duckdb.connect(str(path), read_only=True) as con:
            return con.execute("SELECT * FROM cohort_retention_monthly").fetchdf()

    where_sql, params = _build_filter_clause(start_month, end_month, city_tiers, rfm_segments)
    sql = f"""
        WITH dataset_horizon AS (
            SELECT
                CAST(MAX(order_timestamp) AS DATE) AS max_order_date,
                CASE
                    WHEN CAST(MAX(order_timestamp) AS DATE) >= LAST_DAY(CAST(MAX(order_timestamp) AS DATE))
                        THEN CAST(DATE_TRUNC('month', MAX(order_timestamp)) AS DATE)
                    ELSE CAST(DATE_TRUNC('month', MAX(order_timestamp)) - INTERVAL 1 MONTH AS DATE)
                END AS max_complete_month
            FROM clean_orders
        ),
        filtered_orders AS (
            SELECT
                o.user_id,
                o.order_month
            FROM clean_orders AS o
            INNER JOIN rfm_user_segments AS r
                ON o.user_id = r.user_id
            WHERE {where_sql}
        ),
        user_cohorts AS (
            SELECT
                user_id,
                MIN(order_month) AS cohort_month
            FROM filtered_orders
            GROUP BY user_id
        ),
        user_activity AS (
            SELECT DISTINCT
                f.user_id,
                uc.cohort_month,
                f.order_month AS activity_month,
                DATEDIFF('month', uc.cohort_month, f.order_month) AS months_since_cohort
            FROM filtered_orders AS f
            INNER JOIN user_cohorts AS uc
                ON f.user_id = uc.user_id
        ),
        cohort_sizes AS (
            SELECT
                cohort_month,
                COUNT(DISTINCT user_id) AS cohort_size
            FROM user_cohorts
            GROUP BY cohort_month
        )
        SELECT
            ua.cohort_month,
            ua.months_since_cohort,
            ua.activity_month,
            cs.cohort_size,
            COUNT(DISTINCT ua.user_id) AS retained_users,
            ROUND(
                CAST(COUNT(DISTINCT ua.user_id) AS DOUBLE) / NULLIF(cs.cohort_size, 0),
                6
            ) AS retention_rate,
            dh.max_order_date,
            dh.max_complete_month,
            (ua.activity_month <= dh.max_complete_month) AS is_complete_month,
            (
                ua.cohort_month <= dh.max_complete_month
                AND ua.activity_month <= dh.max_complete_month
            ) AS is_mature_cell
        FROM user_activity AS ua
        INNER JOIN cohort_sizes AS cs
            ON ua.cohort_month = cs.cohort_month
        CROSS JOIN dataset_horizon AS dh
        GROUP BY
            ua.cohort_month,
            ua.months_since_cohort,
            ua.activity_month,
            cs.cohort_size,
            dh.max_order_date,
            dh.max_complete_month
        ORDER BY ua.cohort_month, ua.months_since_cohort
    """
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute(sql, params).fetchdf()


def get_rfm_summary(
    db_path: Path | str = DEFAULT_DB_PATH,
    city_tiers: Optional[List[str]] = None,
    rfm_segments: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Return RFM segment distribution, GMV share, and CRM recommendations."""
    path = ensure_warehouse(db_path)
    if city_tiers is None and rfm_segments is None:
        with duckdb.connect(str(path), read_only=True) as con:
            return con.execute("SELECT * FROM rfm_segment_summary").fetchdf()

    clauses: List[str] = ["1=1"]
    params: List[Any] = []
    if city_tiers is not None:
        if len(city_tiers) == 0:
            clauses.append("1=0")
        else:
            clauses.append(f"s.city_tier IN ({', '.join(['?'] * len(city_tiers))})")
            params.extend(city_tiers)
    if rfm_segments is not None:
        if len(rfm_segments) == 0:
            clauses.append("1=0")
        else:
            clauses.append(f"s.rfm_segment IN ({', '.join(['?'] * len(rfm_segments))})")
            params.extend(rfm_segments)

    where_sql = " AND ".join(clauses)
    sql = f"""
        WITH filtered AS (
            SELECT *
            FROM rfm_user_segments AS s
            WHERE {where_sql}
        ),
        totals AS (
            SELECT
                COUNT(*) AS total_users,
                COALESCE(SUM(monetary_idr), 0) AS total_gmv_idr
            FROM filtered
        )
        SELECT
            f.rfm_segment,
            COUNT(*) AS user_count,
            COALESCE(ROUND(100.0 * COUNT(*) / NULLIF(t.total_users, 0), 2), 0.0) AS user_share_pct,
            COALESCE(SUM(f.monetary_idr), 0) AS total_gmv_idr,
            COALESCE(ROUND(100.0 * SUM(f.monetary_idr) / NULLIF(t.total_gmv_idr, 0), 2), 0.0) AS gmv_share_pct,
            ROUND(AVG(f.recency_days), 1) AS avg_recency_days,
            ROUND(AVG(f.frequency_orders), 2) AS avg_frequency_orders,
            CAST(ROUND(AVG(f.monetary_idr), 0) AS BIGINT) AS avg_monetary_idr,
            CASE f.rfm_segment
                WHEN 'Champions' THEN 'VIP tier perks, early access 11.11/12.12, zero blanket subsidy'
                WHEN 'Loyal' THEN 'Cross-category bundles & PayLater/E-Wallet loyalty points'
                WHEN 'At-Risk High-Value' THEN 'Targeted Rp 20k cashback win-back push within 7 days'
                WHEN 'Potential Loyalists' THEN 'Second-order free-shipping nudge to lock habit'
                ELSE 'Low-cost automated push / reactivation flash voucher only'
            END AS recommended_crm_action
        FROM filtered AS f
        CROSS JOIN totals AS t
        GROUP BY f.rfm_segment, t.total_users, t.total_gmv_idr
        ORDER BY total_gmv_idr DESC
    """
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute(sql, params).fetchdf()


def get_funnel_data(
    db_path: Path | str = DEFAULT_DB_PATH,
    start_month: Optional[date] = None,
    end_month: Optional[date] = None,
    city_tiers: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Return aggregated monotonic conversion funnel (View -> Cart -> Checkout -> Paid)."""
    path = ensure_warehouse(db_path)

    # If no date filter is applied, aggregate directly from precomputed SQL summary table
    if start_month is None and end_month is None:
        clauses: List[str] = ["1=1"]
        params: List[Any] = []
        if city_tiers is not None:
            if len(city_tiers) == 0:
                clauses.append("1=0")
            else:
                clauses.append(f"city_tier IN ({', '.join(['?'] * len(city_tiers))})")
                params.extend(city_tiers)
        where_sql = " AND ".join(clauses)
        sql = f"""
            WITH step_spine AS (
                SELECT 1 AS step_order, 'view' AS funnel_step, 'Product View' AS step_label
                UNION ALL SELECT 2, 'cart', 'Add to Cart'
                UNION ALL SELECT 3, 'checkout', 'Checkout Initiated'
                UNION ALL SELECT 4, 'paid', 'Order Paid'
            ),
            filtered AS (
                SELECT step_order, sessions
                FROM funnel_conversion_summary
                WHERE {where_sql}
            ),
            agg AS (
                SELECT
                    sp.step_order,
                    sp.funnel_step,
                    sp.step_label,
                    COALESCE(SUM(f.sessions), 0) AS sessions
                FROM step_spine AS sp
                LEFT JOIN filtered AS f
                    ON sp.step_order = f.step_order
                GROUP BY sp.step_order, sp.funnel_step, sp.step_label
            ),
            with_prev AS (
                SELECT
                    step_order,
                    funnel_step,
                    step_label,
                    sessions,
                    FIRST_VALUE(sessions) OVER (ORDER BY step_order) AS top_sessions,
                    LAG(sessions) OVER (ORDER BY step_order) AS prev_sessions
                FROM agg
            )
            SELECT
                step_order,
                funnel_step,
                step_label,
                sessions,
                COALESCE(prev_sessions, sessions) AS prev_step_sessions,
                COALESCE(CAST(sessions AS DOUBLE) / NULLIF(COALESCE(prev_sessions, sessions), 0), 0.0) AS step_conversion_rate,
                COALESCE(1.0 - (CAST(sessions AS DOUBLE) / NULLIF(COALESCE(prev_sessions, sessions), 0)), 0.0) AS step_dropoff_rate,
                COALESCE(CAST(sessions AS DOUBLE) / NULLIF(top_sessions, 0), 0.0) AS cumulative_conversion_rate
            FROM with_prev
            ORDER BY step_order
        """
        with duckdb.connect(str(path), read_only=True) as con:
            return con.execute(sql, params).fetchdf()

    clauses = ["1=1"]
    params = []
    if start_month is not None:
        clauses.append("event_month >= ?")
        params.append(start_month)
    if end_month is not None:
        clauses.append("event_month <= ?")
        params.append(end_month)
    if city_tiers is not None:
        if len(city_tiers) == 0:
            clauses.append("1=0")
        else:
            clauses.append(f"city_tier IN ({', '.join(['?'] * len(city_tiers))})")
            params.extend(city_tiers)

    where_sql = " AND ".join(clauses)
    sql = f"""
        WITH step_spine AS (
            SELECT 1 AS step_order, 'view' AS funnel_step, 'Product View' AS step_label
            UNION ALL SELECT 2, 'cart', 'Add to Cart'
            UNION ALL SELECT 3, 'checkout', 'Checkout Initiated'
            UNION ALL SELECT 4, 'paid', 'Order Paid'
        ),
        session_max AS (
            SELECT session_id, MAX(step_order) AS max_step
            FROM clean_funnel_events
            WHERE {where_sql}
            GROUP BY session_id
        ),
        agg AS (
            SELECT
                sp.step_order,
                sp.funnel_step,
                sp.step_label,
                COUNT(DISTINCT CASE WHEN sm.max_step >= sp.step_order THEN sm.session_id ELSE NULL END) AS sessions
            FROM step_spine AS sp
            LEFT JOIN session_max AS sm ON 1=1
            GROUP BY sp.step_order, sp.funnel_step, sp.step_label
        ),
        with_prev AS (
            SELECT
                step_order,
                funnel_step,
                step_label,
                sessions,
                FIRST_VALUE(sessions) OVER (ORDER BY step_order) AS top_sessions,
                LAG(sessions) OVER (ORDER BY step_order) AS prev_sessions
            FROM agg
        )
        SELECT
            step_order,
            funnel_step,
            step_label,
            sessions,
            COALESCE(prev_sessions, sessions) AS prev_step_sessions,
            COALESCE(CAST(sessions AS DOUBLE) / NULLIF(COALESCE(prev_sessions, sessions), 0), 0.0) AS step_conversion_rate,
            COALESCE(1.0 - (CAST(sessions AS DOUBLE) / NULLIF(COALESCE(prev_sessions, sessions), 0)), 0.0) AS step_dropoff_rate,
            COALESCE(CAST(sessions AS DOUBLE) / NULLIF(top_sessions, 0), 0.0) AS cumulative_conversion_rate
        FROM with_prev
        ORDER BY step_order
    """
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute(sql, params).fetchdf()


def get_ab_test_data(
    db_path: Path | str = DEFAULT_DB_PATH,
    city_tiers: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Return A/B experiment assignment & 30-day outcome records."""
    path = ensure_warehouse(db_path)
    clauses: List[str] = ["1=1"]
    params: List[Any] = []
    if city_tiers is not None:
        if len(city_tiers) == 0:
            clauses.append("1=0")
        else:
            clauses.append(f"city_tier IN ({', '.join(['?'] * len(city_tiers))})")
            params.extend(city_tiers)
    where_sql = " AND ".join(clauses)
    with duckdb.connect(str(path), read_only=True) as con:
        return con.execute(f"SELECT * FROM raw_ab_assignments WHERE {where_sql}", params).fetchdf()
