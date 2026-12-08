"""End-to-end BNPL credit risk warehouse, contract validation, and ML pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict

import duckdb
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.contracts import (
    validate_clean_applications,
    validate_clean_borrowers,
    validate_feature_mart,
)
from src.data_generator import SEED, generate_raw_bnpl_data
from src.economics import format_idr
from src.modeling import train_and_evaluate_models
from src.reporting import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_HTML_REPORT_PATH,
    generate_all_reports,
)

SQL_DIR = PROJECT_DIR / "sql"
DATA_DIR = PROJECT_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "bnpl_credit_risk.duckdb"
DEFAULT_ARTIFACTS_PATH = DATA_DIR / "model_artifacts.joblib"
DEFAULT_SUMMARY_PATH = DATA_DIR / "evaluation_summary.json"

SQL_FILES = (
    "01_staging_cleaning.sql",
    "02_intermediate_features.sql",
    "03_marts_credit_scoring.sql",
)


def _execute_sql_file(con: duckdb.DuckDBPyConnection, sql_path: Path) -> None:
    sql_text = sql_path.read_text(encoding="utf-8")
    con.execute(sql_text)


def run_full_pipeline(
    db_path: Path = DEFAULT_DB_PATH,
    artifacts_path: Path = DEFAULT_ARTIFACTS_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    html_path: Path = DEFAULT_HTML_REPORT_PATH,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Generate deterministic BNPL data, execute layered SQL, validate contracts, and train calibrated models."""
    db_path = Path(db_path)
    artifacts_path = Path(artifacts_path)
    summary_path = Path(summary_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    raw_borrowers, raw_applications = generate_raw_bnpl_data(seed=seed)

    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        con.register("raw_borrowers_df", raw_borrowers)
        con.register("raw_applications_df", raw_applications)
        con.execute("CREATE OR REPLACE TABLE raw_borrowers AS SELECT * FROM raw_borrowers_df")
        con.execute("CREATE OR REPLACE TABLE raw_applications AS SELECT * FROM raw_applications_df")
        con.unregister("raw_borrowers_df")
        con.unregister("raw_applications_df")

        for filename in SQL_FILES:
            _execute_sql_file(con, SQL_DIR / filename)

        stg_borrowers_df = con.execute("SELECT * FROM stg_borrowers").fetchdf()
        stg_applications_df = con.execute("SELECT * FROM stg_applications").fetchdf()
        mart_df = con.execute("SELECT * FROM mart_credit_applications").fetchdf()
        audit_df = con.execute("SELECT * FROM data_quality_audit").fetchdf()
        vintage_df = con.execute(
            """
            SELECT
                origination_month,
                split_cohort,
                COUNT(*) AS applications,
                SUM(principal_idr) AS total_principal_idr,
                AVG(CAST(default_90dpd AS DOUBLE)) AS default_rate
            FROM mart_credit_applications
            GROUP BY origination_month, split_cohort
            ORDER BY origination_month ASC
            """
        ).fetchdf()
    finally:
        con.close()

    # Enforce Pydantic / Pandera contracts at staging and feature-mart boundaries
    validate_clean_borrowers(stg_borrowers_df)
    validate_clean_applications(stg_applications_df)
    validate_feature_mart(mart_df)

    # Train models, calibrate probabilities, run slice audit & Rupiah optimization
    artifacts = train_and_evaluate_models(mart_df, artifacts_path=artifacts_path, seed=seed)

    audit_record = {k: (int(v) if isinstance(v, (int,)) or "count" in k or "rows" in k or "removed" in k or "retained" in k else float(v)) for k, v in audit_df.iloc[0].to_dict().items()}

    summary: Dict[str, Any] = {
        "portfolio_overview": {
            "unique_borrowers": int(stg_borrowers_df["borrower_id"].nunique()),
            "clean_applications": int(len(mart_df)),
            "avg_principal_idr": float(mart_df["principal_idr"].mean()),
            "total_principal_idr": float(mart_df["principal_idr"].sum()),
            "overall_default_rate": float(mart_df["default_90dpd"].mean()),
            "repeat_application_share": float((mart_df["new_vs_repeat_borrower"] == "Repeat Borrower").mean()),
        },
        "data_quality_audit": audit_record,
        "split_stats": artifacts["split_stats"],
        "calibration_method": artifacts["calibration_method"],
        "model_metrics": artifacts["model_metrics"],
        "optimal_economics": artifacts["optimal_economics"],
        "slice_audit": artifacts["slice_audit_df"].to_dict(orient="records"),
        "global_shap_top10": artifacts["global_shap_df"].head(10).to_dict(orient="records"),
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    report_outputs = generate_all_reports(
        artifacts=artifacts,
        summary=summary,
        vintage_df=vintage_df,
        audit_df=audit_df,
        html_path=html_path,
        assets_dir=assets_dir,
    )
    summary["report_outputs"] = {k: str(v) for k, v in report_outputs.items()}
    return summary


def main() -> None:
    summary = run_full_pipeline()
    ov = summary["portfolio_overview"]
    audit = summary["data_quality_audit"]
    econ = summary["optimal_economics"]
    opt = econ["optimal_row"]
    naive = econ["naive_50_row"]

    print("=== BNPL Credit Risk Engine Pipeline Complete ===")
    print(
        f"Raw rows: {audit['raw_application_rows']:,} -> Clean apps: {ov['clean_applications']:,} "
        f"({audit['clean_retention_pct']}% retained), Borrowers: {ov['unique_borrowers']:,}"
    )
    print(
        f"Mean Principal: {format_idr(ov['avg_principal_idr'])} | "
        f"Overall 90+ DPD Rate: {ov['overall_default_rate'] * 100:.2f}%"
    )
    print("\n--- OOT Test Model Comparison ---")
    for name, m in summary["model_metrics"].items():
        oot = m["oot_test"]
        print(
            f"{name:36s} | ROC-AUC={oot['roc_auc']:.4f} | PR-AUC={oot['pr_auc']:.4f} "
            f"| Brier={oot['brier_score']:.4f} | ECE={oot['ece']:.4f} | NLL={oot['nll']:.4f}"
        )
    print("\n--- Rupiah Profit Optimization (OOT Test) ---")
    print(
        f"Optimal t*={econ['optimal_threshold']:.2f}: Approval={opt['approval_rate'] * 100:.1f}%, "
        f"NPL={opt['approved_npl_rate'] * 100:.2f}%, Profit={format_idr(opt['expected_net_profit_idr'])}"
    )
    print(
        f"Naive t=0.50: Approval={naive['approval_rate'] * 100:.1f}%, "
        f"NPL={naive['approved_npl_rate'] * 100:.2f}%, Profit={format_idr(naive['expected_net_profit_idr'])}"
    )
    print(f"Incremental Gain vs Naive 0.50: {format_idr(econ['incremental_profit_vs_naive_idr'])}")
    if "report_outputs" in summary:
        print(f"HTML Validation Report : {summary['report_outputs']['html_report']}")
        print(f"Static PNG Assets Dir  : {Path(summary['report_outputs']['profit_npl_curve']).parent}")


if __name__ == "__main__":
    main()
