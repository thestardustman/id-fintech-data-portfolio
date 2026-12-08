"""CLI underwriting scorer for single Indonesian BNPL applicants and batch files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence

import joblib
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.contracts import (
    CITY_TIERS,
    EMPLOYMENT_TYPES,
    INCOME_BRACKETS,
    LOAN_PURPOSES,
)
from src.economics import (
    DEFAULT_LGD,
    DEFAULT_NET_YIELD,
    classify_applicant,
    expected_loan_pnl_idr,
    format_idr,
)
from src.modeling import (
    ALL_MODEL_FEATURES,
    aggregate_shap_by_feature,
    generate_ojk_reason_codes,
    score_single_applicant,
)
from src.pipeline import DEFAULT_ARTIFACTS_PATH, DEFAULT_SUMMARY_PATH
from src.reporting import SAMPLE_APPLICANTS, build_applicant_feature_dict


def _load_artifacts_and_summary(
    artifacts_path: Path = DEFAULT_ARTIFACTS_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    if not artifacts_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            f"Missing trained model artifacts at {artifacts_path} or {summary_path}. "
            "Run `python -m src.pipeline` first."
        )
    artifacts = joblib.load(artifacts_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return artifacts, summary


def score_cli_payload(
    raw_applicant: Dict[str, Any],
    artifacts: Dict[str, Any],
    cutoff: float,
    net_yield: float = DEFAULT_NET_YIELD,
    lgd: float = DEFAULT_LGD,
) -> Dict[str, Any]:
    """Score a single applicant dictionary and return PD, verdict, IDR P&L, and OJK SHAP reasons."""
    features = build_applicant_feature_dict(raw_applicant)
    pd_score, reasons = score_single_applicant(features, artifacts)
    verdict, margin = classify_applicant(pd_score, cutoff)
    pnl_idr = expected_loan_pnl_idr(pd_score, features["principal_idr"], net_yield=net_yield, lgd=lgd)
    return {
        "calibrated_pd": float(pd_score),
        "verdict": verdict,
        "policy_cutoff": float(cutoff),
        "margin_to_cutoff": float(margin),
        "expected_pnl_idr": float(pnl_idr),
        "principal_idr": float(features["principal_idr"]),
        "applicant_features": features,
        "ojk_reason_codes": reasons,
    }


def _enrich_batch_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Compute missing derived underwriting columns on batch input DataFrames."""
    enriched_rows = [build_applicant_feature_dict(row) for row in df.to_dict(orient="records")]
    return pd.DataFrame(enriched_rows)[ALL_MODEL_FEATURES]


def score_batch_file(
    input_path: Path,
    output_path: Path,
    artifacts_path: Path = DEFAULT_ARTIFACTS_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    cutoff: float | None = None,
    net_yield: float = DEFAULT_NET_YIELD,
    lgd: float = DEFAULT_LGD,
    top_reasons: int = 3,
) -> Dict[str, Any]:
    """Score a CSV or Parquet application batch and write underwriting outputs."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    in_suffix = input_path.suffix.lower()
    if in_suffix == ".csv":
        raw_df = pd.read_csv(input_path)
    elif in_suffix in {".parquet", ".pq"}:
        raw_df = pd.read_parquet(input_path)
    else:
        raise ValueError(f"Unsupported input format '{input_path.suffix}'. Use .csv or .parquet.")

    artifacts, summary = _load_artifacts_and_summary(artifacts_path, summary_path)
    active_cutoff = float(cutoff) if cutoff is not None else float(summary["optimal_economics"]["optimal_threshold"])

    feature_df = _enrich_batch_dataframe(raw_df)
    probs = np.clip(artifacts["calibrated_model"].predict_proba(feature_df)[:, 1], 0.0, 1.0)

    xgb_pipe = artifacts["xgb_pipeline"]
    X_trans = xgb_pipe.named_steps["prep"].transform(feature_df)
    shap_matrix = artifacts["shap_explainer"].shap_values(X_trans)
    if isinstance(shap_matrix, list):
        shap_matrix = shap_matrix[1]

    transformed_to_raw = artifacts["transformed_to_raw"]
    verdicts: List[str] = []
    pnls: List[float] = []
    top_drivers: List[str] = []
    reason_summaries: List[str] = []

    records = feature_df.to_dict(orient="records")
    for idx, (rec, pd_val) in enumerate(zip(records, probs)):
        verdict, _ = classify_applicant(float(pd_val), active_cutoff)
        pnl = expected_loan_pnl_idr(float(pd_val), float(rec["principal_idr"]), net_yield=net_yield, lgd=lgd)
        agg_shap = aggregate_shap_by_feature(shap_matrix[idx], transformed_to_raw)
        reasons = generate_ojk_reason_codes(rec, agg_shap, top_k=max(1, int(top_reasons)))

        verdicts.append(verdict)
        pnls.append(round(pnl, 2))
        top_drivers.append(reasons[0]["reason_text"])
        reason_summaries.append(" | ".join(f"{r['reason_text']} ({r['shap_log_odds']:+.2f})" for r in reasons))

    out_df = raw_df.copy()
    out_df["calibrated_pd"] = np.round(probs, 6)
    out_df["verdict"] = verdicts
    out_df["expected_pnl_idr"] = pnls
    out_df["top_risk_driver"] = top_drivers
    out_df["top_reason_codes"] = reason_summaries

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_suffix = output_path.suffix.lower()
    if out_suffix == ".csv":
        out_df.to_csv(output_path, index=False)
    elif out_suffix in {".parquet", ".pq"}:
        out_df.to_parquet(output_path, index=False)
    else:
        raise ValueError(f"Unsupported output format '{output_path.suffix}'. Use .csv or .parquet.")

    return {
        "rows_scored": int(len(out_df)),
        "cutoff": active_cutoff,
        "approve_count": int(sum(1 for v in verdicts if v == "APPROVE")),
        "manual_review_count": int(sum(1 for v in verdicts if v == "MANUAL REVIEW")),
        "reject_count": int(sum(1 for v in verdicts if v == "REJECT")),
        "total_expected_pnl_idr": float(sum(pnls)),
        "output_path": str(output_path),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Indonesian BNPL Credit Risk Underwriting CLI Scorer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Single applicant scorer
    p_score = sub.add_parser("score", help="Score a single BNPL applicant")
    p_score.add_argument("--preset", choices=tuple(SAMPLE_APPLICANTS.keys()), default="prime")
    p_score.add_argument("--city-tier", choices=CITY_TIERS, default=None)
    p_score.add_argument("--income-bracket", choices=INCOME_BRACKETS, default=None)
    p_score.add_argument("--monthly-income-idr", type=float, default=None)
    p_score.add_argument("--employment-type", choices=EMPLOYMENT_TYPES, default=None)
    p_score.add_argument("--loan-purpose", choices=LOAN_PURPOSES, default=None)
    p_score.add_argument("--principal-idr", type=float, default=None)
    p_score.add_argument("--tenor-months", type=int, choices=[3, 6, 9, 12], default=None)
    p_score.add_argument("--dti-ratio", type=float, default=None)
    p_score.add_argument("--bnpl-utilization", type=float, default=None)
    p_score.add_argument("--slik-kol-status", type=int, choices=[1, 2, 3, 4, 5], default=None)
    p_score.add_argument("--active-fintech-loans", type=int, default=None)
    p_score.add_argument("--bureau-inquiries-90d", type=int, default=None)
    p_score.add_argument("--payday-alignment", type=float, default=None)
    p_score.add_argument("--prior-loan-count", type=int, default=None)
    p_score.add_argument("--prior-matured-loan-count", type=int, default=None)
    p_score.add_argument("--prior-default-count", type=int, default=None)
    p_score.add_argument("--ecommerce-tenure-months", type=int, default=None)
    p_score.add_argument("--monthly-gmv-idr", type=float, default=None)
    p_score.add_argument("--age-years", type=int, default=None)
    p_score.add_argument("--cutoff", type=float, default=None)
    p_score.add_argument("--net-yield", type=float, default=DEFAULT_NET_YIELD)
    p_score.add_argument("--lgd", type=float, default=DEFAULT_LGD)
    p_score.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS_PATH)
    p_score.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    p_score.add_argument("--json", action="store_true", help="Output JSON instead of text report")

    # Batch scorer
    p_batch = sub.add_parser("batch", help="Score a CSV or Parquet batch of applications")
    p_batch.add_argument("--input", type=Path, required=True, help="Input .csv or .parquet path")
    p_batch.add_argument("--output", type=Path, required=True, help="Output .csv or .parquet path")
    p_batch.add_argument("--cutoff", type=float, default=None)
    p_batch.add_argument("--net-yield", type=float, default=DEFAULT_NET_YIELD)
    p_batch.add_argument("--lgd", type=float, default=DEFAULT_LGD)
    p_batch.add_argument("--top-reasons", type=int, default=3)
    p_batch.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS_PATH)
    p_batch.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    p_batch.add_argument("--json", action="store_true", help="Output summary as JSON")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "score":
        artifacts, summary = _load_artifacts_and_summary(args.artifacts, args.summary)
        cutoff = float(args.cutoff) if args.cutoff is not None else float(summary["optimal_economics"]["optimal_threshold"])

        payload = dict(SAMPLE_APPLICANTS[args.preset])
        overrides = {
            "city_tier": args.city_tier,
            "income_bracket": args.income_bracket,
            "monthly_income_idr": args.monthly_income_idr,
            "employment_type": args.employment_type,
            "loan_purpose": args.loan_purpose,
            "principal_idr": args.principal_idr,
            "tenor_months": args.tenor_months,
            "dti_ratio": args.dti_ratio,
            "bnpl_utilization": args.bnpl_utilization,
            "slik_kol_status": args.slik_kol_status,
            "active_fintech_loans": args.active_fintech_loans,
            "bureau_inquiries_90d": args.bureau_inquiries_90d,
            "payday_repayment_alignment": args.payday_alignment,
            "prior_loan_count": args.prior_loan_count,
            "prior_matured_loan_count": args.prior_matured_loan_count,
            "prior_default_count": args.prior_default_count,
            "ecommerce_tenure_months": args.ecommerce_tenure_months,
            "monthly_gmv_idr": args.monthly_gmv_idr,
            "age_years": args.age_years,
        }
        for key, val in overrides.items():
            if val is not None:
                payload[key] = val

        result = score_cli_payload(payload, artifacts, cutoff=cutoff, net_yield=args.net_yield, lgd=args.lgd)
        if args.json:
            print(json.dumps(result, indent=2))
            return 0

        print("=== BNPL Underwriting Decision ===")
        print(f"Preset / Profile : {payload.get('title', 'Custom Applicant')}")
        print(f"Principal        : {format_idr(result['principal_idr'])}")
        print(f"Calibrated PD    : {result['calibrated_pd'] * 100:.2f}% (Policy Cutoff: {result['policy_cutoff'] * 100:.1f}%)")
        print(f"Verdict          : {result['verdict']} (Margin: {result['margin_to_cutoff'] * 100:+.2f} pp)")
        print(f"Expected Loan P&L: {format_idr(result['expected_pnl_idr'])}")
        print("\nTop OJK SHAP Reason Codes:")
        for r in result["ojk_reason_codes"]:
            tag = "[+]" if r["shap_log_odds"] > 0 else "[-]"
            print(f"  {tag} {r['shap_log_odds']:+.3f} | {r['reason_text']}")
        return 0

    if args.command == "batch":
        stats = score_batch_file(
            input_path=args.input,
            output_path=args.output,
            artifacts_path=args.artifacts,
            summary_path=args.summary,
            cutoff=args.cutoff,
            net_yield=args.net_yield,
            lgd=args.lgd,
            top_reasons=args.top_reasons,
        )
        if args.json:
            print(json.dumps(stats, indent=2))
            return 0

        print("=== Batch Underwriting Complete ===")
        print(f"Rows Scored      : {stats['rows_scored']:,} (Cutoff PD < {stats['cutoff']:.2f})")
        print(
            f"Verdicts         : APPROVE={stats['approve_count']:,} | "
            f"MANUAL REVIEW={stats['manual_review_count']:,} | REJECT={stats['reject_count']:,}"
        )
        print(f"Expected Net P&L : {format_idr(stats['total_expected_pnl_idr'])}")
        print(f"Output File      : {stats['output_path']}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
