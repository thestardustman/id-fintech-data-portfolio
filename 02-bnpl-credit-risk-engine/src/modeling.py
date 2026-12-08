"""Zero-leakage credit risk modeling, calibration, subgroup audit, and OJK SHAP explainability."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.economics import (
    DEFAULT_LGD,
    DEFAULT_MAX_NPL_CAP,
    DEFAULT_NET_YIELD,
    find_optimal_threshold,
    sweep_profit_curve,
)

NUMERIC_FEATURES: List[str] = [
    "principal_idr",
    "tenor_months",
    "monthly_income_idr",
    "age_years",
    "ecommerce_tenure_months",
    "monthly_gmv_idr",
    "slik_kol_status",
    "active_fintech_loans",
    "bureau_inquiries_90d",
    "dti_ratio",
    "bnpl_utilization",
    "payday_repayment_alignment",
    "prior_loan_count",
    "prior_matured_loan_count",
    "prior_default_count",
    "prior_default_rate",
    "prior_avg_principal_idr",
    "days_since_last_application",
    "prior_max_dpd",
    "is_payday_window",
    "installment_to_income_ratio",
    "principal_to_gmv_ratio",
]

CATEGORICAL_FEATURES: List[str] = [
    "city_tier",
    "income_bracket",
    "employment_type",
    "loan_purpose",
    "new_vs_repeat_borrower",
]

ALL_MODEL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "principal_idr": "Loan Principal (IDR)",
    "tenor_months": "Loan Tenor (Months)",
    "monthly_income_idr": "Monthly Income (IDR)",
    "age_years": "Applicant Age",
    "ecommerce_tenure_months": "E-Commerce Tenure (Months)",
    "monthly_gmv_idr": "Monthly Marketplace GMV (IDR)",
    "slik_kol_status": "SLIK Collectibility (Kol 1-5)",
    "active_fintech_loans": "Active Fintech Loans Count",
    "bureau_inquiries_90d": "90-Day Credit Inquiries",
    "dti_ratio": "Debt-to-Income (DTI) Ratio",
    "bnpl_utilization": "BNPL Limit Utilization",
    "payday_repayment_alignment": "Payday Repayment Alignment",
    "prior_loan_count": "Prior Platform Loans",
    "prior_matured_loan_count": "Prior Matured Loans",
    "prior_default_count": "Prior 90+ DPD Defaults",
    "prior_default_rate": "Prior Default Rate",
    "prior_avg_principal_idr": "Prior Average Principal (IDR)",
    "days_since_last_application": "Days Since Last Application",
    "prior_max_dpd": "Prior Max DPD",
    "is_payday_window": "Payday Window Application",
    "installment_to_income_ratio": "Installment-to-Income Ratio",
    "principal_to_gmv_ratio": "Principal-to-GMV Ratio",
    "city_tier": "Indonesian City Tier",
    "income_bracket": "UMR Income Bracket",
    "employment_type": "Employment Type",
    "loan_purpose": "Loan Purpose",
    "new_vs_repeat_borrower": "Borrower History Segment",
}


def compute_ece(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> Tuple[float, pd.DataFrame]:
    """Compute Expected Calibration Error (ECE) and reliability curve coordinates."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n = len(y_arr)
    if n == 0:
        return 0.0, pd.DataFrame()

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows: List[Dict[str, Any]] = []

    for idx in range(n_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (p_arr >= low) & (p_arr <= high)
        else:
            mask = (p_arr >= low) & (p_arr < high)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_pred = float(np.mean(p_arr[mask]))
            obs_rate = float(np.mean(y_arr[mask]))
            ece += (cnt / n) * abs(obs_rate - mean_pred)
            rows.append(
                {
                    "bin_index": idx,
                    "bin_lower": low,
                    "bin_upper": high,
                    "mean_pred_pd": mean_pred,
                    "observed_default_rate": obs_rate,
                    "count": cnt,
                }
            )
    return float(np.clip(ece, 0.0, 1.0)), pd.DataFrame(rows)


def evaluate_predictions(y_true: np.ndarray | pd.Series, y_prob: np.ndarray | pd.Series) -> Dict[str, float]:
    """Compute discrimination (ROC-AUC, PR-AUC) and calibration (Brier, ECE, NLL) metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    ece, _ = compute_ece(y_arr, p_arr, n_bins=10)
    return {
        "roc_auc": float(roc_auc_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else 0.5,
        "pr_auc": float(average_precision_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else float(np.mean(y_arr)),
        "brier_score": float(brier_score_loss(y_arr, p_arr)),
        "ece": float(ece),
        "nll": float(log_loss(y_arr, p_arr, labels=[0, 1])),
        "mean_pred_pd": float(np.mean(p_arr)),
        "observed_default_rate": float(np.mean(y_arr)),
    }


def _build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    if scale_numeric:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _map_transformed_to_raw_features(transformed_names: List[str]) -> List[str]:
    """Map OneHotEncoder output names back to original business feature names."""
    mapped: List[str] = []
    for col in transformed_names:
        if col in NUMERIC_FEATURES:
            mapped.append(col)
            continue
        matched = col
        for cat in CATEGORICAL_FEATURES:
            prefix = f"{cat}_"
            if col.startswith(prefix):
                matched = cat
                break
        mapped.append(matched)
    return mapped


def aggregate_shap_by_feature(
    shap_row: np.ndarray,
    transformed_to_raw: List[str],
) -> Dict[str, float]:
    """Sum one-hot SHAP contributions back into original underwriting features."""
    agg: Dict[str, float] = {f: 0.0 for f in ALL_MODEL_FEATURES}
    for val, raw_name in zip(shap_row, transformed_to_raw):
        agg[raw_name] = agg.get(raw_name, 0.0) + float(val)
    return agg


def _format_feature_value(feat: str, val: Any) -> str:
    if feat in {"principal_idr", "monthly_income_idr", "monthly_gmv_idr", "prior_avg_principal_idr"}:
        return f"Rp {float(val):,.0f}".replace(",", ".")
    if feat in {"dti_ratio", "bnpl_utilization", "payday_repayment_alignment", "prior_default_rate", "installment_to_income_ratio"}:
        return f"{float(val) * 100:.1f}%"
    if feat == "principal_to_gmv_ratio":
        return f"{float(val):.2f}x"
    if feat == "slik_kol_status":
        return f"Kol-{int(val)}"
    if feat == "is_payday_window":
        return "Yes (25th-3rd)" if int(val) == 1 else "No"
    if feat == "tenor_months":
        return f"{int(val)} mo"
    return str(val)


def generate_ojk_reason_codes(
    applicant_row: Dict[str, Any],
    shap_by_feature: Dict[str, float],
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """Translate top SHAP log-odds contributions into plain-English OJK reason codes."""
    sorted_feats = sorted(
        shap_by_feature.items(),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:top_k]

    reasons: List[Dict[str, Any]] = []
    for feat, contrib in sorted_feats:
        label = FEATURE_DISPLAY_NAMES.get(feat, feat)
        val_str = _format_feature_value(feat, applicant_row.get(feat, ""))
        direction = "Risk-Increasing" if contrib > 0 else "Risk-Mitigating"
        verb = "raises default risk" if contrib > 0 else "lowers default risk"
        reasons.append(
            {
                "feature": feat,
                "label": label,
                "value_display": val_str,
                "shap_log_odds": float(contrib),
                "direction": direction,
                "reason_text": f"{label} ({val_str}) {verb}",
            }
        )
    return reasons


def compute_slice_audit(
    oot_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    optimal_threshold: float,
) -> pd.DataFrame:
    """Audit discrimination, calibration, approval rate, and NPL across key Indonesian slices."""
    slice_dims = ["city_tier", "income_bracket", "new_vs_repeat_borrower"]
    rows: List[Dict[str, Any]] = []

    for dim in slice_dims:
        for val in oot_df[dim].dropna().unique():
            mask = (oot_df[dim] == val).to_numpy()
            y_s = y_true[mask]
            p_s = y_prob[mask]
            metrics = evaluate_predictions(y_s, p_s)
            approved = p_s < optimal_threshold
            app_rate = float(np.mean(approved))
            app_npl = float(np.mean(y_s[approved])) if np.any(approved) else 0.0
            rows.append(
                {
                    "slice_dimension": dim,
                    "slice_value": str(val),
                    "count": int(np.sum(mask)),
                    "roc_auc": metrics["roc_auc"],
                    "pr_auc": metrics["pr_auc"],
                    "brier_score": metrics["brier_score"],
                    "ece": metrics["ece"],
                    "approval_rate": app_rate,
                    "approved_npl_rate": app_npl,
                    "mean_pred_pd": metrics["mean_pred_pd"],
                    "actual_default_rate": metrics["observed_default_rate"],
                    "calibration_gap_pp": (metrics["mean_pred_pd"] - metrics["observed_default_rate"]) * 100.0,
                }
            )
    return pd.DataFrame(rows)


def train_and_evaluate_models(
    mart_df: pd.DataFrame,
    artifacts_path: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train Logistic Regression + XGBoost + Calibrated XGBoost with strict temporal+entity hygiene."""
    train_df = mart_df[mart_df["split_cohort"] == "TRAIN_CV"].reset_index(drop=True)
    oot_df = mart_df[mart_df["split_cohort"] == "OOT_TEST"].reset_index(drop=True)

    X_train = train_df[ALL_MODEL_FEATURES].copy()
    y_train = train_df["default_90dpd"].to_numpy(dtype=int)
    groups_train = train_df["borrower_id"].to_numpy()

    X_oot = oot_df[ALL_MODEL_FEATURES].copy()
    y_oot = oot_df["default_90dpd"].to_numpy(dtype=int)
    principals_oot = oot_df["principal_idr"].to_numpy(dtype=float)

    # Check unseen New Borrowers in OOT vs TRAIN_CV
    train_borrowers = set(train_df["borrower_id"].unique())
    oot_new_df = oot_df[oot_df["new_vs_repeat_borrower"] == "New Borrower"]
    unseen_new_count = int((~oot_new_df["borrower_id"].isin(train_borrowers)).sum())

    # Entity-aware StratifiedGroupKFold inside TRAIN_CV
    sgkf = StratifiedGroupKFold(n_splits=5)
    cv_splits = list(sgkf.split(X_train, y_train, groups=groups_train))

    # 1. Logistic Regression Scorecard Baseline
    lr_pipeline = Pipeline(
        [
            ("prep", _build_preprocessor(scale_numeric=True)),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=seed)),
        ]
    )
    lr_pipeline.fit(X_train, y_train)
    lr_train_prob = lr_pipeline.predict_proba(X_train)[:, 1]
    lr_oot_prob = lr_pipeline.predict_proba(X_oot)[:, 1]

    # 2. Uncalibrated XGBoost Classifier
    base_rate = float(np.mean(y_train))
    xgb_params = dict(
        n_estimators=320,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.82,
        colsample_bytree=0.85,
        min_child_weight=10,
        reg_lambda=2.0,
        eval_metric="logloss",
        base_score=base_rate,
        random_state=seed,
        n_jobs=1,
    )
    xgb_pipeline = Pipeline(
        [
            ("prep", _build_preprocessor(scale_numeric=False)),
            ("clf", XGBClassifier(**xgb_params)),
        ]
    )
    xgb_pipeline.fit(X_train, y_train)
    xgb_train_prob = xgb_pipeline.predict_proba(X_train)[:, 1]
    xgb_oot_prob = xgb_pipeline.predict_proba(X_oot)[:, 1]

    # 3. Select calibration method strictly inside TRAIN_CV (internal temporal holdout: Months 1-12 -> 13-15)
    #    leaving OOT_TEST completely untouched during model/calibrator selection.
    internal_val_mask = pd.to_datetime(train_df["application_date"]) >= pd.Timestamp("2025-07-01")
    X_tr_int = X_train.loc[~internal_val_mask].reset_index(drop=True)
    y_tr_int = y_train[~internal_val_mask.to_numpy()]
    grp_tr_int = groups_train[~internal_val_mask.to_numpy()]
    X_va_int = X_train.loc[internal_val_mask].reset_index(drop=True)
    y_va_int = y_train[internal_val_mask.to_numpy()]

    int_splits = list(StratifiedGroupKFold(n_splits=4).split(X_tr_int, y_tr_int, groups=grp_tr_int))
    xgb_base_for_cal = Pipeline(
        [
            ("prep", _build_preprocessor(scale_numeric=False)),
            ("clf", XGBClassifier(**xgb_params)),
        ]
    )

    sel_scores: Dict[str, float] = {}
    for method in ("isotonic", "sigmoid"):
        cal_tmp = CalibratedClassifierCV(estimator=xgb_base_for_cal, method=method, cv=int_splits)
        cal_tmp.fit(X_tr_int, y_tr_int)
        va_prob = cal_tmp.predict_proba(X_va_int)[:, 1]
        va_ece, _ = compute_ece(y_va_int, va_prob)
        va_brier = float(brier_score_loss(y_va_int, va_prob))
        sel_scores[method] = va_ece + va_brier

    best_cal_method = "isotonic" if sel_scores["isotonic"] <= sel_scores["sigmoid"] else "sigmoid"

    # Fit winning post-hoc calibrator on full TRAIN_CV strictly inside entity-grouped CV folds
    best_cal_model = CalibratedClassifierCV(
        estimator=xgb_base_for_cal,
        method=best_cal_method,
        cv=cv_splits,
    )
    best_cal_model.fit(X_train, y_train)
    cal_train_prob = best_cal_model.predict_proba(X_train)[:, 1]
    cal_oot_prob = best_cal_model.predict_proba(X_oot)[:, 1]

    # Evaluation tables
    model_metrics = {
        "Logistic Regression (Scorecard)": {
            "train": evaluate_predictions(y_train, lr_train_prob),
            "oot_test": evaluate_predictions(y_oot, lr_oot_prob),
        },
        "XGBoost (Uncalibrated)": {
            "train": evaluate_predictions(y_train, xgb_train_prob),
            "oot_test": evaluate_predictions(y_oot, xgb_oot_prob),
        },
        f"XGBoost (Calibrated - {best_cal_method.title()})": {
            "train": evaluate_predictions(y_train, cal_train_prob),
            "oot_test": evaluate_predictions(y_oot, cal_oot_prob),
        },
    }

    # Reliability curves on OOT Test
    _, rel_lr = compute_ece(y_oot, lr_oot_prob, n_bins=10)
    _, rel_xgb_raw = compute_ece(y_oot, xgb_oot_prob, n_bins=10)
    _, rel_xgb_cal = compute_ece(y_oot, cal_oot_prob, n_bins=10)

    # ROC and PR curve coordinates (subsampled cleanly for lightweight storage)
    def _curve_points(probs: np.ndarray) -> Dict[str, List[float]]:
        fpr, tpr, _ = roc_curve(y_oot, probs)
        prec, rec, _ = precision_recall_curve(y_oot, probs)
        idx_roc = np.linspace(0, len(fpr) - 1, min(150, len(fpr)), dtype=int)
        idx_pr = np.linspace(0, len(prec) - 1, min(150, len(prec)), dtype=int)
        return {
            "fpr": fpr[idx_roc].tolist(),
            "tpr": tpr[idx_roc].tolist(),
            "recall": rec[idx_pr].tolist(),
            "precision": prec[idx_pr].tolist(),
        }

    curves = {
        "Logistic Regression": _curve_points(lr_oot_prob),
        "XGBoost (Uncalibrated)": _curve_points(xgb_oot_prob),
        "XGBoost (Calibrated)": _curve_points(cal_oot_prob),
    }

    # Rupiah profit optimization on OOT Test using calibrated PD
    profit_curve_df = sweep_profit_curve(
        y_oot,
        cal_oot_prob,
        principals_oot,
        net_yield=DEFAULT_NET_YIELD,
        lgd=DEFAULT_LGD,
    )
    opt_summary = find_optimal_threshold(
        profit_curve_df,
        max_npl_cap=DEFAULT_MAX_NPL_CAP,
        net_yield=DEFAULT_NET_YIELD,
        lgd=DEFAULT_LGD,
    )
    optimal_t = opt_summary["optimal_threshold"]

    # Subgroup slice audit on OOT Test
    slice_audit_df = compute_slice_audit(oot_df, y_oot, cal_oot_prob, optimal_threshold=optimal_t)

    # SHAP TreeExplainer on fitted XGBoost booster + aggregated feature importance
    prep_fitted = xgb_pipeline.named_steps["prep"]
    xgb_booster = xgb_pipeline.named_steps["clf"]
    transformed_names = list(prep_fitted.get_feature_names_out())
    transformed_to_raw = _map_transformed_to_raw_features(transformed_names)

    explainer = shap.TreeExplainer(xgb_booster)
    shap_sample_df = X_oot.sample(n=min(1500, len(X_oot)), random_state=seed)
    X_shap_trans = prep_fitted.transform(shap_sample_df)
    shap_vals = explainer.shap_values(X_shap_trans)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    # Aggregate global mean |SHAP| per raw feature
    global_agg_rows = []
    for raw_feat in ALL_MODEL_FEATURES:
        col_indices = [i for i, r in enumerate(transformed_to_raw) if r == raw_feat]
        raw_shap_col = np.sum(shap_vals[:, col_indices], axis=1)
        global_agg_rows.append(
            {
                "feature": raw_feat,
                "label": FEATURE_DISPLAY_NAMES.get(raw_feat, raw_feat),
                "mean_abs_shap": float(np.mean(np.abs(raw_shap_col))),
            }
        )
    global_shap_df = pd.DataFrame(global_agg_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # OOT prediction frame for interactive dashboard simulations
    oot_scored_df = oot_df[
        [
            "application_id",
            "borrower_id",
            "origination_month",
            "city_tier",
            "income_bracket",
            "employment_type",
            "new_vs_repeat_borrower",
            "principal_idr",
            "default_90dpd",
        ]
    ].copy()
    oot_scored_df["pd_lr"] = lr_oot_prob
    oot_scored_df["pd_xgb_uncal"] = xgb_oot_prob
    oot_scored_df["pd_xgb_cal"] = cal_oot_prob

    artifacts = {
        "lr_pipeline": lr_pipeline,
        "xgb_pipeline": xgb_pipeline,
        "calibrated_model": best_cal_model,
        "calibration_method": best_cal_method,
        "shap_explainer": explainer,
        "transformed_to_raw": transformed_to_raw,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": ALL_MODEL_FEATURES,
        "model_metrics": model_metrics,
        "reliability_curves": {
            "Logistic Regression": rel_lr,
            "XGBoost (Uncalibrated)": rel_xgb_raw,
            "XGBoost (Calibrated)": rel_xgb_cal,
        },
        "discrimination_curves": curves,
        "oot_scored_df": oot_scored_df,
        "profit_curve_df": profit_curve_df,
        "optimal_economics": opt_summary,
        "slice_audit_df": slice_audit_df,
        "global_shap_df": global_shap_df,
        "split_stats": {
            "train_cv_rows": int(len(train_df)),
            "oot_test_rows": int(len(oot_df)),
            "train_cv_default_rate": float(np.mean(y_train)),
            "oot_test_default_rate": float(np.mean(y_oot)),
            "oot_new_borrowers": int(len(oot_new_df)),
            "oot_unseen_new_borrowers": unseen_new_count,
        },
    }

    artifacts_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, artifacts_path, compress=3)
    return artifacts


def score_single_applicant(
    applicant_features: Dict[str, Any],
    artifacts: Dict[str, Any],
) -> Tuple[float, List[Dict[str, Any]]]:
    """Predict calibrated PD and compute OJK SHAP reason codes for one applicant."""
    row_df = pd.DataFrame([{col: applicant_features[col] for col in ALL_MODEL_FEATURES}])
    cal_model = artifacts["calibrated_model"]
    pd_cal = float(cal_model.predict_proba(row_df)[0, 1])

    xgb_pipe = artifacts["xgb_pipeline"]
    X_trans = xgb_pipe.named_steps["prep"].transform(row_df)
    shap_vals = artifacts["shap_explainer"].shap_values(X_trans)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    agg_shap = aggregate_shap_by_feature(shap_vals[0], artifacts["transformed_to_raw"])
    reasons = generate_ojk_reason_codes(applicant_features, agg_shap, top_k=6)
    return pd_cal, reasons
