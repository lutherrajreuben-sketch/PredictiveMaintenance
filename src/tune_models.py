"""Hyperparameter tuning for top candidates (XGBoost and Random Forest) with Optuna.

Optimizes 5-fold Stratified CV PR-AUC (average precision) strictly inside an
imblearn.pipeline.Pipeline so scaling, encoding, and SMOTENC run ONLY on each
training fold. Threshold selection (for F1 and recall@precision>=0.80) is performed
strictly on out-of-fold training predictions before a single final evaluation on the
held-out test set.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
N_SPLITS = 5
XGB_TRIALS = 30
RF_TRIALS = 25
TARGET_PRECISION = 0.80

SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "precision": "precision",
    "recall": "recall",
    "balanced_accuracy": "balanced_accuracy",
}


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    meta = json.loads((PROCESSED_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv")[meta["target_col"]]
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv")[meta["target_col"]]
    return X_train, X_test, y_train, y_test, meta


def make_pipeline(
    estimator: Any,
    categorical_cols: list[str],
    numerical_cols: list[str],
    type_order: list[str],
    sampling_strategy: float,
    k_neighbors: int,
) -> ImbPipeline:
    cat_indices = list(range(len(categorical_cols)))
    pre_smote = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    categories=[type_order],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                categorical_cols,
            ),
            ("num", StandardScaler(), numerical_cols),
        ],
        remainder="drop",
    )
    return ImbPipeline(
        steps=[
            ("pre_smote", pre_smote),
            (
                "smotenc",
                SMOTENC(
                    categorical_features=cat_indices,
                    sampling_strategy=sampling_strategy,
                    k_neighbors=k_neighbors,
                    random_state=RANDOM_STATE,
                ),
            ),
            ("classifier", estimator),
        ]
    )


def find_oof_thresholds(y_true: np.ndarray, y_prob: np.ndarray, target_precision: float) -> dict[str, Any]:
    """Select decision thresholds using out-of-fold training probabilities only."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns len(thresholds) + 1 values for precision/recall
    p = precisions[:-1]
    r = recalls[:-1]

    f1s = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
    best_f1_idx = int(np.argmax(f1s))
    best_f1_thresh = float(thresholds[best_f1_idx])

    meets_prec = np.where(p >= target_precision)[0]
    if len(meets_prec) > 0:
        best_p_idx = int(meets_prec[np.argmax(r[meets_prec])])
        prec_target_info: dict[str, Any] = {
            "target_precision": target_precision,
            "threshold": round(float(thresholds[best_p_idx]), 4),
            "oof_precision": round(float(p[best_p_idx]), 4),
            "oof_recall": round(float(r[best_p_idx]), 4),
            "oof_f1": round(float(f1s[best_p_idx]), 4),
        }
    else:
        prec_target_info = {
            "target_precision": target_precision,
            "threshold": None,
            "oof_precision": None,
            "oof_recall": None,
            "oof_f1": None,
        }

    return {
        "best_f1_threshold": round(best_f1_thresh, 4),
        "oof_best_f1": round(float(f1s[best_f1_idx]), 4),
        "oof_precision_at_best_f1": round(float(p[best_f1_idx]), 4),
        "oof_recall_at_best_f1": round(float(r[best_f1_idx]), 4),
        "recall_at_target_precision": prec_target_info,
    }


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }


def build_xgb_from_params(params: dict[str, Any], meta: dict[str, Any], n_jobs: int = 1) -> ImbPipeline:
    est = XGBClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        min_child_weight=params["min_child_weight"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        gamma=params["gamma"],
        reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"],
        tree_method="hist",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
    )
    return make_pipeline(
        est,
        meta["categorical_cols"],
        meta["numerical_cols"],
        meta["type_ordinal_order"],
        sampling_strategy=params["sampling_strategy"],
        k_neighbors=params["k_neighbors"],
    )


def build_rf_from_params(params: dict[str, Any], meta: dict[str, Any], n_jobs: int = 1) -> ImbPipeline:
    est = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_split=params["min_samples_split"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        random_state=RANDOM_STATE,
        n_jobs=n_jobs,
    )
    return make_pipeline(
        est,
        meta["categorical_cols"],
        meta["numerical_cols"],
        meta["type_ordinal_order"],
        sampling_strategy=params["sampling_strategy"],
        k_neighbors=params["k_neighbors"],
    )


def tune_model(
    model_name: str,
    n_trials: int,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    meta: dict[str, Any],
    cv: StratifiedKFold,
) -> dict[str, Any]:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial_records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        if model_name == "xgboost":
            params = {
                "sampling_strategy": trial.suggest_float("sampling_strategy", 0.1, 1.0),
                "k_neighbors": trial.suggest_categorical("k_neighbors", [3, 5, 7]),
                "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.2, log=True),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "gamma": trial.suggest_float("gamma", 0.0, 2.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            }
            pipe = build_xgb_from_params(params, meta, n_jobs=1)
        else:
            params = {
                "sampling_strategy": trial.suggest_float("sampling_strategy", 0.1, 1.0),
                "k_neighbors": trial.suggest_categorical("k_neighbors", [3, 5, 7]),
                "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=50),
                "max_depth": trial.suggest_categorical("max_depth", [None, 8, 12, 16, 20, 28]),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.7, 1.0]),
            }
            pipe = build_rf_from_params(params, meta, n_jobs=1)

        cv_out = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
        record: dict[str, Any] = {"trial": trial.number, **params}
        for m in SCORING:
            scores = cv_out[f"test_{m}"]
            record[f"{m}_mean"] = round(float(scores.mean()), 4)
            record[f"{m}_std"] = round(float(scores.std()), 4)
        trial_records.append(record)

        if (trial.number + 1) % 5 == 0 or trial.number == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"  [{model_name}] trial {trial.number + 1:2d}/{n_trials} ({elapsed:5.1f}s) | "
                f"PR-AUC={record['pr_auc_mean']:.4f} | F1={record['f1_mean']:.4f} | "
                f"Recall={record['recall_mean']:.4f} | Prec={record['precision_mean']:.4f} | "
                f"smote={params['sampling_strategy']:.2f}",
                flush=True,
            )

        return float(cv_out["test_pr_auc"].mean())

    print(f"\n=== TUNING {model_name.upper()} ({n_trials} Optuna trials, metric=PR-AUC) ===", flush=True)
    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    tune_elapsed = time.perf_counter() - t0

    trials_df = pd.DataFrame(trial_records).sort_values("pr_auc_mean", ascending=False)
    trials_csv = REPORTS_DIR / f"tuning_trials_{model_name}.csv"
    trials_df.to_csv(trials_csv, index=False)

    best_params = study.best_params
    builder = build_xgb_from_params if model_name == "xgboost" else build_rf_from_params

    # Re-run exact 5-fold CV for best params to get per-fold scores and OOF probabilities
    cv_pipe = builder(best_params, meta, n_jobs=1)
    best_cv_out = cross_validate(cv_pipe, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
    oof_probs = cross_val_predict(cv_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    oof_thresholds = find_oof_thresholds(y_train.to_numpy(), oof_probs, TARGET_PRECISION)

    # Fit best pipeline on full X_train (SMOTENC applied strictly on X_train)
    final_pipe = builder(best_params, meta, n_jobs=-1)
    t_fit = time.perf_counter()
    final_pipe.fit(X_train, y_train)
    fit_elapsed = time.perf_counter() - t_fit

    model_path = MODELS_DIR / f"{model_name}_tuned_pipeline.joblib"
    joblib.dump(final_pipe, model_path)

    # Single evaluation on untouched held-out X_test
    test_probs = final_pipe.predict_proba(X_test)[:, 1]
    assert np.isfinite(test_probs).all() and ((test_probs >= 0.0) & (test_probs <= 1.0)).all()

    test_at_050 = evaluate_predictions(y_test.to_numpy(), test_probs, 0.50)
    test_at_oof_f1 = evaluate_predictions(y_test.to_numpy(), test_probs, oof_thresholds["best_f1_threshold"])
    prec_thresh = oof_thresholds["recall_at_target_precision"]["threshold"]
    test_at_prec_target = (
        evaluate_predictions(y_test.to_numpy(), test_probs, prec_thresh) if prec_thresh is not None else None
    )

    cv_metrics = {
        m: {
            "mean": round(float(best_cv_out[f"test_{m}"].mean()), 4),
            "std": round(float(best_cv_out[f"test_{m}"].std()), 4),
            "folds": [round(float(v), 4) for v in best_cv_out[f"test_{m}"]],
        }
        for m in SCORING
    }
    oof_pr_auc = round(float(average_precision_score(y_train, oof_probs)), 4)

    print(
        f"Best {model_name} ({tune_elapsed:.1f}s) | "
        f"CV PR-AUC={cv_metrics['pr_auc']['mean']:.4f} ± {cv_metrics['pr_auc']['std']:.4f} | "
        f"CV F1={cv_metrics['f1']['mean']:.4f} | OOF PR-AUC={oof_pr_auc:.4f}",
        flush=True,
    )
    print(f"  Best params: {json.dumps(best_params)}", flush=True)
    print(
        f"  OOF best F1 thresh={oof_thresholds['best_f1_threshold']} "
        f"(OOF F1={oof_thresholds['oof_best_f1']}, P={oof_thresholds['oof_precision_at_best_f1']}, "
        f"R={oof_thresholds['oof_recall_at_best_f1']})",
        flush=True,
    )
    print(
        f"  Test @0.50: PR-AUC={test_at_050['pr_auc']:.4f}, ROC-AUC={test_at_050['roc_auc']:.4f}, "
        f"F1={test_at_050['f1']:.4f}, P={test_at_050['precision']:.4f}, R={test_at_050['recall']:.4f}, "
        f"CM={test_at_050['confusion_matrix']}",
        flush=True,
    )
    print(
        f"  Test @{oof_thresholds['best_f1_threshold']:.2f} (OOF F1): "
        f"F1={test_at_oof_f1['f1']:.4f}, P={test_at_oof_f1['precision']:.4f}, R={test_at_oof_f1['recall']:.4f}, "
        f"CM={test_at_oof_f1['confusion_matrix']}",
        flush=True,
    )
    if test_at_prec_target is not None:
        print(
            f"  Test @{prec_thresh:.4f} (OOF P>={TARGET_PRECISION:.2f}): "
            f"F1={test_at_prec_target['f1']:.4f}, P={test_at_prec_target['precision']:.4f}, "
            f"R={test_at_prec_target['recall']:.4f}, CM={test_at_prec_target['confusion_matrix']}",
            flush=True,
        )

    return {
        "model_path": str(model_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "trials_csv": str(trials_csv.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "n_trials": n_trials,
        "tuning_time_sec": round(tune_elapsed, 2),
        "fit_time_sec": round(fit_elapsed, 2),
        "best_params": best_params,
        "validation_metrics_cv": cv_metrics,
        "oof_pr_auc": oof_pr_auc,
        "oof_threshold_selection": oof_thresholds,
        "held_out_test_metrics_at_0_50": test_at_050,
        "held_out_test_metrics_at_oof_f1_threshold": test_at_oof_f1,
        "held_out_test_metrics_at_target_precision": test_at_prec_target,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, meta = load_splits()
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    baseline_path = REPORTS_DIR / "training_summary.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None

    results: dict[str, Any] = {}
    results["xgboost"] = tune_model("xgboost", XGB_TRIALS, X_train, y_train, X_test, y_test, meta, cv)
    results["random_forest"] = tune_model("random_forest", RF_TRIALS, X_train, y_train, X_test, y_test, meta, cv)

    best_model = max(results, key=lambda k: results[k]["validation_metrics_cv"]["pr_auc"]["mean"])
    best_src = PROJECT_ROOT / results[best_model]["model_path"]
    best_dst = MODELS_DIR / "best_tuned_pipeline.joblib"
    best_dst.write_bytes(best_src.read_bytes())

    deltas: dict[str, Any] = {}
    if baseline is not None:
        for name, res in results.items():
            b_cv = baseline["models"][name]["validation_metrics_cv"]
            b_test = baseline["models"][name]["held_out_test_metrics"]
            t_cv = res["validation_metrics_cv"]
            t_test = res["held_out_test_metrics_at_0_50"]
            t_test_f1 = res["held_out_test_metrics_at_oof_f1_threshold"]
            deltas[name] = {
                "cv_pr_auc_delta": round(t_cv["pr_auc"]["mean"] - b_cv["pr_auc"]["mean"], 4),
                "cv_roc_auc_delta": round(t_cv["roc_auc"]["mean"] - b_cv["roc_auc"]["mean"], 4),
                "cv_f1_delta_at_0_50": round(t_cv["f1"]["mean"] - b_cv["f1"]["mean"], 4),
                "test_pr_auc_delta": round(t_test["pr_auc"] - b_test["pr_auc"], 4),
                "test_f1_delta_at_0_50": round(t_test["f1"] - b_test["f1"], 4),
                "test_f1_delta_at_oof_f1_thresh": round(t_test_f1["f1"] - b_test["f1"], 4),
            }

    tuning_summary = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "tuning_method": "Optuna TPESampler (leakage-safe inside imblearn.pipeline.Pipeline)",
        "cv_strategy": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_STATE})",
        "optimization_metric": "average_precision (PR-AUC)",
        "secondary_threshold_criteria": [
            "max OOF F1",
            f"max OOF Recall at Precision >= {TARGET_PRECISION:.2f}",
        ],
        "candidates_tuned": ["xgboost", "random_forest"],
        "candidate_selection_note": (
            "Selected top 2 models from baseline CV PR-AUC (xgboost=0.7625, random_forest=0.7172) "
            "and CV F1 (random_forest=0.6245, xgboost=0.5996); excluded svm (0.6312 PR-AUC, 0.4355 F1)."
        ),
        "best_tuned_model": best_model,
        "best_tuned_model_path": str(best_dst.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "best_cv_pr_auc": results[best_model]["validation_metrics_cv"]["pr_auc"]["mean"],
        "deltas_vs_baseline": deltas,
        "models": results,
    }

    (REPORTS_DIR / "tuning_summary.json").write_text(json.dumps(tuning_summary, indent=2), encoding="utf-8")

    # Also record tuned results inside reports/training_summary.json without overwriting baseline metrics
    if baseline is not None:
        baseline["tuned_validation"] = tuning_summary
        baseline_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")

    print("\n=== FINAL TUNED COMPARISON (vs Baseline) ===", flush=True)
    for name in ["xgboost", "random_forest"]:
        res = results[name]
        cv_m = res["validation_metrics_cv"]
        t_050 = res["held_out_test_metrics_at_0_50"]
        t_opt = res["held_out_test_metrics_at_oof_f1_threshold"]
        d = deltas.get(name, {})
        print(
            f"{name:14s} | CV PR-AUC={cv_m['pr_auc']['mean']:.4f} ({d.get('cv_pr_auc_delta', 0):+.4f}) | "
            f"Test PR-AUC={t_050['pr_auc']:.4f} ({d.get('test_pr_auc_delta', 0):+.4f}) | "
            f"Test F1@0.50={t_050['f1']:.4f} | Test F1@OOF={t_opt['f1']:.4f} "
            f"(P={t_opt['precision']:.4f}, R={t_opt['recall']:.4f}, th={t_opt['threshold']:.4f})",
            flush=True,
        )
    print(f"\nBest tuned model: {best_model} -> {best_dst}", flush=True)


if __name__ == "__main__":
    main()
