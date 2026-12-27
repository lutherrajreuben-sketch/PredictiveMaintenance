"""Build and evaluate leakage-safe imblearn pipelines with SMOTENC for RF, XGBoost, and SVM.

Every preprocessing step (encoding, scaling) and SMOTENC resampling is encapsulated
inside ``imblearn.pipeline.Pipeline`` so that:
1. During Stratified K-Fold CV, transformers and SMOTENC are fit strictly on each
   training fold and NEVER see the validation fold.
2. During final training, transformers and SMOTENC are fit strictly on ``X_train``
   and NEVER see the held-out ``X_test``.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
N_SPLITS = 5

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


def build_pipeline(
    model_name: str,
    estimator: Any,
    categorical_cols: list[str],
    numerical_cols: list[str],
    type_order: list[str],
    use_onehot_post_smote: bool = False,
) -> ImbPipeline:
    """Create a leakage-safe imblearn Pipeline:

    pre_smote: Ordinal-encode categorical col(s) at index 0..k-1 and StandardScale numerical cols
               (so SMOTENC Euclidean distances are not dominated by high-magnitude sensors like rpm).
    smotenc:   Oversample minority class strictly on the training fold.
    post_smote (optional): One-hot encode categorical index 0 so SVM does not assume equal spacing.
    model:     Classifier trained on the balanced training fold.
    """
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

    steps: list[tuple[str, Any]] = [
        ("pre_smote", pre_smote),
        (
            "smotenc",
            SMOTENC(
                categorical_features=cat_indices,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    if use_onehot_post_smote:
        post_smote = ColumnTransformer(
            transformers=[
                (
                    "cat_ohe",
                    OneHotEncoder(
                        categories=[list(range(len(type_order)))],
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                    cat_indices,
                ),
            ],
            remainder="passthrough",
        )
        steps.append(("post_smote", post_smote))

    steps.append(("classifier", estimator))
    return ImbPipeline(steps=steps)


def build_models(meta: dict[str, Any]) -> dict[str, ImbPipeline]:
    cat_cols = meta["categorical_cols"]
    num_cols = meta["numerical_cols"]
    type_order = meta["type_ordinal_order"]

    # Note: SMOTENC balances each training fold to 1:1, so we intentionally avoid
    # class_weight="balanced" / scale_pos_weight>1 to prevent double-weighting.
    estimators = {
        "random_forest": (
            RandomForestClassifier(
                n_estimators=300,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        "xgboost": (
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        "svm": (
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                probability=True,
                random_state=RANDOM_STATE,
            ),
            True,
        ),
    }

    return {
        name: build_pipeline(name, est, cat_cols, num_cols, type_order, use_onehot_post_smote=use_ohe)
        for name, (est, use_ohe) in estimators.items()
    }


def evaluate_on_test(model_name: str, pipe: ImbPipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)

    assert y_proba.shape == (len(X_test), 2), f"{model_name}: unexpected proba shape {y_proba.shape}"
    assert np.allclose(y_proba.sum(axis=1), 1.0, atol=1e-6), f"{model_name}: probabilities do not sum to 1"
    assert ((y_proba >= 0.0) & (y_proba <= 1.0)).all(), f"{model_name}: probabilities outside [0, 1]"

    pos_prob = y_proba[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    return {
        "model": model_name,
        "pr_auc": float(average_precision_score(y_test, pos_prob)),
        "roc_auc": float(roc_auc_score(y_test, pos_prob)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
        "classification_report": classification_report(y_test, y_pred, digits=4, output_dict=True),
    }


def verify_smotenc_isolation(pipe: ImbPipeline, X_train: pd.DataFrame, y_train: pd.Series) -> None:
    """Quick sanity check verifying SMOTENC preserves valid category codes and balances train only."""
    X_pre = pipe.named_steps["pre_smote"].fit_transform(X_train, y_train)
    X_res, y_res = pipe.named_steps["smotenc"].fit_resample(X_pre, y_train)
    unique_cats = sorted(np.unique(X_res[:, 0]).tolist())
    assert unique_cats == [0.0, 1.0, 2.0], f"Unexpected categorical values after SMOTENC: {unique_cats}"
    counts = pd.Series(y_res).value_counts().sort_index().to_dict()
    print(f"SMOTENC check on X_train: {len(y_train)} -> {len(y_res)} rows | class counts={counts} | Type codes={unique_cats}")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, meta = load_splits()
    print(f"Loaded X_train={X_train.shape}, X_test={X_test.shape} (y_train pos={int(y_train.sum())}, y_test pos={int(y_test.sum())})")

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    pipelines = build_models(meta)

    # Verify SMOTENC behavior on a fresh clone-free sample run using the first pipeline structure
    verify_smotenc_isolation(
        build_pipeline(
            "check",
            RandomForestClassifier(n_estimators=1, random_state=RANDOM_STATE),
            meta["categorical_cols"],
            meta["numerical_cols"],
            meta["type_ordinal_order"],
        ),
        X_train,
        y_train,
    )

    cv_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    detailed_reports: dict[str, Any] = {}

    for name, pipe in pipelines.items():
        print(f"\n=== {name.upper()} ===")
        t0 = time.perf_counter()

        # Leakage-safe CV: SMOTENC + preprocessing run strictly inside each training fold
        cv_out = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            n_jobs=-1,
            return_train_score=False,
        )
        cv_elapsed = time.perf_counter() - t0

        cv_row: dict[str, Any] = {"model": name, "cv_time_sec": round(cv_elapsed, 2)}
        for metric in SCORING:
            scores = cv_out[f"test_{metric}"]
            cv_row[f"{metric}_mean"] = round(float(scores.mean()), 4)
            cv_row[f"{metric}_std"] = round(float(scores.std()), 4)
        cv_rows.append(cv_row)

        print(
            f"5-fold CV ({cv_elapsed:.1f}s) | "
            f"PR-AUC: {cv_row['pr_auc_mean']:.4f} ± {cv_row['pr_auc_std']:.4f} | "
            f"ROC-AUC: {cv_row['roc_auc_mean']:.4f} ± {cv_row['roc_auc_std']:.4f} | "
            f"F1: {cv_row['f1_mean']:.4f} ± {cv_row['f1_std']:.4f} | "
            f"Recall: {cv_row['recall_mean']:.4f} | Precision: {cv_row['precision_mean']:.4f}"
        )

        # Fit final pipeline on full X_train (SMOTENC applied ONLY on X_train)
        t1 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_elapsed = time.perf_counter() - t1

        model_path = MODELS_DIR / f"{name}_pipeline.joblib"
        joblib.dump(pipe, model_path)

        # Evaluate on untouched, non-resampled X_test
        test_res = evaluate_on_test(name, pipe, X_test, y_test)
        cls_report = test_res.pop("classification_report")
        test_res["fit_time_sec"] = round(fit_elapsed, 2)
        test_res["model_path"] = str(model_path.relative_to(PROJECT_ROOT))
        for k in ["pr_auc", "roc_auc", "f1", "precision", "recall", "balanced_accuracy"]:
            test_res[k] = round(test_res[k], 4)
        test_rows.append(test_res)
        detailed_reports[name] = {
            "cv_fold_scores": {m: [round(float(v), 4) for v in cv_out[f"test_{m}"]] for m in SCORING},
            "test_metrics": test_res,
            "classification_report": cls_report,
        }

        print(
            f"Test eval ({fit_elapsed:.1f}s fit) | "
            f"PR-AUC: {test_res['pr_auc']:.4f} | ROC-AUC: {test_res['roc_auc']:.4f} | "
            f"F1: {test_res['f1']:.4f} | Precision: {test_res['precision']:.4f} | "
            f"Recall: {test_res['recall']:.4f} | "
            f"CM=[TN={test_res['tn']}, FP={test_res['fp']}, FN={test_res['fn']}, TP={test_res['tp']}]"
        )
        print(f"Saved: {model_path}")

    cv_df = pd.DataFrame(cv_rows).sort_values("pr_auc_mean", ascending=False)
    test_df = pd.DataFrame(test_rows).sort_values("pr_auc", ascending=False)

    cv_df.to_csv(REPORTS_DIR / "baseline_cv_results.csv", index=False)
    test_df.to_csv(REPORTS_DIR / "baseline_test_results.csv", index=False)
    (REPORTS_DIR / "baseline_summary.json").write_text(
        json.dumps(
            {
                "cv_strategy": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_STATE})",
                "pipeline_order": [
                    "pre_smote (OrdinalEncoder[Type] + StandardScaler[numerical])",
                    "smotenc (SMOTENC on training fold only, categorical_features=[0])",
                    "post_smote (OneHotEncoder[Type] for SVM only)",
                    "classifier (RandomForest / XGBoost / SVC(probability=True))",
                ],
                "cv_results": cv_rows,
                "test_results": test_rows,
                "details": detailed_reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    best_cv = max(cv_rows, key=lambda r: r["pr_auc_mean"])
    cv_by_model = {r["model"]: r for r in cv_rows}
    test_by_model = {r["model"]: r for r in test_rows}
    training_summary = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "dataset": {
            "source_zip": meta["source_zip"].replace("\\", "/"),
            "total_rows": meta["total_rows"],
            "target_col": meta["target_col"],
            "categorical_cols": meta["categorical_cols"],
            "numerical_cols": meta["numerical_cols"],
            "dropped_id_cols": meta["id_cols_dropped"],
            "dropped_leakage_cols": meta["leakage_cols_dropped"],
            "split": meta["split"],
        },
        "validation": {
            "cv_strategy": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_STATE})",
            "leakage_safe_resampling": "SMOTENC(categorical_features=[0], random_state=42) inside imblearn.pipeline.Pipeline",
            "primary_metric": "pr_auc",
            "best_model_by_cv_pr_auc": best_cv["model"],
            "best_cv_pr_auc": best_cv["pr_auc_mean"],
        },
        "pipeline_order": [
            "pre_smote (OrdinalEncoder[Type] + StandardScaler[numerical])",
            "smotenc (SMOTENC on training fold only, categorical_features=[0])",
            "post_smote (OneHotEncoder[Type] for SVM only)",
            "classifier (RandomForest / XGBoost / SVC(probability=True))",
        ],
        "models": {
            r["model"]: {
                "model_path": test_by_model[r["model"]]["model_path"].replace("\\", "/"),
                "cv_time_sec": r["cv_time_sec"],
                "fit_time_sec": test_by_model[r["model"]]["fit_time_sec"],
                "validation_metrics_cv": {
                    m: {
                        "mean": cv_by_model[r["model"]][f"{m}_mean"],
                        "std": cv_by_model[r["model"]][f"{m}_std"],
                        "folds": detailed_reports[r["model"]]["cv_fold_scores"][m],
                    }
                    for m in SCORING
                },
                "held_out_test_metrics": {
                    "pr_auc": test_by_model[r["model"]]["pr_auc"],
                    "roc_auc": test_by_model[r["model"]]["roc_auc"],
                    "f1": test_by_model[r["model"]]["f1"],
                    "precision": test_by_model[r["model"]]["precision"],
                    "recall": test_by_model[r["model"]]["recall"],
                    "balanced_accuracy": test_by_model[r["model"]]["balanced_accuracy"],
                    "confusion_matrix": {
                        "tn": test_by_model[r["model"]]["tn"],
                        "fp": test_by_model[r["model"]]["fp"],
                        "fn": test_by_model[r["model"]]["fn"],
                        "tp": test_by_model[r["model"]]["tp"],
                    },
                },
            }
            for r in sorted(cv_rows, key=lambda x: x["pr_auc_mean"], reverse=True)
        },
    }
    (REPORTS_DIR / "training_summary.json").write_text(json.dumps(training_summary, indent=2), encoding="utf-8")

    print("\n=== CV SUMMARY (sorted by PR-AUC) ===")
    print(cv_df.to_string(index=False))
    print("\n=== HELD-OUT TEST SUMMARY (sorted by PR-AUC) ===")
    print(test_df[["model", "pr_auc", "roc_auc", "f1", "precision", "recall", "balanced_accuracy", "tn", "fp", "fn", "tp"]].to_string(index=False))


if __name__ == "__main__":
    main()
