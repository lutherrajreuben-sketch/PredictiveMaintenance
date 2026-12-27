"""Bundle the best tuned leakage-safe pipeline with feature names and threshold into models/best_model.pkl."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import imblearn
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUT_PATH = MODELS_DIR / "best_model.pkl"


def main() -> None:
    meta = json.loads((PROCESSED_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
    tuning = json.loads((REPORTS_DIR / "tuning_summary.json").read_text(encoding="utf-8"))

    best_name = tuning["best_tuned_model"]
    best_info = tuning["models"][best_name]
    pipeline_path = PROJECT_ROOT / best_info["model_path"]
    pipeline = joblib.load(pipeline_path)

    oof_thresh_info = best_info["oof_threshold_selection"]
    recommended_threshold = float(oof_thresh_info["best_f1_threshold"])
    target_prec_threshold = oof_thresh_info["recall_at_target_precision"]["threshold"]

    bundle = {
        "model_name": best_name,
        "pipeline": pipeline,
        "feature_names": meta["feature_cols"],
        "categorical_cols": meta["categorical_cols"],
        "numerical_cols": meta["numerical_cols"],
        "type_ordinal_order": meta["type_ordinal_order"],
        "target_col": meta["target_col"],
        "threshold": recommended_threshold,
        "alternative_thresholds": {
            "default": 0.5,
            "oof_f1_optimal": recommended_threshold,
            "oof_recall_at_precision_0_80": target_prec_threshold,
        },
        "selection_criterion": "Highest 5-fold Stratified CV PR-AUC (average_precision)",
        "best_params": best_info["best_params"],
        "validation_metrics_cv": best_info["validation_metrics_cv"],
        "oof_pr_auc": best_info["oof_pr_auc"],
        "held_out_test_metrics": {
            "at_0_50": best_info["held_out_test_metrics_at_0_50"],
            "at_oof_f1_threshold": best_info["held_out_test_metrics_at_oof_f1_threshold"],
            "at_target_precision": best_info["held_out_test_metrics_at_target_precision"],
        },
        "serializer": "joblib",
        "saved_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "package_versions": {
            "python": sys.version.split()[0],
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "imbalanced-learn": imblearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUTPUT_PATH)

    # Round-trip verification on held-out X_test
    loaded = joblib.load(OUTPUT_PATH)
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")[loaded["feature_names"]]
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv")[loaded["target_col"]].to_numpy()

    probs = loaded["pipeline"].predict_proba(X_test)[:, 1]
    preds = (probs >= loaded["threshold"]).astype(int)
    cm = confusion_matrix(y_test, preds)

    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved bundle: {OUTPUT_PATH} ({size_mb:.2f} MB)")
    print(f"Keys: {list(loaded.keys())}")
    print(f"Model: {loaded['model_name']} | Pipeline steps: {[s[0] for s in loaded['pipeline'].steps]}")
    print(f"Features: {loaded['feature_names']}")
    print(f"Recommended threshold: {loaded['threshold']} (alt: {loaded['alternative_thresholds']})")
    print(
        f"Verified X_test reload | PR-AUC={average_precision_score(y_test, probs):.4f} | "
        f"F1={f1_score(y_test, preds):.4f} | P={precision_score(y_test, preds):.4f} | "
        f"R={recall_score(y_test, preds):.4f} | "
        f"CM=[TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}]"
    )


if __name__ == "__main__":
    main()
