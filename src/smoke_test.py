"""Smoke test verifying models/best_model.pkl reloads and predicts cleanly on sample rows."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def check_outputs(label: str, preds: np.ndarray, probs: np.ndarray, n_rows: int) -> None:
    assert preds.shape == (n_rows,), f"{label}: expected pred shape ({n_rows},), got {preds.shape}"
    assert probs.shape == (n_rows, 2), f"{label}: expected proba shape ({n_rows}, 2), got {probs.shape}"
    assert set(np.unique(preds)).issubset({0, 1}), f"{label}: non-binary preds {np.unique(preds)}"
    assert np.isfinite(probs).all(), f"{label}: non-finite probabilities"
    assert ((probs >= 0.0) & (probs <= 1.0)).all(), f"{label}: probabilities out of [0, 1]"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6), f"{label}: probability rows do not sum to 1"


def main() -> None:
    assert MODEL_PATH.exists(), f"Model bundle not found at {MODEL_PATH}"
    bundle = joblib.load(MODEL_PATH)

    required_keys = {"model_name", "pipeline", "feature_names", "threshold", "target_col"}
    missing = required_keys - set(bundle.keys())
    assert not missing, f"Bundle missing required keys: {sorted(missing)}"

    pipe = bundle["pipeline"]
    features = bundle["feature_names"]
    threshold = float(bundle["threshold"])

    print(f"Loaded: {MODEL_PATH}")
    print(f"Model: {bundle['model_name']} | Steps: {[s[0] for s in pipe.steps]} | Threshold: {threshold}")

    # 1. Standalone synthetic sample rows across L / M / H product types
    sample_rows = pd.DataFrame(
        [
            {
                "Type": "M",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 0,
            },
            {
                "Type": "H",
                "Air temperature [K]": 299.0,
                "Process temperature [K]": 309.5,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 38.0,
                "Tool wear [min]": 45,
            },
            {
                "Type": "L",
                "Air temperature [K]": 302.5,
                "Process temperature [K]": 310.8,
                "Rotational speed [rpm]": 1350,
                "Torque [Nm]": 62.5,
                "Tool wear [min]": 220,
            },
        ]
    )[features]

    sample_preds = pipe.predict(sample_rows)
    sample_probs = pipe.predict_proba(sample_rows)
    check_outputs("synthetic", sample_preds, sample_probs, len(sample_rows))
    sample_thresh_preds = (sample_probs[:, 1] >= threshold).astype(int)

    print("\n--- Synthetic Sample Rows ---")
    syn_out = sample_rows[["Type", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]].copy()
    syn_out["p_fail"] = np.round(sample_probs[:, 1], 4)
    syn_out["pred_0.50"] = sample_preds
    syn_out[f"pred_{threshold:.4f}"] = sample_thresh_preds
    print(syn_out.to_string(index=False))

    # 2. Real held-out test rows (3 non-failure + 3 failure) if split files exist
    x_test_path = PROCESSED_DIR / "X_test.csv"
    y_test_path = PROCESSED_DIR / "y_test.csv"
    if x_test_path.exists() and y_test_path.exists():
        X_test = pd.read_csv(x_test_path)[features]
        y_test = pd.read_csv(y_test_path)[bundle["target_col"]]

        neg_idx = y_test[y_test == 0].index[:3]
        pos_idx = y_test[y_test == 1].index[:3]
        sel_idx = list(neg_idx) + list(pos_idx)

        X_sub = X_test.loc[sel_idx].reset_index(drop=True)
        y_sub = y_test.loc[sel_idx].reset_index(drop=True)

        sub_preds = pipe.predict(X_sub)
        sub_probs = pipe.predict_proba(X_sub)
        check_outputs("test_subset", sub_preds, sub_probs, len(X_sub))
        sub_thresh_preds = (sub_probs[:, 1] >= threshold).astype(int)

        print("\n--- Held-Out Test Sample (3 Normal + 3 Failure) ---")
        sub_out = X_sub[["Type", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]].copy()
        sub_out["actual"] = y_sub
        sub_out["p_fail"] = np.round(sub_probs[:, 1], 4)
        sub_out["pred_0.50"] = sub_preds
        sub_out[f"pred_{threshold:.4f}"] = sub_thresh_preds
        print(sub_out.to_string(index=False))

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
