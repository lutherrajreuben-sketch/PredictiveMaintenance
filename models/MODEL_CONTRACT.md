# Model Contract — Predictive Maintenance (`models/best_model.pkl`)

- **Model name:** `xgboost` (Optuna-tuned inside leakage-safe `imblearn.pipeline.Pipeline`)
- **Selection criterion:** Highest 5-fold stratified CV PR-AUC (`0.8113 ± 0.0331`)
- **Serializer:** `joblib` (**always load with `joblib.load`**, not `pickle.load`)
- **Artifact size:** `1,056,981` bytes (`1.01 MB`) — tracked directly in Git (under GitHub's `100 MB` limit)
- **Pipeline steps:** `pre_smote` (`OrdinalEncoder` + `StandardScaler`) → `smotenc` *(automatically skipped during inference)* → `classifier` (`XGBClassifier`)

---

## 1. Environment & Package Versions (`requirements.txt`)

To deserialize `models/best_model.pkl` reliably without version mismatches, install from [`requirements.txt`](../requirements.txt) in **Python `3.12.14`**.

Core runtime pins required for loading and inference:

| Package | Version |
| :--- | :--- |
| `python` | `3.12.14` |
| `scikit-learn` | `1.10.0` |
| `xgboost` | `3.5.0` |
| `imbalanced-learn` | `0.14.2` |
| `pandas` | `3.1.2` |
| `numpy` | `2.5.5` |
| `joblib` | `1.6.0` |
| `scipy` | `1.18.1` |
| `sklearn-compat` | `0.1.7` |
| `cloudpickle` | `3.1.3` |

*(Additional packages pinned in `requirements.txt` such as `optuna==5.1.0`, `SQLAlchemy==2.1.10`, and `alembic==1.20.1` are used for hyperparameter tuning.)*

---

## 2. Artifact Paths

| Artifact | Path | Notes |
| :--- | :--- | :--- |
| **Trained model bundle** | `models/best_model.pkl` | `joblib` dict (`pipeline`, `feature_names`, `threshold`, metadata) |
| **Held-out test features** | `data/processed/X_test.csv` | `2,000 × 6` raw, unencoded, unscaled, non-resampled |
| **Held-out test labels** | `data/processed/y_test.csv` | `2,000 × 1`, `68` positives (`3.40%`) |
| **Feature & split metadata** | `data/processed/feature_metadata.json` | Column roles, `categorical_feature_indices: [0]`, split stats |
| **Metrics & tuning summary** | `reports/training_summary.json` | Baseline + tuned CV metrics, per-fold scores, held-out test metrics |
| **Pinned environment** | `requirements.txt` | Exact `pip freeze` output from `.venv` |

---

## 3. Input Schema (Ordered Features & Expected Dtypes)

Pass a raw, unscaled, unencoded `pandas.DataFrame` with columns in this exact order:

| Index | Column Name | Expected Dtype | Role | Allowed Values / Notes |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `Type` | `str` | Categorical (`SMOTENC` idx `[0]`) | `'L'`, `'M'`, or `'H'` (ordinal order: `['L', 'M', 'H']`; unknown values map to `-1`) |
| `1` | `Air temperature [K]` | `float64` | Numerical | Scaled automatically inside `pre_smote` |
| `2` | `Process temperature [K]` | `float64` | Numerical | Scaled automatically inside `pre_smote` |
| `3` | `Rotational speed [rpm]` | `int64` | Numerical | Scaled automatically inside `pre_smote` |
| `4` | `Torque [Nm]` | `float64` | Numerical | Scaled automatically inside `pre_smote` |
| `5` | `Tool wear [min]` | `int64` | Numerical | Scaled automatically inside `pre_smote` |

**Excluded columns (do NOT include in inference input):**
- Identifiers dropped before training: `UDI`, `Product ID`
- Post-failure leakage columns dropped before training: `TWF`, `HDF`, `PWF`, `OSF`, `RNF`

---

## 4. Target Column & Positive Class

- **Target column name:** `Machine failure`
- **Task:** Binary classification
- **Negative class (`0`):** Normal operation (`9,661` / `96.61%` in full dataset)
- **Positive class (`1`):** Machine failure (`339` / `3.39%` in full dataset)

---

## 5. Inference API

`models/best_model.pkl` stores a **`dict` bundle**, not a bare estimator. Always access the fitted `Pipeline` via `bundle["pipeline"]`:

```python
import joblib
import pandas as pd

bundle = joblib.load("models/best_model.pkl")
model = bundle["pipeline"]
feature_names = bundle["feature_names"]
threshold = bundle["threshold"]  # 0.7949

X_df = pd.DataFrame(
    [
        {
            "Type": "L",
            "Air temperature [K]": 302.5,
            "Process temperature [K]": 310.8,
            "Rotational speed [rpm]": 1350,
            "Torque [Nm]": 62.5,
            "Tool wear [min]": 220,
        }
    ]
)[feature_names]

# Default-threshold (0.50) class predictions -> shape (n,), dtype int64
y_pred_default = model.predict(X_df)

# Failure probabilities for positive class (1) -> shape (n,), dtype float32
p_fail = model.predict_proba(X_df)[:, 1]

# Recommended thresholded prediction (0.7949)
y_pred = (p_fail >= threshold).astype(int)
```

### Output Contract

| Call | Shape | Dtype | Values |
| :--- | :--- | :--- | :--- |
| `model.predict(X_df)` | `(n_rows,)` | `int64` | Binary `{0, 1}` at default threshold `0.50` |
| `model.predict_proba(X_df)` | `(n_rows, 2)` | `float32` | Finite probabilities in `[0.0, 1.0]`, rows sum to `1.0` |
| `model.predict_proba(X_df)[:, 1]` | `(n_rows,)` | `float32` | Predicted probability of `Machine failure == 1` |

### Available Bundle Keys

`model_name`, `pipeline`, `feature_names`, `categorical_cols`, `numerical_cols`, `type_ordinal_order`, `target_col`, `threshold`, `alternative_thresholds`, `selection_criterion`, `best_params`, `validation_metrics_cv`, `oof_pr_auc`, `held_out_test_metrics`, `serializer`, `saved_at`, `package_versions`.

---

## 6. Recommended Decision Threshold (Streamlit)

Thresholds were selected strictly on out-of-fold `X_train` probabilities (no test-set peeking):

| Preset | Threshold | Held-Out Test F1 | Precision | Recall | Confusion Matrix (`TN / FP / FN / TP`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Recommended (OOF F1-optimal)** | **`0.7949`** | **`0.7500`** | `0.8000` | `0.7059` | `1920 / 12 / 20 / 48` |
| Higher Recall (default `predict()`) | `0.5000` | `0.6667` | `0.5670` | `0.8088` | `1890 / 42 / 13 / 55` |
| High Precision (`OOF P ≥ 0.80`) | `0.8391` | `0.7742` | `0.8571` | `0.7059` | `1924 / 8 / 20 / 48` |

- **Held-out ranking metrics (`X_test`, threshold-independent):** PR-AUC = **`0.8145`**, ROC-AUC = **`0.9727`**.
- **Streamlit UI recommendation:** Default the decision slider to **`0.7949`** (`bundle["threshold"]`) and expose presets for `0.50` (catch more failures) and `0.8391` (fewer false alarms).

---

## 7. Quick Verification Command

```python
import joblib, pandas as pd
b = joblib.load("models/best_model.pkl"); X = pd.read_csv("data/processed/X_test.csv")[b["feature_names"]]
p, pr = b["pipeline"].predict(X), b["pipeline"].predict_proba(X)[:, 1]; print(p.shape, p.dtype, pr.shape, pr.dtype, "th=", b["threshold"])
```

Expected output: `(2000,) int64 (2000,) float32 th= 0.7949`
