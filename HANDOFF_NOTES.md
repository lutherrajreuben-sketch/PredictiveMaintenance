# Member 1 Handoff Notes

**Handoff Archive:** `member1_handoff.zip` (`396,752` bytes / `387.45 KB` / `0.38 MB`, `11` files, integrity verified)  
**Model Artifact:** `models/best_model.pkl` (`1,056,981` bytes / `1.01 MB`, serialized with `joblib`)  
**Selected Model:** Tuned `xgboost` inside leakage-safe `imblearn.pipeline.Pipeline` (`pre_smote` → `smotenc` [skipped at inference] → `classifier`), selected by highest 5-fold stratified CV PR-AUC (`0.8113 ± 0.0331`).  
**Inference API:** `joblib` bundle `dict` — load with `bundle = joblib.load("models/best_model.pkl")` and call `bundle["pipeline"].predict(X_df)` / `bundle["pipeline"].predict_proba(X_df)[:, 1]`.  
**Recommended Threshold:** **`0.7949`** (`bundle["threshold"]`, leak-free OOF F1-optimal).

---

## Git Tracking Status (`models/best_model.pkl`)

- **Safe for Git — no separate Drive/Release upload required.**
- `models/best_model.pkl` is **`1.01 MB`**, well below the `95 MB` / GitHub `100 MB` threshold.
- `.gitignore` excludes `venv/`, `.venv/`, `__pycache__/`, `*.pyc`, `.DS_Store`, `Thumbs.db`, and `member1_handoff.zip` — `models/*.pkl` is **not** ignored, so `models/best_model.pkl` is tracked directly alongside source code and `models/MODEL_CONTRACT.md`.

> **Metadata filename note:** `requirements.txt` and `models/MODEL_CONTRACT.md` are now generated and included in `member1_handoff.zip`. Only `data/processed/meta.json` is absent (split/column metadata currently lives in `data/processed/feature_metadata.json`).

---

## 3-Line Python Verification Command

Run from the project root (`E:\predictive_maintenance`) using `.venv\Scripts\python.exe`:

```python
import joblib, pandas as pd
b = joblib.load("models/best_model.pkl"); X = pd.read_csv("data/processed/X_test.csv")[b["feature_names"]]
p, pr = b["pipeline"].predict(X), b["pipeline"].predict_proba(X)[:, 1]; print(p.shape, p.dtype, pr.shape, pr.dtype, "th=", b["threshold"])
```

Expected output: `(2000,) int64 (2000,) float32 th= 0.7949`

*(Always load with `joblib.load`, **not** `pickle.load`. Because `models/best_model.pkl` is a `joblib` bundle `dict`, invoke `predict` / `predict_proba` on `bundle["pipeline"]`.)*

---

## Copy-Pasteable Handoff Messages

### For Member 2 — Evaluation

> Hi! Member 1's predictive maintenance handoff is ready in `member1_handoff.zip` (`0.38 MB`, 11 files) and `models/best_model.pkl` (`1.01 MB`) is safe to track directly in Git.
>
> Please run final evaluation directly on the frozen held-out split without re-splitting or resampling:
> - **Test features:** `data/processed/X_test.csv` (`2,000` rows × `6` raw features; `Type` is unencoded `L`/`M`/`H`)
> - **Test labels:** `data/processed/y_test.csv` (`Machine failure`: `68` positives / `3.40%`)
> - **Model bundle API:** `bundle = joblib.load("models/best_model.pkl")` → use **`bundle["pipeline"]`** (not `bundle` directly), `bundle["feature_names"]`, and **`bundle["threshold"] = 0.7949`**.
> - **Alternative thresholds in bundle:** `default = 0.50`, `oof_f1_optimal = 0.7949`, `oof_recall_at_precision_0_80 = 0.8391`.
> - **Reference metrics:** `reports/training_summary.json` (selected tuned XGBoost held-out test: PR-AUC `0.8145`, ROC-AUC `0.9727`, F1 `0.7500` @ `0.7949`, `TN=1920, FP=12, FN=20, TP=48`).
> - **Environment:** install from `requirements.txt` (Python `3.12.14`, `scikit-learn==1.10.0`, `xgboost==3.5.0`, `imbalanced-learn==0.14.2`, `pandas==3.1.2`, `numpy==2.5.5`, `joblib==1.6.0`).

### For Member 3 — Streamlit Integration

> Hi! Member 1's model bundle and contract are ready in `member1_handoff.zip` (`models/best_model.pkl` is **`1.01 MB`** and safe for Git):
> - **Contract:** see `models/MODEL_CONTRACT.md`
> - **Environment:** install from `requirements.txt` (Python `3.12.14`)
> - **`joblib` bundle API:** `bundle = joblib.load("models/best_model.pkl")` (do **not** use `pickle.load`) → call **`bundle["pipeline"].predict(X_df)`** and **`bundle["pipeline"].predict_proba(X_df)[:, 1]`**
> - **Recommended decision threshold:** **`0.7949`** (`bundle["threshold"]`, OOF F1-optimal; yields `P=0.8000, R=0.7059, F1=0.7500` on `X_test`). Optional slider presets: `0.50` (higher recall: `0.8088`) and `0.8391` (higher precision: `0.8571`).
> - **Ordered input columns & dtypes (raw, unscaled):**
>   1. `Type` (`str`: `'L'`, `'M'`, `'H'`)
>   2. `Air temperature [K]` (`float64`)
>   3. `Process temperature [K]` (`float64`)
>   4. `Rotational speed [rpm]` (`int64`)
>   5. `Torque [Nm]` (`float64`)
>   6. `Tool wear [min]` (`int64`)
> - **Target / positive class:** `Machine failure` (`1` = failure, `0` = normal).

### For Member 4 — Docs / PPT / Viva

> Hi! Everything you need for the report, slides, and viva is in `member1_handoff.zip`:
> - **Metrics (baseline + tuned + per-fold CV + confusion matrices):** `reports/training_summary.json`
> - **Model contract & environment pins:** `models/MODEL_CONTRACT.md` and `requirements.txt`
> - **Model artifact:** `models/best_model.pkl` (`1.01 MB`, safe for Git, `joblib` bundle dict with `bundle["pipeline"]` and recommended threshold **`0.7949`**)
> - **Pipeline source code in `src/`:**
>   - `src/prepare_data.py` — dataset inspection, dropped ID (`UDI`, `Product ID`) & leakage (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) columns, stratified 80/20 split (`random_state=42`) before resampling
>   - `src/train_pipelines.py` — leakage-safe `imblearn.pipeline.Pipeline` (`OrdinalEncoder` + `StandardScaler` → `SMOTENC` strictly inside training folds → optional `OneHotEncoder` for SVM → RF / XGBoost / SVM)
>   - `src/tune_models.py` — Optuna PR-AUC tuning (including `SMOTENC` `sampling_strategy` & `k_neighbors`) + leak-free out-of-fold threshold tuning
>   - `src/export_best_model.py` — exports winning pipeline bundle to `models/best_model.pkl` via `joblib`
>   - `src/smoke_test.py` — reload & inference verification
> - **Headline numbers for slides:**
>   - Dataset: AI4I 2020 (`10,000 × 14`, `0` missing, `3.39%` failures; `train=8,000`, `test=2,000`).
>   - Baseline 5-fold CV PR-AUC (`SMOTENC=1.0`): XGBoost `0.7625`, Random Forest `0.7172`, SVM `0.6312`.
>   - Tuned 5-fold CV PR-AUC (Optuna): **XGBoost `0.8113` (`+0.0488`)**, Random Forest `0.8079` (`+0.0907`; lowering `SMOTENC` from `1.0` to `0.11–0.55` reduced synthetic noise).
>   - Held-out test (selected tuned XGBoost): PR-AUC `0.8145`, ROC-AUC `0.9727`, F1 `0.7500` @ `th=0.7949` (`P=0.8000, R=0.7059`, `48/68` failures caught with only `12` false alarms).
