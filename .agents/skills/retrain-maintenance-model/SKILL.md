---
name: retrain-maintenance-model
description: >-
  Retrains, tunes, exports, and smoke-tests the leakage-safe AI4I 2020 predictive
  maintenance ML pipeline in this workspace (stratified 80/20 split, SMOTENC inside
  imblearn.pipeline.Pipeline for Random Forest/XGBoost/SVM, Optuna PR-AUC tuning,
  models/best_model.pkl export via joblib, reports/training_summary.json logging,
  and reload/shape/dtype smoke verification). Use this skill whenever the user asks
  to retrain the predictive maintenance model, refresh the dataset split, re-run
  hyperparameter tuning, regenerate models/best_model.pkl, or verify the exported
  pipeline after data or code changes.
---

# Retrain Maintenance Model

Follow this exact sequence to retrain the predictive maintenance classifier without data leakage. All commands assume Windows PowerShell from the workspace root (`E:\predictive_maintenance`) using the project virtual environment `.venv\Scripts\python.exe`.

## Script Mapping (Current Workspace)

| Workflow Stage | Standard Name | Actual Workspace Script |
| :--- | :--- | :--- |
| 1. Data prep & stratified split | `src/data_prep.py` | [prepare_data.py](../../../src/prepare_data.py) |
| 2. Baseline training & CV | `src/train_models.py` | [train_pipelines.py](../../../src/train_pipelines.py) |
| 3. Tuning & export | `src/tune_and_export.py` | [tune_models.py](../../../src/tune_models.py) + [export_best_model.py](../../../src/export_best_model.py) |
| 4. Smoke test | `src/smoke_test.py` | [smoke_test.py](../../../src/smoke_test.py) |

> **Raw dataset note:** `data/raw/` currently contains `ai4i+2020+predictive+maintenance+dataset (1).zip` (wrapping `ai4i2020.csv`). `src/prepare_data.py` reads directly from `RAW_ZIP_PATH`. If supplying a new raw CSV or ZIP file (`data/raw/<dataset.csv>`), update `RAW_ZIP_PATH` and `load_raw_dataset()` in `src/prepare_data.py` first.

## Prerequisites

Verify `.venv` exists and required packages load before starting:

```powershell
.venv\Scripts\python.exe -c "import sklearn, xgboost, imblearn, optuna, pandas, numpy, joblib; print('ENV_OK')"
```

---

## Step 1: Prepare Stratified 80/20 Train/Test Split

Run the data preparation script to inspect columns, drop identifier and post-failure leakage columns, separate `Machine failure`, and perform a stratified 80/20 split (`test_size=0.2`, `random_state=42`) **before** any encoding, scaling, or resampling:

```powershell
.venv\Scripts\python.exe src\prepare_data.py
```

**Leakage rules enforced:**
- Drop identifiers: `UDI`, `Product ID`.
- Exclude post-failure leakage columns from `X`: `TWF`, `HDF`, `PWF`, `OSF`, `RNF`.
- Keep categorical feature `Type` (`L`, `M`, `H`, index `0`) raw (unencoded) and numerical features (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`) unscaled in the split files.

**Verification checks:**
- Confirm these 5 files exist in `data/processed/`:
  `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, `feature_metadata.json`.
- Run a quick integrity check:

```powershell
.venv\Scripts\python.exe -c "import json, pandas as pd; m=json.load(open('data/processed/feature_metadata.json')); Xtr=pd.read_csv('data/processed/X_train.csv'); Xte=pd.read_csv('data/processed/X_test.csv'); ytr=pd.read_csv('data/processed/y_train.csv')[m['target_col']]; yte=pd.read_csv('data/processed/y_test.csv')[m['target_col']]; assert Xtr.shape[1]==6 and Xte.shape[1]==6; assert len(Xtr)==len(ytr) and len(Xte)==len(yte); assert not (set(m['id_cols_dropped']+m['leakage_cols_dropped']) & set(Xtr.columns)); print(f'STEP1_OK | train={Xtr.shape} pos={ytr.mean():.4%} | test={Xte.shape} pos={yte.mean():.4%}')"
```

Expected on AI4I 2020: `train=(8000, 6)` (`pos=3.3875%`), `test=(2000, 6)` (`pos=3.4000%`), `0` missing values.

---

## Step 2: Train Baseline Leakage-Safe Pipelines

Train **Random Forest**, **XGBoost**, and **SVM** (with probability estimates enabled) inside `imblearn.pipeline.Pipeline` using 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`:

```powershell
.venv\Scripts\python.exe -u src\train_pipelines.py
```

**Pipeline order enforced (zero leakage):**
1. `pre_smote` (`ColumnTransformer`): `OrdinalEncoder(categories=[["L", "M", "H"]])` on `Type` (index `0`) + `StandardScaler()` on the 5 numerical features.
2. `smotenc`: `SMOTENC(categorical_features=[0], random_state=42)` — executed **only inside each training fold** during CV and only on `X_train` during final fit (never on validation folds or `X_test`).
3. `post_smote` (SVM only): `OneHotEncoder(sparse_output=False)` on index `0`.
4. `classifier`: `RandomForestClassifier`, `XGBClassifier`, or `SVC(kernel="rbf", probability=True)`. *(Do not add `class_weight="balanced"` or `scale_pos_weight > 1` on top of `SMOTENC`.)*

> **Note (`scikit-learn 1.10+`):** `SVC(probability=True)` emits a `FutureWarning` and will be removed in `1.11` in favor of `CalibratedClassifierCV(SVC(), ensemble=False)`.

**Verification checks:**
- Confirm baseline models exist in `models/`:
  `random_forest_pipeline.joblib`, `xgboost_pipeline.joblib`, `svm_pipeline.joblib`.
- Confirm reports exist in `reports/`:
  `baseline_cv_results.csv`, `baseline_test_results.csv`, `baseline_summary.json`, `training_summary.json`.
- Validate `reports/training_summary.json` parses cleanly and contains all 3 models with CV `pr_auc`, `roc_auc`, `f1`, `precision`, `recall`, and `balanced_accuracy`:

```powershell
.venv\Scripts\python.exe -c "import json; d=json.load(open('reports/training_summary.json', encoding='utf-8')); assert {'xgboost','random_forest','svm'}.issubset(d['models']); print('STEP2_OK | best_cv=', d['validation']['best_model_by_cv_pr_auc'], d['validation']['best_cv_pr_auc'])"
```

*Runtime expectation:* ~4–5 minutes (SVM Platt scaling accounts for most of the time).

---

## Step 3: Tune Hyperparameters & Export `models/best_model.pkl`

Tune the top candidates (**XGBoost**: 30 Optuna trials; **Random Forest**: 25 Optuna trials) optimizing **5-fold stratified CV PR-AUC (`average_precision`)** — including `smotenc__sampling_strategy` and `smotenc__k_neighbors` — with leak-free out-of-fold threshold selection (`max OOF F1` and `max OOF Recall @ Precision >= 0.80`), then bundle and export the winner:

```powershell
.venv\Scripts\python.exe -u src\tune_models.py
.venv\Scripts\python.exe src\export_best_model.py
```

*Model selection rule:* Always select the winning model by **CV PR-AUC** (never pick by held-out test scores). `src/export_best_model.py` serializes the bundle with **`joblib.dump`** to `models/best_model.pkl` (containing `model_name`, `pipeline`, `feature_names`, `categorical_cols`, `numerical_cols`, `type_ordinal_order`, `target_col`, `threshold`, `alternative_thresholds`, metrics, and package versions).

*Runtime expectation:* `tune_models.py` takes ~10–11 minutes; `export_best_model.py` takes ~30 seconds.

**Verification checks:**
- Confirm artifacts exist:
  - `models/xgboost_tuned_pipeline.joblib`, `models/random_forest_tuned_pipeline.joblib`, `models/best_tuned_pipeline.joblib`, `models/best_model.pkl`
  - `reports/tuning_trials_xgboost.csv`, `reports/tuning_trials_random_forest.csv`, `reports/tuning_summary.json`
  - `reports/training_summary.json` now includes a `tuned_validation` section alongside baseline `models`.
- Check tuned metadata and verify `models/best_model.pkl` is non-empty:

```powershell
.venv\Scripts\python.exe -c "import json, pathlib; p=pathlib.Path('models/best_model.pkl'); assert p.exists() and p.stat().st_size>0; ts=json.load(open('reports/training_summary.json', encoding='utf-8')); assert 'tuned_validation' in ts; tv=ts['tuned_validation']; print('STEP3_OK | best=', tv['best_tuned_model'], '| cv_pr_auc=', tv['best_cv_pr_auc'], '| size_mb=', round(p.stat().st_size/1048576, 2))"
```

---

## Step 4: Smoke-Test `models/best_model.pkl`

Run the smoke test script to reload `models/best_model.pkl` via `joblib.load` and verify predictions on standalone synthetic `L`/`M`/`H` rows plus held-out test rows:

```powershell
.venv\Scripts\python.exe src\smoke_test.py
```

**Explicit shape and dtype verification check:**

```powershell
.venv\Scripts\python.exe -c "import joblib, numpy as np, pandas as pd; b=joblib.load('models/best_model.pkl'); X=pd.read_csv('data/processed/X_test.csv')[b['feature_names']].head(5); pipe=b['pipeline']; y_pred=pipe.predict(X); y_prob=pipe.predict_proba(X); assert y_pred.shape==(5,) and np.issubdtype(y_pred.dtype, np.integer), (y_pred.shape, y_pred.dtype); assert y_prob.shape==(5,2) and np.issubdtype(y_prob.dtype, np.floating), (y_prob.shape, y_prob.dtype); assert np.isfinite(y_prob).all() and ((y_prob>=0)&(y_prob<=1)).all() and np.allclose(y_prob.sum(axis=1), 1.0, atol=1e-6); print('STEP4_OK | pred=', y_pred.shape, y_pred.dtype, '| proba=', y_prob.shape, y_prob.dtype, '| threshold=', b['threshold'])"
```

**Pass criteria:**
- `smoke_test.py` prints `SMOKE TEST PASSED` and exits `0`.
- `predict(X)` returns shape `(n_rows,)` with an integer dtype and values in `{0, 1}`.
- `predict_proba(X)` returns shape `(n_rows, 2)` with a floating dtype, finite values in `[0, 1]`, and row sums equal to `1.0`.
- Always load `models/best_model.pkl` with **`joblib.load`** (not `pickle.load`).
