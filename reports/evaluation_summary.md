# Member 2 — Model Evaluation Summary

- **Artifact evaluated:** `models/best_model.pkl` (`xgboost`, joblib dict bundle: `True`)
- **Pipeline steps:** `pre_smote -> smotenc -> classifier`
- **Evaluation split:** Frozen held-out `data/processed/X_test.csv` / `y_test.csv` (**no re-splitting, no retraining**)
- **Test set size:** `2,000` rows (`68` actual failures / `3.40%` prevalence)
- **Ranking metrics (threshold-independent):** ROC-AUC = **`0.9727`** | Average Precision (PR-AUC) = **`0.8145`**

---

## 1. Threshold Comparison on Held-Out Test Set

| Operating Point | Threshold | Accuracy | Balanced Acc | Precision | Recall | F1-Score | TN | FP (False Alarm) | FN (Missed Failure) | TP (Caught) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **Contracted (OOF F1-Optimal)** | **`0.7949`** | `0.9840` | `0.8498` | `0.8000` | `0.7059` | **`0.7500`** | 1920 | **12** | **20** | 48 |
| Default (`pipeline.predict()`) | `0.50` | `0.9725` | `0.8935` | `0.5670` | `0.8088` | `0.6667` | 1890 | 42 | 13 | 55 |
| High-Precision Preset (`OOF P ≥ 0.80`) | `0.8391` | `0.9860` | `0.8509` | `0.8571` | `0.7059` | `0.7742` | 1924 | 8 | 20 | 48 |

> **Why accuracy alone is misleading:** Because `96.60%` of test rows are normal (`1,932 / 2,000`), a dummy model predicting "never fail" achieves `96.60%` accuracy with `0.0000` recall and `0.0000` F1. **PR-AUC (`0.8145`)**, **F1**, **Precision**, and **Recall** are the meaningful indicators on this imbalanced dataset.

---

## 2. Model Comparison (from `reports/training_summary.json`)

| Stage & Model | 5-Fold CV PR-AUC | CV ROC-AUC | CV F1 (@0.50) | Held-Out Test PR-AUC | Test ROC-AUC | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline — `xgboost` | `0.7625 ± 0.0214` | `0.9682` | `0.5996` | `0.7985` | `0.9755` | `0.5902` (@0.50) |
| Baseline — `random_forest` | `0.7172 ± 0.0142` | `0.9662` | `0.6245` | `0.7588` | `0.9687` | `0.6228` (@0.50) |
| Baseline — `svm` | `0.6312 ± 0.0412` | `0.9580` | `0.4355` | `0.5805` | `0.9638` | `0.4552` (@0.50) |
| Optuna Tuned — `xgboost` **(Selected)** | **`0.8113 ± 0.0331`** | `0.9741` | `0.6560` | `0.8145` | `0.9727` | `0.7500` (@0.7949) |
| Optuna Tuned — `random_forest` | **`0.8079 ± 0.0448`** | `0.9775` | `0.7487` | `0.8217` | `0.9743` | `0.7597` (@0.5040) |

- **Selection discipline:** Tuned **XGBoost** won strictly on 5-fold CV PR-AUC (`0.8113` vs. Random Forest `0.8079`), avoiding test-set peeking. Note that both tuned models are statistically close, and tuned **Random Forest** achieved slightly higher held-out test PR-AUC (`0.8217`) and F1 (`0.7597` @ `0.5040`) with milder oversampling (`sampling_strategy=0.106` vs. XGBoost `0.552`).
- **Key tuning insight:** Baseline `SMOTENC(sampling_strategy=1.0)` over-generated synthetic minority points and hurt precision. Lowering `sampling_strategy` inside the leak-free pipeline drove most of the gain (`+0.0488` CV PR-AUC for XGBoost, `+0.0907` for Random Forest).

---

## 3. False Alarms vs. Missed Failures (Factory Terms)

Across **`2,000`** machine cycles (`1,932` healthy runs, `68` true failures):

- **At contracted threshold `0.7949` (Balanced Precision/Recall):**
  - **Caught failures (TP = `48` / `68`, `70.6%`):** Technicians receive early warning and can inspect/replace worn tooling during a scheduled pause.
  - **False alarms (FP = `12` / `1,932`, `0.62%` false alarm rate):** `12` healthy machines flagged for inspection — **`80.0%` of alerts (`48/60`) are genuine failures**, keeping alert fatigue and unnecessary downtime low.
  - **Missed failures (FN = `20` / `68`, `29.4%`):** `20` unexpected breakdowns occur without an alert — carrying the risk of unplanned downtime, scrap parts, or secondary equipment damage.
- **At default threshold `0.50` (Higher Recall):**
  - Cuts missed failures from **`20` → `13`** (`7` more breakdowns caught, recall `80.9%`), **at the cost of `30` extra false alarms** (`12` → `42`, **`3.5×`** as many unnecessary checks; alert precision drops from `80.0%` to `56.7%`).
- **Operational takeaway:**
  - Use **`0.7949`** when unplanned stops and inspection stops are roughly balanced or technician capacity is limited.
  - Lower the Streamlit slider toward **`0.50`** on safety-critical or high-downtime-cost lines where a single missed breakdown costs far more than ~4 false-alarm inspections.
  - Raise toward **`0.8391`** when technician bandwidth is tight and only very high-confidence alerts (`85.7%` precision) should trigger stops.

---

## 4. Feature Importance Summary

| Rank | Feature | Model Importance (`XGBoost`) | Permutation Importance (PR-AUC drop on `X_test`) |
| :---: | :--- | :---: | :---: |
| 1 | `Torque [Nm]` | `0.2353` | `0.5685 ± 0.0207` |
| 2 | `Air temperature [K]` | `0.0944` | `0.4080 ± 0.0533` |
| 3 | `Rotational speed [rpm]` | `0.3069` | `0.3509 ± 0.0245` |
| 4 | `Tool wear [min]` | `0.2207` | `0.2965 ± 0.0307` |
| 5 | `Process temperature [K]` | `0.0591` | `0.2072 ± 0.0363` |
| 6 | `Type` | `0.0836` | `0.0451 ± 0.0151` |

*(Note: Permutation importance reflects actual drop in held-out PR-AUC when a feature is shuffled, making it less biased toward high-cardinality continuous features than tree split-count importance.)*

---

## 5. Real-World Deployment Caveats

1. **Synthetic benchmark data (AI4I 2020):** This dataset is synthetically generated to reflect milling physics, not raw noisy PLC/SCADA telemetry from a live factory floor. Expect distribution shift, sensor noise, missing readings, and calibration drift on real equipment — **re-validate on historical plant logs before production automation**.
2. **Label edge cases & random failures:** In AI4I 2020, `18` rows have `RNF=1` with `Machine failure=0` and `9` rows have `Machine failure=1` with all five failure-mode flags (`TWF`/`HDF`/`PWF`/`OSF`/`RNF`) equal to `0`. Truly random failures cannot be reliably predicted from point-in-time sensors, setting a hard ceiling on recall.
3. **No temporal history or degradation trajectory:** The model classifies single-row snapshots independently (`Type`, temperatures, RPM, torque, tool wear). Real predictive maintenance benefits from rolling trends, vibration spectra, time-since-last-maintenance, and machine-specific baselines.
4. **Cost-asymmetric threshold tuning:** Optimal threshold selection depends on real dollar costs of **unplanned breakdown (`C_FN`) vs. scheduled inspection (`C_FP`)**, not just F1. The contracted `0.7949` threshold is an F1-optimal baseline; adjust it once plant cost ratios are measured.
5. **Human-in-the-loop & monitoring:** Treat predictions as **decision support** for maintenance engineers (not autonomous hard stops). Monitor incoming feature drift, alert volume, and precision/recall periodically as tooling, materials, and ambient temperatures change.

---

## 6. Generated Charts (`reports/evaluation_graphs/`)

- `confusion_matrix.png` — Side-by-side contracted (`0.7949`) vs. default (`0.50`) confusion matrices with factory labels
- `precision_recall.png` — Precision–Recall curve (`AP = 0.8145`) with iso-F1 contours and operating-point markers
- `roc_curve.png` — ROC curve (`AUC = 0.9727`) with operating-point markers
- `feature_importance.png` — Dynamic model importance + held-out permutation importance (PR-AUC drop)
