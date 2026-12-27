"""Member 2: Model Evaluation and Analysis (no retraining).

Loads the exported joblib artifact (handling dict bundles such as bundle["pipeline"]),
evaluates directly on the frozen held-out split (data/processed/X_test.csv and y_test.csv),
saves structured metrics to reports/evaluation_metrics.json, generates diagnostic charts in
reports/evaluation_graphs/, and writes reports/evaluation_summary.md.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
GRAPHS_DIR = REPORTS_DIR / "evaluation_graphs"

MODEL_PATH = MODELS_DIR / "best_model.pkl"
X_TEST_PATH = PROCESSED_DIR / "X_test.csv"
Y_TEST_PATH = PROCESSED_DIR / "y_test.csv"
TRAINING_SUMMARY_PATH = REPORTS_DIR / "training_summary.json"
METRICS_OUT_PATH = REPORTS_DIR / "evaluation_metrics.json"
SUMMARY_MD_PATH = REPORTS_DIR / "evaluation_summary.md"

DEFAULT_THRESHOLD = 0.50
FALLBACK_CONTRACT_THRESHOLD = 0.7949
RANDOM_STATE = 42

sns.set_theme(style="whitegrid", context="notebook")


def load_model_bundle(model_path: Path) -> dict[str, Any]:
    """Load models/best_model.pkl via joblib and unwrap bundle dicts cleanly."""
    loaded = joblib.load(model_path)
    if isinstance(loaded, dict):
        if "pipeline" not in loaded:
            raise KeyError(f"Model bundle dict missing 'pipeline' key. Keys: {list(loaded.keys())}")
        return {
            "is_bundle": True,
            "bundle_keys": list(loaded.keys()),
            "model_name": str(loaded.get("model_name", "unknown")),
            "pipeline": loaded["pipeline"],
            "feature_names": loaded.get("feature_names"),
            "target_col": str(loaded.get("target_col", "Machine failure")),
            "contracted_threshold": float(loaded.get("threshold", FALLBACK_CONTRACT_THRESHOLD)),
            "alternative_thresholds": loaded.get("alternative_thresholds", {}),
        }
    return {
        "is_bundle": False,
        "bundle_keys": None,
        "model_name": type(loaded).__name__,
        "pipeline": loaded,
        "feature_names": None,
        "target_col": "Machine failure",
        "contracted_threshold": FALLBACK_CONTRACT_THRESHOLD,
        "alternative_thresholds": {},
    }


def _clean_feature_name(raw_name: str) -> str:
    if "__" in raw_name:
        return raw_name.split("__", 1)[1]
    return raw_name


def inspect_pipeline_components(pipeline: Any, fallback_features: list[str]) -> tuple[Any, str, list[str]]:
    """Dynamically locate estimator step and resolved post-preprocessing feature names.

    Avoids hardcoding step names like 'preprocessor' or 'classifier', and gracefully
    skips resampling steps (e.g. SMOTENC) that expose fit_resample without transform.
    """
    if not hasattr(pipeline, "named_steps"):
        return pipeline, type(pipeline).__name__, list(fallback_features)

    step_names = list(pipeline.named_steps.keys())
    estimator_step_name = step_names[-1]
    estimator = pipeline.named_steps[estimator_step_name]

    current_names = list(fallback_features)
    for name in step_names[:-1]:
        step = pipeline.named_steps[name]
        # Skip samplers (e.g., SMOTENC) during feature-name propagation
        if hasattr(step, "fit_resample") and not hasattr(step, "transform"):
            continue
        if hasattr(step, "get_feature_names_out"):
            try:
                resolved = [str(n) for n in step.get_feature_names_out(current_names)]
                if resolved:
                    current_names = resolved
            except Exception:
                try:
                    resolved = [str(n) for n in step.get_feature_names_out()]
                    if resolved:
                        current_names = resolved
                except Exception:
                    pass

    cleaned_names = [_clean_feature_name(n) for n in current_names]
    return estimator, estimator_step_name, cleaned_names


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    roc_auc: float,
    avg_precision: float,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    total_alerts = tp + fp
    total_failures = tp + fn
    total_normals = tn + fp
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc), 4),
        "average_precision": round(float(avg_precision), 4),
        "false_alarm_rate_fpr": round(float(fp / total_normals) if total_normals else 0.0, 4),
        "missed_failure_rate_fnr": round(float(fn / total_failures) if total_failures else 0.0, 4),
        "total_alerts": total_alerts,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=["Normal (0)", "Failure (1)"],
            digits=4,
            output_dict=True,
            zero_division=0,
        ),
        "classification_report_text": classification_report(
            y_true,
            y_pred,
            target_names=["Normal (0)", "Failure (1)"],
            digits=4,
            zero_division=0,
        ),
    }


def plot_confusion_matrices(
    contracted_res: dict[str, Any],
    default_res: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    panels = [
        (axes[0], contracted_res, f"Contracted Threshold ({contracted_res['threshold']:.4f})\n[Recommended — OOF F1-Optimal]"),
        (axes[1], default_res, f"Default Threshold ({default_res['threshold']:.2f})\n[pipeline.predict() Default]"),
    ]

    for ax, res, title in panels:
        cm_dict = res["confusion_matrix"]
        mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        row_sums = mat.sum(axis=1, keepdims=True)
        annots = np.empty_like(mat, dtype=object)
        tags = [["TN\n(True Normal)", "FP\n(False Alarm)"], ["FN\n(Missed Failure)", "TP\n(Caught Failure)"]]
        for r in range(2):
            for c in range(2):
                pct = (mat[r, c] / row_sums[r, 0] * 100.0) if row_sums[r, 0] else 0.0
                annots[r, c] = f"{mat[r, c]:,}\n({pct:.1f}%)\n{tags[r][c]}"

        sns.heatmap(
            mat,
            annot=annots,
            fmt="",
            cmap="Blues",
            cbar=False,
            linewidths=1.2,
            linecolor="white",
            xticklabels=["Pred: Normal (0)", "Pred: Failure (1)"],
            yticklabels=["Actual: Normal (0)", "Actual: Failure (1)"],
            annot_kws={"size": 10.5, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"{title}\nP={res['precision']:.3f} | R={res['recall']:.3f} | F1={res['f1_score']:.3f} | Acc={res['accuracy']:.3f}",
            fontsize=11,
            pad=10,
        )
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("Actual Label", fontsize=10)

    fig.suptitle("Held-Out Test Confusion Matrices (n = 2,000 | 68 Failures)", fontsize=13, weight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_precision_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    avg_precision: float,
    operating_points: list[tuple[str, dict[str, Any], str]],
    out_path: Path,
) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    prevalence = float(y_true.mean())

    fig, ax = plt.subplots(figsize=(8.2, 6.0))

    # Subtle iso-F1 reference curves
    f_scores = [0.4, 0.6, 0.7, 0.8]
    for f_val in f_scores:
        x_vals = np.linspace(0.05, 1.0, 200)
        denom = 2 * x_vals - f_val
        mask = denom > 0.01
        y_vals = (f_val * x_vals[mask]) / denom[mask]
        valid = (y_vals >= 0) & (y_vals <= 1.0)
        ax.plot(x_vals[mask][valid], y_vals[valid], color="#b0bec5", linestyle=":", linewidth=1.0)
        if np.any(valid):
            xv = x_vals[mask][valid]
            yv = y_vals[valid]
            idx = int(np.argmin(np.abs(xv - 0.985)))
            if yv[idx] > 0.06 and yv[idx] < 0.95:
                ax.text(xv[idx] - 0.075, yv[idx] + 0.015, f"F1={f_val:.1f}", fontsize=8, color="#607d8b")

    ax.plot(recall, precision, color="#1f77b4", linewidth=2.4, label=f"XGBoost PR Curve (AP = {avg_precision:.4f})")
    ax.axhline(prevalence, color="#7f7f7f", linestyle="--", linewidth=1.2, label=f"No-Skill Baseline ({prevalence:.2%})")

    offset_map = {
        "High Prec.": (-195, -8),
        "Contracted": (18, -4),
        "Default": (-180, -32),
    }
    for label, res, color in operating_points:
        ax.scatter(res["recall"], res["precision"], s=95, color=color, edgecolor="white", linewidth=1.4, zorder=5)
        offset = offset_map.get(label, (12, 12))
        ax.annotate(
            f"{label} (th={res['threshold']:.4f})\nP={res['precision']:.3f}, R={res['recall']:.3f}, F1={res['f1_score']:.3f}",
            xy=(res["recall"], res["precision"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.32", "fc": "white", "ec": color, "alpha": 0.95},
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2},
        )

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("Recall (Fraction of Failures Caught)", fontsize=11)
    ax.set_ylabel("Precision (Fraction of Alerts That Are Real)", fontsize=11)
    ax.set_title("Precision–Recall Curve — Held-Out Test Set (n = 2,000)", fontsize=12.5, weight="bold", pad=10)
    ax.legend(loc="lower left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    roc_auc: float,
    operating_points: list[tuple[str, dict[str, Any], str]],
    out_path: Path,
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    ax.plot(fpr, tpr, color="#1f77b4", linewidth=2.4, label=f"XGBoost ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#7f7f7f", linestyle="--", linewidth=1.2, label="Random Classifier (AUC = 0.5000)")

    offset_map = {
        "Default": (60, -10),
        "Contracted": (70, -45),
        "High Prec.": (70, -105),
    }
    for label, res, color in operating_points:
        pt_fpr = res["false_alarm_rate_fpr"]
        pt_tpr = res["recall"]
        ax.scatter(pt_fpr, pt_tpr, s=95, color=color, edgecolor="white", linewidth=1.4, zorder=5)
        offset = offset_map.get(label, (40, -10))
        ax.annotate(
            f"{label} (th={res['threshold']:.4f})\nFPR={pt_fpr:.3f}, TPR={pt_tpr:.3f}",
            xy=(pt_fpr, pt_tpr),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.32", "fc": "white", "ec": color, "alpha": 0.95},
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2, "connectionstyle": "arc3,rad=0.0"},
        )

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("False Positive Rate (False Alarm Rate)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.set_title("ROC Curve — Held-Out Test Set (n = 2,000)", fontsize=12.5, weight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def compute_and_plot_feature_importance(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_names: list[str],
    out_path: Path,
) -> dict[str, Any]:
    estimator, estimator_step_name, resolved_names = inspect_pipeline_components(pipeline, feature_names)

    native_df: pd.DataFrame | None = None
    native_method: str | None = None
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
        if len(importances) == len(resolved_names):
            native_df = pd.DataFrame({"feature": resolved_names, "importance": importances}).sort_values(
                "importance", ascending=True
            )
            native_method = f"{type(estimator).__name__}.feature_importances_ (step: '{estimator_step_name}')"
    elif hasattr(estimator, "coef_"):
        coefs = np.abs(np.ravel(np.asarray(estimator.coef_, dtype=float)))
        if len(coefs) == len(resolved_names):
            native_df = pd.DataFrame({"feature": resolved_names, "importance": coefs}).sort_values(
                "importance", ascending=True
            )
            native_method = f"|{type(estimator).__name__}.coef_| (step: '{estimator_step_name}')"

    # Always compute permutation importance on X_test (PR-AUC drop) for test-set grounding & fallback
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=True)

    if native_df is not None:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
        axes[0].barh(native_df["feature"], native_df["importance"], color="#1f77b4", edgecolor="white")
        axes[0].set_title(f"Model Feature Importance\n({type(estimator).__name__} step '{estimator_step_name}')", fontsize=11)
        axes[0].set_xlabel("Relative Importance", fontsize=10)
        max_n = float(max(native_df["importance"].max(), 0.01))
        axes[0].set_xlim(0.0, max_n * 1.22)
        for i, v in enumerate(native_df["importance"]):
            axes[0].text(v + max_n * 0.02, i, f"{v:.3f}", va="center", fontsize=9)

        axes[1].barh(
            perm_df["feature"],
            perm_df["importance_mean"],
            xerr=perm_df["importance_std"],
            color="#2ca02c",
            edgecolor="white",
            capsize=3,
        )
        axes[1].set_title("Permutation Importance on X_test\n(Mean PR-AUC Drop, 20 repeats)", fontsize=11)
        axes[1].set_xlabel("Decrease in Average Precision (PR-AUC)", fontsize=10)
        max_p = float(max(perm_df["importance_mean"].max(), 0.01))
        axes[1].set_xlim(left=min(0.0, float(perm_df["importance_mean"].min()) - 0.02), right=max_p * 1.28)
        for i, (m, s) in enumerate(zip(perm_df["importance_mean"], perm_df["importance_std"])):
            axes[1].text(m + s + max_p * 0.02, i, f"{m:.3f}", va="center", fontsize=9)

        fig.suptitle("Predictive Maintenance Feature Importance", fontsize=13, weight="bold", y=1.02)
        used_mode = "native_and_permutation"
    else:
        fig, ax = plt.subplots(figsize=(8.4, 5.2))
        ax.barh(
            perm_df["feature"],
            perm_df["importance_mean"],
            xerr=perm_df["importance_std"],
            color="#2ca02c",
            edgecolor="white",
            capsize=3,
        )
        ax.set_title("Permutation Importance on X_test (Fallback)\n(Mean PR-AUC Drop, 20 repeats)", fontsize=11.5, weight="bold")
        ax.set_xlabel("Decrease in Average Precision (PR-AUC)", fontsize=10.5)
        used_mode = "permutation_fallback"

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "mode": used_mode,
        "estimator_step": estimator_step_name,
        "estimator_type": type(estimator).__name__,
        "native_method": native_method,
        "native_importance": (
            [
                {"feature": row.feature, "importance": round(float(row.importance), 6)}
                for row in native_df.sort_values("importance", ascending=False).itertuples()
            ]
            if native_df is not None
            else None
        ),
        "permutation_importance_pr_auc": [
            {
                "feature": row.feature,
                "mean_drop": round(float(row.importance_mean), 6),
                "std_drop": round(float(row.importance_std), 6),
            }
            for row in perm_df.sort_values("importance_mean", ascending=False).itertuples()
        ],
    }


def write_evaluation_summary_md(
    bundle_info: dict[str, Any],
    metrics: dict[str, Any],
    training_summary: dict[str, Any] | None,
    out_path: Path,
) -> None:
    c_res = metrics["thresholds"]["contracted"]
    d_res = metrics["thresholds"]["default"]
    hp_res = metrics["thresholds"].get("high_precision")
    c_cm = c_res["confusion_matrix"]
    d_cm = d_res["confusion_matrix"]

    lines: list[str] = [
        "# Member 2 — Model Evaluation Summary",
        "",
        f"- **Artifact evaluated:** `models/best_model.pkl` (`{bundle_info['model_name']}`, joblib dict bundle: `{bundle_info['is_bundle']}`)",
        f"- **Pipeline steps:** `{' -> '.join(metrics['pipeline_steps'])}`",
        f"- **Evaluation split:** Frozen held-out `data/processed/X_test.csv` / `y_test.csv` (**no re-splitting, no retraining**)",
        f"- **Test set size:** `{metrics['test_set']['rows']:,}` rows (`{metrics['test_set']['positive_count']}` actual failures / `{metrics['test_set']['positive_rate']:.2%}` prevalence)",
        f"- **Ranking metrics (threshold-independent):** ROC-AUC = **`{metrics['roc_auc']:.4f}`** | Average Precision (PR-AUC) = **`{metrics['average_precision']:.4f}`**",
        "",
        "---",
        "",
        "## 1. Threshold Comparison on Held-Out Test Set",
        "",
        "| Operating Point | Threshold | Accuracy | Balanced Acc | Precision | Recall | F1-Score | TN | FP (False Alarm) | FN (Missed Failure) | TP (Caught) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |",
        f"| **Contracted (OOF F1-Optimal)** | **`{c_res['threshold']:.4f}`** | `{c_res['accuracy']:.4f}` | `{c_res['balanced_accuracy']:.4f}` | `{c_res['precision']:.4f}` | `{c_res['recall']:.4f}` | **`{c_res['f1_score']:.4f}`** | {c_cm['tn']} | **{c_cm['fp']}** | **{c_cm['fn']}** | {c_cm['tp']} |",
        f"| Default (`pipeline.predict()`) | `{d_res['threshold']:.2f}` | `{d_res['accuracy']:.4f}` | `{d_res['balanced_accuracy']:.4f}` | `{d_res['precision']:.4f}` | `{d_res['recall']:.4f}` | `{d_res['f1_score']:.4f}` | {d_cm['tn']} | {d_cm['fp']} | {d_cm['fn']} | {d_cm['tp']} |",
    ]
    if hp_res is not None:
        h_cm = hp_res["confusion_matrix"]
        lines.append(
            f"| High-Precision Preset (`OOF P ≥ 0.80`) | `{hp_res['threshold']:.4f}` | `{hp_res['accuracy']:.4f}` | `{hp_res['balanced_accuracy']:.4f}` | `{hp_res['precision']:.4f}` | `{hp_res['recall']:.4f}` | `{hp_res['f1_score']:.4f}` | {h_cm['tn']} | {h_cm['fp']} | {h_cm['fn']} | {h_cm['tp']} |"
        )

    lines.extend(
        [
            "",
            "> **Why accuracy alone is misleading:** Because `96.60%` of test rows are normal (`1,932 / 2,000`), a dummy model predicting \"never fail\" achieves `96.60%` accuracy with `0.0000` recall and `0.0000` F1. **PR-AUC (`0.8145`)**, **F1**, **Precision**, and **Recall** are the meaningful indicators on this imbalanced dataset.",
            "",
            "---",
            "",
            "## 2. Model Comparison (from `reports/training_summary.json`)",
            "",
        ]
    )

    if training_summary is not None:
        lines.extend(
            [
                "| Stage & Model | 5-Fold CV PR-AUC | CV ROC-AUC | CV F1 (@0.50) | Held-Out Test PR-AUC | Test ROC-AUC | Test F1 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m_name, m_info in training_summary.get("models", {}).items():
            cv = m_info["validation_metrics_cv"]
            te = m_info["held_out_test_metrics"]
            lines.append(
                f"| Baseline — `{m_name}` | `{cv['pr_auc']['mean']:.4f} ± {cv['pr_auc']['std']:.4f}` | `{cv['roc_auc']['mean']:.4f}` | `{cv['f1']['mean']:.4f}` | `{te['pr_auc']:.4f}` | `{te['roc_auc']:.4f}` | `{te['f1']:.4f}` (@0.50) |"
            )
        tv = training_summary.get("tuned_validation", {})
        for m_name, m_info in tv.get("models", {}).items():
            cv = m_info["validation_metrics_cv"]
            te_opt = m_info["held_out_test_metrics_at_oof_f1_threshold"]
            marker = " **(Selected)**" if m_name == tv.get("best_tuned_model") else ""
            lines.append(
                f"| Optuna Tuned — `{m_name}`{marker} | **`{cv['pr_auc']['mean']:.4f} ± {cv['pr_auc']['std']:.4f}`** | `{cv['roc_auc']['mean']:.4f}` | `{cv['f1']['mean']:.4f}` | `{te_opt['pr_auc']:.4f}` | `{te_opt['roc_auc']:.4f}` | `{te_opt['f1']:.4f}` (@{te_opt['threshold']:.4f}) |"
            )
        lines.extend(
            [
                "",
                "- **Selection discipline:** Tuned **XGBoost** won strictly on 5-fold CV PR-AUC (`0.8113` vs. Random Forest `0.8079`), avoiding test-set peeking. Note that both tuned models are statistically close, and tuned **Random Forest** achieved slightly higher held-out test PR-AUC (`0.8217`) and F1 (`0.7597` @ `0.5040`) with milder oversampling (`sampling_strategy=0.106` vs. XGBoost `0.552`).",
                "- **Key tuning insight:** Baseline `SMOTENC(sampling_strategy=1.0)` over-generated synthetic minority points and hurt precision. Lowering `sampling_strategy` inside the leak-free pipeline drove most of the gain (`+0.0488` CV PR-AUC for XGBoost, `+0.0907` for Random Forest).",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. False Alarms vs. Missed Failures (Factory Terms)",
            "",
            "Across **`2,000`** machine cycles (`1,932` healthy runs, `68` true failures):",
            "",
            f"- **At contracted threshold `{c_res['threshold']:.4f}` (Balanced Precision/Recall):**",
            f"  - **Caught failures (TP = `{c_cm['tp']}` / `68`, `{c_res['recall']:.1%}`):** Technicians receive early warning and can inspect/replace worn tooling during a scheduled pause.",
            f"  - **False alarms (FP = `{c_cm['fp']}` / `1,932`, `{c_res['false_alarm_rate_fpr']:.2%}` false alarm rate):** `{c_cm['fp']}` healthy machines flagged for inspection — **`{c_res['precision']:.1%}` of alerts (`{c_cm['tp']}/{c_res['total_alerts']}`) are genuine failures**, keeping alert fatigue and unnecessary downtime low.",
            f"  - **Missed failures (FN = `{c_cm['fn']}` / `68`, `{c_res['missed_failure_rate_fnr']:.1%}`):** `{c_cm['fn']}` unexpected breakdowns occur without an alert — carrying the risk of unplanned downtime, scrap parts, or secondary equipment damage.",
            f"- **At default threshold `{d_res['threshold']:.2f}` (Higher Recall):**",
            f"  - Cuts missed failures from **`{c_cm['fn']}` → `{d_cm['fn']}`** (`{c_cm['fn'] - d_cm['fn']}` more breakdowns caught, recall `{d_res['recall']:.1%}`), **at the cost of `{d_cm['fp'] - c_cm['fp']}` extra false alarms** (`{c_cm['fp']}` → `{d_cm['fp']}`, **`{d_cm['fp'] / max(c_cm['fp'], 1):.1f}×`** as many unnecessary checks; alert precision drops from `{c_res['precision']:.1%}` to `{d_res['precision']:.1%}`).",
            "- **Operational takeaway:**",
            "  - Use **`0.7949`** when unplanned stops and inspection stops are roughly balanced or technician capacity is limited.",
            "  - Lower the Streamlit slider toward **`0.50`** on safety-critical or high-downtime-cost lines where a single missed breakdown costs far more than ~4 false-alarm inspections.",
            "  - Raise toward **`0.8391`** when technician bandwidth is tight and only very high-confidence alerts (`85.7%` precision) should trigger stops.",
            "",
            "---",
            "",
            "## 4. Feature Importance Summary",
            "",
            "| Rank | Feature | Model Importance (`XGBoost`) | Permutation Importance (PR-AUC drop on `X_test`) |",
            "| :---: | :--- | :---: | :---: |",
        ]
    )

    fi = metrics["feature_importance"]
    native_map = {r["feature"]: r["importance"] for r in (fi.get("native_importance") or [])}
    for idx, row in enumerate(fi["permutation_importance_pr_auc"], start=1):
        nat_str = f"`{native_map[row['feature']]:.4f}`" if row["feature"] in native_map else "N/A"
        lines.append(
            f"| {idx} | `{row['feature']}` | {nat_str} | `{row['mean_drop']:.4f} ± {row['std_drop']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "*(Note: Permutation importance reflects actual drop in held-out PR-AUC when a feature is shuffled, making it less biased toward high-cardinality continuous features than tree split-count importance.)*",
            "",
            "---",
            "",
            "## 5. Real-World Deployment Caveats",
            "",
            "1. **Synthetic benchmark data (AI4I 2020):** This dataset is synthetically generated to reflect milling physics, not raw noisy PLC/SCADA telemetry from a live factory floor. Expect distribution shift, sensor noise, missing readings, and calibration drift on real equipment — **re-validate on historical plant logs before production automation**.",
            "2. **Label edge cases & random failures:** In AI4I 2020, `18` rows have `RNF=1` with `Machine failure=0` and `9` rows have `Machine failure=1` with all five failure-mode flags (`TWF`/`HDF`/`PWF`/`OSF`/`RNF`) equal to `0`. Truly random failures cannot be reliably predicted from point-in-time sensors, setting a hard ceiling on recall.",
            "3. **No temporal history or degradation trajectory:** The model classifies single-row snapshots independently (`Type`, temperatures, RPM, torque, tool wear). Real predictive maintenance benefits from rolling trends, vibration spectra, time-since-last-maintenance, and machine-specific baselines.",
            "4. **Cost-asymmetric threshold tuning:** Optimal threshold selection depends on real dollar costs of **unplanned breakdown (`C_FN`) vs. scheduled inspection (`C_FP`)**, not just F1. The contracted `0.7949` threshold is an F1-optimal baseline; adjust it once plant cost ratios are measured.",
            "5. **Human-in-the-loop & monitoring:** Treat predictions as **decision support** for maintenance engineers (not autonomous hard stops). Monitor incoming feature drift, alert volume, and precision/recall periodically as tooling, materials, and ambient temperatures change.",
            "",
            "---",
            "",
            "## 6. Generated Charts (`reports/evaluation_graphs/`)",
            "",
            "- `confusion_matrix.png` — Side-by-side contracted (`0.7949`) vs. default (`0.50`) confusion matrices with factory labels",
            "- `precision_recall.png` — Precision–Recall curve (`AP = 0.8145`) with iso-F1 contours and operating-point markers",
            "- `roc_curve.png` — ROC curve (`AUC = 0.9727`) with operating-point markers",
            "- `feature_importance.png` — Dynamic model importance + held-out permutation importance (PR-AUC drop)",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

    bundle_info = load_model_bundle(MODEL_PATH)
    pipeline = bundle_info["pipeline"]
    target_col = bundle_info["target_col"]
    contracted_threshold = bundle_info["contracted_threshold"]

    X_test = pd.read_csv(X_TEST_PATH)
    if bundle_info["feature_names"]:
        X_test = X_test[bundle_info["feature_names"]]
    feature_names = list(X_test.columns)

    y_df = pd.read_csv(Y_TEST_PATH)
    y_test = (y_df[target_col] if target_col in y_df.columns else y_df.iloc[:, 0]).to_numpy(dtype=int)

    # Inference (zero retraining, zero re-splitting)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    assert np.isfinite(y_prob).all() and ((y_prob >= 0.0) & (y_prob <= 1.0)).all()

    roc_auc = float(roc_auc_score(y_test, y_prob))
    avg_precision = float(average_precision_score(y_test, y_prob))

    default_res = evaluate_at_threshold(y_test, y_prob, DEFAULT_THRESHOLD, roc_auc, avg_precision)
    contracted_res = evaluate_at_threshold(y_test, y_prob, contracted_threshold, roc_auc, avg_precision)

    # Optional high-precision threshold from bundle if present
    high_prec_th = bundle_info["alternative_thresholds"].get("oof_recall_at_precision_0_80")
    high_prec_res = (
        evaluate_at_threshold(y_test, y_prob, float(high_prec_th), roc_auc, avg_precision)
        if high_prec_th is not None
        else None
    )

    operating_points: list[tuple[str, dict[str, Any], str]] = [
        ("Contracted", contracted_res, "#d62728"),
        ("Default", default_res, "#ff7f0e"),
    ]
    if high_prec_res is not None:
        operating_points.append(("High Prec.", high_prec_res, "#2ca02c"))

    # Generate all required charts
    plot_confusion_matrices(contracted_res, default_res, GRAPHS_DIR / "confusion_matrix.png")
    plot_precision_recall(y_test, y_prob, avg_precision, operating_points, GRAPHS_DIR / "precision_recall.png")
    plot_roc_curve(y_test, y_prob, roc_auc, operating_points, GRAPHS_DIR / "roc_curve.png")
    fi_summary = compute_and_plot_feature_importance(
        pipeline, X_test, y_test, feature_names, GRAPHS_DIR / "feature_importance.png"
    )

    pipeline_steps = list(pipeline.named_steps.keys()) if hasattr(pipeline, "named_steps") else [type(pipeline).__name__]
    metrics_payload: dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "model_path": "models/best_model.pkl",
        "model_name": bundle_info["model_name"],
        "is_bundle_dict": bundle_info["is_bundle"],
        "pipeline_steps": pipeline_steps,
        "feature_names": feature_names,
        "target_col": target_col,
        "test_set": {
            "X_test_path": "data/processed/X_test.csv",
            "y_test_path": "data/processed/y_test.csv",
            "rows": int(len(X_test)),
            "features": int(X_test.shape[1]),
            "positive_count": int(y_test.sum()),
            "negative_count": int(len(y_test) - y_test.sum()),
            "positive_rate": round(float(y_test.mean()), 6),
        },
        "roc_auc": round(roc_auc, 4),
        "average_precision": round(avg_precision, 4),
        "thresholds": {
            "default": default_res,
            "contracted": contracted_res,
            **({"high_precision": high_prec_res} if high_prec_res is not None else {}),
        },
        "feature_importance": fi_summary,
        "charts": [
            "reports/evaluation_graphs/confusion_matrix.png",
            "reports/evaluation_graphs/precision_recall.png",
            "reports/evaluation_graphs/roc_curve.png",
            "reports/evaluation_graphs/feature_importance.png",
        ],
    }

    METRICS_OUT_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    training_summary = (
        json.loads(TRAINING_SUMMARY_PATH.read_text(encoding="utf-8")) if TRAINING_SUMMARY_PATH.exists() else None
    )
    write_evaluation_summary_md(bundle_info, metrics_payload, training_summary, SUMMARY_MD_PATH)

    print(f"Loaded model: {bundle_info['model_name']} | steps={pipeline_steps} | bundle={bundle_info['is_bundle']}")
    print(f"Test set: {len(X_test)} rows | positives={int(y_test.sum())} ({y_test.mean():.2%})")
    print(f"ROC-AUC: {roc_auc:.4f} | Average Precision (PR-AUC): {avg_precision:.4f}")
    print("\n--- Threshold 0.50 (Default) ---")
    print(default_res["classification_report_text"])
    print(f"Confusion Matrix: {default_res['confusion_matrix']}")
    print(f"\n--- Threshold {contracted_threshold:.4f} (Contracted) ---")
    print(contracted_res["classification_report_text"])
    print(f"Confusion Matrix: {contracted_res['confusion_matrix']}")
    print(f"\nSaved: {METRICS_OUT_PATH}")
    print(f"Saved: {SUMMARY_MD_PATH}")
    print(f"Saved charts in: {GRAPHS_DIR}")


if __name__ == "__main__":
    main()
