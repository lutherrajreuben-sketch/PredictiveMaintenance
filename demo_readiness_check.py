"""Demo-readiness check for app.py across all 7 pages, thresholds, contract, and charts."""

import json
import pathlib
import warnings
from streamlit.testing.v1 import AppTest

ROOT = pathlib.Path(r"E:\predictive_maintenance")
APP_PATH = str(ROOT / "app.py")

PAGES = [
    "Overview",
    "Predict Machine Failure",
    "Model Performance",
    "Feature Importance",
    "Model Building",
    "Hyperparameter Tuning",
    "Synthetic Data",
]

checks = []


def check(name: str, cond: bool, detail: str = "") -> None:
    checks.append((name, bool(cond), detail))
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" - {detail}" if detail else ""))


with warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter("always")
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()

# 1. Verify all 7 pages render with zero exceptions and zero missing-file errors/warnings
for page in PAGES:
    at.sidebar.radio[0].set_value(page).run()
    has_exc = bool(at.exception)
    err_msgs = [e.value for e in at.error]
    warn_msgs = [w.value for w in at.warning]
    ok = (not has_exc) and len(err_msgs) == 0 and len(warn_msgs) == 0
    detail = f"exc={len(at.exception)} err={len(err_msgs)} warn={len(warn_msgs)}"
    if not ok:
        detail += f" | errors={err_msgs} warns={warn_msgs}"
    check(f"page:{page}", ok, detail)

# 2. Verify Predict Machine Failure defaults, presets, thresholds & MODEL_CONTRACT match
at.sidebar.radio[0].set_value("Predict Machine Failure").run()
check("predict:default_threshold", abs(at.slider[0].value - 0.7949) < 1e-4, f"slider={at.slider[0].value}")

# Switch to High-Risk Sample
hr_btn = [b for b in at.button if "High-Risk" in b.label][0]
hr_btn.click().run()
hr_banner = any("HIGH FAILURE RISK" in m.value for m in at.markdown)
hr_prob = [m.value for m in at.markdown if "Failure Probability" in m.value][0]
check("predict:high_risk_preset", not at.exception and hr_banner, "HIGH FAILURE RISK banner shown")

# Switch thresholds on High-Risk Sample: 0.50 -> 0.8391 -> 0.7949
for label_substr, exp_th in [("0.50", 0.50), ("0.8391", 0.8391), ("0.7949", 0.7949)]:
    btn = [b for b in at.button if label_substr in b.label][0]
    btn.click().run()
    check(f"predict:threshold_{label_substr}", not at.exception and abs(at.slider[0].value - exp_th) < 1e-4, f"slider={at.slider[0].value:.4f}")

# Switch to Normal Sample
norm_btn = [b for b in at.button if "Normal Sample" in b.label][0]
norm_btn.click().run()
norm_banner = any("NORMAL OPERATION" in m.value for m in at.markdown)
check("predict:normal_preset", not at.exception and norm_banner, "NORMAL OPERATION banner shown")

# Verify contract alignment in app.py source + bundle
import joblib
contract_md = (ROOT / "models/MODEL_CONTRACT.md").read_text(encoding="utf-8")
app_src = (ROOT / "app.py").read_text(encoding="utf-8")
bundle = joblib.load(ROOT / "models/best_model.pkl")
exp_features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
contract_ok = (
    isinstance(bundle, dict)
    and "pipeline" in bundle
    and bundle["feature_names"] == exp_features
    and abs(float(bundle["threshold"]) - 0.7949) < 1e-6
    and 'loaded["pipeline"]' in app_src
    and 'bundle["pipeline"]' in contract_md
)
check("contract:schema_and_bundle_api", contract_ok, f"features={len(bundle['feature_names'])}, th={bundle['threshold']}")

# 3. Verify Model Performance and Feature Importance load metrics + display all 4 PNGs
expected_graphs = [
    "confusion_matrix.png",
    "precision_recall.png",
    "roc_curve.png",
    "feature_importance.png",
]
for g in expected_graphs:
    p = ROOT / "reports/evaluation_graphs" / g
    check(f"graph_file:{g}", p.exists() and p.stat().st_size > 0, f"{p.stat().st_size:,} bytes")

at.sidebar.radio[0].set_value("Model Performance").run()
perf_imgs = at.get("image")
perf_tables = len(at.dataframe)
check("page:Model Performance:charts_and_data", len(perf_imgs) == 3 and perf_tables >= 1 and not at.warning, f"images={len(perf_imgs)} tables={perf_tables}")

at.sidebar.radio[0].set_value("Feature Importance").run()
fi_imgs = at.get("image")
fi_tables = len(at.dataframe)
check("page:Feature Importance:charts_and_data", len(fi_imgs) == 1 and fi_tables >= 1 and not at.warning, f"images={len(fi_imgs)} tables={fi_tables}")

# Check for ScriptRunContext warnings captured in Python warnings module
src_warns = [str(w.message) for w in caught_warnings if "ScriptRunContext" in str(w.message)]
check("warnings:no_python_ScriptRunContext", len(src_warns) == 0, f"python_warnings={len(src_warns)}")

passed = sum(1 for _, ok, _ in checks if ok)
print(f"\nSUMMARY: {passed}/{len(checks)} checks PASSED")
if passed != len(checks):
    raise SystemExit(1)
