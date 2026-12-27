"""Inspect the AI4I 2020 dataset, separate features from target, and perform a stratified train/test split."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i+2020+predictive+maintenance+dataset (1).zip"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ID_COLS = ["UDI", "Product ID"]
CATEGORICAL_COLS = ["Type"]
NUMERICAL_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
LEAKAGE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
TARGET_COL = "Machine failure"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_raw_dataset(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_files = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_files:
            raise FileNotFoundError(f"No CSV file found inside {zip_path}")
        with zf.open(csv_files[0]) as fh:
            return pd.read_csv(fh)


def inspect_dataset(df: pd.DataFrame) -> None:
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")

    print("\nColumn roles:")
    print(f"  Identifiers (dropped):      {ID_COLS}")
    print(f"  Categorical features:       {CATEGORICAL_COLS}")
    print(f"  Numerical features:         {NUMERICAL_COLS}")
    print(f"  Leakage / failure modes:    {LEAKAGE_COLS} (excluded from X)")
    print(f"  Target:                     {TARGET_COL}")

    prefix_matches = (df["Product ID"].str[0] == df["Type"]).all()
    print(f"\nProduct ID prefix always matches Type: {prefix_matches}")

    print("\nDtypes and unique counts:")
    summary = pd.DataFrame({"dtype": df.dtypes.astype(str), "n_unique": df.nunique(), "missing": df.isna().sum()})
    print(summary.to_string())

    print("\nCategorical value counts (Type):")
    print(df["Type"].value_counts().to_string())

    print(f"\nTarget distribution ({TARGET_COL}):")
    counts = df[TARGET_COL].value_counts().sort_index()
    props = df[TARGET_COL].value_counts(normalize=True).sort_index()
    print(pd.DataFrame({"count": counts, "proportion": props.round(4)}).to_string())

    print("\nFailure mode anomaly check:")
    any_mode = df[LEAKAGE_COLS].sum(axis=1) > 0
    print(f"  Mode=1 & Machine failure=1: {int((any_mode & (df[TARGET_COL] == 1)).sum())}")
    print(f"  Mode=1 & Machine failure=0: {int((any_mode & (df[TARGET_COL] == 0)).sum())} (RNF-only cases)")
    print(f"  Mode=0 & Machine failure=1: {int((~any_mode & (df[TARGET_COL] == 1)).sum())}")


def main() -> None:
    df = load_raw_dataset(RAW_ZIP_PATH)
    inspect_dataset(df)

    # Verify all columns are explicitly accounted for.
    expected_cols = set(ID_COLS + CATEGORICAL_COLS + NUMERICAL_COLS + LEAKAGE_COLS + [TARGET_COL])
    if set(df.columns) != expected_cols:
        raise ValueError(f"Column mismatch. Found={list(df.columns)}, Expected={sorted(expected_cols)}")

    feature_cols = CATEGORICAL_COLS + NUMERICAL_COLS
    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()

    # Stratified split BEFORE any encoding, scaling, or resampling (e.g. SMOTENC).
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    assert len(set(X_train.index).intersection(set(X_test.index))) == 0, "Train/test index leakage detected!"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
    y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    metadata = {
        "source_zip": str(RAW_ZIP_PATH.relative_to(PROJECT_ROOT)),
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "id_cols_dropped": ID_COLS,
        "leakage_cols_dropped": LEAKAGE_COLS,
        "target_col": TARGET_COL,
        "feature_cols": feature_cols,
        "categorical_cols": CATEGORICAL_COLS,
        "categorical_feature_indices": [feature_cols.index(c) for c in CATEGORICAL_COLS],
        "numerical_cols": NUMERICAL_COLS,
        "type_ordinal_order": ["L", "M", "H"],
        "split": {
            "method": "stratified_train_test_split",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positive_count": int(y_train.sum()),
            "train_positive_rate": round(float(y_train.mean()), 6),
            "test_positive_count": int(y_test.sum()),
            "test_positive_rate": round(float(y_test.mean()), 6),
        },
    }
    metadata_path = PROCESSED_DIR / "feature_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nStratified train/test split (before resampling):")
    print(f"  X_train: {X_train.shape} | y_train: {y_train.shape} | positives: {int(y_train.sum())} ({y_train.mean():.4%})")
    print(f"  X_test:  {X_test.shape} | y_test:  {y_test.shape} | positives: {int(y_test.sum())} ({y_test.mean():.4%})")
    print("\nType distribution across splits (proportion):")
    type_df = pd.DataFrame(
        {
            "train": X_train["Type"].value_counts(normalize=True).round(4),
            "test": X_test["Type"].value_counts(normalize=True).round(4),
        }
    )
    print(type_df.to_string())
    print(f"\nSaved split files and metadata to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
