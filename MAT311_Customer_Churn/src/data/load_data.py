from pathlib import Path

import pandas as pd


def load_data(data_dir):
    """Read the provided Kaggle CSVs and check the columns needed by the project."""
    data_dir = Path(data_dir)
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    for path in (train_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path.resolve()}")

    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path)
    required = {"CustomerID", "Support Calls", "Last Due Date", "Last Payment Date"}
    for name, frame in (("train.csv", train_raw), ("test.csv", test_raw)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        if frame["CustomerID"].isna().any() or frame["CustomerID"].duplicated().any():
            raise ValueError(f"{name} must have unique, nonmissing CustomerID values.")
    if "Churn" not in train_raw or "Churn" in test_raw:
        raise ValueError("Churn must appear in train.csv, but not in test.csv.")
    return train_raw, test_raw
