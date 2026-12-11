"""Run data inspection, three models, validation, and submission export."""

import argparse
from pathlib import Path

from src.data.load_data import load_data
from src.data.preprocess import preprocessor
from src.data.split_data import split_data
from src.features.build_features import build_features
from src.models.evaluate_model import evaluate_models
from src.models.export_submission import export_submissions
from src.models.train_model import train_models
from src.visualization.eda import inspect_data, plot_eda
from src.visualization.performance import plot_metric_bars, plot_validation


PROJECT_DIR = Path(__file__).resolve().parent
MAX_DEPTHS = range(10, 20, 2)
MIN_LEAF_SIZES = range(100, 250, 50)
CRITERIA = ["gini"]
K_VALUES = [5, 15, 38]
KNN_MAX_TRAIN_ROWS = 12000


def main():
    parser = argparse.ArgumentParser(description="MAT 311 customer churn experiment")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data/raw")
    args = parser.parse_args()

    print("[1/5] Loading and inspecting train.csv and test.csv")
    train_raw, test_raw = load_data(args.data_dir)
    inspect_data(train_raw, test_raw)

    print("[2/5] Preparing features and making EDA figures")
    X_full, y_full, X_test, test_ids = build_features(train_raw, test_raw)
    print("Model features:", X_full.columns.tolist())
    plot_eda(train_raw, preprocessor(train_raw), PROJECT_DIR / "figures")

    print("[3/5] Splitting 70/30 and training three models")
    X_train, X_val, y_train, y_val = split_data(X_full, y_full)
    models = train_models(
        X_train, X_val, y_train, y_val, MAX_DEPTHS, MIN_LEAF_SIZES,
        CRITERIA, neighbor_values=K_VALUES, knn_max_rows=KNN_MAX_TRAIN_ROWS,
    )
    print("k-NN settings compared:")
    print(models["k-NN"]["results"].to_string(index=False))
    print("Decision Tree top settings:")
    print(models["Decision Tree"]["results"].head(10).to_string(index=False))

    print("[4/5] Evaluating on the same held-out validation rows")
    scores = evaluate_models(y_val, models)
    print(scores.round(5).to_string())
    plot_validation(y_val, models, PROJECT_DIR / "figures")
    plot_metric_bars(scores, PROJECT_DIR / "figures")

    print("[5/5] Refitting and saving three verified submission files")
    export_submissions(
        X_full, y_full, X_test, test_ids, models, PROJECT_DIR / "submissions"
    )
    print("Done.")


if __name__ == "__main__":
    main()
