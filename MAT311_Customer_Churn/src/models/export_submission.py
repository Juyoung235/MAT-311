from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.models.baseline_model import SupportCallsBaseline
from src.models.knn_model import sample_knn_training


def _save_probabilities(path, test_ids, probabilities):
    """Write a submission and read it back to check the row order and values."""
    frame = pd.DataFrame({
        "CustomerID": test_ids.to_numpy(),
        "Churn": probabilities,
    })
    frame.to_csv(path, index=False)
    saved = pd.read_csv(path)
    if (saved.columns.tolist() != ["CustomerID", "Churn"]
            or len(saved) != len(test_ids)
            or not saved["CustomerID"].equals(test_ids.reset_index(drop=True))
            or not np.allclose(saved["Churn"].to_numpy(), probabilities)
            or not saved["Churn"].between(0, 1).all()):
        raise ValueError(f"The saved submission failed verification: {path}")
    print(f"Saved and checked {len(saved)} rows: {path.resolve()}")
    return path


def export_submissions(X_full, y_full, X_test, test_ids, model_results,
                       output_dir):
    """Refit the selected models using labeled rows and export three CSVs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    baseline = SupportCallsBaseline(call_cutoff=5).fit(X_full, y_full)
    saved_paths.append(_save_probabilities(
        output_dir / "submission_baseline.csv", test_ids,
        baseline.predict_proba(X_test)[:, 1],
    ))

    best_knn = model_results["k-NN"]
    X_sample, y_sample = sample_knn_training(
        X_full, y_full, best_knn["max_train_rows"]
    )
    knn = clone(best_knn["model"]).fit(X_sample, y_sample)
    saved_paths.append(_save_probabilities(
        output_dir / "submission_knn.csv", test_ids,
        knn.predict_proba(X_test)[:, 1],
    ))

    best_tree = model_results["Decision Tree"]
    settings = best_tree["settings"]
    tree = Pipeline([
        ("preprocessor", clone(best_tree["feature_transformer"])),
        ("tree", DecisionTreeClassifier(**settings, random_state=42)),
    ]).fit(X_full, y_full)
    tree_path = output_dir / (
        f"submission_tree_date_gap_depth{settings['max_depth']}"
        f"_leaf{settings['min_samples_leaf']}_{settings['criterion']}.csv"
    )
    saved_paths.append(_save_probabilities(
        tree_path, test_ids, tree.predict_proba(X_test)[:, 1]
    ))
    return saved_paths
