from src.models.baseline_model import SupportCallsBaseline
from src.models.knn_model import run_knn_search
from src.models.tree_model import run_decision_tree_search


def train_models(X_train, X_val, y_train, y_val,
                 max_depths, min_leaf_sizes, criteria,
                 neighbor_values=(5, 15, 38), knn_max_rows=12000):
    """Fit three classifiers and collect their validation probabilities."""
    baseline = SupportCallsBaseline(call_cutoff=5).fit(X_train, y_train)
    baseline_result = {
        "model": baseline,
        "probabilities": baseline.predict_proba(X_val)[:, 1],
    }

    knn_result = run_knn_search(
        X_train, X_val, y_train, y_val,
        neighbor_values=neighbor_values, max_train_rows=knn_max_rows,
    )
    tree_result = run_decision_tree_search(
        X_train, X_val, y_train, y_val,
        max_depths=max_depths, min_leaf_sizes=min_leaf_sizes, criteria=criteria,
    )
    return {"Baseline": baseline_result, "k-NN": knn_result,
            "Decision Tree": tree_result}
