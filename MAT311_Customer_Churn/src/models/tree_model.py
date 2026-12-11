from itertools import product

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


def run_decision_tree_search(X_train, X_val, y_train, y_val,
                             max_depths, min_leaf_sizes, criteria):
    """Find the Decision Tree settings with the highest validation ROC AUC."""
    numeric_cols = X_train.select_dtypes(include="number").columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude="number").columns.tolist()

    # Learn imputations and missing-value indicators from training rows only.
    feature_transformer = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric_cols),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore")
        ), categorical_cols),
    ])
    train_ready = feature_transformer.fit_transform(X_train)
    val_ready = feature_transformer.transform(X_val)

    results = []
    best_auc = -1
    best_model = None
    best_settings = None
    best_probabilities = None

    for depth, leaf_size, criterion in product(max_depths, min_leaf_sizes, criteria):
        model = DecisionTreeClassifier(
            max_depth=depth,
            min_samples_leaf=leaf_size,
            criterion=criterion,
            random_state=42,
        )
        model.fit(train_ready, y_train)
        probabilities = model.predict_proba(val_ready)[:, 1]
        auc = roc_auc_score(y_val, probabilities)

        settings = {
            "max_depth": depth,
            "min_samples_leaf": leaf_size,
            "criterion": criterion,
        }
        results.append({**settings, "validation_roc_auc": auc})
        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_settings = settings
            best_probabilities = probabilities

    if best_model is None:
        raise ValueError("Provide at least one value in every settings list.")

    results_table = (
        pd.DataFrame(results)
        .sort_values("validation_roc_auc", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "settings": best_settings,
        "auc": best_auc,
        "model": best_model,
        "feature_transformer": feature_transformer,
        "probabilities": best_probabilities,
        "results": results_table,
    }
