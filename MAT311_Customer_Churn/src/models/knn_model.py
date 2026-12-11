import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def sample_knn_training(X, y, max_rows=12000):
    """Choose a reproducible stratified training sample for the slower k-NN model."""
    if max_rows < 1:
        raise ValueError("max_rows must be positive.")
    if len(X) <= max_rows:
        return X, y
    X_sample, _, y_sample, _ = train_test_split(
        X, y, train_size=max_rows, random_state=42, stratify=y
    )
    return X_sample, y_sample


def make_knn_pipeline(X, n_neighbors):
    """Impute and scale numeric data, and one-hot encode categorical data."""
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(exclude="number").columns.tolist()
    transformer = ColumnTransformer([
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
        ), numeric_cols),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), categorical_cols),
    ])
    return Pipeline([
        ("preprocessor", transformer),
        ("knn", KNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=1)),
    ])


def run_knn_search(X_train, X_val, y_train, y_val,
                   neighbor_values=(5, 15, 38), max_train_rows=12000):
    """Try k values on the same validation rows used by the other models."""
    X_sample, y_sample = sample_knn_training(X_train, y_train, max_train_rows)
    results = []
    best = None
    for k in neighbor_values:
        model = make_knn_pipeline(X_sample, k)
        model.fit(X_sample, y_sample)
        probabilities = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, probabilities)
        results.append({"n_neighbors": k, "validation_roc_auc": auc})
        if best is None or auc > best["auc"]:
            best = {"model": model, "probabilities": probabilities, "auc": auc,
                    "n_neighbors": k, "max_train_rows": max_train_rows}
    if best is None:
        raise ValueError("Provide at least one k value.")
    best["results"] = pd.DataFrame(results).sort_values(
        "validation_roc_auc", ascending=False
    ).reset_index(drop=True)
    return best
