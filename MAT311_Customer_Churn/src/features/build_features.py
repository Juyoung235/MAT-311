from src.data.preprocess import preprocessor


DROP_COLUMNS = [
    "CustomerID", "Customer Status", "Payment Delay",
    "Last Due Date", "Last Payment Date", "Churn",
]


def build_features(train_raw, test_raw):
    """Use the same ordered predictors in train, validation, and Kaggle test."""
    train_clean = preprocessor(train_raw)
    test_clean = preprocessor(test_raw)
    X_full = train_clean.drop(columns=DROP_COLUMNS)
    y_full = train_clean["Churn"]
    X_test = test_clean[X_full.columns].copy()
    test_ids = test_raw["CustomerID"].copy()
    if X_full.columns.tolist() != X_test.columns.tolist():
        raise ValueError("The train and test feature orders do not match.")
    return X_full, y_full, X_test, test_ids
