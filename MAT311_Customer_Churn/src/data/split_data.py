from sklearn.model_selection import train_test_split


def split_data(X_full, y_full):
    """Reserve the same 30% of labeled rows for every model."""
    return train_test_split(
        X_full, y_full, test_size=0.30, random_state=42, stratify=y_full
    )
