import pandas as pd

from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)


def evaluate_models(y_val, model_results):
    """Evaluate all three classifiers on the identical reserved validation rows."""
    rows = []
    for name, result in model_results.items():
        probabilities = result["probabilities"]
        predictions = (probabilities >= 0.5).astype(int)
        cm = confusion_matrix(y_val, predictions, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        rows.append({
            "model": name,
            "roc_auc": roc_auc_score(y_val, probabilities),
            "accuracy": accuracy_score(y_val, predictions),
            "precision": precision_score(y_val, predictions, zero_division=0),
            "recall": recall_score(y_val, predictions, zero_division=0),
            "specificity": tn / (tn + fp),
            "f1": f1_score(y_val, predictions, zero_division=0),
        })
        print(f"{name} confusion matrix [[TN, FP], [FN, TP]]:")
        print(cm)
    return pd.DataFrame(rows).set_index("model")
