import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def plot_validation(y_val, model_results, figures_dir):
    """Save three confusion matrices and all three ROC curves in one figure."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, result) in zip(axes, model_results.items()):
        predictions = (result["probabilities"] >= 0.5).astype(int)
        matrix = confusion_matrix(y_val, predictions, labels=[0, 1])
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                    ax=ax, xticklabels=["0", "1"], yticklabels=["0", "1"])
        ax.set(title=name, xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrices.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, result in model_results.items():
        probabilities = result["probabilities"]
        fpr, tpr, _ = roc_curve(y_val, probabilities)
        auc = roc_auc_score(y_val, probabilities)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random ranking")
    ax.set(title="Validation ROC Curves", xlabel="False Positive Rate",
           ylabel="True Positive Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "validation_roc.png", dpi=130)
    plt.close(fig)


def plot_metric_bars(score_table, figures_dir):
    """Adapt the class metric bar chart to compare all three classifiers."""
    columns = ["accuracy", "precision", "recall", "specificity", "f1"]
    ax = score_table[columns].T.plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set(title="Validation Performance Comparison", ylabel="Score", ylim=(0, 1))
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(figures_dir / "performance_metrics.png", dpi=130)
    plt.close(fig)
