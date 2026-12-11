import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def inspect_data(train_raw, test_raw):
    """Print shape, data types, missingness, and train/test label differences."""
    print("Training shape:", train_raw.shape)
    print("Kaggle test shape:", test_raw.shape)
    print("Training columns only:", sorted(set(train_raw) - set(test_raw)))
    print("Training preview:")
    print(train_raw.head().to_string(index=False))
    print("Training dtypes and missing values:")
    train_raw.info()
    print(train_raw.describe().round(2).to_string())
    missing = pd.DataFrame({
        "train_missing_percent": train_raw.isna().mean() * 100,
        "test_missing_percent": test_raw.isna().mean() * 100,
    })
    print("Train/test missingness comparison:")
    print(missing.round(2).to_string())
    print("Customer Status versus Churn (training):")
    print(pd.crosstab(train_raw["Customer Status"], train_raw["Churn"]))
    print("Customer Status (Kaggle test):")
    print(test_raw["Customer Status"].value_counts().to_string())
    print("Payment Delay missing rate by Churn (training):")
    print(train_raw.groupby("Churn")["Payment Delay"].apply(
        lambda column: column.isna().mean()
    ).round(3).to_string())


def plot_eda(train_raw, train_clean, figures_dir):
    """Adapt the class countplot and histplot examples to customer churn."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.countplot(data=train_raw, x="Churn", ax=axes[0])
    axes[0].set_title("Training Churn Counts")
    sns.histplot(data=train_raw, x="Age", hue="Churn", bins=24,
                 stat="density", common_norm=False, element="step", ax=axes[1])
    axes[1].set_title("Age Distribution by Churn")
    fig.tight_layout()
    fig.savefig(figures_dir / "churn_and_age.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.countplot(data=train_raw, x="Contract Length", hue="Churn", ax=axes[0])
    axes[0].set_title("Contract Length by Churn")
    sns.histplot(data=train_clean, x="Days After Due", hue="Churn", bins=31,
                 stat="density", common_norm=False, element="step", ax=axes[1])
    axes[1].set_title("Payment Gap by Churn")
    fig.tight_layout()
    fig.savefig(figures_dir / "contract_and_payment_gap.png", dpi=130)
    plt.close(fig)
