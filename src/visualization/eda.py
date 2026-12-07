import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def plot_eda(df: pd.DataFrame):
    """Create exploratory plots"""
    sns.countplot(data=df, x="Churn")
    plt.title("Churn Count")
    plt.show()

    no_churn = df[df["Churn"] == 0]
    churn = df[df["Churn"] == 1]

    col_label_list = [
        ("Usage Frequency", "Usage Frequency"),
        ("Payment Delay", "Payment Delay (days)"),
        ("Total Spend", "Total Spend"),
    ]
    for col, label in col_label_list:
        plt.hist([no_churn[col], churn[col]], bins=20, label=["No churn", "Churn"])
        plt.xlabel(label)
        plt.ylabel("Number of customers")
        plt.title(f"{col}: churn vs. no churn")
        plt.legend()
        plt.show()
        
def plot_correlation(df: pd.DataFrame):
    corr = df.corr()

    plt.figure(figsize=(8,6))
    sns.heatmap(corr, annot=True, fmt=".2f", center=0)
    plt.title("Correlation of numeric features with churn")
    plt.show()

if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.features.build_features import get_medians, build_features

    train = load_dataset("data/processed/train_split.csv")

    plot_eda(train)

    medians = get_medians(train)
    features = build_features(train, medians)
    features["Churn"] = train["Churn"]
    
    plot_correlation(features)
