import os

import pandas as pd
import numpy as np
from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset
from src.data.split_data import split_dataset
from src.features.build_features import get_medians, build_features
from src.models.baseline_model import train_baseline_model, predict_baseline_model
from src.models.knn_model import scale_features, search_best_k, train_knn_model
from src.models.decision_tree_model import train_decision_tree_model
from src.visualization.eda import plot_eda, plot_correlation
from src.visualization.performance import plot_k_search, plot_confusion_matrices, plot_performance_comparision, plot_roc_curves

k_vals = []
for i in range(1, 16, 2):
    k_vals.append(i)

def main() -> None:
    """Load, clean, split data, run eda, train three models, evaluate"""

    print("Loading data...")
    raw_train = load_dataset("data/raw/train.csv")
    raw_test = load_dataset("data/raw/test.csv")

    print("Cleaning data...")
    train_clean = clean_dataset(raw_train)
    test_clean = clean_dataset(raw_test)

    print("Splitting data...")
    train_df, val_df = split_dataset(train_clean)

    print("Running eda")
    plot_eda(train_df)

    print("Building features")
    medians = get_medians(train_df)
    X_train = build_features(train_df, medians)
    X_val = build_features(val_df, medians)
    X_test = build_features(test_clean, medians)
    y_train = train_df["Churn"]
    y_val = val_df["Churn"]

    corr_df = X_train.copy()
    corr_df["Churn"] = y_train
    plot_correlation(corr_df)

    print("Training baseline model...")
    p_churn_low, p_churn_high = train_baseline_model(X_train, y_train)
    base_pred, base_prob = predict_baseline_model(X_val, p_churn_low, p_churn_high)

    print("Training KNN model...")
    print("Searching for best k...")
    X_train_scaled, X_val_scaled = scale_features(X_train, X_val)
    knn_results, best_k = search_best_k(X_train_scaled, y_train, X_val_scaled, y_val, k_vals)

    #print(knn_results.round(4))
    print("Best k:", best_k)
    plot_k_search(knn_results)

    print("Training KNN model with found best k:", best_k)
    knn = train_knn_model(X_train_scaled, y_train, best_k)
    knn_pred = knn.predict(X_val_scaled)
    knn_prob = knn.predict_proba(X_val_scaled)[:, 1]

    print("Training decision tree model...")
    tree = train_decision_tree_model(X_train, y_train)
    tree_pred = tree.predict(X_val)
    tree_prob = tree.predict_proba(X_val)[:, 1]

    print("Evaluating models...")
    plot_confusion_matrices(y_val, base_pred, knn_pred, tree_pred)
    plot_performance_comparision(y_val, base_pred, knn_pred, tree_pred)
    plot_roc_curves(y_val, base_pred, knn_pred, tree_pred)

    print("Kaggle submission csv...")
    submission = pd.DataFrame({
        "CustomerID": test_clean["CustomerID"],
        "Churn": tree.predict_proba(X_test)[:, 1]
    })

    submission.to_csv("data/processed/submission.csv", index=False)

    print("Done. Submission saved to data/processed/submission.csv")


if __name__ == "__main__":
    main()
