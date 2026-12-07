import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve

def plot_k_search(knn_results: pd.DataFrame):
    """Plot validation accuracy, F1, and AUC against k"""
    plt.plot(knn_results["k"], knn_results["accuracy"], marker="o", label="Accuracy")
    plt.plot(knn_results["k"], knn_results["f1"], marker="o", label="F1")
    plt.plot(knn_results["k"], knn_results["auc"], marker="o", label="AUC")
    plt.xlabel("k")
    plt.ylabel("Validation score")
    plt.title("KNN performance vs. k")
    plt.legend()
    plt.show()

def plot_confusion_matrices(y_val, y_pred_baseline, y_pred_knn, y_pred_tree):
    """Plot confusion matrices for all models"""
    conf_baseline = confusion_matrix(y_val, y_pred_baseline)
    conf_knn = confusion_matrix(y_val, y_pred_knn)
    conf_tree = confusion_matrix(y_val, y_pred_tree)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    sns.heatmap(conf_baseline, annot=True, fmt="d", cmap="Reds", ax=axes[0])
    axes[0].set_title("Baseline")

    sns.heatmap(conf_knn, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_title("KNN")

    sns.heatmap(conf_tree, annot=True, fmt="d", cmap="Greens", ax=axes[2])
    axes[2].set_title("Decision Tree")

    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.show()

def plot_performance_comparision(y_val, y_pred_baseline, y_pred_knn, y_pred_tree):
    """Create a bar chart comparing model metrics"""
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

    baseline_scores = [
        accuracy_score(y_val, y_pred_baseline),
        precision_score(y_val, y_pred_baseline, zero_division=0),
        recall_score(y_val, y_pred_baseline),
        f1_score(y_val, y_pred_baseline),
    ]
    knn_scores = [
        accuracy_score(y_val, y_pred_knn),
        precision_score(y_val, y_pred_knn),
        recall_score(y_val, y_pred_knn),
        f1_score(y_val, y_pred_knn),
    ]
    tree_scores = [
        accuracy_score(y_val, y_pred_tree),
        precision_score(y_val, y_pred_tree),
        recall_score(y_val, y_pred_tree),
        f1_score(y_val, y_pred_tree),
    ]

    df = pd.DataFrame({
        "Metric": metrics,
        "Baseline": baseline_scores,
        "KNN": knn_scores,
        "Decision Tree": tree_scores,
    })

    df.plot(x="Metric", kind="bar", figsize=(8,5))
    plt.ylim(0,1)
    plt.title("Model Performance Comparision")
    plt.tight_layout()
    plt.show()

def plot_roc_curves(y_val, base_prob, knn_prob, tree_prob):
    """Plot the ROC curves of all three models"""
    fpr_base, tpr_base, _ = roc_curve(y_val, base_prob)
    fpr_knn, tpr_knn, _ = roc_curve(y_val, knn_prob)
    fpr_tree, tpr_tree, _ = roc_curve(y_val, tree_prob)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr_base, tpr_base, label=f"Baseline (AUC = {roc_auc_score(y_val, base_prob):.3f})")
    plt.plot(fpr_knn, tpr_knn, label=f"KNN (AUC = {roc_auc_score(y_val, knn_prob):.3f})")
    plt.plot(fpr_tree, tpr_tree, label=f"Decision Tree (AUC = {roc_auc_score(y_val, tree_prob):.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random guess")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC Curves - Validation Set")
    plt.legend(loc="lower right")
    plt.show()
