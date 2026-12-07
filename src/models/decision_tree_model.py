import pandas as pd
from sklearn.tree import DecisionTreeClassifier

def train_decision_tree_model(X_train: pd.DataFrame, y_train: pd.Series) -> DecisionTreeClassifier:
    """Train and return a Decision Tree Classifier for churn"""
    tree = DecisionTreeClassifier(max_depth=12, min_samples_leaf=100, random_state=123)
    tree.fit(X_train, y_train)

    return tree