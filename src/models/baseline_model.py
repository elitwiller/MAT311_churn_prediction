import pandas as pd

def train_baseline_model(X_train: pd.DataFrame, y_train: pd.Series, threshold: int = 15):
    """Train a model that predicts churn when usage Frequency < threshold (15 default)"""
    p_churn_low = y_train[X_train["Usage Frequency"] < threshold].mean()
    p_churn_high = y_train[X_train["Usage Frequency"] >= threshold].mean()

    return p_churn_low, p_churn_high


def predict_baseline_model(X: pd.DataFrame, p_churn_low: float, p_churn_high: float, threshold: int = 15):
    """Predict baseline model churn with usage frequency rule above"""
    base_pred = []
    base_prob = []
    for indx, row in X.iterrows():
        if row["Usage Frequency"] < threshold:
            base_pred.append(1)
            base_prob.append(p_churn_low)
        else:
            base_pred.append(0)
            base_prob.append(p_churn_high)

    return base_pred, base_prob