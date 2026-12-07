import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

def scale_features(X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame):
    """Standardize features"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    return X_train_scaled, X_val_scaled

def train_knn_model(X_train_scaled, y_train: pd.Series, k: int) -> KNeighborsClassifier:
    """Train a KNN classifier with k neighbors on scaled data"""
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    return model

def search_best_k(X_train_scaled, y_train: pd.Series, X_val_scaled, y_val: pd.Series, k_values: list):
    """Try list of k neighbors on validation data - find best k"""
    knn_results = []

    for k in k_values:
        knn_k = train_knn_model(X_train_scaled, y_train, k)

        k_pred = knn_k.predict(X_val_scaled)
        k_prob = knn_k.predict_proba(X_val_scaled)[:, 1]

        knn_results.append([k,
            accuracy_score(y_val, k_pred),
            f1_score(y_val, k_pred),
            roc_auc_score(y_val, k_prob)]
        )

    knn_results = pd.DataFrame(knn_results, columns=["k", "accuracy", "f1", "auc"])
    best_k = int(knn_results.loc[knn_results["auc"].idxmax(), "k"])

    return knn_results, best_k