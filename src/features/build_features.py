"""Feature engineering module."""
import pandas as pd

features = ["Age", "Gender", "Tenure", "Usage Frequency", "Support Calls",
                "Payment Delay", "Subscription Type", "Contract Length",
                "Total Spend", "Last Interaction"]

def get_medians(train_df: pd.DataFrame) -> dict:
    """Find medians for features with missing values"""
    return {
        "Support Calls": int(round(train_df["Support Calls"].median())),
        "Tenure": train_df["Tenure"].median(),
        "Last Interaction": train_df["Last Interaction"].median(),
    }

def build_features(df: pd.DataFrame, medians: dict) -> pd.DataFrame:
    df = df.copy()
    df = df.fillna(medians)

    df["Gender"] = df["Gender"].replace({
        "Male": 1,
        "Female": 0    
    })

    df["Subscription Type"] = df["Subscription Type"].replace({
        "Premium": 2,
        "Standard": 1,
        "Basic": 0    
    })

    df["Contract Length"] = df["Contract Length"].replace({
        "Annual": 2,
        "Quarterly": 1,
        "Monthly": 0
    })

    return df[features]
