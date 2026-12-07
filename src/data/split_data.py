import os
import pandas as pd
from sklearn.model_selection import train_test_split
from .load_data import load_dataset

def split_dataset(
    df: pd.DataFrame,
    val_frac: float = 0.3,
    seed: int = 123,
    target: str = "Churn",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Split the labeled df into train and validation sets
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be between 0 and 1")

    train_df, val_df = train_test_split(
        df, test_size=val_frac, random_state=seed, stratify=df[target]
    )

    return train_df, val_df

if __name__ == "__main__":
    df = load_dataset("data/processed/train_clean.csv")

    train, val = split_dataset(df)

    os.makedirs("data/processed", exist_ok=True)
    train.to_csv("data/processed/train_split.csv", index=False)
    val.to_csv("data/processed/validation_split.csv", index=False)

    print("Train and validation splits saved to data/processed")
