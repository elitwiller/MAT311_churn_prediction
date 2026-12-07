import os
import pandas as pd
from .load_data import load_dataset

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    # Clean dataset
    df = df.copy()

    df["Support Calls"] = pd.to_numeric(df["Support Calls"].replace({
        "none": 0
    }), errors="coerce")

    last_payment = pd.to_datetime(df["Last Payment Date"], format="%m-%d")
    last_due = pd.to_datetime(df["Last Due Date"], format="%m-%d")
    df["Payment Delay"] = (last_payment - last_due).dt.days

    return df

if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)

    split_list = ["train", "test"]
    for split_item in split_list:
        raw = load_dataset(f"data/raw/{split_item}.csv")
        cleaned = clean_dataset(raw)
        processed_path = f"data/processed/{split_item}_clean.csv"
        cleaned.to_csv(processed_path, index=False)
        print(f"Cleaned {split_item} data saved to {processed_path}")
