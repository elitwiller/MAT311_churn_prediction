import pandas as pd

def load_dataset(file_path: str) -> pd.DataFrame:
    # Load the train and test datasets
    return pd.read_csv(file_path)

if __name__ == "__main__":
    train_df = load_dataset("data/raw/train.csv")
    test_df = load_dataset("data/raw/test.csv")
    print("Train data first five rows", train_df.head())
    print("Test data first five rows", test_df.head())
