import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler


def load_and_clean_data(filepath: str = "data/creditcard.csv") -> pd.DataFrame:
    """Load the dataset and remove missing values and duplicate rows."""
    df = pd.read_csv(filepath)

    # Drop exact duplicate transactions to prevent train-test data leakage
    df = df.drop_duplicates().reset_index(drop=True)

    # Safety check: drop rows with missing values if any exist
    if df.isnull().sum().sum() > 0:
        df = df.dropna().reset_index(drop=True)

    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split features and target using stratified sampling to preserve fraud ratio."""
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # stratify=y keeps the exact same % of fraud cases in both train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    return X_train, X_test, y_train, y_test


def get_preprocessor() -> ColumnTransformer:
    """
    Create a preprocessing transformer that scales only Time and Amount.
    V1-V28 are already PCA-transformed and centered.
    """
    return ColumnTransformer(
        transformers=[
            ("scale_time_amount", StandardScaler(), ["Time", "Amount"])
        ],
        remainder="passthrough"  # Keep V1-V28 unchanged
    )


if __name__ == "__main__":
    df_clean = load_and_clean_data()
    X_train, X_test, y_train, y_test = split_data(df_clean)

    print(f"Clean dataset shape: {df_clean.shape}")
    print(f"X_train shape: {X_train.shape} | Fraud count: {y_train.sum()} ({y_train.mean()*100:.4f}%)")
    print(f"X_test shape:  {X_test.shape} | Fraud count: {y_test.sum()} ({y_test.mean()*100:.4f}%)")