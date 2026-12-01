"""
Day 42 - Encoding and Scaling
Reusable preprocessing workflow for Customer Churn Prediction.

Update DATA_PATH before running. The target column must be named "Churn".
The pipeline is fitted on training data only to prevent data leakage.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("cleaned_customer_churn.csv")
TARGET = "Churn"
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Review these lists against the actual dataset and business meaning.
IDENTIFIER_COLUMNS = [
    "CustomerID", "Customer_ID", "customer_id", "ID", "id"
]
# Remove only columns that directly reveal the outcome or are created after churn.
LEAKAGE_COLUMNS = [
    "ChurnDate", "CancellationDate", "CancellationReason",
    "AccountClosedDate", "PostChurnStatus"
]

def encode_binary_target(series: pd.Series) -> pd.Series:
    """Convert common churn labels into 0/1. 1 means churn."""
    if pd.api.types.is_numeric_dtype(series):
        values = set(series.dropna().unique())
        if values.issubset({0, 1}):
            return series.astype("Int64")
    normalized = series.astype("string").str.strip().str.lower()
    mapping = {
        "yes": 1, "no": 0, "true": 1, "false": 0,
        "1": 1, "0": 0, "churn": 1, "not churn": 0,
        "churned": 1, "retained": 0, "left": 1, "stayed": 0
    }
    result = normalized.map(mapping)
    unknown = normalized[normalized.notna() & result.isna()].unique().tolist()
    if unknown:
        raise ValueError(
            f"Unrecognized Churn labels: {unknown}. "
            "Update the mapping after inspecting df['Churn'].value_counts()."
        )
    return result.astype("Int64")

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH.resolve()}. "
            "Place cleaned_customer_churn.csv beside this script or update DATA_PATH."
        )

    # sep=None supports comma-, tab-, or semicolon-delimited text files.
    df = pd.read_csv(DATA_PATH, sep=None, engine="python")
    df.columns = df.columns.astype(str).str.strip()

    if TARGET not in df.columns:
        raise ValueError(
            f"'{TARGET}' column not found. Detected columns: {df.columns.tolist()}"
        )

    # Rows with a missing target cannot be used for supervised training.
    df = df.dropna(subset=[TARGET]).copy()
    y = encode_binary_target(df[TARGET]).astype(int)

    # Remove target, identifiers and known post-outcome/leakage fields.
    drop_candidates = IDENTIFIER_COLUMNS + LEAKAGE_COLUMNS
    columns_to_drop = [c for c in drop_candidates if c in df.columns]
    X = df.drop(columns=[TARGET] + columns_to_drop)

    if X.shape[1] == 0:
        raise ValueError("No predictor columns remain after removing target/IDs/leakage.")

    # Convert numeric-looking object columns only when all non-missing values parse.
    for col in X.select_dtypes(include=["object", "string"]).columns:
        converted = pd.to_numeric(X[col], errors="coerce")
        original_non_missing = X[col].notna().sum()
        if original_non_missing and converted.notna().sum() == original_non_missing:
            X[col] = converted

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # IMPORTANT: fit only on X_train; transform X_test using learned train statistics.
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()
    print("Rows:", len(df))
    print("Removed columns:", columns_to_drop)
    print("Numeric features:", numeric_features)
    print("Categorical features:", categorical_features)
    print("Processed train shape:", X_train_processed.shape)
    print("Processed test shape:", X_test_processed.shape)
    print("Target distribution (0=No churn, 1=Churn):")
    print(y.value_counts(normalize=True).sort_index())

    # Save transformed arrays and target splits for the next training step.
    from scipy import sparse
    if sparse.issparse(X_train_processed):
        sparse.save_npz("X_train_preprocessed.npz", X_train_processed)
        sparse.save_npz("X_test_preprocessed.npz", X_test_processed)
    else:
        pd.DataFrame(X_train_processed, columns=feature_names).to_csv(
            "X_train_preprocessed.csv", index=False
        )
        pd.DataFrame(X_test_processed, columns=feature_names).to_csv(
            "X_test_preprocessed.csv", index=False
        )
    y_train.to_csv("y_train.csv", index=False, header=["Churn"])
    y_test.to_csv("y_test.csv", index=False, header=["Churn"])

    # Persist the fitted preprocessing pipeline for consistent future transforms.
    import joblib
    joblib.dump(preprocessor, "preprocessor.joblib")
    print("Saved preprocessed data, target splits, and preprocessor.joblib")

if __name__ == "__main__":
    main()
