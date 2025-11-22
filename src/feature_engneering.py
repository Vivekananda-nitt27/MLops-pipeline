import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
import logging
import yaml

# ---------------- LOGGING SETUP ---------------- #
os.makedirs("logs", exist_ok=True)

logger = logging.getLogger("feature_engineering")
logger.setLevel(logging.DEBUG)

formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
console_handler.setLevel(logging.DEBUG)

file_handler = logging.FileHandler("logs/feature_engineering.log")
file_handler.setFormatter(formatter)
file_handler.setLevel(logging.DEBUG)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

# ----------------- FUNCTIONS ------------------- #

def load_params(params_path: str) -> dict:
    """Load parameters from YAML."""
    try:
        with open(params_path, "r") as f:
            params = yaml.safe_load(f)
        logger.debug("Parameters retrieved from %s", params_path)
        return params
    except Exception:
        logger.exception("Error loading params.yaml")
        raise


def load_data(file_path: str) -> pd.DataFrame:
    """Load CSV safely."""
    try:
        df = pd.read_csv(file_path)
        df.fillna("", inplace=True)
        logger.debug("Loaded data from %s", file_path)
        return df
    except Exception:
        logger.exception("Unexpected error occurred while loading the data")
        raise


def apply_tfidf(train_data: pd.DataFrame, test_data: pd.DataFrame, max_features: int):
    """Apply TF-IDF vectorization."""
    try:
        vectorizer = TfidfVectorizer(max_features=max_features)

        X_train = train_data["text"].values
        y_train = train_data["target"].values

        X_test = test_data["text"].values
        y_test = test_data["target"].values

        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        train_df = pd.DataFrame(X_train_vec.toarray())
        train_df["label"] = y_train

        test_df = pd.DataFrame(X_test_vec.toarray())
        test_df["label"] = y_test

        logger.debug("TF-IDF transformation completed")
        return train_df, test_df

    except Exception:
        logger.exception("Error during TF-IDF transformation")
        raise


def save_data(df: pd.DataFrame, file_path: str):
    """Save dataframe to CSV."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        df.to_csv(file_path, index=False)
        logger.debug("Saved data to %s", file_path)
    except Exception:
        logger.exception("Error saving processed file")
        raise


# -------------------- MAIN --------------------- #

def main():
    try:
        # Load parameters
        params = load_params("params.yaml")
        max_features = params["feature_engineering"]["max_features"]

        # Load correct raw dataset paths
        train_data = load_data("./data/raw/train.csv")
        test_data = load_data("./data/raw/test.csv")

        # Apply TF-IDF
        train_df, test_df = apply_tfidf(train_data, test_data, max_features)

        # Save processed files
        save_data(train_df, "./data/processed/train_tfidf.csv")
        save_data(test_df, "./data/processed/test_tfidf.csv")

    except Exception:
        logger.exception("Failed to complete the feature engineering process")


if __name__ == "__main__":
    main()
