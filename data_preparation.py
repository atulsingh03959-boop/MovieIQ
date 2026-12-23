
from pathlib import Path
import pandas as pd

# Project folder location
BASE_DIR = Path(__file__).resolve().parent

# Input and output file paths
INPUT_FILE = BASE_DIR / "data" / "movies.csv"
OUTPUT_FILE = BASE_DIR / "data" / "cleaned_movies.csv"


def prepare_data():

    print("Starting MovieIQ Data Preparation...")

    # Check whether dataset exists
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    # Load raw dataset
    df = pd.read_csv(INPUT_FILE)

    print("Original dataset shape:", df.shape)

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Required columns
    required_columns = [
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average",
        "title",
        "genres"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Convert numeric columns
    numeric_columns = [
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    # Remove rows with invalid budget or revenue
    df = df.dropna(subset=["budget", "revenue"])

    # Remove invalid financial values
    df = df[
        (df["budget"] > 0) &
        (df["revenue"] >= 0)
    ].copy()

    # Fill missing numeric values
    for col in numeric_columns:
        if col not in ["budget", "revenue"]:
            df[col] = df[col].fillna(
                df[col].median()
            )

    # Fill missing text values
    df["title"] = df["title"].fillna("Unknown")
    df["genres"] = df["genres"].fillna("Unknown")

    # Create target column
    df["success"] = (
        df["revenue"] > df["budget"]
    ).astype(int)

    # Save cleaned dataset
    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nData preparation completed!")
    print("Cleaned dataset shape:", df.shape)
    print("Successful movies:", df["success"].sum())
    print("Unsuccessful movies:", (df["success"] == 0).sum())
    print("Saved file:", OUTPUT_FILE)


if __name__ == "__main__":
    prepare_data()
