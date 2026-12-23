
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "cleaned_movies.csv"
ASSETS_DIR = BASE_DIR / "assets"

ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def perform_eda():

    print("Starting Exploratory Data Analysis...")

    # Load cleaned dataset
    df = pd.read_csv(DATA_FILE)

    print("\nDataset Information")
    print("-------------------")
    print(df.info())

    print("\nStatistical Summary")
    print(df.describe())

    # 1. Genre Distribution
    plt.figure(figsize=(10, 6))

    genre_counts = (
        df["genres"]
        .str.split(",")
        .explode()
        .str.strip()
        .value_counts()
        .head(10)
    )

    sns.barplot(
        x=genre_counts.values,
        y=genre_counts.index
    )

    plt.title("Top 10 Movie Genres")
    plt.xlabel("Number of Movies")
    plt.ylabel("Genre")
    plt.tight_layout()

    plt.savefig(ASSETS_DIR / "genre_distribution.png")
    plt.close()

    # 2. Budget vs Revenue
    plt.figure(figsize=(8, 6))

    sns.scatterplot(
        data=df,
        x="budget",
        y="revenue",
        hue="success"
    )

    plt.title("Movie Budget vs Revenue")
    plt.xlabel("Budget")
    plt.ylabel("Revenue")
    plt.tight_layout()

    plt.savefig(ASSETS_DIR / "budget_vs_revenue.png")
    plt.close()

    # 3. Success Distribution
    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="success"
    )

    plt.title("Successful vs Unsuccessful Movies")
    plt.xlabel("Success (0 = No, 1 = Yes)")
    plt.ylabel("Number of Movies")
    plt.tight_layout()

    plt.savefig(ASSETS_DIR / "success_distribution.png")
    plt.close()

    # 4. Correlation Heatmap
    plt.figure(figsize=(8, 6))

    numeric_df = df.select_dtypes(include="number")

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Movie Dataset Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(ASSETS_DIR / "correlation_heatmap.png")
    plt.close()

    print("\nEDA completed successfully!")
    print("Graphs saved in assets folder.")


if __name__ == "__main__":
    perform_eda()
