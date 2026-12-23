
from pathlib import Path
import ast
import pandas as pd

from scipy.stats import ttest_ind, chi2_contingency


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "cleaned_movies.csv"


# ==========================================
# 2. GENRE EXTRACTION
# ==========================================

def extract_genre(value):

    try:
        genres = ast.literal_eval(value)

        if isinstance(genres, list) and genres:

            first_genre = genres[0]

            if isinstance(first_genre, dict):
                return first_genre.get("name", "Unknown")

            if isinstance(first_genre, str):
                return first_genre

        return "Unknown"

    except (ValueError, SyntaxError, TypeError, KeyError):
        return "Unknown"


# ==========================================
# 3. STATISTICAL ANALYSIS
# ==========================================

def perform_statistical_analysis():

    print("Starting Statistical Analysis...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = [
        "popularity",
        "genres",
        "success"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    # ======================================
    # 4. POPULARITY T-TEST
    # ======================================

    successful = (
        df.loc[df["success"] == 1, "popularity"]
        .dropna()
    )

    unsuccessful = (
        df.loc[df["success"] == 0, "popularity"]
        .dropna()
    )

    t_stat, p_value = ttest_ind(
        successful,
        unsuccessful,
        equal_var=False
    )

    alpha = 0.05

    print("\n========== POPULARITY T-TEST ==========")

    print("Null Hypothesis (H0):")
    print("Both groups have equal average popularity.")

    print("\nAlternative Hypothesis (H1):")
    print("Both groups have different average popularity.")

    print("\nSuccessful average popularity:",
          round(successful.mean(), 3))

    print("Unsuccessful average popularity:",
          round(unsuccessful.mean(), 3))

    print("T-statistic:", round(t_stat, 4))
    print("P-value:", round(p_value, 5))

    if p_value < alpha:
        print("\nResult: Reject H0.")
        print("A significant difference exists.")
    else:
        print("\nResult: Fail to reject H0.")
        print("No significant difference found.")

    # ======================================
    # 5. EXTRACT MAIN GENRE
    # ======================================

    df["main_genre"] = df["genres"].apply(
        extract_genre
    )

    print("\n========== GENRE DISTRIBUTION ==========")
    print(df["main_genre"].value_counts())

    # ======================================
    # 6. GENRE CHI-SQUARE TEST
    # ======================================

    contingency_table = pd.crosstab(
        df["main_genre"],
        df["success"]
    )

    chi_stat, chi_p, dof, expected = chi2_contingency(
        contingency_table
    )

    # Cramer's V effect size
    total = contingency_table.to_numpy().sum()

    rows, columns = contingency_table.shape

    cramer_v = (
        (chi_stat / (total * min(rows - 1, columns - 1))) ** 0.5
    )

    print("\n========== GENRE CHI-SQUARE TEST ==========")

    print("Null Hypothesis (H0):")
    print("Genre and movie success are independent.")

    print("\nAlternative Hypothesis (H1):")
    print("Genre and movie success are associated.")

    print("\nContingency Table:")
    print(contingency_table)

    print("\nChi-square statistic:", round(chi_stat, 4))
    print("P-value:", round(chi_p, 5))
    print("Degrees of freedom:", dof)
    print("Cramer's V:", round(cramer_v, 4))

    print(
        "Minimum expected frequency:",
        round(expected.min(), 2)
    )

    if expected.min() < 5:
        print(
            "Warning: Some expected frequencies are below 5. "
            "Interpret the Chi-Square result cautiously."
        )

    if chi_p < alpha:
        print("\nResult: Reject H0.")
        print("Genre and success have a significant association.")
    else:
        print("\nResult: Fail to reject H0.")
        print("No significant association found.")

    print("\nSignificance Level:", alpha)
    print("\nStatistical Analysis Completed!")


if __name__ == "__main__":
    perform_statistical_analysis()
