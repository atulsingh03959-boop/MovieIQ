from pathlib import Path
import ast
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import ttest_ind, chi2_contingency


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "cleaned_movies.csv"

MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

MODEL_FILE = MODEL_DIR / "movie_success_model.pkl"
THRESHOLD_FILE = MODEL_DIR / "decision_threshold.txt"
MODEL_NAME_FILE = MODEL_DIR / "selected_model.txt"

METRICS_FILE = ASSETS_DIR / "model_metrics.json"
COMPARISON_FILE = ASSETS_DIR / "model_comparison.csv"

CONFUSION_FILE = ASSETS_DIR / "confusion_matrix.png"
ROC_FILE = ASSETS_DIR / "roc_curve.png"
IMPORTANCE_FILE = ASSETS_DIR / "feature_importance.png"


# ==================================================
# 2. PAGE CONFIGURATION AND STYLE
# ==================================================

st.set_page_config(
    page_title="MovieIQ | Film Revenue & Success Analytics",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #E50914;
    margin-bottom: 0;
}
.sub-title {
    font-size: 17px;
    color: #A0A0A0;
    margin-top: 0;
}
.section-note {
    color: #999999;
    font-size: 14px;
}
div[data-testid="stMetric"] {
    background-color: rgba(128,128,128,0.08);
    padding: 15px;
    border-radius: 10px;
    border: 1px solid rgba(128,128,128,0.15);
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def extract_genres(value):
    """Convert list, dictionary, or text genre values into a list of names."""
    if isinstance(value, list):
        raw_genres = value
    elif value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
        return []
    else:
        text_value = str(value).strip()
        if not text_value:
            return []
        try:
            raw_genres = ast.literal_eval(text_value)
        except (ValueError, SyntaxError):
            raw_genres = [part.strip() for part in text_value.split(",")]

    if isinstance(raw_genres, (str, dict)):
        raw_genres = [raw_genres]

    names = []
    for item in raw_genres:
        if isinstance(item, dict):
            name = item.get("name")
            if name:
                names.append(str(name).strip())
        elif isinstance(item, str) and item.strip():
            names.append(item.strip())

    # Remove duplicate genre labels while preserving order.
    return list(dict.fromkeys(name for name in names if name))


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)

    required_columns = [
        "budget", "revenue", "popularity",
        "runtime", "vote_average"
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing)
        )

    for column in required_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if "genres" in df.columns:
        df["genre_list"] = df["genres"].apply(extract_genres)
    elif "genre_list" in df.columns:
        df["genre_list"] = df["genre_list"].apply(extract_genres)
    else:
        df["genre_list"] = [[] for _ in range(len(df))]

    df["main_genre"] = df["genre_list"].apply(
        lambda genres: genres[0] if genres else "Unknown"
    )

    if "title" not in df.columns:
        df["title"] = [f"Movie {i + 1}" for i in range(len(df))]
    df["title"] = df["title"].fillna("Untitled").astype(str)

    # Keep the target consistent with the project's stated definition.
    df["success"] = (df["revenue"] > df["budget"]).astype(int)

    return df


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_FILE)
    threshold = float(THRESHOLD_FILE.read_text(encoding="utf-8").strip())
    model_name = (
        MODEL_NAME_FILE.read_text(encoding="utf-8").strip()
        if MODEL_NAME_FILE.exists()
        else "Random Forest"
    )
    return model, threshold, model_name


@st.cache_data
def load_metrics():
    if METRICS_FILE.exists():
        with open(METRICS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    return None


@st.cache_data
def load_comparison():
    if COMPARISON_FILE.exists():
        return pd.read_csv(COMPARISON_FILE)
    return None


def show_image(image_path, caption):
    if image_path.exists():
        st.image(str(image_path), caption=caption, width="stretch")
    else:
        st.info(f"{caption} is not available. Train the model to generate it.")


def money_format(value):
    """Compact currency display; dataset currency is not specified."""
    if pd.isna(value):
        return "N/A"
    return f"{value:,.0f}"


def build_filtered_data(data, genres, budget_range, rating_range):
    result = data.copy()

    if genres:
        include_unknown = "Unknown" in genres
        selected_real_genres = [
            genre for genre in genres if genre != "Unknown"
        ]

        result = result[
            result["genre_list"].apply(
                lambda items: (
                    any(genre in selected_real_genres for genre in items)
                    or (include_unknown and len(items) == 0)
                )
            )
        ]

    result = result[
        result["budget"].between(
            budget_range[0], budget_range[1], inclusive="both"
        )
        & result["vote_average"].between(
            rating_range[0], rating_range[1], inclusive="both"
        )
    ]

    return result


# ==================================================
# 4. LOAD AND VALIDATE PROJECT FILES
# ==================================================

st.markdown(
    '<p class="main-title">🎬 MovieIQ</p>',
    unsafe_allow_html=True
)
st.markdown(
    '<p class="sub-title">Movie Revenue Analysis & Predictive Analytics</p>',
    unsafe_allow_html=True
)
st.write(
    "Explore movie revenue, budget, popularity, ratings and genres. "
    "Understand historical business patterns and estimate movie success "
    "using Machine Learning."
)

if not DATA_FILE.exists():
    st.error(f"Dataset not found: {DATA_FILE}")
    st.info("Place cleaned_movies.csv inside the project's data folder.")
    st.stop()

try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()

if df.empty:
    st.error("Dataset is empty.")
    st.stop()

# Model files are required for the prediction section, but the revenue
# analysis dashboard can still open if they are unavailable.
model = None
threshold = 0.5
model_name = "Model unavailable"
model_error = None

if MODEL_FILE.exists() and THRESHOLD_FILE.exists():
    try:
        model, threshold, model_name = load_model()
    except Exception as error:
        model_error = str(error)
else:
    model_error = "Model file or decision threshold file is missing."

metrics = load_metrics()
comparison_df = load_comparison()


# ==================================================
# 5. SIDEBAR FILTERS
# ==================================================

st.sidebar.title("🎬 MovieIQ Controls")
st.sidebar.header("Dashboard Filters")

all_genres = sorted({
    genre
    for genres in df["genre_list"]
    for genre in genres
    if genre and str(genre).strip()
})

# Include movies that do not have a genre
if df["genre_list"].apply(lambda x: len(x) == 0).any():
    all_genres.append("Unknown")

selected_genres = st.sidebar.multiselect(
    "Select Movie Genres",
    options=all_genres,
    default=all_genres
)

budget_min = float(df["budget"].min())
budget_max = float(df["budget"].max())

if budget_min == budget_max:
    budget_range = (budget_min, budget_max)
    st.sidebar.caption("Budget filter unavailable because all budgets are equal.")
else:
    budget_range = st.sidebar.slider(
        "Budget Range",
        min_value=budget_min,
        max_value=budget_max,
        value=(budget_min, budget_max),
        format="%.0f"
    )

rating_min = float(df["vote_average"].min())
rating_max = float(df["vote_average"].max())

if rating_min == rating_max:
    rating_range = (rating_min, rating_max)
else:
    rating_range = st.sidebar.slider(
        "Rating Range",
        min_value=rating_min,
        max_value=rating_max,
        value=(rating_min, rating_max),
        step=0.1
    )

filtered_df = build_filtered_data(
    df, selected_genres, budget_range, rating_range
)
st.sidebar.divider()
st.sidebar.subheader("Filter Diagnostics")

st.sidebar.write("Total Dataset:", len(df))

st.sidebar.write(
    "Movies without Genre:",
    int(df["genre_list"].apply(lambda x: len(x) == 0).sum())
)

st.sidebar.write(
    "Movies with Missing Budget:",
    int(df["budget"].isna().sum())
)

st.sidebar.write(
    "Movies with Missing Rating:",
    int(df["vote_average"].isna().sum())
)

st.sidebar.write("Filtered Movies:", len(filtered_df))

st.sidebar.metric("Filtered Movies", f"{len(filtered_df):,}")
st.sidebar.caption(
    "Revenue charts, dataset preview and descriptive insights use "
    "the selected filters. Model evaluation and statistical tests use "
    "the complete dataset."
)


# ==================================================
# CHAPTER 1 - PROJECT INTRODUCTION
# ==================================================

st.divider()
st.header("01 | Project Introduction")

st.write("""
MovieIQ is a Data Analytics and Machine Learning project designed to
help movie producers and production companies understand historical
movie performance.

The dashboard explores which movies earn the highest revenue, how
genres perform, whether budget and popularity relate to revenue, and
which factors are associated with audience ratings.
""")

intro1, intro2, intro3 = st.columns(3)
intro1.info("**Business Domain**\n\nMovie Industry Analytics")
intro2.info("**Technology**\n\nPython, Pandas, Scikit-learn")
intro3.info("**Application**\n\nInteractive Streamlit Dashboard")

st.markdown(
    "**Business objective:** Use historical movie data to support "
    "better-informed decisions about movie budgets, genres and promotion."
)
st.caption(
    "Success in the ML section is defined as revenue greater than budget. "
    "This is a simplified measure, not actual net profit."
)


# ==================================================
# CHAPTER 2 - EXECUTIVE OVERVIEW AND KPI CARDS
# ==================================================

st.divider()
st.header("02 | Executive Dashboard Overview")
st.write("Key business performance indicators for the selected movies.")

total_movies = len(filtered_df)
average_revenue = filtered_df["revenue"].mean() if total_movies else np.nan
average_budget = filtered_df["budget"].mean() if total_movies else np.nan
average_rating = filtered_df["vote_average"].mean() if total_movies else np.nan
average_popularity = filtered_df["popularity"].mean() if total_movies else np.nan

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Movies", f"{total_movies:,}")
k2.metric("Average Revenue", money_format(average_revenue))
k3.metric("Average Budget", money_format(average_budget))
k4.metric("Average Rating", f"{average_rating:.2f}" if pd.notna(average_rating) else "N/A")

successful_movies = int((filtered_df["success"] == 1).sum())
unsuccessful_movies = int((filtered_df["success"] == 0).sum())

success_rate = (
    successful_movies / total_movies * 100
    if total_movies else 0
)

unsuccessful_rate = (
    unsuccessful_movies / total_movies * 100
    if total_movies else 0
)

k5, k6, k7, k8 = st.columns(4)

k5.metric(
    "Successful Movies",
    f"{successful_movies:,}"
)

k6.metric(
    "Unsuccessful Movies",
    f"{unsuccessful_movies:,}"
)

k7.metric(
    "Success Rate",
    f"{success_rate:.1f}%"
)

k8.metric(
    "Average Popularity",
    f"{average_popularity:.2f}" if pd.notna(average_popularity) else "N/A"
)

st.metric(
    "Average Runtime",
    f"{filtered_df['runtime'].mean():.1f} min"
    if filtered_df["runtime"].notna().any() else "N/A"
)

st.caption("KPI values respond to the selected sidebar filters.")

if metrics:
    st.subheader("Machine Learning Performance Snapshot")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    m2.metric("Balanced Accuracy", f"{metrics['balanced_accuracy'] * 100:.2f}%")
    m3.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    m4.metric("Decision Threshold", f"{metrics.get('threshold', threshold):.2f}")


# ==================================================
# CHAPTER 3 - DATASET PREVIEW AND DATA QUALITY
# ==================================================

st.divider()
st.header("03 | Dataset Preview")

st.write(
    "Preview the movie records after applying the selected genre, "
    "budget and rating filters."
)

preview_columns = [
    column for column in [
        "title", "budget", "revenue", "popularity",
        "runtime", "vote_average", "main_genre", "success"
    ]
    if column in filtered_df.columns
]

if filtered_df.empty:
    st.warning("No movies match the selected filters. Adjust the sidebar filters.")
else:
    st.dataframe(
        filtered_df[preview_columns].head(100),
        hide_index=True,
        width="stretch"
    )
    st.caption(
        f"Showing up to 100 of {len(filtered_df):,} filtered records."
    )

with st.expander("View data quality summary"):
    quality1, quality2, quality3 = st.columns(3)
    duplicate_count = df.astype(str).duplicated().sum()

    quality1.metric(
       "Duplicate Rows",
        f"{int(duplicate_count):,}"
    )
    quality2.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")
    quality3.metric("Dataset Rows", f"{len(df):,}")
    st.write("Missing values by column:")
    st.dataframe(
        df.isna().sum().rename("Missing Values").to_frame(),
        width="stretch"
    )


# ==================================================
# CHAPTER 4 - MOVIE REVENUE ANALYSIS
# ==================================================

st.divider()
st.header("04 | Movie Revenue Analysis")

st.subheader("Top 10 Revenue Movies")
top_revenue = (
    filtered_df.dropna(subset=["revenue"])
    .nlargest(10, "revenue")
    .sort_values("revenue", ascending=True)
)

if not top_revenue.empty:
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=top_revenue,
        x="revenue",
        y="title",
        ax=ax
    )
    ax.set_title("Top 10 Movies by Revenue")
    ax.set_xlabel("Revenue")
    ax.set_ylabel("Movie")
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(
        top_revenue[["title", "budget", "revenue", "popularity", "vote_average"]],
        hide_index=True,
        width="stretch"
    )
else:
    st.info("No revenue records are available for the current filters.")

st.subheader("Revenue by Genre")
revenue_genres = (
    filtered_df[["genre_list", "revenue"]]
    .explode("genre_list")
    .dropna(subset=["genre_list", "revenue"])
)

if not revenue_genres.empty:
    revenue_by_genre = (
        revenue_genres.groupby("genre_list")["revenue"]
        .agg(["mean", "median", "count"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    revenue_by_genre = revenue_by_genre.rename(columns={
        "genre_list": "Genre",
        "mean": "Average Revenue",
        "median": "Median Revenue",
        "count": "Movie Count"
    })

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=revenue_by_genre.head(12),
        x="Average Revenue",
        y="Genre",
        ax=ax
    )
    ax.set_title("Average Revenue by Genre (Top 12)")
    ax.set_xlabel("Average Revenue")
    ax.set_ylabel("Genre")
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(revenue_by_genre, hide_index=True, width="stretch")
else:
    st.info("Genre revenue analysis is unavailable for the current filters.")

left, right = st.columns(2)

with left:
    st.subheader("Budget vs Revenue")
    plot_data = filtered_df.dropna(subset=["budget", "revenue"])
    if not plot_data.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.scatterplot(
            data=plot_data,
            x="budget",
            y="revenue",
            hue="success",
            palette={0: "red", 1: "green"},
            alpha=0.65,
            ax=ax
        )
        max_value = max(
            float(plot_data["budget"].max()),
            float(plot_data["revenue"].max())
        )
        ax.plot(
            [0, max_value], [0, max_value],
            linestyle="--", color="gray", label="Revenue = Budget"
        )
        ax.set_title("Budget vs Revenue")
        ax.set_xlabel("Budget")
        ax.set_ylabel("Revenue")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No budget/revenue data to plot.")

with right:
    st.subheader("Popularity vs Revenue")
    plot_data = filtered_df.dropna(subset=["popularity", "revenue"])
    if not plot_data.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.scatterplot(
            data=plot_data,
            x="popularity",
            y="revenue",
            alpha=0.65,
            ax=ax
        )
        ax.set_title("Popularity vs Revenue")
        ax.set_xlabel("Popularity")
        ax.set_ylabel("Revenue")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No popularity/revenue data to plot.")

left, right = st.columns(2)

with left:
    st.subheader("Runtime Distribution")
    runtime_data = filtered_df["runtime"].dropna()
    if not runtime_data.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.histplot(runtime_data, kde=True, ax=ax)
        ax.set_title("Movie Runtime Distribution")
        ax.set_xlabel("Runtime (minutes)")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Runtime data is unavailable.")

with right:
    st.subheader("Rating Distribution")
    rating_data = filtered_df["vote_average"].dropna()
    if not rating_data.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.histplot(rating_data, bins=20, kde=True, ax=ax)
        ax.set_title("Audience Rating Distribution")
        ax.set_xlabel("Average Rating")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Rating data is unavailable.")


# ==================================================
# CHAPTER 5 - BUSINESS INSIGHTS AND RECOMMENDATIONS
# ==================================================

st.divider()
st.header("05 | Business Insights")

if filtered_df.empty:
    st.warning("Business insights cannot be calculated because no movies match the filters.")
else:
    # Revenue leader
    highest_revenue_movie = filtered_df.loc[filtered_df["revenue"].idxmax()]
    highest_budget_movie = filtered_df.loc[filtered_df["budget"].idxmax()]

    st.subheader("Key Findings from the Selected Movies")
    st.markdown(
        f"- **Highest revenue movie:** {highest_revenue_movie['title']} "
        f"(revenue: {money_format(highest_revenue_movie['revenue'])})."
    )
    st.markdown(
        f"- **Highest budget movie:** {highest_budget_movie['title']} "
        f"(budget: {money_format(highest_budget_movie['budget'])})."
    )

    genre_insights = (
        filtered_df[["genre_list", "revenue", "vote_average", "success"]]
        .explode("genre_list")
        .dropna(subset=["genre_list"])
        .groupby("genre_list")
        .agg(
            movie_count=("revenue", "count"),
            average_revenue=("revenue", "mean"),
            average_rating=("vote_average", "mean"),
            success_rate=("success", "mean")
        )
        .reset_index()
    )

    # Avoid highlighting genres represented by only one record.
    eligible_genres = genre_insights[genre_insights["movie_count"] >= 2]

    if not eligible_genres.empty:
        best_revenue_genre = eligible_genres.loc[
            eligible_genres["average_revenue"].idxmax()
        ]
        best_rating_genre = eligible_genres.loc[
            eligible_genres["average_rating"].idxmax()
        ]
        st.markdown(
            f"- **Highest average revenue genre:** {best_revenue_genre['genre_list']} "
            f"({money_format(best_revenue_genre['average_revenue'])} average revenue, "
            f"{int(best_revenue_genre['movie_count'])} genre appearances)."
        )
        st.markdown(
            f"- **Highest average-rated genre:** {best_rating_genre['genre_list']} "
            f"(average rating: {best_rating_genre['average_rating']:.2f})."
        )

    budget_revenue_corr = filtered_df[["budget", "revenue"]].corr().iloc[0, 1]
    popularity_revenue_corr = filtered_df[["popularity", "revenue"]].corr().iloc[0, 1]

    if pd.notna(budget_revenue_corr):
        st.markdown(
            f"- **Budget and revenue correlation:** {budget_revenue_corr:.3f}."
        )
    if pd.notna(popularity_revenue_corr):
        st.markdown(
            f"- **Popularity and revenue correlation:** {popularity_revenue_corr:.3f}."
        )

    successful_share = filtered_df["success"].mean() * 100
    st.markdown(
        f"- **Movies with revenue greater than budget:** {successful_share:.1f}% "
        f"of the filtered dataset."
    )

    st.caption(
        "These findings are descriptive patterns in the available dataset. "
        "Correlation does not prove that one factor causes another."
    )

    st.subheader("Business Recommendations")
    recommendations = []

    if not eligible_genres.empty:
        recommendations.append(
            f"Study the historical performance of {best_revenue_genre['genre_list']} "
            "before making genre investment decisions; validate the pattern with "
            "a larger dataset."
        )

    if pd.notna(budget_revenue_corr) and budget_revenue_corr > 0.3:
        recommendations.append(
            "Review budget planning alongside expected revenue, but do not assume "
            "that increasing a movie budget will automatically increase revenue."
        )
    else:
        recommendations.append(
            "Avoid using production budget alone to forecast revenue. Compare "
            "movies across genres, popularity and audience ratings."
        )

    if pd.notna(popularity_revenue_corr) and popularity_revenue_corr > 0.3:
        recommendations.append(
            "Explore audience-interest and marketing strategies for movies with "
            "strong popularity signals; the observed relationship is not proof of causation."
        )
    else:
        recommendations.append(
            "Do not rely on popularity alone when estimating revenue; combine it "
            "with other movie and market information."
        )

    recommendations.extend([
        "Study successful low-budget movies to identify cost-efficient production patterns.",
        "Use audience ratings as one input when reviewing projects, not as the only investment criterion.",
        "Include marketing, distribution, competition and release timing data in future analysis."
    ])

    for recommendation in recommendations:
        st.markdown(f"- {recommendation}")


# ==================================================
# CHAPTER 6 - EXPLORATORY DATA ANALYSIS
# ==================================================

st.divider()
st.header("06 | Additional Exploratory Data Analysis")

left, right = st.columns(2)

with left:
    st.subheader("Movie Success Distribution")
    success_counts = filtered_df["success"].value_counts().reindex([0, 1], fill_value=0)
    if success_counts.sum() > 0:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.pie(
            success_counts.values,
            labels=["Unsuccessful", "Successful"],
            autopct="%1.1f%%",
            startangle=90
        )
        ax.set_title("Revenue Greater Than Budget")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No records available.")

with right:
    st.subheader("Popularity Distribution")
    popularity_data = filtered_df["popularity"].dropna()
    if not popularity_data.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.histplot(popularity_data, kde=True, ax=ax)
        ax.set_title("Movie Popularity Distribution")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Popularity data is unavailable.")

st.subheader("Success Rate by Genre")
genre_df = (
    filtered_df[["genre_list", "success"]]
    .explode("genre_list")
    .dropna(subset=["genre_list"])
)
genre_summary = (
    genre_df.groupby("genre_list")["success"]
    .agg(["count", "mean"])
    .reset_index()
)
if not genre_summary.empty:
    genre_summary["success_rate"] = genre_summary["mean"] * 100
    genre_summary = genre_summary.sort_values("success_rate", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=genre_summary,
        x="genre_list",
        y="success_rate",
        ax=ax
    )
    ax.set_title("Success Rate by Genre")
    ax.set_xlabel("Genre")
    ax.set_ylabel("Success Rate (%)")
    plt.xticks(rotation=45, ha="right")
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        genre_summary[["genre_list", "count", "success_rate"]].rename(
            columns={
                "genre_list": "Genre",
                "count": "Movie Count",
                "success_rate": "Success Rate (%)"
            }
        ),
        hide_index=True,
        width="stretch"
    )

st.subheader("Correlation Analysis")
numeric_columns = [
    "budget", "revenue", "popularity",
    "runtime", "vote_average", "success"
]
correlation = filtered_df[numeric_columns].corr()
fig, ax = plt.subplots(figsize=(9, 6))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
ax.set_title("Movie Feature Correlation")
st.pyplot(fig)
plt.close(fig)


# ==================================================
# CHAPTER 7 - STATISTICAL TESTING
# ==================================================

st.divider()
st.header("07 | Statistical Testing")
st.write(
    "Statistical tests use the complete dataset so the overall findings "
    "remain consistent when dashboard filters change."
)

successful = df.loc[df["success"] == 1, "popularity"].dropna()
unsuccessful = df.loc[df["success"] == 0, "popularity"].dropna()

if len(successful) > 1 and len(unsuccessful) > 1:
    t_stat, t_p_value = ttest_ind(successful, unsuccessful, equal_var=False)

    st.subheader("Popularity T-Test")
    a, b = st.columns(2)
    a.metric("P-Value", f"{t_p_value:.5f}")
    b.metric("T-Statistic", f"{t_stat:.4f}")

    st.write(f"Successful movie average popularity: **{successful.mean():.3f}**")
    st.write(f"Unsuccessful movie average popularity: **{unsuccessful.mean():.3f}**")

    if t_p_value < 0.05:
        st.success(
            "Reject H0: A statistically significant difference in average "
            "popularity exists between the two groups."
        )
    else:
        st.info("Fail to reject H0: No statistically significant difference was found.")

st.subheader("Genre and Movie Success Association")
full_genre_df = (
    df[["genre_list", "success"]]
    .explode("genre_list")
    .dropna(subset=["genre_list"])
)
genre_table = pd.crosstab(full_genre_df["genre_list"], full_genre_df["success"])

if genre_table.shape[0] >= 2 and genre_table.shape[1] == 2:
    chi2, chi_p_value, dof, expected = chi2_contingency(genre_table)
    n = genre_table.to_numpy().sum()
    min_dimension = min(genre_table.shape)
    cramers_v = np.sqrt(chi2 / (n * (min_dimension - 1)))

    a, b, c = st.columns(3)
    a.metric("Chi-Square P-Value", f"{chi_p_value:.5f}")
    b.metric("Chi-Square Statistic", f"{chi2:.4f}")
    c.metric("Cramer's V", f"{cramers_v:.4f}")

    if chi_p_value < 0.05:
        st.success("A statistically significant association was found.")
    else:
        st.info("No statistically significant association was found.")

st.caption("Statistical significance is evaluated at the 0.05 significance level.")


# ==================================================
# CHAPTER 8 - MACHINE LEARNING METHODOLOGY
# ==================================================

st.divider()
st.header("08 | Machine Learning Methodology")
st.write("""
The project compares three classification algorithms. Random Forest
is retained as the final model to meet the project assignment requirement.
""")

w1, w2, w3 = st.columns(3)
w1.info("**Training Set**\n\n1,200 movies (60%)")
w2.info("**Validation Set**\n\n400 movies (20%)")
w3.info("**Testing Set**\n\n400 movies (20%)")

st.subheader("Model Comparison")
if comparison_df is not None:
    st.dataframe(comparison_df, hide_index=True, width="stretch")
    if {
        "Model", "Validation Balanced Accuracy"
    }.issubset(comparison_df.columns):
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.barplot(
            data=comparison_df,
            x="Model",
            y="Validation Balanced Accuracy",
            ax=ax
        )
        ax.set_title("Validation Balanced Accuracy Comparison")
        ax.set_ylabel("Balanced Accuracy")
        ax.set_ylim(0, 1)
        plt.xticks(rotation=15)
        st.pyplot(fig)
        plt.close(fig)
else:
    st.warning("Model comparison file not found.")

st.subheader("Feature Importance")
show_image(IMPORTANCE_FILE, "Permutation Feature Importance")
st.caption(
    "Popularity was the most useful feature in the current validation analysis."
)


# ==================================================
# CHAPTER 9 - INTERACTIVE MOVIE PREDICTION
# ==================================================

st.divider()
st.header("09 | Interactive Movie Prediction")

if model is None:
    st.warning(
        "Prediction is unavailable because the trained model could not be loaded. "
        f"Details: {model_error}"
    )
else:
    st.write(f"Final Model: **{model_name}**")
    st.write(f"Decision Threshold: **{threshold:.2f}**")
    st.warning(
        "The model has weak test performance. Predictions are experimental "
        "estimates and should not be treated as guaranteed outcomes."
    )

    with st.form("movie_prediction_form"):
        st.subheader("Enter Movie Details")
        col1, col2 = st.columns(2)

        with col1:
            prediction_budget = st.number_input(
                "Movie Budget", min_value=0.0, value=100.0, step=10.0
            )
            prediction_popularity = st.number_input(
                "Popularity", min_value=0.0, value=50.0, step=1.0
            )
            prediction_runtime = st.number_input(
                "Runtime (minutes)", min_value=1.0, value=120.0, step=1.0
            )

        with col2:
            prediction_vote = st.number_input(
                "Average Vote", min_value=0.0, max_value=10.0,
                value=6.0, step=0.1
            )
            prediction_genre = st.selectbox(
                "Movie Genre", options=all_genres if all_genres else ["Unknown"]
            )

        predict_button = st.form_submit_button("Predict Movie Success")

    if predict_button:
        input_data = pd.DataFrame([{
            "budget": prediction_budget,
            "popularity": prediction_popularity,
            "runtime": prediction_runtime,
            "vote_average": prediction_vote,
            "main_genre": prediction_genre
        }])

        try:
            probabilities = model.predict_proba(input_data)[0]
            classes = list(model.classes_)
            success_index = classes.index(1)
            success_probability = float(probabilities[success_index])

            st.subheader("Prediction Result")
            if success_probability >= threshold:
                st.success("Prediction: Successful Movie 🎬")
            else:
                st.error("Prediction: Unsuccessful Movie")

            st.metric(
                "Estimated Success Probability",
                f"{success_probability * 100:.2f}%"
            )
            st.progress(success_probability)
            st.caption(
                "This is the model's estimated probability, not a guarantee."
            )
        except Exception as error:
            st.error(f"Prediction error: {error}")


# ==================================================
# CHAPTER 10 - MODEL EVALUATION AND LIMITATIONS
# ==================================================

st.divider()
st.header("10 | Model Evaluation and Limitations")

if metrics:
    st.subheader("Test Performance")
    e1, e2, e3 = st.columns(3)
    e1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    e2.metric("Balanced Accuracy", f"{metrics['balanced_accuracy'] * 100:.2f}%")
    e3.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

    st.subheader("Confusion Matrix")
    show_image(CONFUSION_FILE, "Random Forest Test Confusion Matrix")

    st.subheader("ROC Curve")
    show_image(ROC_FILE, "Random Forest Test ROC Curve")

    st.subheader("Class-wise Performance")
    metric_keys = [
        "unsuccessful_precision", "unsuccessful_recall", "unsuccessful_f1",
        "successful_precision", "successful_recall", "successful_f1"
    ]
    if all(key in metrics for key in metric_keys):
        class_metrics = pd.DataFrame({
            "Metric": ["Precision", "Recall", "F1-Score"],
            "Unsuccessful": [
                metrics["unsuccessful_precision"],
                metrics["unsuccessful_recall"],
                metrics["unsuccessful_f1"]
            ],
            "Successful": [
                metrics["successful_precision"],
                metrics["successful_recall"],
                metrics["successful_f1"]
            ]
        })
        st.dataframe(class_metrics, hide_index=True, width="stretch")
    else:
        st.info("Class-wise metrics are not present in model_metrics.json.")
else:
    st.warning("Model metrics file not found. Please train the model.")

st.subheader("Project Limitations")
st.markdown("""
- The dataset contains only 2,000 movies.
- The dataset is imbalanced: successful movies are more common.
- The model has limited ability to identify unsuccessful movies.
- The test ROC-AUC is close to 0.5, indicating weak discrimination.
- Marketing expenses, distribution costs, audience trends and competition
  are not included.
- The success label compares revenue with budget; it does not represent
  actual net profit.
""")

if metrics and metrics.get("unsuccessful_recall", 1) < 0.50:
    st.warning(
        "The model has difficulty identifying unsuccessful movies. "
        "More data and further model improvements are needed."
    )


# ==================================================
# CHAPTER 11 - WORKFLOW AND CONCLUSION
# ==================================================

st.divider()
st.header("11 | Project Workflow, Conclusion and Learning")

st.write("The MovieIQ project follows this workflow:")
st.markdown("""
1. **Data Collection:** Load the historical movie dataset.
2. **Data Cleaning:** Check missing values, duplicates and data types.
3. **Exploratory Analysis:** Explore revenue, budget, popularity, ratings and genres.
4. **Business Analysis:** Identify revenue patterns and practical recommendations.
5. **Statistical Testing:** Test popularity and genre relationships.
6. **Model Training:** Train and compare classification algorithms.
7. **Model Evaluation:** Evaluate accuracy, balanced accuracy and ROC-AUC.
8. **Deployment:** Build an interactive Streamlit dashboard.
""")

st.code(
    "Dataset → Data Cleaning → EDA → Revenue Analysis → Business Insights "
    "→ Statistical Testing → Model Training → Evaluation → Streamlit Dashboard",
    language="text"
)

st.subheader("Key Learnings")
st.markdown("""
- Data cleaning and preprocessing using Pandas.
- Data visualization using Matplotlib and Seaborn.
- Business analysis using revenue, budget and genre comparisons.
- Statistical testing using SciPy.
- Classification using Scikit-learn.
- Model evaluation using multiple performance metrics.
- Building interactive dashboards using Streamlit.
""")

st.success(
    "MovieIQ dashboard updated with Movie Revenue Analysis, business insights, "
    "recommendations and the existing Machine Learning workflow."
)


# ==================================================
# FOOTER
# ==================================================

st.divider()
st.caption(
    "MovieIQ | Movie Revenue Analysis & Predictive Analytics | "
    "Python • Pandas • Scikit-learn • Streamlit"
)
st.caption(
    "Academic project demonstration. Revenue is shown in the dataset's "
    "original units/currency. Correlation does not imply causation. "
    "Model predictions are experimental."
)
