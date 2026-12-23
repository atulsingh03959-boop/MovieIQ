
from pathlib import Path
import ast
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    roc_curve,
    classification_report,
    confusion_matrix
)
from sklearn.inspection import permutation_importance


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "cleaned_movies.csv"
MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. GENRE EXTRACTION
# ==========================================

def extract_genre(value):
    try:
        genres = ast.literal_eval(value)

        if isinstance(genres, list) and genres:
            return genres[0]["name"]

        return "Unknown"

    except (ValueError, SyntaxError, TypeError, KeyError, IndexError):
        return "Unknown"


# ==========================================
# 3. PREPROCESSING FUNCTION
# ==========================================

numeric_features = [
    "budget",
    "popularity",
    "runtime",
    "vote_average"
]

categorical_features = ["main_genre"]


def create_preprocessor(scale_numeric=False):

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("genre", categorical_pipeline, categorical_features)
        ]
    )


# ==========================================
# 4. TRAINING FUNCTION
# ==========================================

def train_model():

    print("\nStarting MovieIQ Model Comparison...")

    # --------------------------------------
    # LOAD DATA
    # --------------------------------------

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = [
        "budget",
        "popularity",
        "runtime",
        "vote_average",
        "genres",
        "success"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df["main_genre"] = df["genres"].apply(extract_genre)

    features = [
        "budget",
        "popularity",
        "runtime",
        "vote_average",
        "main_genre"
    ]

    X = df[features]
    y = df["success"].astype(int)

    print("\nDataset Shape:", df.shape)

    print("\nSuccess Distribution:")
    print(y.value_counts())

    # --------------------------------------
    # TRAIN / VALIDATION / TEST SPLIT
    # --------------------------------------

    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.25,
        random_state=42,
        stratify=y_temp
    )

    print("\n========== DATA SPLIT ==========")

    print("Training:", len(X_train))
    print("Validation:", len(X_val))
    print("Testing:", len(X_test))

    # --------------------------------------
    # DEFINE THREE MODELS
    # --------------------------------------

    models = {

        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", create_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=42,
                        class_weight="balanced",
                        n_jobs=-1
                    )
                )
            ]
        ),

        "Logistic Regression": Pipeline(
            steps=[
                (
                    "preprocessor",
                    create_preprocessor(scale_numeric=True)
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42
                    )
                )
            ]
        ),

        "HistGradientBoosting": Pipeline(
            steps=[
                ("preprocessor", create_preprocessor()),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=150,
                        learning_rate=0.08,
                        max_leaf_nodes=15,
                        class_weight="balanced",
                        random_state=42
                    )
                )
            ]
        )
    }

    # --------------------------------------
    # TRAIN AND COMPARE MODELS
    # --------------------------------------

    thresholds = [
        0.30, 0.35, 0.40, 0.45, 0.50,
        0.55, 0.60, 0.65, 0.70, 0.75
    ]

    comparison_results = []
    trained_models = {}

    print("\n========== MODEL COMPARISON ==========")

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        trained_models[name] = model

        val_probabilities = model.predict_proba(X_val)[:, 1]

        val_auc = roc_auc_score(
            y_val,
            val_probabilities
        )

        best_threshold = 0.50
        best_balanced_accuracy = -1

        for threshold in thresholds:

            predictions = (
                val_probabilities >= threshold
            ).astype(int)

            score = balanced_accuracy_score(
                y_val,
                predictions
            )

            if score > best_balanced_accuracy:
                best_balanced_accuracy = score
                best_threshold = threshold

        comparison_results.append({
            "Model": name,
            "Validation ROC-AUC": val_auc,
            "Validation Balanced Accuracy": best_balanced_accuracy,
            "Selected Threshold": best_threshold
        })

        print("Validation ROC-AUC:", round(val_auc, 4))

        print(
            "Best Validation Balanced Accuracy:",
            round(best_balanced_accuracy * 100, 2), "%"
        )

        print("Selected Threshold:", best_threshold)

    # --------------------------------------
    # MODEL COMPARISON TABLE
    # --------------------------------------

    comparison_df = pd.DataFrame(
        comparison_results
    ).sort_values(
        by="Validation Balanced Accuracy",
        ascending=False
    ).reset_index(drop=True)

    print("\n========== FINAL MODEL COMPARISON ==========")
    print(comparison_df.to_string(index=False))

    comparison_df.to_csv(
        ASSETS_DIR / "model_comparison.csv",
        index=False
    )

    # --------------------------------------
    # SELECT RANDOM FOREST
    # --------------------------------------

    best_model_name = "Random Forest"

    rf_result = comparison_df[
        comparison_df["Model"] == best_model_name
    ].iloc[0]

    best_threshold = float(
        rf_result["Selected Threshold"]
    )

    best_model = trained_models[best_model_name]

    print("\nSelected Model:", best_model_name)
    print("Selected Threshold:", best_threshold)

    # --------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------

    print("\n========== FINAL TEST RESULTS ==========")

    test_probabilities = best_model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        test_predictions
    )

    roc_auc = roc_auc_score(
        y_test,
        test_probabilities
    )

    print("Selected Model:", best_model_name)
    print("Threshold:", best_threshold)

    print("Test Accuracy:", round(accuracy * 100, 2), "%")

    print(
        "Test Balanced Accuracy:",
        round(balanced_accuracy * 100, 2), "%"
    )

    print("Test ROC-AUC:", round(roc_auc, 4))

    # --------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------

    report = classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["Unsuccessful", "Successful"],
        output_dict=True,
        zero_division=0
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            test_predictions,
            labels=[0, 1],
            target_names=["Unsuccessful", "Successful"],
            zero_division=0
        )
    )

    # --------------------------------------
    # SAVE MODEL METRICS JSON
    # --------------------------------------

    metrics = {
        "model": best_model_name,
        "threshold": float(best_threshold),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "roc_auc": float(roc_auc),

        "unsuccessful_precision": float(
            report["Unsuccessful"]["precision"]
        ),

        "unsuccessful_recall": float(
            report["Unsuccessful"]["recall"]
        ),

        "unsuccessful_f1": float(
            report["Unsuccessful"]["f1-score"]
        ),

        "successful_precision": float(
            report["Successful"]["precision"]
        ),

        "successful_recall": float(
            report["Successful"]["recall"]
        ),

        "successful_f1": float(
            report["Successful"]["f1-score"]
        )
    }

    metrics_file = ASSETS_DIR / "model_metrics.json"

    metrics_file.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    print("\nModel metrics saved:", metrics_file)

    # --------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------

    cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Unsuccessful", "Successful"],
        yticklabels=["Unsuccessful", "Successful"]
    )

    plt.title(f"{best_model_name} - Test Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        ASSETS_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    # --------------------------------------
    # ROC CURVE
    # --------------------------------------

    fpr, tpr, roc_thresholds = roc_curve(
        y_test,
        test_probabilities
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"{best_model_name} (AUC = {roc_auc:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Random Forest - ROC Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        ASSETS_DIR / "roc_curve.png",
        dpi=150
    )

    plt.close()

    print("\nROC curve saved:", ASSETS_DIR / "roc_curve.png")

    # --------------------------------------
    # PERMUTATION FEATURE IMPORTANCE
    # --------------------------------------

    print("\nCalculating Feature Importance...")

    importance_result = permutation_importance(
        best_model,
        X_val,
        y_val,
        scoring="balanced_accuracy",
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": X_val.columns,
        "Importance": importance_result.importances_mean
    }).sort_values(
        by="Importance",
        ascending=False
    )

    print("\nFeature Importance:")
    print(importance_df.to_string(index=False))

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature"
    )

    plt.title("Permutation Feature Importance")
    plt.tight_layout()

    plt.savefig(
        ASSETS_DIR / "feature_importance.png",
        dpi=150
    )

    plt.close()

    # --------------------------------------
    # SAVE MODEL AND THRESHOLD
    # --------------------------------------

    model_path = MODEL_DIR / "movie_success_model.pkl"

    threshold_path = MODEL_DIR / "decision_threshold.txt"

    joblib.dump(best_model, model_path)

    threshold_path.write_text(
        str(best_threshold),
        encoding="utf-8"
    )

    (MODEL_DIR / "selected_model.txt").write_text(
        best_model_name,
        encoding="utf-8"
    )

    # --------------------------------------
    # FINAL SAVE SUMMARY
    # --------------------------------------

    print("\n========== SAVING COMPLETED ==========")

    print("Model:", model_path)
    print("Threshold:", threshold_path)
    print("Selected Model:", best_model_name)

    print("Comparison:", ASSETS_DIR / "model_comparison.csv")
    print("Metrics:", metrics_file)
    print("Confusion Matrix:", ASSETS_DIR / "confusion_matrix.png")
    print("ROC Curve:", ASSETS_DIR / "roc_curve.png")
    print("Feature Importance:", ASSETS_DIR / "feature_importance.png")

    print("\nMovieIQ Model Training Completed!")


if __name__ == "__main__":
    train_model()
