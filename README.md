# 🎬 MovieIQ – Movie Revenue Analysis & Predictive Analytics

## 🚀 Live Demo

**Live Application:**  
https://movieiq-cezy2skbta6wpidk2x4xxi.streamlit.app/

**GitHub Repository:**  
https://github.com/atulsingh03959-boop/MovieIQ

## 📌 Project Overview

MovieIQ is a Data Analytics and Machine Learning project designed to analyze movie revenue, explore film industry trends, and predict whether a movie will be financially successful based on selected features.

The project uses Python, Pandas, Scikit-learn, statistical analysis, and Streamlit to provide an interactive dashboard for exploring movie performance.

## 🎯 Objectives

- Analyze movie budgets and revenues.
- Identify revenue trends across movie genres.
- Explore relationships between popularity, ratings, runtime, budget, and revenue.
- Perform statistical hypothesis testing.
- Build a Machine Learning classification model to predict movie success.
- Present insights through an interactive Streamlit dashboard.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- SciPy
- Scikit-learn
- Streamlit
- Joblib

## ✨ Project Features

### 1. Dataset Analysis
- Original and cleaned dataset.
- Dataset preview and data quality checks.
- Missing value and duplicate analysis.
- Genre and numerical feature analysis.

### 2. Movie Revenue Analysis
- Top revenue-generating movies.
- Average revenue by genre.
- Budget vs. revenue analysis.
- Popularity vs. revenue analysis.
- Runtime and rating distributions.

### 3. Statistical Analysis
- Popularity comparison using an independent samples t-test.
- Genre and movie success association using a Chi-square test.

### 4. Machine Learning
- Logistic Regression, Random Forest, and HistGradientBoosting model comparison.
- Random Forest selected as the final model.
- Train, validation, and test data evaluation.
- Confusion matrix, ROC curve, and feature importance analysis.
- Interactive movie success prediction.

### 5. Interactive Dashboard
- Movie overview and KPI metrics.
- Interactive genre, budget, and rating filters.
- Dynamic charts and visualizations.
- Business insights and recommendations.
- Model evaluation and limitations.
- Interactive movie success prediction.

## 📊 Dataset

The project uses a dataset containing **2,000 movie records**.

Main features include:

- Budget
- Revenue
- Popularity
- Runtime
- Vote Average
- Title
- Genres

**Target Variable:** Movie Success

A movie is labelled successful when:

```python
Revenue > Budget
```

**Note:** This definition is a simplified financial indicator. It does not account for marketing, distribution, production overhead, or other expenses. Therefore, it does not represent actual net profit.

## 🤖 Machine Learning Methodology

The project uses the following input features:

- Budget
- Popularity
- Runtime
- Vote Average
- Main Genre

Revenue is excluded from model input features to avoid target leakage because it is used to define the success label.

### Dataset Splitting

- Training: 60%
- Validation: 20%
- Testing: 20%

### Final Model Performance

The final Random Forest model achieved the following results:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 73.25% |
| Balanced Accuracy | 54.26% |
| ROC-AUC | 0.5461 |
| Decision Threshold | 0.55 |

The model performs better at identifying successful movies than unsuccessful movies.

Its ROC-AUC is close to 0.5, indicating weak classification discrimination. Predictions should therefore be treated as experimental estimates, not guaranteed outcomes.

## 📁 Project Structure

```text
MovieIQ/
│
├── app.py
├── data_preparation.py
├── eda.py
├── statistical_analysis.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── movies.csv
│   └── cleaned_movies.csv
│
├── models/
│   ├── movie_success_model.pkl
│   ├── decision_threshold.txt
│   └── selected_model.txt
│
└── assets/
    ├── budget_vs_revenue.png
    ├── confusion_matrix.png
    ├── correlation_heatmap.png
    ├── feature_importance.png
    ├── genre_distribution.png
    ├── roc_curve.png
    ├── success_distribution.png
    ├── model_comparison.csv
    └── model_metrics.json
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/atulsingh03959-boop/MovieIQ.git
cd MovieIQ
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment (Windows)

```powershell
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The dashboard will open in your browser, usually at:

`http://localhost:8501`

## 🔄 Project Workflow

1. Data Collection
2. Data Cleaning and Preparation
3. Exploratory Data Analysis
4. Movie Revenue Analysis
5. Business Insights
6. Statistical Testing
7. Machine Learning Model Training
8. Model Evaluation
9. Interactive Streamlit Dashboard

## ⚠️ Limitations

- The dataset contains only 2,000 movie records.
- The target classes are imbalanced.
- The model has limited ability to identify unsuccessful movies.
- ROC-AUC indicates weak predictive discrimination.
- Revenue greater than budget does not necessarily mean actual profit.
- Additional factors such as marketing costs, competition, distribution expenses, and release timing are not included.

## 📚 Key Learnings

- Data cleaning and preprocessing using Pandas.
- Exploratory Data Analysis and visualization.
- Statistical hypothesis testing using SciPy.
- Classification models using Scikit-learn.
- Model evaluation and interpretation.
- Interactive dashboard development using Streamlit.
- Building an end-to-end Data Analytics and Machine Learning project.

## 🏁 Conclusion

MovieIQ combines Data Analytics, Statistical Methods, and Machine Learning to explore movie revenue trends and estimate movie success.

It demonstrates an end-to-end data analytics workflow, from dataset preparation and exploratory analysis to statistical testing, machine learning, and interactive dashboard development.

---

**Project:** MovieIQ  
**Domain:** Data Analytics & Machine Learning  
**Tools:** Python, Pandas, Scikit-learn, SciPy, Streamlit  
**Project Type:** Academic Project Demonstration