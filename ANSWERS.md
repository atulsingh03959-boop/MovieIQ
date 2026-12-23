# MovieIQ – Assignment Answers
## Predictive Analytics on Film Success

---

# STAGE 0 – Problem Statement

### Q1. What makes a movie successful in this project?

In this project, a movie is considered successful when its revenue is greater than its budget.

The exact rule used to create the target variable is:

- Success = 1 when Revenue > Budget
- Success = 0 when Revenue <= Budget

This is a simplified definition of financial success. It does not include marketing, distribution, or other expenses.

### Q2. Why is predicting film success valuable? Name two stakeholders.

Predicting movie success can help the film industry make better decisions before investing in a movie.

Two important stakeholders are:

1. **Film Studios:** They can use predictions to evaluate financial risks and plan movie budgets.
2. **Investors:** They can use predictions to understand potential risks before investing in film projects.

### Q3. State the objective of the project and list at least three concrete steps.

The objective of MovieIQ is to analyze movie performance and develop a machine learning model that estimates whether a movie will be successful.

The main steps are:

1. Clean and prepare the movie dataset.
2. Perform exploratory data analysis to understand revenue, budget, popularity, runtime, and genres.
3. Conduct statistical tests to identify significant relationships.
4. Train and evaluate a Random Forest classification model.
5. Develop an interactive Streamlit dashboard.

### Q4. Explain why this is a classification problem and identify the target variable.

This is a classification problem because the model predicts one of two categories: successful or unsuccessful.

The target variable is `success`:

- 1 = Successful movie
- 0 = Unsuccessful movie

---

# STAGE 1 – Data Preparation

### Q1. How many rows and columns does the dataset have? Print summary statistics.

The original dataset contains:

- Rows: 2,000
- Columns: 7

The original columns are:

`budget, revenue, popularity, runtime, vote_average, title, genres`

The project uses Pandas to inspect the dataset and calculate summary statistics for numerical columns using:

```python
df.describe()
```

The dashboard also displays important numerical summaries.

### Q2. Check for missing values and zeros in budget and revenue. Why can zero values be a problem, and how will you handle them?

A zero budget or revenue can indicate missing, incomplete, or unreliable financial information.

Such records can affect revenue analysis and the success classification.

The dataset was checked for missing values, duplicate rows, and zero values in budget and revenue. The cleaned dataset contains:

- Missing cells: 0
- Duplicate rows: 0

The project uses data validation and cleaning before analysis.

### Q3. Create the target column and calculate the proportion of successful movies. Is the dataset balanced?

The target column is created using the following rule:

```python
df["success"] = (df["revenue"] > df["budget"]).astype(int)
```

Results from the cleaned dataset:

| Category | Movies | Percentage |
|---|---:|---:|
| Successful | 1,614 | 80.7% |
| Unsuccessful | 386 | 19.3% |
| Total | 2,000 | 100% |

The dataset is imbalanced because successful movies are much more common than unsuccessful movies.

### Q4. How will you process the genres column?

The genres column can contain multiple genres for a single movie.

I processed the genre information into usable lists and extracted a primary genre for filtering and analysis.

This makes it easier to:

- Filter movies by genre.
- Count genre frequency.
- Compare revenue across genres.
- Analyze movie success by genre.

---

# STAGE 2 – Exploratory Data Analysis

### Q1. Plot Budget vs Revenue. Describe the relationship.

A scatter plot was created to examine the relationship between movie budgets and revenues.

The correlation between budget and revenue is approximately 0.760.

This indicates a strong positive relationship: movies with higher budgets tend to generate higher revenue in this dataset.

However, a higher budget does not guarantee higher revenue.

### Q2. Which genres are most common, and which tend to be most successful?

Genre analysis was performed using genre counts and average revenue.

Key findings:

- Romance is the most represented genre, with 220 appearances.
- Horror has the highest average revenue in the analysis, approximately 191,761,770.
- Science Fiction has the highest average rating, approximately 6.21.

These results describe the dataset and do not guarantee that the same trends will apply to every movie.

### Q3. How do popularity, runtime, and vote_average relate to success?

The analysis examined correlations between numerical features and the success variable.

Approximate correlations with success:

| Feature | Correlation |
|---|---:|
| Popularity | 0.046 |
| Runtime | -0.035 |
| Vote Average | -0.023 |

Popularity shows a small positive relationship with success.

Runtime and vote average show very weak negative relationships in this dataset.

These correlations are weak, so none of these features alone is a strong indicator of movie success.

### Q4. Which numeric feature pairs are strongly correlated? Does this raise modelling concerns?

A correlation heatmap was created to examine relationships between numerical features.

Important findings:

- Budget and revenue: 0.760
- Revenue and success: 0.374
- Popularity and success: approximately 0.046

Budget and revenue have a strong positive correlation.

Revenue is also used to define the success target. Therefore, using revenue as a model input would create target leakage.

To avoid this issue, revenue was excluded from the machine learning input features.

---

# STAGE 3 – Statistical Testing

### Q1. Run a T-Test. State the null hypothesis, p-value, and conclusion.

An independent two-sample t-test was performed to compare the average popularity of successful and unsuccessful movies.

**Null Hypothesis (H0):**

There is no significant difference in average popularity between successful and unsuccessful movies.

**Alternative Hypothesis (H1):**

There is a significant difference in average popularity between the two groups.

Results:

| Metric | Result |
|---|---:|
| Successful average popularity | 50.733 |
| Unsuccessful average popularity | 47.404 |
| T-statistic | 2.0617 |
| P-value | 0.03968 |

Since the p-value is less than 0.05, the null hypothesis is rejected.

There is a statistically significant difference in average popularity between the two groups at the 5% significance level.

However, this does not prove that popularity causes movie success.

### Q2. Run a Chi-Square test to check whether genre is associated with success.

A Chi-Square test of independence was performed to examine the relationship between genre and movie success.

**Null Hypothesis (H0):**

Genre and movie success are independent.

**Alternative Hypothesis (H1):**

Genre and movie success are associated.

Results:

| Metric | Result |
|---|---:|
| Chi-Square Statistic | 1.7356 |
| Degrees of Freedom | 9 |
| P-value | 0.98807 |
| Cramer's V | 0.0309 |

Since the p-value is greater than 0.05, the null hypothesis is not rejected.

The analysis does not provide statistically significant evidence of an association between genre and movie success.

### Q3. What does a p-value tell you? What significance threshold did you use?

A p-value measures how compatible the observed results are with the null hypothesis, assuming that the null hypothesis is true.

A smaller p-value provides stronger evidence against the null hypothesis.

I used a significance threshold of 0.05.

- p-value < 0.05: Statistically significant result.
- p-value >= 0.05: Insufficient evidence to reject the null hypothesis.

The 0.05 threshold is a commonly used significance level in statistical analysis.

---

# STAGE 4 – Predictive Modeling (Random Forest)

### Q1. Which features did you feed the model, and why did you exclude other columns?

The model uses the following input features:

1. Budget
2. Popularity
3. Runtime
4. Vote Average
5. Main Genre

The target variable is `success`.

The following columns were excluded:

- Revenue: Excluded to prevent target leakage because revenue is used to calculate the success label.
- Title: It is an identifier-like text field and is not used as a numerical predictive feature.
- Raw Genres: Processed into a primary genre for model input.

### Q2. What train/test split ratio did you use, and why is a separate test set important?

The dataset was divided into three parts:

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 60% | 1,200 |
| Validation | 20% | 400 |
| Testing | 20% | 400 |

The training set is used to train the models.

The validation set is used for model comparison and decision-threshold selection.

The test set is used for final evaluation on data not used during training or validation.

A separate test set helps estimate how well the model performs on unseen data.

### Q3. Explain how a Random Forest makes a prediction.

Random Forest is an ensemble machine learning algorithm that combines predictions from multiple decision trees.

Each tree learns patterns from the training data.

For classification, the trees vote for a class, and the model combines their predictions to produce the final result.

This approach can reduce the instability of relying on a single decision tree.

### Q4. Evaluate the model using accuracy, precision, recall, and a confusion matrix.

The final Random Forest model was evaluated on 400 test records.

Results:

| Metric | Result |
|---|---:|
| Accuracy | 73.25% |
| Balanced Accuracy | 54.26% |
| ROC-AUC | 0.5461 |
| Decision Threshold | 0.55 |

Confusion Matrix:

| Actual / Predicted | Unsuccessful | Successful |
|---|---:|---:|
| Unsuccessful | 18 | 59 |
| Successful | 48 | 275 |

Class-wise results:

| Class | Precision | Recall |
|---|---:|---:|
| Unsuccessful | 27.27% | 23.38% |
| Successful | 82.34% | 85.14% |

The model identifies successful movies better than unsuccessful movies.

Its main weakness is the low recall for unsuccessful movies. It misses many unsuccessful movies and incorrectly predicts some unsuccessful movies as successful.

The ROC-AUC of 0.5461 indicates weak discrimination.

Therefore, the model should be treated as an experimental prediction tool rather than a reliable financial forecasting system.

### Q5. Which features matter most? Does this agree with EDA and statistical tests?

Feature importance was examined using the model evaluation and feature importance analysis.

The project includes a feature importance chart to compare the contribution of the model input features.

The EDA and statistical analysis show that popularity has a small positive relationship with success, while runtime and vote average have very weak relationships.

Model feature importance and statistical correlation measure different things, so their rankings do not necessarily have to match.

Feature importance indicates how useful a feature is to the fitted model; it does not prove a causal relationship.

---

# STAGE 5 – Streamlit Dashboard & Deployment

### Q1. Build a dashboard with genre and minimum vote average filters.

An interactive Streamlit dashboard was developed.

It includes sidebar filters for:

- Genre
- Budget range
- Vote average / rating

The charts and displayed movie information update according to the selected filters.

### Q2. Display EDA charts and statistical test results inside the app.

The dashboard includes:

- Budget vs Revenue scatter plot.
- Movie Success Distribution.
- Genre Analysis.
- Correlation Heatmap.
- Revenue Analysis charts.
- Popularity T-Test results.
- Genre Chi-Square test results.
- Model evaluation charts.

### Q3. Add a movie prediction section.

An interactive prediction section allows users to enter movie details, including budget, popularity, runtime, vote average, and genre.

The trained Random Forest model estimates the probability of success and classifies the movie using the selected decision threshold.

The prediction is experimental and should not be treated as a guarantee of financial performance.

### Q4. Write requirements.txt and run the app locally.

The project includes a `requirements.txt` file containing the required Python libraries.

The application is run locally using:

```bash
streamlit run app.py
```

The dashboard was tested locally using Streamlit.

Note: The assignment brief uses `MovieIQ.py` as its example filename. This project uses `app.py`, so the run command matches the actual filename.

### Q5. Bonus: Deploy the app publicly.

Public deployment has not yet been confirmed.

The project is currently available as a local Streamlit application. A public deployment link can be added after successful deployment.

---

# REFLECTION

### If a studio asked, "Will our next film succeed?", how confident would you be in MovieIQ's answer?

I would have limited confidence in MovieIQ's prediction.

The model achieved 73.25% accuracy, but its ROC-AUC is only 0.5461, and it has difficulty identifying unsuccessful movies.

One important limitation is that the dataset contains only 2,000 movie records and does not include factors such as marketing expenses, distribution costs, competition, or audience trends.

With more time, I would improve the project by collecting a larger and more diverse dataset, testing additional features and models, and improving the model's ability to identify unsuccessful movies.

---

# Conclusion

MovieIQ demonstrates an end-to-end data analytics and machine learning workflow.

The project includes data preparation, exploratory data analysis, statistical hypothesis testing, Random Forest classification, model evaluation, and an interactive Streamlit dashboard.

It provides useful insights into movie performance while also demonstrating the limitations of predicting financial success using a limited dataset.