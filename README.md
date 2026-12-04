Here is a ready-to-use `README.md` tailored for uploading the **EduPro Predictive Intelligence** project to GitHub.

```markdown
# EduPro Predictive Intelligence: Course Demand & Revenue Forecasting

**Prepared for:** Unified Mentor & Toronto Government Parks, Forestry & Recreation  
**Domain:** EdTech Predictive Analytics & Workforce Upskilling Decision Support  

## Overview

This repository provides an end-to-end machine learning pipeline and interactive **Streamlit** web application for forecasting **Course Enrollment Demand (`EnrollmentCount`)**, **Course-Level Revenue (`CourseRevenue`)**, and **Aggregated Category Revenue (`CategoryRevenue`)** on the **EduPro** online learning platform.

Instead of relying solely on reactive reporting, the system combines relational course metadata, instructor credentials, learner records, and transaction logs to support proactive course launches, tuition pricing adjustments, instructor onboarding, and category budget planning.

## Repository Structure

```text
edupro_demand_revenue_forecasting/
├── app.py                                      # Streamlit multi-module web application
├── requirements.txt                            # Python package dependencies
├── README.md                                   # Project documentation and setup guide
├── data/
│   ├── raw/
│   │   ├── Users.csv                           # 3,000-learner profile dataset
│   │   ├── Courses.csv                         # 250-course relational catalog
│   │   ├── Teachers.csv                        # 120-instructor profile table
│   │   ├── Transactions.csv                    # 29,597 historical enrollment transactions
│   │   └── EduPro_Online_Platform.xlsx         # Combined multi-sheet Excel workbook
│   └── processed/
│       ├── course_features.csv                 # Merged and engineered feature matrix
│       ├── course_predictions.csv              # Course-level demand and revenue forecasts
│       ├── category_summary.csv                # Historical category summary metrics
│       └── category_revenue_forecast.csv       # Aggregated category revenue forecasts
├── models/
│   ├── best_enrollmentcount_model.joblib       # Trained Ridge Regression pipeline
│   ├── best_courserevenue_model.joblib         # Trained Gradient Boosting pipeline
│   ├── model_comparison_metrics.csv            # MAE, RMSE, and R² evaluation metrics
│   ├── model_metadata.json                     # Selected features and model registry
│   ├── feature_importance_enrollmentcount.csv  # Enrollment demand feature importances
│   ├── feature_importance_courserevenue.csv    # Course revenue feature importances
│   ├── test_predictions_enrollmentcount.csv    # Holdout predictions for enrollment count
│   └── test_predictions_courserevenue.csv      # Holdout predictions for course revenue
├── src/
│   ├── data_preprocessing.py                   # Data merging, imputation, and feature engineering
│   ├── train_models.py                         # Baseline and ensemble training and evaluation
│   └── predict.py                              # Single-course inference helper for the dashboard
└── reports/
    ├── Research_Paper_EDA_Insights.md          # EDA, methodology, results, and recommendations
    └── Executive_Summary_Stakeholders.md       # Stakeholder summary for policy and planning

```

## Methodology & Feature Engineering

1. **Data Preparation:** Joins `Courses`, `Teachers`, and `Transactions` at the course level, imputes missing ratings and sparse/zero enrollments, and splits historical transactions to construct baseline momentum features (`PastEnrollmentCount`, `PastTotalRevenue`, `PastAvgRevenue`).
2. **Feature Engineering:**
* **Course features:** `PriceBand` (*Low*, *Medium*, *High*), `DurationBucket` (*Short*, *Standard*, *Extended*), `RatingTier` (*Developing*, *Strong*, *Elite*), `CourseLevelEncoded`, and `PriceToDurationRatio`.
* **Instructor features:** `ExperienceBucket` (*Junior*, *Mid-Level*, *Senior*), `ExpertiseCategoryMatch`, and `InstructorQualityIndex`.
* **Historical features:** Past cohort enrollments, past revenue metrics, and revenue per enrollment.


3. **Preprocessing & Collinearity Filtering:** Applies `StandardScaler` to numerical predictors, `OneHotEncoder` to categorical predictors inside `scikit-learn` pipelines, and removes highly correlated numeric features ($|r| > 0.92$).
4. **Models & Evaluation:** Benchmarks **Linear Regression**, **Ridge Regression**, **Lasso Regression**, **Random Forest Regressor**, and **Gradient Boosting Regressor** using **MAE**, **RMSE**, and **$R^2$** on an 80/20 holdout split.

## Model Performance Summary

| Target | Best Model | MAE | RMSE | $R^2$ |
| --- | --- | --- | --- | --- |
| **EnrollmentCount** | Ridge Regression | 7.805 | 9.387 | 0.9777 |
| **CourseRevenue** | Gradient Boosting Regressor | $999.52 | $1,261.23 | 0.8538 |
| **CategoryRevenue** | Aggregated Gradient Boosting | $4,940.75 | $5,665.89 | 0.9974 |

## Streamlit Dashboard Modules

* **1. Course Demand Simulator:** Interactive sliders and inputs for course category, delivery type, level, price, duration, expected rating, instructor experience/rating, expertise match, and historical enrollments—complete with a price elasticity curve.
* **2. Revenue Forecast Visualizations:** Actual vs. predicted course revenue scatter plot, revenue distribution by price band and level, and model evaluation metrics.
* **3. Feature Importance Explorer:** Top predictive drivers for `EnrollmentCount` and `CourseRevenue`.
* **4. Category-Level Demand Comparison:** Actual vs. forecasted revenue and enrollment comparison across course categories.

## Setup & Execution

1. **Clone the repository and enter the project directory:**
```bash
git clone <your-repository-url>
cd edupro_demand_revenue_forecasting

```


2. **Install dependencies:**
```bash
pip install -r requirements.txt

```


3. **Train / re-train models locally (recommended so `.joblib` artifacts match your local `scikit-learn` version):**
```bash
python src/train_models.py

```


4. **Launch the Streamlit app:**
```bash
streamlit run app.py

```



## Deliverables Included

* `reports/Research_Paper_EDA_Insights.md` — Detailed technical write-up of EDA, feature engineering, model evaluation, and recommendations.
* `reports/Executive_Summary_Stakeholders.md` — Concise overview tailored for Unified Mentor and government stakeholders.
* `app.py` — Interactive Streamlit analytics application.

```

If you also want a `.gitignore` file to keep temporary cache, virtual environments, or large artifacts clean when pushing to GitHub, let me know.

```
