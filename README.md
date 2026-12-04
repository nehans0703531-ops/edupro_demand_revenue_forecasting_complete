# Executive Summary: Predictive Course Demand & Revenue Intelligence 
**System:** EduPro Predictive Analytics & Decision-Support Platform  

---

## 1. Strategic Context
Public-sector workforce development and digital upskilling initiatives require transparent, evidence-based resource allocation. Previously, curriculum expansion and program budgeting on **EduPro** relied on historical averages, making it difficult to anticipate enrollment surges, optimize tuition subsidies, or align instructor staffing with community demand.

## 2. Solution Overview
We engineered an integrated predictive analytics pipeline and live **Streamlit** web application covering **250 courses**, **120 instructors**, **3,000 learners**, and **29,597 enrollment transactions**. The system forecasts:
- **Course-Level Enrollment Demand** (`Ridge Regression`, **$R^2 = 0.9777$**)
- **Course-Level Gross Revenue** (`Gradient Boosting`, **$R^2 = 0.8538$**)
- **Category-Level Portfolio Revenue** (**$R^2 = 0.9974$**)

## 3. Key Findings for Policy & Program Planning
- **High-Precision Budget Forecasting:** Category-level revenue forecasts explain **99.74% of variance**, equipping municipal program managers with reliable quarterly revenue and seat-capacity projections.
- **Faculty Quality & Alignment Multiplier:** Instructor domain alignment (`ExpertiseCategoryMatch`) and instructor ratings (`TeacherRating`) are decisive drivers of learner uptake, validating targeted faculty recruitment standards.
- **Accessible Pricing Sweet Spot:** Entry-level (`Beginner`) programs in *Data Science*, *Web Development*, and *Cloud & DevOps* maximize public participation while maintaining sustainable program unit economics in the `$75–$145` mid-tier range.

## 4. Operational Readiness
All data pipelines (`src/`), serialized production models (`models/`), technical reports (`reports/`), and the interactive scenario simulator (`app.py`) are packaged and ready for immediate deployment by stakeholders.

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
