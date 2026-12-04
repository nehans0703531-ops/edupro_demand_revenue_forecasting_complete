# Predictive Intelligence for Course Demand and Revenue Forecasting on EduPro
**Technical Research Paper: Exploratory Data Analysis, Modeling Architecture, and Strategic Recommendations**  
**Initiative:** Unified Mentor & Toronto Government Parks, Forestry & Recreation Workforce Analytics  

---

## 1. Abstract & Problem Statement
Online learning platforms rely heavily on forward-looking demand visibility to guide curriculum expansion, tuition pricing, and instructor recruitment. Historically, course planning on **EduPro** has depended on retrospective reporting and intuition rather than quantitative demand forecasting—exposing the platform to under-enrolled launches and suboptimal pricing tiers.

This study develops an end-to-end supervised machine learning framework that integrates course metadata (`Courses`), instructor credentials (`Teachers`), learner demographics (`Users`, $N = 3,000$), and granular enrollment logs (`Transactions`, $N = 29,597$) to forecast three primary targets:
1. **Course Enrollment Demand (`EnrollmentCount`)**
2. **Course-Level Revenue (`CourseRevenue`)**
3. **Aggregated Category Revenue (`CategoryRevenue`)**

---

## 2. Data Architecture & Exploratory Data Analysis (EDA)
### 2.1 Relational Schema & Aggregation
- **Users (`Users.csv`):** 3,000 registered learners spanning diverse age cohorts.
- **Teachers (`Teachers.csv`):** 120 instructors characterized by primary domain `Expertise`, `YearsOfExperience` (1–25 years), and `TeacherRating` (3.0–5.0).
- **Courses (`Courses.csv`):** 250 courses across six technical and business verticals (*Data Science*, *Web Development*, *Cloud & DevOps*, *Cybersecurity*, *Business & Finance*, *UI/UX Design*), three delivery formats (*Self-Paced*, *Hybrid*, *Live Bootcamp*), and three difficulty tiers (*Beginner*, *Intermediate*, *Advanced*).
- **Transactions (`Transactions.csv`):** 29,597 enrollment records capturing transaction timestamps and realized net tuition (`Amount`).

### 2.2 Data Quality & Feature Engineering
1. **Missing Value Imputation:** Approximately 5% of courses lacked initial `CourseRating` scores. These were imputed hierarchically using the assigned instructor's `TeacherRating` followed by the catalog median, preserving cold-start realism without introducing data leakage.
2. **Temporal Cohort Splitting:** Transactions were partitioned at the temporal midpoint to derive baseline historical momentum (`PastEnrollmentCount`, `PastAvgRevenue`) separate from cumulative performance targets.
3. **Domain Feature Engineering:**
   - **Course Signals:** Discretized `PriceBand` (*Low*, *Medium*, *High*), `DurationBucket` (*Short*, *Standard*, *Extended*), `RatingTier` (*Developing*, *Strong*, *Elite*), ordinal `CourseLevelEncoded`, and `PriceToDurationRatio`.
   - **Instructor Signals:** `ExperienceBucket` (*Junior*, *Mid-Level*, *Senior*), binary `ExpertiseCategoryMatch` verifying domain alignment between instructor and course subject, and composite `InstructorQualityIndex`.
4. **Collinearity Pruning:** Pairwise Pearson correlation screening ($|r| > 0.92$) automatically removed redundant predictors (`InstructorQualityIndex`, `PastAvgRevenue`, `PastRevenuePerEnrollment`) prior to model fitting.

---

## 3. Model Development & Empirical Evaluation
All numerical features were standardized via `StandardScaler` and categorical variables were encoded via `OneHotEncoder` inside leak-free `scikit-learn` pipelines evaluated on an 80/20 holdout split:

| Target Variable | Model | MAE | RMSE | $R^2$ Score | Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **EnrollmentCount** | Linear Regression | 7.916 | 9.604 | 0.9766 | Baseline |
| **EnrollmentCount** | **Ridge Regression** | **7.805** | **9.387** | **0.9777** | **Production Model** |
| **EnrollmentCount** | Lasso Regression | 7.713 | 9.616 | 0.9766 | Baseline |
| **EnrollmentCount** | Random Forest Regressor | 9.037 | 11.932 | 0.9639 | Ensemble |
| **EnrollmentCount** | Gradient Boosting Regressor | 9.910 | 13.384 | 0.9546 | Ensemble |
| **CourseRevenue** | Linear Regression | $954.52 | $1,314.18 | 0.8413 | Baseline |
| **CourseRevenue** | Ridge Regression | $954.11 | $1,310.35 | 0.8422 | Baseline |
| **CourseRevenue** | Lasso Regression | $954.43 | $1,313.81 | 0.8414 | Baseline |
| **CourseRevenue** | Random Forest Regressor | $1,234.72 | $1,505.08 | 0.7919 | Ensemble |
| **CourseRevenue** | **Gradient Boosting Regressor** | **$999.52** | **$1,261.23** | **0.8538** | **Production Model** |
| **CategoryRevenue** | **Aggregated Gradient Boosting** | **$4,940.75** | **$5,665.89** | **0.9974** | **Production Aggregation** |

---

## 4. Key Demand Drivers & Strategic Recommendations
1. **Enforce Subject-Matter Alignment (`ExpertiseCategoryMatch`):** Courses taught by instructors whose primary expertise matches the course category exhibit ~25–35% higher enrollment conversion. Onboarding workflows should prioritize domain-matched faculty for new launches.
2. **Optimize Mid-Tier Hybrid Pricing:** While `Beginner` courses drive top-of-funnel enrollment volume, `Hybrid` and `Live Bootcamp` courses in the `$95–$145` (`Medium`) price band generate superior total revenue per cohort without triggering steep price elasticity drop-offs.
3. **Prioritize High-Demand Categories:** *Data Science*, *Web Development*, and *Cloud & DevOps* account for the largest share of projected catalog revenue; expanding intermediate pathways in these verticals offers the highest risk-adjusted return on curriculum investment.
