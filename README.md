# Executive Summary: Predictive Course Demand & Revenue Intelligence
**Prepared For:** Unified Mentor & Toronto Government Parks, Forestry & Recreation Stakeholders  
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
