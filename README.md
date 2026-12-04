# EduPro Predictive Intelligence: Course Demand & Revenue Forecasting

**Prepared for:** Unified Mentor & Toronto Government Parks, Forestry & Recreation  
**Domain:** Workforce Upskilling & EdTech Predictive Analytics  
## 🚀 Live Dashboard

🔗 **[Open EduPro Live Dashboard](https://eduappemandrevenueforecastingcomplete-g3bqw2xgtmf54ufhjyo2es.streamlit.app/))**

The dashboard provides:

- Course demand prediction
- Enrollment forecasting
- Revenue forecasting
- Category-level revenue analysis
- Interactive visualizations
- Business insights
## Project Overview
This repository provides an end-to-end machine learning pipeline and interactive **Streamlit** decision-support dashboard for forecasting **Course Enrollment Demand**, **Course Revenue**, and **Category-Level Revenue** on the EduPro online learning platform.

## Directory Structure
```text
edupro_demand_revenue_forecasting/
├── app.py                                      # Streamlit multi-module web application
├── requirements.txt                            # Python dependencies
├── README.md                                   # Setup and execution guide
├── data/
│   ├── raw/
│   │   ├── Users.csv                           # 3,000-learner profile table
│   │   ├── Courses.csv                         # 250-course relational catalog
│   │   ├── Teachers.csv                        # 120-instructor profile table
│   │   ├── Transactions.csv                    # 29,597 historical enrollment transactions
│   │   └── EduPro_Online_Platform.xlsx         # Combined multi-sheet Excel workbook
│   └── processed/
│       ├── course_features.csv                 # Merged & engineered feature matrix
│       ├── course_predictions.csv              # Course-level demand & revenue forecasts
│       ├── category_summary.csv                # Historical category KPIs
│       └── category_revenue_forecast.csv       # Aggregated category revenue forecasts
├── models/
│   ├── best_enrollmentcount_model.joblib       # Serialized Ridge Regression pipeline (R² = 0.9777)
│   ├── best_courserevenue_model.joblib         # Serialized Gradient Boosting pipeline (R² = 0.8538)
│   ├── model_comparison_metrics.csv            # MAE, RMSE, and R² benchmark table
│   ├── model_metadata.json                     # Selected features & model registry
│   ├── feature_importance_enrollmentcount.csv  # Enrollment demand drivers
│   └── feature_importance_courserevenue.csv    # Revenue drivers
├── src/
│   ├── data_preprocessing.py                   # Merging, imputation, & feature engineering
│   ├── train_models.py                         # Baseline & ensemble training + evaluation
│   └── predict.py                              # Single-course real-time inference engine
└── reports/
    ├── Research_Paper_EDA_Insights.md          # Full EDA, methodology & statistical insights
    └── Executive_Summary_Stakeholders.md       # Brief for Unified Mentor & Gov. Stakeholders
```

## Quick-Start Instructions

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Re-run Data Preprocessing & Model Training (Optional — pre-trained models included):**
   ```bash
   python src/train_models.py
   ```

3. **Launch the Interactive Streamlit Dashboard:**
   ```bash
   streamlit run app.py
   ```
