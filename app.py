import os
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from src.predict import predict_single_course

st.set_page_config(
    page_title="EduPro Demand & Revenue Forecasting",
    page_icon="📈",
    layout="wide",
)

@st.cache_data
def load_dashboard_data():
    courses_df = pd.read_csv("data/processed/course_predictions.csv")
    cat_df = pd.read_csv("data/processed/category_revenue_forecast.csv")
    metrics_df = pd.read_csv("models/model_comparison_metrics.csv")
    fi_enroll = pd.read_csv("models/feature_importance_enrollmentcount.csv")
    fi_rev = pd.read_csv("models/feature_importance_courserevenue.csv")
    return courses_df, cat_df, metrics_df, fi_enroll, fi_rev

st.title("EduPro Predictive Intelligence: Course Demand & Revenue Forecasting")
st.caption("Unified Mentor | Toronto Government Parks, Forestry & Recreation Workforce Analytics Initiative")

if not os.path.exists("data/processed/course_predictions.csv"):
    st.error("Processed data or models not found. Run `python src/train_models.py` first.")
    st.stop()

courses_df, cat_df, metrics_df, fi_enroll, fi_rev = load_dashboard_data()

# Top KPI Ribbon
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Active Catalog Size", f"{len(courses_df):,} Courses")
kpi2.metric("Projected Enrollments", f"{int(courses_df['PredictedEnrollmentCount'].sum()):,}")
kpi3.metric("Projected Catalog Revenue", f"${courses_df['PredictedCourseRevenue'].sum():,.2f}")
kpi4.metric(
    "Best Category R² Accuracy",
    f"{metrics_df.loc[metrics_df['Target']=='CategoryRevenue', 'R2'].values[0]:.4f}",
)

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Course Demand Simulator",
    "2. Revenue Forecast Visualizations",
    "3. Feature Importance Explorer",
    "4. Category-Level Demand Comparison",
])

# --- MODULE 1: COURSE DEMAND PREDICTION DASHBOARD ---
with tab1:
    st.subheader("Interactive New Course Demand & Revenue Simulator")
    col_in, col_out = st.columns([1.1, 1.3])

    with col_in:
        c_cat = st.selectbox("Course Category", sorted(courses_df["CourseCategory"].unique()))
        c_type = st.selectbox("Course Delivery Type", ["Self-Paced", "Hybrid", "Live Bootcamp"])
        c_level = st.selectbox("Course Difficulty Level", ["Beginner", "Intermediate", "Advanced"])
        c_price = st.slider("Course Price ($ USD)", min_value=19.0, max_value=350.0, value=99.0, step=5.0)
        c_duration = st.slider("Course Duration (Hours)", min_value=4, max_value=120, value=32, step=2)
        c_rating = st.slider("Expected Course Rating", min_value=2.5, max_value=5.0, value=4.4, step=0.05)
        t_exp = st.slider("Instructor Years of Experience", min_value=1, max_value=25, value=7, step=1)
        t_rating = st.slider("Instructor Rating", min_value=3.0, max_value=5.0, value=4.5, step=0.05)
        exp_match = st.checkbox("Instructor Expertise Matches Course Category", value=True)
        past_enroll = st.number_input(
            "Baseline Historical Cohort Enrollments (if existing)", min_value=0, max_value=500, value=45
        )

    with col_out:
        result = predict_single_course(
            course_category=c_cat,
            course_type=c_type,
            course_level=c_level,
            course_price=c_price,
            course_duration=c_duration,
            course_rating=c_rating,
            years_of_experience=t_exp,
            teacher_rating=t_rating,
            expertise_match=exp_match,
            past_enrollment_count=past_enroll,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Enrollments", f"{result['predicted_enrollments']:,}")
        m2.metric("Projected Course Revenue", f"${result['projected_course_revenue']:,.2f}")
        m3.metric("Revenue / Enrollment", f"${result['implied_revenue_per_enrollment']:,.2f}")

        st.markdown("**Engineered Feature Profile**")
        st.json(result["engineered_profile"])

        # Price sensitivity curve for configured course
        price_grid = np.linspace(25, 300, 25)
        sim_revs = []
        sim_enrolls = []
        for p in price_grid:
            r = predict_single_course(
                c_cat, c_type, c_level, float(p), c_duration, c_rating,
                t_exp, t_rating, exp_match, past_enroll
            )
            sim_revs.append(r["projected_course_revenue"])
            sim_enrolls.append(r["predicted_enrollments"])

        fig_sens = go.Figure()
        fig_sens.add_trace(
            go.Scatter(x=price_grid, y=sim_revs, name="Projected Revenue ($)", line=dict(color="#1f77b4", width=3))
        )
        fig_sens.add_trace(
            go.Scatter(
                x=price_grid, y=sim_enrolls, name="Predicted Enrollments", yaxis="y2", line=dict(color="#ff7f0e", dash="dash")
            )
        )
        fig_sens.update_layout(
            title="Price Elasticity & Revenue Optimization Curve",
            xaxis_title="Course Price ($)",
            yaxis=dict(title="Projected Revenue ($)"),
            yaxis2=dict(title="Enrollments", overlaying="y", side="right"),
            height=340,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_sens, use_container_width=True)

# --- MODULE 2: REVENUE FORECAST VISUALIZATIONS ---
with tab2:
    st.subheader("Course-Level & Portfolio Revenue Forecast Analytics")
    c1, c2 = st.columns(2)
    with c1:
        fig_scatter = px.scatter(
            courses_df,
            x="CourseRevenue",
            y="PredictedCourseRevenue",
            color="CourseCategory",
            size="EnrollmentCount",
            hover_data=["CourseID", "CourseLevel", "CoursePrice"],
            title="Actual vs. Predicted Course Revenue ($)",
        )
        max_val = max(courses_df["CourseRevenue"].max(), courses_df["PredictedCourseRevenue"].max())
        fig_scatter.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(dash="dash", color="gray"))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with c2:
        fig_box = px.box(
            courses_df,
            x="PriceBand",
            y="PredictedCourseRevenue",
            color="CourseLevel",
            category_orders={"PriceBand": ["Low", "Medium", "High"]},
            title="Forecasted Revenue Distribution by Price Band & Level",
        )
        st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("**Model Benchmark Evaluation Table**")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

# --- MODULE 3: FEATURE IMPORTANCE EXPLORER ---
with tab3:
    st.subheader("Key Demand & Revenue Drivers")
    target_choice = st.radio("Select Prediction Target", ["EnrollmentCount", "CourseRevenue"], horizontal=True)
    fi_selected = fi_enroll if target_choice == "EnrollmentCount" else fi_rev
    top_n = st.slider("Number of Top Features to Display", 5, min(20, len(fi_selected)), 12)

    fig_fi = px.bar(
        fi_selected.head(top_n).iloc[::-1],
        x="Importance",
        y="FeatureClean",
        orientation="h",
        title=f"Top {top_n} Predictive Drivers for {target_choice}",
        color="Importance",
        color_continuous_scale="Tealgrn",
    )
    st.plotly_chart(fig_fi, use_container_width=True)

# --- MODULE 4: CATEGORY-LEVEL DEMAND COMPARISON ---
with tab4:
    st.subheader("Category-Level Revenue & Enrollment Outlook")
    fig_cat = go.Figure(
        data=[
            go.Bar(name="Actual Revenue ($)", x=cat_df["CourseCategory"], y=cat_df["ActualCategoryRevenue"]),
            go.Bar(name="Predicted Revenue ($)", x=cat_df["CourseCategory"], y=cat_df["PredictedCategoryRevenue"]),
        ]
    )
    fig_cat.update_layout(barmode="group", title="Actual vs. Forecasted Revenue by Category ($)")
    st.plotly_chart(fig_cat, use_container_width=True)

    st.dataframe(cat_df, use_container_width=True, hide_index=True)
