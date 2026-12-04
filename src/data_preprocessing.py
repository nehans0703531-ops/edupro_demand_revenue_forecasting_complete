import os
import pandas as pd
import numpy as np


def load_raw_data(raw_dir="data/raw"):
    """Load raw CSV datasets for Courses, Teachers, Transactions, and Users."""
    courses = pd.read_csv(os.path.join(raw_dir, "Courses.csv"))
    teachers = pd.read_csv(os.path.join(raw_dir, "Teachers.csv"))
    transactions = pd.read_csv(os.path.join(raw_dir, "Transactions.csv"))
    users_path = os.path.join(raw_dir, "Users.csv")
    users = pd.read_csv(users_path) if os.path.exists(users_path) else None
    return courses, teachers, transactions, users


def build_course_level_dataset(courses, teachers, transactions):
    """
    Merge Courses <-> Transactions <-> Teachers, aggregate transaction metrics at course level,
    handle missing ratings and sparse enrollments, and engineer course, instructor, and historical features.
    """
    transactions = transactions.copy()
    transactions["TransactionDate"] = pd.to_datetime(transactions["TransactionDate"])

    # Aggregate full-period targets at course level
    course_agg = (
        transactions.groupby("CourseID")
        .agg(
            EnrollmentCount=("TransactionID", "count"),
            CourseRevenue=("Amount", "sum"),
            AvgTransactionAmount=("Amount", "mean"),
            FirstEnrollmentDate=("TransactionDate", "min"),
            LastEnrollmentDate=("TransactionDate", "max"),
        )
        .reset_index()
    )

    # Split transactions into First Half (Historical Baseline) vs Second Half (Forecast Horizon)
    midpoint_date = transactions["TransactionDate"].min() + (
        transactions["TransactionDate"].max() - transactions["TransactionDate"].min()
    ) / 2

    hist_tx = transactions[transactions["TransactionDate"] <= midpoint_date]
    hist_agg = (
        hist_tx.groupby("CourseID")
        .agg(
            PastEnrollmentCount=("TransactionID", "count"),
            PastTotalRevenue=("Amount", "sum"),
            PastAvgRevenue=("Amount", "mean"),
        )
        .reset_index()
    )

    # Merge Courses -> Teachers -> Aggregated Transactions
    df = courses.merge(teachers, on="TeacherID", how="left")
    df = df.merge(course_agg, on="CourseID", how="left")
    df = df.merge(hist_agg, on="CourseID", how="left")

    # Handle sparse/zero enrollments
    df["EnrollmentCount"] = df["EnrollmentCount"].fillna(0).astype(int)
    df["CourseRevenue"] = df["CourseRevenue"].fillna(0.0)
    df["PastEnrollmentCount"] = df["PastEnrollmentCount"].fillna(0).astype(int)
    df["PastTotalRevenue"] = df["PastTotalRevenue"].fillna(0.0)
    df["PastAvgRevenue"] = df["PastAvgRevenue"].fillna(df["CoursePrice"])

    # Handle missing CourseRating by imputing with TeacherRating, then global median
    df["CourseRating"] = df["CourseRating"].fillna(df["TeacherRating"])
    df["CourseRating"] = df["CourseRating"].fillna(df["CourseRating"].median())
    df["TeacherRating"] = df["TeacherRating"].fillna(df["TeacherRating"].median())

    # --- FEATURE ENGINEERING ---
    # 1. Course Features
    df["PriceBand"] = pd.cut(
        df["CoursePrice"],
        bins=[-np.inf, 75, 145, np.inf],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    df["DurationBucket"] = pd.cut(
        df["CourseDuration"],
        bins=[-np.inf, 25, 45, np.inf],
        labels=["Short", "Standard", "Extended"],
    ).astype(str)

    df["RatingTier"] = pd.cut(
        df["CourseRating"],
        bins=[-np.inf, 3.8, 4.4, np.inf],
        labels=["Developing", "Strong", "Elite"],
    ).astype(str)

    level_map = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}
    df["CourseLevelEncoded"] = df["CourseLevel"].map(level_map).fillna(1).astype(int)

    # 2. Instructor Features
    df["ExperienceBucket"] = pd.cut(
        df["YearsOfExperience"],
        bins=[-np.inf, 3, 8, np.inf],
        labels=["Junior", "Mid-Level", "Senior"],
    ).astype(str)

    df["ExpertiseCategoryMatch"] = (
        df["CourseCategory"].str.strip().str.lower()
        == df["Expertise"].str.strip().str.lower()
    ).astype(int)

    df["InstructorQualityIndex"] = (
        df["TeacherRating"] * np.log1p(df["YearsOfExperience"])
    )

    # 3. Historical Performance Features
    df["RevenuePerEnrollment"] = np.where(
        df["EnrollmentCount"] > 0,
        df["CourseRevenue"] / df["EnrollmentCount"],
        df["CoursePrice"],
    )
    df["PastRevenuePerEnrollment"] = np.where(
        df["PastEnrollmentCount"] > 0,
        df["PastTotalRevenue"] / df["PastEnrollmentCount"],
        df["CoursePrice"],
    )
    df["PriceToDurationRatio"] = df["CoursePrice"] / np.maximum(df["CourseDuration"], 1)

    # Category-level aggregated summary table
    category_summary = (
        df.groupby("CourseCategory")
        .agg(
            TotalCourses=("CourseID", "count"),
            TotalEnrollments=("EnrollmentCount", "sum"),
            AvgEnrollmentsPerCourse=("EnrollmentCount", "mean"),
            CategoryRevenue=("CourseRevenue", "sum"),
            AvgCoursePrice=("CoursePrice", "mean"),
            AvgCourseRating=("CourseRating", "mean"),
        )
        .reset_index()
        .sort_values("CategoryRevenue", ascending=False)
    )

    return df, category_summary


def run_preprocessing_pipeline(raw_dir="data/raw", processed_dir="data/processed"):
    os.makedirs(processed_dir, exist_ok=True)
    courses, teachers, transactions, _ = load_raw_data(raw_dir)
    df_features, category_summary = build_course_level_dataset(courses, teachers, transactions)

    # Remove highly correlated redundant features (>0.92 correlation among numeric predictors)
    numeric_cols = [
        "CoursePrice",
        "CourseDuration",
        "CourseRating",
        "CourseLevelEncoded",
        "YearsOfExperience",
        "TeacherRating",
        "ExpertiseCategoryMatch",
        "InstructorQualityIndex",
        "PastEnrollmentCount",
        "PastAvgRevenue",
        "PastRevenuePerEnrollment",
        "PriceToDurationRatio",
    ]
    corr_matrix = df_features[numeric_cols].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > 0.92)]

    df_features.to_csv(os.path.join(processed_dir, "course_features.csv"), index=False)
    category_summary.to_csv(os.path.join(processed_dir, "category_summary.csv"), index=False)
    print(f"Saved processed dataset: {df_features.shape} | Dropped high-corr features: {to_drop}")
    return df_features, category_summary, to_drop


if __name__ == "__main__":
    run_preprocessing_pipeline()
