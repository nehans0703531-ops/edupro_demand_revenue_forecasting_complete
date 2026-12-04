import os
import json
import joblib
import numpy as np
import pandas as pd


def load_artifacts(models_dir="models"):
    enroll_model = joblib.load(os.path.join(models_dir, "best_enrollmentcount_model.joblib"))
    rev_model = joblib.load(os.path.join(models_dir, "best_courserevenue_model.joblib"))
    with open(os.path.join(models_dir, "model_metadata.json"), "r") as f:
        metadata = json.load(f)
    return enroll_model, rev_model, metadata


def predict_single_course(
    course_category: str,
    course_type: str,
    course_level: str,
    course_price: float,
    course_duration: int,
    course_rating: float,
    years_of_experience: int,
    teacher_rating: float,
    expertise_match: bool = True,
    past_enrollment_count: int = 30,
    past_avg_revenue: float = None,
    models_dir: str = "models",
):
    """Predict future enrollment demand and course revenue for a configured course."""
    enroll_model, rev_model, metadata = load_artifacts(models_dir)

    if past_avg_revenue is None:
        past_avg_revenue = course_price

    price_band = "Low" if course_price <= 75 else ("Medium" if course_price <= 145 else "High")
    duration_bucket = (
        "Short" if course_duration <= 25 else ("Standard" if course_duration <= 45 else "Extended")
    )
    rating_tier = (
        "Developing" if course_rating <= 3.8 else ("Strong" if course_rating <= 4.4 else "Elite")
    )
    level_encoded = {"Beginner": 1, "Intermediate": 2, "Advanced": 3}.get(course_level, 1)
    exp_bucket = (
        "Junior"
        if years_of_experience <= 3
        else ("Mid-Level" if years_of_experience <= 8 else "Senior")
    )
    match_int = 1 if expertise_match else 0
    instructor_quality_idx = teacher_rating * np.log1p(years_of_experience)
    price_to_dur = course_price / max(course_duration, 1)

    row = pd.DataFrame(
        [
            {
                "CourseCategory": course_category,
                "CourseType": course_type,
                "CourseLevel": course_level,
                "PriceBand": price_band,
                "DurationBucket": duration_bucket,
                "RatingTier": rating_tier,
                "ExperienceBucket": exp_bucket,
                "CoursePrice": float(course_price),
                "CourseDuration": int(course_duration),
                "CourseRating": float(course_rating),
                "CourseLevelEncoded": int(level_encoded),
                "YearsOfExperience": int(years_of_experience),
                "TeacherRating": float(teacher_rating),
                "ExpertiseCategoryMatch": int(match_int),
                "InstructorQualityIndex": float(instructor_quality_idx),
                "PastEnrollmentCount": int(past_enrollment_count),
                "PastAvgRevenue": float(past_avg_revenue),
                "PriceToDurationRatio": float(price_to_dur),
            }
        ]
    )

    feature_cols = metadata["numeric_features"] + metadata["categorical_features"]
    pred_enrollments = max(1, int(round(enroll_model.predict(row[feature_cols])[0])))
    pred_revenue = max(0.0, float(rev_model.predict(row[feature_cols])[0]))
    blended_revenue = round(0.6 * pred_revenue + 0.4 * (pred_enrollments * course_price), 2)

    return {
        "predicted_enrollments": pred_enrollments,
        "direct_predicted_revenue": round(pred_revenue, 2),
        "projected_course_revenue": blended_revenue,
        "implied_revenue_per_enrollment": round(blended_revenue / max(pred_enrollments, 1), 2),
        "engineered_profile": {
            "PriceBand": price_band,
            "DurationBucket": duration_bucket,
            "RatingTier": rating_tier,
            "ExperienceBucket": exp_bucket,
            "InstructorQualityIndex": round(instructor_quality_idx, 2),
        },
    }
