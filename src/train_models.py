import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_preprocessing import run_preprocessing_pipeline


CATEGORICAL_FEATURES = [
    "CourseCategory",
    "CourseType",
    "CourseLevel",
    "PriceBand",
    "DurationBucket",
    "RatingTier",
    "ExperienceBucket",
]

NUMERIC_FEATURES = [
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
    "PriceToDurationRatio",
]


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Lasso Regression": Lasso(alpha=0.1, random_state=42, max_iter=5000),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=2, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
        ),
    }


def build_preprocessor(numeric_cols, categorical_cols):
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ]
    )


def evaluate_target(df, target_col, numeric_cols, categorical_cols, models_dir="models"):
    X = df[numeric_cols + categorical_cols].copy()
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    results = []
    best_r2 = -np.inf
    best_pipeline = None
    best_model_name = None

    for name, estimator in get_models().items():
        preprocessor = build_preprocessor(numeric_cols, categorical_cols)
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))

        results.append(
            {
                "Target": target_col,
                "Model": name,
                "MAE": round(mae, 3),
                "RMSE": round(rmse, 3),
                "R2": round(r2, 4),
            }
        )

        if r2 > best_r2:
            best_r2 = r2
            best_pipeline = pipe
            best_model_name = name

    # Extract feature importances from best model (or Random Forest fallback if linear)
    feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
    model_step = best_pipeline.named_steps["model"]
    if hasattr(model_step, "feature_importances_"):
        importances = model_step.feature_importances_
    elif hasattr(model_step, "coef_"):
        importances = np.abs(model_step.coef_)
    else:
        importances = np.zeros(len(feature_names))

    fi_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    fi_df["FeatureClean"] = (
        fi_df["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    # Save best model & test predictions
    model_filename = f"best_{target_col.lower()}_model.joblib"
    joblib.dump(best_pipeline, os.path.join(models_dir, model_filename))

    test_eval_df = X_test.copy()
    test_eval_df["Actual"] = y_test
    test_eval_df["Predicted"] = best_pipeline.predict(X_test)
    test_eval_df.to_csv(
        os.path.join(models_dir, f"test_predictions_{target_col.lower()}.csv"), index=False
    )
    fi_df.to_csv(
        os.path.join(models_dir, f"feature_importance_{target_col.lower()}.csv"), index=False
    )

    return results, best_model_name, fi_df


def train_all():
    os.makedirs("models", exist_ok=True)
    df, category_summary, dropped_cols = run_preprocessing_pipeline()
    numeric_cols = [c for c in NUMERIC_FEATURES if c not in dropped_cols]

    all_metrics = []
    best_models_info = {}

    for target in ["EnrollmentCount", "CourseRevenue"]:
        metrics, best_name, _ = evaluate_target(
            df, target, numeric_cols, CATEGORICAL_FEATURES, models_dir="models"
        )
        all_metrics.extend(metrics)
        best_models_info[target] = best_name

    # Compute Category-Level Forecast aggregation using best models
    enroll_model = joblib.load("models/best_enrollmentcount_model.joblib")
    rev_model = joblib.load("models/best_courserevenue_model.joblib")

    X_all = df[numeric_cols + CATEGORICAL_FEATURES]
    df["PredictedEnrollmentCount"] = np.maximum(0, np.round(enroll_model.predict(X_all), 1))
    df["PredictedCourseRevenue"] = np.maximum(0, np.round(rev_model.predict(X_all), 2))
    df.to_csv("data/processed/course_predictions.csv", index=False)

    cat_forecast = (
        df.groupby("CourseCategory")
        .agg(
            CourseCount=("CourseID", "count"),
            ActualEnrollments=("EnrollmentCount", "sum"),
            PredictedEnrollments=("PredictedEnrollmentCount", "sum"),
            ActualCategoryRevenue=("CourseRevenue", "sum"),
            PredictedCategoryRevenue=("PredictedCourseRevenue", "sum"),
        )
        .reset_index()
    )
    cat_forecast["RevenueVariancePct"] = np.round(
        (cat_forecast["PredictedCategoryRevenue"] - cat_forecast["ActualCategoryRevenue"])
        / np.maximum(cat_forecast["ActualCategoryRevenue"], 1)
        * 100,
        2,
    )
    cat_forecast.to_csv("data/processed/category_revenue_forecast.csv", index=False)

    cat_mae = mean_absolute_error(
        cat_forecast["ActualCategoryRevenue"], cat_forecast["PredictedCategoryRevenue"]
    )
    cat_rmse = np.sqrt(
        mean_squared_error(
            cat_forecast["ActualCategoryRevenue"], cat_forecast["PredictedCategoryRevenue"]
        )
    )
    cat_r2 = r2_score(
        cat_forecast["ActualCategoryRevenue"], cat_forecast["PredictedCategoryRevenue"]
    )

    all_metrics.append(
        {
            "Target": "CategoryRevenue",
            "Model": f"Aggregated ({best_models_info['CourseRevenue']})",
            "MAE": round(float(cat_mae), 3),
            "RMSE": round(float(cat_rmse), 3),
            "R2": round(float(cat_r2), 4),
        }
    )

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv("models/model_comparison_metrics.csv", index=False)

    metadata = {
        "best_models": best_models_info,
        "numeric_features": numeric_cols,
        "categorical_features": CATEGORICAL_FEATURES,
        "dropped_correlated_features": dropped_cols,
    }
    with open("models/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== Model Evaluation Summary ===")
    print(metrics_df.to_string(index=False))
    return metrics_df, df, cat_forecast


if __name__ == "__main__":
    train_all()
