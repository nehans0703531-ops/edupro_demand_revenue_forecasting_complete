"""
EduPro demand and revenue prediction helper.

This file expects model.pkl in the same directory.
The included model.pkl is a DEMONSTRATION model trained on synthetic sample data.
Retrain it with your real dataset before using predictions for business decisions.
"""
from pathlib import Path
import pickle

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"

def _load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"model.pkl was not found at {MODEL_PATH}. "
            "Place model.pkl in the same folder as predict.py."
        )
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)

_model = None

def predict_single_course(course_name, month=1, course_price=4999, marketing_spend=10000):
    """
    Predict course demand (expected enrollments) and revenue.

    Parameters:
        course_name: Course name, e.g. "Python" or "Data Science"
        month: Month number from 1 to 12
        course_price: Course fee in your currency
        marketing_spend: Marketing budget in your currency

    Returns:
        dict with predicted_demand and predicted_revenue.
    """
    global _model
    if not isinstance(course_name, str) or not course_name.strip():
        raise ValueError("course_name must be a non-empty string.")
    month = int(month)
    if not 1 <= month <= 12:
        raise ValueError("month must be between 1 and 12.")
    course_price = float(course_price)
    marketing_spend = float(marketing_spend)
    if course_price < 0 or marketing_spend < 0:
        raise ValueError("course_price and marketing_spend cannot be negative.")

    if _model is None:
        _model = _load_model()

    features = [{
        "course_name": course_name.strip(),
        "month": str(month),
        "course_price": course_price,
        "marketing_spend": marketing_spend,
    }]
    predicted = _model.predict(features)[0]
    demand = max(0.0, float(predicted[0]))
    revenue = max(0.0, float(predicted[1]))
    return {
        "course_name": course_name.strip(),
        "predicted_demand": round(demand, 2),
        "predicted_revenue": round(revenue, 2),
    }

if __name__ == "__main__":
    result = predict_single_course("Python", month=9, course_price=4999, marketing_spend=10000)
    print(result)
