import joblib
import os
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_model(model_name):
    model_path = os.path.join(BASE_DIR, "models", model_name)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return joblib.load(model_path)


def predict_single_course(course_data):
    model = load_model("enrollment_model.pkl")

    if isinstance(course_data, dict):
        course_data = pd.DataFrame([course_data])

    prediction = model.predict(course_data)

    return prediction[0]