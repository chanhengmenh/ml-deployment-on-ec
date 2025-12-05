from flask import Flask, request, jsonify
import pickle
import pandas as pd
import os
from datetime import datetime
import json

# Load trained model
with open("gradient_boosting.pkl", "rb") as f:
    model = pickle.load(f)


# Load saved encoders for categorical features
with open("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

# # Load saved scaler for feature scaling
with open("scaler.pkl", 'rb') as f:
    scaler = pickle.load(f)


app = Flask(__name__)


@app.route("/")
def home():
    return "🚀 Diabetes Prediction API is running on AWS EC2"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # All required features
    required_fields = ["blood_glucose_level", "HbA1c_level", "age", "hypertension", "heart_disease", "bmi","smoking_history", "gender"]

    # Check if all fields exist
    if not data or not all(field in data for field in required_fields):
        return jsonify({
            "error": "Missing required fields",
            "required_fields": required_fields
        }), 400

    try:
        # Convert numeric features
        blood_glucose_level = float(data["blood_glucose_level"])
        hba1c = float(data["HbA1c_level"])
        age = int(data["age"])
        hypertension = int(data["hypertension"])
        heart_disease = int(data["heart_disease"])
        bmi = float(data["bmi"])

        numeric_features = [blood_glucose_level, hba1c, age, hypertension, heart_disease, bmi]

        # Encode categorical features
        gender = encoders["gender"].transform([data["gender"]])[0]
        smoking_history = encoders["smoking_history"].transform([data["smoking_history"]])[0]

        # Combine numeric + encoded categorical for scaling
        features_to_scale = numeric_features + [smoking_history, gender]

        columns = [
            "blood_glucose_level",
            "HbA1c_level",
            "age",
            "hypertension",
            "heart_disease",
            "bmi",
            "smoking_history",
            "gender"
        ]

        input_df = pd.DataFrame([features_to_scale], columns=columns)
        scaled_features = scaler.transform(input_df)
        scaled_df = pd.DataFrame(scaled_features, columns=columns)
        prediction = model.predict(scaled_df)

        # Record input + prediction
        record = {
            "input": {
                "blood_glucose_level": blood_glucose_level,
                "HbA1c_level": hba1c,
                "age": age,
                "hypertension": hypertension,
                "heart_disease": heart_disease,
                "bmi": bmi,
                "smoking_history": data["smoking_history"],
                "gender": data["gender"]
            },
            "prediction": int(prediction[0]),
            "timestamp": str(datetime.now())
        }

        file_name = f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        # S3 saving logic can be added here if needed

        # Return prediction
        return jsonify({
            "diabetes_prediction": record["prediction"]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)