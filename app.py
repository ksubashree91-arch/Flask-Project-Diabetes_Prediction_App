# app.py
from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# load model
MODEL_PATH = os.path.join("model", "diabetes_pipeline.pkl")
with open(MODEL_PATH, "rb") as f:
    pipeline = pickle.load(f)

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form values and convert to float
        features = [
            float(request.form.get("Pregnancies", 0)),
            float(request.form.get("Glucose", 0)),
            float(request.form.get("BloodPressure", 0)),
            float(request.form.get("SkinThickness", 0)),
            float(request.form.get("Insulin", 0)),
            float(request.form.get("BMI", 0)),
            float(request.form.get("DiabetesPedigreeFunction", 0)),
            float(request.form.get("Age", 0)),
        ]
        X = np.array([features])
        pred = pipeline.predict(X)[0]
        prob = pipeline.predict_proba(X)[0][1] if hasattr(pipeline, "predict_proba") else None
        label = "Diabetic" if pred == 1 else "Not Diabetic"
        probability = f"{prob:.2f}" if prob is not None else "N/A"
        return render_template("result.html", label=label, probability=probability)
    except Exception as e:
        return f"Error during prediction: {str(e)}", 400

if __name__ == "__main__":
    # Use port 5000 locally. Render/Gunicorn will start differently.
    app.run(host="0.0.0.0", port=5000, debug=True)
