"""
predict.py — Single-customer churn predictor (CLI)
Usage:
    python src/predict.py                          # interactive prompts
    python src/predict.py --json '{"tenure":2,...}'# JSON input
    python src/predict.py --demo                   # run 3 demo profiles
"""

import os, sys, json, argparse
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import ChurnFeatureEngineer

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "churn_pipeline.pkl")
META_PATH  = os.path.join(os.path.dirname(__file__), "..", "models", "metadata.json")

DEMO_PROFILES = [
    {
        "name": "High-Risk Alice",
        "data": {
            "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
            "Dependents": "No", "tenure": 2, "PhoneService": "Yes",
            "MultipleLines": "No", "InternetService": "Fiber optic",
            "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No",
            "StreamingTV": "No", "StreamingMovies": "No",
            "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 85.5, "TotalCharges": "171.00",
        }
    },
    {
        "name": "Medium-Risk Bob",
        "data": {
            "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes",
            "Dependents": "No", "tenure": 14, "PhoneService": "Yes",
            "MultipleLines": "Yes", "InternetService": "DSL",
            "OnlineSecurity": "Yes", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No",
            "StreamingTV": "Yes", "StreamingMovies": "No",
            "Contract": "One year", "PaperlessBilling": "Yes",
            "PaymentMethod": "Mailed check",
            "MonthlyCharges": 60.2, "TotalCharges": "842.80",
        }
    },
    {
        "name": "Low-Risk Carol",
        "data": {
            "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
            "Dependents": "Yes", "tenure": 55, "PhoneService": "Yes",
            "MultipleLines": "Yes", "InternetService": "Fiber optic",
            "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
            "DeviceProtection": "Yes", "TechSupport": "Yes",
            "StreamingTV": "Yes", "StreamingMovies": "Yes",
            "Contract": "Two year", "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 105.0, "TotalCharges": "5775.00",
        }
    },
]


def load_model():
    if not os.path.exists(MODEL_PATH):
        print("❌  Model not found. Run: python src/train.py")
        sys.exit(1)
    pipeline = joblib.load(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    return pipeline, meta


def predict_customer(pipeline, meta, customer: dict) -> dict:
    threshold = meta.get("threshold", 0.5)
    row = pd.DataFrame([customer])

    # Add dummy Churn so engineer doesn't fail
    if "Churn" not in row.columns:
        row["Churn"] = "No"
    if "customerID" not in row.columns:
        row["customerID"] = "PRED-001"

    eng = ChurnFeatureEngineer()
    X   = eng.transform(row).drop(columns=["Churn"], errors="ignore")
    prob = pipeline.predict_proba(X)[0][1]
    pred = int(prob >= threshold)

    if prob >= 0.65:
        risk, emoji = "HIGH", "🔴"
    elif prob >= threshold:
        risk, emoji = "MEDIUM-HIGH", "🟠"
    elif prob >= 0.35:
        risk, emoji = "MEDIUM", "🟡"
    else:
        risk, emoji = "LOW", "🟢"

    return {
        "probability": round(float(prob), 4),
        "prediction":  pred,
        "risk_level":  risk,
        "emoji":       emoji,
        "threshold":   threshold,
    }


def print_result(name: str, result: dict):
    bar_len  = 30
    filled   = int(result["probability"] * bar_len)
    bar      = "█" * filled + "░" * (bar_len - filled)
    print()
    print(f"  {'─'*44}")
    print(f"  Customer : {name}")
    print(f"  {'─'*44}")
    print(f"  Risk     : {result['emoji']}  {result['risk_level']}")
    print(f"  Prob     : {result['probability']:.1%}   [{bar}]")
    print(f"  Decision : {'⚠️  LIKELY TO CHURN' if result['prediction'] else '✅  LIKELY TO STAY'}")
    print(f"  Threshold: {result['threshold']}")
    print(f"  {'─'*44}")


def interactive_mode(pipeline, meta):
    print("\n🔮  Interactive Churn Predictor")
    print("    Press Enter to accept defaults.\n")

    def ask(prompt, default):
        val = input(f"  {prompt} [{default}]: ").strip()
        return val if val else default

    customer = {
        "gender":           ask("Gender (Male/Female)", "Male"),
        "SeniorCitizen":    int(ask("Senior Citizen (0/1)", "0")),
        "Partner":          ask("Partner (Yes/No)", "No"),
        "Dependents":       ask("Dependents (Yes/No)", "No"),
        "tenure":           int(ask("Tenure (months)", "12")),
        "PhoneService":     ask("Phone Service (Yes/No)", "Yes"),
        "MultipleLines":    ask("Multiple Lines (Yes/No/No phone service)", "No"),
        "InternetService":  ask("Internet (DSL/Fiber optic/No)", "Fiber optic"),
        "OnlineSecurity":   ask("Online Security (Yes/No/No internet service)", "No"),
        "OnlineBackup":     ask("Online Backup (Yes/No/No internet service)", "No"),
        "DeviceProtection": ask("Device Protection (Yes/No/No internet service)", "No"),
        "TechSupport":      ask("Tech Support (Yes/No/No internet service)", "No"),
        "StreamingTV":      ask("Streaming TV (Yes/No/No internet service)", "No"),
        "StreamingMovies":  ask("Streaming Movies (Yes/No/No internet service)", "No"),
        "Contract":         ask("Contract (Month-to-month/One year/Two year)", "Month-to-month"),
        "PaperlessBilling": ask("Paperless Billing (Yes/No)", "Yes"),
        "PaymentMethod":    ask("Payment (Electronic check/Mailed check/Bank transfer (automatic)/Credit card (automatic))", "Electronic check"),
        "MonthlyCharges":   float(ask("Monthly Charges ($)", "70.0")),
        "TotalCharges":     ask("Total Charges ($)", "840.0"),
    }
    result = predict_customer(pipeline, meta, customer)
    print_result("Customer", result)


def main():
    parser = argparse.ArgumentParser(description="Churn Predictor CLI")
    parser.add_argument("--demo",   action="store_true", help="Run demo profiles")
    parser.add_argument("--json",   type=str,            help="JSON customer dict")
    args = parser.parse_args()

    pipeline, meta = load_model()

    if args.demo:
        print("\n🎭  Demo Profiles\n")
        for profile in DEMO_PROFILES:
            result = predict_customer(pipeline, meta, profile["data"])
            print_result(profile["name"], result)

    elif args.json:
        customer = json.loads(args.json)
        result   = predict_customer(pipeline, meta, customer)
        print_result("Customer", result)
        print(json.dumps(result, indent=2))

    else:
        interactive_mode(pipeline, meta)


if __name__ == "__main__":
    main()
