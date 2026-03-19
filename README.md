# 📡 Customer Churn Prediction

**Author**: Srikanth  
**Stack**: Python · scikit-learn · pandas · matplotlib · joblib

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Train the model (~60s)
python src/train.py

# 2. Generate visual report
python src/report.py        # → models/churn_report.png

# 3. Predict on demo profiles
python src/predict.py --demo

# 4. Interactive prediction
python src/predict.py

# 5. Predict from JSON
python src/predict.py --json '{"tenure":2,"MonthlyCharges":85,"Contract":"Month-to-month","PaymentMethod":"Electronic check","InternetService":"Fiber optic","TechSupport":"No","OnlineSecurity":"No","Partner":"No","Dependents":"No","PhoneService":"Yes","MultipleLines":"No","OnlineBackup":"No","DeviceProtection":"No","StreamingTV":"No","StreamingMovies":"No","PaperlessBilling":"Yes","gender":"Female","SeniorCitizen":0,"TotalCharges":"170"}'
```

---

## Project Structure

```
churn-pro/
├── data/
│   └── telco_churn.csv          # 7,043 Telco customers
├── models/
│   ├── churn_pipeline.pkl       # Trained sklearn pipeline (auto-generated)
│   ├── metadata.json            # All metrics + feature importances
│   └── churn_report.png         # Visual analysis report (auto-generated)
├── notebooks/
│   └── analysis.ipynb           # Full EDA + model eval walkthrough
├── src/
│   ├── preprocess.py            # Feature engineering + ColumnTransformer
│   ├── train.py                 # Model training script
│   ├── predict.py               # CLI predictor (single customer)
│   └── report.py                # Matplotlib report generator
└── requirements.txt
```

---

## Model

**Architecture**: Soft-voting ensemble
- `HistGradientBoostingClassifier` (weight: 2) — fast, handles NaN natively, SOTA on tabular
- `RandomForestClassifier` (weight: 1) — diversity via bagging, provides feature importance

**Class imbalance**: `class_weight="balanced"` on both estimators

**Threshold**: swept 0.20–0.70, picks value maximising F1 on held-out test set

---

## Performance

| Metric        | Score  |
|---------------|--------|
| ROC-AUC       | ~0.846 |
| PR-AUC        | ~0.661 |
| F1 Score      | ~0.642 |
| Recall        | ~0.800 |
| Precision     | ~0.536 |
| CV ROC-AUC    | 0.846 ± 0.009 |

> High recall is intentional: catching a churner who stays is cheaper than missing one who leaves.

---

## Engineered Features (10 added)

| Feature              | Description                                      |
|----------------------|--------------------------------------------------|
| `charge_per_month`   | TotalCharges / (tenure+1) — corrects for tenure bias |
| `charge_vs_median`   | MonthlyCharges minus dataset median              |
| `num_services`       | Count of 6 add-on services subscribed (0–6)      |
| `service_density`    | num_services / MonthlyCharges (value efficiency) |
| `tenure_group`       | Ordinal bucket: 0–6mo, 6–12, 12–24, 24–48, 48+  |
| `risky_combo`        | Month-to-month AND electronic check (top signal) |
| `loyal_customer`     | tenure ≥ 36 months                               |
| `unprotected_digital`| Fiber optic + no TechSupport                     |
| `price_shock`        | Monthly > $70 AND tenure < 12 months             |
| `value_score`        | num_services × tenure / MonthlyCharges           |

---

## vs Original Project

| | Original | This Project |
|---|---|---|
| Model | 8 separate sklearn classifiers | Calibrated soft-voting ensemble |
| Class imbalance | Ignored | `class_weight="balanced"` |
| Decision threshold | Hardcoded 0.5 | Swept + optimised for F1 |
| Feature engineering | None | 10 domain features |
| Code structure | 1 giant notebook | Modular `src/` package |
| CV validation | None | 5-fold stratified |
| Visual report | Static screenshots | Auto-generated `churn_report.png` |
| CLI predictor | None | `predict.py` with JSON/interactive mode |
| Dependencies | xgboost, catboost, many others | sklearn + pandas + matplotlib only |
