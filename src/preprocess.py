"""
preprocess.py
Feature engineering + sklearn ColumnTransformer pipeline.
Only sklearn / pandas / numpy — zero external deps.
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

TARGET    = "Churn"
DROP_COLS = ["customerID"]

# Binary Yes/No columns (→ 0/1 after engineering)
BINARY_COLS = [
    "Partner", "Dependents", "PhoneService", "PaperlessBilling",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
# Categorical columns that need ordinal encoding
CAT_COLS = ["gender", "MultipleLines", "InternetService", "Contract", "PaymentMethod"]
# Raw numeric columns
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# All numeric features after engineering (for ColumnTransformer)
ALL_NUM = NUM_COLS + [
    "charge_per_month", "charge_vs_median", "num_services",
    "service_density", "tenure_group", "value_score",
]
# All binary/flag features (pass-through — already 0/1)
ALL_BIN = [
    "SeniorCitizen", "Partner", "Dependents", "PhoneService", "PaperlessBilling",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "risky_combo", "loyal_customer", "unprotected_digital", "price_shock",
]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Stateless transformer: cleans raw Telco CSV and adds 10 domain features.
    Safe for inference: Churn column is optional.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # ── Fix TotalCharges whitespace / NaN ─────────────────────────────────
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        bad = df["TotalCharges"].isna()
        df.loc[bad, "TotalCharges"] = df.loc[bad, "tenure"] * df.loc[bad, "MonthlyCharges"]

        # Drop ID
        df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

        # ── Encode binary Yes/No → 0/1 ────────────────────────────────────────
        for col in BINARY_COLS:
            if col in df.columns:
                df[col] = (df[col].astype(str).str.strip() == "Yes").astype(int)

        if TARGET in df.columns:
            df[TARGET] = (df[TARGET].astype(str).str.strip() == "Yes").astype(int)

        if "SeniorCitizen" not in df.columns:
            df["SeniorCitizen"] = 0

        # ── Engineered features ───────────────────────────────────────────────
        # 1. Normalised spend rate (corrects for tenure length)
        df["charge_per_month"] = df["TotalCharges"] / (df["tenure"] + 1)

        # 2. How expensive vs dataset median
        df["charge_vs_median"] = df["MonthlyCharges"] - df["MonthlyCharges"].median()

        # 3. Number of add-on services (0–6)
        addon_cols = [c for c in [
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"
        ] if c in df.columns]
        df["num_services"] = df[addon_cols].sum(axis=1)

        # 4. Services per dollar (value efficiency)
        df["service_density"] = df["num_services"] / (df["MonthlyCharges"] + 1)

        # 5. Tenure group ordinal 0–4
        df["tenure_group"] = pd.cut(
            df["tenure"], bins=[-1, 6, 12, 24, 48, 72], labels=[0, 1, 2, 3, 4]
        ).astype(float)

        # 6. Highest-risk combo: month-to-month + electronic check
        if "Contract" in df.columns and "PaymentMethod" in df.columns:
            df["risky_combo"] = (
                (df["Contract"] == "Month-to-month") &
                (df["PaymentMethod"] == "Electronic check")
            ).astype(int)
        else:
            df["risky_combo"] = 0

        # 7. Long-term loyalty (≥3 years)
        df["loyal_customer"] = (df["tenure"] >= 36).astype(int)

        # 8. Fibre + no tech support → unresolved issues → churn signal
        if "InternetService" in df.columns:
            df["unprotected_digital"] = (
                (df["InternetService"] == "Fiber optic") &
                (df["TechSupport"] == 0)
            ).astype(int)
        else:
            df["unprotected_digital"] = 0

        # 9. Price shock: high charges on a new customer
        df["price_shock"] = (
            (df["MonthlyCharges"] > 70) & (df["tenure"] < 12)
        ).astype(int)

        # 10. Composite value score
        df["value_score"] = df["num_services"] * df["tenure"] / (df["MonthlyCharges"] + 1)

        return df


def build_preprocessor() -> ColumnTransformer:
    """
    ColumnTransformer applied AFTER ChurnFeatureEngineer.
    Numerics  → median-impute → StandardScale
    Binaries  → passthrough (already 0/1)
    Cats      → mode-impute → OrdinalEncode
    """
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer([
        ("num", num_pipe,      ALL_NUM),
        ("bin", "passthrough", ALL_BIN),
        ("cat", cat_pipe,      CAT_COLS),
    ], remainder="drop", verbose_feature_names_out=True)


def get_feature_names(ct: ColumnTransformer) -> list:
    try:
        return [n.split("__")[-1] for n in ct.get_feature_names_out()]
    except Exception:
        return [f"f{i}" for i in range(200)]


def load_and_split(path: str, test_size: float = 0.2, random_state: int = 42):
    raw = pd.read_csv(path)
    df  = ChurnFeatureEngineer().transform(raw)
    X   = df.drop(columns=[TARGET])
    y   = df[TARGET].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
