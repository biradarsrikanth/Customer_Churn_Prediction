"""
explain.py
SHAP-based explainability for the churn pipeline.
Works with the ImbPipeline: extracts the preprocessor + XGB steps.
"""

import numpy as np
import pandas as pd
import shap
import joblib
import os


def get_shap_explainer(pipeline, X_sample: pd.DataFrame):
    """
    Build a TreeExplainer from the XGB step, using transformed data.
    Returns (explainer, shap_values, transformed_X, feature_names).
    """
    # Extract sub-pipeline without SMOTE (SMOTE has no transform)
    prep  = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]

    X_transformed = prep.transform(X_sample)

    # Get feature names from ColumnTransformer
    try:
        feature_names = prep.get_feature_names_out()
    except Exception:
        feature_names = [f"f{i}" for i in range(X_transformed.shape[1])]

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)

    return explainer, shap_values, X_transformed, list(feature_names)


def top_shap_features(shap_values, feature_names: list, n: int = 10) -> pd.DataFrame:
    """Return DataFrame of top-N features by mean |SHAP| value."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({
        "feature":    feature_names,
        "importance": mean_abs,
    }).sort_values("importance", ascending=False).head(n).reset_index(drop=True)
    return df


def individual_shap(pipeline, X_row: pd.DataFrame) -> pd.DataFrame:
    """
    SHAP breakdown for a single customer row.
    Returns DataFrame with feature, value, shap_value columns.
    """
    prep  = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]

    X_t = prep.transform(X_row)
    try:
        feature_names = list(prep.get_feature_names_out())
    except Exception:
        feature_names = [f"f{i}" for i in range(X_t.shape[1])]

    explainer   = shap.TreeExplainer(model)
    shap_vals   = explainer.shap_values(X_t)[0]

    df = pd.DataFrame({
        "feature":    feature_names,
        "value":      X_t[0],
        "shap_value": shap_vals,
    }).sort_values("shap_value", key=abs, ascending=False)

    return df
