"""
train.py — Churn model training
Pure sklearn, zero external dependencies.

Model    : Soft-voting ensemble — HistGradientBoosting + RandomForest
Imbalance: class_weight="balanced" / "balanced_subsample" on each estimator
Threshold: swept 0.20–0.70 to maximise F1
CV       : 5-fold stratified ROC-AUC + F1
Outputs  : models/churn_pipeline.pkl, models/metadata.json
"""

import os, sys, json, time
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    f1_score, precision_score, recall_score, confusion_matrix,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import build_preprocessor, load_and_split, get_feature_names

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "telco_churn.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def find_best_threshold(y_true, y_prob):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.20, 0.71, 0.01):
        s = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if s > best_f1:
            best_f1, best_t = s, t
    return round(float(best_t), 2), round(float(best_f1), 4)


def build_model_pipeline(preprocessor):
    hgbc = HistGradientBoostingClassifier(
        max_iter=500,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=20,
        l2_regularization=0.1,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        class_weight="balanced",
        random_state=42,
    )
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    ensemble = VotingClassifier(
        estimators=[("hgbc", hgbc), ("rf", rf)],
        voting="soft",
        weights=[2, 1],
    )
    return Pipeline([("prep", preprocessor), ("model", ensemble)])


def train():
    t0 = time.time()
    print("\n🚀  Customer Churn Predictor — Training")
    print("=" * 52)

    print("📂  Loading & engineering features …")
    X_train, X_test, y_train, y_test = load_and_split(DATA_PATH)
    print(f"    Train: {len(X_train):,}  |  Test: {len(X_test):,}")
    print(f"    Train churn rate: {y_train.mean():.1%}")

    pipeline = build_model_pipeline(build_preprocessor())

    print("\n🏋️   Fitting ensemble (HGBC + Random Forest) …")
    pipeline.fit(X_train, y_train)

    # ── Evaluate on test set ───────────────────────────────────────────────────
    print("\n📊  Evaluating …")
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    best_t, best_f1 = find_best_threshold(y_test, y_prob)
    y_pred = (y_prob >= best_t).astype(int)

    roc_auc = round(roc_auc_score(y_test, y_prob), 4)
    pr_auc  = round(average_precision_score(y_test, y_prob), 4)
    prec    = round(precision_score(y_test, y_pred, zero_division=0), 4)
    rec     = round(recall_score(y_test, y_pred, zero_division=0), 4)
    cm      = confusion_matrix(y_test, y_pred).tolist()

    print(f"  ROC-AUC  : {roc_auc}")
    print(f"  PR-AUC   : {pr_auc}")
    print(f"  F1 Score : {best_f1}  (threshold = {best_t})")
    print(f"  Precision: {prec}")
    print(f"  Recall   : {rec}")
    print()
    print(classification_report(y_test, y_pred, target_names=["Stay", "Churn"]))

    # ── 5-fold CV ──────────────────────────────────────────────────────────────
    print("🔁  5-fold stratified CV …")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_roc = cross_val_score(pipeline, X_train, y_train, cv=cv,
                              scoring="roc_auc", n_jobs=-1)
    cv_f1  = cross_val_score(pipeline, X_train, y_train, cv=cv,
                              scoring="f1", n_jobs=-1)
    print(f"  CV ROC-AUC : {cv_roc.mean():.4f} ± {cv_roc.std():.4f}")
    print(f"  CV F1      : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")

    # ── Feature importance from RF component ──────────────────────────────────
    feat_names  = get_feature_names(pipeline.named_steps["prep"])
    rf_est      = pipeline.named_steps["model"].estimators_[1]
    importances = rf_est.feature_importances_
    feat_imp    = sorted(
        zip(feat_names, [round(float(v), 6) for v in importances]),
        key=lambda x: x[1], reverse=True
    )

    # ── Save ───────────────────────────────────────────────────────────────────
    joblib.dump(pipeline, os.path.join(MODEL_DIR, "churn_pipeline.pkl"))

    meta = {
        "roc_auc":   roc_auc,
        "pr_auc":    pr_auc,
        "f1":        best_f1,
        "precision": prec,
        "recall":    rec,
        "threshold": best_t,
        "cv_roc_mean": round(float(cv_roc.mean()), 4),
        "cv_roc_std":  round(float(cv_roc.std()),  4),
        "cv_f1_mean":  round(float(cv_f1.mean()),  4),
        "cv_f1_std":   round(float(cv_f1.std()),   4),
        "confusion_matrix":   cm,
        "feature_importance": feat_imp,
        "n_train": int(len(X_train)),
        "n_test":  int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✅  Done in {round(time.time()-t0,1)}s")
    print("    Saved → models/churn_pipeline.pkl + models/metadata.json")
    return pipeline, meta


if __name__ == "__main__":
    train()
