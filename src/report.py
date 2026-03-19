"""
report.py — Generate a full visual analysis report as a PNG grid.
Run: python src/report.py
Output: models/churn_report.png

No plotly/streamlit — pure matplotlib.
"""

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import joblib

from sklearn.metrics import (
    roc_curve, precision_recall_curve,
    RocCurveDisplay, ConfusionMatrixDisplay,
    roc_auc_score, average_precision_score,
)
from sklearn.inspection import permutation_importance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import ChurnFeatureEngineer, load_and_split

BASE      = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE, "data", "telco_churn.csv")
MODEL_DIR = os.path.join(BASE, "models")
OUT_PATH  = os.path.join(MODEL_DIR, "churn_report.png")

# ── Palette ───────────────────────────────────────────────────────────────────
BG    = "#0f0f0f"
PANEL = "#161616"
STAY  = "#00c49a"
CHURN = "#ff4d6d"
ACC   = "#f5a623"
GRID  = "#2a2a2a"
TEXT  = "#e8e8e8"
MUTED = "#888888"

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    PANEL,
    "axes.edgecolor":    GRID,
    "axes.labelcolor":   TEXT,
    "axes.titlecolor":   TEXT,
    "xtick.color":       MUTED,
    "ytick.color":       MUTED,
    "text.color":        TEXT,
    "grid.color":        GRID,
    "grid.linewidth":    0.5,
    "font.family":       "monospace",
    "font.size":         9,
})


def load_assets():
    pipeline = joblib.load(os.path.join(MODEL_DIR, "churn_pipeline.pkl"))
    with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
        meta = json.load(f)
    raw = pd.read_csv(DATA_PATH)
    eng = ChurnFeatureEngineer()
    df  = eng.transform(raw)
    df["Churn_label"] = df["Churn"].map({1: "Churn", 0: "Stay"})
    X_train, X_test, y_train, y_test = load_and_split(DATA_PATH)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    return pipeline, meta, df, X_train, X_test, y_train, y_test, y_prob


def make_report():
    print("📊  Generating report …")
    pipeline, meta, df, X_train, X_test, y_train, y_test, y_prob = load_assets()

    fig = plt.figure(figsize=(20, 26), facecolor=BG)
    fig.suptitle("CUSTOMER CHURN INTELLIGENCE REPORT",
                 fontsize=18, fontweight="bold", color=TEXT, y=0.98,
                 fontfamily="monospace")

    gs = gridspec.GridSpec(5, 3, figure=fig, hspace=0.52, wspace=0.35,
                           top=0.95, bottom=0.03, left=0.06, right=0.97)

    # ── Row 0: KPI cards ──────────────────────────────────────────────────────
    kpis = [
        ("ROC-AUC",    f"{meta['roc_auc']:.4f}", STAY),
        ("PR-AUC",     f"{meta['pr_auc']:.4f}",  ACC),
        ("F1 Score",   f"{meta['f1']:.4f}",       ACC),
        ("Recall",     f"{meta['recall']:.4f}",   CHURN),
        ("Precision",  f"{meta['precision']:.4f}",MUTED),
        ("CV ROC-AUC", f"{meta['cv_roc_mean']:.4f} ±{meta['cv_roc_std']:.4f}", STAY),
    ]
    # use the full top row as one axis per KPI
    gs_kpi = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=gs[0, :], wspace=0.2)
    for i, (label, val, color) in enumerate(kpis):
        ax = fig.add_subplot(gs_kpi[i])
        ax.set_facecolor(PANEL)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_edgecolor(color); spine.set_linewidth(1.5); spine.set_visible(True)
        ax.text(0.5, 0.62, val, ha="center", va="center",
                fontsize=15, fontweight="bold", color=color)
        ax.text(0.5, 0.22, label, ha="center", va="center",
                fontsize=8, color=MUTED)

    # ── Row 1 col 0: Churn distribution ───────────────────────────────────────
    ax1 = fig.add_subplot(gs[1, 0])
    counts = df["Churn_label"].value_counts()
    bars = ax1.bar(counts.index, counts.values,
                   color=[CHURN if l == "Churn" else STAY for l in counts.index],
                   edgecolor=BG, linewidth=1.5, width=0.5)
    for bar, val in zip(bars, counts.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                 f"{val:,}\n({val/len(df):.1%})", ha="center", fontsize=8, color=TEXT)
    ax1.set_title("Churn Distribution", fontweight="bold")
    ax1.set_ylabel("Customers"); ax1.grid(axis="y", alpha=0.4)
    ax1.set_ylim(0, counts.max() * 1.18)

    # ── Row 1 col 1: Churn rate by contract ───────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 1])
    if "Contract" in df.columns:
        ct = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False)
        colors = [CHURN if v > 0.35 else ACC if v > 0.15 else STAY for v in ct.values]
        bars = ax2.barh(ct.index, ct.values, color=colors, edgecolor=BG, height=0.5)
        for bar, val in zip(bars, ct.values):
            ax2.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                     f"{val:.1%}", va="center", fontsize=8, color=TEXT)
    ax2.set_title("Churn Rate by Contract", fontweight="bold")
    ax2.set_xlabel("Churn Rate"); ax2.grid(axis="x", alpha=0.4)

    # ── Row 1 col 2: Churn rate by payment method ─────────────────────────────
    ax3 = fig.add_subplot(gs[1, 2])
    if "PaymentMethod" in df.columns:
        pm = df.groupby("PaymentMethod")["Churn"].mean().sort_values(ascending=False)
        labels = [l.replace(" (automatic)", "\n(auto)").replace(" check", "\ncheck")
                  for l in pm.index]
        colors = [CHURN if v > 0.35 else ACC if v > 0.2 else STAY for v in pm.values]
        bars = ax3.barh(labels, pm.values, color=colors, edgecolor=BG, height=0.5)
        for bar, val in zip(bars, pm.values):
            ax3.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                     f"{val:.1%}", va="center", fontsize=8, color=TEXT)
    ax3.set_title("Churn Rate by Payment Method", fontweight="bold")
    ax3.set_xlabel("Churn Rate"); ax3.grid(axis="x", alpha=0.4)

    # ── Row 2 col 0: Tenure distribution ──────────────────────────────────────
    ax4 = fig.add_subplot(gs[2, 0])
    stay_tenure  = df[df["Churn"] == 0]["tenure"]
    churn_tenure = df[df["Churn"] == 1]["tenure"]
    bins = np.linspace(0, 72, 25)
    ax4.hist(stay_tenure,  bins=bins, color=STAY,  alpha=0.7, label="Stay",  density=True)
    ax4.hist(churn_tenure, bins=bins, color=CHURN, alpha=0.7, label="Churn", density=True)
    ax4.set_title("Tenure Distribution by Churn", fontweight="bold")
    ax4.set_xlabel("Tenure (months)"); ax4.set_ylabel("Density")
    ax4.legend(facecolor=PANEL, edgecolor=GRID)
    ax4.grid(alpha=0.4)

    # ── Row 2 col 1: Monthly charges distribution ─────────────────────────────
    ax5 = fig.add_subplot(gs[2, 1])
    stay_mc  = df[df["Churn"] == 0]["MonthlyCharges"]
    churn_mc = df[df["Churn"] == 1]["MonthlyCharges"]
    bins2 = np.linspace(18, 120, 25)
    ax5.hist(stay_mc,  bins=bins2, color=STAY,  alpha=0.7, label="Stay",  density=True)
    ax5.hist(churn_mc, bins=bins2, color=CHURN, alpha=0.7, label="Churn", density=True)
    ax5.set_title("Monthly Charges by Churn", fontweight="bold")
    ax5.set_xlabel("Monthly Charges ($)"); ax5.set_ylabel("Density")
    ax5.legend(facecolor=PANEL, edgecolor=GRID)
    ax5.grid(alpha=0.4)

    # ── Row 2 col 2: Services count by churn ──────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 2])
    if "num_services" in df.columns:
        ns = df.groupby("num_services")["Churn"].mean()
        ax6.plot(ns.index, ns.values, color=CHURN, marker="o",
                 linewidth=2, markersize=6)
        ax6.fill_between(ns.index, ns.values, alpha=0.15, color=CHURN)
        ax6.axhline(df["Churn"].mean(), color=ACC, linestyle="--",
                    linewidth=1, label=f"Avg ({df['Churn'].mean():.1%})")
    ax6.set_title("Churn Rate vs Num Services", fontweight="bold")
    ax6.set_xlabel("Number of Add-on Services"); ax6.set_ylabel("Churn Rate")
    ax6.legend(facecolor=PANEL, edgecolor=GRID)
    ax6.grid(alpha=0.4)

    # ── Row 3 col 0: ROC curve ────────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[3, 0])
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax7.plot(fpr, tpr, color=STAY, linewidth=2,
             label=f"AUC = {meta['roc_auc']:.4f}")
    ax7.plot([0,1],[0,1], color=MUTED, linestyle="--", linewidth=1)
    ax7.fill_between(fpr, tpr, alpha=0.1, color=STAY)
    ax7.set_title("ROC Curve", fontweight="bold")
    ax7.set_xlabel("False Positive Rate"); ax7.set_ylabel("True Positive Rate")
    ax7.legend(facecolor=PANEL, edgecolor=GRID)
    ax7.grid(alpha=0.4)

    # ── Row 3 col 1: Precision-Recall curve ───────────────────────────────────
    ax8 = fig.add_subplot(gs[3, 1])
    prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)
    ax8.plot(rec_c, prec_c, color=ACC, linewidth=2,
             label=f"PR-AUC = {meta['pr_auc']:.4f}")
    ax8.axhline(y_test.mean(), color=MUTED, linestyle="--",
                linewidth=1, label=f"Baseline ({y_test.mean():.2f})")
    ax8.fill_between(rec_c, prec_c, alpha=0.1, color=ACC)
    ax8.set_title("Precision-Recall Curve", fontweight="bold")
    ax8.set_xlabel("Recall"); ax8.set_ylabel("Precision")
    ax8.legend(facecolor=PANEL, edgecolor=GRID)
    ax8.grid(alpha=0.4)

    # ── Row 3 col 2: Confusion matrix ─────────────────────────────────────────
    ax9 = fig.add_subplot(gs[3, 2])
    threshold = meta.get("threshold", 0.5)
    y_pred = (y_prob >= threshold).astype(int)
    cm_data = np.array(meta["confusion_matrix"])
    im = ax9.imshow(cm_data, cmap="RdYlGn", aspect="auto")
    ax9.set_xticks([0, 1]); ax9.set_yticks([0, 1])
    ax9.set_xticklabels(["Stay", "Churn"], color=TEXT)
    ax9.set_yticklabels(["Stay", "Churn"], color=TEXT)
    for i in range(2):
        for j in range(2):
            ax9.text(j, i, f"{cm_data[i,j]:,}", ha="center", va="center",
                     fontsize=14, fontweight="bold", color="black")
    ax9.set_title(f"Confusion Matrix (t={threshold})", fontweight="bold")
    ax9.set_xlabel("Predicted"); ax9.set_ylabel("Actual")

    # ── Row 4: Feature importance ─────────────────────────────────────────────
    ax10 = fig.add_subplot(gs[4, :])
    fi = meta.get("feature_importance", [])[:20]
    if fi:
        names  = [f[0] for f in fi]
        values = [f[1] for f in fi]
        norm   = np.array(values) / max(values)
        colors = [CHURN if n > 0.6 else ACC if n > 0.3 else STAY for n in norm]
        bars = ax10.barh(names[::-1], values[::-1], color=colors[::-1],
                         edgecolor=BG, height=0.65)
        for bar, val in zip(bars, values[::-1]):
            ax10.text(val + max(values)*0.005, bar.get_y() + bar.get_height()/2,
                      f"{val:.4f}", va="center", fontsize=7.5, color=TEXT)
    ax10.set_title("Top 20 Feature Importances (Random Forest component)",
                   fontweight="bold")
    ax10.set_xlabel("Importance"); ax10.grid(axis="x", alpha=0.4)
    patches = [
        mpatches.Patch(color=CHURN, label="High importance"),
        mpatches.Patch(color=ACC,   label="Medium"),
        mpatches.Patch(color=STAY,  label="Low"),
    ]
    ax10.legend(handles=patches, facecolor=PANEL, edgecolor=GRID,
                loc="lower right", fontsize=8)

    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"✅  Report saved → {OUT_PATH}")
    return OUT_PATH


if __name__ == "__main__":
    make_report()
