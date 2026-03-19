"""
app.py — Customer Churn Intelligence Dashboard
Run: streamlit run src/app.py
"""

import os, sys, json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import joblib

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import ChurnFeatureEngineer, MULTI_CAT_COLS, NUMERIC_COLS

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Syne', sans-serif !important; }
code, .mono { font-family: 'DM Mono', monospace !important; }

[data-testid="stSidebar"] {
    background: #0d0d0d;
    border-right: 1px solid #1f1f1f;
}
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }

.metric-card {
    background: #111;
    border: 1px solid #222;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
}
.metric-card .label {
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #666;
    font-family: 'DM Mono', monospace;
}
.metric-card .value {
    font-size: 36px;
    font-weight: 800;
    font-family: 'Syne', sans-serif;
    margin-top: 4px;
}
.risk-high   { color: #ff4d4d; }
.risk-medium { color: #ffaa00; }
.risk-low    { color: #00e5a0; }

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #1f1f1f;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'DM Mono', monospace;
    font-size: 13px;
    letter-spacing: 0.05em;
}
</style>
""", unsafe_allow_html=True)

BASE = os.path.join(os.path.dirname(__file__), "..")

# ── Load assets ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    path = os.path.join(BASE, "models", "churn_pipeline.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_data
def load_meta():
    path = os.path.join(BASE, "models", "metadata.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)

@st.cache_data
def load_data():
    path = os.path.join(BASE, "data", "telco_churn.csv")
    df = pd.read_csv(path)
    eng = ChurnFeatureEngineer()
    return eng.transform(df)

pipeline = load_model()
meta     = load_meta()
df       = load_data()
df["Churn_bin"] = (df["Churn"] == "Yes").astype(int) if df["Churn"].dtype == object else df["Churn"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 Churn Intelligence")
    st.markdown("---")
    st.markdown("**Model**: XGBoost + SMOTE")
    st.markdown("**Dataset**: Telco Customer Churn")
    if meta:
        st.markdown(f"**ROC-AUC**: `{meta.get('roc_auc', 'N/A')}`")
        st.markdown(f"**F1 Score**: `{meta.get('f1', 'N/A')}`")
        st.markdown(f"**Threshold**: `{meta.get('threshold', 0.5)}`")
    st.markdown("---")
    page = st.radio("Navigate", ["📊 Overview", "🔮 Predict", "🔍 Explore"])

# ── Overview ─────────────────────────────────────────────────────────────────
if page == "📊 Overview":
    st.markdown("# Customer Churn Intelligence")
    st.markdown("Real-time churn analytics & ML predictions for Telco customers.")
    st.markdown("---")

    churn_rate = df["Churn_bin"].mean()
    avg_monthly = df["MonthlyCharges"].mean()
    avg_tenure  = df["tenure"].mean()
    at_risk     = int(df["risky_combo"].sum())

    c1, c2, c3, c4 = st.columns(4)
    for col, label, val, cls in [
        (c1, "Churn Rate",        f"{churn_rate:.1%}", "risk-high"),
        (c2, "Avg Monthly Charge",f"${avg_monthly:.0f}", "risk-medium"),
        (c3, "Avg Tenure (mo)",   f"{avg_tenure:.0f}",   "risk-low"),
        (c4, "High-Risk Combos",  str(at_risk),           "risk-high"),
    ]:
        col.markdown(f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value {cls}">{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:
        st.markdown("### Churn by Contract Type")
        ct = df.groupby("Contract")["Churn_bin"].mean().reset_index()
        ct.columns = ["Contract", "Churn Rate"]
        fig = px.bar(ct, x="Contract", y="Churn Rate",
                     color="Churn Rate",
                     color_continuous_scale=["#00e5a0", "#ffaa00", "#ff4d4d"],
                     template="plotly_dark")
        fig.update_layout(paper_bgcolor="#0e0e0e", plot_bgcolor="#0e0e0e",
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("### Tenure Distribution by Churn")
        fig2 = px.histogram(df, x="tenure", color="Churn",
                            barmode="overlay", nbins=30,
                            color_discrete_map={"Yes": "#ff4d4d", "No": "#00e5a0"},
                            template="plotly_dark")
        fig2.update_layout(paper_bgcolor="#0e0e0e", plot_bgcolor="#0e0e0e")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Monthly Charges vs Churn Risk")
    fig3 = px.box(df, x="Contract", y="MonthlyCharges", color="Churn",
                  color_discrete_map={"Yes": "#ff4d4d", "No": "#00e5a0"},
                  template="plotly_dark")
    fig3.update_layout(paper_bgcolor="#0e0e0e", plot_bgcolor="#0e0e0e")
    st.plotly_chart(fig3, use_container_width=True)

    if meta and "confusion_matrix" in meta:
        st.markdown("### Model Confusion Matrix")
        cm = meta["confusion_matrix"]
        fig4 = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual"),
            x=["Stay", "Churn"], y=["Stay", "Churn"],
            text_auto=True,
            color_continuous_scale="RdYlGn_r",
            template="plotly_dark",
        )
        fig4.update_layout(paper_bgcolor="#0e0e0e")
        st.plotly_chart(fig4, use_container_width=True)

# ── Predict ───────────────────────────────────────────────────────────────────
elif page == "🔮 Predict":
    st.markdown("# Predict Churn for a Customer")
    st.markdown("Enter customer details below to get a churn probability score.")

    if pipeline is None:
        st.error("⚠️ Model not found. Run `python src/train.py` first.")
        st.stop()

    threshold = meta.get("threshold", 0.5)

    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            gender          = st.selectbox("Gender", ["Male", "Female"])
            senior          = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner         = st.selectbox("Partner", ["Yes", "No"])
            dependents      = st.selectbox("Dependents", ["No", "Yes"])
            tenure          = st.slider("Tenure (months)", 0, 72, 12)
            phone_service   = st.selectbox("Phone Service", ["Yes", "No"])

        with col2:
            multiple_lines  = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet        = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_sec      = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_bk       = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            device_prot     = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support    = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])

        with col3:
            streaming_tv    = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_mv    = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            contract        = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless       = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment         = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5)
            total_charges   = st.number_input("Total Charges ($)", 0.0, 9000.0,
                                               float(tenure * monthly_charges), step=1.0)

        submitted = st.form_submit_button("🔮 Predict Churn Risk", use_container_width=True)

    if submitted:
        row = pd.DataFrame([{
            "customerID":       "DEMO-001",
            "gender":           gender,
            "SeniorCitizen":    1 if senior == "Yes" else 0,
            "Partner":          partner,
            "Dependents":       dependents,
            "tenure":           tenure,
            "PhoneService":     phone_service,
            "MultipleLines":    multiple_lines,
            "InternetService":  internet,
            "OnlineSecurity":   online_sec,
            "OnlineBackup":     online_bk,
            "DeviceProtection": device_prot,
            "TechSupport":      tech_support,
            "StreamingTV":      streaming_tv,
            "StreamingMovies":  streaming_mv,
            "Contract":         contract,
            "PaperlessBilling": paperless,
            "PaymentMethod":    payment,
            "MonthlyCharges":   monthly_charges,
            "TotalCharges":     str(total_charges),
            "Churn":            "No",
        }])

        eng = ChurnFeatureEngineer()
        X_input = eng.transform(row).drop(columns=["Churn"], errors="ignore")
        prob = pipeline.predict_proba(X_input)[0][1]

        risk_pct = f"{prob:.1%}"
        if prob >= threshold:
            risk_cls, risk_label, emoji = "risk-high", "HIGH RISK", "🔴"
        elif prob >= 0.35:
            risk_cls, risk_label, emoji = "risk-medium", "MEDIUM RISK", "🟡"
        else:
            risk_cls, risk_label, emoji = "risk-low", "LOW RISK", "🟢"

        st.markdown("---")
        rc1, rc2, rc3 = st.columns([1, 2, 1])
        with rc2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="label">Churn Probability</div>
                <div class="value {risk_cls}">{risk_pct}</div>
                <div class="label" style="margin-top:8px">{emoji} {risk_label}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Churn Risk Score", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": "#ff4d4d" if prob > threshold else "#00e5a0"},
                "steps": [
                    {"range": [0, 35],  "color": "#0d2e1a"},
                    {"range": [35, threshold*100], "color": "#2e2000"},
                    {"range": [threshold*100, 100], "color": "#2e0000"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
            number={"suffix": "%"}
        ))
        fig.update_layout(
            paper_bgcolor="#0e0e0e", font_color="white", height=300
        )
        st.plotly_chart(fig, use_container_width=True)

        # Key factors
        st.markdown("### Key Risk Factors (Rule-Based)")
        factors = []
        if contract == "Month-to-month":
            factors.append("📋 Month-to-month contract — 3× higher churn risk")
        if payment == "Electronic check":
            factors.append("💳 Electronic check payment — correlated with higher churn")
        if tenure < 12:
            factors.append(f"📅 Low tenure ({tenure} months) — early churn window")
        if monthly_charges > 70:
            factors.append(f"💰 High monthly charges (${monthly_charges}) — price-sensitive zone")
        if internet == "Fiber optic" and online_sec == "No":
            factors.append("🔒 Fiber optic with no Online Security — common churner profile")
        if not factors:
            factors.append("✅ No major risk flags detected")
        for f in factors:
            st.markdown(f"- {f}")

# ── Explore ───────────────────────────────────────────────────────────────────
elif page == "🔍 Explore":
    st.markdown("# Data Explorer")

    tab1, tab2, tab3 = st.tabs(["📋 Raw Data", "📈 Feature Distributions", "🧮 Correlations"])

    with tab1:
        search = st.text_input("Filter by any column value")
        display_df = df.copy()
        if search:
            mask = display_df.apply(
                lambda col: col.astype(str).str.contains(search, case=False)
            ).any(axis=1)
            display_df = display_df[mask]
        st.dataframe(display_df.head(500), use_container_width=True)
        st.caption(f"Showing {min(500, len(display_df))} of {len(display_df)} rows")

    with tab2:
        col = st.selectbox("Choose a feature", df.select_dtypes(include=np.number).columns.tolist())
        fig = px.histogram(df, x=col, color="Churn",
                           barmode="overlay",
                           color_discrete_map={"Yes": "#ff4d4d", "No": "#00e5a0"},
                           template="plotly_dark", nbins=30)
        fig.update_layout(paper_bgcolor="#0e0e0e", plot_bgcolor="#0e0e0e")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        numeric_df = df.select_dtypes(include=np.number)
        corr = numeric_df.corr()
        fig = px.imshow(corr, text_auto=".2f",
                        color_continuous_scale="RdBu_r",
                        template="plotly_dark", aspect="auto")
        fig.update_layout(paper_bgcolor="#0e0e0e", height=600)
        st.plotly_chart(fig, use_container_width=True)
