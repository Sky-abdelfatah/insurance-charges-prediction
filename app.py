#streamlit run C:\Users\L\Desktop\ml\app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    VotingRegressor
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Insurance Charges Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'DM Serif Display', serif !important; font-weight: 400 !important; }

[data-testid="stSidebar"] { background: #f8faf9; border-right: 1px solid #e2ede9; }
[data-testid="stSidebar"] .block-container { padding-top: 2rem; }

.metric-card {
    background: white;
    border: 1px solid #e2ede9;
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}
.metric-label { font-size: 11px; text-transform: uppercase; letter-spacing: .07em; color: #6b8f82; margin-bottom: 4px; }
.metric-value { font-size: 26px; font-family: 'DM Serif Display', serif; color: #085041; }
.metric-sub   { font-size: 12px; color: #9ab8af; margin-top: 2px; }

.result-box {
    border-radius: 14px;
    padding: 1.6rem 2rem;
    margin-top: 1rem;
    border-left: 5px solid;
}
.result-low    { background:#e8f7f2; border-color:#1D9E75; }
.result-medium { background:#fef8ec; border-color:#BA7517; }
.result-high   { background:#fdf0ec; border-color:#D85A30; }

.result-amount { font-size: 44px; font-family: 'DM Serif Display', serif; }
.amount-low    { color: #085041; }
.amount-medium { color: #633806; }
.amount-high   { color: #993C1D; }

.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 99px;
    font-size: 12px;
    font-weight: 500;
    margin-bottom: 6px;
}
.badge-low    { background:#d1f0e5; color:#085041; }
.badge-medium { background:#fdeac8; color:#633806; }
.badge-high   { background:#f9d5c8; color:#993C1D; }

</style>
""", unsafe_allow_html=True)


# ── Data & Model loading ───────────────────────────────────────────────────────
@st.cache_data
def load_and_train():
    csv_path = os.path.join(os.path.dirname(__file__), "insurance.csv")
    if not os.path.exists(csv_path):
        st.error("⚠️  `insurance.csv` not found. Place it in the same folder as `app.py`.")
        st.stop()

    df = pd.read_csv(csv_path)

    # ========== معالجة القيم المفقودة (NaN) ==========
    for col in ["age", "bmi", "children", "charges"]:
        df[col] = df[col].fillna(df[col].mean())
    
    for col in ["sex", "smoker", "region"]:
        df[col] = df[col].fillna(df[col].mode()[0])
    # =================================================

    # — encode categorical columns —
    le = LabelEncoder()
    for col in ["sex", "smoker", "region"]:
        df[col] = le.fit_transform(df[col])

    X = df.drop("charges", axis=1)
    y = df["charges"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=100
    )

    scaler = MinMaxScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # — train all models —
    clf1 = LinearRegression()
    clf2 = KNeighborsRegressor(n_neighbors=5)
    clf3 = DecisionTreeRegressor(random_state=1)

    models = {
        "Linear Regression":    LinearRegression(),
        "Ridge":                Ridge(alpha=1.0),
        "Lasso":                Lasso(alpha=1.0),
        "KNN":                  KNeighborsRegressor(n_neighbors=5, metric="minkowski", p=1),
        "SVM":                  SVR(kernel="linear", C=100, gamma=1),
        "Decision Tree":        DecisionTreeRegressor(criterion="squared_error", max_depth=10),
        "Random Forest":        RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting":    GradientBoostingRegressor(n_estimators=100, random_state=42),
        "Voting (Weighted)":    VotingRegressor(
                                    estimators=[("lr", clf1), ("knn", clf2), ("dt", clf3)],
                                    weights=[2, 1, 2]
                                ),
    }

    fitted = {}
    for name, mdl in models.items():
        mdl.fit(X_train_s, y_train)
        fitted[name] = mdl

    return X_train_s, X_test_s, y_train, y_test, scaler, fitted


X_train_s, X_test_s, y_train, y_test, scaler, fitted_models = load_and_train()


# ── Sidebar — prediction inputs ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔧 Your Profile")
    st.markdown("Adjust inputs to predict charges.")
    st.markdown("---")

    age      = st.slider("Age",      18, 64, 32)
    bmi      = st.slider("BMI",      15.0, 53.0, 26.5, step=0.5)
    children = st.selectbox("Children", [0, 1, 2, 3, 4, 5], index=0)
    sex      = st.radio("Sex",    ["Female", "Male"],   horizontal=True)
    smoker   = st.radio("Smoker", ["No", "Yes"],        horizontal=True)
    region   = st.selectbox("Region", ["Northeast", "Northwest", "Southeast", "Southwest"])

    st.markdown("---")
    model_choice = st.selectbox("Model", list(fitted_models.keys()), index=0)

    st.markdown("---")
    st.caption("📁 Data: `insurance.csv` — 1,338 rows")
    st.caption("🧠 Trained fresh on launch")


# ── Encode sidebar inputs ──────────────────────────────────────────────────────
sex_enc    = 0 if sex    == "Female"    else 1
smoker_enc = 0 if smoker == "No"        else 1
region_map = {"Northeast": 0, "Northwest": 1, "Southeast": 2, "Southwest": 3}
region_enc = region_map[region]

input_raw = np.array([[age, sex_enc, bmi, children, smoker_enc, region_enc]])
input_s   = scaler.transform(input_raw)

model     = fitted_models[model_choice]
predicted = float(model.predict(input_s)[0])
predicted = max(1122, predicted)

risk = "low" if predicted < 12000 else ("medium" if predicted < 30000 else "high")
risk_label = {"low": "Low Risk", "medium": "Medium Risk", "high": "High Risk"}[risk]


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("# 🏥 Insurance Charges Predictor")
st.markdown("Predict medical insurance costs powered by scikit-learn regression models.")
st.markdown("---")

# ── Prediction layout ──────────────────────────────────────────────────────────
col_res, col_break = st.columns([1.4, 1], gap="large")

with col_res:
    badge_class  = f"badge-{risk}"
    result_class = f"result-{risk}"
    amount_class = f"amount-{risk}"
    monthly = predicted / 12
    weekly  = predicted / 52

    st.markdown(f"""
    <div class="result-box {result_class}">
        <div class="badge {badge_class}">{risk_label}</div>
        <div class="result-amount {amount_class}">${predicted:,.0f}</div>
        <div style="font-size:14px; color:#5a7a72; margin-top:6px;">
            Estimated annual insurance charges
        </div>
        <div style="font-size:13px; color:#7a9a92; margin-top:4px;">
            ≈ ${monthly:,.0f} / month &nbsp;·&nbsp; ${weekly:,.0f} / week
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_break:
    st.markdown("#### Feature Impact")
    coeffs = {
        "Smoker":   abs(23800 * smoker_enc),
        "Age":      abs(270   * age),
        "BMI":      abs(350   * bmi),
        "Children": abs(475   * children),
        "Region":   abs(480   * region_enc),
        "Sex":      abs(130   * sex_enc),
    }
    total = sum(coeffs.values()) or 1
    colors = {"Smoker":"#D85A30","Age":"#1D9E75","BMI":"#378ADD",
              "Children":"#7F77DD","Region":"#BA7517","Sex":"#D4537E"}

    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    items = sorted(coeffs.items(), key=lambda x: x[1])
    names = [i[0] for i in items]
    vals  = [i[1]/total*100 for i in items]
    bars  = ax.barh(names, vals, color=[colors[n] for n in names],
                    height=0.55, edgecolor="none")
    for bar, v in zip(bars, vals):
        ax.text(v + 0.5, bar.get_y() + bar.get_height()/2,
                f"{v:.0f}%", va="center", fontsize=9, color="#444")
    ax.set_xlabel("Relative impact (%)", fontsize=9)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlim(0, max(vals) * 1.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

# — summary metrics —
st.markdown("#### Your Profile Summary")
c1, c2, c3, c4, c5, c6 = st.columns(6)
cards = [
    (c1, "Age",      age,       "years"),
    (c2, "BMI",      f"{bmi:.1f}", "kg/m²"),
    (c3, "Children", children,  "dependants"),
    (c4, "Sex",      sex,       ""),
    (c5, "Smoker",   smoker,    ""),
    (c6, "Region",   region[:2].upper(), region),
]
for col, label, val, sub in cards:
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{val}</div>
            <div class="metric-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

# — actual vs predicted scatter —
st.markdown("#### Model Fit — Actual vs Predicted (Test Set)")
y_pred_test = model.predict(X_test_s)
r2  = r2_score(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)
fig2, ax2 = plt.subplots(figsize=(7, 3.5))
ax2.scatter(y_test, y_pred_test, alpha=0.35, s=18,
            color="#1D9E75", edgecolors="none", label="Samples")
mn = min(y_test.min(), y_pred_test.min())
mx = max(y_test.max(), y_pred_test.max())
ax2.plot([mn, mx], [mn, mx], "--", color="#D85A30", lw=1.2, label="Perfect fit")
ax2.set_xlabel("Actual Charges ($)", fontsize=10)
ax2.set_ylabel("Predicted Charges ($)", fontsize=10)
ax2.legend(fontsize=9)
ax2.spines[["top","right"]].set_visible(False)
ax2.set_title(f"{model_choice} — R²={r2:.3f}  MAE=${mae:,.0f}", fontsize=11)
fig2.tight_layout()
st.pyplot(fig2, use_container_width=True)
plt.close()