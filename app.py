"""
Phase 2: Streamlit web app.

Run:  streamlit run app.py
It only LOADS the model trained by train_model.py. No training happens here.
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "loan_pipeline.pkl"
METRICS_PATH = BASE / "model" / "metrics.json"

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="wide")

# ---------- Styling (plain CSS, nothing the model depends on) ----------
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg,#0F766E 0%,#115E59 55%,#134E4A 100%);
       color:#fff; padding: 28px 32px; border-radius: 16px; margin-bottom: 22px;}
.hero h1 {margin:0; font-size: 2rem; color:#fff;}
.hero p {margin:6px 0 0 0; opacity:.85; font-size:1rem;}
.result {border-radius:16px; padding:24px; text-align:center; color:#fff;}
.result.ok {background: linear-gradient(135deg,#059669,#10B981);}
.result.no {background: linear-gradient(135deg,#DC2626,#F43F5E);}
.result .label {font-size:.85rem; letter-spacing:.12em; text-transform:uppercase; opacity:.9;}
.result .verdict {font-size:2.2rem; font-weight:800; margin:4px 0;}
.result .prob {font-size:1rem; opacity:.95;}
.bar {background:#E2E8F0; border-radius:999px; height:14px; margin:14px 0 4px 0; overflow:hidden;}
.bar > div {height:100%; border-radius:999px;}
.small {color:#64748B; font-size:.85rem;}
div[data-testid="stMetric"] {background:#fff; border:1px solid #E2E8F0; border-radius:12px; padding:14px 16px;}
section[data-testid="stSidebar"] {background:#0F172A;}
section[data-testid="stSidebar"] * {color:#E2E8F0;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text())


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


# ---------- Sidebar navigation ----------
st.sidebar.markdown("### 🏦 Loan Approval Predictor")
page = st.sidebar.radio("Navigate", ["Predict", "Model performance", "About"], label_visibility="collapsed")

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error("Model files not found. Run `python train_model.py` first, then restart the app.")
    st.stop()

pipeline = load_pipeline()
metrics = load_metrics()

# =====================================================================
# PAGE 1: PREDICT
# =====================================================================
# The training data stores loan amount in thousands, term in months and credit as a 0/1 flag.
# The form shows friendlier units and converts them below, right before predicting.
CREDIT_BANDS = {
    "Below 600": 0.0,       # does not meet credit guidelines
    "600 - 800": 1.0,       # meets credit guidelines
    "Above 800": 1.0,  # meets credit guidelines
}
TERM_YEARS = [1, 3, 5, 7, 10, 15, 20, 25, 30, 40]   # = the 12 to 480 months found in the data

DEFAULTS = {
    "gender": "Male", "married": "Yes", "dependents": "0", "education": "Graduate",
    "self_emp": "No", "app_income": 5000, "co_income": 1500, "loan_amt": 130000,
    "term_years": 30, "score": "600 - 800", "area": "Semiurban",
}
PRESETS = {
    "strong": {**DEFAULTS, "app_income": 8000, "co_income": 2500, "loan_amt": 120000,
               "score": "Above 800"},
    "weak": {**DEFAULTS, "married": "No", "app_income": 2200, "co_income": 0, "loan_amt": 220000,
             "score": "Below 600", "area": "Rural", "education": "Not Graduate"},
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset(name):
    st.session_state.update(PRESETS[name])


if page == "Predict":
    hero("Loan Approval Predictor",
         "Enter applicant details and a trained machine learning model estimates the chance of approval.")

    left, right = st.columns([1.35, 1], gap="large")

    with left:
        b1, b2 = st.columns(2)
        b1.button("Try a strong profile", on_click=apply_preset, args=("strong",), width="stretch")
        b2.button("Try a weak profile", on_click=apply_preset, args=("weak",), width="stretch")

        with st.container(border=True):
            st.markdown("**Personal details**")
            c1, c2, c3 = st.columns(3)
            c1.selectbox("Gender", ["Male", "Female"], key="gender")
            c2.selectbox("Married", ["Yes", "No"], key="married")
            c3.selectbox("Dependents", ["0", "1", "2", "3+"], key="dependents")
            c4, c5, c6 = st.columns(3)
            c4.selectbox("Education", ["Graduate", "Not Graduate"], key="education")
            c5.selectbox("Self employed", ["No", "Yes"], key="self_emp")
            c6.selectbox("Property area", ["Urban", "Semiurban", "Rural"], key="area")

        with st.container(border=True):
            st.markdown("**Income and loan**")
            d1, d2 = st.columns(2)
            d1.number_input("Applicant income (monthly)", min_value=0, step=1000, key="app_income")
            d2.number_input("Co-applicant income (monthly)", min_value=0, step=1000, key="co_income")
            d3, d4, d5 = st.columns(3)
            d3.number_input("Loan amount", min_value=1000, step=10000, key="loan_amt")
            d4.selectbox("Loan term", TERM_YEARS, format_func=lambda y: f"{y} year" if y == 1 else f"{y} years", key="term_years")
            d5.selectbox("Credit score", list(CREDIT_BANDS), key="score",
                         help="Below 600 = poor, 600 to 800 = good, above 800 = excellent")

        go = st.button("Predict approval", type="primary", width="stretch")

    with right:
        if go:
            s = st.session_state
            # Same column names as the training data. The pipeline handles all encoding.
            row = pd.DataFrame([{
                "Gender": s.gender, "Married": s.married, "Dependents": s.dependents,
                "Education": s.education, "Self_Employed": s.self_emp,
                "ApplicantIncome": s.app_income, "CoapplicantIncome": s.co_income,
                "LoanAmount": s.loan_amt / 1000,          # model expects thousands
                "Loan_Amount_Term": s.term_years * 12,    # model expects months
                "Credit_History": CREDIT_BANDS[s.score],  # model expects 0 or 1
                "Property_Area": s.area,
            }])
            prob = float(pipeline.predict_proba(row)[0][1])   # probability of class 1 = Approved
            approved = prob >= 0.5
            color = "#10B981" if approved else "#F43F5E"
            st.markdown(f"""
            <div class="result {'ok' if approved else 'no'}">
              <div class="label">Prediction</div>
              <div class="verdict">{'Approved' if approved else 'Rejected'}</div>
              <div class="prob">Approval probability: <b>{prob:.0%}</b></div>
            </div>
            <div class="bar"><div style="width:{prob*100:.0f}%; background:{color};"></div></div>
            <div class="small">Decision rule: approved when probability is 50% or higher.</div>
            """, unsafe_allow_html=True)

            if CREDIT_BANDS[s.score] == 0.0:
                st.info("Credit history is the strongest signal in this dataset. A poor score lowers the chance sharply.")
            total = s.app_income + s.co_income
            if total > 0:
                st.caption(f"Loan amount is about {s.loan_amt / total:.1f}x the combined monthly income.")
        else:
            with st.container(border=True):
                st.markdown("**Result appears here**")
                st.write("Fill the form or try a sample profile, then press **Predict approval**.")
                st.markdown("**Top factors the model uses**")
                fi = pd.DataFrame(metrics["feature_importance"]).set_index("feature")
                st.bar_chart(fi, color="#0F766E", height=260, horizontal=True, sort="-importance")

# =====================================================================
# PAGE 2: MODEL PERFORMANCE
# =====================================================================
elif page == "Model performance":
    hero("Model performance", "How the two models were compared on data they had never seen (20% test set).")
    best = metrics["best_model"]
    m = metrics["models"][best]
    ds = metrics["dataset"]

    st.success(f"Saved model: **{best}** (highest F1 score)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['accuracy']:.1%}")
    c2.metric("Precision", f"{m['precision']:.1%}")
    c3.metric("Recall", f"{m['recall']:.1%}")
    c4.metric("F1 score", f"{m['f1']:.1%}")

    st.markdown("### Model comparison")
    table = pd.DataFrame(metrics["models"]).T[["accuracy", "precision", "recall", "f1", "cv_f1_mean"]]
    table.columns = ["Accuracy", "Precision", "Recall", "F1", "5-fold CV F1"]
    st.dataframe(table.style.format("{:.3f}").highlight_max(axis=0, color="#CCFBF1"), width="stretch")

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(f"### Confusion matrix ({best})")
        cm = m["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(4.4, 3.6))
        fig.patch.set_facecolor("#F4F7FA")
        ax.imshow(cm, cmap="Greens")
        labels = ["Rejected", "Approved"]
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=18,
                        color="white" if cm[i][j] > max(map(max, cm)) / 2 else "#0F172A")
        for side in ax.spines.values():
            side.set_visible(False)
        st.pyplot(fig)
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        st.caption(f"Correctly approved: {tp}. Correctly rejected: {tn}. "
                   f"Wrongly approved: {fp}. Wrongly rejected: {fn}.")
    with col_b:
        st.markdown("### Most influential inputs")
        fi = pd.DataFrame(metrics["feature_importance"]).set_index("feature")
        st.bar_chart(fi, color="#0F766E", height=330, horizontal=True, sort="-importance")
        st.caption("Larger bar = larger effect on the prediction.")

    st.markdown("### Dataset split")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total rows", ds["total_rows"])
    d2.metric("Training rows", ds["train_rows"])
    d3.metric("Test rows", ds["test_rows"])
    d4.metric("Approved / Rejected", f"{ds['approved']} / {ds['rejected']}")
    st.caption("The test set is small, so scores can move by a few points with a different split. "
               "The 5-fold CV column is a steadier estimate.")

# =====================================================================
# PAGE 3: ABOUT
# =====================================================================
else:
    hero("About this project", "A simple, end-to-end machine learning project built for learning.")
    a, b = st.columns(2, gap="large")
    with a:
        with st.container(border=True):
            st.markdown("#### Dataset")
            st.write("Public Kaggle **Loan Prediction** dataset. Each row is a past applicant with "
                     "11 details (income, credit history, loan amount, and so on) and whether the loan was approved.")
            st.markdown("#### Steps followed")
            st.markdown("""
1. Load the CSV and drop `Loan_ID` (a unique label, nothing to learn).
2. Fill missing values: **median** for numbers, **most frequent value** for categories.
3. One-hot encode text columns so the model can read them.
4. Split 80/20, stratified so both parts keep the same approved/rejected ratio.
5. Train **Logistic Regression** and a **Decision Tree**.
6. Compare accuracy, precision, recall and F1, then save the best pipeline.
7. This app loads the pipeline and calls `predict_proba` on the form input.
""")
    with b:
        with st.container(border=True):
            st.markdown("#### Why a Pipeline?")
            st.write("The cleaning, encoding and model are saved together as one object. "
                     "The app gives it raw form values and it applies exactly the same steps as in training, "
                     "so there are no column mismatches.")
            st.markdown("#### Tech stack")
            st.write("Python, pandas, scikit-learn, joblib, Streamlit, matplotlib")
        with st.container(border=True):
            st.markdown("#### Limitations")
            st.write("- Small dataset, so results are indicative, not production-grade.")
            st.write("- The data includes attributes like gender and marital status. A real lender "
                     "must not use these, and this project does not endorse doing so.")
            st.write("- The dataset only records credit as good or bad. The app turns the score you pick "
                     "into that flag: below 600 counts as bad, 600 and above counts as good.")
