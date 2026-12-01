"""
Interactive Streamlit clinical risk calculator and real-time TreeSHAP explainer
for 5-year breast-cancer-specific mortality using the temporal-validated CatBoost model.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import shap
from catboost import Pool

st.set_page_config(
    page_title="Breast Cancer 5-Year Risk & XAI Calculator",
    layout="wide",
)

P1_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_PATH = os.path.join(P1_DIR, "models", "p1_models_bundle.pkl")


@st.cache_resource
def load_bundle():
    with open(BUNDLE_PATH, "rb") as f:
        return pickle.load(f)


bundle = load_bundle()
cb_model = bundle["cb"]
cat_cols = bundle["cat_cols"]
feature_cols = bundle["feature_cols"]
cats = bundle["cat_categories"]

st.title("Explainable 5-Year Breast-Cancer-Specific Mortality Predictor")
st.markdown(
    "**Model:** Temporal-Validated CatBoost (SEER 2010-2018, n = 404,976 | Test ROC-AUC = 0.9154) | "
    "**Explainability:** Real-time Patient-Level TreeSHAP"
)
st.warning(
    "**Research Disclaimer:** Built for academic research and clinical AI demonstration using NIH SEER data. "
    "Not intended for standalone clinical decision-making."
)

# Patient input form organized into three clinical domains
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("1. Demographics & SDOH")
    age = st.slider("Age at Diagnosis (years)", 18, 85, 58)
    race_origin = st.selectbox("Race / Origin", cats["race_origin"])
    marital_status = st.selectbox("Marital Status", cats["marital_status"])
    income_k = st.slider("Median Household Income ($k, 2024 adj.)", 35, 120, 80, step=5)
    urban_rural = st.selectbox("Urban / Rural Area", cats["urban_rural"])
    days_to_treatment = st.number_input("Days from Diagnosis to Treatment", 0, 731, 30)

with col2:
    st.subheader("2. Pathology & Staging")
    primary_site = st.selectbox("Primary Site", cats["primary_site"])
    laterality = st.selectbox("Laterality", cats["laterality"])
    histology_group = st.selectbox("Histology", cats["histology_group"])
    grade = st.selectbox("Tumor Grade", cats["grade"])
    tumor_size_mm = st.number_input("Tumor Size (mm)", 0.0, 200.0, 22.0, step=1.0)
    t_stage = st.selectbox("T Stage", cats["t_stage"])
    n_stage = st.selectbox("N Stage", cats["n_stage"])
    m_stage = st.selectbox("M Stage", cats["m_stage"])
    stage_group = st.selectbox("Stage Group", cats["stage_group"])
    summary_stage = st.selectbox("Summary Stage", cats["summary_stage"])

with col3:
    st.subheader("3. Nodes, Biomarkers & Treatment")
    nodes_examined = st.number_input("Regional Nodes Examined", 0, 90, 3)
    nodes_positive = st.number_input("Regional Nodes Positive", 0, 90, 0)
    ln_status = st.selectbox("Lymph Node Status", cats["ln_status"])
    er_status = st.selectbox("ER Status", cats["er_status"])
    pr_status = st.selectbox("PR Status", cats["pr_status"])
    her2_status = st.selectbox("HER2 Status", cats["her2_status"])

    st.markdown("**Distant Metastasis at Diagnosis:**")
    c_m1, c_m2 = st.columns(2)
    mets_bone = 1.0 if c_m1.checkbox("Bone Mets") else 0.0
    mets_brain = 1.0 if c_m2.checkbox("Brain Mets") else 0.0
    mets_liver = 1.0 if c_m1.checkbox("Liver Mets") else 0.0
    mets_lung = 1.0 if c_m2.checkbox("Lung Mets") else 0.0

    surgery_type = st.selectbox("Primary Surgery", cats["surgery_type"])
    radiation = st.selectbox("Radiation Therapy", cats["radiation"])
    chemotherapy = st.selectbox("Chemotherapy", cats["chemotherapy"])
    systemic_surg_seq = st.selectbox("Systemic / Surgery Sequence", cats["systemic_surg_seq"])

# Auto-derive positive node ratio and molecular subtype from selected inputs
positive_node_ratio = (nodes_positive / nodes_examined) if nodes_examined > 0 else np.nan
if "Positive" in (er_status, pr_status) and her2_status in ("Positive", "Negative"):
    breast_subtype = f"HR+/{'HER2+' if her2_status == 'Positive' else 'HER2-'}"
elif er_status == "Negative" and pr_status == "Negative" and her2_status in ("Positive", "Negative"):
    breast_subtype = f"HR-/{'HER2+' if her2_status == 'Positive' else 'HER2-'}"
else:
    breast_subtype = "Unknown"

if st.button("Calculate 5-Year Risk & Explain Prediction", type="primary", use_container_width=True):
    row_dict = {
        "age": float(age),
        "income_k": float(income_k),
        "tumor_size_mm": float(tumor_size_mm),
        "nodes_examined": float(nodes_examined),
        "nodes_positive": float(nodes_positive),
        "positive_node_ratio": positive_node_ratio,
        "days_to_treatment": float(days_to_treatment),
        "mets_bone": mets_bone,
        "mets_brain": mets_brain,
        "mets_liver": mets_liver,
        "mets_lung": mets_lung,
        "race_origin": race_origin,
        "marital_status": marital_status,
        "urban_rural": urban_rural,
        "primary_site": primary_site,
        "laterality": laterality,
        "histology_group": histology_group,
        "grade": grade,
        "summary_stage": summary_stage,
        "stage_group": stage_group,
        "t_stage": t_stage,
        "n_stage": n_stage,
        "m_stage": m_stage,
        "ln_status": ln_status,
        "er_status": er_status,
        "pr_status": pr_status,
        "her2_status": her2_status,
        "breast_subtype": breast_subtype,
        "surgery_type": surgery_type,
        "radiation": radiation,
        "chemotherapy": chemotherapy,
        "systemic_surg_seq": systemic_surg_seq,
    }
    X_in = pd.DataFrame([row_dict])[feature_cols]
    for c in cat_cols:
        X_in[c] = X_in[c].astype(str)

    risk_prob = float(cb_model.predict_proba(X_in)[0, 1])
    surv_prob = 1.0 - risk_prob

    # Compute real-time patient-level TreeSHAP values
    pool = Pool(X_in, cat_features=cat_cols)
    shap_full = cb_model.get_feature_importance(pool, type="ShapValues")
    exp = shap.Explanation(
        values=shap_full[0, :-1],
        base_values=shap_full[0, -1],
        data=X_in.iloc[0].values,
        feature_names=feature_cols,
    )

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("5-Year Cancer-Specific Mortality Risk", f"{risk_prob * 100:.1f}%")
    m2.metric("5-Year Cancer-Specific Survival", f"{surv_prob * 100:.1f}%")
    tier = (
        "Low Risk (<10%)"
        if risk_prob < 0.10
        else ("Intermediate Risk (10-30%)" if risk_prob < 0.30 else "High Risk (>=30%)")
    )
    m3.metric("Clinical Risk Tier", tier)

    st.subheader("Individualized SHAP Risk Explanation")
    fig, ax = plt.subplots(figsize=(9, 5))
    shap.plots.waterfall(exp, max_display=11, show=False)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)