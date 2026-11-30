# Explainable Machine Learning & Clinical Decision Support for 5-Year Breast-Cancer-Specific Mortality (NIH SEER)

**Author:** Sadra (Medical Student & Clinical AI Researcher)  
**Focus:** Interpretable Oncology Prognostics, Temporal Validation, Calibration, Decision Curve Analysis (DCA) & Algorithmic Fairness

---

## Project Overview

This standalone project builds an end-to-end, leak-free clinical machine learning pipeline to predict **5-year breast-cancer-specific mortality** using **NIH SEER 17 Registry data (2010-2018 diagnosis cohort, followed through 2023)**.

Rather than optimizing discrimination alone, this framework enforces modern clinical AI standards (**TRIPOD-AI**): strict **temporal validation**, **unweighted probability calibration**, **Decision Curve Analysis (DCA)** for clinical net benefit, **global & patient-level TreeSHAP explanations**, **multi-subgroup fairness auditing**, and an interactive **Streamlit Clinical Risk Calculator**.

### Repository Structure
~~~text
├── 01_convert_and_inspect.py          # Memory-safe chunked CSV (1.57 GB) -> Parquet (44 MB)
├── 01b_inspect_remaining.py           # Auditing SEER special codes (95/98/99, staging, surgery)
├── 02_clean_and_harmonize.py          # Harmonizing Grade, TNM, Surgery (incl. 2023+), and Outcomes
├── project1_xai_mortality/
│   ├── 01_prepare_cohort_p1.py        # CONSORT cohort selection & clinical EDA
│   ├── 02_train_benchmark_models.py   # Temporal-validated Logistic Regression, XGBoost, LightGBM, CatBoost
│   ├── 03_explain_calibrate_dca.py    # TreeSHAP, Calibration (ECE), DCA & Fairness Audit
│   └── app.py                         # Interactive Streamlit Clinical Risk & SHAP App
├── outputs/                           # Publication-grade figures
├── requirements.txt
└── .gitignore                         # Excludes raw/processed SEER patient data per NIH DUA
~~~

---

## 1. Cohort Selection & Leakage Prevention

* **Initial SEER 17 Export (2000-2023):** `1,442,083` records
* **Exclusions:** Death Certificate/Autopsy-Only (`6,380`), Male cases (`10,893`), Non-2010-2018 / non-first-primary / non-invasive / incomplete 5-year follow-up
* **Final Analytic Cohort (`2010-2018`):** **`404,976` patients** (`43,227` 5-year breast cancer deaths = `10.67%`)
* **Strict Temporal Split:**
  * **Train & Internal Validation (`2010-2016`):** `311,034` patients (`264,378` Train / `46,656` Val)
  * **Unseen Future Test Cohort (`2017-2018`):** **`93,942` patients** (spans the `AJCC 7th` -> `EOD 2018` staging transition; observed mortality = `10.17%`)
* **Zero Leakage Safeguards:** Excluded follow-up variables and leaky treatment-reason codes (e.g., *"patient died prior to recommended surgery"*), and prevented patient-level overlap by restricting to first primary tumors.

![EDA Mortality by Stage and Subtype](outputs/p1_eda_mortality_by_stage_subtype.png)

---

## 2. Temporal Test Performance (`2017-2018`, n = 93,942)

Models were trained using unweighted log-loss (avoiding SMOTE distortion) to preserve calibrated risk probabilities.

| Model | ROC-AUC | PR-AUC (Baseline: 0.102) | Brier Score | Calibration ECE |
| :--- | :---: | :---: | :---: | :---: |
| **CatBoost** | **0.9154** | **0.6648** | **0.0538** | **0.0032** |
| **XGBoost** | 0.9153 | 0.6629 | 0.0540 | 0.0037 |
| **LightGBM** | 0.9146 | 0.6617 | 0.0541 | 0.0033 |
| **Logistic Regression** | 0.9052 | 0.6322 | 0.0566 | 0.0042 |

![ROC and PR Curves](outputs/p1_roc_pr_curves.png)

---

## 3. Probability Calibration & Clinical Net Benefit (DCA)

CatBoost achieves near-perfect probability calibration (**ECE = 0.0032**, predicted mean risk `10.48%` vs. observed `10.17%`) and delivers higher **Clinical Net Benefit** than Logistic Regression, Treat-All, and Treat-None across threshold probabilities from `2%` to `50%`.

![Calibration and DCA](outputs/p1_calibration_and_dca.png)

---

## 4. Explainable AI (TreeSHAP): Global & Patient-Level Insights

* **Clinical & SDOH Drivers:** Alongside tumor biology (`grade`, `tumor_size_mm`, `age`, `pr_status`, `m_stage`, `positive_node_ratio`), **Social Determinants of Health (`marital_status`, `income_k`)** independently contribute to 5-year prognosis.
* **Individualized Explanations:** Real-time waterfall plots decompose each patient's predicted probability into exact log-odds contributions.

![Global SHAP Top 15](outputs/p1_shap_global_top15.png)

| High-Risk Patient (Predicted Risk: 71.7%) | Low-Risk Patient (Predicted Risk: 1.8%) |
| :---: | :---: |
| ![High Risk Waterfall](outputs/p1_shap_waterfall_high_risk.png) | ![Low Risk Waterfall](outputs/p1_shap_waterfall_low_risk.png) |

---

## 5. Subgroup Fairness & Generalizability Audit (`2017-2018`)

* **Race/Origin Fairness:** Consistent discrimination (`ROC-AUC: 0.891 - 0.929`) and accurate calibration across Non-Hispanic White (`0.922`), Asian/PI (`0.918`), AI/AN (`0.907`), Black (`0.898`; accurately reflecting higher observed mortality `15.97%` vs. predicted `17.14%`), and Hispanic (`0.891`) cohorts.
* **Molecular Subtypes:** Strongest AUC in `HR+/HER2-` (`0.917`), while Triple-Negative Breast Cancer (`HR-/HER2-`) exhibits higher PR-AUC (`0.732`) with lower AUC (`0.861`), reflecting unmeasured genomic heterogeneity (e.g., BRCA/Ki-67 not captured in SEER).

![Subgroup Audit](outputs/p1_subgroup_audit.png)

---

## Interactive Clinical Risk & SHAP Calculator

Run the interactive Streamlit web application locally:
~~~bash
pip install -r requirements.txt
streamlit run project1_xai_mortality/app.py
~~~

---

## Data Use Agreement & Clinical Disclaimer

* **NIH SEER Data Compliance:** Per the SEER Research Data Use Agreement (DUA), raw and processed patient-level files (`data/`, `*.csv`, `*.parquet`, `*.pkl`) are excluded via `.gitignore`. Authorized SEER*Stat users can reproduce all results by placing the exported CSV and running `01_convert_and_inspect.py` -> `02_clean_and_harmonize.py` -> `project1_xai_mortality/`.
* **Disclaimer:** Intended strictly for academic research and clinical AI demonstration, not for direct clinical decision-making.
