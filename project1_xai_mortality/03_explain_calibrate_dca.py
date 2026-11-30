import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from catboost import Pool
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

p1_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(p1_dir)
cohort_pq = os.path.join(root_dir, "data", "p1_cohort_5yr_bcm.parquet")
preds_pq = os.path.join(root_dir, "outputs", "p1_test_predictions.parquet")
bundle_pkl = os.path.join(p1_dir, "models", "p1_models_bundle.pkl")
out_dir = os.path.join(root_dir, "outputs")

print("⏳ در حال بارگذاری مدل برتر (CatBoost) و پیش‌بینی‌های تست آینده‌نگر...")
with open(bundle_pkl, "rb") as f:
    bundle = pickle.load(f)

cb_model = bundle["cb"]
cat_cols = bundle["cat_cols"]
feature_cols = bundle["feature_cols"]

df = pd.read_parquet(cohort_pq)
test_df = df[df["year_dx"] >= 2017].reset_index(drop=True)
preds = pd.read_parquet(preds_pq)
y_true = preds["y_true"].values

# =========================================================
# 1. Calibration Curve & Decision Curve Analysis (DCA)
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

# الف) Calibration Plot
model_cols = [
    ("Logistic Regression", "pred_logreg", "#7f8c8d"),
    ("LightGBM", "pred_lightgbm", "#2980b9"),
    ("XGBoost", "pred_xgboost", "#e74c3c"),
    ("CatBoost", "pred_catboost", "#27ae60"),
]

print("\n📊 بررسی کالیبراسیون (Calibration) روی 93,942 بیمار 2017–2018:")
print(f"   میانگین مرگ‌ومیر واقعی در تست: {y_true.mean()*100:.2f}%")

for name, col, color in model_cols:
    prob = preds[col].values
    frac_pos, mean_pred = calibration_curve(y_true, prob, n_bins=10, strategy="quantile")
    ece = np.mean(np.abs(frac_pos - mean_pred))
    print(f"   - {name:20s} | میانگین ریسک پیش‌بینی: {prob.mean()*100:.2f}% | ECE: {ece:.4f}")
    axes[0].plot(mean_pred, frac_pos, marker="o", lw=2, label=f"{name} (ECE={ece:.4f})", color=color)

axes[0].plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect Calibration")
axes[0].set_title("Calibration Curve (10 Quantile Bins) — Test 2017–2018", fontweight="bold")
axes[0].set_xlabel("Predicted 5-Year Mortality Probability")
axes[0].set_ylabel("Observed 5-Year Mortality Fraction")
axes[0].legend(loc="upper left")
axes[0].grid(alpha=0.3)

# ب) Decision Curve Analysis (DCA)
def compute_net_benefit(y, p, thresholds):
    n = len(y)
    nbs = []
    for pt in thresholds:
        pred_pos = p >= pt
        tp = np.sum((pred_pos == 1) & (y == 1))
        fp = np.sum((pred_pos == 1) & (y == 0))
        nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        nbs.append(nb)
    return np.array(nbs)

thresholds = np.linspace(0.01, 0.50, 50)
nb_cb = compute_net_benefit(y_true, preds["pred_catboost"].values, thresholds)
nb_lr = compute_net_benefit(y_true, preds["pred_logreg"].values, thresholds)
nb_all = compute_net_benefit(y_true, np.ones_like(y_true), thresholds)
nb_none = np.zeros_like(thresholds)

axes[1].plot(thresholds * 100, nb_cb, color="#27ae60", lw=2.5, label="CatBoost Model")
axes[1].plot(thresholds * 100, nb_lr, color="#7f8c8d", lw=2, linestyle="-.", label="Logistic Regression")
axes[1].plot(thresholds * 100, nb_all, color="#e67e22", lw=1.5, linestyle="--", label="Treat All")
axes[1].plot(thresholds * 100, nb_none, color="black", lw=1.5, linestyle=":", label="Treat None")
axes[1].set_ylim(-0.02, max(nb_cb) * 1.15)
axes[1].set_title("Decision Curve Analysis (Clinical Net Benefit)", fontweight="bold")
axes[1].set_xlabel("Risk Threshold Probability (%)")
axes[1].set_ylabel("Net Benefit")
axes[1].legend(loc="upper right")
axes[1].grid(alpha=0.3)

plt.tight_layout()
cal_dca_path = os.path.join(out_dir, "p1_calibration_and_dca.png")
plt.savefig(cal_dca_path, dpi=300)
plt.close()
print(f"📈 نمودار Calibration و DCA ذخیره شد: {cal_dca_path}")

# =========================================================
# 2. Explainable AI (SHAP) با CatBoost TreeSHAP
# =========================================================
print("\n🔍 در حال محاسبه مقادیر دقیق SHAP روی 5,000 بیمار تصادفی تست...")
np.random.seed(42)
sample_idx = np.random.choice(len(test_df), size=5000, replace=False)
X_sample = test_df.loc[sample_idx, feature_cols].copy()
for c in cat_cols:
    X_sample[c] = X_sample[c].fillna("Unknown").astype(str)

sample_pool = Pool(X_sample, cat_features=cat_cols)
shap_values_full = cb_model.get_feature_importance(sample_pool, type="ShapValues")
shap_vals = shap_values_full[:, :-1]     # ماتریس SHAP ویژگی‌ها
base_vals = shap_values_full[:, -1]      # مقدار پایه (Expected value)

# الف) نمودار اهمیت کلی Top 15 ویژگی
mean_abs_shap = np.abs(shap_vals).mean(axis=0)
shap_imp = pd.DataFrame({"Feature": feature_cols, "Mean_Abs_SHAP": mean_abs_shap})
shap_imp = shap_imp.sort_values("Mean_Abs_SHAP", ascending=True).tail(15)

plt.figure(figsize=(9, 6))
plt.barh(shap_imp["Feature"], shap_imp["Mean_Abs_SHAP"], color="#2c3e50")
plt.title("Top 15 Predictors of 5-Year Breast Cancer Mortality (Global SHAP)", fontweight="bold")
plt.xlabel("Mean |SHAP Value| (Impact on Log-Odds of 5-Year Mortality)")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
shap_global_path = os.path.join(out_dir, "p1_shap_global_top15.png")
plt.savefig(shap_global_path, dpi=300)
plt.close()
print(f"📈 نمودار اهمیت جهانی SHAP ذخیره شد: {shap_global_path}")

# ب) نمودار Waterfall برای ۲ بیمار واقعی (یک بیمار پرریسک و یک بیمار کم‌ریسک)
sample_probs = preds["pred_catboost"].values[sample_idx]
high_risk_pos = int(np.argmax(sample_probs > 0.70))
low_risk_pos = int(np.argmax(sample_probs < 0.03))

for label, pos, fname in [
    (f"High-Risk Patient (Predicted Risk = {sample_probs[high_risk_pos]*100:.1f}%)", high_risk_pos, "p1_shap_waterfall_high_risk.png"),
    (f"Low-Risk Patient (Predicted Risk = {sample_probs[low_risk_pos]*100:.1f}%)", low_risk_pos, "p1_shap_waterfall_low_risk.png"),
]:
    exp = shap.Explanation(
        values=shap_vals[pos],
        base_values=base_vals[pos],
        data=X_sample.iloc[pos].values,
        feature_names=feature_cols
    )
    plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(exp, max_display=11, show=False)
    plt.title(label, fontweight="bold", pad=12)
    w_path = os.path.join(out_dir, fname)
    plt.savefig(w_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"📈 نمودار بیمار محور ذخیره شد: {w_path}")

# =========================================================
# 3. Subgroup Fairness & Generalizability Audit
# =========================================================
print("\n⚖️ ممیزی عملکرد و عدالت مدل در زیرگروه‌ها (Subgroup Audit):")
audit_rows = []
for group_col in ["breast_subtype", "race_origin"]:
    for grp, gdf in preds.groupby(group_col):
        if len(gdf) < 100 or gdf["y_true"].nunique() < 2:
            continue
        p_g = gdf["pred_catboost"].values
        y_g = gdf["y_true"].values
        audit_rows.append({
            "Group_Type": group_col,
            "Subgroup": grp,
            "N": len(gdf),
            "Observed_Mort_%": round(y_g.mean() * 100, 2),
            "Predicted_Risk_%": round(p_g.mean() * 100, 2),
            "ROC_AUC": round(roc_auc_score(y_g, p_g), 4),
            "PR_AUC": round(average_precision_score(y_g, p_g), 4),
            "Brier": round(brier_score_loss(y_g, p_g), 4),
        })

audit_df = pd.DataFrame(audit_rows)
print(audit_df.to_string(index=False))
audit_df.to_csv(os.path.join(out_dir, "p1_subgroup_fairness_audit.csv"), index=False)

# رسم نمودار Subgroup Audit
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
sub_df = audit_df[audit_df["Group_Type"] == "breast_subtype"].sort_values("ROC_AUC")
race_df = audit_df[audit_df["Group_Type"] == "race_origin"].sort_values("ROC_AUC")

sns.barplot(data=sub_df, x="ROC_AUC", y="Subgroup", hue="Subgroup", palette="Blues_d", legend=False, ax=axes[0])
axes[0].set_xlim(0.75, 0.96)
axes[0].set_title("CatBoost ROC-AUC by Molecular Subtype", fontweight="bold")
for i, v in enumerate(sub_df["ROC_AUC"]):
    axes[0].text(v + 0.003, i, f"{v:.3f}", va="center", fontweight="bold")

sns.barplot(data=race_df, x="ROC_AUC", y="Subgroup", hue="Subgroup", palette="Greens_d", legend=False, ax=axes[1])
axes[1].set_xlim(0.75, 0.96)
axes[1].set_title("CatBoost ROC-AUC by Race/Origin (Fairness Audit)", fontweight="bold")
for i, v in enumerate(race_df["ROC_AUC"]):
    axes[1].text(v + 0.003, i, f"{v:.3f}", va="center", fontweight="bold")

plt.tight_layout()
audit_fig = os.path.join(out_dir, "p1_subgroup_audit.png")
plt.savefig(audit_fig, dpi=300)
plt.close()
print(f"📈 نمودار ممیزی زیرگروه‌ها ذخیره شد: {audit_fig}")