import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# مسیر ریشه پروژه
p1_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(p1_dir)
clean_pq = os.path.join(root_dir, "data", "clean_seer_breast.parquet")
out_pq = os.path.join(root_dir, "data", "p1_cohort_5yr_bcm.parquet")
fig_dir = os.path.join(root_dir, "outputs")
os.makedirs(fig_dir, exist_ok=True)

print("⏳ در حال بارگذاری دیتاست تمیز...")
df = pd.read_parquet(clean_pq)
print(f"1️⃣ کل بیماران خانم معتبر (2000-2023): {len(df):,}")

# فیلتر ۱: بازه زمانی ۲۰۱۰ تا ۲۰۱۸ (دارای وضعیت HER2، متاستاز و فرصت پیگیری ۵ ساله تا ۲۰۲۳)
df = df[(df["year_dx"] >= 2010) & (df["year_dx"] <= 2018)].copy()
print(f"2️⃣ بازه زمانی 2010–2018: {len(df):,}")

# فیلتر ۲: فقط اولین تومور اولیه و یک ردیف به ازای هر بیمار (جلوگیری از Patient-level Leakage)
df = df[df["is_first_primary"]].drop_duplicates(subset=["patient_id"], keep="first").copy()
print(f"3️⃣ اولین تومور اولیه (First Primary): {len(df):,}")

# فیلتر ۳: تایید هیستولوژیک مثبت و حذف موارد غیرتهاجمی (In situ / Stage 0)
df = df[df["histology_confirmed"] & (df["stage_group"] != "Stage 0") & (df["summary_stage"] != "In situ")].copy()
print(f"4️⃣ سرطان تهاجمی با تایید هیستولوژی: {len(df):,}")

# فیلتر ۴: مشخص بودن وضعیت ۵ ساله (۶۰ ماهه) مرگ اختصاصی سرطان پستان
df = df[df["event_bcss"].notna()].copy()
censored_before_60 = (df["vital_status"] == 0) & (df["survival_months"] < 60)
other_death_before_60 = (df["vital_status"] == 1) & (df["event_bcss"] == 0) & (df["survival_months"] < 60)
print(f"   - حذف شده به علت پیگیری کمتر از ۶۰ ماه (Alive <60m): {censored_before_60.sum():,}")
print(f"   - حذف شده به علت مرگ غیرسرطانی زیر ۶۰ ماه (Competing Death <60m): {other_death_before_60.sum():,}")

df = df[~(censored_before_60 | other_death_before_60)].copy()
print(f"5️⃣ کوهورت نهایی پروژه ۱ (دارای وضعیت قطعی ۵ ساله): {len(df):,}")

# تعریف متغیر هدف (Target): 1 = مرگ ناشی از سرطان پستان در عرض ۶۰ ماه، 0 = بقا بالای ۶۰ ماه
df["target_5yr_bcm"] = ((df["event_bcss"] == 1) & (df["survival_months"] <= 60)).astype("int8")

n_pos = int(df["target_5yr_bcm"].sum())
n_neg = len(df) - n_pos
print(f"\n🎯 توزیع متغیر هدف (5-Year Breast Cancer Mortality):")
print(f"   - مرگ سرطانی <= 60 ماه (Class 1): {n_pos:,} ({n_pos/len(df)*100:.2f}%)")
print(f"   - زنده یا بقای سرطانی > 60 ماه (Class 0): {n_neg:,} ({n_neg/len(df)*100:.2f}%)")

# بررسی تقسیم زمانی (Temporal Split)
n_train_yr = (df["year_dx"] <= 2016).sum()
n_test_yr = (df["year_dx"] >= 2017).sum()
print(f"\n📅 تقسیم زمانی (Temporal Validation):")
print(f"   - آموزش و اعتبارسنجی (2010–2016): {n_train_yr:,}")
print(f"   - تست آینده‌نگر (2017–2018): {n_test_yr:,}")

# ذخیره کوهورت پروژه ۱
df.to_parquet(out_pq, index=False, compression="snappy")
print(f"\n💾 ذخیره شد در: {out_pq}")

# رسم نمودار بررسی سلامت بالینی (EDA): نرخ مرگ ۵ ساله بر اساس Stage و Subtype
sns.set_theme(style="whitegrid", context="notebook")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

stage_order = ["Stage I", "Stage II", "Stage III", "Stage IV", "Unknown"]
stage_rates = df.groupby("stage_group")["target_5yr_bcm"].mean().reindex(stage_order) * 100
sns.barplot(x=stage_rates.index, y=stage_rates.values, hue=stage_rates.index, palette="Reds_d", legend=False, ax=axes[0])
axes[0].set_title("5-Year Breast Cancer Mortality by Stage (2010–2018)", fontweight="bold")
axes[0].set_ylabel("5-Year Mortality (%)")
axes[0].set_xlabel("Harmonized Stage Group")
for i, v in enumerate(stage_rates.values):
    axes[0].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
axes[0].set_ylim(0, max(stage_rates.values) * 1.15)

sub_order = ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "HR-/HER2-", "Unknown"]
sub_rates = df.groupby("breast_subtype")["target_5yr_bcm"].mean().reindex(sub_order) * 100
sns.barplot(x=sub_rates.index, y=sub_rates.values, hue=sub_rates.index, palette="viridis", legend=False, ax=axes[1])
axes[1].set_title("5-Year Mortality by Molecular Subtype (2010–2018)", fontweight="bold")
axes[1].set_ylabel("5-Year Mortality (%)")
axes[1].set_xlabel("Breast Cancer Subtype")
for i, v in enumerate(sub_rates.values):
    axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold")
axes[1].set_ylim(0, max(sub_rates.values) * 1.18)

plt.tight_layout()
fig_path = os.path.join(fig_dir, "p1_eda_mortality_by_stage_subtype.png")
plt.savefig(fig_path, dpi=300)
print(f"📈 نمودار بالینی EDA ذخیره شد در: {fig_path}")