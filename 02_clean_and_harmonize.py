import os
import re
import numpy as np
import pandas as pd

base_dir = os.path.dirname(os.path.abspath(__file__))
raw_pq = os.path.join(base_dir, "data", "raw_seer_breast.parquet")
clean_pq = os.path.join(base_dir, "data", "clean_seer_breast.parquet")

# 1) ساخت ساختار پوشه‌های پروژه و فایل .gitignore برای گیت‌هاب
for folder in ["project1_xai_mortality", "project2_deep_survival", "outputs"]:
    os.makedirs(os.path.join(base_dir, folder), exist_ok=True)

gitignore_path = os.path.join(base_dir, ".gitignore")
if not os.path.exists(gitignore_path):
    with open(gitignore_path, "w", encoding="utf-8") as f:
        f.write("data/\n*.parquet\n*.csv\n__pycache__/\n.ipynb_checkpoints/\n*.pkl\n*.pt\n")
    print("✅ .gitignore و پوشه‌های پروژه ساخته شدند.")

print("⏳ در حال بارگذاری فایل Parquet خام...")
df = pd.read_parquet(raw_pq)
n_initial = len(df)
print(f"📌 تعداد کل رکوردهای اولیه: {n_initial:,}")

# 2) حذف موارد DCO / Autopsy و موارد بدون تاریخ بقا
mask_dco = df["Type of Reporting Source"].isin(["Death certificate only", "Autopsy only"])
df = df[~mask_dco].copy()
n_after_dco = len(df)
print(f"📌 بعد از حذف DCO/Autopsy ({n_initial - n_after_dco:,} مورد): {n_after_dco:,}")

# 3) حفظ بیماران خانم (Female)
mask_female = df["Sex"] == "Female"
df = df[mask_female].copy()
n_after_sex = len(df)
print(f"📌 بعد از حذف بیماران مرد ({n_after_dco - n_after_sex:,} مورد): {n_after_sex:,}")

# اطمینان از عددی بودن زمان بقا
df["survival_months"] = pd.to_numeric(df["Survival months"], errors="coerce")
df["survival_days"] = pd.to_numeric(df["Survival Days"], errors="coerce")
df = df.dropna(subset=["survival_months", "survival_days"]).copy()
df["survival_months"] = df["survival_months"].astype("int32")
df["survival_days"] = df["survival_days"].astype("int32")

# 4) مهندسی و استانداردسازی ویژگی‌ها
out = pd.DataFrame(index=df.index)
out["patient_id"] = df["Patient ID"]
out["year_dx"] = pd.to_numeric(df["Year of diagnosis"], errors="coerce").astype("int16")
out["is_first_primary"] = df["Sequence number"].isin(["One primary only", "1st of 2 or more primaries"])
out["histology_confirmed"] = df["Diagnostic Confirmation"] == "Positive histology"

# سن تشخیص (عددی)
age_str = df["Age recode with single ages and 85+"]
out["age"] = np.where(
    age_str.str.contains("< 1", na=False), 0,
    pd.to_numeric(age_str.str.extract(r"(\d+)", expand=False), errors="coerce")
).astype("float32")

# وضعیت تأهل
marital_map = {
    "Married (including common law)": "Married/Partner",
    "Unmarried or Domestic Partner": "Married/Partner",
    "Single (never married)": "Single",
    "Divorced": "Divorced/Separated",
    "Separated": "Divorced/Separated",
    "Widowed": "Widowed",
}
out["marital_status"] = df["Marital status at diagnosis"].map(marital_map).fillna("Unknown")

# نژاد / قومیت
out["race_origin"] = df["Race and origin recode (NHW, NHB, NHAIAN, NHAPI, Hispanic)"]

# درآمد خانوار (تبدیل بازه به عدد هزار دلار + نگه داشتن دسته‌بندی)
inc_s = df["Median household income inflation adj to 2024"]
inc_num = pd.to_numeric(inc_s.str.extract(r"\$(\d+),", expand=False), errors="coerce")
inc_num = np.where(inc_s.str.contains("< \$", regex=True, na=False), 35.0, inc_num)
out["income_k"] = pd.Series(inc_num, index=df.index, dtype="float32")

# کد شهری/روستایی
ru = df["Rural-Urban Continuum Code"]
out["urban_rural"] = np.select(
    [
        ru.str.contains("ge 1 million", na=False),
        ru.str.contains("250,000 to 1 million", na=False),
        ru.str.contains("lt 250 thousand", na=False),
        ru.str.contains("adjacent to a metropolitan", na=False),
        ru.str.contains("not adjacent to a metropolitan", na=False),
    ],
    ["Metro >=1M", "Metro 250k-1M", "Metro <250k", "Non-Metro Adj", "Non-Metro Non-Adj"],
    default="Unknown"
)

# پاتولوژی: محل تومور، طرف، هیستولوژی
out["primary_site"] = df["Primary Site - labeled"]
out["laterality"] = np.where(
    df["Laterality"].str.contains("Left", na=False), "Left",
    np.where(df["Laterality"].str.contains("Right", na=False), "Right", "Other/Unknown")
)
hist = df["Histologic Type ICD-O-3"]
out["histology_group"] = np.select(
    [hist == "8500", hist == "8520", hist == "8522", hist == "8523", hist == "8480"],
    ["IDC (8500)", "ILC (8520)", "Mixed IDC/ILC (8522)", "IDC+Other (8523)", "Mucinous (8480)"],
    default="Other"
)

# هماهنگ‌سازی Grade در طول ۲۰۰۴–۲۰۲۳
g17 = df["Grade Recode (thru 2017)"]
g18 = df["Derived Summary Grade 2018 (2018+)"]
g_raw = np.where(out["year_dx"] <= 2017, g17, g18)
g_s = pd.Series(g_raw, index=df.index)
out["grade"] = np.select(
    [
        g_s.str.contains("Well differentiated|category \(1\)|Low grade", case=False, na=False),
        g_s.str.contains("Moderately differentiated|category \(2\)|Intermediate", case=False, na=False),
        g_s.str.contains("Poorly differentiated|Undifferentiated|category \(3\)|High grade", case=False, na=False),
    ],
    ["Grade 1", "Grade 2", "Grade 3/4"],
    default="Unknown"
)

# Summary Stage (2004+)
ss = df["Combined Summary Stage with Expanded Regional Codes (2004+)"]
out["summary_stage"] = np.select(
    [
        ss == "Localized only",
        ss.str.contains("Regional", na=False),
        ss.str.contains("Distant", na=False),
        ss == "In situ",
    ],
    ["Localized", "Regional", "Distant", "In situ"],
    default="Unknown"
)

# هماهنگ‌سازی Stage Group و T, N, M (2010+)
stg_raw = np.where(
    out["year_dx"] <= 2015, df["Derived AJCC Stage Group, 7th ed (2010-2015)"],
    np.where(out["year_dx"] <= 2017, df["7th Edition Stage Group Recode (2016-2017)"],
             df["Derived EOD 2018 Stage Group Recode (2018+)"])
)
stg_s = pd.Series(stg_raw, index=df.index).str.upper()
out["stage_group"] = np.select(
    [
        stg_s.isin(["IA", "IB", "1A", "1B", "1"]),
        stg_s.isin(["IIA", "IIB", "2A", "2B", "2"]),
        stg_s.isin(["IIIA", "IIIB", "IIIC", "3A", "3B", "3C", "3"]),
        stg_s.isin(["IV", "4"]),
        stg_s.isin(["0", "0IS"]),
    ],
    ["Stage I", "Stage II", "Stage III", "Stage IV", "Stage 0"],
    default="Unknown"
)

def clean_tnm(series_list, prefix_char):
    raw = np.where(out["year_dx"] <= 2015, series_list[0],
          np.where(out["year_dx"] <= 2017, series_list[1], series_list[2]))
    s = pd.Series(raw, index=df.index).str.upper().str.strip()
    s = s.str.replace(r"^[CPY]+", "", regex=True).str.replace(f"^{prefix_char}", "", regex=True)
    return s

t_s = clean_tnm([df["Derived AJCC T, 7th ed (2010-2015)"], df["Derived SEER Combined T (2016-2017)"], df["Derived EOD 2018 T Recode (2018+)"]], "T")
out["t_stage"] = np.select(
    [t_s.str.contains("IS", na=False), t_s.str.startswith("0", na=False), t_s.str.startswith("1", na=False),
     t_s.str.startswith("2", na=False), t_s.str.startswith("3", na=False), t_s.str.startswith("4", na=False)],
    ["Tis", "T0", "T1", "T2", "T3", "T4"], default="Unknown"
)

n_s = clean_tnm([df["Derived AJCC N, 7th ed (2010-2015)"], df["Derived SEER Combined N (2016-2017)"], df["Derived EOD 2018 N Recode (2018+)"]], "N")
out["n_stage"] = np.select(
    [n_s.str.startswith("0", na=False), n_s.str.startswith("1", na=False),
     n_s.str.startswith("2", na=False), n_s.str.startswith("3", na=False)],
    ["N0", "N1", "N2", "N3"], default="Unknown"
)

m_s = clean_tnm([df["Derived AJCC M, 7th ed (2010-2015)"], df["Derived SEER Combined M (2016-2017)"], df["Derived EOD 2018 M Recode (2018+)"]], "M")
out["m_stage"] = np.select(
    [m_s.str.startswith("0", na=False), m_s.str.startswith("1", na=False)],
    ["M0", "M1"], default="Unknown"
)

# سایز تومور (میلی‌متر)
ts = df["Tumor Size Over Time Recode (1988+)"]
ts_num = pd.to_numeric(ts, errors="coerce")
ts_num = np.where(ts.str.startswith("990", na=False), 0.5, ts_num)
ts_num = np.where(ts.str.startswith("000", na=False), 0.0, ts_num)
ts_num = np.where((ts_num > 400), np.nan, ts_num)
out["tumor_size_mm"] = pd.Series(ts_num, index=df.index, dtype="float32")

# غدد لنفاوی بررسی‌شده و مثبت (با تفکیک کدهای ۹۵–۹۹)
ne = pd.to_numeric(df["Regional nodes examined (1988+)"], errors="coerce")
np_raw = pd.to_numeric(df["Regional nodes positive (1988+)"], errors="coerce")

out["nodes_examined"] = np.where(ne <= 90, ne, np.nan).astype("float32")
out["nodes_positive"] = np.where(np_raw <= 90, np_raw, np.where(np_raw == 98, 0.0, np.nan)).astype("float32")
out["ln_status"] = np.select(
    [np_raw == 0, (np_raw >= 1) & (np_raw <= 90), np_raw.isin([95, 97]), np_raw == 98],
    ["Negative", "Positive (Counted)", "Positive (Uncounted/FNA)", "Not Examined"],
    default="Unknown"
)
out["positive_node_ratio"] = np.where(
    (out["nodes_examined"] > 0) & out["nodes_positive"].notna(),
    out["nodes_positive"] / out["nodes_examined"],
    np.nan
).astype("float32")

# بیومارکرها و زیرتیپ مولکولی
er_s = df["ER Status Recode Breast Cancer (1990+)"]
pr_s = df["PR Status Recode Breast Cancer (1990+)"]
her2_s = df["Derived HER2 Recode (2010+)"]

out["er_status"] = np.where(er_s.isin(["Positive", "Negative"]), er_s, "Unknown")
out["pr_status"] = np.where(pr_s.isin(["Positive", "Negative"]), pr_s, "Unknown")
out["her2_status"] = np.where(her2_s.isin(["Positive", "Negative"]), her2_s, "Unknown")
sub_s = df["Breast Subtype (2010+)"]
out["breast_subtype"] = np.where(
    sub_s.isin(["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "HR-/HER2-"]), sub_s, "Unknown"
)

# متاستازهای ارگانی (2010+)
for col_raw, col_new in [
    ("SEER Combined Mets at DX-bone (2010+)", "mets_bone"),
    ("SEER Combined Mets at DX-brain (2010+)", "mets_brain"),
    ("SEER Combined Mets at DX-liver (2010+)", "mets_liver"),
    ("SEER Combined Mets at DX-lung (2010+)", "mets_lung"),
]:
    s = df[col_raw]
    out[col_new] = np.where(s == "Yes", 1.0, np.where(s == "No", 0.0, np.nan)).astype("float32")

# درمان‌ها: جراحی (اتصال ۲۰۱۰–۲۰۲۲ و ۲۰۲۳+)، رادیوتراپی، شیمی‌درمانی، فاصله تا درمان
surg_22 = df["RX Summ--Surg Prim Site (1998-2022)"]
surg_23 = df["RX Summ--Surg Prim Site 2023 (2023+)"].str.replace("^A", "", regex=True).str.slice(0, 2)
surg_code = pd.to_numeric(np.where(out["year_dx"] <= 2022, surg_22, surg_23), errors="coerce")

out["surgery_type"] = np.select(
    [surg_code == 0, (surg_code >= 20) & (surg_code <= 24), (surg_code >= 30) & (surg_code <= 80)],
    ["None", "BCS (Lumpectomy)", "Mastectomy"],
    default="Other/Unknown"
)
out["reason_no_surgery"] = df["Reason no cancer-directed surgery"]

rad = df["Radiation recode"]
out["radiation"] = np.select(
    [
        rad.isin(["Beam radiation", "Radioactive implants (includes brachytherapy) (1988+)",
                  "Combination of beam with implants or isotopes", "Radioisotopes (1988+)",
                  "Radiation, NOS  method or source not specified"]),
        rad == "Refused (1988+)",
    ],
    ["Yes", "Refused"],
    default="None/Unknown"
)
out["chemotherapy"] = df["Chemotherapy recode (yes, no/unk)"]

seq = df["RX Summ--Systemic/Sur Seq (2007+)"]
out["systemic_surg_seq"] = np.select(
    [
        seq == "Systemic therapy after surgery",
        seq.isin(["Systemic therapy before surgery", "Systemic therapy both before and after surgery"]),
        seq == "No systemic therapy and/or surgical procedures",
    ],
    ["Adjuvant", "Neoadjuvant/Both", "None"],
    default="Other/Unknown"
)

dtt = df["Time from diagnosis to treatment in days recode"]
out["days_to_treatment"] = np.where(
    dtt == "731+ days", 731.0,
    pd.to_numeric(dtt, errors="coerce")
).astype("float32")

# پیامدهای بقا و ریسک‌های رقیب (Survival & Competing Risks)
out["survival_months"] = df["survival_months"]
out["survival_days"] = df["survival_days"]
out["vital_status"] = (df["Vital status recode (study cutoff used)"] == "Dead").astype("int8")

csd = df["SEER cause-specific death classification"]
ocd = df["SEER other cause of death classification"]
cod = df["COD to site recode"]

# 1 = مرگ ناشی از سرطان پستان، 0 = زنده یا مرگ غیرسرطانی، NaN = علت مرگ نامشخص
out["event_bcss"] = np.where(
    csd == "Dead (attributable to this cancer dx)", 1.0,
    np.where(csd == "Alive or dead of other cause", 0.0, np.nan)
).astype("float32")

# ریسک رقیب ۳ گانه: 0=Alive/Censored, 1=Breast Cancer, 2=Cardiovascular, 3=Other Non-BC Death, -1=Unknown COD
is_cvd = cod.isin(["Diseases of Heart", "Cerebrovascular Diseases", "Atherosclerosis",
                   "Aortic Aneurysm and Dissection", "Hypertension without Heart Disease",
                   "Other Diseases of Arteries, Arterioles, Capillaries"])
out["event_competing"] = np.select(
    [
        out["vital_status"] == 0,
        csd == "Dead (attributable to this cancer dx)",
        (ocd == "Dead (attributable to causes other than this cancer dx)") & is_cvd,
        ocd == "Dead (attributable to causes other than this cancer dx)",
    ],
    [0, 1, 2, 3],
    default=-1
).astype("int8")

out["cod_label"] = cod

out.to_parquet(clean_pq, index=False, compression="snappy")
pq_mb = os.path.getsize(clean_pq) / (1024 * 1024)

print(f"\n✅ دیتاست تمیز و استانداردشده با موفقیت ذخیره شد! ({pq_mb:.1f} MB)")
print(f"📊 تعداد نهایی بیماران خانم (با زمان بقای معتبر): {len(out):,}")
print(f"📌 تعداد بیماران اولین تومور اولیه (First Primary): {out['is_first_primary'].sum():,}")

print("\n--- خلاصه متغیرهای کلیدی (Sanity Check) ---")
for col in ["grade", "stage_group", "t_stage", "n_stage", "m_stage", "surgery_type", "breast_subtype", "event_competing"]:
    print(f"\n🔹 {col}:")
    print(out[col].value_counts(dropna=False).to_dict())