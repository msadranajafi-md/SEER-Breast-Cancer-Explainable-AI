import os
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
parquet_path = os.path.join(script_dir, "data", "raw_seer_breast.parquet")

cols_to_check = [
    "Marital status at diagnosis",
    "Median household income inflation adj to 2024",
    "Rural-Urban Continuum Code",
    "Histologic Type ICD-O-3",
    "Derived AJCC T, 7th ed (2010-2015)",
    "Derived SEER Combined T (2016-2017)",
    "Derived EOD 2018 T Recode (2018+)",
    "Derived AJCC N, 7th ed (2010-2015)",
    "Derived SEER Combined N (2016-2017)",
    "Derived EOD 2018 N Recode (2018+)",
    "Derived AJCC M, 7th ed (2010-2015)",
    "Derived SEER Combined M (2016-2017)",
    "Derived EOD 2018 M Recode (2018+)",
    "SEER Combined Mets at DX-bone (2010+)",
    "SEER Combined Mets at DX-brain (2010+)",
    "ER Status Recode Breast Cancer (1990+)",
    "Estrogen Receptor Summary (2018+)",
    "HER2 Overall Summary Recode (2018+)",
    "Reason no cancer-directed surgery",
    "RX Summ--Surg Prim Site 2023 (2023+)",
    "RX Summ--Systemic/Sur Seq (2007+)",
]

df = pd.read_parquet(parquet_path, columns=cols_to_check)
print(f"✅ Parquet loaded! Shape: {df.shape}")

for col in cols_to_check:
    vc = df[col].value_counts()
    print(f"\n🔹 {col} (Unique: {len(vc)}):")
    for k, v in vc.head(8).items():
        print(f"    {repr(k)}: {v:,}")

num_cols = [
    "Tumor Size Over Time Recode (1988+)",
    "Regional nodes examined (1988+)",
    "Regional nodes positive (1988+)",
    "Time from diagnosis to treatment in days recode",
    "Survival months",
    "Survival Days",
]
df_num = pd.read_parquet(parquet_path, columns=num_cols)
print("\n================ بررسی مقادیر غیرعددی و اعداد بزرگ ستون‌های عددی ================")
for col in num_cols:
    s = df_num[col]
    non_digits = s[~s.str.isdigit()].value_counts().head(6)
    digits = pd.to_numeric(s[s.str.isdigit()], errors="coerce")
    high_vals = digits[digits >= 90].value_counts().sort_index().tail(8)
    print(f"\n🔸 {col}:")
    print("   Non-digits:", dict(non_digits))
    print("   Largest numbers (>=90):", dict(high_vals))
    