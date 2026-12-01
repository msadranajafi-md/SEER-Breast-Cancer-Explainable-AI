"""
Audit remaining categorical distributions and special numeric/non-digit SEER codes
(e.g., 95-99 lymph node flags, 2023+ surgery codes, T/N/M prefixes) on the raw Parquet file.
"""

import os
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARQUET_PATH = os.path.join(SCRIPT_DIR, "data", "raw_seer_breast.parquet")

COLS_TO_CHECK = [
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

NUM_COLS = [
    "Tumor Size Over Time Recode (1988+)",
    "Regional nodes examined (1988+)",
    "Regional nodes positive (1988+)",
    "Time from diagnosis to treatment in days recode",
    "Survival months",
    "Survival Days",
]


def main():
    df = pd.read_parquet(PARQUET_PATH, columns=COLS_TO_CHECK)
    print(f"Parquet loaded. Shape: {df.shape}")

    for col in COLS_TO_CHECK:
        vc = df[col].value_counts()
        print(f"\n{col} (unique={len(vc)}):")
        for val, count in vc.head(8).items():
            print(f"  {repr(val)}: {count:,}")

    df_num = pd.read_parquet(PARQUET_PATH, columns=NUM_COLS)
    print("\n--- Special / Non-Digit Codes & High Values (>= 90) ---")
    for col in NUM_COLS:
        s = df_num[col]
        non_digits = s[~s.str.isdigit()].value_counts().head(6)
        digits = pd.to_numeric(s[s.str.isdigit()], errors="coerce")
        high_vals = digits[digits >= 90].value_counts().sort_index().tail(8)
        print(f"\n{col}:")
        print("  Non-digits:", dict(non_digits))
        print("  Largest numbers (>=90):", dict(high_vals))


if __name__ == "__main__":
    main()