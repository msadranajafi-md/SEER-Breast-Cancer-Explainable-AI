import os
from collections import Counter
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# مسیر فایل خام و مسیر ذخیره فایل پارکت
raw_csv = r"f:\Research\SBMU Cancer research center\breast new projects\Breast cancer\CSV export\Breast_SEER17_2000_2023.csv"
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "data")
os.makedirs(data_dir, exist_ok=True)
parquet_path = os.path.join(data_dir, "raw_seer_breast.parquet")

# ستون‌هایی که می‌خواهیم مقادیر واقعی داخلشان را بشناسیم
inspect_cols = [
    "Sequence number",
    "Primary by international rules",
    "Diagnostic Confirmation",
    "Grade Recode (thru 2017)",
    "Derived Summary Grade 2018 (2018+)",
    "Combined Summary Stage with Expanded Regional Codes (2004+)",
    "Derived AJCC Stage Group, 7th ed (2010-2015)",
    "7th Edition Stage Group Recode (2016-2017)",
    "Derived EOD 2018 Stage Group Recode (2018+)",
    "Tumor Size Over Time Recode (1988+)",
    "Regional nodes examined (1988+)",
    "Regional nodes positive (1988+)",
    "Chemotherapy recode (yes, no/unk)",
    "Radiation recode",
    "RX Summ--Surg Prim Site (1998-2022)",
    "Survival months flag",
    "SEER other cause of death classification",
    "COD to site recode"
]

counters = {col: Counter() for col in inspect_cols}
writer = None
first_schema = None
total_rows = 0

print("🚀 در حال تبدیل CSV به Parquet (به صورت تکه‌تکه برای مصرف کم رم)...")

for i, chunk in enumerate(pd.read_csv(raw_csv, dtype=str, na_filter=False, chunksize=200_000)):
    total_rows += len(chunk)
    
    # شمارش مقادیر ستون‌های مهم
    for col in inspect_cols:
        if col in chunk.columns:
            counters[col].update(chunk[col].value_counts().to_dict())
            
    # تبدیل به جدول Arrow و ذخیره در فایل Parquet
    table = pa.Table.from_pandas(chunk, preserve_index=False)
    if writer is None:
        first_schema = table.schema
        writer = pq.ParquetWriter(parquet_path, first_schema, compression="snappy")
    else:
        table = table.cast(first_schema)
    writer.write_table(table)
    print(f"  Chunk {i+1} done -> {total_rows:,} rows processed")

if writer:
    writer.close()

csv_mb = os.path.getsize(raw_csv) / (1024 * 1024)
pq_mb = os.path.getsize(parquet_path) / (1024 * 1024)
print(f"\n✅ تبدیل کامل شد!")
print(f"📦 حجم CSV خام: {csv_mb:.1f} MB  --->  📦 حجم Parquet جدید: {pq_mb:.1f} MB")

print("\n================ بررسی مقادیر واقعی ستون‌ها (Top 10) ================")
for col in inspect_cols:
    print(f"\n🔹 {col} (Unique: {len(counters[col])}):")
    for k, v in counters[col].most_common(10):
        print(f"    {repr(k)}: {v:,}")