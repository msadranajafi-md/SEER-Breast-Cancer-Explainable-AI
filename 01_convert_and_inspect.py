"""
Convert raw SEER*Stat CSV export to compressed Parquet in memory-safe chunks
and print value distributions for key registry fields.
"""

import os
from collections import Counter
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

RAW_CSV_PATH = os.environ.get(
    "SEER_CSV_PATH",
    os.path.join(DATA_DIR, "Breast_SEER17_2000_2023.csv"),
)
PARQUET_PATH = os.path.join(DATA_DIR, "raw_seer_breast.parquet")

INSPECT_COLS = [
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
    "COD to site recode",
]


def main():
    if not os.path.exists(RAW_CSV_PATH):
        raise FileNotFoundError(
            f"Raw SEER CSV not found at: {RAW_CSV_PATH}\n"
            "Place Breast_SEER17_2000_2023.csv inside data/ or set SEER_CSV_PATH."
        )

    counters = {col: Counter() for col in INSPECT_COLS}
    writer = None
    first_schema = None
    total_rows = 0

    print("Converting raw CSV to Parquet in 200k-row chunks...")

    for i, chunk in enumerate(
        pd.read_csv(RAW_CSV_PATH, dtype=str, na_filter=False, chunksize=200_000)
    ):
        total_rows += len(chunk)

        for col in INSPECT_COLS:
            if col in chunk.columns:
                counters[col].update(chunk[col].value_counts().to_dict())

        table = pa.Table.from_pandas(chunk, preserve_index=False)
        if writer is None:
            first_schema = table.schema
            writer = pq.ParquetWriter(PARQUET_PATH, first_schema, compression="snappy")
        else:
            table = table.cast(first_schema)
        writer.write_table(table)
        print(f"  Chunk {i + 1}: {total_rows:,} rows processed")

    if writer is not None:
        writer.close()

    csv_mb = os.path.getsize(RAW_CSV_PATH) / (1024 * 1024)
    pq_mb = os.path.getsize(PARQUET_PATH) / (1024 * 1024)
    print(f"\nDone. CSV: {csv_mb:.1f} MB -> Parquet: {pq_mb:.1f} MB")

    print("\n--- Top 10 Values for Key Columns ---")
    for col in INSPECT_COLS:
        print(f"\n{col} (unique={len(counters[col])}):")
        for val, count in counters[col].most_common(10):
            print(f"  {repr(val)}: {count:,}")


if __name__ == "__main__":
    main()