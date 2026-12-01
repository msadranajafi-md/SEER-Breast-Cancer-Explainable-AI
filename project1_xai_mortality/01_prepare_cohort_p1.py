"""
Build the Project 1 analytic cohort for 5-year breast-cancer-specific mortality (2010-2018):
- Apply CONSORT inclusion/exclusion criteria (first-primary, invasive, known 5-year outcome)
- Print temporal split summary (2010-2016 train/val vs. 2017-2018 test)
- Generate baseline EDA figure by stage group and molecular subtype
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

P1_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(P1_DIR)
CLEAN_PQ = os.path.join(ROOT_DIR, "data", "clean_seer_breast.parquet")
OUT_PQ = os.path.join(ROOT_DIR, "data", "p1_cohort_5yr_bcm.parquet")
FIG_DIR = os.path.join(ROOT_DIR, "outputs")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    print("Loading harmonized SEER dataset...")
    df = pd.read_parquet(CLEAN_PQ)
    print(f"1. Valid female cohort (2000-2023): {len(df):,}")

    # Restrict to 2010-2018 (complete HER2/metastasis availability & >=5-year follow-up through 2023)
    df = df[(df["year_dx"] >= 2010) & (df["year_dx"] <= 2018)].copy()
    print(f"2. Diagnosis years 2010-2018: {len(df):,}")

    # Restrict to first-primary tumors to avoid patient-level leakage
    df = df[df["is_first_primary"]].drop_duplicates(subset=["patient_id"], keep="first").copy()
    print(f"3. First-primary tumors (unique patients): {len(df):,}")

    # Require positive histology and exclude in situ / Stage 0 disease
    df = df[
        df["histology_confirmed"]
        & (df["stage_group"] != "Stage 0")
        & (df["summary_stage"] != "In situ")
    ].copy()
    print(f"4. Histologically confirmed invasive breast cancer: {len(df):,}")

    # Exclude cases with unknown COD or incomplete 5-year follow-up
    df = df[df["event_bcss"].notna()].copy()
    censored_before_60 = (df["vital_status"] == 0) & (df["survival_months"] < 60)
    other_death_before_60 = (
        (df["vital_status"] == 1) & (df["event_bcss"] == 0) & (df["survival_months"] < 60)
    )
    print(f"   - Excluded censored <60 months (alive): {censored_before_60.sum():,}")
    print(f"   - Excluded competing non-cancer deaths <60 months: {other_death_before_60.sum():,}")

    df = df[~(censored_before_60 | other_death_before_60)].copy()
    print(f"5. Final Project 1 cohort (known 5-year BCSS status): {len(df):,}")

    # Binary target: 1 = breast-cancer-specific death within 60 months, 0 = survived >60 months
    df["target_5yr_bcm"] = ((df["event_bcss"] == 1) & (df["survival_months"] <= 60)).astype("int8")

    n_pos = int(df["target_5yr_bcm"].sum())
    n_neg = len(df) - n_pos
    print("\nTarget distribution (5-Year Breast-Cancer-Specific Mortality):")
    print(f"   - Class 1 (BCM <= 60m): {n_pos:,} ({n_pos / len(df) * 100:.2f}%)")
    print(f"   - Class 0 (Survived > 60m): {n_neg:,} ({n_neg / len(df) * 100:.2f}%)")

    n_train_yr = int((df["year_dx"] <= 2016).sum())
    n_test_yr = int((df["year_dx"] >= 2017).sum())
    print("\nTemporal split summary:")
    print(f"   - Train/Val (2010-2016): {n_train_yr:,}")
    print(f"   - Temporal Test (2017-2018): {n_test_yr:,}")

    df.to_parquet(OUT_PQ, index=False, compression="snappy")
    print(f"\nSaved Project 1 cohort: {OUT_PQ}")

    # Plot 5-year mortality rates across stage and molecular subtype
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    stage_order = ["Stage I", "Stage II", "Stage III", "Stage IV", "Unknown"]
    stage_rates = df.groupby("stage_group")["target_5yr_bcm"].mean().reindex(stage_order) * 100
    sns.barplot(
        x=stage_rates.index, y=stage_rates.values, hue=stage_rates.index,
        palette="Reds_d", legend=False, ax=axes[0]
    )
    axes[0].set_title("5-Year Breast Cancer Mortality by Stage (2010-2018)", fontweight="bold")
    axes[0].set_ylabel("5-Year Mortality (%)")
    axes[0].set_xlabel("Harmonized Stage Group")
    for i, v in enumerate(stage_rates.values):
        axes[0].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
    axes[0].set_ylim(0, max(stage_rates.values) * 1.15)

    sub_order = ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "HR-/HER2-", "Unknown"]
    sub_rates = df.groupby("breast_subtype")["target_5yr_bcm"].mean().reindex(sub_order) * 100
    sns.barplot(
        x=sub_rates.index, y=sub_rates.values, hue=sub_rates.index,
        palette="viridis", legend=False, ax=axes[1]
    )
    axes[1].set_title("5-Year Mortality by Molecular Subtype (2010-2018)", fontweight="bold")
    axes[1].set_ylabel("5-Year Mortality (%)")
    axes[1].set_xlabel("Breast Cancer Subtype")
    for i, v in enumerate(sub_rates.values):
        axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold")
    axes[1].set_ylim(0, max(sub_rates.values) * 1.18)

    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "p1_eda_mortality_by_stage_subtype.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved EDA figure: {fig_path}")


if __name__ == "__main__":
    main()