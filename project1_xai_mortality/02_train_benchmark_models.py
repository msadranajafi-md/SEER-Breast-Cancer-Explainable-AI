"""
Train and temporally validate four models (Logistic Regression, XGBoost, LightGBM, CatBoost)
on the 2010-2016 cohort and evaluate on the unseen 2017-2018 future cohort.
"""

import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
)

P1_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(P1_DIR)
COHORT_PQ = os.path.join(ROOT_DIR, "data", "p1_cohort_5yr_bcm.parquet")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
MODEL_DIR = os.path.join(P1_DIR, "models")

NUM_COLS = [
    "age", "income_k", "tumor_size_mm", "nodes_examined", "nodes_positive",
    "positive_node_ratio", "days_to_treatment",
    "mets_bone", "mets_brain", "mets_liver", "mets_lung",
]
CAT_COLS = [
    "race_origin", "marital_status", "urban_rural", "primary_site", "laterality",
    "histology_group", "grade", "summary_stage", "stage_group",
    "t_stage", "n_stage", "m_stage", "ln_status",
    "er_status", "pr_status", "her2_status", "breast_subtype",
    "surgery_type", "radiation", "chemotherapy", "systemic_surg_seq",
]
FEATURE_COLS = NUM_COLS + CAT_COLS
TARGET_COL = "target_5yr_bcm"


def prep_tree_df(df):
    x = df[FEATURE_COLS].copy()
    for col in CAT_COLS:
        x[col] = x[col].fillna("Unknown").astype("category")
    return x


def prep_catboost_df(df):
    x = df[FEATURE_COLS].copy()
    for col in CAT_COLS:
        x[col] = x[col].fillna("Unknown").astype(str)
    return x


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading Project 1 cohort...")
    df = pd.read_parquet(COHORT_PQ)

    # Strict temporal split: 2010-2016 train/val vs. 2017-2018 unseen test
    train_val_df = df[df["year_dx"] <= 2016].copy()
    test_df = df[df["year_dx"] >= 2017].copy()

    train_df, val_df = train_test_split(
        train_val_df, test_size=0.15, random_state=42, stratify=train_val_df[TARGET_COL]
    )

    print(f"Train (2010-2016, 85%): {len(train_df):,}")
    print(f"Val   (2010-2016, 15%): {len(val_df):,}")
    print(f"Test  (2017-2018 Future): {len(test_df):,}")

    y_train = train_df[TARGET_COL].values
    y_val = val_df[TARGET_COL].values
    y_test = test_df[TARGET_COL].values

    X_train_tree = prep_tree_df(train_df)
    X_val_tree = prep_tree_df(val_df)
    X_test_tree = prep_tree_df(test_df)

    results = []
    test_preds = pd.DataFrame({
        "year_dx": test_df["year_dx"].values,
        "stage_group": test_df["stage_group"].values,
        "breast_subtype": test_df["breast_subtype"].values,
        "race_origin": test_df["race_origin"].values,
        "y_true": y_test,
    })

    # 1. Logistic Regression (linear baseline)
    print("\n[1/4] Training Logistic Regression...")
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
    ])
    lr_pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, C=1.0)),
    ])
    lr_pipe.fit(train_df[FEATURE_COLS], y_train)
    p_lr = lr_pipe.predict_proba(test_df[FEATURE_COLS])[:, 1]
    test_preds["pred_logreg"] = p_lr
    results.append(("Logistic Regression", p_lr))

    # 2. XGBoost
    print("[2/4] Training XGBoost...")
    xgb_model = XGBClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="logloss",
        early_stopping_rounds=50,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_train_tree, y_train, eval_set=[(X_val_tree, y_val)], verbose=False)
    p_xgb = xgb_model.predict_proba(X_test_tree)[:, 1]
    test_preds["pred_xgboost"] = p_xgb
    results.append(("XGBoost", p_xgb))
    print(f"  Best iteration: {xgb_model.best_iteration}")

    # 3. LightGBM
    print("[3/4] Training LightGBM...")
    lgb_model = LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(
        X_train_tree,
        y_train,
        eval_set=[(X_val_tree, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    p_lgb = lgb_model.predict_proba(X_test_tree)[:, 1]
    test_preds["pred_lightgbm"] = p_lgb
    results.append(("LightGBM", p_lgb))
    print(f"  Best iteration: {lgb_model.best_iteration_}")

    # 4. CatBoost
    print("[4/4] Training CatBoost...")
    X_train_cb = prep_catboost_df(train_df)
    X_val_cb = prep_catboost_df(val_df)
    X_test_cb = prep_catboost_df(test_df)

    cb_model = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.05,
        depth=6,
        eval_metric="Logloss",
        early_stopping_rounds=50,
        random_seed=42,
        thread_count=-1,
        verbose=250,
    )
    cb_model.fit(
        X_train_cb,
        y_train,
        cat_features=CAT_COLS,
        eval_set=(X_val_cb, y_val),
        use_best_model=True,
    )
    p_cb = cb_model.predict_proba(X_test_cb)[:, 1]
    test_preds["pred_catboost"] = p_cb
    results.append(("CatBoost", p_cb))

    # Temporal test evaluation
    summary_rows = []
    for name, p in results:
        summary_rows.append({
            "Model": name,
            "ROC_AUC": round(roc_auc_score(y_test, p), 4),
            "PR_AUC": round(average_precision_score(y_test, p), 4),
            "Brier_Score": round(brier_score_loss(y_test, p), 4),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("ROC_AUC", ascending=False)
    print("\nTemporal Test Results (2017-2018, n=93,942):")
    print(summary_df.to_string(index=False))

    summary_df.to_csv(os.path.join(OUT_DIR, "p1_model_comparison.csv"), index=False)
    test_preds.to_parquet(os.path.join(OUT_DIR, "p1_test_predictions.parquet"), index=False)

    with open(os.path.join(MODEL_DIR, "p1_models_bundle.pkl"), "wb") as f:
        pickle.dump({
            "xgb": xgb_model,
            "lgb": lgb_model,
            "cb": cb_model,
            "num_cols": NUM_COLS,
            "cat_cols": CAT_COLS,
            "feature_cols": FEATURE_COLS,
            "cat_categories": {c: X_train_tree[c].cat.categories.tolist() for c in CAT_COLS},
        }, f)

    # Plot ROC and Precision-Recall curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    colors = ["#7f8c8d", "#e74c3c", "#2980b9", "#27ae60"]

    for (name, p), col in zip(results, colors):
        fpr, tpr, _ = roc_curve(y_test, p)
        roc_val = roc_auc_score(y_test, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {roc_val:.4f})", color=col, lw=2)

        prec, rec, _ = precision_recall_curve(y_test, p)
        pr_val = average_precision_score(y_test, p)
        axes[1].plot(rec, prec, label=f"{name} (PR-AUC = {pr_val:.4f})", color=col, lw=2)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curve — Temporal Test (2017-2018)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    baseline_pr = y_test.mean()
    axes[1].axhline(baseline_pr, color="k", linestyle="--", alpha=0.5, label=f"Baseline ({baseline_pr:.3f})")
    axes[1].set_title("Precision-Recall Curve — Temporal Test (2017-2018)", fontweight="bold")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision (PPV)")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "p1_roc_pr_curves.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"\nSaved ROC/PR figure: {fig_path}")


if __name__ == "__main__":
    main()