"""
Step 3: Two-Stage Loss Given Default (LGD) Modeling (Out-of-Time Validation).
Implements a banking-standard Hurdle LGD architecture:
- Stage 1: Logistic Regression predicting P(Zero Recovery | X)
- Stage 2: Gradient Boosted Regressor predicting conditional LGD given partial recovery
Trained on historical vintages (<= 2015) and validated strictly Out-of-Time (2016-2017).
"""

from pathlib import Path
import duckdb
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "lgd_ifrs9.db"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

NUM_FEATURES = [
    "funded_amnt",
    "term_months",
    "int_rate",
    "emp_years",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "fico_score",
    "open_acc",
    "pub_rec",
    "revol_util",
    "total_acc",
    "installment_to_inc",
]
CAT_FEATURES = ["sub_grade", "home_ownership", "purpose"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                NUM_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CAT_FEATURES,
            ),
        ]
    )


def train_and_score_lgd() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load cleaned datasets from DuckDB
    with duckdb.connect(DB_PATH.as_posix()) as con:
        df = con.execute(f"""
            SELECT issue_year, {', '.join(ALL_FEATURES)}, lgd, is_zero_recovery
            FROM lgd_clean
        """).df()

        active_df = con.execute(f"""
            SELECT rowid AS loan_id, loan_status, ead, grade, {', '.join(ALL_FEATURES)}
            FROM active_clean
        """).df()

    # 2. Out-of-Time (OOT) split: Train on vintages <= 2015, Test on 2016-2017
    train_mask = df["issue_year"] <= 2015
    test_mask = df["issue_year"] > 2015

    X_train = df.loc[train_mask, ALL_FEATURES]
    y_lgd_train = df.loc[train_mask, "lgd"].values
    y_zero_train = df.loc[train_mask, "is_zero_recovery"].values

    X_test = df.loc[test_mask, ALL_FEATURES]
    y_lgd_test = df.loc[test_mask, "lgd"].values
    y_zero_test = df.loc[test_mask, "is_zero_recovery"].values

    base_prep = build_preprocessor()

    # 3. Stage 1: Classification model for P(Zero Recovery | X)
    stage1_clf = Pipeline([
        ("prep", clone(base_prep)),
        ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
    ])
    stage1_clf.fit(X_train, y_zero_train)

    p_zero_test = stage1_clf.predict_proba(X_test)[:, 1]
    stage1_auc = roc_auc_score(y_zero_test, p_zero_test)

    # 4. Stage 2: Conditional Severity Regressor on partial-recovery loans (LGD < 1)
    partial_mask_train = y_zero_train == 0
    X_train_partial = X_train[partial_mask_train]
    y_lgd_train_partial = y_lgd_train[partial_mask_train]

    stage2_reg = Pipeline([
        ("prep", clone(base_prep)),
        ("reg", HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=100,
            random_state=42,
        )),
    ])
    stage2_reg.fit(X_train_partial, y_lgd_train_partial)

    cond_lgd_test = np.clip(stage2_reg.predict(X_test), 0.0, 1.0)

    # 5. Combine Stage 1 and Stage 2 into expected LGD
    pred_lgd_test = p_zero_test * 1.0 + (1.0 - p_zero_test) * cond_lgd_test

    rmse = root_mean_squared_error(y_lgd_test, pred_lgd_test)
    mae = mean_absolute_error(y_lgd_test, pred_lgd_test)

    print(f"=== Two-Stage LGD Out-of-Time Performance (Train <=2015: N={len(X_train):,} | OOT 2016-17: N={len(X_test):,}) ===")
    print(f"Stage 1 (Zero-Recovery Classifier) ROC AUC: {stage1_auc:.4f}")
    print(f"Combined Two-Stage LGD RMSE:                {rmse:.4f}")
    print(f"Combined Two-Stage LGD MAE:                 {mae:.4f}")
    print(f"Actual Mean LGD (OOT Test Set):             {y_lgd_test.mean():.4f}")
    print(f"Predicted Mean LGD (OOT Test Set):          {pred_lgd_test.mean():.4f}")

    # 6. Calibration plot by decile
    cal_df = pd.DataFrame({"actual": y_lgd_test, "pred": pred_lgd_test})
    cal_df["decile"] = pd.qcut(cal_df["pred"], q=10, duplicates="drop")
    decile_summary = cal_df.groupby("decile", observed=False).mean().reset_index()

    plt.figure(figsize=(7.5, 5))
    plt.plot(range(1, len(decile_summary) + 1), decile_summary["actual"], "o-", label="Actual Mean LGD", linewidth=2)
    plt.plot(range(1, len(decile_summary) + 1), decile_summary["pred"], "s--", label="Predicted Mean LGD", linewidth=2)
    plt.title("Two-Stage LGD Model Calibration by Risk Decile (OOT Test Set)")
    plt.xlabel("Predicted LGD Risk Decile (1 = Lowest Loss, 10 = Highest Loss)")
    plt.ylabel("Mean LGD")
    plt.ylim(0.80, 1.00)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "lgd_calibration.png", dpi=150)
    plt.close()
    print("Saved reports/lgd_calibration.png!")

    # Persist fitted bundle
    joblib.dump(
        {"stage1_clf": stage1_clf, "stage2_reg": stage2_reg, "features": ALL_FEATURES},
        MODELS_DIR / "lgd_hurdle_bundle.joblib",
    )

    # 7. Score active portfolio with predicted LGD and save to DuckDB
    p_zero_active = stage1_clf.predict_proba(active_df[ALL_FEATURES])[:, 1]
    cond_lgd_active = np.clip(stage2_reg.predict(active_df[ALL_FEATURES]), 0.0, 1.0)
    active_df["pred_lgd"] = np.clip(p_zero_active * 1.0 + (1.0 - p_zero_active) * cond_lgd_active, 0.05, 1.0)

    with duckdb.connect(DB_PATH.as_posix()) as con:
        con.register("scored_active_view", active_df)
        con.execute("CREATE OR REPLACE TABLE active_scored_lgd AS SELECT * FROM scored_active_view")
        print(f"Scored {len(active_df):,} active loans and saved to DuckDB table 'active_scored_lgd'.")


if __name__ == "__main__":
    train_and_score_lgd()