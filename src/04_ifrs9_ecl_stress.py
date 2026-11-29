"""
Step 4: IFRS 9 Expected Credit Loss (ECL) Engine & Macro Stress Testing.
Calibrates empirical 12-month PDs by sub_grade from historical Lending Club data,
assigns active portfolio exposures to IFRS 9 Stages using delinquency statuses and
SICR triggers, discounts Lifetime ECL by EIR, and runs macroeconomic stress tests.
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "lgd_ifrs9.db"
REPORTS_DIR = PROJECT_ROOT / "reports"


def run_ifrs9_ecl_stress() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load scored active portfolio and empirical sub_grade default rates
    with duckdb.connect(DB_PATH.as_posix()) as con:
        df = con.execute("SELECT * FROM active_scored_lgd").df()
        pd_lookup = con.execute("""
            SELECT
                sub_grade,
                1.0 - POWER(1.0 - LEAST(cum_default_rate, 0.95), 1.0 / GREATEST(avg_term_years, 1.0)) AS empirical_pd_12m
            FROM empirical_pd_lookup
        """).df()

    df = df.merge(pd_lookup, on="sub_grade", how="left")
    df["pd_12m"] = df["empirical_pd_12m"].fillna(0.08)

    # 2. IFRS 9 Staging Logic (actual delinquency statuses + quantitative SICR triggers)
    # Stage 3 (Impaired / >90 DPD proxy): 'Default' or 'Late (31-120 days)'
    # Stage 2 (SICR triggered): 'Late (16-30 days)', 'In Grace Period', or quantitative deterioration
    stage3_cond = df["loan_status"].isin(["Default", "Late (31-120 days)"])
    stage2_cond = (
        df["loan_status"].isin(["Late (16-30 days)", "In Grace Period"])
        | (df["delinq_2yrs"] >= 1)
        | (df["fico_score"] < 670)
        | (df["dti"] > 32.0)
    )
    df["ifrs9_stage"] = np.select([stage3_cond, stage2_cond], ["Stage 3", "Stage 2"], default="Stage 1")

    # 3. Effective PD & EIR Discounting under IFRS 9:
    #    - Stage 1: 12-month PD discounted by 1 year at EIR
    #    - Stage 2: Cumulative Lifetime PD over remaining maturity, discounted to mid-horizon
    #    - Stage 3: PD = 100% (already impaired)
    remaining_years = np.where(df["term_months"] == 60, 3.0, 1.8)
    pd_lifetime = 1.0 - np.power(1.0 - df["pd_12m"], remaining_years)

    eir = df["int_rate"].fillna(12.0) / 100.0
    discount_factor = np.where(
        df["ifrs9_stage"] == "Stage 3",
        1.0,
        np.where(
            df["ifrs9_stage"] == "Stage 2",
            np.power(1.0 + eir, -(remaining_years / 2.0)),
            np.power(1.0 + eir, -1.0),
        ),
    )

    df["pd_ifrs9"] = np.where(
        df["ifrs9_stage"] == "Stage 3",
        1.0,
        np.where(df["ifrs9_stage"] == "Stage 2", pd_lifetime, df["pd_12m"]),
    )

    # 4. Baseline ECL = PD * LGD * EAD * Discount_Factor
    df["ecl_baseline"] = df["pd_ifrs9"] * df["pred_lgd"] * df["ead"] * discount_factor

    # 5. Macroeconomic Stress Scenarios (PD multipliers & LGD add-ons)
    scenarios = {
        "Baseline": {"pd_mult": 1.00, "lgd_addon": 0.00},
        "Mild Downturn": {"pd_mult": 1.35, "lgd_addon": 0.04},
        "Severe Recession": {"pd_mult": 1.85, "lgd_addon": 0.08},
    }

    scenario_rows = []
    for name, params in scenarios.items():
        stressed_pd = np.minimum(df["pd_ifrs9"] * params["pd_mult"], 1.0)
        stressed_lgd = np.minimum(df["pred_lgd"] + params["lgd_addon"], 1.0)
        ecl_val = (stressed_pd * stressed_lgd * df["ead"] * discount_factor).sum()
        total_ead = df["ead"].sum()
        scenario_rows.append({
            "Scenario": name,
            "Total_EAD_USD": round(total_ead, 2),
            "Total_ECL_USD": round(ecl_val, 2),
            "ECL_Coverage_Pct": round((ecl_val / total_ead) * 100, 2),
            "Uplift_vs_Baseline_Pct": round(((ecl_val / df["ecl_baseline"].sum()) - 1.0) * 100, 2),
        })

    stress_df = pd.DataFrame(scenario_rows)

    # Stage breakdown table (Baseline)
    stage_summary = (
        df.groupby("ifrs9_stage", as_index=False)
        .agg(
            Loans=("loan_id", "count"),
            Total_EAD_USD=("ead", "sum"),
            Avg_PD_Pct=("pd_ifrs9", lambda s: s.mean() * 100),
            Avg_LGD_Pct=("pred_lgd", lambda s: s.mean() * 100),
            Baseline_ECL_USD=("ecl_baseline", "sum"),
        )
    )
    stage_summary["ECL_Share_Pct"] = (
        stage_summary["Baseline_ECL_USD"] / stage_summary["Baseline_ECL_USD"].sum() * 100
    )
    for col in ["Total_EAD_USD", "Avg_PD_Pct", "Avg_LGD_Pct", "Baseline_ECL_USD", "ECL_Share_Pct"]:
        stage_summary[col] = stage_summary[col].round(2)

    print("=== IFRS 9 Portfolio Breakdown by Stage (Baseline) ===")
    print(stage_summary.to_string(index=False))

    print("\n=== Macroeconomic Stress Testing Results ===")
    print(stress_df.to_string(index=False))

    # Save tables to reports/
    stage_summary.to_csv(REPORTS_DIR / "ifrs9_stage_summary.csv", index=False)
    stress_df.to_csv(REPORTS_DIR / "macro_stress_results.csv", index=False)

    # 6. Plot IFRS 9 Stage ECL & Stress Test Impact (with clean headroom for labels)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))

    # Left panel: Baseline ECL by Stage
    colors_stage = ["#2ca02c", "#ff7f0e", "#d62728"]
    stage_vals = stage_summary["Baseline_ECL_USD"] / 1e6
    axes[0].bar(stage_summary["ifrs9_stage"], stage_vals,
                color=colors_stage, edgecolor="black", alpha=0.88)
    axes[0].set_title("Baseline IFRS 9 ECL by Stage")
    axes[0].set_ylabel("Expected Credit Loss ($ Millions)")
    axes[0].set_ylim(0, stage_vals.max() * 1.18)
    axes[0].grid(axis="y", alpha=0.3)
    for idx, val in enumerate(stage_vals):
        axes[0].text(idx, val + stage_vals.max() * 0.025, f"${val:.2f}M", ha="center", fontweight="bold")

    # Right panel: Total ECL under Macro Stress Scenarios
    colors_stress = ["#1f77b4", "#ff7f0e", "#d62728"]
    stress_vals = stress_df["Total_ECL_USD"] / 1e6
    axes[1].bar(stress_df["Scenario"], stress_vals,
                color=colors_stress, edgecolor="black", alpha=0.88)
    axes[1].set_title("Macroeconomic Stress Test — Total Portfolio ECL")
    axes[1].set_ylabel("Expected Credit Loss ($ Millions)")
    axes[1].set_ylim(0, stress_vals.max() * 1.22)
    axes[1].grid(axis="y", alpha=0.3)
    for idx, row in stress_df.iterrows():
        val = row["Total_ECL_USD"] / 1e6
        uplift = row["Uplift_vs_Baseline_Pct"]
        label = f"${val:.2f}M" if uplift == 0 else f"${val:.2f}M\n(+{uplift:.1f}%)"
        axes[1].text(idx, val + stress_vals.max() * 0.025, label, ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "ifrs9_ecl_stress.png", dpi=150)
    plt.close()
    print("\nSaved reports/ifrs9_ecl_stress.png and CSV summaries!")


if __name__ == "__main__":
    run_ifrs9_ecl_stress()