"""
Step 2: SQL Data Cleaning, IFRS 9 LGD Target Engineering & Exploratory Analysis.
Computes Exposure at Default (EAD), EIR-discounted Net Recoveries under IFRS 9,
and realized Loss Given Default (LGD) in DuckDB, saving distribution diagnostics
to reports/lgd_distribution.png.
"""

from pathlib import Path
import duckdb
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "lgd_ifrs9.db"
REPORTS_DIR = PROJECT_ROOT / "reports"

WORKOUT_HORIZON_YEARS = 1.5  # Average post-default workout & collection timeline


def clean_and_eda() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(DB_PATH.as_posix()) as con:
        # 1. Engineer IFRS 9 EIR-discounted LGD target and clean features in SQL
        con.execute(f"""
            CREATE OR REPLACE TABLE lgd_clean AS
            WITH base AS (
                SELECT
                    issue_year,
                    funded_amnt,
                    total_rec_prncp,
                    GREATEST(funded_amnt - COALESCE(total_rec_prncp, 0), 0) AS ead_at_default,
                    GREATEST(COALESCE(recoveries, 0) - COALESCE(collection_recovery_fee, 0), 0) AS nominal_net_recovery,
                    CAST(REGEXP_EXTRACT(term, '([0-9]+)', 1) AS INTEGER) AS term_months,
                    CAST(int_rate AS DOUBLE) AS int_rate,
                    installment,
                    grade,
                    sub_grade,
                    CASE
                        WHEN emp_length IS NULL THEN -1
                        WHEN emp_length LIKE '<%' THEN 0
                        WHEN emp_length LIKE '10+%' THEN 10
                        ELSE CAST(REGEXP_EXTRACT(emp_length, '([0-9]+)', 1) AS INTEGER)
                    END AS emp_years,
                    CASE
                        WHEN home_ownership IN ('MORTGAGE', 'OWN', 'RENT') THEN home_ownership
                        ELSE 'OTHER'
                    END AS home_ownership,
                    COALESCE(purpose, 'other') AS purpose,
                    annual_inc,
                    dti,
                    COALESCE(delinq_2yrs, 0) AS delinq_2yrs,
                    (fico_range_low + fico_range_high) / 2.0 AS fico_score,
                    open_acc,
                    COALESCE(pub_rec, 0) AS pub_rec,
                    revol_util,
                    total_acc,
                    CASE
                        WHEN annual_inc > 0 THEN (installment * 12.0) / annual_inc
                        ELSE NULL
                    END AS installment_to_inc
                FROM defaulted_loans
                WHERE funded_amnt - COALESCE(total_rec_prncp, 0) > 100
            ),
            discounted AS (
                SELECT
                    *,
                    nominal_net_recovery / POWER(1.0 + (COALESCE(int_rate, 12.0) / 100.0), {WORKOUT_HORIZON_YEARS}) AS pv_net_recovery
                FROM base
            )
            SELECT
                *,
                LEAST(GREATEST(1.0 - (pv_net_recovery / ead_at_default), 0.0), 1.0) AS lgd,
                CASE WHEN nominal_net_recovery = 0 THEN 1 ELSE 0 END AS is_zero_recovery
            FROM discounted
        """)

        # 2. Clean active_portfolio with matching feature schema
        con.execute("""
            CREATE OR REPLACE TABLE active_clean AS
            SELECT
                loan_status,
                funded_amnt,
                ead,
                CAST(REGEXP_EXTRACT(term, '([0-9]+)', 1) AS INTEGER) AS term_months,
                CAST(int_rate AS DOUBLE) AS int_rate,
                installment,
                grade,
                sub_grade,
                CASE
                    WHEN emp_length IS NULL THEN -1
                    WHEN emp_length LIKE '<%' THEN 0
                    WHEN emp_length LIKE '10+%' THEN 10
                    ELSE CAST(REGEXP_EXTRACT(emp_length, '([0-9]+)', 1) AS INTEGER)
                END AS emp_years,
                CASE
                    WHEN home_ownership IN ('MORTGAGE', 'OWN', 'RENT') THEN home_ownership
                    ELSE 'OTHER'
                END AS home_ownership,
                COALESCE(purpose, 'other') AS purpose,
                annual_inc,
                dti,
                COALESCE(delinq_2yrs, 0) AS delinq_2yrs,
                (fico_range_low + fico_range_high) / 2.0 AS fico_score,
                open_acc,
                COALESCE(pub_rec, 0) AS pub_rec,
                revol_util,
                total_acc,
                CASE
                    WHEN annual_inc > 0 THEN (installment * 12.0) / annual_inc
                    ELSE NULL
                END AS installment_to_inc
            FROM active_portfolio
        """)

        summary = con.execute("""
            SELECT
                COUNT(*) AS total_defaults,
                ROUND(AVG(lgd), 4) AS mean_lgd,
                ROUND(MEDIAN(lgd), 4) AS median_lgd,
                ROUND(AVG(is_zero_recovery) * 100, 2) AS zero_recovery_pct,
                ROUND(AVG(ead_at_default), 2) AS avg_ead
            FROM lgd_clean
        """).df()

        by_grade = con.execute("""
            SELECT
                grade,
                COUNT(*) AS loans,
                ROUND(AVG(lgd), 4) AS avg_lgd,
                ROUND(AVG(is_zero_recovery) * 100, 2) AS zero_rec_pct
            FROM lgd_clean
            GROUP BY grade
            ORDER BY grade
        """).df()

        lgd_vals = con.execute("SELECT lgd FROM lgd_clean USING SAMPLE 50000 ROWS").df()["lgd"]

    print("=== IFRS 9 Discounted LGD Portfolio Summary ===")
    print(summary.to_string(index=False))
    print("\n=== Realized LGD by Credit Grade ===")
    print(by_grade.to_string(index=False))

    # 3. Plot bimodal LGD distribution
    plt.figure(figsize=(8, 5))
    plt.hist(lgd_vals, bins=40, color="#1f77b4", edgecolor="black", alpha=0.85)
    plt.axvline(summary["mean_lgd"].iloc[0], color="#d62728", linestyle="--", linewidth=2,
                label=f"Mean LGD = {summary['mean_lgd'].iloc[0]:.2%}")
    plt.title("Realized IFRS 9 Loss Given Default (LGD) Distribution")
    plt.xlabel("Realized Discounted LGD (0 = Full Recovery, 1 = Total Loss)")
    plt.ylabel("Number of Defaulted Loans (Sample)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "lgd_distribution.png", dpi=150)
    plt.close()
    print("\nSaved reports/lgd_distribution.png!")


if __name__ == "__main__":
    clean_and_eda()