"""
Step 1: Data Ingestion & Portfolio Filtering (DuckDB).
Reads raw Lending Club loan data out-of-core via DuckDB, isolates mature
defaulted loans for LGD modeling, calibrates empirical default rates by sub_grade
on the training window, and samples an active portfolio across IFRS 9 stages.
"""

from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "lgd_ifrs9.db"
RAW_CSV = PROJECT_ROOT / "data" / "lending_club.csv"


def ingest_data() -> None:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"Missing raw dataset at {RAW_CSV}")

    with duckdb.connect(DB_PATH.as_posix()) as con:
        # 1. Ingest mature defaulted loans (issued <= 2017 to avoid right-censored recoveries)
        con.execute(f"""
            CREATE OR REPLACE TABLE defaulted_loans AS
            SELECT
                CAST(RIGHT(issue_d, 4) AS INTEGER) AS issue_year,
                loan_amnt,
                funded_amnt,
                term,
                int_rate,
                installment,
                grade,
                sub_grade,
                emp_length,
                home_ownership,
                annual_inc,
                verification_status,
                purpose,
                dti,
                delinq_2yrs,
                fico_range_low,
                fico_range_high,
                open_acc,
                pub_rec,
                revol_bal,
                revol_util,
                total_acc,
                total_rec_prncp,
                recoveries,
                collection_recovery_fee
            FROM read_csv_auto('{RAW_CSV.as_posix()}', ignore_errors=true)
            WHERE loan_status = 'Charged Off'
              AND funded_amnt > 0
              AND issue_d IS NOT NULL
              AND CAST(RIGHT(issue_d, 4) AS INTEGER) <= 2017
        """)

        # 2. Empirically calibrate historical default rates by sub_grade on training period (<= 2015)
        con.execute(f"""
            CREATE OR REPLACE TABLE empirical_pd_lookup AS
            SELECT
                sub_grade,
                grade,
                COUNT(*) AS resolved_loans,
                AVG(CASE WHEN loan_status = 'Charged Off' THEN 1.0 ELSE 0.0 END) AS cum_default_rate,
                AVG(CAST(REGEXP_EXTRACT(term, '([0-9]+)', 1) AS DOUBLE) / 12.0) AS avg_term_years
            FROM read_csv_auto('{RAW_CSV.as_posix()}', ignore_errors=true)
            WHERE loan_status IN ('Fully Paid', 'Charged Off')
              AND sub_grade IS NOT NULL
              AND issue_d IS NOT NULL
              AND CAST(RIGHT(issue_d, 4) AS INTEGER) <= 2015
            GROUP BY sub_grade, grade
            ORDER BY sub_grade
        """)

        # 3. Sample 25,000 active/delinquent loans to represent a live bank portfolio under IFRS 9
        con.execute(f"""
            CREATE OR REPLACE TABLE active_portfolio AS
            SELECT
                loan_status,
                loan_amnt,
                funded_amnt,
                out_prncp AS ead,
                term,
                int_rate,
                installment,
                grade,
                sub_grade,
                emp_length,
                home_ownership,
                annual_inc,
                purpose,
                dti,
                delinq_2yrs,
                fico_range_low,
                fico_range_high,
                open_acc,
                pub_rec,
                revol_util,
                total_acc
            FROM read_csv_auto('{RAW_CSV.as_posix()}', ignore_errors=true)
            WHERE loan_status IN ('Current', 'In Grace Period', 'Late (16-30 days)', 'Late (31-120 days)', 'Default')
              AND out_prncp > 0
            USING SAMPLE 25000 ROWS (reservoir, 42)
        """)

        n_default = con.execute("SELECT COUNT(*) FROM defaulted_loans").fetchone()[0]
        n_active = con.execute("SELECT COUNT(*) FROM active_portfolio").fetchone()[0]
        n_grades = con.execute("SELECT COUNT(*) FROM empirical_pd_lookup").fetchone()[0]

        print(f"Loaded defaulted_loans (mature LGD base, <=2017): {n_default:,} rows")
        print(f"Calibrated empirical PD lookup across:           {n_grades} sub-grades")
        print(f"Loaded active_portfolio (IFRS 9 ECL base):       {n_active:,} rows")


if __name__ == "__main__":
    ingest_data()