# Two-Stage LGD Model & IFRS 9 Expected Credit Loss (ECL) Engine

An end-to-end credit risk modeling and regulatory provisioning pipeline built in **SQL (DuckDB)** and **Python**. Using 259,540 mature historical defaulted loans and an active portfolio of 9,890 exposures (USD 103.02M EAD) from Lending Club, the project implements a banking-standard **Two-Stage (Hurdle) Loss Given Default** model with **Out-of-Time (OOT)** validation, calibrates empirical **sub-grade PD curves**, assigns **IFRS 9 Stages (Stage 1 / 2 / 3)** under delinquency and SICR triggers, and quantifies **EIR-discounted ECL** sensitivity under macroeconomic stress scenarios.

---

## Project Architecture & Pipeline

```text
ifrs9-lgd-ecl-engine/
├── data/                       # Local DuckDB database & raw CSV (ignored in Git)
├── models/                     # Serialized Two-Stage Hurdle LGD pipeline bundle
├── reports/                    # Generated calibration charts & IFRS 9 summary tables
│   ├── lgd_distribution.png
│   ├── lgd_calibration.png
│   ├── ifrs9_ecl_stress.png
│   ├── ifrs9_stage_summary.csv
│   └── macro_stress_results.csv
├── src/
│   ├── 01_ingest.py            # Out-of-core CSV ingestion, mature cohort filter & empirical PD lookup
│   ├── 02_clean_eda.py         # SQL EIR-discounted LGD engineering & bimodal distribution analysis
│   ├── 03_lgd_model.py         # Out-of-Time Two-Stage Hurdle LGD model (Classifier + Severity Regressor)
│   └── 04_ifrs9_ecl_stress.py  # IFRS 9 staging, EIR-discounted ECL calculation & macro stress testing
├── main.py                     # Single-command pipeline orchestrator
├── .gitignore
└── requirements.txt
```

---

## 1. Realized IFRS 9 LGD Engineering & Distribution

To eliminate right-censored recovery bias from recent defaults, the modeling sample is restricted to mature cohorts (`issue_year <= 2017`). In accordance with **IFRS 9**, net post-default recoveries after collection fees are discounted back to the default date using the loan's contractual Effective Interest Rate (**EIR**) over an average $T = 1.5\text{-year}$ workout horizon:

$$\text{LGD}_i = \text{clip}\left(1 - \frac{\max(0, \text{Recoveries}_i - \text{Collection Fee}_i) \cdot (1 + \text{EIR}_i)^{-1.5}}{\text{Funded Amount}_i - \text{Principal Recovered}_i}, \; 0, \; 1\right)$$

- **Mature Default Sample:** 259,540 historical defaults (average EAD = **USD 11,017.71**)
- **Mean Realized Discounted LGD:** **92.46%** (Median: **93.10%**)
- **Zero-Recovery Rate (Nominal LGD = 100%):** **29.71%** of defaulted borrowers generated zero net post-default recovery, creating a bimodal / boundary-inflated distribution characteristic of unsecured consumer credit.
- **Monotonic Risk Gradient:** Realized discounted LGD increases monotonically across credit grades from **91.74% (Grade A)** to **93.33% (Grade G)**.

![Realized LGD Distribution](reports/lgd_distribution.png)

---

## 2. Two-Stage (Hurdle) LGD Model (Out-of-Time Validation)

Because standard OLS regression fails to capture the probability mass at `LGD = 1.0`, a two-stage hurdle architecture with leak-free in-pipeline median imputation (`clone`-isolated transformers) is trained on vintages `<= 2015` (`N = 152,197`) and evaluated strictly **Out-of-Time** on `2016–2017` (`N = 107,343`):

1. **Stage 1 (Zero-Recovery Classifier):** Regularized Logistic Regression estimating $P(\text{Zero Recovery} \mid X)$.
2. **Stage 2 (Conditional Severity Regressor):** Histogram-Based Gradient Boosting Regressor estimating $E[\text{LGD} \mid \text{Partial Recovery}, X]$.
3. **Combined Expected LGD:**

$$\widehat{\text{LGD}}_i = \hat{p}_i \cdot 1.0 + (1 - \hat{p}_i) \cdot \widehat{\text{LGD}}_{i, \text{conditional}}$$

| Out-of-Time Metric (`2016–2017`, N = 107,343) | Value |
| :--- | :---: |
| **Actual Mean LGD (OOT)** | **0.9368** |
| **Predicted Mean LGD (OOT)** | **0.9117** |
| **Combined RMSE** | **0.0830** |
| **Combined MAE** | **0.0586** |
| **Stage 1 Zero-Recovery ROC AUC** | **0.5347** |

![Two-Stage LGD Calibration](reports/lgd_calibration.png)

---

## 3. IFRS 9 Staging & Macroeconomic Stress Testing

Empirical 12-month default rates are calibrated across all **35 credit sub-grades** from resolved historical loans (`<= 2015`) and applied to an active/delinquent portfolio of **9,890 loans** (**USD 103.02M Total EAD**). Exposures are allocated across IFRS 9 stages using observed delinquency statuses (`Default`, `Late 31-120 days` $\rightarrow$ **Stage 3**; `Late 16-30 days`, `In Grace Period` or quantitative deterioration `delinq_2yrs >= 1`, `FICO < 670`, `DTI > 32%` $\rightarrow$ **Stage 2**) and discounted by EIR:

$$\text{ECL}_i = \text{PD}_{i,\text{IFRS 9}} \times \widehat{\text{LGD}}_i \times \text{EAD}_i \times \text{DF}_{i,\text{EIR}}$$

### Baseline IFRS 9 Portfolio Breakdown

| IFRS 9 Stage | Horizon | Loans | Total EAD ($) | Avg PD | Avg LGD | Baseline ECL ($) | Share of Total ECL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1** (Performing) | 12-Month | 6,195 | $65,938,575.98 | 4.59% | 91.25% | $2,471,099.68 | 28.74% |
| **Stage 2** (SICR Triggered) | Lifetime | 3,456 | $34,350,958.69 | 12.77% | 91.08% | $3,632,864.11 | 42.25% |
| **Stage 3** (Impaired) | Lifetime | 239 | $2,729,235.04 | 100.00% | 91.41% | $2,495,424.98 | 29.02% |
| **Total Portfolio** | — | **9,890** | **$103,018,769.71** | — | — | **$8,599,388.76** | **100.00%** |

### Macroeconomic Stress Scenarios

| Scenario | Stress Shock Assumptions | Total ECL ($) | ECL Coverage Ratio | Reserve Uplift vs. Baseline |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline** | Current macroeconomic conditions | $8,599,388.76 | 8.35% | 0.00% |
| **Mild Downturn** | PD × 1.35, LGD +4 pp | $11,203,589.37 | 10.88% | **+30.28%** |
| **Severe Recession** | PD × 1.85, LGD +8 pp | $14,958,789.30 | 14.52% | **+73.95%** |

![IFRS 9 ECL and Macro Stress Test](reports/ifrs9_ecl_stress.png)

---

## How to Run

1. Place the Lending Club dataset (`accepted_2007_to_2018Q4.csv`) inside `data/` as `data/lending_club.csv`.
2. Install dependencies and execute the end-to-end pipeline:
   ```bash
   pip install -r requirements.txt
   python main.py
   ```