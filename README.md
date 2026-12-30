# Monte Carlo Simulation Platform

A hands-on project for building, analysing, and scaling Monte Carlo simulations, using credit-risk modelling as the primary use case.

The project starts with Python and NumPy, develops the statistical foundations of simulation, and progressively moves towards distributed processing and lakehouse integration.

> **Project status:** Phase 1 — Python simulation and statistical analysis  
> **Current focus:** Portfolio credit-risk simulation, correlated defaults, Value at Risk (VaR), and Expected Shortfall (ES).

---

## Objectives

- Understand Monte Carlo simulation through practical experiments.
- Generate reproducible synthetic banking and loan data.
- Estimate portfolio credit losses under different default assumptions.
- Compare independent and correlated borrower defaults.
- Measure portfolio risk using statistical metrics, including VaR and ES.
- Study simulation convergence, random-seed variability, and correlation sensitivity.
- Progress from local Python execution to distributed Spark processing.
- Integrate simulation outputs into a lakehouse architecture.

## Project roadmap

| Phase | Area | Planned work | Status |
|---|---|---|---|
| 1 | Python and NumPy | Simulation fundamentals, synthetic loan data, independent and correlated credit-risk models, risk metrics | In progress |
| 2 | Statistical analysis | Deeper statistical analysis, distributions, confidence intervals, convergence and visualisation | Planned |
| 3 | PySpark | Distribute simulations using Spark while keeping local resource usage within the project limit | Planned |
| 4 | Databricks | Reimplement and run selected workflows in Databricks Free Edition | Planned |
| 5 | Lakehouse | Store and query simulation data using MinIO, Apache Iceberg and Trino; optional BI integration | Planned |

## Technology stack

### Current local development
- Python 3.13
- NumPy
- Pandas
- SciPy
- Matplotlib and Seaborn
- pytest
- JupyterLab

### Planned platform components
- Apache Spark / PySpark
- Databricks Free Edition
- MinIO
- Apache Iceberg
- Trino
- Power BI (optional)

---

## Repository structure

```text
monte-carlo-simulation-platform/
│
├── config/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│
├── phase1_python/
│   ├── notebooks/
│   ├── src/
│   └── tests/
│
├── phase2_statistics/
│   ├── notebooks/
│   ├── src/
│   └── tests/
│
├── phase3_pyspark/
│   ├── notebooks/
│   ├── src/
│   └── tests/
│
├── phase4_databricks/
│   ├── notebooks/
│   └── workflows/
│
├── phase5_lakehouse/
│   ├── bronze/
│   ├── silver/
│   ├── gold/
│   └── sql/
│
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

Generated datasets and simulation outputs are stored under `data/`. They are treated as generated artifacts and are excluded from Git where configured in `.gitignore`.

## Getting started

### 1. Clone the repository

```bash
git clone <repository-url>
cd monte-carlo-simulation-platform
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.13 -m venv monte-carlo
.\monte-carlo\Scripts\Activate.ps1
```

Git Bash:

```bash
source monte-carlo/Scripts/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Phase 1 experiments

Run commands from the repository root.

Generate the synthetic loan dataset:

```bash
python phase1_python/src/generate_loan_data.py
```

Validate the dataset:

```bash
python phase1_python/src/validate_loan_data.py
```

Run the independent credit-risk simulation:

```bash
python phase1_python/src/monte_carlo_credit_risk.py
```

Run the correlated credit-risk simulation:

```bash
python phase1_python/src/monte_carlo_credit_risk_correlated.py
```

Run the related analysis scripts:

```bash
python phase1_python/src/analyze_credit_risk.py
python phase1_python/src/analyze_seed_variability.py
python phase1_python/src/analyze_correlation_sensitivity.py
```

Run the complete Phase 1 test suite:

```bash
python -m pytest phase1_python/tests/ -v
```

Run Python syntax checks for the Phase 1 source and test files:

```bash
python -m compileall -q phase1_python/src/ phase1_python/tests/
```

Some experiments depend on the generated `data/raw/loans.csv` file. Generate and validate that dataset before running the credit-risk simulations.

---

## Automated testing

Phase 1 uses `pytest` to check core simulation behaviour and input validation.

### Test files and coverage

| Test file | Coverage | Tests |
|---|---|---:|
| `test_pi_simulation.py` | Pi estimation, reproducibility, sample sizes and invalid input | 4 |
| `test_credit_risk.py` | Independent credit-risk simulation, reproducibility, theoretical expected loss, VaR/ES ordering and invalid parameters | 6 |
| `test_correlated_credit_risk.py` | Correlated simulation, reproducibility, theoretical expected loss, VaR/ES ordering, correlation validation and invalid parameters | 9 |
| **Total** | | **19** |

The test files have each passed when run individually. Run the complete suite from the repository root to verify them together:

```bash
python -m pytest phase1_python/tests/ -v
```

A passing unit-test suite checks the behaviours covered by these tests; it does not, by itself, establish that a statistical model is suitable for real-world risk measurement. Statistical validation and model calibration remain separate activities.

---

## Phase 1: Experiments completed so far

### Experiment 1 — Estimating Pi

Estimate π using random points sampled uniformly inside a square surrounding a unit circle.

The experiment introduces:
- Random sampling
- Geometric estimation
- Reproducible random seeds
- A comparison between standard Python and NumPy implementations

### Experiment 2 — Synthetic banking loan dataset

Generate a reproducible dataset of 10,000 synthetic loans with fields including:
- Loan amount and outstanding balance
- Risk grade
- Probability of default (PD)
- Loss given default (LGD)
- Recovery rate
- Expected loss

The theoretical expected loss for the generated portfolio is approximately **17.60 million** in the dataset's currency units.

### Experiment 3 — Independent credit-risk simulation

Simulate borrower defaults independently using each borrower's probability of default.

For each scenario, calculate individual loan losses and aggregate them into a portfolio loss.

The model uses batches to control memory consumption.

### Experiment 4 — Correlated credit-risk simulation

Introduce common economic risk using a Gaussian One-Factor Model:

\[
X_i = \sqrt{\rho}Z + \sqrt{1-\rho}\epsilon_i
\]

Where:
- \(Z\) is the common systematic risk factor.
- \(\epsilon_i\) is the borrower-specific idiosyncratic factor.
- \(\rho\) is the asset-correlation parameter.

This allows borrowers to default together when the common economic factor is adverse.

### Risk metrics

The credit-risk engines calculate:

| Metric | Meaning |
|---|---|
| Expected loss | Average loss implied by individual PD, EAD and LGD |
| Mean simulated loss | Average portfolio loss across simulation scenarios |
| Standard deviation | Dispersion of simulated portfolio losses |
| VaR 95% / 99% | Loss threshold at the 95th / 99th percentile |
| ES 95% / 99% | Average simulated loss at or beyond the corresponding VaR threshold |
| Probability above threshold | Share of scenarios exceeding a specified loss amount |

The current empirical ES implementation averages simulated losses greater than or equal to the estimated VaR threshold.

---

## Current independent vs correlated model observation

For 10,000 simulations and an asset correlation of 0.20, the current experiment produced:

| Metric | Independent defaults | Correlated defaults |
|---|---:|---:|
| Mean simulated loss | 17.59M | 17.46M |
| Standard deviation | 1.40M | 19.10M |
| VaR 95% | 19.89M | 54.22M |
| ES 95% | 20.52M | 77.74M |
| VaR 99% | 20.89M | 91.48M |
| ES 99% | 21.43M | 115.03M |

These results illustrate an important portfolio-risk principle: correlation can substantially increase loss volatility and extreme-tail risk without materially changing the portfolio's theoretical expected loss.

The values above are experiment outputs, not calibrated forecasts or estimates for a real financial institution.

## Reproducibility and resource considerations

- Simulations use NumPy's `default_rng` with explicit seeds.
- Batch processing limits the size of intermediate simulation arrays.
- Simulation count, batch size and model parameters can be varied for experiments.
- The project is designed to keep local resource usage within a 12 GB working limit, even though the development machine has more physical memory.

## Git workflow

Work is developed phase by phase on dedicated branches. The `main` branch is kept stable while a phase is being developed and validated.

Example:

```bash
git status
git add .
git commit -m "Describe the experiment or change"
git push
```

Merge a phase branch into `main` only after its implementation and tests have been reviewed.

## Disclaimer

This is an educational and engineering project using synthetic data. It is not intended to provide investment advice, regulatory capital calculations, or production credit-risk estimates. Real-world credit-risk models require validated data, calibrated assumptions, governance, independent review and appropriate regulatory treatment.

## Next steps

- Complete and validate the Phase 1 experiments.
- Extend correlation sensitivity analysis to include VaR and ES.
- Review statistical accuracy of tail-risk estimates as simulation counts increase.
- Run the full Phase 1 test suite and review any remaining statistical validation gaps.
- Move to distributed simulation with PySpark in Phase 3 after the statistical foundations are established.
