
import numpy as np
import pandas as pd

from pathlib import Path

from monte_carlo_credit_risk_correlated import (
    run_correlated_credit_risk_simulation
)


# --------------------------------------------------
# 1. Load loan dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "loans.csv"
)

loans_df = pd.read_csv(INPUT_FILE)


# --------------------------------------------------
# 2. Simulation configuration
# --------------------------------------------------

correlation_values = [
    0.20
    # 0.00,
    # 0.05,
    # 0.10,
    # 0.20,
    # 0.40,
    # 0.60
]

n_simulations = 50_000 #10_000
batch_size = 500
seed = 42


# --------------------------------------------------
# 3. Run correlation sensitivity experiments
# --------------------------------------------------

all_results = []

print("\nCORRELATION SENSITIVITY ANALYSIS")
print("=" * 65)

for rho in correlation_values:

    print(f"\nRunning asset correlation: {rho:.2f}")

    portfolio_losses, results = (
        run_correlated_credit_risk_simulation(
            loans_df,
            n_simulations=n_simulations,
            batch_size=batch_size,
            seed=seed,
            asset_correlation=rho
        )
    )

    all_results.append({
        "asset_correlation": rho,
        "mean_loss": results["mean_simulated_loss"],
        "std_loss": results["std_simulated_loss"],
        "var_95": results["var_95"],
        "var_99": results["var_99"],
        "probability_loss_above_20m":
            results["probability_loss_above_20m"]
    })


# --------------------------------------------------
# 4. Display comparison
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

print("\nCORRELATION SENSITIVITY RESULTS")
print("-" * 100)

print(
    results_df.to_string(
        index=False,
        formatters={
            "asset_correlation": "{:.2f}".format,
            "mean_loss": "{:,.2f}".format,
            "std_loss": "{:,.2f}".format,
            "var_95": "{:,.2f}".format,
            "var_99": "{:,.2f}".format,
            "probability_loss_above_20m": "{:.4%}".format
        }
    )
)


# --------------------------------------------------
# 5. Save results
# --------------------------------------------------

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "correlation_sensitivity_results.csv"
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"\nResults saved to: {OUTPUT_FILE}")
