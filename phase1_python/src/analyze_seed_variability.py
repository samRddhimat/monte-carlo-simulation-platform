
import numpy as np
import pandas as pd

from pathlib import Path

from monte_carlo_credit_risk import run_credit_risk_simulation


# --------------------------------------------------
# 1. Load the loan dataset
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

simulation_count = 10_000
batch_size = 500

seeds = [42, 100, 2026, 5000, 9999]


# --------------------------------------------------
# 3. Run simulations using different seeds
# --------------------------------------------------

simulation_results = []

print("\nMONTE CARLO SEED VARIABILITY ANALYSIS")
print("=" * 65)

for seed in seeds:

    portfolio_losses, results = run_credit_risk_simulation(
        loans_df,
        n_simulations=simulation_count,
        batch_size=batch_size,
        seed=seed
    )

    # ----------------------------------------------
    # 4. Calculate standard error
    # ----------------------------------------------

    standard_error = (
        results["std_simulated_loss"]
        / np.sqrt(results["n_simulations"])
    )

    # ----------------------------------------------
    # 5. Calculate approximate 95% confidence interval
    # ----------------------------------------------

    mean_loss = results["mean_simulated_loss"]

    ci_lower = mean_loss - (1.96 * standard_error)
    ci_upper = mean_loss + (1.96 * standard_error)

    theoretical_loss = results["theoretical_expected_loss"]

    # ----------------------------------------------
    # 6. Check whether theoretical loss is inside CI
    # ----------------------------------------------

    theoretical_inside_ci = (
        ci_lower <= theoretical_loss <= ci_upper
    )

    # ----------------------------------------------
    # 7. Store results
    # ----------------------------------------------

    simulation_results.append({
        "seed": seed,
        "n_simulations": results["n_simulations"],
        "theoretical_expected_loss": theoretical_loss,
        "mean_simulated_loss": mean_loss,
        "standard_deviation": results["std_simulated_loss"],
        "standard_error": standard_error,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "theoretical_inside_ci": theoretical_inside_ci
    })


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

results_df = pd.DataFrame(simulation_results)

for _, row in results_df.iterrows():

    print(f"\nSeed: {row['seed']}")

    print(
        f"Theoretical Expected Loss: "
        f"${row['theoretical_expected_loss']:,.2f}"
    )

    print(
        f"Simulated Mean:             "
        f"${row['mean_simulated_loss']:,.2f}"
    )

    print(
        f"Standard Deviation:         "
        f"${row['standard_deviation']:,.2f}"
    )

    print(
        f"Standard Error:             "
        f"${row['standard_error']:,.2f}"
    )

    print(
        f"95% Confidence Interval:    "
        f"${row['ci_lower']:,.2f} - ${row['ci_upper']:,.2f}"
    )

    print(
        f"Theoretical Loss Inside CI: "
        f"{row['theoretical_inside_ci']}"
    )


# --------------------------------------------------
# 9. Summary
# --------------------------------------------------

print("\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)

print(
    f"Number of independent runs: {len(seeds)}"
)

print(
    f"Simulation count per run:   {simulation_count:,}"
)

print(
    f"Theoretical Expected Loss:  "
    f"${results_df['theoretical_expected_loss'].iloc[0]:,.2f}"
)

print(
    f"Average Simulated Mean:     "
    f"${results_df['mean_simulated_loss'].mean():,.2f}"
)

print(
    f"Minimum Simulated Mean:     "
    f"${results_df['mean_simulated_loss'].min():,.2f}"
)

print(
    f"Maximum Simulated Mean:     "
    f"${results_df['mean_simulated_loss'].max():,.2f}"
)

print(
    f"Confidence intervals containing theoretical loss: "
    f"{results_df['theoretical_inside_ci'].sum()} / {len(seeds)}"
)


# --------------------------------------------------
# 10. Save results
# --------------------------------------------------

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "seed_variability_results.csv"
)

results_df.to_csv(OUTPUT_FILE, index=False)

print(f"\nResults saved to: {OUTPUT_FILE}")
