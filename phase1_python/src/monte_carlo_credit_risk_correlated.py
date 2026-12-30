import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import norm


def run_correlated_credit_risk_simulation(
    loans_df,
    n_simulations=10_000,
    batch_size=500,
    seed=42,
    asset_correlation=0.20
):
    """
    Monte Carlo credit-risk simulation using a
    Gaussian One-Factor Model.
    """

    # ---------------------------------------------
    # 1. Validate parameters
    # ---------------------------------------------

    if n_simulations <= 0:
        raise ValueError("n_simulations must be positive")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if not 0 <= asset_correlation < 1:
        raise ValueError(
            "asset_correlation must be between 0 inclusive and 1 exclusive"
        )

    if loans_df.empty:
        raise ValueError("Loan dataset cannot be empty")

    required_columns = [
        "outstanding_balance",
        "default_probability",
        "lgd"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in loans_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if loans_df[required_columns].isnull().any().any():
        raise ValueError("Required columns contain null values")

    # ---------------------------------------------
    # 2. Extract loan-level data
    # ---------------------------------------------

    ead = loans_df[
        "outstanding_balance"
    ].to_numpy(dtype=np.float64)

    pd_values = loans_df[
        "default_probability"
    ].to_numpy(dtype=np.float64)

    lgd = loans_df[
        "lgd"
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(ead).all() or (ead <= 0).any():
        raise ValueError("EAD must contain finite positive values")

    if (
        not np.isfinite(pd_values).all()
        or (pd_values < 0).any()
        or (pd_values > 1).any()
    ):
        raise ValueError("PD must be between 0 and 1")

    if (
        not np.isfinite(lgd).all()
        or (lgd < 0).any()
        or (lgd > 1).any()
    ):
        raise ValueError("LGD must be between 0 and 1")

    n_loans = len(loans_df)

    # ---------------------------------------------
    # 3. Calculate theoretical expected loss
    # ---------------------------------------------

    theoretical_expected_loss = np.sum(
        ead * pd_values * lgd
    )

    # ---------------------------------------------
    # 4. Prepare Gaussian One-Factor Model
    # ---------------------------------------------

    rng = np.random.default_rng(seed)

    # Convert PD into standard normal thresholds.
    default_thresholds = norm.ppf(pd_values)

    portfolio_losses = np.empty(
        n_simulations,
        dtype=np.float64
    )

    # IMPORTANT:
    # Initialize once, before the simulation loop.
    default_counts = np.zeros(
        n_loans,
        dtype=np.int64
    )

    sqrt_rho = np.sqrt(asset_correlation)

    sqrt_one_minus_rho = np.sqrt(
        1 - asset_correlation
    )

    # ---------------------------------------------
    # 5. Run correlated Monte Carlo simulation
    # ---------------------------------------------

    for start in range(0, n_simulations, batch_size):

        end = min(
            start + batch_size,
            n_simulations
        )

        current_batch_size = end - start

        # Common economic factor.
        systematic_factor = rng.standard_normal(
            (current_batch_size, 1)
        )

        # Borrower-specific risk factors.
        idiosyncratic_factors = rng.standard_normal(
            (current_batch_size, n_loans)
        )

        # Combine systematic and individual factors.
        latent_asset_variables = (
            sqrt_rho * systematic_factor
            + sqrt_one_minus_rho * idiosyncratic_factors
        )

        # Determine defaults.
        defaults = (
            latent_asset_variables < default_thresholds
        )

        # Accumulate defaults across all batches.
        default_counts += defaults.sum(axis=0)

        # Calculate individual loan losses.
        simulated_losses = (
            defaults * ead * lgd
        )

        # Aggregate loan losses into portfolio losses.
        portfolio_losses[start:end] = (
            simulated_losses.sum(axis=1)
        )

    # ---------------------------------------------
    # 6. Validate marginal default probabilities
    # ---------------------------------------------

    empirical_pd = default_counts / n_simulations

    pd_validation = pd.DataFrame({
        "original_pd": pd_values,
        "empirical_pd": empirical_pd
    })

    print("\nMARGINAL PD VALIDATION")
    print("-" * 50)

    print(
        pd_validation.head(10).to_string(index=False)
    )

    average_pd_difference = np.mean(
        np.abs(empirical_pd - pd_values)
    )

    print(
        "\nAverage absolute PD difference:",
        f"{average_pd_difference:.6f}"
    )

    # ---------------------------------------------
    # 7. Calculate portfolio risk metrics
    # ---------------------------------------------

    # Value at Risk (VaR)
    var_95 = np.percentile(portfolio_losses, 95)
    var_99 = np.percentile(portfolio_losses, 99)

    # Expected Shortfall (ES)
    es_95 = portfolio_losses[
        portfolio_losses >= var_95
    ].mean()

    es_99 = portfolio_losses[
        portfolio_losses >= var_99
    ].mean()

    results = {
        "n_simulations": n_simulations,
        "n_loans": n_loans,
        "batch_size": batch_size,
        "asset_correlation": asset_correlation,
        "theoretical_expected_loss": theoretical_expected_loss,
        "mean_simulated_loss": portfolio_losses.mean(),
        "std_simulated_loss": portfolio_losses.std(ddof=1),
        "minimum_loss": portfolio_losses.min(),
        "maximum_loss": portfolio_losses.max(),
        "var_95": var_95,
        "var_99": var_99,
        "es_95": es_95,
        "es_99": es_99,
        "probability_loss_above_20m": np.mean(
            portfolio_losses > 20_000_000
        )
    }

    return portfolio_losses, results


# ---------------------------------------------
# 8. Main execution
# ---------------------------------------------

if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    INPUT_FILE = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "loans.csv"
    )

    OUTPUT_FILE = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "correlated_credit_risk_results.csv"
    )

    loans_df = pd.read_csv(INPUT_FILE)

    portfolio_losses, results = (
        run_correlated_credit_risk_simulation(
            loans_df,
            n_simulations=10_000,
            batch_size=500,
            seed=42,
            asset_correlation=0.20
        )
    )

    print("\nCORRELATED MONTE CARLO CREDIT RISK RESULTS")
    print("-" * 50)

    for metric, value in results.items():

        if isinstance(value, (int, np.integer)):
            print(f"{metric}: {value:,}")

        elif isinstance(value, (float, np.floating)):
            print(f"{metric}: {value:,.4f}")

        else:
            print(f"{metric}: {value}")

    # ---------------------------------------------
    # 9. Save simulation output
    # ---------------------------------------------

    results_df = pd.DataFrame({
        "simulation_id": np.arange(
            1, len(portfolio_losses) + 1
        ),
        "portfolio_loss": portfolio_losses
    })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(f"\nResults saved to: {OUTPUT_FILE}")
