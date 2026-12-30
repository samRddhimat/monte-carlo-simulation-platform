import numpy as np
import pandas as pd

from pathlib import Path


def run_credit_risk_simulation(
    loans_df,
    n_simulations=50_000,
    batch_size=500,
    seed=42
):
    """
    Run Monte Carlo credit risk simulation.

    Each simulation represents one possible
    12-month credit portfolio outcome.
    """

    # Validate input
    if n_simulations <= 0:
        raise ValueError("n_simulations must be positive")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    required_columns = [
        "outstanding_balance",
        "default_probability",
        "lgd"
    ]

    if loans_df.empty:
        raise ValueError("Loan dataset cannot be empty")

    if not set(required_columns).issubset(loans_df.columns):
        raise ValueError("Required loan columns are missing")

    if loans_df[required_columns].isnull().any().any():
        raise ValueError("Loan data contains missing values")

    ead = loans_df["outstanding_balance"].to_numpy(
        dtype=np.float64
    )

    pd_values = loans_df["default_probability"].to_numpy(
        dtype=np.float64
    )

    lgd = loans_df["lgd"].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(ead).all() or (ead <= 0).any():
        raise ValueError("EAD must contain finite positive values")

    if not np.isfinite(pd_values).all() or (
        (pd_values < 0) | (pd_values > 1)
    ).any():
        raise ValueError("PD must be between 0 and 1")

    if not np.isfinite(lgd).all() or (
        (lgd < 0) | (lgd > 1)
    ).any():
        raise ValueError("LGD must be between 0 and 1")

    rng = np.random.default_rng(seed)

    n_loans = len(loans_df)

    # Theoretical expected portfolio loss
    theoretical_expected_loss = np.sum(
        ead * pd_values * lgd
    )

    # Store one aggregated loss per simulation
    portfolio_losses = np.empty(
        n_simulations,
        dtype=np.float64
    )

    # Process simulations in batches
    for start in range(0, n_simulations, batch_size):

        end = min(
            start + batch_size,
            n_simulations
        )

        current_batch_size = end - start

        # Generate random numbers
        random_values = rng.random(
            (current_batch_size, n_loans)
        )

        # Determine default events
        defaults = random_values < pd_values

        # Calculate individual loan losses
        simulated_losses = (
            defaults * ead * lgd
        )

        # Aggregate portfolio loss per scenario
        portfolio_losses[start:end] = (
            simulated_losses.sum(axis=1)
        )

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

    # Statistical analysis
    results = {
        "n_simulations": n_simulations,
        "n_loans": n_loans,
        "batch_size": batch_size,
        "theoretical_expected_loss":
            theoretical_expected_loss,
        "mean_simulated_loss":
            portfolio_losses.mean(),
        "std_simulated_loss":
            portfolio_losses.std(ddof=1),
        "minimum_loss":
            portfolio_losses.min(),
        "maximum_loss":
            portfolio_losses.max(),
        "var_95": var_95,
        "var_99": var_99,
        "es_95": es_95,
        "es_99": es_99,
        "probability_loss_above_20m":
            np.mean(portfolio_losses > 20_000_000)
    }

    return portfolio_losses, results


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    input_path = (
        project_root / "data" / "raw" / "loans.csv"
    )

    output_path = (
        project_root / "data" / "processed"
        / "credit_risk_simulation_results.csv"
    )

    # Load input dataset
    loans_df = pd.read_csv(input_path)

    # Run simulation
    portfolio_losses, results = (
        run_credit_risk_simulation(
            loans_df,
            n_simulations=10_000,
            batch_size=500,
            seed=42
        )
    )

    # Display results
    print("\nMONTE CARLO CREDIT RISK RESULTS")
    print("-" * 45)

    for metric, value in results.items():
        if isinstance(value, (int, np.integer)):
             print(f"{metric}: {value:,}")

        elif isinstance(value, (float, np.floating)):
            print(f"{metric}: {value:,.4f}")

        else:
            print(f"{metric}: {value}")

    # Persist simulation outcomes
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame({
        "simulation_id": np.arange(
            1, len(portfolio_losses) + 1
        ),
        "portfolio_loss": portfolio_losses
    }).to_csv(output_path, index=False)

    print("\nResults saved to:", output_path)
