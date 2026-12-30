
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis, jarque_bera


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INDEPENDENT_FILE = (
    PROCESSED_DIR / "credit_risk_simulation_results.csv"
)

CORRELATED_FILE = (
    PROCESSED_DIR / "correlated_credit_risk_results.csv"
)


# --------------------------------------------------
# Calculate descriptive statistics
# --------------------------------------------------

def calculate_descriptive_statistics(losses):

    losses = np.asarray(losses, dtype=float)

    if len(losses) < 2:
        raise ValueError("At least two observations are required.")

    if not np.all(np.isfinite(losses)):
        raise ValueError("Loss data contains invalid values.")

    jb_result = jarque_bera(losses)

    statistics = {
        "observations": len(losses),
        "mean": np.mean(losses),
        "median": np.median(losses),
        "variance": np.var(losses, ddof=1),
        "std_deviation": np.std(losses, ddof=1),
        "minimum": np.min(losses),
        "maximum": np.max(losses),
        "skewness": skew(losses, bias=False),
        "excess_kurtosis": kurtosis(
            losses,
            fisher=True,
            bias=False
        ),
        "p01": np.percentile(losses, 1),
        "p05": np.percentile(losses, 5),
        "p25": np.percentile(losses, 25),
        "p50": np.percentile(losses, 50),
        "p75": np.percentile(losses, 75),
        "p95": np.percentile(losses, 95),
        "p99": np.percentile(losses, 99),
        "p99_9": np.percentile(losses, 99.9),
        "jarque_bera_statistic": jb_result.statistic,
        "jarque_bera_p_value": jb_result.pvalue
    }

    return statistics


# --------------------------------------------------
# Load simulation results
# --------------------------------------------------

def load_losses(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Simulation result not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if "portfolio_loss" not in df.columns:
        raise ValueError(
            f"'portfolio_loss' column missing in {file_path.name}"
        )

    return df["portfolio_loss"].to_numpy()


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    independent_losses = load_losses(INDEPENDENT_FILE)

    correlated_losses = load_losses(CORRELATED_FILE)

    independent_stats = calculate_descriptive_statistics(
        independent_losses
    )

    correlated_stats = calculate_descriptive_statistics(
        correlated_losses
    )

    results = pd.DataFrame({
        "Independent": independent_stats,
        "Correlated": correlated_stats
    })

    print("\nDESCRIPTIVE STATISTICS - PORTFOLIO LOSSES")
    print("=" * 75)

    print(
        results.to_string(
            float_format=lambda x: f"{x:,.4f}"
        )
    )

    output_file = (
        PROCESSED_DIR / "descriptive_statistics.csv"
    )

    results.to_csv(output_file)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
