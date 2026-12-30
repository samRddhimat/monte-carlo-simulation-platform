
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, lognorm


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

OUTPUT_DIR = PROCESSED_DIR / "distribution_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load simulation data
# --------------------------------------------------

def load_losses(file_path):

    df = pd.read_csv(file_path)

    if "portfolio_loss" not in df.columns:
        raise ValueError("portfolio_loss column missing")

    losses = df["portfolio_loss"].to_numpy(dtype=float)

    if len(losses) < 2 or not np.all(np.isfinite(losses)):
        raise ValueError("Invalid simulation loss data")

    if np.any(losses < 0):
        raise ValueError("Portfolio losses cannot be negative")

    return losses


# --------------------------------------------------
# Fit normal and lognormal distributions
# --------------------------------------------------

def fit_distributions(losses):

    normal_params = norm.fit(losses)

    # Lognormal distribution requires strictly positive values.
    positive_losses = losses[losses > 0]

    lognormal_params = lognorm.fit(
        positive_losses,
        floc=0
    )

    return normal_params, lognormal_params


# --------------------------------------------------
# Plot empirical distribution and fitted curves
# --------------------------------------------------

def plot_distributions(losses, model_name):

    normal_params, lognormal_params = fit_distributions(losses)

    x = np.linspace(
        max(0, np.min(losses)),
        np.max(losses),
        1000
    )

    plt.figure(figsize=(12, 6))

    plt.hist(
        losses,
        bins=60,
        density=True,
        alpha=0.5,
        label="Empirical distribution"
    )

    plt.plot(
        x,
        norm.pdf(x, *normal_params),
        label="Fitted normal distribution",
        linewidth=2
    )

    plt.plot(
        x,
        lognorm.pdf(x, *lognormal_params),
        label="Fitted lognormal distribution",
        linewidth=2
    )

    plt.title(f"{model_name} - Probability Distribution")

    plt.xlabel("Portfolio loss ($)")
    plt.ylabel("Probability density")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    output_file = (
        OUTPUT_DIR / f"{model_name.lower()}_distribution.png"
    )

    plt.savefig(output_file, dpi=150)

    plt.show()

    print(f"Chart saved: {output_file}")


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    independent_losses = load_losses(INDEPENDENT_FILE)

    correlated_losses = load_losses(CORRELATED_FILE)

    plot_distributions(
        independent_losses,
        "Independent"
    )

    plot_distributions(
        correlated_losses,
        "Correlated"
    )


if __name__ == "__main__":
    main()
