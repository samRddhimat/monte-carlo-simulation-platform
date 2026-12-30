
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add source directory to Python's module search path
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from monte_carlo_credit_risk_correlated import (
    run_correlated_credit_risk_simulation,
)


@pytest.fixture
def sample_loans():
    return pd.DataFrame({
        "outstanding_balance": [
            100_000,
            200_000,
            150_000,
            300_000,
        ],
        "default_probability": [
            0.01,
            0.02,
            0.05,
            0.10,
        ],
        "lgd": [
            0.40,
            0.50,
            0.60,
            0.70,
        ],
    })


def test_simulation_returns_expected_number_of_results(sample_loans):
    losses, results = run_correlated_credit_risk_simulation(
        sample_loans,
        n_simulations=5000,
        batch_size=100,
        seed=42,
        asset_correlation=0.20,
    )

    assert len(losses) == 5000
    assert results["n_simulations"] == 5000
    assert results["n_loans"] == 4


def test_same_seed_produces_same_results(sample_loans):
    losses_1, _ = run_correlated_credit_risk_simulation(
        sample_loans,
        n_simulations=1000,
        batch_size=100,
        seed=42,
        asset_correlation=0.20,
    )

    losses_2, _ = run_correlated_credit_risk_simulation(
        sample_loans,
        n_simulations=1000,
        batch_size=100,
        seed=42,
        asset_correlation=0.20,
    )

    np.testing.assert_array_equal(losses_1, losses_2)


def test_theoretical_expected_loss(sample_loans):
    _, results = run_correlated_credit_risk_simulation(
        sample_loans,
        n_simulations=5000,
        batch_size=100,
        seed=42,
        asset_correlation=0.20,
    )

    expected_loss = (
        sample_loans["outstanding_balance"]
        * sample_loans["default_probability"]
        * sample_loans["lgd"]
    ).sum()

    assert results["theoretical_expected_loss"] == pytest.approx(
        expected_loss
    )


def test_var_and_expected_shortfall_ordering(sample_loans):
    _, results = run_correlated_credit_risk_simulation(
        sample_loans,
        n_simulations=5000,
        batch_size=100,
        seed=42,
        asset_correlation=0.20,
    )

    assert results["var_95"] <= results["es_95"]
    assert results["var_99"] <= results["es_99"]
    assert results["var_95"] <= results["var_99"]
    assert results["es_95"] <= results["es_99"]


@pytest.mark.parametrize(
    "invalid_correlation",
    [-0.1, 1.0, 1.5]
)
def test_invalid_asset_correlation(sample_loans, invalid_correlation):
    with pytest.raises(ValueError):
        run_correlated_credit_risk_simulation(
            sample_loans,
            n_simulations=1000,
            batch_size=100,
            seed=42,
            asset_correlation=invalid_correlation,
        )


def test_invalid_simulation_count(sample_loans):
    with pytest.raises(ValueError):
        run_correlated_credit_risk_simulation(
            sample_loans,
            n_simulations=0,
            batch_size=100,
            seed=42,
            asset_correlation=0.20,
        )


def test_invalid_batch_size(sample_loans):
    with pytest.raises(ValueError):
        run_correlated_credit_risk_simulation(
            sample_loans,
            n_simulations=1000,
            batch_size=0,
            seed=42,
            asset_correlation=0.20,
        )
