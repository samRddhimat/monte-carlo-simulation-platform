import pytest

from phase1_python.src.pi_simulation_numpy import estimate_pi


def test_pi_estimate_is_reasonable():

    result = estimate_pi(1_000_000)

    assert abs(result - 3.141592653589793) < 0.01


def test_same_seed_produces_same_result():

    result1 = estimate_pi(10000, seed=42)
    result2 = estimate_pi(10000, seed=42)

    assert result1 == result2


def test_different_sample_sizes():

    result = estimate_pi(1000)

    assert 2.5 < result < 3.8


def test_invalid_sample_size():

    with pytest.raises(ValueError):
        estimate_pi(0)