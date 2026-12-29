import numpy as np


def estimate_pi(n_samples, seed=42):

    if n_samples <= 0:
        raise ValueError("Number of samples must be positive")

    rng = np.random.default_rng(seed)

    # Generate random coordinates
    x = rng.uniform(-1, 1, n_samples)
    y = rng.uniform(-1, 1, n_samples)

    # Identify points inside the circle
    inside_circle = (x**2 + y**2) <= 1

    # Count points inside
    count = np.count_nonzero(inside_circle)

    # Estimate Pi
    pi_estimate = 4 * count / n_samples

    return pi_estimate


if __name__ == "__main__":

    samples = 1_000_000

    result = estimate_pi(samples)

    print("Samples:", samples)
    print("Estimated Pi:", result)
    print("Actual Pi:", np.pi)
    print("Absolute error:", abs(np.pi - result))