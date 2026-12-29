import random


def estimate_pi(n_samples):

    inside_circle = 0

    for _ in range(n_samples):

        # Generate random coordinates
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)

        # Check whether the point falls inside the circle
        if x**2 + y**2 <= 1:
            inside_circle += 1

    # Estimate Pi
    pi_estimate = 4 * inside_circle / n_samples

    # print(f"{pi_estimate}, {inside_circle}",end=",")

    return pi_estimate


if __name__ == "__main__":

    # samples = 100_000
    sample_sizes = [
        100,
        1000,
        10000,
        100000,
        1000000
    ]


    for samples in sample_sizes:

        result = estimate_pi(samples)

        print(
            f"Samples: {samples:>10,} | "
            f"Estimated Pi: {result:.8f}"
        )
