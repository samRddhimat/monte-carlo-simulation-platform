
import numpy as np
import pandas as pd

from pathlib import Path


def generate_loan_data(
    n_loans=10_000,
    seed=42
):

    rng = np.random.default_rng(seed)

    # Define risk grades and their probabilities
    risk_grades = ["A", "B", "C", "D", "E"]

    grade_distribution = [
        0.15,  # A
        0.25,  # B
        0.30,  # C
        0.20,  # D
        0.10   # E
    ]

    pd_mapping = {
        "A": 0.002,
        "B": 0.005,
        "C": 0.015,
        "D": 0.040,
        "E": 0.100
    }

    # Generate loan identifiers
    loan_ids = [
        f"L{i:06d}" for i in range(1, n_loans + 1)
    ]

    customer_ids = [
        f"C{i:06d}" for i in range(1, n_loans + 1)
    ]

    # Generate loan amounts
    loan_amounts = rng.uniform(
        10_000, 500_000, n_loans
    )

    # Generate outstanding balances
    outstanding_balances = (
        loan_amounts *
        rng.uniform(0.30, 1.00, n_loans)
    )

    # Assign risk grades
    assigned_grades = rng.choice(
        risk_grades,
        size=n_loans,
        p=grade_distribution
    )

    # Map risk grades to PD
    default_probabilities = np.array([
        pd_mapping[grade]
        for grade in assigned_grades
    ])

    # Generate recovery rates
    recovery_rates = rng.uniform(
        0.30, 0.80, n_loans
    )

    # Calculate LGD
    lgd = 1 - recovery_rates

    # Calculate expected loss
    expected_loss = (
        default_probabilities
        * outstanding_balances
        * lgd
    )

    # Construct dataset
    loans_df = pd.DataFrame({

        "loan_id": loan_ids,
        "customer_id": customer_ids,
        "loan_amount": loan_amounts.round(2),
        "outstanding_balance": outstanding_balances.round(2),
        "risk_grade": assigned_grades,
        "default_probability": default_probabilities,
        "recovery_rate": recovery_rates.round(4),
        "lgd": lgd.round(4),
        "expected_loss": expected_loss.round(2)

    })

    return loans_df


if __name__ == "__main__":

    loans_df = generate_loan_data()

    # Resolve repository root
    project_root = Path(__file__).resolve().parents[2]

    output_path = (
        project_root / "data" / "raw" / "loans.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    loans_df.to_csv(
        output_path,
        index=False
    )

    print("Loan dataset generated successfully")
    print("Total loans:", len(loans_df))
    print("Output:", output_path)

    print("\nDataset preview:")
    print(loans_df.head())

    print("\nRisk grade distribution:")
    print(loans_df["risk_grade"].value_counts())

    print("\nTotal expected credit loss:")
    print(loans_df["expected_loss"].sum())
