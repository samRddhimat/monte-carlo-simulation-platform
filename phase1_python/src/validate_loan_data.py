import pandas as pd

from pathlib import Path


project_root = Path(__file__).resolve().parents[2]

file_path = project_root / "data" / "raw" / "loans.csv"

df = pd.read_csv(file_path)

# Basic validation
assert len(df) == 10_000

assert df["loan_id"].is_unique

assert df["customer_id"].is_unique

assert df["outstanding_balance"].gt(0).all()

assert df["default_probability"].between(0, 1).all()

assert df["lgd"].between(0, 1).all()

assert df["expected_loss"].ge(0).all()

print("All data quality checks passed!")

print("\nDataset information:")
print(df.info())

print("\nStatistical summary:")
print(df.describe())