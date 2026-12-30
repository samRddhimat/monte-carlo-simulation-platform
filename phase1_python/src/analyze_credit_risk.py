
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


project_root = Path(__file__).resolve().parents[2]

input_path = (
    project_root / "data" / "processed"
    / "credit_risk_simulation_results.csv"
)

df = pd.read_csv(input_path)

losses = df["portfolio_loss"]

# Calculate percentiles
var_95 = losses.quantile(0.95)
var_99 = losses.quantile(0.99)
mean_loss = losses.mean()

# Plot distribution
plt.figure(figsize=(10, 4))

plt.hist(
    losses / 1_000_000,
    bins=60,
    density=True
)

plt.axvline(
    mean_loss / 1_000_000,
    linestyle="-", color="red",
    label="Mean loss"
)

plt.axvline(
    var_95 / 1_000_000,
    linestyle="--", color="green",
    label="VaR 95"
)

plt.axvline(
    var_99 / 1_000_000,
    linestyle="-.",color="blue",
    label="VaR 99"
)

plt.xlabel("Portfolio Loss ($ Millions)")
plt.ylabel("Probability Density")

plt.title("Monte Carlo Credit Risk - Loss Distribution")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()
