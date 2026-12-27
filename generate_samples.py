"""Generate deterministic sample CSV datasets into data/."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def make_churn() -> None:
    rng = np.random.default_rng(42)
    n = 300
    tenure = rng.integers(1, 72, n)
    monthly = np.round(rng.normal(75, 22, n).clip(20, 160), 2)
    tickets = rng.poisson(2, n)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.5, 0.3, 0.2])
    logit = -1.1 + 0.03 * (monthly - 75) - 0.04 * tenure + 0.45 * tickets + np.where(contract == "month-to-month", 0.9, -0.5)
    churn = (rng.uniform(0, 1, n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(n)],
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "support_tickets": tickets,
            "contract": contract,
            "churn_status_after_cancel": np.where(churn == 1, "cancelled", "active"),
            "empty_notes": [None] * n,
            "country": ["US"] * n,
            "churn": churn,
        }
    )
    df.loc[rng.choice(n, 20, replace=False), "monthly_charges"] = np.nan
    df = pd.concat([df, df.iloc[:6]], ignore_index=True)
    df.to_csv(DATA_DIR / "churn_with_leak.csv", index=False)


def make_housing() -> None:
    rng = np.random.default_rng(7)
    n = 300
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    sqft = rng.normal(1800, 450, n).clip(600, 4000)
    beds = rng.integers(1, 6, n)
    hood = rng.choice(["downtown", "suburb", "harbor", "hills", "rural"], n, p=[0.28, 0.32, 0.2, 0.18, 0.02])
    trend = np.linspace(0, 60000, n)
    price = 80000 + 180 * sqft + 15000 * beds + np.where(hood == "harbor", 40000, 0) + trend + rng.normal(0, 18000, n)
    df = pd.DataFrame(
        {
            "listing_id": np.arange(5000, 5000 + n),
            "listing_date": dates.strftime("%Y-%m-%d"),
            "sqft_text": [f"{int(v):,}" for v in sqft],
            "bedrooms": beds,
            "neighborhood": hood,
            "sale_price": np.round(price, 2),
        }
    )
    df.loc[rng.choice(n, 15, replace=False), "bedrooms"] = np.nan
    df.to_csv(DATA_DIR / "housing_time_regression.csv", index=False)


def make_multiclass() -> None:
    rng = np.random.default_rng(11)
    n = 300
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    spend = np.abs(x1) * 400 + 100 + rng.normal(0, 20, n)
    tier = np.where(x1 + 0.8 * x2 > 0.6, "gold", np.where(x1 + 0.8 * x2 < -0.6, "bronze", "silver"))
    heavy_missing = np.where(rng.uniform(0, 1, n) < 0.94, np.nan, rng.normal(0, 1, n))
    df = pd.DataFrame(
        {
            "member_id": [f"M{i:04d}" for i in range(n)],
            "engagement_score": np.round(x1, 3),
            "retention_index": np.round(x2, 3),
            "spend_text": [f"${v:,.2f}" if i % 6 != 0 else None for i, v in enumerate(spend)],
            "region": rng.choice(["north", "south", "east", "west"], n),
            "empty_col": [None] * n,
            "heavy_missing_col": heavy_missing,
            "tier": tier,
        }
    )
    df.to_csv(DATA_DIR / "multiclass_messy.csv", index=False)


if __name__ == "__main__":
    make_churn()
    make_housing()
    make_multiclass()
    print("Generated 3 sample datasets in data/")
