"""
scoring.py
----------
Shared feature engineering and rule-based reference scoring used by both
train_model.py and app.py.
"""

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "savings_rate",
    "debt_to_income",
    "debt_repayment_burden",
    "expense_to_income",
    "emergency_fund_months",
    "discretionary_ratio",
    "income_stability",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    annual_income = (df["income"] * 12).clip(lower=1)
    monthly_income = df["income"].clip(lower=1)

    out["savings_rate"] = (df["savings_balance"] / annual_income).clip(0, 3)
    out["debt_to_income"] = (df["total_debt"] / annual_income).clip(0, 10)
    out["debt_repayment_burden"] = (df["monthly_debt_repayment"] / monthly_income).clip(0, 1.5)

    total_expenses = df["essential_expenses"] + df["discretionary_expenses"]
    out["expense_to_income"] = (total_expenses / monthly_income).clip(0, 2)

    # Prevent essential_expenses = 0 from artificially inflating emergency_fund_months to 24
    essential_floor = np.maximum(df["essential_expenses"], monthly_income * 0.15)
    out["emergency_fund_months"] = (df["emergency_fund"] / essential_floor).clip(0, 24)

    out["discretionary_ratio"] = np.where(
        total_expenses > 0,
        (df["discretionary_expenses"] / total_expenses.clip(lower=1)).clip(0, 1),
        0.0,
    )
    out["income_stability"] = (df["income_sources"] >= 2).astype(int)

    out["dependents"] = df["dependents"]
    out["age"] = df["age"]

    return out


def compute_wellness_score(feat: pd.DataFrame, rng: np.random.Generator | None = None) -> np.ndarray:
    """Deterministic rule score by default; pass a numpy Generator to add training noise."""
    score = np.zeros(len(feat))

    score += np.clip(feat["savings_rate"] / 0.30, 0, 1) * 25
    score += (1 - np.clip(feat["debt_to_income"] / 2.0, 0, 1)) * 20
    score += (1 - np.clip(feat["debt_repayment_burden"] / 0.5, 0, 1)) * 20
    score += (1 - np.clip((feat["expense_to_income"] - 0.3) / 0.9, 0, 1)) * 15
    score += np.clip(feat["emergency_fund_months"] / 6.0, 0, 1) * 12
    score += (1 - np.clip((feat["discretionary_ratio"] - 0.2) / 0.5, 0, 1)) * 3
    score += feat["income_stability"] * 5

    if rng is not None:
        score = score + rng.normal(0, 2.5, len(feat))

    return np.clip(score, 0, 100)