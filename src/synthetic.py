"""Clearly-labelled synthetic data with the Give Me Some Credit schema.

The real Kaggle dataset is NOT included in this repo (competition rules),
so the reproducible training path defaults to this generator. Synthetic
metrics prove the pipeline runs end-to-end; they are NOT estimates of
real-world performance. Pass --data data/raw/cs-training.csv to train.py
to run the identical code on the real dataset.
"""
import numpy as np
import pandas as pd

from src.preprocessing import TARGET

FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines", "age",
    "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio", "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans", "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines", "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


def make_synthetic(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(52, 14, n), 18, 95)
    income = np.clip(rng.lognormal(8.6, 0.7, n), 300, 60000)
    util = np.clip(rng.beta(2, 5, n) * 1.6, 0, 2.5)
    debt = np.clip(rng.gamma(2, 0.25, n), 0, 12)
    late30 = rng.poisson(0.25, n)
    late60 = rng.poisson(0.12, n)
    late90 = rng.poisson(0.18, n)
    open_lines = np.clip(rng.poisson(8, n), 0, 40)
    real_estate = np.clip(rng.poisson(1, n), 0, 10)
    dependents = np.clip(rng.poisson(0.8, n), 0, 10)
    # Latent risk: utilization + past-due counts raise risk, age/income lower it.
    logit = (-4.3 + 2.2 * util + 0.7 * late30 + 1.0 * late60 + 1.4 * late90
             + 0.4 * np.log1p(debt) - 0.025 * (age - 50)
             - 0.3 * np.log(income / 5000) + rng.normal(0, 0.35, n))
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({
        "RevolvingUtilizationOfUnsecuredLines": util, "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": late30.astype(float),
        "DebtRatio": debt, "MonthlyIncome": income,
        "NumberOfOpenCreditLinesAndLoans": open_lines.astype(float),
        "NumberOfTimes90DaysLate": late90.astype(float),
        "NumberRealEstateLoansOrLines": real_estate.astype(float),
        "NumberOfTime60-89DaysPastDueNotWorse": late60.astype(float),
        "NumberOfDependents": dependents.astype(float), TARGET: y,
    })
    # Inject realistic missingness + placeholder codes so cleaning is exercised.
    df.loc[rng.random(n) < 0.18, "MonthlyIncome"] = np.nan
    df.loc[rng.random(n) < 0.03, "NumberOfDependents"] = np.nan
    df.loc[rng.random(n) < 0.005, "NumberOfTimes90DaysLate"] = 96
    return df
