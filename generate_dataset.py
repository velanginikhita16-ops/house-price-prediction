"""
Generates a synthetic house-price dataset that mirrors the structure of the
classic Ames/Kaggle "House Prices" dataset, so the rest of the project can
be run end-to-end without needing to download anything.

Swap this out for a real dataset (e.g. the Kaggle House Prices dataset) by
placing your own CSV at data/house_prices.csv with matching column names.
"""

import numpy as np
import pandas as pd
import os

RANDOM_SEED = 42
N_SAMPLES = 1800

OUT_PATH = os.path.join(os.path.dirname(__file__), "data", "house_prices.csv")


def generate_dataset(n_samples=N_SAMPLES, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)

    ms_subclass = rng.choice([20, 30, 40, 50, 60, 70, 80, 90, 120, 160], n_samples)
    ms_zoning = rng.choice(["RL", "RM", "FV", "RH", "C"], n_samples, p=[0.6, 0.2, 0.1, 0.05, 0.05])
    lot_area = rng.normal(10000, 3500, n_samples).clip(1500, 30000).astype(int)
    lot_config = rng.choice(["Inside", "Corner", "CulDSac", "FR2", "FR3"], n_samples,
                             p=[0.7, 0.17, 0.06, 0.05, 0.02])
    bldg_type = rng.choice(["1Fam", "2fmCon", "Duplex", "TwnhsE", "Twnhs"], n_samples,
                            p=[0.8, 0.04, 0.04, 0.08, 0.04])
    overall_cond = rng.integers(1, 10, n_samples)
    year_built = rng.integers(1900, 2023, n_samples)
    year_remod = np.array([
        yb if rng.random() < 0.6 else rng.integers(yb, 2023) for yb in year_built
    ])
    exterior_1st = rng.choice(
        ["VinylSd", "HdBoard", "MetalSd", "Wd Sdng", "Plywood", "CemntBd",
         "BrkFace", "WdShing", "Stucco", "AsbShng"], n_samples)
    bsmt_fin_sf2 = rng.exponential(50, n_samples).clip(0, 1500).astype(int)
    total_bsmt_sf = rng.normal(1050, 400, n_samples).clip(0, 3200).astype(int)

    # Construct a semi-realistic sale price from the underlying features
    # plus noise, so the models have real signal to learn from.
    base = 40000
    price = (
        base
        + lot_area * 4.2
        + (2023 - year_built) * -180
        + (overall_cond) * 3200
        + total_bsmt_sf * 55
        + (year_remod - year_built) * -90
        + rng.normal(0, 18000, n_samples)
    )
    price = price.clip(35000, None).round(0)

    df = pd.DataFrame({
        "Id": np.arange(1, n_samples + 1),
        "MSSubClass": ms_subclass,
        "MSZoning": ms_zoning,
        "LotArea": lot_area,
        "LotConfig": lot_config,
        "BldgType": bldg_type,
        "OverallCond": overall_cond,
        "YearBuilt": year_built,
        "YearRemodAdd": year_remod,
        "Exterior1st": exterior_1st,
        "BsmtFinSF2": bsmt_fin_sf2,
        "TotalBsmtSF": total_bsmt_sf,
        "SalePrice": price,
    })

    # Introduce a small amount of realistic missingness
    for col in ["TotalBsmtSF", "SalePrice", "MSZoning"]:
        mask = rng.random(n_samples) < 0.015
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    dataset = generate_dataset()
    dataset.to_csv(OUT_PATH, index=False)
    print(f"Generated {len(dataset)} rows -> {OUT_PATH}")
    print(dataset.head())
