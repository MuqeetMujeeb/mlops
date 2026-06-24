"""
Stage 3 — Data Cleaning (the STATELESS part).

KEY PRINCIPLE: LEAKAGE-SAFE CLEANING
------------------------------------
Cleaning steps come in two flavours:

  1. STATELESS ("structural") — the fix for a row depends only on that row.
     Examples: "Petrol"/"petrol" -> "Petrol", a negative odometer is invalid,
     drop exact duplicate rows. These are SAFE to do on the whole dataset
     because they don't use information learned across rows.

  2. STATEFUL ("learned") — the fix is computed FROM the data, e.g. "fill
     missing engine_capacity with the MEDIAN". The median is learned from many
     rows. If we learn it from the FULL dataset (train+test), test information
     leaks into training and our scores become dishonestly good.

This file does ONLY the stateless part. The stateful part (imputation, scaling)
is deferred into the sklearn Pipeline in the modeling stages, where it is fit on
the TRAINING data only. That is the production-correct way to prevent leakage.

Run:
    python src/clean.py
Output:
    data/processed/clean.csv   (categories fixed, impossibles -> NaN, de-duped)
"""

import numpy as np
import pandas as pd

RAW_PATH = "data/raw/engine_maintenance.csv"
OUT_PATH = "data/processed/clean.csv"

# Domain validity rules — what a value is ALLOWED to be in the real world.
MAX_PLAUSIBLE_AGE = 40        # no passenger vehicle is 100+ years old in this data
# Canonical fuel categories. We map every messy variant onto these.
FUEL_CANON = {
    "petrol": "Petrol",
    "diesel": "Diesel",
    "cng": "CNG",
    "electric": "Electric",
}


def standardize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse typo/casing variants back to canonical categories."""
    df = df.copy()
    # strip() removes the trailing space in "electric "; lower() unifies casing.
    cleaned = df["fuel_type"].astype("string").str.strip().str.lower()
    # NaN stays NaN; anything not in the map becomes NaN (caught later).
    df["fuel_type"] = cleaned.map(FUEL_CANON).astype("object")
    return df


def fix_impossible(df: pd.DataFrame) -> pd.DataFrame:
    """Turn physically-impossible values into NaN so imputation handles them.

    WHY NaN instead of guessing? Because we genuinely don't know the true value.
    Marking it missing is honest; the pipeline's imputer will fill it later
    using only training-data statistics.
    """
    df = df.copy()
    n_neg = int((df["odometer_km"] < 0).sum())
    df.loc[df["odometer_km"] < 0, "odometer_km"] = np.nan

    n_age = int((df["vehicle_age_years"] > MAX_PLAUSIBLE_AGE).sum())
    df.loc[df["vehicle_age_years"] > MAX_PLAUSIBLE_AGE, "vehicle_age_years"] = np.nan

    print(f"  impossible odometer (negative) -> NaN : {n_neg}")
    print(f"  impossible age (>{MAX_PLAUSIBLE_AGE}y)     -> NaN : {n_age}")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate observations (keep the first occurrence)."""
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"  duplicate rows removed                : {before - len(df)}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """The full stateless cleaning pipeline (order matters a little)."""
    df = standardize_categories(df)
    df = fix_impossible(df)
    df = remove_duplicates(df)
    return df


def main():
    df = pd.read_csv(RAW_PATH)
    print(f"Loaded raw: {df.shape[0]} rows, {df.shape[1]} cols")
    print("Cleaning steps:")
    clean = clean_data(df)

    print(f"\nResult: {clean.shape[0]} rows, {clean.shape[1]} cols")
    print("\nfuel_type after standardization (should be 4 clean categories + NaN):")
    print(clean["fuel_type"].value_counts(dropna=False).to_string())
    print("\nRemaining missing values (these are handled by the imputer later):")
    miss = clean.isna().sum()
    print(miss[miss > 0].to_string())
    print("\nSanity check on ranges:")
    print(f"  odometer_km   min={clean['odometer_km'].min():.1f}  "
          f"max={clean['odometer_km'].max():.1f}")
    print(f"  vehicle_age   min={clean['vehicle_age_years'].min():.2f}  "
          f"max={clean['vehicle_age_years'].max():.2f}")

    clean.to_csv(OUT_PATH, index=False)
    print(f"\nWrote cleaned data -> {OUT_PATH}")


if __name__ == "__main__":
    main()
