"""
Stage 4 — Feature Engineering.

GOAL: create NEW columns that encode domain knowledge, so even simple models
can "see" the real signal.

IMPORTANT: every feature here is computed ROW-BY-ROW (pure arithmetic on a
single row's values). That makes it STATELESS / leakage-safe — the value for a
row never depends on other rows, so it's fine to compute on the whole dataset.
(Contrast with imputation/scaling, which ARE learned and stay in the pipeline.)

THE STAR FEATURE: services_per_10k_km
-------------------------------------
Raw `maintenance_cycles` was confounded by mileage (high-mileage cars have both
more services AND more wear), so it correlated +0.75 with wear — the opposite of
its true protective effect. By dividing services by mileage we get a
mileage-ADJUSTED maintenance intensity, which should reveal the true NEGATIVE
relationship. We print the correlation to prove it.

Run:
    python src/features.py
Output:
    data/processed/features.csv
"""

import numpy as np
import pandas as pd

IN_PATH = "data/processed/clean.csv"
OUT_PATH = "data/processed/features.csv"

OVERDUE_KM = 10000  # a car this far past its last service is "overdue"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Usage intensity: how many km per year of life? (hard drivers wear more)
    #    NaN in either input propagates to NaN (imputed later) — that's fine.
    df["km_per_year"] = df["odometer_km"] / df["vehicle_age_years"]

    # 2. ** Maintenance intensity ** — services relative to distance driven.
    #    This is the confounder-buster. (odometer/10000) = "10k-km blocks driven".
    blocks_10k = df["odometer_km"] / 10000.0
    df["services_per_10k_km"] = df["maintenance_cycles"] / blocks_10k

    # 3. Average distance the car runs between services (big gap = neglected).
    #    Guard divide-by-zero: 0 services -> undefined, mark NaN.
    cycles_safe = df["maintenance_cycles"].replace(0, np.nan)
    df["km_between_services"] = df["odometer_km"] / cycles_safe

    # 4. Overdue flag (binary). Preserve NaN where the input was missing so the
    #    imputer can handle it rather than us guessing "not overdue".
    df["is_overdue"] = np.where(
        df["km_since_last_service"].isna(),
        np.nan,
        (df["km_since_last_service"] > OVERDUE_KM).astype(float),
    )

    # Replace any inf produced by tiny denominators with NaN (safety net).
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def main():
    df = pd.read_csv(IN_PATH)
    print(f"Loaded clean data: {df.shape[0]} rows, {df.shape[1]} cols")

    feats = add_features(df)
    new_cols = ["km_per_year", "services_per_10k_km",
                "km_between_services", "is_overdue"]
    print(f"Added {len(new_cols)} engineered features: {new_cols}")
    print(f"New shape: {feats.shape[0]} rows, {feats.shape[1]} cols")

    print("\nPreview of engineered features:")
    print(feats[["odometer_km", "maintenance_cycles"] + new_cols]
          .head().round(2).to_string())

    # THE PAYOFF: compare correlation with wear, RAW vs ENGINEERED.
    print("\n" + "=" * 64)
    print("CONFOUNDER-BUSTER CHECK (correlation with engine_wear)")
    print("=" * 64)
    raw_corr = feats["maintenance_cycles"].corr(feats["engine_wear"])
    eng_corr = feats["services_per_10k_km"].corr(feats["engine_wear"])
    print(f"  raw maintenance_cycles      vs wear: {raw_corr:+.3f}  "
          f"(misleadingly POSITIVE — confounded by mileage)")
    print(f"  services_per_10k_km (eng.)  vs wear: {eng_corr:+.3f}  "
          f"(NEGATIVE — the true protective effect, revealed!)")

    feats.to_csv(OUT_PATH, index=False)
    print(f"\nWrote engineered data -> {OUT_PATH}")


if __name__ == "__main__":
    main()
