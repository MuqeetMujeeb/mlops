"""
Stage 1 — Synthetic data generation for engine-wear / maintenance prediction.

WHY SYNTHETIC?
--------------
Because we DEFINE the ground-truth relationship ourselves, we can later check
whether our trained models actually rediscovered it. With a real dataset you
never truly know the "right answer", so you can't tell a good model from a lucky
one. Here we can.

WHAT THIS FILE DOES
-------------------
1. Generates clean, physically-plausible vehicle records from a known formula.
2. Then deliberately INJECTS MESS (missing values, typos, duplicates, outliers,
   a useless column, an ID column) so that Stages 2-5 (EDA, cleaning, feature
   engineering, feature selection) have something real to do.

Run:
    python src/generate_data.py
Output:
    data/raw/engine_maintenance.csv
"""

import numpy as np
import pandas as pd

# A fixed random seed = reproducibility. Re-running gives the SAME dataset.
# In production you ALWAYS seed randomness so experiments are repeatable.
RNG = np.random.default_rng(42)

N_ROWS = 5000  # enough to train/test meaningfully, small enough to be fast


# ---------------------------------------------------------------------------
# STEP 1: Generate the underlying "true" features (clean world)
# ---------------------------------------------------------------------------
def generate_clean(n: int) -> pd.DataFrame:
    # --- Inputs the user asked about ---

    # "speedometer reading" -> we interpret as ODOMETER (total km driven).
    # This is the single biggest driver of engine wear in real life.
    # Most cars: 0 to ~300,000 km. We use a right-skewed distribution because
    # there are many newish cars and fewer very-high-mileage ones.
    odometer_km = RNG.gamma(shape=2.0, scale=45000, size=n).clip(0, 400000)

    # Fuel type. Diesels and CNG stress engines differently than petrol.
    # Electric has almost no "engine wear" in the combustion sense.
    fuel_type = RNG.choice(
        ["Petrol", "Diesel", "CNG", "Electric"],
        size=n,
        p=[0.45, 0.30, 0.15, 0.10],
    )

    # Maintenance cycles already done (oil changes, full services...).
    # MORE maintenance -> LESS wear. This is the key "good behaviour reduces
    # wear" signal we want models to learn.
    maintenance_cycles = RNG.poisson(lam=odometer_km / 12000).clip(0, 40)

    # --- Extra realistic features (make the problem richer) ---
    vehicle_age_years = (odometer_km / RNG.uniform(8000, 20000, n)).clip(0, 25)
    engine_capacity_cc = RNG.choice([1000, 1200, 1500, 1800, 2000, 2500], n)
    driving_condition = RNG.choice(
        ["City", "Highway", "Mixed"], size=n, p=[0.4, 0.25, 0.35]
    )
    # km since the last service: how "overdue" the car is right now.
    km_since_last_service = RNG.uniform(0, 18000, n)

    df = pd.DataFrame(
        {
            "odometer_km": odometer_km,
            "fuel_type": fuel_type,
            "maintenance_cycles": maintenance_cycles,
            "vehicle_age_years": vehicle_age_years,
            "engine_capacity_cc": engine_capacity_cc,
            "driving_condition": driving_condition,
            "km_since_last_service": km_since_last_service,
        }
    )
    return df


# ---------------------------------------------------------------------------
# STEP 2: Compute the TARGETS from a known formula (this is our ground truth)
# ---------------------------------------------------------------------------
def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    # Encode the qualitative effects as numeric "wear multipliers/additions".
    fuel_wear = df["fuel_type"].map(
        {"Petrol": 8.0, "Diesel": 12.0, "CNG": 10.0, "Electric": 1.0}
    )
    condition_wear = df["driving_condition"].map(
        {"City": 6.0, "Mixed": 3.0, "Highway": 1.5}  # stop-go city traffic wears more
    )

    # THE GROUND-TRUTH WEAR EQUATION (0-100 scale-ish):
    #   wear goes UP with mileage, age, fuel harshness, city driving, overdue km
    #   wear goes DOWN with more maintenance cycles
    wear = (
        0.00018 * df["odometer_km"]          # mileage is the dominant term
        + 1.4 * df["vehicle_age_years"]      # age matters
        + fuel_wear                          # fuel type
        + condition_wear                     # driving style
        + 0.0009 * df["km_since_last_service"]  # being overdue adds wear
        - 0.45 * df["maintenance_cycles"]    # good maintenance REDUCES wear
        + 0.0015 * df["engine_capacity_cc"]  # bigger engines, slightly more
    )

    # Add random noise: the real world is never perfectly predictable.
    # Models that score "too perfectly" are usually leaking or overfitting.
    wear = wear + RNG.normal(0, 4.0, len(df))
    df["engine_wear"] = wear.clip(0, 100).round(2)  # our REGRESSION target

    # Derive the CLASSIFICATION target from wear + how overdue the car is.
    # "Maintenance due soon" if heavily worn OR significantly overdue.
    due = (df["engine_wear"] > 55) | (df["km_since_last_service"] > 12000)
    df["maintenance_due"] = due.astype(int)  # our CLASSIFICATION target
    return df


# ---------------------------------------------------------------------------
# STEP 3: Inject realistic MESS so cleaning/EDA has real work to do
# ---------------------------------------------------------------------------
def inject_mess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n = len(df)

    # (a) An ID column — useless for prediction; teaches "drop identifiers".
    df.insert(0, "vehicle_id", [f"VH{100000 + i}" for i in range(n)])

    # (b) A near-constant junk column — teaches feature selection to drop it.
    df["sensor_firmware"] = "v2.1"
    df.loc[RNG.choice(n, 5, replace=False), "sensor_firmware"] = "v2.0"

    # (c) Inconsistent categorical text (typos / casing) in fuel_type.
    #     Real data is full of "Petrol" vs "petrol" vs "PETROL".
    idx = RNG.choice(n, int(0.04 * n), replace=False)
    messy_map = {"Petrol": "petrol", "Diesel": "DIESEL", "CNG": "Cng",
                 "Electric": "electric "}
    df.loc[idx, "fuel_type"] = df.loc[idx, "fuel_type"].map(messy_map)

    # (d) Missing values (MCAR-ish) in a few columns.
    for col, frac in [("fuel_type", 0.03),
                      ("engine_capacity_cc", 0.05),
                      ("km_since_last_service", 0.04)]:
        miss = RNG.choice(n, int(frac * n), replace=False)
        df.loc[miss, col] = np.nan

    # (e) Impossible outliers — teaches range/validity checks.
    out = RNG.choice(n, 15, replace=False)
    df.loc[out[:8], "odometer_km"] = -df.loc[out[:8], "odometer_km"]  # negative!
    df.loc[out[8:], "vehicle_age_years"] = RNG.uniform(120, 200, len(out[8:]))

    # (f) Exact duplicate rows — teaches de-duplication.
    dup = df.sample(40, random_state=1)
    df = pd.concat([df, dup], ignore_index=True)

    # Shuffle so duplicates/outliers aren't all at the bottom.
    df = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    return df


def main():
    clean = generate_clean(N_ROWS)
    clean = add_targets(clean)
    messy = inject_mess(clean)

    out_path = "data/raw/engine_maintenance.csv"
    messy.to_csv(out_path, index=False)

    print(f"Wrote {len(messy)} rows -> {out_path}")
    print("\nColumns:", list(messy.columns))
    print("\nFirst 5 rows:")
    print(messy.head().to_string())
    print("\nMissing values per column:")
    print(messy.isna().sum())
    print("\nClassification target balance (maintenance_due):")
    print(messy["maintenance_due"].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    main()
