"""
Stage 2 — Exploratory Data Analysis (EDA).

GOAL: UNDERSTAND the raw data before changing anything. We only LOOK here.
We never clean in this file — EDA's job is to TELL US what cleaning is needed.

Run:
    python src/eda.py
Outputs:
    - printed profile to the console
    - plots saved under reports/figures/
"""

import matplotlib
matplotlib.use("Agg")  # headless backend: save PNGs, don't open windows
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

RAW_PATH = "data/raw/engine_maintenance.csv"
FIG_DIR = "reports/figures"

# These are the columns that are genuinely numeric features/targets.
NUMERIC_COLS = [
    "odometer_km", "maintenance_cycles", "vehicle_age_years",
    "engine_capacity_cc", "km_since_last_service", "engine_wear",
]
CATEGORICAL_COLS = ["fuel_type", "driving_condition", "sensor_firmware"]


def section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main():
    df = pd.read_csv(RAW_PATH)

    # -- 1. Shape & structure ------------------------------------------------
    section("1. SHAPE & DTYPES")
    print(f"Rows: {df.shape[0]:,}   Columns: {df.shape[1]}")
    print("\nColumn dtypes:")
    print(df.dtypes)

    # -- 2. Numeric summary statistics --------------------------------------
    # describe() shows min/max/mean/quartiles. We HUNT for impossible values:
    # e.g. a negative odometer or a 200-year-old car can ONLY appear in min/max.
    section("2. NUMERIC SUMMARY (look for impossible min/max)")
    with pd.option_context("display.width", 120):
        print(df[NUMERIC_COLS].describe().round(2).to_string())

    # -- 3. Missing values ---------------------------------------------------
    section("3. MISSING VALUES")
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    if len(miss):
        pct = (miss / len(df) * 100).round(2)
        print(pd.DataFrame({"missing": miss, "percent": pct}).to_string())
    else:
        print("No missing values.")

    # -- 4. Duplicates -------------------------------------------------------
    # We ignore vehicle_id when checking duplicates, because two rows with the
    # same everything-except-id are still effectively duplicate observations.
    section("4. DUPLICATE ROWS")
    dup_full = df.duplicated().sum()
    dup_no_id = df.drop(columns=["vehicle_id"]).duplicated().sum()
    print(f"Exact duplicates (incl. id):     {dup_full}")
    print(f"Duplicates ignoring vehicle_id:  {dup_no_id}")

    # -- 5. Categorical value counts ----------------------------------------
    # This is where typos/casing inconsistencies become visible.
    section("5. CATEGORICAL VALUES (spot the messy categories)")
    for col in CATEGORICAL_COLS:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False).to_string())

    # -- 6. Target overview --------------------------------------------------
    section("6. TARGETS")
    print("engine_wear (regression target) summary:")
    print(df["engine_wear"].describe().round(2).to_string())
    print("\nmaintenance_due (classification target) balance:")
    print(df["maintenance_due"].value_counts(normalize=True).round(3).to_string())

    # -- 7. Correlations -----------------------------------------------------
    # Correlation with the target hints at which features will be predictive.
    # NOTE: correlation only catches LINEAR relationships — trees/forests can
    # still use features that look weakly correlated here.
    section("7. CORRELATION WITH engine_wear (linear strength)")
    corr = df[NUMERIC_COLS].corr()["engine_wear"].sort_values(ascending=False)
    print(corr.round(3).to_string())

    # ======================= PLOTS =========================================
    sns.set_theme(style="whitegrid")

    # (a) Distribution of the regression target
    plt.figure(figsize=(7, 4))
    sns.histplot(df["engine_wear"], bins=40, kde=True)
    plt.title("Distribution of engine_wear (regression target)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/01_target_engine_wear.png", dpi=110)
    plt.close()

    # (b) Correlation heatmap of numeric features
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[NUMERIC_COLS].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", center=0)
    plt.title("Numeric correlation heatmap")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/02_correlation_heatmap.png", dpi=110)
    plt.close()

    # (c) Odometer vs wear — should show the dominant positive trend
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df, x="odometer_km", y="engine_wear",
                    hue="fuel_type", alpha=0.4, s=15)
    plt.title("odometer_km vs engine_wear (colored by fuel_type)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/03_odometer_vs_wear.png", dpi=110)
    plt.close()

    # (d) Fuel type vs wear — should show Diesel > CNG > Petrol > Electric
    #     We standardize casing JUST for this plot (not saved back to data).
    df_plot = df.copy()
    df_plot["fuel_clean"] = df_plot["fuel_type"].str.strip().str.title()
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df_plot, x="fuel_clean", y="engine_wear")
    plt.title("engine_wear by fuel type")
    plt.xlabel("fuel_type")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/04_wear_by_fuel.png", dpi=110)
    plt.close()

    # (e) Maintenance cycles vs wear — should show the NEGATIVE relationship
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df, x="maintenance_cycles", y="engine_wear",
                    alpha=0.3, s=15)
    plt.title("maintenance_cycles vs engine_wear (expect downward pull)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/05_maintenance_vs_wear.png", dpi=110)
    plt.close()

    section("PLOTS SAVED")
    for f in ["01_target_engine_wear", "02_correlation_heatmap",
              "03_odometer_vs_wear", "04_wear_by_fuel", "05_maintenance_vs_wear"]:
        print(f"  {FIG_DIR}/{f}.png")


if __name__ == "__main__":
    main()
