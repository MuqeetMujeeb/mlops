"""
Central configuration: the SINGLE SOURCE OF TRUTH for our data schema.

Why a config file? In production, many scripts (selection, training, serving)
must agree on "what is a feature, what is a target, what gets dropped". If each
script hard-codes its own list, they drift apart and cause silent bugs. One
config keeps them consistent.

THE BIG LESSON HERE: TARGET LEAKAGE
-----------------------------------
We have TWO targets, and they are related by construction:
    maintenance_due = (engine_wear > 55) OR (km_since_last_service > 12000)

So `engine_wear` almost *determines* `maintenance_due`. If we used engine_wear
as an INPUT feature to predict maintenance_due, the model would score ~99% — but
it would be USELESS in production, because in real life you don't KNOW engine_wear
(it's the other thing you're trying to predict!). Feeding a model information it
won't have at prediction time is "target leakage" — the most common way ML
projects look amazing in testing and fail in production.

So:
  * Predicting engine_wear  -> exclude maintenance_due from features
  * Predicting maintenance_due -> exclude engine_wear from features
"""

# ---- Paths ----
FEATURES_PATH = "data/processed/features.csv"

# ---- MLflow ----
# Pin the tracking store IN CODE so the project is self-contained and doesn't
# silently depend on an ambient MLFLOW_TRACKING_URI env var. Run metadata goes
# to this SQLite db; model artifacts go under ./mlruns. Always launch the UI
# against the SAME backend:  mlflow ui --backend-store-uri sqlite:///mlflow.db
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"

# ---- Reproducibility ----
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---- Targets ----
REG_TARGET = "engine_wear"        # regression
CLF_TARGET = "maintenance_due"    # classification

# ---- Columns we never feed to any model ----
ID_COLS = ["vehicle_id"]          # identifiers: unique per row, no signal
DROP_COLS = ["sensor_firmware"]   # near-constant: ~all "v2.1", no variance

# ---- Candidate feature pools (before per-task leakage exclusions) ----
NUMERIC_FEATURES = [
    "odometer_km",
    "maintenance_cycles",
    "vehicle_age_years",
    "engine_capacity_cc",
    "km_since_last_service",
    "km_per_year",
    "services_per_10k_km",
    "km_between_services",
    "is_overdue",
]
CATEGORICAL_FEATURES = [
    "fuel_type",
    "driving_condition",
]


def get_feature_lists(task: str):
    """Return (numeric_features, categorical_features) for a given task,
    after removing the OTHER target to prevent leakage.

    task: "regression" -> predict engine_wear
          "classification" -> predict maintenance_due
    """
    numeric = list(NUMERIC_FEATURES)
    categorical = list(CATEGORICAL_FEATURES)

    if task == "classification":
        # engine_wear would leak maintenance_due -> must NOT be a feature.
        # (engine_wear isn't in NUMERIC_FEATURES anyway, but we guard explicitly.)
        for leaky in (REG_TARGET,):
            if leaky in numeric:
                numeric.remove(leaky)
    elif task == "regression":
        for leaky in (CLF_TARGET,):
            if leaky in numeric:
                numeric.remove(leaky)
    else:
        raise ValueError(f"unknown task: {task}")

    return numeric, categorical
