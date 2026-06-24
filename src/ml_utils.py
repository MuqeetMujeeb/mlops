"""
Shared ML utilities used by the training stages (regression, classification).

This is where we centralize the two things every model needs:
  1. A LEAKAGE-SAFE preprocessor (impute + scale + one-hot) bundled so it can be
     fit on training data only and shipped together with the model.
  2. Metric functions, so every model is judged the exact same way.
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    root_mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)

import config as C


def get_split(task: str):
    """Load features.csv and return a train/test split for the given task.

    For classification we STRATIFY so train and test keep the same class ratio
    (otherwise a random split could, by chance, skew the rare class).
    """
    df = pd.read_csv(C.FEATURES_PATH)
    numeric, categorical = C.get_feature_lists(task)
    target = C.REG_TARGET if task == "regression" else C.CLF_TARGET

    X = df[numeric + categorical]
    y = df[target]

    stratify = y if task == "classification" else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE,
        stratify=stratify,
    )
    return X_tr, X_te, y_tr, y_te, numeric, categorical


def build_preprocessor(numeric, categorical) -> ColumnTransformer:
    """Impute + scale numerics; impute + one-hot categoricals.

    WHY each piece:
      - SimpleImputer(median): fills missing numbers; median is robust to outliers.
      - StandardScaler: puts features on the same scale. ESSENTIAL for distance/
        gradient models (KNN, SVR, linear). Harmless for trees (monotonic).
      - OneHotEncoder: turns 'fuel_type' into 0/1 columns a model can use.
        handle_unknown='ignore' = if an unseen category shows up in production,
        don't crash, just encode it as all-zeros.

    ALL of these are LEARNED steps -> they live INSIDE the pipeline and get fit
    on the training fold only. That's how we prevent leakage AND make one
    deployable artifact that preprocesses its own inputs.
    """
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])


def regression_metrics(y_true, y_pred) -> dict:
    """Three complementary regression metrics.

    RMSE: avg error in target units, penalizes big misses (squared). Lower=better.
    MAE : avg absolute error, easier to read, robust to outliers. Lower=better.
    R2  : fraction of variance explained, 0..1 (can go negative). Higher=better.
    """
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Standard classification metrics.

    accuracy : % correct (misleading on imbalanced data).
    precision: of predicted-positive, how many were right (false-alarm cost).
    recall   : of actual-positive, how many we caught (missed-maintenance cost).
    f1       : harmonic mean of precision & recall.
    roc_auc  : ranking quality across all thresholds (needs probabilities).
    """
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return out


def linear_coef_report(pipe, numeric, categorical, watch=("maintenance_cycles",
                                                          "services_per_10k_km")):
    """For linear models: print the learned coefficient sign on chosen features.

    This is our CONFOUNDER PROOF: in a multivariate linear model (which holds the
    other features constant), the coefficient on maintenance should come out
    NEGATIVE -- the true protective effect that a naive correlation hid.
    """
    pre = pipe.named_steps["pre"]
    model = pipe.named_steps["model"]
    names = pre.get_feature_names_out()
    coefs = pd.Series(np.ravel(model.coef_), index=names)
    lines = []
    for feat in watch:
        key = f"num__{feat}"
        if key in coefs.index:
            sign = "NEGATIVE (protective ✓)" if coefs[key] < 0 else "positive"
            lines.append(f"    {feat:<22} coef={coefs[key]:+.3f}  -> {sign}")
    return "\n".join(lines)
