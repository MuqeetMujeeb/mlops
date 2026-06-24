"""
Stage 5 — Feature Selection.

GOAL: decide which columns to KEEP. Fewer, better features mean:
  - simpler, faster models
  - less overfitting (fewer ways to memorize noise)
  - easier to explain and maintain in production

We use THREE complementary lenses:
  1. STRUCTURAL  — drop identifiers (vehicle_id) and near-constant junk
                   (sensor_firmware). No model needed; these can't help.
  2. MULTICOLLINEARITY — find features that are near-duplicates of each other
                   (e.g. odometer_km vs km_between_services). Hurts linear
                   models' coefficient stability; trees mostly don't care.
  3. MODEL-BASED IMPORTANCE — let a model rank features by predictive value.
                   This USES THE TARGET, so it is a LEARNED step and MUST be
                   computed on the TRAINING split only (else: leakage).

Run:
    python src/feature_selection.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression

import config as C


def structural_report(df: pd.DataFrame):
    print("=" * 64)
    print("1. STRUCTURAL CHECKS")
    print("=" * 64)
    for col in C.ID_COLS:
        nunique = df[col].nunique()
        print(f"  DROP '{col}': {nunique} unique values out of {len(df)} rows "
              f"-> it's an identifier, pure noise to a model.")
    for col in C.DROP_COLS:
        top_freq = df[col].value_counts(normalize=True).iloc[0]
        print(f"  DROP '{col}': most common value covers {top_freq:.1%} of rows "
              f"-> near-constant, ~zero information.")


def multicollinearity_report(df: pd.DataFrame, numeric):
    print("\n" + "=" * 64)
    print("2. MULTICOLLINEARITY (|corr| > 0.85 between features)")
    print("=" * 64)
    corr = df[numeric].corr().abs()
    seen = set()
    found = False
    for i in range(len(numeric)):
        for j in range(i + 1, len(numeric)):
            r = corr.iloc[i, j]
            if r > 0.85:
                found = True
                print(f"  {numeric[i]:<22} ~ {numeric[j]:<22} corr={r:.2f}")
    if not found:
        print("  No feature pairs above 0.85 (mild redundancy may still exist).")
    print("  NOTE: for LINEAR models we'd consider dropping one of a pair, or")
    print("        rely on Ridge/Lasso to handle it. TREES are robust to this.")


def importance_report(df: pd.DataFrame, numeric, categorical):
    print("\n" + "=" * 64)
    print("3. MODEL-BASED IMPORTANCE (fit on TRAIN ONLY -> no leakage)")
    print("=" * 64)

    X = df[numeric + categorical]
    y = df[C.REG_TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE
    )

    # Preprocess: impute numerics (median) + impute/one-hot categoricals.
    # CRUCIAL: we fit_transform on TRAIN only.
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    X_tr_enc = pre.fit_transform(X_tr)
    feat_names = pre.get_feature_names_out()

    # (a) Random Forest impurity-based importance
    rf = RandomForestRegressor(
        n_estimators=200, random_state=C.RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X_tr_enc, y_tr)
    rf_imp = pd.Series(rf.feature_importances_, index=feat_names)

    # (b) Mutual information (captures non-linear dependence too)
    mi = mutual_info_regression(X_tr_enc, y_tr, random_state=C.RANDOM_STATE)
    mi_imp = pd.Series(mi, index=feat_names)

    rank = pd.DataFrame({
        "rf_importance": rf_imp,
        "mutual_info": mi_imp,
    }).sort_values("rf_importance", ascending=False)
    rank["rf_importance"] = rank["rf_importance"].round(4)
    rank["mutual_info"] = rank["mutual_info"].round(4)

    print("\nFeature ranking for predicting engine_wear:")
    print(rank.to_string())

    print("\nINTERPRETATION:")
    top = rank.index[0]
    print(f"  - '{top}' dominates -> matches our ground truth (mileage is king).")
    weak = rank.index[-1]
    print(f"  - '{weak}' is weakest -> low predictive value, candidate to drop")
    print("    IF we wanted a leaner model. We'll keep all for now and let")
    print("    Lasso/feature importances inside Stage 6 prune automatically.")


def main():
    df = pd.read_csv(C.FEATURES_PATH)
    numeric, categorical = C.get_feature_lists("regression")
    print(f"Loaded {len(df)} rows.")
    print(f"Candidate numeric features  ({len(numeric)}): {numeric}")
    print(f"Candidate categorical feats ({len(categorical)}): {categorical}")
    print(f"Excluded as leakage/id/junk: {C.ID_COLS + C.DROP_COLS + [C.CLF_TARGET]}\n")

    structural_report(df)
    multicollinearity_report(df, numeric)
    importance_report(df, numeric, categorical)


if __name__ == "__main__":
    main()
