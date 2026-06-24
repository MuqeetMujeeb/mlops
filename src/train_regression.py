"""
Stage 6 — Train & track regression models (target: engine_wear).

Each model is trained inside ONE sklearn Pipeline (preprocess + model) and
logged as ONE MLflow run. Run the MLflow UI afterwards to compare them:

    conda run -n engine-ml mlflow ui
    # then open http://localhost:5000

Run:
    python src/train_regression.py
"""

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import (
    RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor,
)
from xgboost import XGBRegressor

import config as C
import ml_utils as U

EXPERIMENT = "engine_wear_regression"

# Each entry: name -> (estimator, is_linear?)
# is_linear flags models whose .coef_ we can inspect for the confounder proof.
def get_models():
    rs = C.RANDOM_STATE
    return {
        "LinearRegression": (LinearRegression(), True),
        "Ridge":            (Ridge(alpha=1.0, random_state=rs), True),
        "Lasso":            (Lasso(alpha=0.1, random_state=rs), True),
        "ElasticNet":       (ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=rs), True),
        "DecisionTree":     (DecisionTreeRegressor(max_depth=8, random_state=rs), False),
        "KNN":              (KNeighborsRegressor(n_neighbors=10), False),
        "SVR":              (SVR(C=10.0, kernel="rbf"), False),
        "RandomForest":     (RandomForestRegressor(n_estimators=200, random_state=rs, n_jobs=-1), False),
        "AdaBoost":         (AdaBoostRegressor(n_estimators=200, random_state=rs), False),
        "GradientBoosting": (GradientBoostingRegressor(random_state=rs), False),
        "XGBoost":          (XGBRegressor(n_estimators=300, learning_rate=0.1,
                                          max_depth=5, random_state=rs, n_jobs=-1,
                                          tree_method="hist"), False),
    }


def main():
    X_tr, X_te, y_tr, y_te, numeric, categorical = U.get_split("regression")
    print(f"Train rows: {len(X_tr)}   Test rows: {len(X_te)}")

    # Pin the tracking store explicitly (don't rely on ambient env config).
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    # All runs of this script are grouped under one MLflow "experiment".
    mlflow.set_experiment(EXPERIMENT)

    results = []
    for name, (estimator, is_linear) in get_models().items():
        pipe = Pipeline([
            ("pre", U.build_preprocessor(numeric, categorical)),
            ("model", estimator),
        ])

        # ONE MLflow run per model. Everything inside is auto-associated with it.
        with mlflow.start_run(run_name=name):
            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_te)
            metrics = U.regression_metrics(y_te, preds)

            # --- log to MLflow ---
            mlflow.set_tag("model_family", name)
            mlflow.log_param("model", name)
            # log the estimator's hyperparameters (what we configured)
            mlflow.log_params({f"hp_{k}": v for k, v in estimator.get_params().items()})
            mlflow.log_metrics(metrics)  # rmse, mae, r2
            # log the WHOLE pipeline (preprocessing + model) so the saved
            # artifact can clean its own raw inputs at serving time.
            mlflow.sklearn.log_model(
                pipe, name="model", input_example=X_te.iloc[:3],
                serialization_format="cloudpickle",
            )

            note = ""
            if is_linear:
                note = U.linear_coef_report(pipe, numeric, categorical)

        results.append({"model": name, **metrics})
        line = (f"  {name:<17} RMSE={metrics['rmse']:6.3f}  "
                f"MAE={metrics['mae']:6.3f}  R2={metrics['r2']:.4f}")
        print(line)
        if note:
            print(note)

    # Leaderboard, sorted by RMSE (lower is better).
    board = pd.DataFrame(results).sort_values("rmse").reset_index(drop=True)
    print("\n" + "=" * 60)
    print("REGRESSION LEADERBOARD (sorted by RMSE, lower = better)")
    print("=" * 60)
    print(board.round(4).to_string(index=True))
    print(f"\nBest model: {board.iloc[0]['model']}  (RMSE={board.iloc[0]['rmse']:.3f})")
    print("\nAll runs logged to MLflow. View them with:")
    print("    conda run -n engine-ml mlflow ui")


if __name__ == "__main__":
    main()
