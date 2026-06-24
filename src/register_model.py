"""
Stage 9a — Register the best models in the MLflow Model Registry.

Registers TWO champions:
  * engine_wear_predictor     <- best regression run by RMSE (lower better)
  * maintenance_due_predictor <- best HONEST classification run by F1 (higher),
                                 EXCLUDING the target-leakage demo run.

The registry is a versioned catalog of "blessed" models (needs a DB backend).
We point the alias 'champion' at the chosen version of each.

Run:
    python src/register_model.py
"""

import mlflow
from mlflow.tracking import MlflowClient

import config as C

ALIAS = "champion"


def register_best(client, experiment_name, registered_name, metric,
                  ascending, exclude_substr=None):
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise SystemExit(f"Experiment '{experiment_name}' not found. Train first.")

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=[f"metrics.{metric} {'ASC' if ascending else 'DESC'}"],
    )
    # Drop runs we must not pick (e.g. the deliberate leakage demo).
    if exclude_substr:
        runs = runs[~runs["tags.mlflow.runName"].str.contains(exclude_substr, na=False)]
    runs = runs.dropna(subset=[f"metrics.{metric}"])

    best = runs.iloc[0]
    run_id = best["run_id"]
    print(f"\n[{registered_name}] best = {best['tags.mlflow.runName']} "
          f"({metric}={best[f'metrics.{metric}']:.4f})")

    mv = mlflow.register_model(model_uri=f"runs:/{run_id}/model",
                               name=registered_name)
    client.set_registered_model_alias(registered_name, ALIAS, mv.version)
    print(f"  registered version {mv.version}, alias '@{ALIAS}'")


def main():
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    client = MlflowClient()

    # Regression champion: minimize RMSE.
    register_best(client, "engine_wear_regression", "engine_wear_predictor",
                  metric="rmse", ascending=True)

    # Classification champion: maximize F1, but EXCLUDE the leakage demo run.
    register_best(client, "maintenance_due_classification",
                  "maintenance_due_predictor", metric="f1", ascending=False,
                  exclude_substr="LEAKAGE")

    print("\nServe either with, e.g.:")
    print('  mlflow models serve -m "models:/engine_wear_predictor@champion" -p 5001 --env-manager local')


if __name__ == "__main__":
    main()
