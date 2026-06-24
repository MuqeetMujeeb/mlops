"""
Stage 7 — Train & track classification models (target: maintenance_due).

NEW CONCEPTS vs Stage 6:
  * Metrics for classification: accuracy can LIE; precision/recall/F1/ROC-AUC
    tell the real story (especially the cost of MISSING a due maintenance).
  * Logistic Regression with L2 / L1 / ElasticNet penalties = the classification
    cousins of Ridge / Lasso / ElasticNet.
  * A LIVE TARGET-LEAKAGE DEMO: we deliberately add engine_wear as a feature in
    ONE extra run to watch the score jump to a fake ~0.99 -- so you can recognize
    the smell of leakage in your own future projects.

Run:
    python src/train_classification.py
"""

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier,
)
from xgboost import XGBClassifier

import config as C
import ml_utils as U

EXPERIMENT = "maintenance_due_classification"


def get_models():
    rs = C.RANDOM_STATE
    return {
        # Logistic Regression family (cousins of Ridge/Lasso/ElasticNet)
        "LogReg_L2":         LogisticRegression(penalty="l2", max_iter=2000, random_state=rs),
        "LogReg_L1":         LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000, random_state=rs),
        "LogReg_ElasticNet": LogisticRegression(penalty="elasticnet", solver="saga",
                                                l1_ratio=0.5, max_iter=5000, random_state=rs),
        "DecisionTree":      DecisionTreeClassifier(max_depth=8, random_state=rs),
        "KNN":               KNeighborsClassifier(n_neighbors=15),
        "SVC":               SVC(C=10.0, kernel="rbf", random_state=rs),  # uses decision_function for AUC
        "RandomForest":      RandomForestClassifier(n_estimators=200, random_state=rs, n_jobs=-1),
        "AdaBoost":          AdaBoostClassifier(n_estimators=200, random_state=rs),
        "GradientBoosting":  GradientBoostingClassifier(random_state=rs),
        "XGBoost":           XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=5,
                                           random_state=rs, n_jobs=-1, tree_method="hist",
                                           eval_metric="logloss"),
    }


def positive_class_scores(pipe, X):
    """Return a score for the positive class, for ROC-AUC.

    Prefer predict_proba (probabilities); fall back to decision_function
    (e.g. plain SVC has no predict_proba but does have decision_function).
    """
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def train_one(name, estimator, X_tr, y_tr, X_te, y_te, numeric, categorical,
              extra_tags=None):
    pipe = Pipeline([
        ("pre", U.build_preprocessor(numeric, categorical)),
        ("model", estimator),
    ])
    with mlflow.start_run(run_name=name):
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        scores = positive_class_scores(pipe, X_te)
        metrics = U.classification_metrics(y_te, preds, scores)

        mlflow.set_tag("model_family", name)
        for k, v in (extra_tags or {}).items():
            mlflow.set_tag(k, v)
        mlflow.log_param("model", name)
        mlflow.log_params({f"hp_{k}": v for k, v in estimator.get_params().items()})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipe, name="model", input_example=X_te.iloc[:3],
                                 serialization_format="cloudpickle")
    return metrics


def main():
    X_tr, X_te, y_tr, y_te, numeric, categorical = U.get_split("classification")
    print(f"Train rows: {len(X_tr)}   Test rows: {len(X_te)}")
    print(f"Class balance (train): \n{y_tr.value_counts(normalize=True).round(3).to_string()}")

    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    results = []
    for name, est in get_models().items():
        m = train_one(name, est, X_tr, y_tr, X_te, y_te, numeric, categorical)
        results.append({"model": name, **m})
        print(f"  {name:<18} acc={m['accuracy']:.3f}  prec={m['precision']:.3f}  "
              f"recall={m['recall']:.3f}  f1={m['f1']:.3f}  auc={m['roc_auc']:.3f}")

    # ---------- TARGET-LEAKAGE DEMONSTRATION ----------
    # Add engine_wear (which maintenance_due is DERIVED from) as a feature.
    # Watch the metrics jump to a dishonest ~0.99. THIS is what leakage looks like.
    print("\n--- LEAKAGE DEMO: adding engine_wear as a feature (DO NOT do this!) ---")
    df = pd.read_csv(C.FEATURES_PATH)
    leak_numeric = numeric + [C.REG_TARGET]  # engine_wear sneaks in
    Xl = df[leak_numeric + categorical]
    yl = df[C.CLF_TARGET]
    from sklearn.model_selection import train_test_split
    Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(
        Xl, yl, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=yl)
    # Use Gradient Boosting: a tree model CAN split exactly at wear==55 and
    # reconstruct the target, so the leakage becomes glaringly obvious.
    m = train_one("LEAKAGE_DEMO_GBM",
                  GradientBoostingClassifier(random_state=C.RANDOM_STATE),
                  Xl_tr, yl_tr, Xl_te, yl_te, leak_numeric, categorical,
                  extra_tags={"WARNING": "contains target leakage"})
    print(f"  LEAKAGE_DEMO       acc={m['accuracy']:.3f}  f1={m['f1']:.3f}  "
          f"auc={m['roc_auc']:.3f}   <-- dishonestly high!")

    board = pd.DataFrame(results).sort_values("f1", ascending=False).reset_index(drop=True)
    print("\n" + "=" * 70)
    print("CLASSIFICATION LEADERBOARD (sorted by F1, higher = better)")
    print("=" * 70)
    print(board.round(4).to_string(index=True))
    print(f"\nBest (honest) model: {board.iloc[0]['model']}  (F1={board.iloc[0]['f1']:.3f})")


if __name__ == "__main__":
    main()
