"""
Stage 8 — Clustering (UNSUPERVISED). Target columns are NOT used for training.

GOAL: discover natural "vehicle segments" in the fleet from the features alone.

ALGORITHMS
  * KMeans         — partitions data into k round blobs; we must choose k.
  * Agglomerative  — hierarchical: merges nearest points/clusters bottom-up.
  * DBSCAN         — density-based: finds arbitrary shapes + labels outliers as
                     noise (-1). Does NOT need k, but needs eps (neighborhood).

EVALUATION (there is no "accuracy" without labels!)
  * silhouette        (-1..1, HIGHER better): how tight & separated clusters are.
  * davies_bouldin    (>=0,  LOWER  better): avg similarity between clusters.
  * calinski_harabasz (HIGHER better): between- vs within-cluster dispersion.

NOTE: "silhouette" is a SCORE, not an algorithm — we use it to choose k.

Run:
    python src/train_clustering.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mlflow
import mlflow.sklearn

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
)

import config as C
import ml_utils as U

EXPERIMENT = "vehicle_clustering"
FIG_DIR = "reports/figures"
SIL_SAMPLE = 2000  # subsample for silhouette (it's O(n^2) in memory)


def load_matrix():
    """Build the scaled, encoded feature matrix (NO targets) for clustering."""
    df = pd.read_csv(C.FEATURES_PATH)
    numeric = C.NUMERIC_FEATURES
    categorical = C.CATEGORICAL_FEATURES
    pre = U.build_preprocessor(numeric, categorical)
    X = pre.fit_transform(df[numeric + categorical])
    if hasattr(X, "toarray"):       # densify (Agglomerative needs dense)
        X = X.toarray()
    return df, X


def cluster_metrics(X, labels):
    """Compute the three internal metrics, guarding degenerate cases."""
    uniq = set(labels)
    n_clusters = len(uniq - {-1})           # exclude DBSCAN noise label
    if n_clusters < 2:
        return {"n_clusters": n_clusters, "silhouette": float("nan"),
                "davies_bouldin": float("nan"), "calinski_harabasz": float("nan")}
    return {
        "n_clusters": n_clusters,
        "silhouette": float(silhouette_score(X, labels, sample_size=SIL_SAMPLE,
                                             random_state=C.RANDOM_STATE)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def log_run(name, params, metrics, model=None):
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("algorithm", name)
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if v == v})  # skip NaN
        if model is not None:
            mlflow.sklearn.log_model(model, name="model",
                                     serialization_format="cloudpickle")


def main():
    df, X = load_matrix()
    print(f"Clustering matrix: {X.shape[0]} rows x {X.shape[1]} encoded features")

    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    # ---- 1. KMeans: sweep k and use silhouette to pick the best ----
    print("\n=== KMeans: choosing k by silhouette ===")
    best = {"k": None, "sil": -2, "labels": None, "model": None}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=C.RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        m = cluster_metrics(X, labels)
        log_run(f"KMeans_k{k}", {"algorithm": "KMeans", "k": k}, m, model=km)
        print(f"  k={k}: silhouette={m['silhouette']:.4f}  "
              f"davies_bouldin={m['davies_bouldin']:.3f}  "
              f"calinski={m['calinski_harabasz']:.0f}")
        if m["silhouette"] > best["sil"]:
            best = {"k": k, "sil": m["silhouette"], "labels": labels, "model": km}
    print(f"  -> best k = {best['k']} (silhouette={best['sil']:.4f})")

    # ---- 2. Agglomerative (hierarchical) at the best k ----
    print("\n=== Agglomerative (hierarchical) ===")
    agg = AgglomerativeClustering(n_clusters=best["k"], linkage="ward")
    agg_labels = agg.fit_predict(X)
    m_agg = cluster_metrics(X, agg_labels)
    log_run(f"Agglomerative_k{best['k']}",
            {"algorithm": "Agglomerative", "k": best["k"], "linkage": "ward"}, m_agg)
    print(f"  k={best['k']}: silhouette={m_agg['silhouette']:.4f}  "
          f"davies_bouldin={m_agg['davies_bouldin']:.3f}")

    # ---- 3. DBSCAN: try a few eps values (density-based, finds noise) ----
    print("\n=== DBSCAN: scanning eps ===")
    for eps in [1.0, 1.5, 2.0, 2.5]:
        db = DBSCAN(eps=eps, min_samples=10)
        db_labels = db.fit_predict(X)
        n_noise = int((db_labels == -1).sum())
        m_db = cluster_metrics(X, db_labels)
        log_run(f"DBSCAN_eps{eps}",
                {"algorithm": "DBSCAN", "eps": eps, "min_samples": 10}, m_db)
        sil = m_db["silhouette"]
        sil_s = f"{sil:.4f}" if sil == sil else "n/a (<2 clusters)"
        print(f"  eps={eps}: clusters={m_db['n_clusters']}  noise={n_noise}  "
              f"silhouette={sil_s}")

    # ---- 4. Visualize best KMeans clusters in 2D (PCA) ----
    pca = PCA(n_components=2, random_state=C.RANDOM_STATE)
    X2 = pca.fit_transform(X)
    plt.figure(figsize=(7, 5))
    plt.scatter(X2[:, 0], X2[:, 1], c=best["labels"], cmap="tab10", s=8, alpha=0.5)
    plt.title(f"KMeans clusters (k={best['k']}) in PCA space")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} var)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} var)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/06_clusters_pca.png", dpi=110)
    plt.close()

    # ---- 5. Interpret clusters: profile them with the ORIGINAL columns ----
    # (We bring the targets back HERE only to UNDERSTAND clusters, not to train.)
    print("\n=== Cluster profiles (KMeans best) — what is each segment? ===")
    prof = df.copy()
    prof["cluster"] = best["labels"]
    cols = ["odometer_km", "vehicle_age_years", "maintenance_cycles",
            "km_since_last_service", "engine_wear", "maintenance_due"]
    summary = prof.groupby("cluster")[cols].mean().round(1)
    summary["count"] = prof.groupby("cluster").size()
    print(summary.to_string())
    print(f"\nSaved 2D cluster plot -> {FIG_DIR}/06_clusters_pca.png")


if __name__ == "__main__":
    main()
