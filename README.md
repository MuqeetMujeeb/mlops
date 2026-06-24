# Engine Wear & Maintenance Prediction — End-to-End ML Project

A learning project that walks through a **production-style machine-learning workflow**:
data generation → EDA → cleaning → feature engineering → feature selection →
training many models (regression, classification, clustering) → tracking &
deploying with **MLflow**.

**Targets we predict**
- `engine_wear` — a 0–100 continuous score (**regression**)
- `maintenance_due` — whether service is needed soon, 0/1 (**classification**)

Plus **clustering** to discover natural vehicle "segments" (unsupervised).

---

## 1. Setup (one time)

This project uses an isolated **conda** environment so library versions are
reproducible and can't clash with anything else on your machine.

```bash
# Create the environment (Python 3.11)
conda create -y -n engine-ml python=3.11

# Install all dependencies
conda run -n engine-ml python -m pip install -r requirements.txt
```

Verify it worked:

```bash
conda run -n engine-ml python -c "import mlflow, sklearn, xgboost, pandas; print('OK')"
```

> **Tip:** instead of prefixing every command with `conda run -n engine-ml`, you
> can activate the env once per terminal session with `conda activate engine-ml`
> and then just call `python ...`. The `conda run` form is used below so each
> command is copy-paste runnable on its own.

---

## 2. How to run the project

Run the stages **in order** — each one reads the previous stage's output.

| # | Command | Reads | Writes |
|---|---------|-------|--------|
| 1. Generate data | `conda run -n engine-ml python src/generate_data.py` | — | `data/raw/engine_maintenance.csv` |
| 2. EDA | `conda run -n engine-ml python src/eda.py` | `data/raw/...` | console profile + `reports/figures/*.png` |
| 3. Clean | `conda run -n engine-ml python src/clean.py` | `data/raw/...` | `data/processed/clean.csv` |
| 4. Feature engineering | `conda run -n engine-ml python src/features.py` | `data/processed/clean.csv` | `data/processed/features.csv` |
| 5. Feature selection | `conda run -n engine-ml python src/feature_selection.py` | `data/processed/features.csv` | console report |
| 6. Train regression | `conda run -n engine-ml python src/train_regression.py` | `data/processed/features.csv` | 11 MLflow runs (exp: engine_wear_regression) |
| 7. Train classification | `conda run -n engine-ml python src/train_classification.py` | `data/processed/features.csv` | 11 MLflow runs (exp: maintenance_due_classification) |
| 8. Clustering | `conda run -n engine-ml python src/train_clustering.py` | `data/processed/features.csv` | MLflow runs (exp: vehicle_clustering) + PCA plot |
| 9a. Register champion | `conda run -n engine-ml python src/register_model.py` | best MLflow run | registry: `engine_wear_predictor@champion` |
| 9b. Serve model (API) | `MLFLOW_TRACKING_URI=sqlite:///mlflow.db conda run -n engine-ml mlflow models serve -m "models:/engine_wear_predictor@champion" -p 5001 --env-manager local` | registry | REST API at http://localhost:5001 |
| 9c. Query the API | `conda run -n engine-ml python src/predict_request.py` | running API | predictions JSON |
| 9d. Web UI (form) | `conda run -n engine-ml streamlit run src/app.py` | both champions | UI at http://localhost:8501 |
| UI. MLflow dashboard | `conda run -n engine-ml mlflow ui --backend-store-uri sqlite:///mlflow.db -p 5000` | `mlflow.db` | dashboard at http://localhost:5000 |

> **Note:** always launch the MLflow UI with `--backend-store-uri sqlite:///mlflow.db`
> so it reads the SAME store the training scripts write to (set in `src/config.py`).

### Known limitation / next improvement

The deployed Pipeline bundles imputation/scaling/encoding + model, but **feature
engineering (`features.py`) runs upstream**, so the served API currently requires
the engineered columns in the request. The production-grade fix is to wrap the
Stage-4 feature engineering in a custom transformer placed at the *front* of the
sklearn Pipeline, so the endpoint can accept truly raw vehicle data.

### Quick start (run everything built so far)

```bash
conda run -n engine-ml python src/generate_data.py
conda run -n engine-ml python src/eda.py
conda run -n engine-ml python src/clean.py
```

---

## 3. Project structure

```
model-ml/
├── README.md               # this file
├── requirements.txt        # pinned-ish dependency list
├── .gitignore              # excludes data/, mlruns/, figures from git
├── data/
│   ├── raw/                # generated raw data (regenerable, not committed)
│   └── processed/          # cleaned / feature-engineered data
├── reports/
│   └── figures/            # EDA plots (.png)
└── src/
    ├── generate_data.py    # Stage 1: synthetic data with known ground truth
    ├── eda.py              # Stage 2: explore & profile (look, don't change)
    ├── clean.py            # Stage 3: stateless cleaning (leakage-safe)
    ├── features.py         # Stage 4: feature engineering        (coming)
    ├── train_regression.py # Stage 6                              (coming)
    ├── train_classification.py # Stage 7                          (coming)
    └── train_clustering.py # Stage 8                              (coming)
```

---

## 4. Key concepts this project teaches

- **Reproducibility** — isolated env, seeded randomness, code-as-pipeline.
- **EDA before modeling** — and why *correlation ≠ causation* (confounding).
- **Leakage-safe preprocessing** — stateless cleaning vs learned steps fit on
  train data only, bundled into a single deployable `sklearn.Pipeline`.
- **Comparing model families** — linear, tree-based, distance-based, ensembles.
- **Honest metrics** — RMSE/MAE/R² (regression), precision/recall/F1/ROC-AUC
  (classification), silhouette (clustering).
- **MLflow** — experiment tracking, run comparison, model registry, serving.

---

## 5. Notes on the data (synthetic)

The data is generated by `src/generate_data.py` from a **known formula**, then
deliberately messed up (missing values, typos, duplicates, impossible values)
so the cleaning/EDA stages have real work to do. Because we know the true
relationships, we can later verify that trained models actually rediscovered
them — something impossible with most real datasets.
