"""
Stage 9b — Call the served model like a real production client would.

The MLflow serving endpoint exposes:
  GET  /ping          -> health check
  POST /invocations   -> predictions (JSON in, JSON out)

We send a 'dataframe_split' payload: column names + rows of values. The served
artifact runs ITS OWN preprocessing (impute/scale/one-hot) then predicts wear.

IMPORTANT NOTE ON INPUT COLUMNS
-------------------------------
The deployed Pipeline contains impute+scale+one-hot+model, but NOT the Stage-4
feature engineering (km_per_year, services_per_10k_km, ...) -- that happened
upstream in features.py. So the client must supply those engineered columns too.
(In a production-grade version we'd move feature engineering INTO the pipeline as
a custom transformer, so the API could accept truly raw vehicle data. See README.)

Run (after the server is up on port 5001):
    python src/predict_request.py
"""

import json
import requests

URL = "http://localhost:5001/invocations"

# Two example vehicles. Columns must match what the model was trained on.
COLUMNS = [
    "odometer_km", "maintenance_cycles", "vehicle_age_years",
    "engine_capacity_cc", "km_since_last_service", "km_per_year",
    "services_per_10k_km", "km_between_services", "is_overdue",
    "fuel_type", "driving_condition",
]

VEHICLES = {
    "Healthy young petrol car": [
        30000, 4, 2.0, 1200, 3000, 15000.0, 1.33, 7500.0, 0.0,
        "Petrol", "Highway",
    ],
    "Worn-out high-mileage diesel": [
        250000, 20, 16.0, 2000, 13000, 15625.0, 0.80, 12500.0, 1.0,
        "Diesel", "City",
    ],
}


def main():
    payload = {
        "dataframe_split": {
            "columns": COLUMNS,
            "data": list(VEHICLES.values()),
        }
    }
    print("POST", URL)
    print("Request body:")
    print(json.dumps(payload, indent=2))

    resp = requests.post(URL, json=payload, timeout=30)
    resp.raise_for_status()
    preds = resp.json()["predictions"]

    print("\n--- Predicted engine_wear (0-100) ---")
    for name, wear in zip(VEHICLES, preds):
        print(f"  {name:<32} -> {wear:6.1f}")


if __name__ == "__main__":
    main()
