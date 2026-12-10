
from pathlib import Path
import argparse

import joblib
import pandas as pd

from features import prepare_features

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "src" / "models" / "final_model.joblib"
ZONES_PATH = ROOT / "zones_lookup.csv"
DRIVERS_PATH = ROOT / "drivers_lookup.csv"

model = joblib.load(MODEL_PATH)

NUMBER_FEATURES = [
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
    "rating",
    "weather_missing",
    "rating_missing",
]

CATEGORY_FEATURES = [
    "pickup_zone_type",
    "dropoff_zone_type",
    "weather",
    "payment_method",
    "service_level",
]

FEATURES = NUMBER_FEATURES + CATEGORY_FEATURES


def predict_requests(requests, zones, drivers):
    """
    Prepare incoming requests and return failure probabilities.
    """

    prepared = prepare_features(requests, zones, drivers)

    probabilities = model.predict_proba(
        prepared[FEATURES]
    )[:, 1]

    return pd.DataFrame({
        "trip_id": prepared["trip_id"],
        "p_fail": probabilities,
    })

def main():
    parser = argparse.ArgumentParser(
        description="Predict failure probabilities for CairoGo requests."
    )
    parser.add_argument("--input", required=True, help="Input requests CSV")
    parser.add_argument("--output", required=True, help="Output predictions CSV")
    args = parser.parse_args()

    requests = pd.read_csv(args.input)
    zones = pd.read_csv(ZONES_PATH)
    drivers = pd.read_csv(DRIVERS_PATH)

    predictions = predict_requests(requests, zones, drivers)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)

    print(f"Predictions saved to: {output_path}")
    print(f"Number of requests: {len(predictions)}")


if __name__ == "__main__":
    main()
