
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier

from src.audit.clean import clean

# Project paths
ROOT = Path(__file__).resolve().parents[2]

PACK = ROOT / "CairoGo_pack_v08"

MODEL_PATH = ROOT / "src" / "models" / "final_model.joblib"


# Load data
trips = pd.read_csv(PACK / "trips.csv")
zones = pd.read_csv(PACK / "zones.csv")
drivers = pd.read_csv(PACK / "drivers.csv")


# Apply the same cleaning used by Member 2
trips_clean = clean(trips, zones, drivers)

zone_type_map = dict(
    zip(zones["zone_name"], zones["zone_type"])
)

trips_clean["pickup_zone_type"] = (
    trips_clean["pickup_zone"].map(zone_type_map)
)

trips_clean["dropoff_zone_type"] = (
    trips_clean["dropoff_zone"].map(zone_type_map)
)


# Same features used by Member 2
number_features = [
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
    "rating",
    "weather_missing",
    "rating_missing",
]

category_features = [
    "pickup_zone_type",
    "dropoff_zone_type",
    "weather",
    "payment_method",
    "service_level",
]

features = number_features + category_features


# Same preprocessing
number_steps = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
)

category_steps = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore"),
)

preprocess = ColumnTransformer([
    ("num", number_steps, number_features),
    ("cat", category_steps, category_features),
])


# Same final model selected by Member 2
final_model = make_pipeline(
    preprocess,
    HistGradientBoostingClassifier(random_state=0),
)


# Train on all available trips
final_model.fit(
    trips_clean[features],
    trips_clean["request_failed"],
)


# Save trained pipeline
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(final_model, MODEL_PATH)

print("Model training completed.")
print(f"Model saved to: {MODEL_PATH}")
print(f"Training rows: {len(trips_clean)}")
print(f"Features: {len(features)}")
