"""CairoGo predictor (Task 8).
Usage:  python predict.py --input in.csv --output out.csv
Reads request rows (columns of holdout_inputs.csv) and writes trip_id,p_fail.
Self-contained: loads model.joblib (which carries the zone map, zone types and the
driver-rating lookup) and never reads the pack CSV files or the internet."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

ARTIFACT = Path(__file__).with_name("model.joblib")
NUM = ["distance_km", "surge_multiplier", "est_fare", "eta_estimate_min", "rating", "weather_missing", "rating_missing"]
CAT = ["pickup_zone_type", "dropoff_zone_type", "weather", "payment_method", "service_level"]
REQUEST_COLS = ["trip_id", "customer_id", "driver_id", "request_ts", "pickup_zone", "dropoff_zone", "distance_km",
                "surge_multiplier", "est_fare", "eta_estimate_min", "weather", "payment_method", "service_level"]
LEAKAGE = ["actual_trip_time_min", "cancel_reason", "trip_rating", "support_ticket_flag"]


def prepare(df, art):
    """Repairs shared by training and prediction: zone names (Task 1a), fare unit shift (1b/6),
    leakage columns dropped (1c), missingness flags (2). Robust to missing columns / NaN / unseen values."""
    df = df.copy()
    for c in REQUEST_COLS:
        if c not in df.columns:
            df[c] = np.nan
    df = df.drop(columns=[c for c in LEAKAGE if c in df.columns])
    for c in ["distance_km", "surge_multiplier", "est_fare", "eta_estimate_min"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["pickup_zone"] = df["pickup_zone"].replace(art["zone_rename"])
    df["dropoff_zone"] = df["dropoff_zone"].replace(art["zone_rename"])
    fare_per_km = df["est_fare"] / df["distance_km"].where(df["distance_km"] > 0)
    shifted = fare_per_km > 100                       # fare recorded in piastres since 2026-08-30
    df.loc[shifted, "est_fare"] = df.loc[shifted, "est_fare"] / 100
    df["weather_missing"] = df["weather"].isna().astype(int)
    df["weather"] = df["weather"].fillna("missing")
    df["rating"] = df["driver_id"].map(art["rating_map"])      # new / unknown driver -> NaN -> imputed
    df["rating_missing"] = df["rating"].isna().astype(int)
    df["pickup_zone_type"] = df["pickup_zone"].map(art["zone_type"])
    df["dropoff_zone_type"] = df["dropoff_zone"].map(art["zone_type"])
    return df


def predict_proba(df, art=None):
    art = art or joblib.load(ARTIFACT)
    X = prepare(df, art)
    if len(X) == 0:
        return np.array([])
    return art["pipeline"].predict_proba(X[NUM + CAT])[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    df = pd.read_csv(a.input)
    p = np.clip(predict_proba(df), 0.0, 1.0)
    ids = df["trip_id"] if "trip_id" in df.columns else pd.Series(range(len(df)))
    pd.DataFrame({"trip_id": ids.values, "p_fail": p}).to_csv(a.output, index=False)


if __name__ == "__main__":
    main()
