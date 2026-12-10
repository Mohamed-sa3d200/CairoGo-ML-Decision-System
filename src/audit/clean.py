import pandas as pd

def clean(requests, zones, drivers):
    df = requests.copy()

    old_to_new = dict(zip(zones["legacy_name"], zones["zone_name"]))
    df["pickup_zone"] = df["pickup_zone"].replace(old_to_new)
    df["dropoff_zone"] = df["dropoff_zone"].replace(old_to_new)

    df_fare_per_km = df["est_fare"] / df["distance_km"].replace(0, float("nan"))
    shifted = df_fare_per_km > 100
    df.loc[shifted, "est_fare"] = df.loc[shifted, "est_fare"] / 100

    leakage_columns = ["actual_trip_time_min", "cancel_reason", "trip_rating", "support_ticket_flag"]
    df = df.drop(columns=leakage_columns, errors="ignore")

    df["weather_missing"] = df["weather"].isna().astype(int)
    df["weather"] = df["weather"].fillna("missing")
    rating_map = dict(zip(drivers["driver_id"], drivers["rating_avg"]))
    df["rating"] = df["driver_id"].map(rating_map)
    df["rating_missing"] = df["rating"].isna().astype(int)

    return df
