
from src.audit.clean import clean


def prepare_features(requests, zones, drivers):
    """
    Apply shared cleaning and feature engineering
    to incoming CairoGo requests.
    """

    df = clean(requests, zones, drivers)

    zone_type_map = dict(
        zip(zones["zone_name"], zones["zone_type"])
    )

    df["pickup_zone_type"] = df["pickup_zone"].map(zone_type_map)
    df["dropoff_zone_type"] = df["dropoff_zone"].map(zone_type_map)

    return df
