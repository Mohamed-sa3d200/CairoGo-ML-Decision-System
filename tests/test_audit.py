import unittest
import numpy as np
import pandas as pd

from src.audit.clean import clean


class TestAuditClean(unittest.TestCase):
    def setUp(self):
        self.zones = pd.DataFrame([
            {"legacy_name": "Garden City", "zone_name": "Garden City District", "zone_type": "downtown"},
            {"legacy_name": "New Cairo", "zone_name": "New Cairo District", "zone_type": "new_city"},
            {"legacy_name": "Maadi", "zone_name": "Maadi", "zone_type": "midtown"},
        ])
        self.drivers = pd.DataFrame([
            {"driver_id": 5000, "rating_avg": 4.5},
            {"driver_id": 5001, "rating_avg": np.nan},
        ])

    def test_zone_normalization_leakage_and_missingness(self):
        requests = pd.DataFrame([
            {
                "trip_id": 1,
                "driver_id": 5000,
                "pickup_zone": "Garden City",
                "dropoff_zone": "New Cairo",
                "distance_km": 10.0,
                "est_fare": 90.0,
                "weather": None,
                "actual_trip_time_min": 25.0,
                "cancel_reason": None,
                "trip_rating": 5.0,
                "support_ticket_flag": 0,
            },
            {
                "trip_id": 2,
                "driver_id": 9999,
                "pickup_zone": "Maadi",
                "dropoff_zone": "Garden City",
                "distance_km": 5.0,
                "est_fare": 5000.0,  # shifted x100 (1000 EGP/km > 100)
                "weather": "clear",
                "actual_trip_time_min": np.nan,
                "cancel_reason": "driver_rejected",
                "trip_rating": np.nan,
                "support_ticket_flag": 1,
            },
        ])
        out = clean(requests, self.zones, self.drivers)
        self.assertEqual(len(out), 2)
        self.assertEqual(out.loc[0, "pickup_zone"], "Garden City District")
        self.assertEqual(out.loc[0, "dropoff_zone"], "New Cairo District")
        self.assertAlmostEqual(out.loc[0, "est_fare"], 90.0)
        self.assertAlmostEqual(out.loc[1, "est_fare"], 50.0)
        for col in ["actual_trip_time_min", "cancel_reason", "trip_rating", "support_ticket_flag"]:
            self.assertNotIn(col, out.columns)
        self.assertEqual(out.loc[0, "weather"], "missing")
        self.assertEqual(out.loc[0, "weather_missing"], 1)
        self.assertEqual(out.loc[1, "weather_missing"], 0)
        self.assertEqual(out.loc[0, "rating_missing"], 0)
        self.assertEqual(out.loc[1, "rating_missing"], 1)

    def test_zero_and_missing_distance_safe(self):
        requests = pd.DataFrame([
            {
                "trip_id": 10,
                "driver_id": 5000,
                "pickup_zone": "Maadi",
                "dropoff_zone": "Maadi",
                "distance_km": 0.0,
                "est_fare": 50.0,
                "weather": "clear",
            },
            {
                "trip_id": 11,
                "driver_id": 5001,
                "pickup_zone": "Maadi",
                "dropoff_zone": "Maadi",
                "distance_km": np.nan,
                "est_fare": 60.0,
                "weather": "rain",
            },
        ])
        out = clean(requests, self.zones, self.drivers)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out.loc[0, "est_fare"], 50.0)
        self.assertAlmostEqual(out.loc[1, "est_fare"], 60.0)


if __name__ == "__main__":
    unittest.main()
