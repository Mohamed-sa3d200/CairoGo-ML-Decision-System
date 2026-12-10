import unittest
import numpy as np
import pandas as pd

from src.models.predict import predict_requests


class TestPredictPipeline(unittest.TestCase):
    def setUp(self):
        self.zones = pd.read_csv("zones_lookup.csv")
        self.drivers = pd.read_csv("drivers_lookup.csv")

    def test_predict_schema_probabilities_and_unseen_values(self):
        requests = pd.DataFrame([
            {
                "trip_id": 1001,
                "customer_id": 999999,
                "driver_id": 5000,
                "request_ts": "2026-09-15 10:00:00",
                "pickup_zone": "Garden City",
                "dropoff_zone": "Maadi",
                "distance_km": 8.0,
                "surge_multiplier": 1.0,
                "est_fare": 75.0,
                "eta_estimate_min": 6.0,
                "weather": "clear",
                "payment_method": "card",
                "service_level": "economy",
            },
            {
                "trip_id": 1002,
                "customer_id": 888888,
                "driver_id": -1,  # unseen driver
                "request_ts": "2026-09-15 11:00:00",
                "pickup_zone": "Unknown_Zone",  # unseen category
                "dropoff_zone": "New Cairo",
                "distance_km": 0.0,  # zero distance edge case
                "surge_multiplier": 1.5,
                "est_fare": 12000.0,  # shifted unit
                "eta_estimate_min": np.nan,
                "weather": None,
                "payment_method": "crypto",  # unseen category
                "service_level": "vip",  # unseen category
            },
        ])
        out = predict_requests(requests, self.zones, self.drivers)
        self.assertEqual(list(out.columns), ["trip_id", "p_fail"])
        self.assertEqual(len(out), 2)
        self.assertTrue(np.isfinite(out["p_fail"]).all())
        self.assertTrue(out["p_fail"].between(0.0, 1.0).all())


if __name__ == "__main__":
    unittest.main()
