import unittest
import numpy as np
import pandas as pd

import policy


class TestDecisionPolicy(unittest.TestCase):
    def test_capacity_budget_and_loss(self):
        self.assertEqual(policy.capacity(20), 3)
        self.assertEqual(policy.capacity(6), 0)
        self.assertEqual(policy.budget(20), 60.0)

        req = pd.DataFrame([
            {"trip_id": 1, "customer_id": "100", "eta_estimate_min": 4.0},
            {"trip_id": 2, "customer_id": "200", "eta_estimate_min": 8.0},
            {"trip_id": 3, "customer_id": "unknown", "eta_estimate_min": np.nan},
        ])
        history = pd.Series([5, 30], index=["100", "200"])
        trips, loss = policy.est_loss(req, history)
        self.assertEqual(list(trips), [5.0, 30.0, 0.0])
        self.assertEqual(list(loss), [100.0, 200.0, 50.0])

        elig = policy.eligible(req, "REASSIGN_DRIVER")
        self.assertEqual(list(elig), [False, True, False])

    def test_proposed_respects_constraints_on_20_requests(self):
        n = 20
        req = pd.DataFrame({
            "trip_id": np.arange(9001, 9001 + n),
            "customer_id": [str(i) for i in range(n)],
            "eta_estimate_min": [8.0 if i % 2 == 0 else 3.0 for i in range(n)],
        })
        p = np.linspace(0.05, 0.90, n)
        loss = np.full(n, 150.0)
        actions = policy.proposed(req, p, loss)
        self.assertEqual(len(actions), n)
        policy.check(req, actions)
        self.assertLessEqual(sum(a != "NO_ACTION" for a in actions), policy.capacity(n))
        self.assertLessEqual(sum(policy.COST[a] for a in actions), policy.budget(n) + 1e-9)

    def test_small_batch_under_7_returns_no_action(self):
        req = pd.DataFrame({
            "trip_id": [1, 2, 3, 4, 5, 6],
            "customer_id": ["1", "2", "3", "4", "5", "6"],
            "eta_estimate_min": [10.0] * 6,
        })
        actions = policy.proposed(req, np.full(6, 0.95), np.full(6, 200.0))
        self.assertTrue((actions == "NO_ACTION").all())

    def test_check_raises_on_ineligible_reassign(self):
        req = pd.DataFrame([{"trip_id": 1, "eta_estimate_min": 3.0}])
        with self.assertRaises(SystemExit):
            policy.check(req, np.array(["REASSIGN_DRIVER"], dtype=object))


if __name__ == "__main__":
    unittest.main()
