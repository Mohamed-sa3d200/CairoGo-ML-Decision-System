"""Build customer_history.csv (customer_id,completed_trips) for policy.py.
python build_history.py <your_CairoGo_pack_folder>
completed_trips = number of requests of that customer with request_failed == 0 in trips.csv + recent_labelled.csv.

Optional (for validation experiments only, so the history never contains the outcomes you are scoring):
python build_history.py <pack> --trips-only --output history_trips_only.csv
"""
import argparse, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--trips-only", action="store_true", help="use trips.csv only (for validation on recent_labelled.csv)")
ap.add_argument("--output", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "customer_history.csv"))
x = ap.parse_args()

files = ["trips.csv"] if x.trips_only else ["trips.csv", "recent_labelled.csv"]
frames = [pd.read_csv(os.path.join(x.pack, f), usecols=["customer_id", "request_failed"]) for f in files]
df = pd.concat(frames, ignore_index=True)

ok = df[(df["request_failed"] == 0) & df["customer_id"].notna()]
hist = ok.groupby("customer_id").size().rename("completed_trips").reset_index().sort_values("customer_id")
hist.to_csv(x.output, index=False)
print("wrote", os.path.basename(x.output), "-", len(hist), "customers")
