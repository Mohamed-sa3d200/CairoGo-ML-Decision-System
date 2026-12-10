from pathlib import Path
import sys
import pandas as pd

from src.models.predict import predict_requests

PACK = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "CairoGo_pack_v08"

holdout = pd.read_csv(PACK / "holdout_inputs.csv")
zones = pd.read_csv(PACK / "zones.csv")
drivers = pd.read_csv(PACK / "drivers.csv")

predictions = predict_requests(holdout, zones, drivers)

member2 = pd.read_csv("notebooks/holdout_predictions.csv")

comparison = predictions.merge(
    member2,
    on="trip_id",
    suffixes=("_ours", "_member2"),
    validate="one_to_one"
)

mae = (
    comparison["p_fail_ours"] -
    comparison["p_fail_member2"]
).abs().mean()

print("Number of predictions:", len(predictions))
print("Average p_fail:", predictions["p_fail"].mean())
print("All probabilities valid:",
      predictions["p_fail"].between(0, 1).all())
print("Mean absolute difference:", mae)
print("Difference requirement <= 0.02:", mae <= 0.02)