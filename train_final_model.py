"""Builds model.joblib, holdout_predictions.csv, validation_predictions.csv and the Member-2 results fragment.
Run from the repo root with the leader's pack:  python train_final_model.py <path_to_pack>
IMPORTANT: run it with scikit-learn 1.8.0 (the version named in PREDICT_CONTRACT.md) so predict.py can load the model."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, joblib, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve
import predict as P

PACK = Path(sys.argv[1] if len(sys.argv) > 1 else "../CairoGo_pack_v08")
trips = pd.read_csv(PACK/"trips.csv"); recent = pd.read_csv(PACK/"recent_labelled.csv")
holdout = pd.read_csv(PACK/"holdout_inputs.csv"); zones = pd.read_csv(PACK/"zones.csv"); drivers = pd.read_csv(PACK/"drivers.csv")

art = {"zone_rename": dict(zip(zones.legacy_name, zones.zone_name)),
       "zone_type": dict(zip(zones.zone_name, zones.zone_type)),
       "rating_map": {int(k): v for k, v in zip(drivers.driver_id, drivers.rating_avg)},
       "sklearn_version": sklearn.__version__}

def new_pipeline():
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), P.NUM),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), P.CAT)])
    return make_pipeline(pre, HistGradientBoostingClassifier(random_state=0))

def recall_at_15(y, p, ids):
    d = pd.DataFrame({"y": y, "p": p, "id": ids}).sort_values(["p", "id"], ascending=[False, True])
    k = int(np.floor(0.15*len(d))); return float(d.y.iloc[:k].sum()/d.y.sum())

# ---- 1) validation run (oldest 80% -> newest 20%) : validation predictions + calibration
T = P.prepare(trips, art).sort_values("request_ts").reset_index(drop=True)
cut = int(len(T)*0.8); tr, va = T.iloc[:cut], T.iloc[cut:]
val_pipe = new_pipeline().fit(tr[P.NUM+P.CAT], tr.request_failed)
pv = val_pipe.predict_proba(va[P.NUM+P.CAT])[:, 1]
pd.DataFrame({"trip_id": va.trip_id.values, "customer_id": va.customer_id.values, "request_failed": va.request_failed.values,
              "p_fail": pv, "pickup_zone_type": va.pickup_zone_type.values}).to_csv("validation_predictions.csv", index=False)
frac_pos, mean_pred = calibration_curve(va.request_failed, pv, n_bins=10, strategy="quantile")

# ---- 2) final model on all labelled trips, saved with the lookups
final = new_pipeline().fit(T[P.NUM+P.CAT], T.request_failed)
art["pipeline"] = final
joblib.dump(art, "model.joblib")

# ---- 3) holdout predictions THROUGH predict.py (so the file and the script agree)
art_loaded = joblib.load("model.joblib")
ph = np.clip(P.predict_proba(holdout, art_loaded), 0, 1)
pd.DataFrame({"trip_id": holdout.trip_id, "p_fail": ph}).to_csv("holdout_predictions.csv", index=False)

# ---- 4) self-reported holdout recall: final model on recent_labelled (never seen in training)
pr = P.predict_proba(recent, art_loaded)
self_rec = recall_at_15(recent.request_failed.values, pr, recent.trip_id.values)

frag = {"self_reported_holdout_recall": round(self_rec, 4),
        "calibration": {"brier_validation": round(brier_score_loss(va.request_failed, pv), 4),
                        "auc_validation": round(roc_auc_score(va.request_failed, pv), 4),
                        "recall_at_15_validation": round(recall_at_15(va.request_failed.values, pv, va.trip_id.values), 4),
                        "mean_predicted_per_bin": [round(x, 4) for x in mean_pred],
                        "observed_failure_rate_per_bin": [round(x, 4) for x in frac_pos],
                        "bins": "10 quantile bins on the validation split"},
        "final_model": "HistGradientBoostingClassifier(random_state=0) in a Pipeline, trained on all of trips.csv"}
json.dump(frag, open("results_member2_fragment.json", "w"), indent=2); print(json.dumps(frag, indent=2))
