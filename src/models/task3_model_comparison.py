"""Task 3 - model comparison (same time split for every model).
Run from the repo root:  python task3_model_comparison.py <path_to_pack> 
Writes task3_results_fragment.json and task3_comparison.csv"""
import sys, json, warnings
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, "src/audit")
from clean import clean                       # Member 1's repairs (zone names, unit fix, leakage drop)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
warnings.filterwarnings("ignore")

PACK = Path(sys.argv[1] if len(sys.argv) > 1 else "../CairoGo_pack_v08")
trips = pd.read_csv(PACK/"trips.csv"); zones = pd.read_csv(PACK/"zones.csv"); drivers = pd.read_csv(PACK/"drivers.csv")
df = clean(trips, zones, drivers)
zt = dict(zip(zones.zone_name, zones.zone_type))
df["pickup_zone_type"] = df.pickup_zone.map(zt); df["dropoff_zone_type"] = df.dropoff_zone.map(zt)
df = df.sort_values("request_ts").reset_index(drop=True)

NUM = ["distance_km","surge_multiplier","est_fare","eta_estimate_min","rating","weather_missing","rating_missing"]
CAT = ["pickup_zone_type","dropoff_zone_type","weather","payment_method","service_level"]
cut = int(len(df)*0.8); train, valid = df.iloc[:cut], df.iloc[cut:]       # oldest 80% / newest 20%
Xtr, ytr, Xva, yva = train[NUM+CAT], train.request_failed, valid[NUM+CAT], valid.request_failed.values

def recall_at_15(y, p, ids):
    d = pd.DataFrame({"y": y, "p": p, "id": ids}).sort_values(["p","id"], ascending=[False, True])
    k = int(np.floor(0.15*len(d))); return float(d.y.iloc[:k].sum()/d.y.sum())
def cost(y, p, thr=0.2):
    fn = ((p < thr) & (y == 1)).sum(); fp = ((p >= thr) & (y == 0)).sum(); return float((4*fn+fp)/len(y))
def prep(scale):
    num = make_pipeline(SimpleImputer(strategy="median"), *( [StandardScaler()] if scale else [] ))
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)])

K = 25
models = {
 "logistic":     (LogisticRegression(max_iter=1000), True),
 "hgb":          (HistGradientBoostingClassifier(random_state=0), True),
 "knn_scaled":   (KNeighborsClassifier(n_neighbors=K), True),
 "knn_unscaled": (KNeighborsClassifier(n_neighbors=K), False),
 "mlp_scaled":   (MLPClassifier((64,32), early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, max_iter=300, random_state=0), True),
 "mlp_unscaled": (MLPClassifier((64,32), early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, max_iter=300, random_state=0), False),
}
rows = {}
for name, (m, scale) in models.items():
    p = make_pipeline(prep(scale), m).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    rows[name] = dict(auc=round(roc_auc_score(yva, p),4), recall_at_15=round(recall_at_15(yva, p, valid.trip_id.values),4),
                      brier=round(brier_score_loss(yva, p),4), cost=round(cost(yva, p),4))
tab = pd.DataFrame(rows).T; print(tab); tab.to_csv("task3_comparison.csv")

best_other = max(["logistic","hgb","knn_scaled"], key=lambda k: rows[k]["recall_at_15"])
nn_best = max(["mlp_scaled","mlp_unscaled"], key=lambda k: rows[k]["recall_at_15"])
gain_auc = rows[nn_best]["auc"]-rows[best_other]["auc"]; gain_rec = rows[nn_best]["recall_at_15"]-rows[best_other]["recall_at_15"]
deploy = bool(gain_rec > 0.02 and gain_auc > 0.01)      # "clearly better" = +0.02 recall and +0.01 AUC
frag = {
 "validation": {k: rows[k] for k in ["logistic","hgb","knn_scaled","mlp_scaled"]},
 "knn_scaling": {"k": K, "scaled": rows["knn_scaled"], "unscaled": rows["knn_unscaled"]},
 "nn_scaling": {"scaled": rows["mlp_scaled"], "unscaled": rows["mlp_unscaled"]},
 "nn_decision": {"deploy_nn": deploy, "best_other_model": best_other, "nn_variant": nn_best,
   "reason": f"{nn_best} recall@15 {rows[nn_best]['recall_at_15']} vs {best_other} {rows[best_other]['recall_at_15']} (AUC {rows[nn_best]['auc']} vs {rows[best_other]['auc']}); "
             + ("NN clearly better -> deploy." if deploy else "NN is not clearly better -> keep the tree model.")},
 "split": {"train_rows": len(train), "valid_rows": len(valid), "train_end": str(train.request_ts.max()), "valid_start": str(valid.request_ts.min())},
}
json.dump(frag, open("task3_results_fragment.json","w"), indent=2); print(json.dumps(frag["nn_decision"], indent=2))
