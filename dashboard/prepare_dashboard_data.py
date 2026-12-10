"""Prepare the extra numbers the dashboard needs (baselines + segment table) -> dashboard/dashboard_data.json

Run from the team root, AFTER decisions.csv exists:
    python dashboard/prepare_dashboard_data.py <your_CairoGo_pack_folder>

It re-runs the four policies on the public holdout using the p_fail that is already inside decisions.csv
(so it always matches your submitted decisions), and builds the segment table if segments.csv exists.
"""
import json, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import policy  # noqa: E402  (reads DECISION_RULES.json next to it)

pack = sys.argv[1]
req = pd.read_csv(os.path.join(pack, "holdout_inputs.csv")).reset_index(drop=True)
dec = pd.read_csv(os.path.join(ROOT, "decisions.csv"))
p = req[["trip_id"]].merge(dec[["trip_id", "p_fail"]], on="trip_id", how="left").p_fail.to_numpy(float)
if np.isnan(p).any():
    raise SystemExit("decisions.csv does not contain every trip_id of holdout_inputs.csv")

hist = pd.read_csv(os.path.join(ROOT, "customer_history.csv")).set_index("customer_id").completed_trips
trips, loss = policy.est_loss(req, hist)

out, plans = {"baselines": {}}, {}
for name, fn in policy.POLICIES.items():
    acts = fn(req, p, loss)
    policy.check(req, acts)
    ben = sum(float(policy.eib([p[i]], [loss[i]], a)[0]) for i, a in enumerate(acts) if a != "NO_ACTION")
    out["baselines"][name] = {"est_benefit": round(ben, 2),
                              "n_actions": int((acts != "NO_ACTION").sum()),
                              "total_cost": float(sum(policy.COST[a] for a in acts))}
    plans[name] = acts

# segment table (needs segments.csv from the segmentation part)
seg_path = os.path.join(ROOT, "segments.csv")
if os.path.exists(seg_path):
    seg = pd.read_csv(seg_path)
    id_col = "customer_id" if "customer_id" in seg.columns else seg.columns[0]
    cands = [c for c in seg.columns if c != id_col and ("cluster" in c.lower() or "segment" in c.lower())]
    cl_col = cands[0] if cands else [c for c in seg.columns if c != id_col][-1]
    m = dict(zip(seg[id_col].astype(str), seg[cl_col]))
    cluster = req["customer_id"].astype(str).map(m).fillna(-1).astype(int) if "customer_id" in req.columns else pd.Series(-1, index=req.index)
    t = pd.DataFrame({"cluster": cluster, "est_loss": loss, "acted": plans["proposed"] != "NO_ACTION"})
    g = t.groupby("cluster").agg(n_requests=("est_loss", "size"), mean_est_loss=("est_loss", "mean"), share_actioned=("acted", "mean")).reset_index()
    out["segment_table"] = [{"cluster": int(r.cluster), "n_requests": int(r.n_requests),
                             "mean_est_loss": round(float(r.mean_est_loss), 2),
                             "share_actioned": round(float(r.share_actioned), 4)} for r in g.itertuples()]
else:
    print("note: segments.csv not found - segment table skipped (run again when you have it)")

json.dump(out, open(os.path.join(ROOT, "dashboard", "dashboard_data.json"), "w"), indent=1)

# the part of results.json -> decision that comes from this script (names exactly as in RESULTS_SCHEMA.md)
summ = json.load(open(os.path.join(ROOT, "dashboard", "summary.json")))
frag = {"decision": {
    "rules_version": "V4",
    "policy_name": "lambda_price_search",
    "public_holdout": {
        "n_requests": int(summ["n_requests"]), "capacity": int(summ["capacity"]), "budget": float(summ["budget"]),
        "n_actions": int(summ["n_actions"]), "total_cost": float(summ["total_cost"]),
        "est_benefit": {k: float(v["est_benefit"]) for k, v in out["baselines"].items()}}}}
if "segment_table" in out:
    frag["decision"]["segments_analysis"] = {"segment_table": out["segment_table"]}
json.dump(frag, open(os.path.join(ROOT, "dashboard", "decision_member5_fragment.json"), "w"), indent=1)
print("wrote dashboard/decision_member5_fragment.json  (give this to whoever builds results.json)")
print("wrote dashboard/dashboard_data.json")
for k, v in out["baselines"].items():
    print(f"  {k:18s} est_benefit={v['est_benefit']:>10}  actions={v['n_actions']}  cost={v['total_cost']}")
