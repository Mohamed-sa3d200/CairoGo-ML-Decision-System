"""CairoGo V4 decision policy  (contract: DECISION_NOTES.md)

    python policy.py --input requests.csv --predictions predictions.csv --output decisions.csv [--policy proposed] [--summary dashboard/summary.json]

  requests.csv     columns of holdout_inputs.csv (raw requests, any number of rows)
  predictions.csv  trip_id,p_fail  = the output of YOUR predict.py on the same requests
  decisions.csv    trip_id,action,p_fail,completed_trips,est_loss,est_benefit   (one row per request)

Reads only files next to this script: DECISION_RULES.json (copy it unchanged from the common zip) and
customer_history.csv (customer_id,completed_trips) that you build from trips.csv + recent_labelled.csv.
No network, no installs, no writes except --output / --summary. Must be deterministic.
"""
import argparse, json, math, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = json.load(open(os.path.join(HERE, "DECISION_RULES.json")))
ACTIONS = list(RULES["actions"])
COST = {a: RULES["actions"][a]["cost"] for a in ACTIONS}
EFF = {a: RULES["actions"][a]["effectiveness"] for a in ACTIONS}
PAID = [a for a in ACTIONS if a != "NO_ACTION"]                      # the three real actions
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]            # prices per EGP of budget tried by `proposed`


def capacity(n): return int(math.floor(RULES["capacity_share"] * n + 1e-9))      # complete - do not change
def budget(n): return RULES["budget_per_request"] * n                              # complete - do not change


def eligible(req, action):                                                         # complete - do not change
    if action == "REASSIGN_DRIVER":
        e = pd.to_numeric(req.eta_estimate_min, errors="coerce"); return (e.notna() & (e > 5)).to_numpy()
    return np.ones(len(req), dtype=bool)


def order(score, trip_id):                                                          # complete: published tie-break
    return np.lexsort((np.asarray(trip_id), -np.asarray(score)))


def est_loss(req, history):
    """Estimated failure loss in EGP for every request (see DECISION_RULES.json 'loss').
    Returns (completed_trips, est_loss) as two arrays, one value per request."""
    L = RULES["loss"]
    h = pd.Series(history)
    h.index = h.index.astype(str)                                  # compare ids as text so "12" and 12 match
    h = h[~h.index.duplicated(keep="first")]
    if "customer_id" in req.columns:
        ids = req["customer_id"].astype(str)
        trips = ids.map(h).fillna(0).to_numpy(float)               # unknown / missing customer = 0 completed trips
    else:
        trips = np.zeros(len(req))
    trips = np.maximum(trips, 0)
    loss = L["base_loss"] + L["per_completed_trip"] * np.minimum(trips, L["trip_cap"])
    return trips, loss.astype(float)


def eib(p, loss, action):
    """Estimated incremental benefit of one action: p_fail * effectiveness * loss - cost (NO_ACTION = 0)."""
    p = np.asarray(p, dtype=float); loss = np.asarray(loss, dtype=float)
    if action == "NO_ACTION":
        return np.zeros(len(p))
    return p * EFF[action] * loss - COST[action]


def no_action(req, p, loss): return np.array(["NO_ACTION"] * len(req), dtype=object)   # baseline 1 (complete)


def top_risk_contact(req, p, loss):
    """Baseline 2: the floor(15% N) highest p_fail requests get CONTACT_CUSTOMER, everything else NO_ACTION."""
    acts = np.array(["NO_ACTION"] * len(req), dtype=object)
    top = order(p, req.trip_id.to_numpy())[:capacity(len(req))]
    acts[top] = "CONTACT_CUSTOMER"
    return acts


def best_action(req, p, loss, lam=0.0):
    """For each request: the eligible action with the highest positive EIB - lam * cost (NO_ACTION if none).
    Returns (actions, score, benefit): score = EIB - lam*cost of the chosen action, benefit = its EIB (0 for NO_ACTION)."""
    n = len(req)
    act = np.array(["NO_ACTION"] * n, dtype=object)
    score = np.full(n, -np.inf)
    ben = np.zeros(n)
    for a in PAID:
        b = eib(p, loss, a)
        s = b - lam * COST[a]
        ok = eligible(req, a) & (b > 0) & (s > score)               # strict '>' : on a tie the cheaper action stays
        act[ok] = a; score[ok] = s[ok]; ben[ok] = b[ok]
    return act, score, ben


def _fill(req, act, score, ben):
    """Walk the candidates in published order (score desc, trip_id asc); take one only if capacity AND budget allow,
    otherwise skip it (no downgrade). Returns (actions, total estimated benefit of the taken ones)."""
    n = len(req)
    out = np.array(["NO_ACTION"] * n, dtype=object)
    cap, left, taken, total = capacity(n), budget(n), 0, 0.0
    cand = np.where(act != "NO_ACTION")[0]
    ids = req.trip_id.to_numpy()
    for i in cand[order(score[cand], ids[cand])]:
        if taken >= cap:
            break
        c = COST[act[i]]
        if c <= left + 1e-9:
            out[i] = act[i]; left -= c; taken += 1; total += ben[i]
    return out, total


def cost_aware(req, p, loss):
    """Baseline 3: each request's best positive-EIB action; take requests by that EIB (published order) until capacity;
    skip a request whose action no longer fits the remaining budget (no downgrade)."""
    act, score, ben = best_action(req, p, loss, lam=0.0)
    return _fill(req, act, score, ben)[0]


def proposed(req, p, loss):
    """YOUR policy: 'budget-price search'.
    For each price lam (EGP of benefit given up per EGP of cost) every request picks the action with the best
    EIB - lam*cost, and the candidates are taken in published order under capacity + budget. We build one plan per lam
    and keep the plan with the largest total estimated benefit. lam = 0 is exactly cost_aware, so the result is never
    worse than cost_aware (in estimated benefit); a larger lam makes cheaper actions (CONTACT / REASSIGN) win when the
    budget, not the capacity, is the limit. Deterministic: fixed lam grid, ties go to the smaller lam."""
    best_plan, best_total = None, -np.inf
    for lam in LAMBDAS:
        act, score, ben = best_action(req, p, loss, lam=lam)
        plan, total = _fill(req, act, score, ben)
        if total > best_total + 1e-12:
            best_plan, best_total = plan, total
    return best_plan


POLICIES = {"no_action": no_action, "top_risk_contact": top_risk_contact, "cost_aware": cost_aware, "proposed": proposed}


def check(req, actions):                                                              # complete - do not change
    a = pd.Series(actions, dtype=object); bad = []
    if not a.isin(ACTIONS).all(): bad.append("unknown action")
    for x in ACTIONS:
        if ((a == x).to_numpy() & ~eligible(req, x)).any(): bad.append(f"{x} used on an ineligible request")
    if (a != "NO_ACTION").sum() > capacity(len(req)): bad.append("over capacity")
    if sum(COST.get(x, 0) for x in a) > budget(len(req)) + 1e-9: bad.append("over budget")
    if bad: raise SystemExit("policy violates constraints: " + "; ".join(bad))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True); ap.add_argument("--policy", default="proposed", choices=list(POLICIES)); ap.add_argument("--summary")
    x = ap.parse_args()
    req = pd.read_csv(x.input).reset_index(drop=True); pr = pd.read_csv(x.predictions)
    p = req[["trip_id"]].merge(pr, on="trip_id", how="left").p_fail.to_numpy(float)
    if np.isnan(p).any() or not ((p >= 0) & (p <= 1)).all(): raise SystemExit("predictions must give a p_fail in [0,1] for every request")
    hist = pd.read_csv(os.path.join(HERE, "customer_history.csv")).set_index("customer_id").completed_trips
    trips, loss = est_loss(req, hist)
    actions = POLICIES[x.policy](req, p, loss); check(req, actions)
    ben = np.array([0.0 if a == "NO_ACTION" else float(eib([p[i]], [loss[i]], a)[0]) for i, a in enumerate(actions)])
    out = pd.DataFrame({"trip_id": req.trip_id, "action": actions, "p_fail": p, "completed_trips": trips.astype(int), "est_loss": loss, "est_benefit": ben.round(6)})
    out.to_csv(x.output, index=False)
    if x.summary:
        s = {"n_requests": int(len(out)), "capacity": capacity(len(out)), "budget": budget(len(out)),
             "n_actions": int((out.action != "NO_ACTION").sum()), "actions_by_type": {a: int((out.action == a).sum()) for a in ACTIONS},
             "total_cost": float(sum(COST[a] for a in out.action)), "est_benefit_total": round(float(out.est_benefit.sum()), 2),
             "note": "estimated benefit under published assumptions - simulated, not observed profit"}
        json.dump(s, open(x.summary, "w"), indent=1)


if __name__ == "__main__":
    main()
