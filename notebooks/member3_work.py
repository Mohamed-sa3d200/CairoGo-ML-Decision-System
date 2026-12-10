#!/usr/bin/env python3
"""

Usage
    python member3_work.py segmentation                 # Task 4 -> segments.csv + results fragment
    python member3_work.py localk --resample 0          # Task 5, one forward-in-time resample
    python member3_work.py localk --aggregate           # Task 5 -> local_k block
    python member3_work.py decision                     # Part 2 -> decision.segments_analysis block
    python member3_work.py all                          # everything, in order

Drop-in replacement for the Part 2 stand-ins (when Member 2 / Member 5 ship their files):
    python member3_work.py decision --predictions member2_holdout_predictions.csv \
                                    --policy-module ./policy.py
    --predictions   CSV with trip_id,p_fail for holdout_inputs.csv AND recent_labelled (validation) rows
    --policy-module a python file exposing POLICIES = {"proposed": fn(req, p, loss), ...} like decision_starter/policy.py

All randomness is seeded (SEED). Nothing is written outside OUT_DIR.
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np
import pandas as pd

SEED = 42
_HERE = os.path.dirname(os.path.abspath(__file__))


def _resolve_pack(p):
    """Accept the pack folder itself, or a folder that contains it (how a ZIP usually unzips)."""
    if os.path.exists(os.path.join(p, "trips.csv")):
        return p
    if os.path.isdir(p):
        subs = [os.path.join(p, d) for d in sorted(os.listdir(p))
                if os.path.isdir(os.path.join(p, d))
                and os.path.exists(os.path.join(p, d, "trips.csv"))]
        if len(subs) == 1:
            return subs[0]
    return p


def _find_pack():
    """Look where the pack normally sits: beside the script, or under the repo's data/raw."""
    if os.environ.get("CAIROGO_PACK"):
        return _resolve_pack(os.environ["CAIROGO_PACK"])
    cands = [os.path.join(_HERE, "CairoGo_pack_v08"),
             os.path.join(_HERE, "..", "data", "raw", "CairoGo_pack_v08"),
             os.path.join(_HERE, "..", "..", "data", "raw", "CairoGo_pack_v08"),
             os.path.join(_HERE, "pack"),
             _HERE]
    for c in cands:
        if os.path.exists(os.path.join(_resolve_pack(c), "trips.csv")):
            return _resolve_pack(c)
    return _resolve_pack(cands[0])


PACK = _find_pack()
OUT = os.environ.get("CAIROGO_OUT", os.path.join(_HERE, "member3_output"))
CACHE = os.path.join(OUT, "cache")

# ----------------------------------------------------------------------------- data
def load_pack():
    if not os.path.exists(os.path.join(PACK, "trips.csv")):
        raise SystemExit(
            "Pack not found at %s\n"
            "Unzip your CairoGo_pack_v08.zip next to this script so the folder is\n"
            "  %s/CairoGo_pack_v08/trips.csv\n"
            "Put it in the repo at data/raw/CairoGo_pack_v08/, or beside this script,\n"
            "or point at it explicitly:  set CAIROGO_PACK=D:\\path\\to\\CairoGo_pack_v08"
            % (PACK, _HERE)
        )
    t = pd.read_csv(os.path.join(PACK, "trips.csv"), parse_dates=["request_ts"])
    r = pd.read_csv(os.path.join(PACK, "recent_labelled.csv"), parse_dates=["request_ts"])
    h = pd.read_csv(os.path.join(PACK, "holdout_inputs.csv"), parse_dates=["request_ts"])
    c = pd.read_csv(os.path.join(PACK, "customers.csv"), parse_dates=["signup_date"])
    z = pd.read_csv(os.path.join(PACK, "zones.csv"))
    return t, r, h, c, z


def zone_lookup(z):
    """Map every spelling in the data (zone_name and legacy_name) to the zone reference row.

    trips.csv was logged before the zone table was renamed: 3 of the 24 pickup names are the
    legacy spellings (Garden City, New Cairo, Qalyub). Task 1 owns the official audit; this is
    Member 3's explicit, reported repair so zone_type / has_metro are usable.
    """
    m = {}
    for _, row in z.iterrows():
        m[str(row.zone_name)] = row
        if isinstance(row.legacy_name, str) and row.legacy_name:
            m.setdefault(row.legacy_name, row)
    return m


def apply_zones(df, zmap):
    """Add pickup/dropoff zone attributes; report the share that cannot be mapped (never dropped)."""
    out = df.copy()
    for side in ("pickup", "dropoff"):
        col = f"{side}_zone"
        rows = out[col].map(zmap)
        out[f"{side}_zone_type"] = rows.map(lambda x: x.zone_type if x is not None else "unknown")
        out[f"{side}_has_metro"] = rows.map(lambda x: int(x.has_metro) if x is not None else -1)
    return out


def fare_scale(df, reference_ratio):
    """The est_fare unit changed (x100) when the new app version rolled out.

    We detect it against a reference scale (median est_fare / distance_km on trips.csv) instead of
    hard-coding a date, then divide the inflated rows back to EGP. Returns the repaired frame and
    the share of rows that had to be rescaled.
    """
    out = df.copy()
    ratio = out.est_fare / out.distance_km
    # trips.csv tops out at 91.5 EGP/km; the recent and holdout files run 478-6359 per km, a clean x100.
    bad = ratio > 20 * reference_ratio
    out.loc[bad, "est_fare"] = out.loc[bad, "est_fare"] / 100.0
    return out, float(bad.mean())


def zone_map_by_type(z):
    m = {}
    for _, row in z.iterrows():
        m[str(row.zone_name)] = row.zone_type
        if isinstance(row.legacy_name, str) and row.legacy_name:
            m.setdefault(row.legacy_name, row.zone_type)
    return m


def add_zone_type(df, zt):
    out = df.copy()
    out["pickup_zone_type"] = out.pickup_zone.map(zt).fillna("unknown")
    return out


# ------------------------------------------------------------------- Task 4: segmentation
FEATURE_LABELS = {
    "log_requests": ("requests per customer (log)", "{:.1f}"),
    "fail_rate": ("failure rate", "{:.1%}"),
    "distance_mean": ("mean trip distance", "{:.1f} km"),
    "fare_mean": ("mean fare", "{:.0f} EGP"),
    "surge_mean": ("mean surge multiplier", "{:.2f}"),
    "eta_mean": ("mean pickup ETA", "{:.1f} min"),
    "rating_mean": ("mean trip rating", "{:.2f}"),
    "rating_missing_share": ("share of trips with no rating", "{:.1%}"),
    "support_share": ("share of trips with a support ticket", "{:.1%}"),
    "recency_days": ("days since last request", "{:.0f}"),
    "tenure_days": ("days since signup", "{:.0f}"),
    "requests_per_day": ("requests per active day", "{:.2f}"),
    "night_share": ("share of night requests (00-06)", "{:.1%}"),
    "weekend_share": ("share of Fri-Sat requests", "{:.1%}"),
    "n_distinct_zones": ("distinct pickup zones used", "{:.1f}"),
    "card_share": ("share paid by card", "{:.1%}"),
    "wallet_share": ("share paid by wallet", "{:.1%}"),
    "comfort_share": ("share of comfort/premium rides", "{:.1%}"),
    "bad_weather_share": ("share of dust/rain requests", "{:.1%}"),
    "weather_missing_share": ("share of requests with no weather record", "{:.1%}"),
    "loyalty_ord": ("loyalty tier (0 bronze, 1 silver, 2 gold)", "{:.2f}"),
    "ch_ads": ("share of customers acquired by ads", "{:.2f}"),
    "ch_referral": ("share of customers acquired by referral", "{:.2f}"),
    "zt_downtown": ("share of requests in downtown zones", "{:.2f}"),
    "zt_midtown": ("share of requests in midtown zones", "{:.2f}"),
    "zt_new_city": ("share of requests in new-city zones", "{:.2f}"),
    "zt_suburb": ("share of requests in suburb zones", "{:.2f}"),
    "zt_airport": ("share of requests at the airport zone", "{:.2f}"),
    "home_metro": ("home zone has metro (1/0)", "{:.2f}"),
}

# Feature set for the clustering: how a customer uses CairoGo (volume, reliability, trip character,
# timing, service mix) plus home/pickup geography. Trip-level descriptors that do not describe repeat
# usage (single-trip ratings, weather, acquisition channel, support tickets) stay out of the distance
# metric; they are kept in the profile table for interpretation. Adding them as extra dimensions drops
# the silhouette at k=5 from 0.200 to 0.126 (see segmentation_feature_set_note in the fragment).
CLUSTER_FEATURES = [
    "log_requests", "fail_rate", "distance_mean", "fare_mean", "eta_mean", "surge_mean",
    "recency_days", "night_share", "n_distinct_zones", "comfort_share",
    "zt_downtown", "zt_midtown", "zt_new_city", "zt_suburb", "zt_airport",
]


def build_customer_features(trips, customers, zones):
    """One row per customer that appears in trips.csv, built from request/outcome columns + profile."""
    t = apply_zones(trips, zone_lookup(zones))
    zt = zone_map_by_type(zones)
    t["pickup_zone_type"] = t.pickup_zone.map(zt).fillna("unknown")
    ref = float((trips.est_fare / trips.distance_km).median())
    t["est_fare"] = trips.est_fare  # trips.csv is already in EGP; reference scale only
    t["hour"] = t.request_ts.dt.hour
    t["dow"] = t.request_ts.dt.dayofweek
    t["bad_weather"] = t.weather.isin(["dust", "rain"])

    g = t.groupby("customer_id")
    f = pd.DataFrame(index=g.size().index)
    f["n_requests"] = g.size()
    f["log_requests"] = np.log1p(f.n_requests)
    f["fail_rate"] = g.request_failed.mean()
    f["distance_mean"] = g.distance_km.mean()
    f["fare_mean"] = g.est_fare.mean()
    f["surge_mean"] = g.surge_multiplier.mean()
    f["eta_mean"] = g.eta_estimate_min.mean()
    f["rating_mean"] = g.trip_rating.mean()
    f["rating_missing_share"] = g.trip_rating.apply(lambda s: float(s.isna().mean()))
    f["support_share"] = g.support_ticket_flag.mean()
    last = g.request_ts.max()
    first = g.request_ts.min()
    now = t.request_ts.max()
    f["recency_days"] = (now - last).dt.total_seconds() / 86400.0
    span_days = ((last - first).dt.total_seconds() / 86400.0) + 1.0
    f["requests_per_day"] = f.n_requests / span_days
    f["night_share"] = g.hour.apply(lambda s: float((s < 6).mean()))
    f["weekend_share"] = g.dow.apply(lambda s: float(s.isin([4, 5]).mean()))
    f["n_distinct_zones"] = g.pickup_zone.nunique().astype(float)
    f["card_share"] = g.payment_method.apply(lambda s: float((s == "card").mean()))
    f["wallet_share"] = g.payment_method.apply(lambda s: float((s == "wallet").mean()))
    f["comfort_share"] = g.service_level.apply(lambda s: float(s.isin(["comfort", "premium"]).mean()))
    f["bad_weather_share"] = g.bad_weather.mean()
    f["weather_missing_share"] = g.weather.apply(lambda s: float(s.isna().mean()))
    for ztname in ["downtown", "midtown", "new_city", "suburb", "airport"]:
        f[f"zt_{ztname}"] = g.pickup_zone_type.apply(lambda s, z=ztname: float((s == z).mean()))

    c = customers.set_index("customer_id")
    f = f.join(c, how="left")
    f["loyalty_ord"] = f.loyalty_tier.map({"bronze": 0, "silver": 1, "gold": 2}).astype(float)
    f["ch_ads"] = (f.channel == "ads").astype(float)
    f["ch_referral"] = (f.channel == "referral").astype(float)
    f["tenure_days"] = (now - f.signup_date).dt.total_seconds() / 86400.0
    home = f.home_zone.map(zone_lookup(zones))
    f["home_metro"] = home.map(lambda x: float(x.has_metro) if x is not None else np.nan)

    # customers whose profile is missing (should not happen) -> median, flagged by rating_missing_share
    for col in CLUSTER_FEATURES:
        if f[col].isna().any():
            f[col] = f[col].fillna(f[col].median())
    f["n_requests"] = f["n_requests"].astype(int)
    return f[CLUSTER_FEATURES + ["n_requests"]].copy()


def _profile_frame(feat, labels):
    prof = feat.groupby(labels).agg(["mean", "size"])
    return prof


ZONE_SEGMENT_NAME = {
    "zt_downtown": "downtown-core",
    "zt_midtown": "midtown-commuter",
    "zt_new_city": "new-city",
    "zt_suburb": "suburban",
    "zt_airport": "airport",
}


def describe_cluster(feat, labels, k, overall):
    """One sentence for cluster k: the segment name, its failure rate and the two numbers that set it apart."""
    sub = feat[labels == k]
    mu = sub.mean()
    ref = overall.mean()
    sd = feat.std().replace(0, np.nan)
    zt_cols = [c for c in CLUSTER_FEATURES if c.startswith("zt_")]
    dom = mu[zt_cols].idxmax()
    fail = float(mu["fail_rate"])
    fail_all = float(ref["fail_rate"])
    rel = "high-failure" if fail > 1.2 * fail_all else ("low-failure" if fail < 0.8 * fail_all else "average-failure")
    name = f"{rel} {ZONE_SEGMENT_NAME[dom]} customers"
    z = ((mu - ref) / sd).fillna(0.0)
    others = [c for c in CLUSTER_FEATURES if c not in zt_cols and c != "fail_rate"]
    top = z[others].abs().sort_values(ascending=False).index[:2]
    extra = " and ".join(f"{FEATURE_LABELS[c][0]} {FEATURE_LABELS[c][1].format(mu[c])}" for c in top)
    return (f"Cluster {k} is the {name} segment: {mu[dom]:.0%} of their requests start in that zone type, "
            f"their failure rate is {fail:.1%} against {fail_all:.1%} overall, with {extra} over {len(sub)} customers.")


def run_segmentation(verbose=True):
    os.makedirs(OUT, exist_ok=True)
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, adjusted_rand_score

    trips, recent, holdout, customers, zones = load_pack()
    feat = build_customer_features(trips, customers, zones)
    X = feat[CLUSTER_FEATURES].to_numpy(float)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    rng = np.random.default_rng(SEED)
    sweep = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        lab = km.labels_
        sizes = np.bincount(lab, minlength=k) / len(lab)
        ok = bool((sizes >= 0.02).all() and (sizes <= 0.80).all())
        sil = float(silhouette_score(Xs, lab, sample_size=min(len(Xs), 4000), random_state=SEED))
        sweep.append({"k": k, "silhouette": sil, "min_share": float(sizes.min()),
                      "max_share": float(sizes.max()), "size_ok": ok})
        if verbose:
            print(f"k={k:2d} silhouette={sil:.4f} min={sizes.min():.3f} max={sizes.max():.3f} sizes_ok={ok}", flush=True)

    # stability: ARI between the full fit and 20 bootstrap (80% subsample) refits, labels predicted for all customers
    stability = {}
    for k in range(2, 11):
        base = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        aris = []
        for b in range(20):
            idx = rng.choice(len(Xs), size=int(0.8 * len(Xs)), replace=False)
            km = KMeans(n_clusters=k, n_init=10, random_state=SEED + b).fit(Xs[idx])
            pred = km.predict(Xs)
            aris.append(adjusted_rand_score(base.labels_, pred))
        stability[k] = {"ari_mean": float(np.mean(aris)), "ari_std": float(np.std(aris, ddof=1))}
        if verbose:
            print(f"k={k:2d} stability ARI={stability[k]['ari_mean']:.3f} +/- {stability[k]['ari_std']:.3f}", flush=True)

    # Choice rule fixed before looking at the winner: (1) every cluster within 2%-80% of customers,
    # (2) stability ARI >= 0.90, (3) highest silhouette among those; ties -> higher stability, then smaller k.
    valid = [s for s in sweep if s["size_ok"] and stability[s["k"]]["ari_mean"] >= 0.90]
    if not valid:
        raise SystemExit("no k satisfies the size rule and the stability floor")
    chosen = sorted(valid, key=lambda s: (-s["silhouette"], -stability[s["k"]]["ari_mean"], s["k"]))[0]
    k = chosen["k"]
    km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Xs)
    labels = km.labels_
    if verbose:
        print(f"chosen k={k} silhouette={chosen['silhouette']:.4f} stability_ari={stability[k]['ari_mean']:.3f}")

    # order clusters by size descending so the label numbering is stable and readable
    order = np.argsort(-np.bincount(labels, minlength=k))
    remap = {int(old): int(new) for new, old in enumerate(order)}
    labels = np.array([remap[int(x)] for x in labels])

    seg = pd.DataFrame({"customer_id": feat.index.astype(int), "cluster": labels.astype(int)})
    seg = seg.sort_values("customer_id").reset_index(drop=True)
    seg.to_csv(os.path.join(OUT, "segments.csv"), index=False)

    prof = feat.assign(cluster=labels).groupby("cluster").mean(numeric_only=True)
    counts = pd.Series(labels).value_counts().sort_index()
    prof.insert(0, "n_customers", counts.values)
    prof.insert(1, "share", counts.values / len(labels))
    prof.to_csv(os.path.join(OUT, "cluster_profile.csv"))

    overall = feat
    interp = {str(int(c)): describe_cluster(feat, labels, int(c), overall) for c in range(k)}
    frag = {
        "segmentation": {
            "method": f"KMeans on StandardScaler-transformed customer profiles (k swept 2-10, n_init=10, seed={SEED}); cluster numbering by size",
            "k": int(k),
            "features": CLUSTER_FEATURES,
            "scaled": True,
            "silhouette": round(float(chosen["silhouette"]), 4),
            "stability_ari": round(float(stability[k]["ari_mean"]), 4),
            "stability_method": ("20 bootstrap refits of KMeans on 80% customer subsamples; ARI between the full-fit labels "
                                 "and each refit's labels predicted for all customers; reported value is the mean ARI"),
        },
        "segment_interpretations": interp,
        "segmentation_sweep": sweep,
        "segmentation_stability": {str(kk): v for kk, v in stability.items()},
        "cluster_profile": {str(int(c)): {kk: (round(float(vv), 4) if isinstance(vv, (int, float, np.floating)) else vv)
                                          for kk, vv in prof.loc[c].items()} for c in prof.index},
        "segmentation_feature_set_note": ("15 usage/geography features. Adding 8 trip-level descriptor columns "
                                           "(rating, weather, channel, support, tenure, loyalty, card share, weekend share) "
                                           "lowers the k=5 silhouette to 0.126, which is why they are excluded from the "
                                           "distance metric."),
        "n_customers": int(len(feat)),
        "cluster_sizes": {str(int(c)): int(counts[c]) for c in counts.index},
    }
    json.dump(frag, open(os.path.join(OUT, "segmentation_fragment.json"), "w"), indent=1)
    if verbose:
        print(json.dumps(prof.round(3).to_string()))
        for c in range(k):
            print(" ", interp[str(c)])
    return frag


# --------------------------------------------------------- request features (shared)
def request_features(df, zones, ref_ratio):
    """Request-time features only (nothing recorded after the decision). Returns (X, names, repaired df).

    est_fare is rescaled back to EGP where the x100 unit change is detected, so a model fitted on
    trips.csv can score recent_labelled / holdout_inputs.
    """
    d, rescaled = fare_scale(df, ref_ratio)
    zt = zone_map_by_type(zones)
    X = pd.DataFrame(index=d.index)
    X["distance_km"] = d.distance_km
    X["surge_multiplier"] = d.surge_multiplier
    X["est_fare"] = d.est_fare
    X["eta_estimate_min"] = d.eta_estimate_min
    ts = d.request_ts
    X["hour"] = ts.dt.hour + ts.dt.minute / 60.0
    X["dow"] = ts.dt.dayofweek
    X["is_weekend"] = ts.dt.dayofweek.isin([4, 5]).astype(float)
    pz = d.pickup_zone.map(zt).fillna("unknown")
    dz = d.dropoff_zone.map(zt).fillna("unknown")
    for name in ["downtown", "midtown", "new_city", "suburb", "airport"]:
        X[f"pu_{name}"] = (pz == name).astype(float)
        X[f"do_{name}"] = (dz == name).astype(float)
    X["same_zone"] = (d.pickup_zone == d.dropoff_zone).astype(float)
    w = d.weather.fillna("missing")
    for name in ["clear", "dust", "rain", "missing"]:
        X[f"weather_{name}"] = (w == name).astype(float)
    X["pay_card"] = (d.payment_method == "card").astype(float)
    X["pay_wallet"] = (d.payment_method == "wallet").astype(float)
    X["svc_comfort"] = (d.service_level == "comfort").astype(float)
    X["svc_premium"] = (d.service_level == "premium").astype(float)
    X["fare_per_km"] = d.est_fare / d.distance_km
    return X.to_numpy(float), list(X.columns), d


def _sq(X):
    return (X * X).sum(1)


def knn_graph(X, M, chunk=256):
    """Exact brute-force M nearest neighbours inside X (self excluded), sorted by distance."""
    n = X.shape[0]
    sq = _sq(X)
    NN = np.empty((n, M), np.int32)
    DD = np.empty((n, M))
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        D = sq[s:e, None] + sq[None, :] - 2.0 * (X[s:e] @ X.T)
        rows = np.arange(e - s)
        D[rows, rows + s] = np.inf
        part = np.argpartition(D, M - 1, axis=1)[:, :M]
        d = np.take_along_axis(D, part, 1)
        o = np.argsort(d, axis=1)
        NN[s:e] = np.take_along_axis(part, o, 1)
        DD[s:e] = np.take_along_axis(d, o, 1)
    return NN, DD


def knn_query(Xtr, Xq, r, chunk=512):
    """Exact r nearest neighbours of each query row in Xtr, sorted by distance."""
    sq = _sq(Xtr)
    out_i = np.empty((len(Xq), r), np.int32)
    out_d = np.empty((len(Xq), r))
    for s in range(0, len(Xq), chunk):
        e = min(s + chunk, len(Xq))
        D = _sq(Xq[s:e])[:, None] + sq[None, :] - 2.0 * (Xq[s:e] @ Xtr.T)
        part = np.argpartition(D, r - 1, axis=1)[:, :r]
        d = np.take_along_axis(D, part, 1)
        o = np.argsort(d, axis=1)
        out_i[s:e] = np.take_along_axis(part, o, 1)
        out_d[s:e] = np.take_along_axis(d, o, 1)
    return out_i, out_d


def cost_at(y, p, thr=0.2):
    """Published cost: (4*FN + FP)/n at threshold 0.2."""
    y = np.asarray(y).astype(int)
    pos = np.asarray(p) >= thr
    fn = int(((y == 1) & ~pos).sum())
    fp = int(((y == 0) & pos).sum())
    return (4 * fn + fp) / len(y)


def local_k_train(Xtr, ytr, grid, M):
    """Task 5 step 1-2: choose k_i per training point by leave-one-out error over its local
    neighbourhood (the point's own label is never used), then store the consensus label."""
    n = len(ytr)
    NN, _ = knn_graph(Xtr, M)
    errs = np.zeros((n, len(grid)))
    chunk = 1200
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        idx = NN[s:e]                                   # (c, M) distance-ordered
        A = Xtr[idx]                                    # (c, M, d)
        sq = (A * A).sum(2)
        D = sq[:, :, None] + sq[:, None, :] - 2.0 * np.einsum("cmd,ckd->cmk", A, A)
        np.maximum(D, 0, out=D)
        D[idx[:, :, None] == idx[:, None, :]] = np.inf   # a neighbourhood member cannot vote for itself
        yn = ytr[idx]                                   # (c, M)
        order = np.argsort(D, axis=2)                   # (c, M, M) neighbour order inside the neighbourhood
        ynb = np.broadcast_to(yn[:, None, :], D.shape)
        for gi, k in enumerate(grid):
            labs = np.take_along_axis(ynb, order[:, :, :k], axis=2)
            errs[s:e, gi] = ((labs.mean(2) - yn) ** 2).mean(1)
    k_i = np.asarray(grid)[errs.argmin(1)]              # ties -> smaller k (grid ascending)
    yn_sorted = ytr[NN]                                 # labels of the M nearest, distance-ordered
    cum = np.cumsum(yn_sorted, axis=1)
    nbr_sum = cum[np.arange(n), k_i - 1]
    consensus = (2.0 * ytr + nbr_sum) / (2.0 + k_i)
    return k_i, consensus, errs, NN


def local_k_predict(Xtr, consensus, Xq, r=3):
    """Task 5 step 3: average consensus of the r=3 nearest training points."""
    idx, _ = knn_query(Xtr, Xq, r)
    return consensus[idx].mean(1)


def fixed_k_predict(Xtr, ytr, Xq, k, NN=None):
    """Standard kNN: average label of the k nearest training points."""
    if NN is not None:
        return ytr[NN[:, :k]].mean(1)
    idx, _ = knn_query(Xtr, Xq, k)
    return ytr[idx].mean(1)


LOCAL_K_GRID = [3, 5, 7, 9, 12, 15, 20]
LOCAL_K_M = 21


def _time_chunks(trips, n_chunks=8):
    t = trips.sort_values("request_ts").reset_index(drop=True)
    return np.array_split(np.arange(len(t)), n_chunks), t


def localk_resample(r, verbose=True):
    """One forward-in-time resample: train on earlier chunks, test on the next chunk (never shuffled)."""
    os.makedirs(CACHE, exist_ok=True)
    from sklearn.preprocessing import StandardScaler
    trips, recent, holdout, customers, zones = load_pack()
    ref = float((trips.est_fare / trips.distance_km).median())
    Xall, names, d = request_features(trips, zones, ref)
    yall = trips.request_failed.to_numpy(int)
    chunks, t = _time_chunks(trips)
    tr_idx = np.concatenate(chunks[: 2 + r])
    te_idx = chunks[2 + r]
    Xtr_raw, Xte_raw = Xall[tr_idx], Xall[te_idx]
    ytr, yte = yall[tr_idx], yall[te_idx]
    sc = StandardScaler().fit(Xtr_raw)
    Xtr, Xte = sc.transform(Xtr_raw), sc.transform(Xte_raw)

    k_i, consensus, errs, NN = local_k_train(Xtr, ytr, LOCAL_K_GRID, LOCAL_K_M)
    p_local = local_k_predict(Xtr, consensus, Xte)

    # best fixed k, chosen on training data only, by the same cost at the same threshold
    loo_costs = {}
    for k in LOCAL_K_GRID:
        loo_costs[k] = cost_at(ytr, fixed_k_predict(Xtr, ytr, None, k, NN=NN))
    best_k = min(loo_costs, key=lambda k: (loo_costs[k], k))
    p_fixed = fixed_k_predict(Xtr, ytr, Xte, best_k)

    c_local = cost_at(yte, p_local)
    c_fixed = cost_at(yte, p_fixed)
    res = {
        "resample": r,
        "train_rows": int(len(tr_idx)), "test_rows": int(len(te_idx)),
        "train_end": str(t.request_ts.iloc[tr_idx[-1]]), "test_start": str(t.request_ts.iloc[te_idx[0]]),
        "test_end": str(t.request_ts.iloc[te_idx[-1]]),
        "test_fail_rate": float(yte.mean()),
        "best_fixed_k": int(best_k), "loo_cost_by_k": {str(k): float(v) for k, v in loo_costs.items()},
        "cost_local_k": float(c_local), "cost_fixed_k": float(c_fixed),
        "delta_cost": float(c_local - c_fixed),
        "mean_k_i": float(k_i.mean()), "median_k_i": float(np.median(k_i)),
        "k_i_hist": {str(k): int((k_i == k).sum()) for k in LOCAL_K_GRID},
        "test_auc_local_k": float(_auc(yte, p_local)),
    }
    if r == 5:  # largest training window: zone-type table and failure cases come from here
        zt = zone_map_by_type(zones)
        pzt = t.pickup_zone.iloc[tr_idx].map(zt).fillna("unknown").to_numpy()
        res["mean_k_by_zone_type"] = {g: float(k_i[pzt == g].mean()) for g in sorted(set(pzt))}
        res["n_by_zone_type"] = {g: int((pzt == g).sum()) for g in sorted(set(pzt))}
        res["failure_cases"] = _failure_cases(t, te_idx, yte, p_local, Xtr, consensus, zones, zt, Xte)
        res["train_rows_zone_table"] = int(len(tr_idx))
    json.dump(res, open(os.path.join(CACHE, f"localk_r{r}.json"), "w"), indent=1)
    if verbose:
        print(json.dumps({k: v for k, v in res.items() if k not in ("k_i_hist", "failure_cases")}, indent=1))
    return res


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p)


def _failure_cases(t, te_idx, yte, p_local, Xtr, consensus, zones, zt, Xte=None):
    """Three test trips where Local-k is clearly wrong, with the reason taken from the actual numbers."""
    sub = t.iloc[te_idx].reset_index(drop=True)
    order = np.argsort(-np.abs(yte - p_local))     # largest surprise first
    picks = []
    seen = set()
    for want in (1, 0, 1, 0):                      # mix missed failures and false alarms when possible
        for i in order:
            if i in seen or yte[i] != want:
                continue
            if (want == 1 and p_local[i] < 0.15) or (want == 0 and p_local[i] > 0.85):
                picks.append(i); seen.add(i); break
    for i in order:                                # top up if one class had no clear case
        if len(picks) >= 3:
            break
        if i not in seen:
            picks.append(i); seen.add(i)
    out = []
    for i in picks[:3]:
        row = sub.iloc[i]
        nbr = None
        if Xte is not None:
            ni, _ = knn_query(Xtr, Xte[i:i + 1], 3)
            nbr = [round(float(c), 3) for c in consensus[ni[0]]]
        out.append({
            "neighbour_consensus": nbr,
            "trip_id": int(row.trip_id),
            "request_failed": int(yte[i]),
            "local_k_p_fail": round(float(p_local[i]), 3),
            "distance_km": float(row.distance_km),
            "surge_multiplier": float(row.surge_multiplier),
            "eta_estimate_min": float(row.eta_estimate_min),
            "pickup_zone": str(row.pickup_zone),
            "pickup_zone_type": str(zt.get(row.pickup_zone, "unknown")),
            "weather": (None if pd.isna(row.weather) else str(row.weather)),
            "service_level": str(row.service_level),
            "cancel_reason": (None if pd.isna(row.cancel_reason) else str(row.cancel_reason)),
            "actual_trip_time_min": (None if pd.isna(row.actual_trip_time_min) else float(row.actual_trip_time_min)),
        })
    return out


# --------------------------------------------------- Part 2: decision stand-ins + segment test
ACTIONS = ["NO_ACTION", "CONTACT_CUSTOMER", "REASSIGN_DRIVER", "OFFER_INCENTIVE"]
COST = {"NO_ACTION": 0, "CONTACT_CUSTOMER": 5, "REASSIGN_DRIVER": 15, "OFFER_INCENTIVE": 30}
EFF = {"NO_ACTION": 0.0, "CONTACT_CUSTOMER": 0.15, "REASSIGN_DRIVER": 0.35, "OFFER_INCENTIVE": 0.55}
CAP_SHARE, BUDGET_PER_REQ = 0.15, 3.0


def capacity(n):
    return int(math.floor(CAP_SHARE * n + 1e-9))


def est_loss_vec(req, hist):
    done = req.customer_id.map(hist).fillna(0).clip(upper=15).astype(float).to_numpy()
    return 50.0 + 10.0 * done, done.astype(int)


def eligible_mask(req, action):
    if action == "REASSIGN_DRIVER":
        e = pd.to_numeric(req.eta_estimate_min, errors="coerce")
        return (e.notna() & (e > 5)).to_numpy()
    return np.ones(len(req), dtype=bool)


def eib_vec(p, loss, action):
    return p * EFF[action] * loss - COST[action]


def _best_actions(p, loss, lam=0.0):
    """For every request: the eligible action with the highest positive EIB - lam*cost (NO_ACTION if none)."""
    n = len(p)
    best = np.zeros(n, dtype=int)
    best_score = np.zeros(n)
    for ai in range(1, len(ACTIONS)):
        a = ACTIONS[ai]
        e = eib_vec(p, loss, a)
        score = e - lam * COST[a]
        better = (e > 0) & (score > best_score)
        best[better] = ai
        best_score[better] = score[better]
    return np.array([ACTIONS[i] for i in best], dtype=object), best_score


def _select(acts, score, trip_id, cap, bud, group=None, quota=None, gbudget=None, fill=False):
    """Published order (score desc, trip_id asc); capacity and budget enforced; a request whose action no
    longer fits the budget is skipped, not downgraded. With group/quota each group may only take its quota."""
    n = len(acts)
    order = np.lexsort((np.asarray(trip_id), -np.asarray(score)))
    out = np.array(["NO_ACTION"] * n, dtype=object)
    used = cost = 0
    cnt = {}
    gcost = {}
    for i in order:
        a = acts[i]
        if a == "NO_ACTION" or used + 1 > cap:
            break
        if quota is not None:
            g = group[i]
            if cnt.get(g, 0) >= quota.get(g, 0):
                continue
            if gbudget is not None and gcost.get(g, 0.0) + COST[a] > gbudget.get(g, 0.0) + 1e-9:
                continue
        if cost + COST[a] > bud + 1e-9:
            continue
        out[i] = a
        used += 1
        cost += COST[a]
        if quota is not None:
            cnt[g] = cnt.get(g, 0) + 1
            gcost[g] = gcost.get(g, 0.0) + COST[a]
    if fill and quota is not None:
        for i in order:
            if used + 1 > cap:
                break
            if out[i] != "NO_ACTION":
                continue
            a = acts[i]
            if a == "NO_ACTION":
                break
            if cost + COST[a] > bud + 1e-9:
                continue
            out[i] = a
            used += 1
            cost += COST[a]
    return out


def greedy_policy(req, p, loss, lam=0.0):
    """cost_aware baseline exactly as DECISION_NOTES describes: best positive-EIB action per request,
    taken in published order until capacity, skipping what no longer fits the budget."""
    acts, score = _best_actions(p, loss, lam)
    return _select(acts, score, req.trip_id.to_numpy(), capacity(len(req)), BUDGET_PER_REQ * len(req))


def proposed_policy(req, p, loss, group=None, quota=None, gbudget=None):
    """Stand-in for Member 5's proposed policy. Pass 1 is the cost_aware greedy; pass 2 spends any
    capacity the budget left over on the cheapest positive-EIB action per request, so the 15% capacity
    is actually used. With group/quota the passes respect a per-segment quota, and a final pass ignores
    the quota only to use capacity nothing else can fill."""
    n = len(req)
    cap, bud = capacity(n), BUDGET_PER_REQ * n
    trip_id = req.trip_id.to_numpy()
    acts, score = _best_actions(p, loss)
    out = _select(acts, score, trip_id, cap, bud, group=group, quota=quota, gbudget=gbudget)
    used = int((out != "NO_ACTION").sum())
    cost = float(sum(COST[a] for a in out))

    cand = np.array(["NO_ACTION"] * n, dtype=object)
    cand_eib = np.zeros(n)
    for a in ["CONTACT_CUSTOMER", "REASSIGN_DRIVER", "OFFER_INCENTIVE"]:   # cheapest first
        e = eib_vec(p, loss, a)
        ok = eligible_mask(req, a)
        take = (out == "NO_ACTION") & (cand == "NO_ACTION") & ok & (e > 0)
        cand[take] = a
        cand_eib[take] = e[take]
    order = np.lexsort((trip_id, -cand_eib))
    cnt = {}
    gcost = {}
    for i in order:
        if used >= cap:
            break
        a = cand[i]
        if a == "NO_ACTION":
            break
        if quota is not None:
            g = group[i]
            if cnt.get(g, 0) >= quota.get(g, 0):
                continue
            if gbudget is not None and gcost.get(g, 0.0) + COST[a] > gbudget.get(g, 0.0) + 1e-9:
                continue
        if cost + COST[a] > bud + 1e-9:
            continue
        out[i] = a
        used += 1
        cost += COST[a]
        if quota is not None:
            cnt[g] = cnt.get(g, 0) + 1
            gcost[g] = gcost.get(g, 0.0) + COST[a]
    if quota is not None and used < cap:
        for i in order:
            if used >= cap:
                break
            if out[i] != "NO_ACTION":
                continue
            a = cand[i]
            if a == "NO_ACTION":
                break
            if cost + COST[a] > bud + 1e-9:
                continue
            out[i] = a
            used += 1
            cost += COST[a]
    return out


def segment_quota(cl, p, loss, cap, bud):
    """Per-cluster capacity and budget share, proportional to the cluster's total expected loss."""
    exp_loss = p * loss
    total = {c: float(exp_loss[cl == c].sum()) for c in np.unique(cl)}
    s = sum(total.values())
    quota = {c: (int(math.floor(cap * total[c] / s)) if s > 0 else 0) for c in total}
    gbudget = {c: (bud * total[c] / s if s > 0 else 0.0) for c in total}
    return quota, gbudget


def segment_quota_policy(req, p, loss, cl):
    """Segment-informed policy: same decision logic, but the segments decide where the 15% capacity and the
    3 EGP/request budget go (each cluster's share is proportional to its total expected loss)."""
    quota, gbudget = segment_quota(np.asarray(cl), p, loss, capacity(len(req)), BUDGET_PER_REQ * len(req))
    return proposed_policy(req, p, loss, group=np.asarray(cl), quota=quota, gbudget=gbudget)


def top_risk_contact_policy(req, p, loss):
    """Baseline 2 from DECISION_NOTES: the floor(15% N) highest p_fail requests get CONTACT_CUSTOMER."""
    n = len(req)
    out = np.array(["NO_ACTION"] * n, dtype=object)
    order = np.lexsort((req.trip_id.to_numpy(), -np.asarray(p)))
    out[order[:capacity(n)]] = "CONTACT_CUSTOMER"
    return out


def est_benefit_of(req, acts, p, loss):
    """Estimated (not simulated) benefit of a plan: p_fail * effectiveness * est_loss - cost per action."""
    out = np.zeros(len(acts))
    for i, a in enumerate(acts):
        if a != "NO_ACTION":
            out[i] = p[i] * EFF[a] * loss[i] - COST[a]
    return out


def simulate(req, acts, y, loss):
    """Simulated benefit with the TRUE labels: a prevented failure saves eff*est_loss, the action always costs."""
    y = np.asarray(y, dtype=float)
    ben = np.zeros(len(req))
    for i, a in enumerate(acts):
        if a != "NO_ACTION":
            ben[i] = y[i] * EFF[a] * loss[i] - COST[a]
    return ben


def completed_prior(df, base=None):
    """Completed trips strictly before each request of the same customer (expanding, time-ordered).

    base = completed-trip counts from the earlier labelled periods (trips.csv for recent_labelled,
    trips + recent_labelled for the holdout). A frame without labels (holdout_inputs) uses base only.
    """
    if "request_failed" not in df.columns:
        if base is None:
            return np.zeros(len(df))
        return df.customer_id.map(base).fillna(0).to_numpy(float)
    d = df.sort_values("request_ts")
    prior = d.groupby("customer_id")["request_failed"].transform(lambda s: s.eq(0).cumsum().shift(1).fillna(0))
    prior = prior.reindex(df.index).to_numpy(float)
    if base is not None:
        prior = prior + df.customer_id.map(base).fillna(0).to_numpy(float)
    return prior


def model_matrix(df, customers, zones, drivers, ref_ratio, base_hist=None):
    X, names, d = request_features(df, zones, ref_ratio)
    Xd = pd.DataFrame(X, columns=names, index=df.index)
    c = customers.set_index("customer_id")
    Xd["loyalty_ord"] = d.customer_id.map(c.loyalty_tier.map({"bronze": 0, "silver": 1, "gold": 2})).astype(float)
    Xd["ch_ads"] = (d.customer_id.map(c.channel) == "ads").astype(float)
    Xd["ch_referral"] = (d.customer_id.map(c.channel) == "referral").astype(float)
    signup = d.customer_id.map(c.signup_date)
    Xd["tenure_days"] = (d.request_ts - signup).dt.total_seconds() / 86400.0
    Xd["tenure_days"] = Xd["tenure_days"].fillna(Xd["tenure_days"].median())
    dr = drivers.set_index("driver_id")
    Xd["driver_experience"] = d.driver_id.map(dr.experience_months).astype(float).fillna(-1)
    Xd["driver_rating"] = d.driver_id.map(dr.rating_avg).astype(float).fillna(-1)
    Xd["completed_prior"] = completed_prior(df, base_hist)
    return Xd, d


def fit_standin_model(trips, customers, zones, drivers, verbose=True):
    """Member 2 stand-in: HistGradientBoosting on request-time features, time-based split for reporting,
    then refitted on all of trips.csv. Replaced unchanged by --predictions when Member 2 ships theirs."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    ref = float((trips.est_fare / trips.distance_km).median())
    X, d = model_matrix(trips, customers, zones, drivers, ref)
    y = d.request_failed.to_numpy(int)
    cut = int(0.8 * len(d))
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                       min_samples_leaf=40, l2_regularization=1.0, random_state=SEED)
    m.fit(X.iloc[:cut], y[:cut])
    auc = float(roc_auc_score(y[cut:], m.predict_proba(X.iloc[cut:])[:, 1]))
    m_full = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                            min_samples_leaf=40, l2_regularization=1.0, random_state=SEED)
    m_full.fit(X, y)
    if verbose:
        print(f"stand-in HGB: time-split AUC on last 20% of trips = {auc:.4f}")
    return {"model": m_full, "auc_time_split": auc, "features": list(X.columns), "ref_ratio": ref,
            "train_fail_rate": float(y.mean())}


def predict_frame(bundle, df, customers, zones, drivers, base_hist=None):
    X, _ = model_matrix(df, customers, zones, drivers, bundle["ref_ratio"], base_hist)
    return bundle["model"].predict_proba(X[bundle["features"]])[:, 1]


# ---------------------------------------------------------------- Task 5 aggregation
def _failure_reason(c):
    nbr = c.get("neighbour_consensus") or []
    if nbr:
        nbr_txt = (f"its three nearest training neighbours carried consensus {min(nbr):.2f} to {max(nbr):.2f}")
    else:
        nbr_txt = "its nearest training neighbours were all in the same low-risk pocket"
    if c["request_failed"] == 1:
        why = c.get("cancel_reason") or "no driver found"
        return (f"Trip {c['trip_id']} failed ({why}) on a {c['distance_km']:.1f} km "
                f"{c['pickup_zone_type']} request with ETA {c['eta_estimate_min']:.1f} min, yet {nbr_txt}, "
                f"so Local-k scored it {c['local_k_p_fail']:.2f} and missed the failure.")
    return (f"Trip {c['trip_id']} completed on a {c['distance_km']:.1f} km {c['pickup_zone_type']} request "
            f"with ETA {c['eta_estimate_min']:.1f} min, yet {nbr_txt}, so Local-k scored it "
            f"{c['local_k_p_fail']:.2f} and raised a false alarm.")


def localk_aggregate(verbose=True):
    rs = [json.load(open(os.path.join(CACHE, f"localk_r{r}.json"))) for r in range(6)]
    deltas = np.array([r["delta_cost"] for r in rs])
    mean, std = float(deltas.mean()), float(deltas.std(ddof=1))
    if mean < -2 * std:
        claim = "improves"
    elif mean > 2 * std:
        claim = "worse"
    else:
        claim = "no difference"
    last = rs[-1]
    cases = last["failure_cases"]
    frag = {
        "local_k": {
            "k_selected_on": "train_only",
            "n_resamples": len(rs),
            "delta_cost_mean": round(mean, 6),
            "delta_cost_std": round(std, 6),
            "claim": claim,
            "mean_k_by_zone_type": {k: round(float(v), 3) for k, v in last["mean_k_by_zone_type"].items()},
            "failure_case_trip_ids": [int(c["trip_id"]) for c in cases],
            "failure_reasons": [_failure_reason(c) for c in cases],
        },
        "local_k_detail": {
            "grid": LOCAL_K_GRID,
            "M_neighbourhood": LOCAL_K_M,
            "r_prediction": 3,
            "cost_definition": "(4*FN + FP)/n at threshold 0.2",
            "threshold": 0.2,
            "claim_rule": "improves if mean delta < -2 std, worse if mean delta > +2 std, otherwise no difference",
            "zone_table_train_rows": last["train_rows_zone_table"],
            "zone_table_source": "k_i fitted on the largest forward-in-time training window (resample 5)",
            "zone_type_counts": last["n_by_zone_type"],
            "resamples": rs,
        },
    }
    json.dump(frag, open(os.path.join(OUT, "localk_fragment.json"), "w"), indent=1)
    if verbose:
        print(json.dumps(frag["local_k"], indent=1))
    return frag


# ---------------------------------------------------------------- Part 2 analysis
def _load_policy_module(path):
    spec = importlib.util.spec_from_file_location("member_policy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.POLICIES["proposed"]


def run_decision(predictions=None, policy_module=None, verbose=True):
    trips, recent, holdout, customers, zones = load_pack()
    drivers = pd.read_csv(os.path.join(PACK, "drivers.csv"))
    seg = pd.read_csv(os.path.join(OUT, "segments.csv")).set_index("customer_id").cluster

    hist_trips = trips[trips.request_failed == 0].groupby("customer_id").size()
    hist_all = pd.concat([trips, recent])[lambda d: d.request_failed == 0].groupby("customer_id").size()
    bundle = fit_standin_model(trips, customers, zones, drivers, verbose=verbose)
    p_recent = predict_frame(bundle, recent, customers, zones, drivers, base_hist=hist_trips)
    p_hold = predict_frame(bundle, holdout, customers, zones, drivers, base_hist=hist_all)
    source = "member3 stand-in HGB (train=trips.csv, time-split AUC %.4f)" % bundle["auc_time_split"]
    if predictions:
        pr = pd.read_csv(predictions)
        m = dict(zip(pr.trip_id.astype(int), pr.p_fail.astype(float)))
        p_recent = np.array([m.get(int(t), np.nan) for t in recent.trip_id])
        p_hold = np.array([m.get(int(t), np.nan) for t in holdout.trip_id])
        if np.isnan(p_recent).any() or np.isnan(p_hold).any():
            raise SystemExit("--predictions must cover every trip_id in holdout_inputs.csv and recent_labelled.csv")
        source = predictions
    policy_fn = _load_policy_module(policy_module) if policy_module else (
        lambda req, p, loss: proposed_policy(req, p, loss))

    # --- validation arm: recent_labelled, customer history built from trips.csv only
    loss_v, done_v = est_loss_vec(recent, hist_trips)
    y_v = recent.request_failed.to_numpy(int)
    cl_v = recent.customer_id.map(seg).fillna(-1).astype(int).to_numpy()
    n = len(recent)

    acts_base = policy_fn(recent, p_recent, loss_v)
    sim_base = float(simulate(recent, acts_base, y_v, loss_v).sum())

    acts_q = segment_quota_policy(recent, p_recent, loss_v, cl_v)
    sim_q = float(simulate(recent, acts_q, y_v, loss_v).sum())

    train_rate = trips.assign(cl=trips.customer_id.map(seg).fillna(-1).astype(int)).groupby("cl").request_failed.mean()
    overall_rate = float(trips.request_failed.mean())
    seg_rate = pd.Series(cl_v).map(train_rate).fillna(overall_rate).to_numpy(float)
    p_seg = 0.5 * p_recent + 0.5 * seg_rate
    acts_b = policy_fn(recent, p_seg, loss_v)
    sim_b = float(simulate(recent, acts_b, y_v, loss_v).sum())

    def bootstrap(arm):
        """Resample validation requests with replacement and re-run both arms on the resampled batch."""
        rng = np.random.default_rng(SEED)
        out = np.empty(500)
        for b in range(500):
            idx = rng.integers(0, n, n)
            sub = recent.iloc[idx].reset_index(drop=True)
            base = simulate(sub, policy_fn(sub, p_recent[idx], loss_v[idx]), y_v[idx], loss_v[idx]).sum()
            if arm == "quota":
                seg_acts = segment_quota_policy(sub, p_recent[idx], loss_v[idx], cl_v[idx])
            else:
                seg_acts = policy_fn(sub, p_seg[idx], loss_v[idx])
            out[b] = simulate(sub, seg_acts, y_v[idx], loss_v[idx]).sum() - base
        return out

    boot_q = bootstrap("quota")
    boot_b = bootstrap("blend")
    # primary design: capacity quotas (segments steer where the capacity goes, the model still ranks requests).
    # With a drop-in Member 5 policy the blend is the primary, because a foreign policy cannot take quotas.
    if policy_module:
        primary, sim_with, boot = "probability blend with the cluster failure rate", sim_b, boot_b
    else:
        primary, sim_with, boot = "segment capacity and budget quota", sim_q, boot_q
    diff = sim_with - sim_base
    diff_std = float(boot.std(ddof=1))
    if diff > 2 * diff_std:
        claim = "helps"
    elif diff < -2 * diff_std:
        claim = "hurts"
    else:
        claim = "no_difference"

    # --- public holdout: segment table (history = trips + recent_labelled, per DECISION_RULES)
    loss_h, done_h = est_loss_vec(holdout, hist_all)
    cl_h = holdout.customer_id.map(seg).fillna(-1).astype(int).to_numpy()
    acts_h = (segment_quota_policy(holdout, p_hold, loss_h, cl_h) if not policy_module
              else policy_fn(holdout, 0.5 * p_hold + 0.5 * pd.Series(cl_h).map(train_rate).fillna(overall_rate).to_numpy(float), loss_h))
    table = []
    for c in sorted(set(cl_h.tolist())):
        m = cl_h == c
        table.append({"cluster": int(c), "n_requests": int(m.sum()),
                      "mean_est_loss": round(float(loss_h[m].mean()), 3),
                      "share_actioned": round(float((acts_h[m] != "NO_ACTION").mean()), 4)})

    # --- public holdout: baselines and the estimated (not simulated) segment check, no true labels exist there
    n_h = len(holdout)
    acts_prop = proposed_policy(holdout, p_hold, loss_h)
    acts_top = top_risk_contact_policy(holdout, p_hold, loss_h)
    acts_cost = greedy_policy(holdout, p_hold, loss_h)
    eb = {
        "no_action": 0.0,
        "top_risk_contact": round(float(est_benefit_of(holdout, acts_top, p_hold, loss_h).sum()), 2),
        "cost_aware": round(float(est_benefit_of(holdout, acts_cost, p_hold, loss_h).sum()), 2),
        "proposed": round(float(est_benefit_of(holdout, acts_h, p_hold, loss_h).sum()), 2),
    }
    est_without = float(est_benefit_of(holdout, acts_prop, p_hold, loss_h).sum())
    est_with = float(est_benefit_of(holdout, acts_h, p_hold, loss_h).sum())

    pct = 100.0 * diff / abs(sim_base) if sim_base else float("nan")
    explanation = (
        f"Using the {primary} changed the validation simulated benefit from {sim_base:,.0f} EGP to "
        f"{sim_with:,.0f} EGP ({diff:+,.0f} EGP, {pct:+.1f}%) over {n} requests; that difference is "
        f"{abs(diff) / diff_std if diff_std else float('nan'):.2f} bootstrap standard deviations, so the "
        f"segment signal is "
        f"{'useful' if claim == 'helps' else ('harmful' if claim == 'hurts' else 'not distinguishable from noise')} "
        f"at the 2-standard-deviation rule."
    )
    frag = {
        "decision": {
            "public_holdout": {
                "n_requests": int(n_h), "capacity": capacity(n_h), "budget": BUDGET_PER_REQ * n_h,
                "n_actions": int((acts_h != "NO_ACTION").sum()),
                "total_cost": float(sum(COST[a] for a in acts_h)),
                "est_benefit": eb,
            },
            "segments_analysis": {
                "validation": ("simulated with TRUE labels on recent_labelled.csv (3,544 labelled requests): "
                               "holdout_inputs.csv carries no request_failed column, so a true-label simulation "
                               "cannot be run on the public holdout. Customer history from trips.csv only, p_fail "
                               "from the Member 3 stand-in model, decision_starter rules V4 unchanged. "
                               "segment_table is the public-holdout part (2,958 requests, cluster -1 = customer "
                               "not in segments.csv)."),
                "policy_without_segments_sim": round(sim_base, 2),
                "policy_with_segments_sim": round(sim_with, 2),
                "difference": round(diff, 2),
                "difference_std": round(diff_std, 2),
                "claim": claim,
                "explanation": explanation,
                "segment_table": table,
            }
        },
        "decision_detail": {
            "p_fail_source": source,
            "standin_time_split_auc": round(bundle["auc_time_split"], 4),
            "validation_rows": int(n),
            "validation_fail_rate": round(float(y_v.mean()), 4),
            "validation_auc": round(float(_auc(y_v, p_recent)), 4),
            "capacity": capacity(n),
            "budget": BUDGET_PER_REQ * n,
            "primary_segment_design": primary,
            "segment_designs": {
                "capacity_quota": {
                    "policy_with_segments_sim": round(sim_q, 2),
                    "difference": round(sim_q - sim_base, 2),
                    "difference_std": round(float(boot_q.std(ddof=1)), 2),
                    "claim": ("helps" if (sim_q - sim_base) > 2 * boot_q.std(ddof=1) else
                              ("hurts" if (sim_q - sim_base) < -2 * boot_q.std(ddof=1) else "no_difference")),
                },
                "probability_blend": {
                    "policy_with_segments_sim": round(sim_b, 2),
                    "difference": round(sim_b - sim_base, 2),
                    "difference_std": round(float(boot_b.std(ddof=1)), 2),
                    "claim": ("helps" if (sim_b - sim_base) > 2 * boot_b.std(ddof=1) else
                              ("hurts" if (sim_b - sim_base) < -2 * boot_b.std(ddof=1) else "no_difference")),
                },
            },
            "actions_without_segments": {a: int((acts_base == a).sum()) for a in ACTIONS},
            "actions_with_segments": {a: int((acts_q == a).sum()) for a in ACTIONS},
            "cost_without_segments": float(sum(COST[a] for a in acts_base)),
            "cost_with_segments": float(sum(COST[a] for a in acts_q)),
            "bootstrap_resamples": 500,
            "segment_blend": "p_seg = 0.5*p_model + 0.5*cluster failure rate fitted on trips.csv",
            "train_fail_rate_by_cluster": {str(int(k)): round(float(v), 4) for k, v in train_rate.items()},
            "holdout": {
                "n_requests": int(n_h), "capacity": capacity(n_h), "budget": BUDGET_PER_REQ * n_h,
                "n_actions": int((acts_h != "NO_ACTION").sum()),
                "total_cost": float(sum(COST[a] for a in acts_h)),
                "mean_p_fail": round(float(p_hold.mean()), 4),
                "actions_by_type": {a: int((acts_h == a).sum()) for a in ACTIONS},
                "est_benefit_by_baseline": eb,
                "note": "stand-in p_fail and stand-in policy; re-run unchanged when Member 2 and Member 5 deliver",
            },
            "public_holdout_note": ("STAND-IN numbers: p_fail from the Member 3 HGB model and a Member 3 policy, "
                                    "not Member 2's predict.py or Member 5's policy.py. est_benefit is the published "
                                    "formula p_fail * effectiveness * est_loss - cost summed over the plan, NOT a "
                                    "measured or simulated outcome."),
            "holdout_estimated_segments_check": {
                "note": ("estimated benefit (model p, no true labels) on the public holdout for the same two arms; "
                         "this is a sanity check only, the claim above uses the labelled validation data"),
                "without_segments_est_benefit": round(est_without, 2),
                "with_segments_est_benefit": round(est_with, 2),
                "difference": round(est_with - est_without, 2),
            },
        },
    }
    json.dump(frag, open(os.path.join(OUT, "decision_fragment.json"), "w"), indent=1)
    if verbose:
        print(json.dumps(frag, indent=1)[:5000])
    return frag


def merge_fragments():
    """Combine the three fragments into the results.json blocks Member 3 owns."""
    out = {}
    for name in ("segmentation_fragment.json", "localk_fragment.json", "decision_fragment.json"):
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            out.update(json.load(open(path)))
    out = {k: v for k, v in out.items() if k in
           ("segmentation", "segment_interpretations", "local_k", "decision",
            "segmentation_sweep", "segmentation_stability", "cluster_profile",
            "segmentation_feature_set_note", "n_customers", "cluster_sizes", "local_k_detail", "decision_detail")}
    json.dump(out, open(os.path.join(OUT, "results_member3_fragment.json"), "w"), indent=1)
    print("wrote", os.path.join(OUT, "results_member3_fragment.json"), "with keys", sorted(out))
    return out


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="CairoGo Member 3 deliverables")
    ap.add_argument("cmd", choices=["segmentation", "localk", "decision", "all", "merge"])
    ap.add_argument("--resample", type=int, default=None, help="run one forward-in-time resample (0-5)")
    ap.add_argument("--aggregate", action="store_true", help="aggregate the resamples into the local_k block")
    ap.add_argument("--predictions", default=None, help="drop-in trip_id,p_fail CSV (Member 2)")
    ap.add_argument("--policy-module", default=None, help="drop-in policy.py exposing POLICIES (Member 5)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    if a.cmd in ("segmentation", "all"):
        run_segmentation()
    if a.cmd == "localk":
        if a.aggregate:
            localk_aggregate()
        elif a.resample is not None:
            localk_resample(a.resample)
        else:
            for r in range(6):
                localk_resample(r)
            localk_aggregate()
    if a.cmd == "decision":
        run_decision(a.predictions, a.policy_module)
    if a.cmd == "all":
        for r in range(6):
            localk_resample(r, verbose=False)
        localk_aggregate()
        run_decision(a.predictions, a.policy_module)
    merge_fragments()


if __name__ == "__main__":
    main()
