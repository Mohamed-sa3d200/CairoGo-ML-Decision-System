"""CairoGo dashboard (V4, Streamlit).  Run from the team folder:   streamlit run dashboard/app.py
Reads the team's own files: decisions.csv, dashboard/summary.json, dashboard/dashboard_data.json (from
prepare_dashboard_data.py), and, when they exist, results.json and segments.csv.
No internet needed."""
import json, os
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: os.path.join(ROOT, f)
load = lambda f: json.load(open(rd(f))) if os.path.exists(rd(f)) else {}
res, summ, extra = load("results.json"), load("dashboard/summary.json"), load("dashboard/dashboard_data.json")
dec = pd.read_csv(rd("decisions.csv")) if os.path.exists(rd("decisions.csv")) else pd.DataFrame(
    columns=["trip_id", "action", "p_fail", "completed_trips", "est_loss", "est_benefit"])

st.set_page_config(page_title="CairoGo Operations", layout="wide")
st.title("CairoGo Operations - risk and recommended actions")
st.warning("All money figures are ESTIMATES under the published decision assumptions (simulated, not observed profit).")

n, cap, bud = summ.get("n_requests", len(dec)), summ.get("capacity", 0), summ.get("budget", 0)
used, cost, ben = summ.get("n_actions", 0), summ.get("total_cost", 0), summ.get("est_benefit_total", 0)

a, b, c, d = st.columns(4)
a.metric("Requests (public holdout)", f"{n:,}")
b.metric("Actions used / capacity", f"{used:,} / {cap:,}")
c.metric("Budget used (EGP)", f"{cost:,.0f} / {bud:,.0f}")
d.metric("Estimated benefit (EGP, simulated)", f"{ben:,.0f}")

# ---------------------------------------------------------------- 1
st.header("1. Failure-risk summary and model comparison")
left, right = st.columns(2)
with left:
    st.subheader("Risk of the holdout requests (model p_fail)")
    if len(dec):
        band = pd.cut(dec.p_fail, [-0.001, 0.2, 0.5, 1.001], labels=["low (< 20%)", "medium (20-50%)", "high (> 50%)"])
        counts = band.value_counts().reindex(["low (< 20%)", "medium (20-50%)", "high (> 50%)"]).fillna(0).astype(int)
        m1, m2, m3 = st.columns(3)
        m1.metric("Average p_fail", f"{dec.p_fail.mean():.1%}")
        m2.metric("High-risk requests", f"{int(counts.iloc[2]):,}")
        m3.metric("Share high-risk", f"{counts.iloc[2] / len(dec):.1%}")
        st.bar_chart(counts)
    else:
        st.info("decisions.csv not found")
with right:
    st.subheader("Model comparison (time-based validation)")
    v = res.get("validation", {})
    rows = [{"model": k, "AUC": m.get("auc"), "recall@15%": m.get("recall_at_15")}
            for k, m in v.items() if isinstance(m, dict) and m.get("auc") is not None]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:  # fallback: numbers printed by notebooks/member2_model.ipynb (oldest 80% train, newest 20% validation)
        st.dataframe(pd.DataFrame([
            {"model": "Logistic Regression", "AUC": 0.8269, "recall@15%": 0.3774},
            {"model": "Gradient Boosting (selected)", "AUC": 0.9339, "recall@15%": 0.6022}]), hide_index=True)
        st.caption("Source: member2_model.ipynb (results.json has no validation section yet). Same time-based split for both models.")

# ---------------------------------------------------------------- 2
st.header("2. Requests to act on and recommended actions")
acts = dec[dec.action != "NO_ACTION"]
left, right = st.columns([2, 1])
with left:
    st.subheader("Top 15 requests by estimated benefit")
    st.dataframe(acts.sort_values(["est_benefit", "trip_id"], ascending=[False, True]).head(15)
                 .assign(p_fail=lambda x: x.p_fail.round(3), est_benefit=lambda x: x.est_benefit.round(2)), hide_index=True)
with right:
    st.subheader("Recommended actions")
    st.bar_chart(dec.action.value_counts())

# ---------------------------------------------------------------- 3
st.header("3. Budget and capacity used")
left, right = st.columns(2)
with left:
    st.write(f"**Capacity:** {used:,} of {cap:,} action slots used")
    st.progress(min(1.0, used / cap) if cap else 0.0)
with right:
    st.write(f"**Budget:** {cost:,.0f} of {bud:,.0f} EGP spent")
    st.progress(min(1.0, cost / bud) if bud else 0.0)
if cap and bud and cost >= 0.99 * bud and used < cap:
    st.info("The budget, not the capacity, is the limit: the money runs out before the action slots do.")

# ---------------------------------------------------------------- 4
st.header("4. Estimated benefit (SIMULATED)")
st.write(f"Estimated benefit of the proposed policy: **{ben:,.0f} EGP** (simulated under management's assumed action effects; "
         "not measured, not profit).")
base = (res.get("decision", {}).get("public_holdout", {}) or {}).get("est_benefit", {})
if not base and extra.get("baselines"):
    base = {k: v["est_benefit"] for k, v in extra["baselines"].items()}
if base:
    bt = pd.DataFrame({"estimated benefit, simulated (EGP)": base})
    st.dataframe(bt)
    st.bar_chart(bt)
else:
    st.info("Run: python dashboard/prepare_dashboard_data.py <pack folder>  to add the baseline comparison.")

# ---------------------------------------------------------------- 5
st.header("5. Customer segments and recommendation")
sa = (res.get("decision", {}) or {}).get("segments_analysis", {}) or {}
seg = sa.get("segment_table") or extra.get("segment_table")
if seg:
    seg = [{("share_actioned" if k == "share_with_action" else k): v for k, v in r.items()} for r in seg]   # accept old key name
    st.dataframe(pd.DataFrame(seg).rename(columns={"cluster": "segment (-1 = not in segments.csv)", "n_requests": "requests",
                 "mean_est_loss": "mean est. loss (EGP)", "share_actioned": "share that got an action"}), hide_index=True)
    if sa.get("claim"):
        st.write(f"Did segments help the decisions? **{sa['claim']}** "
                 f"(difference {sa.get('difference')}, std {sa.get('difference_std')}, simulated benefit on validation data)")
else:
    st.info("Segment table not available yet (needs segments.csv, then re-run prepare_dashboard_data.py).")

if len(dec) and used:
    top_action = acts.action.value_counts().idxmax()
    msg = [f"Plan to act on {used:,} of {n:,} requests ({used / n:.0%}); the most used action is {top_action} "
           f"({int((acts.action == top_action).sum()):,} requests)."]
    if cap and bud and cost >= 0.99 * bud and used < cap:
        msg.append(f"The budget is the binding limit ({cost:,.0f} of {bud:,.0f} EGP spent, {cap - used:,} action slots unused): "
                   "if Operations can add budget, it would unlock more actions; capacity is not the problem.")
    if seg:
        sg = pd.DataFrame(seg)
        sg = sg[sg.cluster != -1] if (sg.cluster != -1).any() else sg
        top = sg.sort_values("share_actioned", ascending=False).iloc[0]
        msg.append(f"Segment {int(top.cluster)} receives the largest share of actions ({top.share_actioned:.0%}); "
                   "review whether these customers justify the spending.")
    msg.append("These are estimates under assumed action effects, so pilot on a small group before scaling.")
    st.success(" ".join(msg))
else:
    st.success("Recommendation will appear once decisions.csv has actions.")
