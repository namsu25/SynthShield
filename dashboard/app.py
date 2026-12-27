"""Streamlit dashboard. Run with `python run.py dashboard`."""
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synthshield.audit import AuditLog  # noqa: E402
from synthshield.cases import CaseError, CaseStore  # noqa: E402
from synthshield.config import CASE_DIR, DATA_DIR, HEADLINE_TIER, REPORT_DIR  # noqa: E402
from synthshield.pipeline import seed_cases  # noqa: E402

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
MODEL = {"rules": ("Single-account rules", "#f47230"), "tabular": ("ML without graph", "#00b894"),
         "graph": ("SynthShield (ML + graph)", "#257de0")}
TIER = {"hold": ("Hold and review", "#dc3c3d"), "step_up": ("Light check", "#f18a59"), "monitor": ("Watch silently", "#fbb315"),
        "allow": ("No action", "#c2c2c2")}
ENTITY = {"device": ("Device", "square"), "phone": ("Phone number", "pentagon"), "address": ("Home address", "hexagon"),
          "kin": ("Next of kin", "star"), "ip": ("Network", "triangle-up"), "beneficiary": ("Beneficiary", "diamond"),
          "payer": ("Payer", "cross")}

st.set_page_config(page_title="SynthShield", layout="wide")


@st.cache_data
def load(_stamp: float):
    read = lambda n: pd.read_parquet(DATA_DIR / f"dashboard_{n}.parquet")  # noqa: E731
    rob, ext = REPORT_DIR / "robustness.json", REPORT_DIR / "external.json"
    return (json.loads((REPORT_DIR / "metrics.json").read_text(encoding="utf-8")),
            json.loads(rob.read_text(encoding="utf-8")) if rob.exists() else None,
            json.loads(ext.read_text(encoding="utf-8")) if ext.exists() else None,
            read("accounts").set_index("account_id"), read("clusters"), read("links"))


if not (DATA_DIR / "dashboard_accounts.parquet").exists():
    st.error("No results yet. Run `python run.py pipeline` first.")
    st.stop()
R, ROB, EXT, ACC, CL, LINKS = load(max(p.stat().st_mtime for p in [DATA_DIR / "dashboard_links.parquet", *REPORT_DIR.glob("*.json")]))


def style(fig, height=340, x="", y=""):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=56, b=10), plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
                      font=dict(color=INK, family='system-ui, "Segoe UI", sans-serif'), bargap=0.35, bargroupgap=0.08,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=MUTED)), hoverlabel=dict(bgcolor=SURFACE))
    fig.update_xaxes(title=x, gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED)
    fig.update_yaxes(title=y, gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED)
    return fig


def grouped_bars(rows, category, prefix, height=340, x="", series=None):
    series = series or MODEL
    top = max(r[f"{prefix}_{k}"] for r in rows for k in series)
    dp = 2 if top < 0.05 else 0
    fig = go.Figure()
    for k, (name, color) in reversed(series.items()):
        v = [r[f"{prefix}_{k}"] for r in rows]
        fig.add_bar(y=[r[category] for r in rows], x=v, name=name, orientation="h", marker=dict(color=color, cornerradius=4),
                    text=[f"{i:.{dp}%}" for i in v], textposition="outside", textfont_color=MUTED, cliponaxis=False,
                    hovertemplate="%{y}<br>" + name + ": %{x:." + str(dp) + "%}<extra></extra>")
    fig = style(fig, height, x)
    fig.update_xaxes(tickformat=f".{min(dp, 1)}%", range=[0, top * 1.14])
    fig.update_layout(legend_traceorder="reversed")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


st.title("SynthShield")
st.write("Finds mule rings and synthetic identities among new fintech accounts. All data here is synthetic.")
tab_results, tab_rings, tab_account, tab_queue, tab_fair, tab_stress = st.tabs(
    ["Before and after", "Suspected rings", "Account detail", "Review queue", "Honest users", "Stress tests"])

with tab_results:
    before, after = R["models"]["rules"][HEADLINE_TIER], R["models"]["graph"][HEADLINE_TIER]
    st.subheader("Same tolerance for false alarms, far more fraud caught")
    st.caption(f"Each system may challenge about {R['fpr_targets'][HEADLINE_TIER]:.1%} of honest users. "
               "Results are for accounts and rings that opened after training ended.")
    c = st.columns(4)
    c[0].metric("Fraud accounts caught", f"{after['recall']:.0%}", f"{100 * (after['recall'] - before['recall']):+.0f} points vs rules")
    c[1].metric("Flags that are correct", f"{after['precision']:.0%}", f"{100 * (after['precision'] - before['precision']):+.0f} points vs rules")
    c[2].metric("Honest users challenged", f"{after['fpr']:.2%}", f"{100 * (after['fpr'] - before['fpr']):+.2f} points vs rules", delta_color="inverse")
    rp = R["replay"]
    c[3].metric("Typical time to first flag in a ring", f"{rp['graph']['median_days_to_first_flag']:.0f} days",
                f"{rp['graph']['median_days_to_first_flag'] - rp['rules']['median_days_to_first_flag']:+.0f} days vs rules", delta_color="inverse")

    left, right = st.columns(2)
    with left:
        st.markdown("**Precision against recall**")
        fig = go.Figure()
        for k, (name, color) in MODEL.items():
            cv = R["curves"][k]
            fig.add_scatter(x=cv["recall"], y=cv["precision"], name=name, mode="lines", line=dict(color=color, width=2),
                            hovertemplate=name + "<br>Recall %{x:.0%}, precision %{y:.0%}<extra></extra>")
        fig = style(fig, 360, "Share of fraud caught", "Share of flags that are correct")
        fig.update_xaxes(tickformat=".0%", range=[0, 1.01]); fig.update_yaxes(tickformat=".0%", range=[0, 1.03])
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("**Fraud caught, by type**")
        names = {"bust_out": "Synthetic identity", "device_farm": "Ring: phone farm", "distributed": "Ring: distributed",
                 "low_and_slow": "Ring: low and slow"}
        rows = [{**r, "label": f"{names[r['archetype']]} ({r['accounts']})"} for r in R["by_fraud_type"]]
        st.plotly_chart(grouped_bars(rows, "label", "recall", 360), use_container_width=True)

    st.markdown("**All metrics**")
    t = pd.DataFrame({name: {"PR-AUC": f"{m['pr_auc']:.3f}", "Precision in top 100": f"{m['precision_at_100']:.0%}",
                             "Recall at 0.1% false positives": f"{m['recall_at_fpr_0.001']:.0%}",
                             "Recall at 0.5% false positives": f"{m['recall_at_fpr_0.005']:.0%}",
                             "Light check: precision / recall": f"{m['step_up']['precision']:.0%} / {m['step_up']['recall']:.0%}",
                             "Hold: precision / recall": f"{m['hold']['precision']:.0%} / {m['hold']['recall']:.0%}"}
                      for k, (name, _) in MODEL.items() for m in [R["models"][k]]})
    st.table(t)
    if ROB:
        s = ROB["summary"]
        st.caption(f"Repeated on {len(ROB['seeds'])} separately generated worlds, PR-AUC averaged "
                   + ", ".join(f"{s[k]['pr_auc']['mean']:.2f} ± {s[k]['pr_auc']['sd']:.2f} ({MODEL[k][0]})" for k in MODEL) + ".")

with tab_rings:
    st.subheader(f"{len(CL)} suspected rings as of the last day")
    st.caption("A ring is listed when at least three new accounts are tightly linked and two or more are flagged.")
    label = {r.cluster_id: f"Group {i + 1}: {r.accounts} accounts, average score {100 * r.mean_score:.0f}" for i, r in enumerate(CL.itertuples())}
    if label:
        cid = st.selectbox("Choose a group", list(label), format_func=label.get)
        row, mem = CL.set_index("cluster_id").loc[cid], ACC[ACC.cluster_id == cid].sort_values("opened_day")
        c = st.columns(4)
        c[0].metric("Accounts flagged", f"{row.flagged:.0f} of {row.accounts:.0f}")
        c[1].metric("Received so far", f"₦{row.total_in / 1e6:,.1f}m")
        c[2].metric("Sent to crypto", f"₦{row.crypto_total / 1e6:,.1f}m")
        c[3].metric("Opened over", f"{row.last_opened - row.first_opened:.0f} days")
        left, right = st.columns([3, 2])
        with left:
            links = LINKS[LINKS.cluster_id == cid]
            G = nx.Graph()
            G.add_nodes_from(mem.index)
            for e in links.itertuples():
                if e.account_id in mem.index:
                    G.add_edge(e.account_id, (e.etype, e.entity))
            pos = nx.spring_layout(G, seed=3, k=1.6 / np.sqrt(max(len(G), 1)), iterations=120)
            fig = go.Figure()
            ex, ey = [], []
            for a, b in G.edges:
                ex += [pos[a][0], pos[b][0], None]; ey += [pos[a][1], pos[b][1], None]
            fig.add_scatter(x=ex, y=ey, mode="lines", line=dict(color="#c2c2c2", width=1), hoverinfo="skip", showlegend=False)
            for et, (nm, sym) in ENTITY.items():
                nodes = [n for n in G.nodes if isinstance(n, tuple) and n[0] == et]
                if nodes:
                    fig.add_scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers", name=f"Shared {nm.lower()}",
                                    marker=dict(symbol=sym, size=11, color=MUTED, line=dict(color=SURFACE, width=2)),
                                    text=[f"{nm} used by {G.degree(n)} accounts here" for n in nodes], hovertemplate="%{text}<extra></extra>")
            for tr, (nm, color) in TIER.items():
                m = mem[mem.tier == tr]
                if len(m):
                    fig.add_scatter(x=[pos[a][0] for a in m.index], y=[pos[a][1] for a in m.index], mode="markers", name=nm,
                                    marker=dict(size=20, color=color, line=dict(color=SURFACE, width=2)),
                                    text=[f"{a}<br>Score {100 * s:.0f}" for a, s in zip(m.index, m.score)], hovertemplate="%{text}<extra></extra>")
            fig = style(fig, 480)
            fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Circles are accounts, coloured by suggested action. Grey shapes are what they share.")
        with right:
            st.markdown("**Members, in order of opening**")
            st.dataframe(pd.DataFrame({"Account": mem.index, "Opened (day)": mem.opened_day.round(0).astype(int), "Score": (100 * mem.score).round(0).astype(int),
                                       "Action": mem.tier.map(lambda x: TIER[x][0]), "Received (₦)": mem.total_in.round(0)}),
                         hide_index=True, use_container_width=True, height=360,
                         column_config={"Received (₦)": st.column_config.NumberColumn(format="%d")})
            with st.expander("Reveal the true label"):
                st.write(f"{row.true_fraud:.0f} of {row.accounts:.0f} accounts are fraudulent"
                         + (f" (simulated ring {row.ring_id}, type: {row.archetype.replace('_', ' ')})." if row.true_fraud else "."))

with tab_account:
    st.subheader("Why an account was scored the way it was")
    tier = st.radio("Show accounts with this action", list(TIER), format_func=lambda t: TIER[t][0], horizontal=True)
    pool = ACC[ACC.tier == tier].sort_values("score", ascending=False)
    if pool.empty:
        st.info("No accounts at this level.")
    else:
        aid = st.selectbox("Account", pool.index, format_func=lambda a: f"{a}, score {100 * pool.score[a]:.0f}")
        a, act = pool.loc[aid], json.loads(pool.loc[aid].action)
        left, right = st.columns([3, 2])
        with left:
            st.metric("Risk score", f"{100 * a.score:.0f} / 100")
            st.markdown("**Main reasons**")
            why = json.loads(a.reasons)
            for w in why:
                st.markdown(f"- {w['reason']}")
            if not why:
                st.write("Nothing stands out.")
            st.markdown("**Suggested action**")
            st.info(act["detail"])
        with right:
            st.markdown("**Profile**")
            st.table(pd.DataFrame({"": {"Declared name": a.full_name, "BVN name": a.bvn_name, "Email": a.email, "Account age": f"{a.account_age_days:.0f} days",
                                        "Linked accounts": f"{a.n_neighbours:.0f}"}}))
            st.markdown("**What moved the score**")
            parts = json.loads(a.parts)
            v = list(parts.values())
            fig = go.Figure(go.Bar(x=v, y=[k.title() for k in parts], orientation="h", text=[f"{i:+.1f}" for i in v], textposition="outside",
                                   cliponaxis=False, marker=dict(color=["#dc3c3d" if i > 0 else "#257de0" for i in v], cornerradius=4),
                                   hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
            fig = style(fig, 200, "Lower risk ← → Higher risk (log-odds)")
            fig.update_yaxes(showgrid=False)
            pad = max(map(abs, v)) * 1.25 + 0.1
            fig.update_xaxes(range=[-pad, pad])
            st.plotly_chart(fig, use_container_width=True)

with tab_fair:
    st.subheader("Who gets challenged by mistake")
    pooled = bool(ROB and ROB.get("fairness_pooled"))
    rows = ROB["fairness_pooled"] if pooled else R["fairness"]
    st.caption("Share of honest users sent to a check or hold" + (f", pooled over {len(ROB['seeds'])} simulated worlds." if pooled else " in the test period."))
    rows = [{**r, "group": r["group"].replace("Name group: ", "Name origin: ").replace("southsouth", "south-south").replace("igbo", "Igbo")
             .replace("yoruba", "Yoruba")} for r in rows]
    trader = next(r for r in rows if r["group"] == "P2P crypto traders")
    st.plotly_chart(grouped_bars([r for r in rows if r is not trader], "group", "fpr", 720), use_container_width=True)
    st.markdown("**Hardest group: honest P2P crypto traders**")
    st.caption("They receive money from many strangers and send it to crypto within the hour, just as mules do. Shown separately because the scale differs.")
    for col, (k, (name, _)) in zip(st.columns(3), MODEL.items()):
        col.metric(name, f"{trader[f'fpr_{k}']:.1%} challenged")
    with st.expander("Counts behind the chart"):
        st.dataframe(pd.DataFrame(rows)[["group", "honest_users"] + [f"flagged_{k}" for k in MODEL]].rename(
            columns={"group": "Group", "honest_users": "Honest users", **{f"flagged_{k}": MODEL[k][0] for k in MODEL}}),
            hide_index=True, use_container_width=True)
    st.markdown("**Monthly impact for a fintech opening 100,000 accounts**")
    names = {"good_users_challenged": "Honest users challenged", "good_users_lost": "Honest users who leave", "fraud_accounts_caught": "Fraud accounts caught",
             "fraud_accounts_missed": "Fraud accounts missed", "false_alarms_per_catch": "False alarms per fraud account caught"}
    st.table(pd.DataFrame({MODEL[k][0]: {n: f"{R['impact'][k][m]:,.1f}" if "per_catch" in m else f"{R['impact'][k][m]:,.0f}" for m, n in names.items()} for k in MODEL}))
    ia = R["impact_assumptions"]
    st.caption(f"Assumes {ia['assumed_real_prevalence']:.1%} of new accounts are fraudulent and {ia['churn_if_stepped_up']:.0%} of wrongly challenged users leave. "
               "These two figures are illustrative.")


@st.cache_resource
def review_store():
    seed_cases()
    return CaseStore(CASE_DIR / "cases.db", AuditLog(CASE_DIR / "audit.db"))


with tab_queue:
    store = review_store()
    st.subheader("Cases waiting for a person")
    st.caption("One analyst proposes an outcome and a different one approves it. Appeals come first. "
               "This demo has no login, so analyst names are taken on trust.")
    status = st.radio("Show", ["open", "awaiting_approval", "closed"], horizontal=True,
                      format_func={"open": "To review", "awaiting_approval": "Awaiting approval", "closed": "Closed"}.get)
    found = store.list(status)
    if not found:
        st.info("Nothing here.")
    else:
        kind = {"alert": "Alert", "appeal": "Customer appeal"}
        cid = st.selectbox("Case", [c["case_id"] for c in found],
                           format_func={c["case_id"]: f"{kind[c['kind']]}: {c['account_id']}, score {c['score']:.0f}" for c in found}.get)
        case = store.get(cid)
        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Why it was flagged**")
            for w in case["reasons"]:
                st.markdown(f"- {w}")
            if case["kind"] == "appeal":
                st.markdown("**What the customer says**")
                st.write(case["note"])
            if case["hold_until"]:
                st.caption("Transfers on hold until " + case["hold_until"][:16].replace("T", " ") + " UTC" if case["hold_active"] else "The 24-hour hold has ended.")
        with right:
            who = st.text_input("Your name", key="analyst")
            try:
                if status == "open":
                    outcome = st.selectbox("Outcome", ["cleared", "confirmed_fraud"], format_func={"cleared": "Clear the account", "confirmed_fraud": "Confirm fraud"}.get)
                    note = st.text_area("Reason")
                    if st.button("Propose outcome", type="primary", disabled=not (who.strip() and note.strip())):
                        store.propose(cid, who.strip(), outcome, note)
                        st.rerun()
                elif status == "awaiting_approval":
                    st.write(f"{case['maker']} proposes: **{'clear the account' if case['outcome'] == 'cleared' else 'confirm fraud'}**")
                    st.write(case["note"])
                    a, b = st.columns(2)
                    if a.button("Approve", type="primary", disabled=not who.strip()):
                        store.review(cid, who.strip(), True)
                        st.rerun()
                    if b.button("Send back", disabled=not who.strip()):
                        store.review(cid, who.strip(), False)
                        st.rerun()
                else:
                    st.write(f"Outcome: **{(case['outcome'] or 'moved to appeal').replace('_', ' ')}**")
                    if case["checker"]:
                        st.write(f"Proposed by {case['maker']}, approved by {case['checker']}")
            except CaseError as e:
                st.error(str(e))
    check = store.audit.verify()
    (st.success if check["valid"] else st.error)(f"Decision log: {check['records']:,} records, " + (
        "no tampering found." if check["valid"] else f"broken at record {check['first_bad_record']}."))

with tab_stress:
    if not (ROB and "label_study" in ROB):
        st.info("Run `python run.py robustness` to fill this tab.")
    else:
        n = len(ROB["seeds"])
        pm = lambda d: f"{d['mean']:.2f} ± {d['sd']:.2f}"  # noqa: E731
        st.subheader("Does a neural network do better?")
        st.caption(f"Average over {n} simulated worlds. Same accounts, same time splits, same false-alarm budget.")
        rows = {"tabular": "Trees, no graph", "graph": "Trees + graph (shipped)", "gnn": "Graph neural network", "blend": "Trees and network blended"}
        S = ROB["summary"]
        st.table(pd.DataFrame({v: {"PR-AUC": pm(S[k]["pr_auc"]), "Fraud caught at 0.5% false alarms": f"{S[k]['recall_at_fpr_0.005']['mean']:.0%}",
                                   "Precision in top 100": f"{S[k]['precision_at_100']['mean']:.0%}", "Synthetic identities caught": f"{S[k]['synthetic_recall']['mean']:.0%}"}
                               for k, v in rows.items()}).T)
        L = ROB["label_study"]
        left, right = st.columns(2)
        with left:
            st.subheader("When fraud reports arrive late")
            st.caption(f"On training day, only {L['fraud_reported_by_training_day']['mean']:.0%} of fraud had been reported.")
            names = {"perfect": "Perfect labels (impossible)", "naive": "Use whatever has arrived", "wait": "Leave out the newest month", "corrected": "Correct for missing reports"}
            st.table(pd.DataFrame({v: {"PR-AUC": pm(L["handling"][k]["pr_auc"]), "Fraud caught at 0.5% false alarms": f"{L['handling'][k]['recall_at_fpr_0.005']['mean']:.0%}"}
                                   for k, v in names.items()}).T)
        with right:
            st.subheader("When the model gets old")
            st.caption("Performance on the newest month, by days since the model was trained.")
            st.table(pd.DataFrame({("Just retrained" if k == "0" else f"{k} days old"): {"PR-AUC": pm(v["pr_auc"]), "Fraud caught at 0.5% false alarms": f"{v['recall_at_fpr_0.005']['mean']:.0%}"}
                                   for k, v in sorted(L["model_age_days"].items(), key=lambda kv: int(kv[0]))}).T)
    if EXT:
        st.subheader("On data someone else made")
        w, t = EXT["mule_wallets"], EXT["transactions"]
        st.caption(f"NSMMF-250K: synthetic Nigerian mobile money, {w['wallets']:,} wallets. Its {w['mules']} mules work alone rather than in rings.")
        a, b = st.columns(2)
        nm = {"senders_only": "Count of senders only", "tabular": "Trees, no graph", "graph": "Trees + graph", "gnn": "Graph neural network"}
        a.markdown("**Finding mule wallets**")
        a.table(pd.DataFrame({v: {"PR-AUC": f"{w['models'][k]['pr_auc']:.3f}", "Found at 5% false alarms": f"{w['models'][k]['recall_at_fpr_0.05']:.0%}"} for k, v in nm.items()}).T)
        nm = {"tabular": "Dataset's own inputs", "history": "+ account history", "graph": "+ history and graph"}
        b.markdown("**Finding fraudulent transactions**")
        b.table(pd.DataFrame({v: {"PR-AUC": f"{t['models'][k]['pr_auc']:.3f}", "Caught at 0.5% false alarms": f"{t['models'][k]['recall_at_fpr_0.005']:.0%}"} for k, v in nm.items()}).T)
