"""Evaluation at the operating points a fintech would actually run."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from .config import HEADLINE_TIER, IMPACT


def split_table(table: pd.DataFrame, splits: dict[str, list[int]]) -> dict[str, pd.DataFrame]:
    """Temporal split. Any ring already seen in an earlier split is removed from later ones."""
    out, seen = {}, set()
    for name in ("train", "val", "test"):
        part = table[table.cohort.isin(splits[name])]
        part = part[~part.ring_id.isin(seen)]
        out[name] = part
        seen |= set(part.ring_id.dropna())
    return out


def recall_at_fpr(y, s, fpr) -> float:
    f, t, _ = roc_curve(y, s)
    return float(t[f <= fpr].max())


def metrics(y: np.ndarray, s: np.ndarray, thresholds: dict[str, float]) -> dict:
    order = np.argsort(-s, kind="stable")
    m = {"pr_auc": float(average_precision_score(y, s)), "positives": int(y.sum()), "negatives": int((1 - y).sum())}
    for k in (50, 100, 200):
        m[f"precision_at_{k}"] = float(y[order[:k]].mean())
    for f in (0.001, 0.005, 0.01):
        m[f"recall_at_fpr_{f}"] = recall_at_fpr(y, s, f)
    pi = IMPACT["assumed_real_prevalence"]
    for tier, t in thresholds.items():
        hit = s >= t
        tp, fp = int((hit & (y == 1)).sum()), int((hit & (y == 0)).sum())
        rec, fpr = tp / y.sum(), fp / (y == 0).sum()
        m[tier] = {"threshold": t, "precision": tp / max(tp + fp, 1), "recall": rec, "fpr": fpr, "tp": tp, "fp": fp,
                   "precision_at_real_prevalence": rec * pi / max(rec * pi + fpr * (1 - pi), 1e-12)}
    return m


def bootstrap_ci(y, scores: dict[str, np.ndarray], n: int = 300, seed: int = 0) -> dict:
    """95% intervals, resampling accounts. `diff_*` compares two models on the same resamples."""
    r = np.random.default_rng(seed)
    res = {k: {"pr_auc": [], "recall_at_fpr_0.005": []} for k in scores}
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        for k, s in scores.items():
            res[k]["pr_auc"].append(average_precision_score(y[i], s[i]))
            res[k]["recall_at_fpr_0.005"].append(recall_at_fpr(y[i], s[i], 0.005))
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    out = {k: {m: ci(v) for m, v in d.items()} for k, d in res.items()}
    for a, b in (("graph", "tabular"), ("graph", "rules"), ("graph_sensitive", "graph")):
        if a in res and b in res:
            out[f"diff_{a}_vs_{b}"] = {m: ci(np.subtract(res[a][m], res[b][m])) for m in res[a]}
    return out


def curves(y, scores: dict[str, np.ndarray]) -> dict:
    out = {}
    for k, s in scores.items():
        p, r, _ = precision_recall_curve(y, s)
        # Keep every recall step; at each one the highest precision is the last threshold reaching it.
        i = np.flatnonzero(np.r_[r[:-1] != r[1:], True])
        out[k] = {"precision": p[i].tolist(), "recall": r[i].tolist()}
    return out


def impact(tier: dict) -> dict:
    """What an operating point means per month for a mid-size fintech. Inputs are assumptions."""
    n, pi = IMPACT["new_accounts_per_month"], IMPACT["assumed_real_prevalence"]
    good_hit, bad_hit = n * (1 - pi) * tier["fpr"], n * pi * tier["recall"]
    review = (good_hit + bad_hit) * IMPACT["review_cost_ngn"]
    churn = good_hit * IMPACT["churn_if_stepped_up"] * IMPACT["customer_value_ngn"]
    return {"good_users_challenged": good_hit, "good_users_lost": good_hit * IMPACT["churn_if_stepped_up"],
            "fraud_accounts_caught": bad_hit, "fraud_accounts_missed": n * pi * (1 - tier["recall"]),
            "false_alarms_per_catch": good_hit / max(bad_hit, 1e-9), "review_and_churn_cost_ngn": review + churn}


def slices(test: pd.DataFrame, scores: dict[str, np.ndarray], thresholds: dict[str, dict]) -> list[dict]:
    """False-positive rate among honest users, by group. This is the lock-out check."""
    groups = {
        "All honest users": np.ones(len(test), bool),
        "Email from another culture": (test.cultural_mismatch == 1).to_numpy(),
        "Email unlike own name": (test.email_name_sim < 0.6).to_numpy(),
        "BVN name differs (naive match < 0.5)": (test.naive_name_sim < 0.5).to_numpy(),
        "Living outside home state": (test.state_mismatch == 1).to_numpy(),
        "Agent-onboarded": (test.agent_onboarded == 1).to_numpy(),
        "Shares a device": (test.device_degree > 1).to_numpy(),
        "P2P crypto traders": (test.segment == "p2p_trader").to_numpy(),
        "Lump-sum forwarders": (test.segment == "forwarder").to_numpy(),
        **{f"Name group: {g}": (test.name_group == g).to_numpy() for g in ("north", "yoruba", "igbo", "southsouth")},
    }
    honest = (test.is_fraud == 0).to_numpy()
    rows = []
    for g, mask in groups.items():
        sel = mask & honest
        row = {"group": g, "honest_users": int(sel.sum())}
        for k, s in scores.items():
            row[f"flagged_{k}"] = int((s[sel] >= thresholds[k][HEADLINE_TIER]).sum())
            row[f"fpr_{k}"] = row[f"flagged_{k}"] / max(sel.sum(), 1)
        rows.append(row)
    return rows


def by_fraud_type(test: pd.DataFrame, scores: dict[str, np.ndarray], thresholds: dict[str, dict]) -> list[dict]:
    rows = []
    for a, g in test[test.is_fraud == 1].groupby("archetype"):
        i = test.index.get_indexer(g.index)
        rows.append({"archetype": a, "accounts": len(g),
                     **{f"recall_{k}": float((s[i] >= thresholds[k][HEADLINE_TIER]).mean()) for k, s in scores.items()}})
    return rows


def replay(snaps: dict[float, pd.DataFrame], scorers: dict, thresholds: dict[str, dict], labels: pd.DataFrame,
           tx: pd.DataFrame, start: float) -> dict:
    """Re-score new accounts every few days, as production would, and see how early each ring is caught."""
    lab = labels.set_index("account_id")
    first = {k: {} for k in scorers}
    opened: dict[str, float] = {}
    for day in sorted(snaps):
        f = snaps[day]
        f = f[(f.opened_day >= start)]
        opened.update(f.opened_day.to_dict())
        for k, fn in scorers.items():
            for a in f.index[fn(f) >= thresholds[k][HEADLINE_TIER]]:
                first[k].setdefault(a, day)
    pop = lab.loc[list(opened)].assign(opened_day=pd.Series(opened))
    # Judge only rings that launched inside the window; their members are all unseen.
    ring_launch = lab[lab.fraud_type == "mule"].join(pd.Series(opened, name="o")).groupby("ring_id")["o"].agg(["min", "size", "count"])
    rings = ring_launch[(ring_launch["count"] == ring_launch["size"]) & (ring_launch["size"] >= 4)]
    mem = pop[pop.ring_id.isin(rings.index)]
    money = tx[(tx.direction == "in") & tx.account_id.isin(mem.index)][["account_id", "day", "amount"]].copy()
    money["ring_id"] = money.account_id.map(mem.ring_id)
    honest = pop.index[pop.is_fraud == 0]
    out = {"rings": len(rings), "honest_users": len(honest)}
    for k in scorers:
        fk = pd.Series(first[k], dtype=float)
        caught = mem.assign(f=fk.reindex(mem.index)).groupby("ring_id")["f"].agg(["min", "count"])
        lag = (caught["min"] - rings["min"]).dropna()
        by_acct = money.day >= money.account_id.map(fk).fillna(np.inf)
        by_ring = money.day >= money.ring_id.map(caught["min"]).fillna(np.inf)
        out[k] = {
            "rings_caught": int((caught["count"] > 0).sum()),
            "median_days_to_first_flag": float(lag.median()),
            "median_members_open_at_first_flag": float(np.median(
                [(mem[mem.ring_id == r].opened_day < caught.loc[r, "min"]).mean() for r in lag.index])),
            "inflow_after_account_flag": float(money.amount[by_acct].sum() / money.amount.sum()),
            "inflow_after_ring_flag": float(money.amount[by_ring].sum() / money.amount.sum()),
            "cumulative_fpr": float(np.isin(honest, fk.index).mean()),
        }
    return out
