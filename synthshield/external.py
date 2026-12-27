"""Outside test on NSMMF-250K: Nigerian mobile-money data simulated by somebody else.

Source: kaggle.com/datasets/elenwai/nsmmf-synthetic-fraud-dataset (CC0, synthetic).
The method is applied as it stands. Nothing here was tuned after seeing a score.

Mapping choices, fixed in advance:
  - agent cash-out plays the role crypto plays in the main project, as the way money leaves;
  - fields the dataset lacks (BVN names, liveness, shared phones) stay missing;
  - a mule is a wallet that received at least one transfer labelled `mule_activity`.
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from .config import DATA_DIR, REPORT_DIR
from .evaluate import recall_at_fpr
from .features import BEHAVIOUR_FEATURES, FULL_FEATURES, TABULAR_FEATURES, compute
from .gnn import GNNModel, Graph
from .graph import GRAPH_FEATURES, build_links
from .model import PARAMS, ROUNDS

PATH = DATA_DIR / "external" / "nsmmf" / "nsmmf_full.csv"
DAYS, SPLIT_DAY, GNN_EPOCHS = 90, 60, 60
# Inputs the dataset's author marks as usable before a transaction is authorised.
AUTHOR_NUMERIC = ["amount", "sender_balance_before", "sender_account_age_days", "receiver_account_age_days", "kyc_level", "is_new_device",
                  "days_on_current_device", "sim_changed_last_7d", "location_changed", "hour", "day_of_week", "is_weekend",
                  "transactions_last_1h", "transactions_last_24h", "amount_last_24h", "avg_amount_30d", "amount_deviation_ratio",
                  "time_since_last_tx_min", "unique_recipients_24h", "is_new_recipient", "days_since_last_activity", "cashout_amount_24h",
                  "prior_failed_attempts_24h", "is_unusual_hour", "receiver_incoming_tx_24h", "receiver_unique_senders_24h",
                  "minutes_since_recent_incoming", "agent_transactions_today", "agent_cashout_today", "agent_unique_customers_today"]
AUTHOR_CATEGORICAL = ["transaction_type", "initiation_channel", "geo_zone", "urban_rural", "device_type"]


def load(path=PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Download nsmmf_full.csv from kaggle.com/datasets/elenwai/nsmmf-synthetic-fraud-dataset to {path}")
    d = pd.read_csv(path, parse_dates=["timestamp"], low_memory=False)
    d["day"] = (d.timestamp - d.timestamp.min().normalize()).dt.total_seconds() / 86400
    return d.sort_values("day", kind="stable", ignore_index=True)


def to_synthshield(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reshape into the project's own tables: wallet profile, money in and out, and links."""
    ok = d[d.status == "successful"]
    cash_in, p2p = ok.transaction_type == "CASH_IN", ok.transaction_type == "P2P_TRANSFER"
    chan = np.where(ok.transaction_type == "CASH_OUT", "crypto", "transfer")
    col = lambda acct, cp, direction, own, sel: pd.DataFrame(  # noqa: E731
        {"account_id": ok[acct], "day": ok.day, "direction": direction, "amount": ok.amount, "channel": chan,
         "counterparty": ok[cp], "own_name": own})[sel]
    tx = pd.concat([col("sender_id", "receiver_id", "out", False, ~cash_in), col("sender_id", "receiver_id", "in", True, cash_in),
                    col("receiver_id", "sender_id", "in", False, p2p)]).sort_values("day", kind="stable", ignore_index=True)
    age = pd.concat([d[["sender_id", "day", "sender_account_age_days"]].set_axis(["account_id", "day", "age"], axis=1),
                     d.loc[d.transaction_type == "P2P_TRANSFER", ["receiver_id", "day", "receiver_account_age_days"]].set_axis(["account_id", "day", "age"], axis=1)])
    age = age.drop_duplicates("account_id").set_index("account_id")
    static = pd.DataFrame({"opened_day": age.day - age.age}).sort_index()
    static["kyc_tier"] = d.drop_duplicates("sender_id").set_index("sender_id")["kyc_level"].reindex(static.index)
    for c in TABULAR_FEATURES:
        if c not in static and c not in BEHAVIOUR_FEATURES:
            static[c] = np.nan
    accounts = static.reset_index()[["account_id", "opened_day"]]
    links = build_links(accounts, pd.DataFrame(columns=["account_id", "day", "device", "ip"]), tx)
    return static, tx, links


def snapshot(static, tx, links, as_of) -> pd.DataFrame:
    none = pd.DataFrame({"n_devices": np.nan, "watchlist_hits": np.nan}, index=static.index)
    return compute(static, tx[tx.day < as_of], links[links.day < as_of], as_of, none)


def _lgb(X, y, seeds) -> list:
    return [lgb.train({**PARAMS, "seed": s}, lgb.Dataset(X, y), ROUNDS) for s in seeds]


def _fold(f: pd.DataFrame, g: Graph, y: np.ndarray, rep: int, tr: np.ndarray, te: np.ndarray):
    out = {}
    for name, cols in (("tabular", TABULAR_FEATURES), ("graph", FULL_FEATURES)):
        X = f[cols].astype(float)
        out[name] = np.mean([b.predict(X.iloc[te]) for b in _lgb(X.iloc[tr], y[tr], range(rep * 10, rep * 10 + 3))], axis=0)
    torch.set_num_threads(3)
    m = GNNModel()
    from sklearn.preprocessing import QuantileTransformer
    cols = [c for c in TABULAR_FEATURES if f[c].notna().any()]
    m.features = cols
    m.scaler = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0).fit(f[cols].astype(float).iloc[tr])
    x, rel = m._prepare(g)
    net, _ = m._train([(x, rel, torch.from_numpy(tr), torch.tensor(y[tr], dtype=torch.float32))], GNN_EPOCHS, rep)
    with torch.no_grad():
        out["gnn"] = torch.sigmoid(net(x, rel)).numpy()[te]
    return rep, te, out


def _summary(y, s) -> dict:
    top = np.argsort(-s, kind="stable")
    return {"pr_auc": float(average_precision_score(y, s)), "recall_at_fpr_0.005": recall_at_fpr(y, s, 0.005),
            "recall_at_fpr_0.05": recall_at_fpr(y, s, 0.05), "precision_at_40": float(y[top[:40]].mean())}


def _paired_ci(y, a, b, n=500) -> list[float]:
    """95% interval for the PR-AUC gain of `a` over `b`, resampling the same rows for both."""
    r, pos, neg, d = np.random.default_rng(0), np.flatnonzero(y == 1), np.flatnonzero(y == 0), []
    for _ in range(n):
        i = np.r_[r.choice(pos, len(pos)), r.choice(neg, len(neg))]
        d.append(average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i]))
    return [float(v) for v in np.percentile(d, [2.5, 97.5])]


def mule_wallets(d, static, tx, links, repeats=3, n_jobs=4) -> dict:
    """Which wallets are mules? Judged once at the end of the period, with cross-validation."""
    f = snapshot(static, tx, links, DAYS)
    y = f.index.isin(d.loc[d.fraud_type == "mule_activity", "receiver_id"]).astype(int)
    g = Graph.build(f, links)
    folds = [(r, tr, te) for r in range(repeats) for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(f, y)]
    res = Parallel(n_jobs=n_jobs)(delayed(_fold)(f, g, y, r, tr, te) for r, tr, te in folds)
    scores = {k: np.zeros((repeats, len(f))) for k in ("tabular", "graph", "gnn")}
    for r, te, out in res:
        for k, v in out.items():
            scores[k][r, te] = v
    mean = {k: v.mean(axis=0) for k, v in scores.items()}
    mean["senders_only"] = f["n_payers"].to_numpy(float)
    size = f.loc[y == 1, "cluster_size"]
    return {"wallets": len(f), "mules": int(y.sum()), "models": {k: _summary(y, s) for k, s in mean.items()},
            "gain_graph_vs_tabular_ci": _paired_ci(y, mean["graph"], mean["tabular"]),
            "gain_gnn_vs_tabular_ci": _paired_ci(y, mean["gnn"], mean["tabular"]),
            "mules_in_a_cluster": float((size >= 3).mean()), "mule_fast_out": float(f.loc[y == 1, "fast_out_ratio"].mean()),
            "honest_fast_out": float(f.loc[y == 0, "fast_out_ratio"].mean())}


def transactions(d, static, tx, links, n_jobs=4) -> dict:
    """Which transactions are fraud? Train on the first 60 days, test on the last 30."""
    snaps = Parallel(n_jobs=n_jobs)(delayed(snapshot)(static, tx[tx.day < k], links[links.day < k], float(k)) for k in range(7, DAYS))
    cols = [c for c in BEHAVIOUR_FEATURES + GRAPH_FEATURES if snaps[-1][c].notna().any()]
    hist = pd.concat([s[cols].astype(np.float32).assign(k=k) for k, s in zip(range(7, DAYS), snaps)]).set_index("k", append=True)
    d = d[d.day >= 7].copy()
    d["k"] = d.day.astype(int)                              # state as of the previous midnight
    base = pd.concat([d[AUTHOR_NUMERIC].astype(float), pd.get_dummies(d[AUTHOR_CATEGORICAL]).astype(float)], axis=1)
    extra = {}
    for side in ("sender", "receiver"):
        v = hist.reindex(pd.MultiIndex.from_arrays([d[f"{side}_id"], d.k]))
        v.index, v.columns = d.index, [f"past_{side}_{c}" for c in cols]
        extra[side] = v
    behaviour = [f"past_{s}_{c}" for s in extra for c in cols if c in BEHAVIOUR_FEATURES]
    everything = pd.concat([base, *extra.values()], axis=1)
    sets = {"tabular": base, "history": pd.concat([base, everything[behaviour]], axis=1), "graph": everything}
    tr, te = (d.day < SPLIT_DAY).to_numpy(), (d.day >= SPLIT_DAY).to_numpy()
    y = d.is_fraud.to_numpy()
    s = {k: np.mean([b.predict(X[te]) for b in _lgb(X[tr], y[tr], range(5))], axis=0) for k, X in sets.items()}
    yt, kind = y[te], d.fraud_type.to_numpy()[te]
    by_type = []
    # Mule wallets recur, so also score those the model never met as a mule during training.
    met = set(d.loc[tr & (d.fraud_type == "mule_activity").to_numpy(), "receiver_id"])
    fresh = (kind == "mule_activity") & ~d.receiver_id[te].isin(met).to_numpy()
    groups = {**{t: kind == t for t in sorted(set(kind) - {"none"})}, "mule_activity_new_wallets": fresh}
    for t, sel in groups.items():
        row = {"fraud_type": t, "transactions": int(sel.sum())}
        for k in s:
            cut = np.sort(s[k][yt == 0])[::-1][int(0.005 * (yt == 0).sum())]
            row[f"recall_{k}"] = float((s[k][sel] > cut).mean()) if sel.any() else None
        by_type.append(row)
    return {"test_transactions": int(te.sum()), "test_fraud": int(yt.sum()), "models": {k: _summary(yt, v) for k, v in s.items()},
            "gain_graph_vs_tabular_ci": _paired_ci(yt, s["graph"], s["tabular"]), "by_type": by_type}


def run_external(save=True) -> dict:
    d = load()
    static, tx, links = to_synthshield(d)
    out = {"source": "NSMMF-250K v1.1 (CC0), synthetic Nigerian mobile money"}
    for part in (mule_wallets, transactions):
        out[part.__name__] = part(d, static, tx, links)
    if save:
        REPORT_DIR.mkdir(exist_ok=True)
        (REPORT_DIR / "external.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
