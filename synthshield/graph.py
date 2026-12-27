"""Entity graph: accounts linked through shared devices, networks, payers and beneficiaries.

An entity shared by few accounts is strong evidence; one shared by hundreds (a carrier IP, a
biller, an employer) is none. Each link is therefore weighted by type and by rarity, and
entities above a popularity cap are ignored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

TYPE_WEIGHT = {"device": 1.5, "phone": 1.2, "kin": 0.8, "address": 0.8, "beneficiary": 0.8, "payer": 0.6, "ip": 0.4}
DEGREE_CAP = {"device": 60, "phone": 25, "kin": 15, "address": 25, "beneficiary": 25, "payer": 25, "ip": 40}
CONTACT_COLUMNS = {"address": "address", "phone": "phone", "next_of_kin": "kin"}
# Two accounts join the same cluster only above this pair weight. A shared device or phone number is
# enough on its own; a shared address, next of kin, beneficiary, payer or network is not, and needs a second independent link. Without
# that rule, one-off transfers chain thousands of honest users into a single giant "cluster".
STRONG_LINK = 0.42


def link_weight(etype_weight, degree):
    return etype_weight / np.log2(np.maximum(degree, 4))

# Neighbour attributes averaged over the graph (one step of feature propagation, as in SIGN/GCN).
PROPAGATED = ["fast_out_ratio", "crypto_share", "third_party_ratio", "passthrough", "max_in_24h", "email_name_sim",
              "bvn_name_sim", "dob_match", "sim_age_days", "bvn_age_days", "liveness_score", "account_age_days"]
GRAPH_FEATURES = (["n_neighbours", "link_strength", "max_link", "device_degree", "phone_degree", "kin_degree", "address_degree", "strangers_sharing", "beneficiary_shared", "payer_shared", "ip_shared",
                   "link_types", "cluster_size", "cluster_open_spread", "cluster_fast_share", "cluster_crypto_share"]
                  + [f"nbr_{c}" for c in PROPAGATED])


def build_links(accounts: pd.DataFrame, logins: pd.DataFrame, tx: pd.DataFrame, shared_only: bool = True) -> pd.DataFrame:
    """First time each account touched each entity: [account_id, etype, entity, day]."""
    parts = []
    for col, etype in (("device", "device"), ("ip", "ip")):
        parts.append(logins[["account_id", col, "day"]].rename(columns={col: "entity"}).assign(etype=etype))
    for direction, etype in (("in", "payer"), ("out", "beneficiary")):
        t = tx.loc[(tx.direction == direction) & ~tx.own_name, ["account_id", "counterparty", "day"]]
        parts.append(t.rename(columns={"counterparty": "entity"}).assign(etype=etype))
    for col, etype in CONTACT_COLUMNS.items():
        if col in accounts:
            parts.append(accounts[["account_id", col, "opened_day"]].rename(columns={col: "entity", "opened_day": "day"})
                         .assign(etype=etype).dropna(subset=["entity"]))
    # An account that receives transfers is itself an entity its senders share.
    parts.append(pd.DataFrame({"account_id": accounts.account_id, "entity": accounts.account_id,
                               "day": accounts.opened_day, "etype": "beneficiary"}))
    links = pd.concat(parts, ignore_index=True).sort_values("day", kind="stable")
    links = links.drop_duplicates(["account_id", "etype", "entity"])
    if not shared_only:
        return links.reset_index(drop=True)
    # Entities only ever seen with one account can never link anything.
    return links[links.duplicated(["etype", "entity"], keep=False)].reset_index(drop=True)


def adjacency(ids: pd.Index, links: pd.DataFrame) -> tuple[sparse.csr_matrix, pd.DataFrame]:
    """Weighted account-account matrix, plus each usable link annotated with its entity's degree."""
    links = links[links.account_id.isin(ids)].copy()
    links["degree"] = links.groupby(["etype", "entity"])["account_id"].transform("size")
    usable = links[(links.degree >= 2) & (links.degree <= links.etype.map(DEGREE_CAP))].copy()
    n = len(ids)
    if usable.empty:
        return sparse.csr_matrix((n, n)), usable
    usable["row"] = ids.get_indexer(usable.account_id)
    ent = usable.groupby(["etype", "entity"]).ngroup().to_numpy()
    w = link_weight(usable.etype.map(TYPE_WEIGHT).to_numpy(float), usable.degree.to_numpy())
    B = sparse.csr_matrix((np.sqrt(w), (usable["row"], ent)), shape=(n, ent.max() + 1))
    W = (B @ B.T).tocsr()
    W.setdiag(0)
    W.eliminate_zeros()
    return W, usable


def strong_clusters(W: sparse.csr_matrix) -> np.ndarray:
    S = W.copy()
    S.data = np.where(S.data >= STRONG_LINK - 1e-9, 1.0, 0.0)
    S.eliminate_zeros()
    return connected_components(S, directed=False)[1]


def strangers_sharing(base: pd.DataFrame, usable: pd.DataFrame) -> pd.Series:
    """How many people with a different surname share this person's private details.

    Families share phones, homes and next of kin, usually with one surname. Fabricated identities
    share them between people who have nothing else in common. Large groups (agents, hostels) are
    left out, because strangers are expected there.
    """
    if "surname" not in base:
        return pd.Series(np.nan, index=base.index)
    u = usable[usable.etype.isin(["device", "phone", "kin", "address"]) & (usable.degree <= 6)]
    u = u.assign(surname=base["surname"].reindex(u.account_id).to_numpy())
    same = u.groupby(["etype", "entity", "surname"])["account_id"].transform("size")
    return (u.degree - same).groupby(u.account_id).sum().reindex(base.index).fillna(0).astype(float)


def graph_features(base: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """`base` holds each account's own features, indexed by account_id."""
    ids = base.index
    W, usable = adjacency(ids, links)
    out = pd.DataFrame(index=ids)
    strength = np.asarray(W.sum(axis=1)).ravel()
    out["n_neighbours"] = np.diff(W.indptr)
    out["link_strength"] = strength
    out["max_link"] = W.max(axis=1).toarray().ravel() if W.nnz else 0.0
    for t in ("device", "phone", "kin", "address"):
        out[f"{t}_degree"] = usable[usable.etype == t].groupby("account_id")["degree"].max().reindex(ids).fillna(1)
    out["strangers_sharing"] = strangers_sharing(base, usable)
    for t in ("beneficiary", "payer", "ip"):
        out[f"{t}_shared"] = usable[usable.etype == t].groupby("account_id").size().reindex(ids).fillna(0)
    out["link_types"] = usable.groupby("account_id")["etype"].nunique().reindex(ids).fillna(0)

    label = strong_clusters(W)
    out["cluster_id"] = label
    size = np.bincount(label)[label]
    out["cluster_size"] = size
    opened = base["opened_day"].to_numpy()
    out["cluster_open_spread"] = np.where(size > 1, pd.Series(opened).groupby(label).transform("std"), np.nan)
    # Cluster behaviour excluding the account itself, so the feature adds outside evidence only.
    for src, dst in (("fast_out_ratio", "cluster_fast_share"), ("crypto_share", "cluster_crypto_share")):
        x = (base[src].fillna(0).to_numpy() > 0.5).astype(float)
        out[dst] = np.where(size > 1, (np.bincount(label, x)[label] - x) / np.maximum(size - 1, 1), np.nan)

    # Neighbour averages, weighted by link strength; missing values do not dilute the mean.
    for c in PROPAGATED:
        v = base[c].to_numpy(float)
        ok = np.isfinite(v)
        den = W @ ok.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"nbr_{c}"] = np.where(den > 0, (W @ np.where(ok, v, 0.0)) / den, np.nan)
    return out


def ego_accounts(target: str, links_by_account: dict, links_by_entity: dict, max_accounts: int = 3000) -> set[str]:
    """Every account needed to reproduce `target`'s graph features exactly.

    Expands through usable entities until the target's strong cluster is closed.
    """
    seen, frontier = {target}, [target]
    context = {target}
    while frontier and len(context) < max_accounts:
        nxt = []
        for a in frontier:
            pair: dict[str, float] = {}
            for etype, entity in links_by_account.get(a, ()):
                members = links_by_entity[(etype, entity)]
                context.update(members if len(members) <= DEGREE_CAP[etype] else ())
                if 2 <= len(members) <= DEGREE_CAP[etype]:
                    w = link_weight(TYPE_WEIGHT[etype], len(members))
                    for m in members:
                        pair[m] = pair.get(m, 0.0) + w
            for m, w in pair.items():
                if w >= STRONG_LINK - 1e-9 and m not in seen:
                    seen.add(m)
                    nxt.append(m)
        frontier = nxt
    return context
