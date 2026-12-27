"""Point-in-time features. Nothing dated after `as_of` can influence a row."""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import COHORT_DAYS, GRAPH_WINDOW, WATCHLIST_DAY
from .graph import GRAPH_FEATURES, build_links, graph_features
from .identity import email_name_similarity, infer_group, naive_name_similarity, name_similarity, surname

IDENTITY_FEATURES = ["bvn_name_sim", "email_name_sim", "dob_match", "liveness_score", "sim_age_days", "bvn_age_days",
                     "kyc_tier", "agent_onboarded"]
BEHAVIOUR_FEATURES = ["account_age_days", "n_in", "n_out", "total_in", "avg_in", "max_in", "max_in_24h", "in_per_day",
                      "passthrough", "fast_out_ratio", "median_dwell_h", "crypto_share", "crypto_total", "third_party_ratio",
                      "n_payers", "payer_diversity", "n_beneficiaries", "night_share", "loan_share", "days_to_first_in",
                      "scale_up", "tier_utilisation", "n_devices", "watchlist_hits"]
TABULAR_FEATURES = IDENTITY_FEATURES + BEHAVIOUR_FEATURES
FULL_FEATURES = TABULAR_FEATURES + GRAPH_FEATURES
# Age, and proxies for ethnicity or internal migration. The shipped model never sees these; they
# exist so the audit can measure what leaving them out costs.
SENSITIVE_FEATURES = ["cultural_mismatch", "state_mismatch", "age"]

TIER_CAP = {1: 50_000, 2: 200_000, 3: 5_000_000}
FAST_HOURS = 2


def identity_features(accounts: pd.DataFrame) -> pd.DataFrame:
    a = accounts.set_index("account_id")
    out = pd.DataFrame(index=a.index)
    out["opened_day"] = a["opened_day"]
    out["surname"] = [surname(x) for x in a.full_name]      # only compared across linked accounts
    out["bvn_name_sim"] = [name_similarity(x, y) for x, y in zip(a.full_name, a.bvn_name)]
    out["naive_name_sim"] = [naive_name_similarity(x, y) for x, y in zip(a.full_name, a.bvn_name)]
    out["email_name_sim"] = [email_name_similarity(e, n) for e, n in zip(a.email, a.full_name)]
    for c in ("dob_match", "liveness_score", "sim_age_days", "bvn_age_days", "age", "kyc_tier"):
        out[c] = a[c].astype(float)
    out["agent_onboarded"] = (a.onboarding == "agent").astype(float)
    ng, eg = [infer_group(x) for x in a.full_name], [infer_group(x) for x in a.email]
    out["cultural_mismatch"] = [float(bool(x and y and x != y)) for x, y in zip(ng, eg)]
    out["name_group"] = a["name_group"]     # audit only
    out["state_mismatch"] = (a.home_state != a.login_state).astype(float)
    return out


def behaviour_features(static: pd.DataFrame, tx: pd.DataFrame, as_of: float) -> pd.DataFrame:
    """`tx` must already be limited to these accounts and to day < as_of, and sorted by day."""
    ids = static.index
    f = pd.DataFrame(index=ids)
    f["account_age_days"] = as_of - static["opened_day"]
    ti, to = tx[tx.direction == "in"], tx[tx.direction == "out"]
    gi, go = ti.groupby("account_id"), to.groupby("account_id")
    f["n_in"], f["n_out"] = gi.size(), go.size()
    f["total_in"], total_out = gi["amount"].sum(), go["amount"].sum()
    f["avg_in"], f["max_in"] = gi["amount"].mean(), gi["amount"].max()
    f[["n_in", "n_out", "total_in"]] = f[["n_in", "n_out", "total_in"]].fillna(0)
    daily = ti.groupby(["account_id", ti["day"].astype(int)])["amount"].sum()
    f["max_in_24h"] = daily.groupby(level=0).max()
    f["in_per_day"] = f.n_in / f.account_age_days.clip(lower=1)
    f["passthrough"] = (total_out.reindex(ids).fillna(0) / f.total_in.where(f.total_in > 0)).clip(upper=2)

    # Dwell time: how long each deposit sits before money next leaves the account.
    if len(ti) and len(to):
        nxt = pd.merge_asof(ti[["account_id", "day", "amount"]],
                            to[["account_id", "day"]].assign(out_day=to["day"]),
                            on="day", by="account_id", direction="forward")
        nxt["dwell"] = (nxt["out_day"] - nxt["day"]) * 24
        f["median_dwell_h"] = nxt.groupby("account_id")["dwell"].median()
        fast = nxt[nxt.dwell <= FAST_HOURS].groupby("account_id")["amount"].sum()
        f["fast_out_ratio"] = fast.reindex(ids).fillna(0) / f.total_in.where(f.total_in > 0)
    else:
        f["median_dwell_h"] = f["fast_out_ratio"] = np.nan

    crypto = to[to.channel == "crypto"].groupby("account_id")["amount"].sum().reindex(ids).fillna(0)
    f["crypto_total"] = crypto
    f["crypto_share"] = crypto / total_out.reindex(ids)
    third = ti[~ti.own_name]
    f["third_party_ratio"] = third.groupby("account_id").size().reindex(ids).fillna(0) / f.n_in.where(f.n_in > 0)
    f["n_payers"] = third.groupby("account_id")["counterparty"].nunique().reindex(ids).fillna(0)
    f["payer_diversity"] = f.n_payers / f.n_in.where(f.n_in > 0)
    f["n_beneficiaries"] = go["counterparty"].nunique().reindex(ids).fillna(0)
    night = tx[(tx["day"] % 1) < 5 / 24].groupby("account_id").size()
    f["night_share"] = night.reindex(ids).fillna(0) / (f.n_in + f.n_out).where(lambda s: s > 0)
    loan = ti[ti.channel == "loan"].groupby("account_id")["amount"].sum()
    f["loan_share"] = loan.reindex(ids).fillna(0) / f.total_in.where(f.total_in > 0)
    f["days_to_first_in"] = gi["day"].min() - static["opened_day"]
    f["scale_up"] = np.log1p(f.max_in) - np.log1p(gi["amount"].first())    # tiny probe, then large sums
    f["tier_utilisation"] = f.max_in / static["kyc_tier"].map(TIER_CAP)
    return f


def event_features(ids: pd.Index, logins: pd.DataFrame, watchlist: pd.DataFrame, as_of: float) -> pd.DataFrame:
    f = pd.DataFrame(index=ids)
    f["n_devices"] = logins.groupby("account_id")["device"].nunique().reindex(ids).fillna(0)
    # Before the watchlist existed the answer is "unknown", not "zero".
    f["watchlist_hits"] = watchlist.groupby("account_id").size().reindex(ids).fillna(0) if as_of > WATCHLIST_DAY else np.nan
    return f


class FeatureStore:
    """Holds the raw tables and computes features for any point in time."""

    def __init__(self, data: dict[str, pd.DataFrame]):
        self.accounts, self.tx = data["accounts"], data["transactions"]
        self.logins, self.watchlist = data["logins"], data["watchlist"]
        self.links = build_links(self.accounts, self.logins, self.tx)
        self.static = identity_features(self.accounts)

    def _window(self, as_of: float):
        """Only the rows a snapshot can see. Small enough to hand to a worker process."""
        s = self.static[(self.static.opened_day < as_of) & (self.static.opened_day >= as_of - GRAPH_WINDOW)]
        tx = self.tx[(self.tx.day < as_of) & (self.tx.day >= as_of - GRAPH_WINDOW)]
        links = self.links[(self.links.day < as_of) & (self.links.day >= as_of - GRAPH_WINDOW)]
        ev = event_features(s.index, self.logins[self.logins.day < as_of], self.watchlist[self.watchlist.day < as_of], as_of)
        return s, tx[tx.account_id.isin(s.index)], links[links.account_id.isin(s.index)], as_of, ev

    def links_at(self, as_of: float) -> pd.DataFrame:
        return self._window(as_of)[2]

    def snapshot(self, as_of: float) -> pd.DataFrame:
        return compute(*self._window(as_of))

    def snapshots(self, days: list[float], n_jobs: int = 4) -> dict[float, pd.DataFrame]:
        res = Parallel(n_jobs=n_jobs)(delayed(compute)(*self._window(d)) for d in days)
        return dict(zip(days, res))


def compute(static: pd.DataFrame, tx: pd.DataFrame, links: pd.DataFrame, as_of: float,
            events: pd.DataFrame) -> pd.DataFrame:
    base = static.join(behaviour_features(static, tx, as_of)).join(events)
    return base.join(graph_features(base, links))


def cohort_table(snaps: dict[float, pd.DataFrame], labels: pd.DataFrame) -> pd.DataFrame:
    """One row per account, taken from the snapshot that closes its opening cohort."""
    rows = []
    for as_of, f in snaps.items():
        r = f[f.opened_day >= as_of - COHORT_DAYS].copy()
        r["as_of"], r["cohort"] = as_of, int(round(as_of / COHORT_DAYS)) - 1
        rows.append(r)
    return pd.concat(rows).join(labels.set_index("account_id"))
