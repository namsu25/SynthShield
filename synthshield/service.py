"""Online scoring: the same feature code as training, run on the applicant's neighbourhood only."""
from __future__ import annotations

import threading

import joblib
import numpy as np
import pandas as pd

from .config import DATA_DIR, GRAPH_WINDOW, MODEL_DIR
from .explain import group_contributions, reasons, suggest_action
from .features import compute, event_features, identity_features
from .graph import build_links, ego_accounts
from .model import FraudModel, tier_of

TABLES = ("accounts", "logins", "transactions", "watchlist")


class RiskService:
    def __init__(self, data: dict[str, pd.DataFrame], model: FraudModel, as_of: float | None = None):
        self.model = model
        self.as_of = float(as_of if as_of is not None else np.ceil(data["transactions"].day.max()))
        lo, hi = self.as_of - GRAPH_WINDOW, self.as_of
        acc = data["accounts"]
        self.accounts = acc[(acc.opened_day >= lo) & (acc.opened_day < hi)]
        ids = set(self.accounts.account_id)
        within = lambda d: d[(d.day >= lo) & (d.day < hi) & d.account_id.isin(ids)]  # noqa: E731
        self.tx, logins = within(data["transactions"]), within(data["logins"])
        self.static = identity_features(self.accounts)
        self.events = event_features(self.static.index, logins, within(data["watchlist"]), self.as_of)
        # Keep single-account entities too: a new applicant may be the second to use one.
        self.links = all_links(self.accounts, logins, self.tx)
        self.tx_rows = self.tx.groupby("account_id").indices
        self.by_account: dict[str, list] = {}
        self.by_entity: dict[tuple, list] = {}
        self._index(self.links)
        self._lock = threading.Lock()

    @classmethod
    def from_disk(cls) -> "RiskService":
        if not (MODEL_DIR / "model.joblib").exists():
            raise FileNotFoundError("No trained model found. Run `python run.py pipeline` first.")
        return cls({t: pd.read_parquet(DATA_DIR / f"{t}.parquet") for t in TABLES}, joblib.load(MODEL_DIR / "model.joblib"))

    def _index(self, links: pd.DataFrame):
        for a, t, e in zip(links.account_id, links.etype, links.entity):
            self.by_account.setdefault(a, []).append((t, e))
            self.by_entity.setdefault((t, e), []).append(a)

    def _unindex(self, account_id: str):
        for key in self.by_account.pop(account_id, []):
            self.by_entity[key].remove(account_id)
            if not self.by_entity[key]:
                del self.by_entity[key]

    def has(self, account_id: str) -> bool:
        return account_id in self.static.index

    def score_existing(self, account_id: str) -> dict:
        with self._lock:
            return self._score(account_id)

    def score_new(self, account: dict, logins: list[dict], tx: list[dict], hits: int = 0) -> dict:
        """Score an applicant against the live graph without storing anything about them."""
        aid = "APPLICANT"
        acc = pd.DataFrame([{**account, "account_id": aid, "opened_day": self.as_of - account["account_age_days"]}])
        lg = pd.DataFrame([{**x, "account_id": aid, "day": acc.opened_day[0]} for x in logins],
                          columns=["account_id", "day", "device", "ip"])
        t = pd.DataFrame([{**x, "account_id": aid, "day": self.as_of - x["hours_ago"] / 24} for x in tx],
                         columns=["account_id", "day", "direction", "amount", "channel", "counterparty", "own_name"])
        t = t.astype({"day": float, "amount": float, "own_name": bool}).sort_values("day")
        links = all_links(acc, lg, t)
        events = event_features(pd.Index([aid], name="account_id"), lg, pd.DataFrame({"account_id": [aid] * hits}), self.as_of)
        with self._lock:
            self._index(links)
            try:
                return self._score(aid, identity_features(acc), t, events)
            finally:
                self._unindex(aid)

    def _score(self, aid: str, extra_static=None, extra_tx=None, extra_events=None) -> dict:
        ctx = ego_accounts(aid, self.by_account, self.by_entity)
        known = [a for a in ctx if a in self.static.index]
        static = self.static.loc[known]
        rows = [self.tx_rows[a] for a in known if a in self.tx_rows]
        tx = self.tx.iloc[np.sort(np.concatenate(rows))] if rows else self.tx.iloc[:0]
        # True popularity of each entity must count accounts outside the neighbourhood as well.
        keys = {k for a in ctx for k in self.by_account.get(a, ())}
        links = pd.DataFrame([(a, t, e) for t, e in keys if len(self.by_entity[(t, e)]) <= 60 for a in self.by_entity[(t, e)]],
                             columns=["account_id", "etype", "entity"])
        outside = pd.Index(links.account_id.unique()).difference(static.index).difference([aid])
        static = pd.concat([static, self.static.loc[outside]])
        if extra_static is not None:
            static = pd.concat([static, extra_static])
            tx = pd.concat([tx, extra_tx]).sort_values("day", kind="stable")
        events = self.events.reindex(static.index)
        if extra_events is not None:
            events.loc[aid] = extra_events.loc[aid]
        f = compute(static, tx, links, self.as_of, events).loc[[aid]]
        return self._explain(aid, f)

    def _explain(self, aid: str, f: pd.DataFrame) -> dict:
        p = float(self.model.predict(f)[0])
        tier = str(tier_of(np.array([p]), self.model.thresholds)[0])
        contrib = self.model.contributions(f).iloc[0]
        why = reasons(f.iloc[0], contrib)
        return {"account_id": aid, "risk_score": round(p * 100, 1), "fraud_probability": round(p, 4), "tier": tier,
                "reasons": why if tier != "allow" else why[:2], "suggested_action": suggest_action(tier, why),
                "contribution_by_area": {k: round(v, 3) for k, v in group_contributions(contrib).items()},
                "linked_accounts": int(f.n_neighbours.iloc[0]), "cluster_size": int(f.cluster_size.iloc[0])}


def all_links(accounts, logins, tx) -> pd.DataFrame:
    return build_links(accounts, logins, tx, shared_only=False)
