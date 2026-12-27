"""What happens when labels are late, missing or wrong, as they are in practice.

Every model here learns only from reports that had arrived by its training day. All of them are
judged against the truth, which a real fintech never fully sees.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from .config import COHORT_DAYS
from .evaluate import recall_at_fpr
from .features import FULL_FEATURES
from .model import PARAMS, ROUNDS

# ASSUMPTIONS, not sourced figures.
MEDIAN_DELAY, DELAY_SIGMA = 21, 0.8     # days from first deposit to a confirmed report
NEVER_REPORTED = 0.20                   # fraud accounts nobody ever reports
RING_NEVER_REPORTED = 0.10              # whole rings that stay undetected
FALSE_REPORT = 0.002                    # honest accounts wrongly confirmed as fraud


def simulate_reports(data: dict[str, pd.DataFrame], seed: int) -> pd.Series:
    """Day on which each account is reported as fraud; missing if it never is."""
    r = np.random.default_rng(seed + 9_000)
    lab, tx = data["labels"].set_index("account_id"), data["transactions"]
    first_in = tx[tx.direction == "in"].groupby("account_id")["day"].min().reindex(lab.index)
    delay = np.exp(np.log(MEDIAN_DELAY) + DELAY_SIGMA * r.standard_normal(len(lab)))
    rings = lab.ring_id.dropna().unique()
    silent = lab.ring_id.isin(rings[r.random(len(rings)) < RING_NEVER_REPORTED]).to_numpy()
    fraud = (lab.is_fraud == 1).to_numpy()
    seen = np.where(fraud, ~silent & (r.random(len(lab)) > NEVER_REPORTED), r.random(len(lab)) < FALSE_REPORT)
    return pd.Series(np.where(seen, first_in + delay, np.nan), index=lab.index)


def _fit(X, y, w=None, bags=3):
    X = X[FULL_FEATURES].astype(float)
    b = [lgb.train({**PARAMS, "seed": s}, lgb.Dataset(X, y, weight=w), ROUNDS) for s in range(bags)]
    return lambda f: np.mean([m.predict(f[FULL_FEATURES].astype(float)) for m in b], axis=0)


def _delay_corrected(train: pd.DataFrame, s: np.ndarray, reports: pd.Series, today: float):
    """Positive-unlabelled correction (after Elkan and Noto).

    An unreported account may be fraud whose report is still on its way. Each one enters training
    twice, as fraud with weight w and as honest with weight 1 - w, where w depends on how
    suspicious it looks and how recently it opened.
    """
    lag = (reports.reindex(train.index) - train.opened_day)
    mature = train.opened_day < today - 90          # old enough for most reports to have arrived
    lags = np.sort(lag[mature & (s == 1)].to_numpy())
    if len(lags) < 20:
        return _fit(train, s)
    arrived = np.searchsorted(lags, (today - train.opened_day).to_numpy(), side="right") / len(lags)
    c = np.clip(arrived, 0.05, 0.98)
    g = np.zeros(len(train))
    for a, b in StratifiedKFold(3, shuffle=True, random_state=0).split(train, s):
        g[b] = _fit(train.iloc[a], s[a], bags=1)(train.iloc[b])
    w = np.clip((1 - c) / c * g / np.clip(1 - g, 1e-6, None), 0, 1)
    u = s == 0
    X = pd.concat([train, train[u]])
    y = np.r_[s, np.ones(u.sum())]
    return _fit(X, y, np.r_[np.where(u, 1 - w, 1.0), w[u]])


def _score(model, test) -> dict:
    p, y = model(test), test.is_fraud.to_numpy()
    return {"pr_auc": float(average_precision_score(y, p)), "recall_at_fpr_0.005": recall_at_fpr(y, p, 0.005)}


def label_study(table: pd.DataFrame, data: dict[str, pd.DataFrame], seed: int) -> dict:
    n = int(table.cohort.max()) + 1
    reports = simulate_reports(data, seed)
    arrived = lambda t, day: (reports.reindex(t.index) <= day).to_numpy().astype(int)  # noqa: E731

    # 1. Train on day X with only the reports that exist on day X.
    k = n - 4
    today = k * COHORT_DAYS
    train = table[table.cohort < k]
    test = table[(table.cohort >= n - 2) & ~table.ring_id.isin(train.ring_id.dropna())]
    s = arrived(train, today)
    old = (train.cohort < k - 1).to_numpy()
    handling = {
        "perfect": _score(_fit(train, train.is_fraud.to_numpy()), test),
        "naive": _score(_fit(train, s), test),
        "wait": _score(_fit(train[old], s[old]), test),
        "corrected": _score(_delay_corrected(train, s, reports, today), test),
    }
    fraud = train.is_fraud == 1
    visible = float(s[fraud].mean())

    # 2. Score the newest cohort with models of different ages.
    last = table[(table.cohort == n - 1) & ~table.ring_id.isin(table[table.cohort < n - 1].ring_id.dropna())]
    staleness = {}
    for j in range(n - 4, n):
        t = table[table.cohort < j]
        staleness[str((n - 1 - j) * COHORT_DAYS)] = _score(_fit(t, arrived(t, j * COHORT_DAYS)), last)
    return {"fraud_reported_by_training_day": visible, "handling": handling, "model_age_days": staleness}
