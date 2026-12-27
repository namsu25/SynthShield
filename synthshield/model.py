"""Models: a rules baseline and a small bagged LightGBM with calibrated output."""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .config import FPR_TARGETS

PARAMS = dict(objective="binary", learning_rate=0.04, num_leaves=15, min_child_samples=40, feature_fraction=0.6,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=4, deterministic=True,
              force_col_wise=True)
ROUNDS = 300
N_BAGS = 5


def rules_score(f: pd.DataFrame) -> np.ndarray:
    """A fair version of the single-account rules many teams start with."""
    new = f.account_age_days <= 30
    points = (
        2.0 * (f.naive_name_sim < 0.5) + 1.5 * (f.dob_match == 0) + 1.0 * (f.liveness_score < 0.6)
        + 0.5 * (f.sim_age_days < 30) + 0.5 * (f.bvn_age_days < 30)
        + 2.0 * (new & (f.max_in_24h > 200_000)) + 2.0 * ((f.fast_out_ratio > 0.7) & (f.n_in >= 3))
        + 1.5 * ((f.crypto_share > 0.5) & (f.crypto_total > 50_000)) + 1.5 * (f.n_payers >= 8)
        + 1.0 * (f.device_degree >= 3) + 0.5 * (f.tier_utilisation > 0.9)
    )
    return points.to_numpy(float)


@dataclass
class FraudModel:
    features: list[str]
    boosters: list[lgb.Booster] = field(default_factory=list)
    calibrator: LogisticRegression | None = None
    thresholds: dict[str, float] = field(default_factory=dict)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame, seed: int = 0) -> "FraudModel":
        X, y = train[self.features].astype(float), train.is_fraud.to_numpy()
        self.boosters = [lgb.train({**PARAMS, "seed": seed * 100 + b}, lgb.Dataset(X, y), ROUNDS) for b in range(N_BAGS)]
        # Validation accounts are later in time and unseen, so they set both calibration and thresholds.
        self.calibrator = LogisticRegression(C=1e4).fit(self.margin(val).reshape(-1, 1), val.is_fraud)
        self.thresholds = fit_thresholds(self.predict(val), val.is_fraud.to_numpy())
        return self

    def margin(self, f: pd.DataFrame) -> np.ndarray:
        X = f[self.features].astype(float)
        return np.mean([b.predict(X, raw_score=True) for b in self.boosters], axis=0)

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict_proba(self.margin(f).reshape(-1, 1))[:, 1]

    def contributions(self, f: pd.DataFrame) -> pd.DataFrame:
        """Exact TreeSHAP values in log-odds, averaged over the bag and scaled by the calibrator."""
        X = f[self.features].astype(float)
        c = np.mean([b.predict(X, pred_contrib=True) for b in self.boosters], axis=0)
        return pd.DataFrame(c[:, :-1] * self.calibrator.coef_[0, 0], index=f.index, columns=self.features)


def fit_thresholds(score: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Lowest cut-off whose validation false-positive rate stays within each tier's budget."""
    neg = np.sort(score[y == 0])[::-1]
    out = {}
    for tier, fpr in FPR_TARGETS.items():
        out[tier] = float(np.nextafter(neg[int(np.floor(fpr * len(neg)))], np.inf))
    return out


def tier_of(score: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    s = np.asarray(score)
    return np.select([s >= thresholds["hold"], s >= thresholds["step_up"], s >= thresholds["monitor"]],
                     ["hold", "step_up", "monitor"], "allow")
