"""Turn SHAP contributions into plain reasons and a proportionate next step."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .graph import GRAPH_FEATURES
from .features import IDENTITY_FEATURES


def _n(x: float) -> str:
    return f"₦{x:,.0f}"


def _days(x: float) -> str:
    return f"{x:.0f} day{'' if round(x) == 1 else 's'}"


# feature -> (theme, test for when the sentence is true AND suspicious, sentence)
# The test stops the system stating something misleading, e.g. "shares a device" when it does not.
REASONS = {
    "bvn_name_sim": ("name", lambda f: f.bvn_name_sim < 0.85, lambda f: f"Declared name only partly matches the BVN record ({f.bvn_name_sim:.0%} after allowing for spelling and order)"),
    "email_name_sim": ("email", lambda f: f.email_name_sim < 0.6, lambda f: "Email address does not resemble the account holder's name (weak evidence on its own)"),
    "dob_match": ("dob", lambda f: f.dob_match == 0, lambda f: "Date of birth differs from the BVN record"),
    "liveness_score": ("liveness", lambda f: f.liveness_score < 0.75, lambda f: f"Selfie liveness check scored low ({f.liveness_score:.2f})"),
    "sim_age_days": ("sim", lambda f: f.sim_age_days < 60, lambda f: f"Phone line was registered only {_days(f.sim_age_days)} before signup"),
    "bvn_age_days": ("bvn_age", lambda f: f.bvn_age_days < 90, lambda f: f"BVN was enrolled only {_days(f.bvn_age_days)} before signup"),
    "max_in_24h": ("volume", lambda f: f.max_in_24h > 100_000, lambda f: f"Received {_n(f.max_in_24h)} in a single day on an account {_days(f.account_age_days)} old"),
    "max_in": ("volume", lambda f: f.max_in > 100_000, lambda f: f"Single deposit of {_n(f.max_in)} on an account {_days(f.account_age_days)} old"),
    "total_in": ("volume", lambda f: f.total_in > 250_000, lambda f: f"Received {_n(f.total_in)} in its first {_days(f.account_age_days)}"),
    "in_per_day": ("rate", lambda f: f.in_per_day > 0.6, lambda f: f"Unusually frequent deposits ({f.in_per_day:.1f} a day)"),
    "n_in": ("rate", lambda f: f.n_in > 10, lambda f: f"{f.n_in:.0f} deposits since opening"),
    "passthrough": ("passthrough", lambda f: f.passthrough > 0.85, lambda f: f"Almost nothing stays in the account: {min(f.passthrough, 1):.0%} of deposits were moved out"),
    "fast_out_ratio": ("dwell", lambda f: f.fast_out_ratio > 0.5, lambda f: f"{f.fast_out_ratio:.0%} of deposited value began leaving within 2 hours"),
    "median_dwell_h": ("dwell", lambda f: f.median_dwell_h < 4, lambda f: f"Deposits typically start leaving after {f.median_dwell_h * 60:.0f} minutes"),
    "crypto_share": ("crypto", lambda f: f.crypto_share > 0.3, lambda f: f"{f.crypto_share:.0%} of outgoing value went to crypto"),
    "crypto_total": ("crypto", lambda f: f.crypto_total > 50_000, lambda f: f"{_n(f.crypto_total)} sent to crypto since opening"),
    "third_party_ratio": ("payers", lambda f: f.third_party_ratio > 0.8 and f.n_payers >= 4, lambda f: f"Funded by {f.n_payers:.0f} different third parties"),
    "n_payers": ("payers", lambda f: f.n_payers >= 5, lambda f: f"Funded by {f.n_payers:.0f} different third parties"),
    "payer_diversity": ("payers", lambda f: f.payer_diversity > 0.8 and f.n_payers >= 4, lambda f: f"Nearly every deposit comes from a new sender ({f.n_payers:.0f} senders)"),
    "scale_up": ("scale", lambda f: f.scale_up > 2, lambda f: f"Started with small deposits, then jumped to {_n(f.max_in)}: a common probing pattern"),
    "loan_share": ("loan", lambda f: f.loan_share > 0.4, lambda f: f"{f.loan_share:.0%} of money received was loan proceeds"),
    "device_degree": ("device", lambda f: f.device_degree >= 3, lambda f: f"Uses a device seen on {f.device_degree:.0f} accounts"),
    "phone_degree": ("contact", lambda f: f.phone_degree >= 2, lambda f: f"Phone number is registered on {f.phone_degree:.0f} accounts"),
    "address_degree": ("address", lambda f: f.address_degree >= 2, lambda f: f"Home address appears on {f.address_degree:.0f} new accounts (common for families and hostels)"),
    "kin_degree": ("kin", lambda f: f.kin_degree >= 2, lambda f: f"Next-of-kin number is used by {f.kin_degree:.0f} accounts"),
    "strangers_sharing": ("strangers", lambda f: f.strangers_sharing >= 1, lambda f: "Shares a phone, home address or next of kin with people of a different surname"),
    "watchlist_hits": ("watchlist", lambda f: f.watchlist_hits >= 1, lambda f: "BVN has appeared on the temporary fraud watchlist"),
    "n_devices": ("devices", lambda f: f.n_devices >= 3, lambda f: f"Used from {f.n_devices:.0f} devices since opening"),
    "nbr_dob_match": ("cluster_identity", lambda f: f.nbr_dob_match < 0.8, lambda f: f"{1 - f.nbr_dob_match:.0%} of linked accounts have a date-of-birth mismatch"),
    "beneficiary_shared": ("beneficiary", lambda f: f.beneficiary_shared >= 2, lambda f: f"Sends money to {f.beneficiary_shared:.0f} destinations also used by other new accounts"),
    "payer_shared": ("payer_link", lambda f: f.payer_shared >= 1, lambda f: f"{f.payer_shared:.0f} of its payers also paid other new accounts"),
    "cluster_size": ("cluster", lambda f: f.cluster_size >= 3, lambda f: f"Belongs to a tightly linked group of {f.cluster_size:.0f} new accounts"),
    "max_link": ("cluster", lambda f: f.cluster_size >= 3, lambda f: f"Belongs to a tightly linked group of {f.cluster_size:.0f} new accounts"),
    "link_strength": ("cluster", lambda f: f.cluster_size >= 3, lambda f: f"Belongs to a tightly linked group of {f.cluster_size:.0f} new accounts"),
    "link_types": ("cluster", lambda f: f.link_types >= 2, lambda f: f"Linked to other new accounts in {f.link_types:.0f} independent ways"),
    "cluster_open_spread": ("timing", lambda f: f.cluster_open_spread < 8 and f.cluster_size >= 3, lambda f: f"Linked accounts were opened within days of one another (spread {_days(f.cluster_open_spread)})"),
    "cluster_fast_share": ("cluster_behaviour", lambda f: f.cluster_fast_share > 0.5, lambda f: f"{f.cluster_fast_share:.0%} of the accounts it is linked to also cash out within hours"),
    "cluster_crypto_share": ("cluster_behaviour", lambda f: f.cluster_crypto_share > 0.4, lambda f: f"{f.cluster_crypto_share:.0%} of the accounts it is linked to mainly cash out to crypto"),
    "nbr_fast_out_ratio": ("cluster_behaviour", lambda f: f.nbr_fast_out_ratio > 0.5, lambda f: f"Connected accounts move {f.nbr_fast_out_ratio:.0%} of deposits out within 2 hours"),
    "nbr_crypto_share": ("cluster_behaviour", lambda f: f.nbr_crypto_share > 0.4, lambda f: f"Connected accounts send {f.nbr_crypto_share:.0%} of their outflow to crypto"),
    "nbr_max_in_24h": ("cluster_behaviour", lambda f: f.nbr_max_in_24h > 200_000, lambda f: f"Connected new accounts receive large one-day sums (average {_n(f.nbr_max_in_24h)})"),
}
IDENTITY_THEMES = {"name", "dob", "liveness", "sim", "bvn_age", "email"}
CRYPTO_THEMES = {"crypto", "dwell", "passthrough"}


def group_contributions(contrib: pd.Series) -> dict[str, float]:
    ident, graph = set(IDENTITY_FEATURES), set(GRAPH_FEATURES)
    out = {"identity": 0.0, "behaviour": 0.0, "network": 0.0}
    for k, v in contrib.items():
        out["identity" if k in ident else "network" if k in graph else "behaviour"] += float(v)
    return out


def reasons(row: pd.Series, contrib: pd.Series, top: int = 5) -> list[dict]:
    """Strongest risk-raising factors, one per theme, only where the sentence is literally true."""
    out, used = [], set()
    for feat, value in contrib.sort_values(ascending=False).items():
        if value <= 0.05 or len(out) == top:
            break
        if feat not in REASONS:
            continue
        theme, true_when, text = REASONS[feat]
        if theme in used or not np.isfinite(row[feat]) or not bool(true_when(row)):
            continue
        used.add(theme)
        out.append({"reason": text(row), "feature": feat, "theme": theme, "contribution": round(float(value), 3)})
    return out


def suggest_action(tier: str, why: list[dict]) -> dict:
    """The lightest step that would resolve the doubt. Never an automatic closure or rejection."""
    themes = {w["theme"] for w in why[:3]}
    if tier == "allow":
        return {"code": "ALLOW", "customer_friction": "none", "detail": "No action. Keep normal limits."}
    if tier == "monitor":
        return {"code": "MONITOR_SILENTLY", "customer_friction": "none",
                "detail": "Re-score on the next transaction. The customer sees nothing."}
    if tier == "step_up":
        if themes & IDENTITY_THEMES and not themes & CRYPTO_THEMES:
            return {"code": "REVERIFY_IDENTITY", "customer_friction": "low",
                    "detail": "Ask for one in-app selfie matched against the BVN photo. About a minute; the account stays usable."}
        return {"code": "DELAY_RISKY_OUTFLOW", "customer_friction": "low",
                "detail": "Delay crypto and first-time-beneficiary transfers for 4 hours and ask one purpose question. "
                          "Card, airtime and bill payments keep working."}
    return {"code": "HOLD_OUTFLOW_AND_REVIEW", "customer_friction": "medium",
            "detail": "Hold outgoing transfers for up to 24 hours while an analyst reviews the linked group. "
                      "Tell the customer why and offer a selfie check to release early."}
