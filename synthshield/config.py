"""All tunable constants in one place."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
CASE_DIR = DATA_DIR / "cases"
REPORT_DIR = ROOT / "reports"

START_DATE = "2026-01-01"
# CBN changes that take effect inside the simulated year (as reported by the press; see README).
WATCHLIST_DAY = 120     # 1 May 2026: temporary watchlist for BVNs tied to suspicious transactions
DEVICE_RULE_DAY = 181   # 1 July 2026: one active device per app, and a cap after a device change
NEW_DEVICE_CAP_NGN = 20_000
COHORT_DAYS = 30        # accounts are scored at the end of the 30-day cohort they opened in
GRAPH_WINDOW = 60       # the graph covers accounts opened in the last 60 days


@dataclass(frozen=True)
class GenConfig:
    seed: int = 42
    n_legit: int = 45_000
    n_rings: int = 110
    n_synthetic_groups: int = 130
    n_cohorts: int = 9

    @property
    def days(self) -> int:
        return self.n_cohorts * COHORT_DAYS


# Temporal split by cohort index: train on the past, tune on the next two, test on the last two.
def split_cohorts(n_cohorts: int) -> dict[str, list[int]]:
    c = list(range(n_cohorts))
    return {"train": c[:-4], "val": c[-4:-2], "test": c[-2:]}


# Operating points, expressed as the share of legitimate users we accept touching.
# Thresholds are fitted on validation; the test FPR is whatever it turns out to be.
FPR_TARGETS = {"monitor": 0.02, "step_up": 0.005, "hold": 0.001}
HEADLINE_TIER = "step_up"

# Public anchors used by the generator (see README for sources).
NIBSS_2025_LOSS_NGN = 25.85e9
NIBSS_2025_CASES = 67_518
NIBSS_LAGOS_SHARE = 0.63

# Business-impact ASSUMPTIONS (illustrative, not sourced).
IMPACT = {
    "new_accounts_per_month": 100_000,
    "assumed_real_prevalence": 0.003,
    "review_cost_ngn": 1_500,
    "churn_if_stepped_up": 0.10,
    "customer_value_ngn": 12_000,
}
