import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from synthshield.api import Application, create_app
from synthshield.audit import AuditLog
from synthshield.cases import CaseError, CaseStore
from synthshield.config import DEVICE_RULE_DAY, NEW_DEVICE_CAP_NGN, GenConfig, split_cohorts
from synthshield.evaluate import split_table
from synthshield.external import to_synthshield
from synthshield.features import FULL_FEATURES, SENSITIVE_FEATURES, FeatureStore, cohort_table
from synthshield.generate import generate
from synthshield.gnn import GNNModel, Graph
from synthshield.graph import strangers_sharing
from synthshield.identity import email_name_similarity, naive_name_similarity, name_similarity
from synthshield.label_study import simulate_reports
from synthshield.model import FraudModel, fit_thresholds, rules_score
from synthshield.service import RiskService

CFG = GenConfig(seed=7, n_legit=6000, n_rings=45, n_synthetic_groups=40, n_cohorts=8)


@pytest.fixture(scope="session")
def data():
    return generate(CFG)


@pytest.fixture(scope="session")
def store(data):
    return FeatureStore(data)


@pytest.fixture(scope="session")
def snaps(store):
    return store.snapshots([30.0 * (c + 1) for c in range(CFG.n_cohorts)], n_jobs=1)


@pytest.fixture(scope="session")
def parts(snaps, data):
    return split_table(cohort_table(snaps, data["labels"]), split_cohorts(CFG.n_cohorts))


@pytest.fixture(scope="session")
def model(parts):
    return FraudModel(FULL_FEATURES).fit(parts["train"], parts["val"])


@pytest.fixture(scope="session")
def service(data, model):
    return RiskService(data, model, as_of=CFG.days)


def test_generation_is_reproducible():
    small = GenConfig(seed=3, n_legit=800, n_rings=4, n_synthetic_groups=4, n_cohorts=5)
    a, b = generate(small), generate(small)
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])


def test_account_ids_do_not_leak_labels(data):
    lab = data["labels"]
    num = lab.account_id.str[2:].astype(int)
    assert abs(num[lab.is_fraud == 1].mean() / num.mean() - 1) < 0.15


def test_name_matching_respects_cultural_variation():
    assert name_similarity("Muhammad Sani", "SANI MOHAMMED") == 1.0
    assert name_similarity("Aisha Bello", "Bello Aishat Zainab") == 1.0
    assert naive_name_similarity("Muhammad Sani", "SANI MOHAMMED") < 0.6
    assert name_similarity("Aisha Bello", "Emeka Okonkwo") < 0.5
    assert email_name_similarity("tunde.b@gmail.com", "Babatunde Ojo") == 1.0


def test_features_ignore_the_future(store, data):
    """Changing everything after the snapshot must not change the snapshot."""
    day = 90.0
    cut = {k: (v[v.day < day] if "day" in v else v) for k, v in data.items()}
    a, b = store.snapshot(day), FeatureStore(cut).snapshot(day)
    pd.testing.assert_frame_equal(a[FULL_FEATURES], b[FULL_FEATURES])


def test_splits_share_no_accounts_or_rings(parts):
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not set(parts[a].index) & set(parts[b].index)
            assert not set(parts[a].ring_id.dropna()) & set(parts[b].ring_id.dropna())
            assert parts[a].opened_day.max() <= parts[b].opened_day.min()


def test_shipped_model_excludes_sensitive_features(model):
    assert not set(model.features) & set(SENSITIVE_FEATURES)


def test_thresholds_respect_false_positive_budget():
    r = np.random.default_rng(0)
    y = np.r_[np.zeros(10_000), np.ones(100)]
    s = np.round(r.random(len(y)), 2)                       # heavy ties, as in a rules engine
    t = fit_thresholds(s, y)
    assert (s[y == 0] >= t["step_up"]).mean() <= 0.005


def test_model_beats_rules_on_unseen_rings(parts, model):
    from sklearn.metrics import average_precision_score as ap
    te = parts["test"]
    assert ap(te.is_fraud, model.predict(te)) > ap(te.is_fraud, rules_score(te)) + 0.1


def test_contributions_add_up_to_the_score(parts, model):
    te = parts["test"].head(200)
    p = model.predict(te)
    gap = np.log(p / (1 - p)) - model.contributions(te).sum(axis=1).to_numpy()
    assert np.ptp(gap) < 1e-6                               # constant offset = the base rate


def test_online_scores_match_batch(service, snaps, model):
    now = snaps[float(CFG.days)]
    batch = pd.Series(model.predict(now), index=now.index)
    pick = list(batch.nlargest(25).index) + list(batch.sample(25, random_state=0).index)
    pick += list(now.nlargest(10, "cluster_size").index)
    for a in pick:
        assert service.score_existing(a)["fraud_probability"] == pytest.approx(batch[a], abs=1e-4)


@pytest.fixture()
def cases():
    return CaseStore(":memory:", AuditLog(":memory:"))


def test_api(service, data, cases):
    example = Application.model_config["json_schema_extra"]["example"]
    before = len(service.by_account)
    with TestClient(create_app(service, cases)) as c:
        assert c.get("/health").json()["status"] == "ok"
        bad = c.post("/score", json=example).json()
        good = c.post("/score", json={**example, "email": "musa.garba@gmail.com", "liveness_score": 0.95, "sim_age_days": 1500,
                                      "transactions": []}).json()
        assert bad["fraud_probability"] > good["fraud_probability"]
        assert bad["reasons"] and bad["suggested_action"]["code"]
        # Joining a known ring's phone must raise the risk and show up as a link.
        rings = data["labels"].query("archetype == 'device_farm'").account_id
        live = data["logins"][data["logins"].account_id.isin(rings) & (data["logins"].day > CFG.days - 50)]
        live = live[live.account_id.isin(service.static.index)]
        dev = live.device.value_counts().index[0]
        linked = c.post("/score", json={**example, "logins": [{"device": dev, "ip": "z"}]}).json()
        assert linked["linked_accounts"] > bad["linked_accounts"]
        assert c.get("/score/UNKNOWN").status_code == 404
        assert c.post("/score", json={**example, "liveness_score": 3}).status_code == 422
        assert c.post("/score", json={**example, "account_age_days": 1}).status_code == 422
    assert len(service.by_account) == before                # applicants leave no trace


DECISION = {"decision_id": "d1", "account_id": "NG1", "tier": "hold", "risk_score": 91.0, "reasons": [{"reason": "r", "feature": "f"}]}


def close(cases, case_id, maker, checker, outcome):
    cases.propose(case_id, maker, outcome, "checked documents")
    return cases.review(case_id, checker, True)


def test_two_people_must_agree_and_appeals_get_fresh_eyes(cases):
    case = cases.open_alert(DECISION)
    assert case["hold_active"]
    assert cases.open_alert({**DECISION, "decision_id": "d2"})["case_id"] == case["case_id"]
    cases.propose(case["case_id"], "ada", "confirmed_fraud", "looks bad")
    with pytest.raises(CaseError):
        cases.review(case["case_id"], "ada", True)
    cases.review(case["case_id"], "bola", True)
    assert cases.human_decision("NG1") == "confirmed_fraud"
    appeal = cases.appeal("d2", "This is my salary")        # any decision on the case can be appealed
    for insider in ("ada", "bola"):
        with pytest.raises(CaseError):
            cases.propose(appeal["case_id"], insider, "cleared", "again")
    with pytest.raises(CaseError):
        cases.appeal("d1", "second appeal while one is open")
    close(cases, appeal["case_id"], "chi", "dan", "cleared")
    assert cases.human_decision("NG1") == "cleared"
    assert cases.audit.verify()["valid"]


def test_audit_log_detects_tampering():
    log = AuditLog(":memory:")
    for i in range(5):
        log.append("scored", "model", {"i": i})
    head = log.verify()["head"]
    assert log.verify(head)["valid"]
    log.db.con.execute("DELETE FROM log WHERE seq=5")
    assert log.verify()["valid"] and not log.verify(head)["valid"]      # truncation needs the saved head
    log.db.con.execute("UPDATE log SET body=replace(body, '\"i\": 2', '\"i\": 9') WHERE seq=3")
    assert log.verify()["first_bad_record"] == 3


def test_audit_log_survives_two_writers(tmp_path):
    a, b = AuditLog(tmp_path / "a.db"), AuditLog(tmp_path / "a.db")
    for i in range(10):
        (a if i % 2 else b).append("scored", "model", {"i": i})
    assert a.verify() == b.verify() and a.verify()["records"] == 10


def test_api_review_and_appeal(service, model, snaps, cases):
    now = snaps[float(CFG.days)]
    worst = pd.Series(model.predict(now), index=now.index).idxmax()
    with TestClient(create_app(service, cases)) as c:
        d = c.get(f"/score/{worst}").json()
        assert d["case_id"] and d["human_decision"] is None
        appeal = c.post("/appeals", json={"decision_id": d["decision_id"], "message": "Please check again"})
        cid = appeal.json()["case_id"]
        assert appeal.status_code == 201 and c.get("/cases").json()[0]["case_id"] == cid
        body = {"analyst": "ada", "outcome": "cleared", "note": "salary confirmed"}
        assert c.post(f"/cases/{cid}/propose", json=body).status_code == 200
        assert c.post(f"/cases/{cid}/review", json={"analyst": "ada", "approve": True}).status_code == 409
        assert c.post(f"/cases/{cid}/review", json={"analyst": "bola", "approve": True}).status_code == 200
        again = c.get(f"/score/{worst}").json()
        assert again["suggested_action"]["code"] == "CLEARED_BY_REVIEW" and again["risk_score"] == d["risk_score"]
        assert c.post("/appeals", json={"decision_id": "nope", "message": "hello"}).status_code == 404
        assert c.get("/audit/verify").json()["valid"]
    logged = str(cases.audit.records())
    person = service.accounts.set_index("account_id").loc[worst]
    assert person.email not in logged and person.full_name not in logged


def test_strangers_are_told_apart_from_families():
    base = pd.DataFrame({"surname": ["bello", "bello", "eze", "ojo"]}, index=list("abcd"))
    links = pd.DataFrame({"account_id": list("abcd"), "etype": "kin", "entity": ["k1", "k1", "k2", "k2"], "degree": 2})
    assert strangers_sharing(base, links).tolist() == [0, 0, 1, 1]


def test_new_device_cap_applies_from_july(data):
    first = data["logins"].groupby("account_id")["day"].min()
    tx = data["transactions"].query("direction == 'out'")
    early = tx.day - tx.account_id.map(first) < 1
    assert tx[early & (tx.day >= DEVICE_RULE_DAY)].amount.max() <= NEW_DEVICE_CAP_NGN
    assert tx[early & (tx.day < DEVICE_RULE_DAY)].amount.max() > NEW_DEVICE_CAP_NGN


def test_reports_arrive_after_the_money(data):
    reports = simulate_reports(data, 1)
    fraud = data["labels"].set_index("account_id").is_fraud == 1
    first = data["transactions"].query("direction == 'in'").groupby("account_id")["day"].min()
    seen = reports.dropna()
    assert (seen > first.reindex(seen.index)).all()
    assert 0.5 < reports[fraud].notna().mean() < 0.9 and reports[~fraud].notna().mean() < 0.01


def test_gnn_learns_from_links(store, snaps, parts):
    from sklearn.metrics import average_precision_score as ap
    graphs = {d: Graph.build(f, store.links_at(d)) for d, f in snaps.items()}
    m = GNNModel(seeds=1).fit(parts["train"], parts["val"], graphs)
    te = parts["test"]
    assert ap(te.is_fraud, m.predict(te, graphs)) > ap(te.is_fraud, rules_score(te))
    x = next(iter(graphs.values()))
    assert all(abs(a.diagonal()).sum() == 0 for a in x.rel.values())    # no account is its own neighbour


def test_outside_data_mapping():
    d = pd.DataFrame({"sender_id": ["W1", "W2", "W1"], "receiver_id": ["W2", "A1", "A1"], "transaction_type": ["P2P_TRANSFER", "CASH_OUT", "CASH_IN"],
                      "status": ["successful", "successful", "failed"], "amount": [100.0, 90.0, 50.0], "day": [1.0, 1.1, 2.0], "kyc_level": [1, 2, 1],
                      "sender_account_age_days": [10, 20, 11], "receiver_account_age_days": [20, 0, 0]})
    static, tx, _ = to_synthshield(d)
    got = set(zip(tx.account_id, tx.direction, tx.channel))
    assert got == {("W1", "out", "transfer"), ("W2", "in", "transfer"), ("W2", "out", "crypto")}
    assert static.loc["W2", "opened_day"] == pytest.approx(-18.9)
