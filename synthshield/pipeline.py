"""End to end: generate data, build features, train, evaluate, save artefacts."""
from __future__ import annotations

import json
import time
import uuid

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import (CASE_DIR, COHORT_DAYS, DATA_DIR, FPR_TARGETS, HEADLINE_TIER, IMPACT, MODEL_DIR, REPORT_DIR, GenConfig,
                     split_cohorts)
from .evaluate import (bootstrap_ci, by_fraud_type, curves, impact, metrics, recall_at_fpr, replay, slices,
                       split_table)
from .explain import group_contributions, reasons, suggest_action
from .features import FULL_FEATURES, SENSITIVE_FEATURES, TABULAR_FEATURES, FeatureStore, cohort_table
from .generate import calibration_summary, generate
from .gnn import GNNModel, Graph, blend
from .graph import CONTACT_COLUMNS, GRAPH_FEATURES, adjacency, graph_features
from .label_study import label_study
from .audit import AuditLog
from .cases import CaseStore
from .model import FraudModel, fit_thresholds, rules_score, tier_of
from .report import monitoring, write_validation_report

VARIANTS = {"tabular": TABULAR_FEATURES, "graph": FULL_FEATURES, "graph_sensitive": FULL_FEATURES + SENSITIVE_FEATURES}


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def train_and_score(table: pd.DataFrame, splits: dict, variants: dict = VARIANTS, graphs: dict | None = None, n_jobs: int = 4):
    """`graphs` maps each snapshot day to its Graph; when given, the GNN and the blend run as well."""
    parts = split_table(table, splits)
    tr, va, te = parts["train"], parts["val"], parts["test"]
    jobs = [delayed(FraudModel(c).fit)(tr, va) for c in variants.values()]
    if graphs:
        jobs.append(delayed(GNNModel().fit)(tr, va, graphs))
    fitted = Parallel(n_jobs=n_jobs)(jobs)
    models = dict(zip(variants, fitted))
    scores = {"rules": rules_score(parts["test"]), **{k: m.predict(parts["test"]) for k, m in models.items()}}
    thresholds = {"rules": fit_thresholds(rules_score(parts["val"]), parts["val"].is_fraud.to_numpy()),
                  **{k: m.thresholds for k, m in models.items()}}
    if graphs:
        gnn, tree = fitted[-1], models["graph"]
        scores["gnn"], thresholds["gnn"], models["gnn"] = gnn.predict(te, graphs), gnn.thresholds, gnn
        scores["blend"], thresholds["blend"] = blend(tree.margin(va), gnn.margin(va, graphs), va.is_fraud, tree.margin(te), gnn.margin(te, graphs))
    return parts, models, scores, thresholds


def suspected_clusters(snapshot: pd.DataFrame, score: np.ndarray, tier: np.ndarray, labels: pd.DataFrame) -> pd.DataFrame:
    """Linked groups with at least two flagged accounts, for analysts to work as one case."""
    f = snapshot.assign(score=score, flagged=np.isin(tier, ["hold", "step_up"])).join(
        labels.set_index("account_id")[["is_fraud", "ring_id", "archetype"]])
    g = f.groupby("cluster_id")
    out = pd.DataFrame({"accounts": g.size(), "flagged": g.flagged.sum(), "mean_score": g.score.mean(),
                        "total_in": g.total_in.sum(), "crypto_total": g.crypto_total.sum(), "first_opened": g.opened_day.min(),
                        "last_opened": g.opened_day.max(), "true_fraud": g.is_fraud.sum()})
    out = out[(out.accounts >= 3) & (out.flagged >= 2)]
    out["flagged_share"], out["purity"] = out.flagged / out.accounts, out.true_fraud / out.accounts
    main = f[f.is_fraud == 1].groupby("cluster_id")[["ring_id", "archetype"]].agg(lambda s: s.mode().iloc[0])
    return out.join(main).sort_values(["mean_score", "accounts"], ascending=False).reset_index()


def run_pipeline(cfg: GenConfig = GenConfig(), save: bool = True, verbose: bool = True, n_jobs: int = 4) -> dict:
    t0 = time.time()
    log = (lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)) if verbose else (lambda m: None)
    log("Generating synthetic accounts and transactions")
    data = generate(cfg)
    splits = split_cohorts(cfg.n_cohorts)
    test_start, end = splits["test"][0] * COHORT_DAYS, cfg.days

    log("Building point-in-time features and entity graph")
    store = FeatureStore(data)
    cohort_days = [float((c + 1) * COHORT_DAYS) for c in range(cfg.n_cohorts)]
    replay_days = [float(d) for d in range(test_start + 3, end + 1, 3)]
    snaps = store.snapshots(sorted(set(cohort_days + replay_days)), n_jobs=n_jobs)
    table = cohort_table({d: snaps[d] for d in cohort_days}, data["labels"])

    log("Training rules, tabular and graph models")
    # The neural challenger never makes decisions, so it runs only in the robustness study.
    parts, models, scores, thresholds = train_and_score(table, splits)
    test, y = parts["test"], parts["test"].is_fraud.to_numpy()

    log("Evaluating on unseen future accounts and unseen rings")
    final = models["graph"]
    contrib = final.contributions(test)
    report = {
        "calibration": calibration_summary(data),
        "split": {k: {"accounts": len(v), "fraud": int(v.is_fraud.sum()), "rings": int(v[v.fraud_type == "mule"].ring_id.nunique())}
                  for k, v in parts.items()},
        "models": {k: metrics(y, s, thresholds[k]) for k, s in scores.items()},
        "confidence_intervals": bootstrap_ci(y, scores),
        "by_fraud_type": by_fraud_type(test, scores, thresholds),
        "fairness": slices(test, scores, thresholds),
        "replay": replay({d: snaps[d] for d in replay_days},
                         {"rules": rules_score, "tabular": models["tabular"].predict, "graph": final.predict},
                         thresholds, data["labels"], data["transactions"], test_start),
        "monitoring": monitoring(parts["train"], test, final.features, scores["graph"]),
        "importance": contrib.abs().mean().sort_values(ascending=False).round(4).to_dict(),
        "curves": curves(y, scores), "fpr_targets": FPR_TARGETS, "impact_assumptions": IMPACT,
    }
    report["impact"] = {k: impact(m[HEADLINE_TIER]) for k, m in report["models"].items()}

    # Current-state view for the API and dashboard: everything as of the last day.
    now = snaps[float(end)]
    now_score = final.predict(now)
    now_tier = tier_of(now_score, final.thresholds)
    clusters = suspected_clusters(now, now_score, now_tier, data["labels"])
    report["clusters"] = {"suspected": len(clusters), "mean_purity": float(clusters.purity.mean()),
                          "share_mostly_fraud": float((clusters.purity > 0.5).mean())}
    if save:
        log("Saving artefacts")
        for d in (DATA_DIR, MODEL_DIR, REPORT_DIR):
            d.mkdir(exist_ok=True)
        for k, v in data.items():
            v.to_parquet(DATA_DIR / f"{k}.parquet", index=False)
        joblib.dump(final, MODEL_DIR / "model.joblib")
        save_dashboard_data(data, store, now, now_score, now_tier, final, clusters, end)
        (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=1, default=_json), encoding="utf-8")
        write_validation_report()
        seed_cases()
    log("Done")
    return report


def save_dashboard_data(data, store, now, score, tier, model, clusters, end):
    contrib = model.contributions(now)
    view = now.assign(score=score, tier=tier).join(data["labels"].set_index("account_id")).join(
        data["accounts"].set_index("account_id")[["full_name", "bvn_name", "email", "login_state"]])
    keep = view.cluster_id.isin(clusters.cluster_id) | (view.tier != "allow")
    keep |= view.index.isin(view[~keep].sample(min(300, int((~keep).sum())), random_state=0).index)
    view = view[keep].copy()
    why = [reasons(view.loc[a], contrib.loc[a]) for a in view.index]
    view["reasons"] = [json.dumps(w) for w in why]
    view["action"] = [json.dumps(suggest_action(t, w)) for t, w in zip(view.tier, why)]
    view["parts"] = [json.dumps(group_contributions(contrib.loc[a])) for a in view.index]
    view.reset_index().to_parquet(DATA_DIR / "dashboard_accounts.parquet", index=False)
    clusters.to_parquet(DATA_DIR / "dashboard_clusters.parquet", index=False)
    # Links inside suspected clusters, by shared entity, for drawing.
    _, usable = adjacency(now.index, store.links[store.links.day < end])
    members = view[view.cluster_id.isin(clusters.cluster_id)]
    e = usable[usable.account_id.isin(members.index)].copy()
    e["cluster_id"] = e.account_id.map(members.cluster_id)
    e = e[e.duplicated(["cluster_id", "etype", "entity"], keep=False)]
    e[["cluster_id", "account_id", "etype", "entity", "degree"]].to_parquet(DATA_DIR / "dashboard_links.parquet", index=False)


def seed_cases() -> int:
    """Fill an empty review queue with the accounts flagged on the last day. Never touches existing cases."""
    if (CASE_DIR / "cases.db").exists():
        return 0
    store = CaseStore(CASE_DIR / "cases.db", AuditLog(CASE_DIR / "audit.db"))
    v = pd.read_parquet(DATA_DIR / "dashboard_accounts.parquet")
    v = v[v.tier.isin(["hold", "step_up"])]
    for a in v.itertuples():
        store.open_alert({"decision_id": uuid.uuid4().hex, "account_id": a.account_id, "tier": a.tier,
                          "risk_score": round(100 * a.score, 1), "reasons": json.loads(a.reasons)})
    return len(v)


def _average(items):
    """Mean and standard deviation across worlds, keeping the nested layout."""
    if isinstance(items[0], dict):
        return {k: _average([i[k] for i in items]) for k in items[0]}
    return {"mean": float(np.mean(items)), "sd": float(np.std(items, ddof=1))}


def _one_world(seed: int, base: GenConfig) -> dict:
    cfg = GenConfig(seed, base.n_legit, base.n_rings, base.n_synthetic_groups, base.n_cohorts)
    data = generate(cfg)
    store = FeatureStore(data)
    snaps = store.snapshots([float((c + 1) * COHORT_DAYS) for c in range(cfg.n_cohorts)], n_jobs=1)
    table, splits = cohort_table(snaps, data["labels"]), split_cohorts(cfg.n_cohorts)
    links = {d: store.links_at(d) for d in snaps}
    parts, _, scores, thresholds = train_and_score(table, splits, graphs={d: Graph.build(f, links[d]) for d, f in snaps.items()}, n_jobs=1)
    # Same world, same model, but blind to shared addresses, phone numbers and next of kin.
    blind = {d: f.drop(columns=GRAPH_FEATURES + ["cluster_id"]).pipe(
        lambda b, l=links[d]: b.join(graph_features(b, l[~l.etype.isin(CONTACT_COLUMNS.values())]))) for d, f in snaps.items()}
    _, _, s2, t2 = train_and_score(cohort_table(blind, data["labels"]), splits, {"graph": FULL_FEATURES}, n_jobs=1)
    scores["graph_no_contacts"], thresholds["graph_no_contacts"] = s2["graph"], t2["graph"]
    y = parts["test"].is_fraud.to_numpy()
    kinds = pd.DataFrame(by_fraud_type(parts["test"], scores, thresholds)).set_index("archetype")
    out = {"seed": seed}
    for k, s in scores.items():
        m = metrics(y, s, thresholds[k])
        out[k] = {"pr_auc": m["pr_auc"], "recall_at_fpr_0.005": recall_at_fpr(y, s, 0.005),
                  "step_up_fpr": m["step_up"]["fpr"], "step_up_recall": m["step_up"]["recall"], "step_up_precision": m["step_up"]["precision"],
                  "precision_at_100": m["precision_at_100"],
                  "synthetic_recall": float(kinds.loc["bust_out", f"recall_{k}"]) if "bust_out" in kinds.index else float("nan")}
    return {"scores": out, "fairness": slices(parts["test"], scores, thresholds),
            "labels": label_study(table, data, seed)}


def run_robustness(seeds=(1, 2, 3, 4, 5, 6), base: GenConfig = GenConfig(), n_jobs: int = 3, save: bool = True) -> dict:
    """Repeat everything on independently generated worlds, to separate signal from one lucky seed."""
    runs = Parallel(n_jobs=n_jobs)(delayed(_one_world)(s, base) for s in seeds)
    worlds = [r["scores"] for r in runs]
    # One test set flags only a few dozen honest users, so group gaps are judged on the pooled worlds.
    pooled = pd.concat([pd.DataFrame(r["fairness"]) for r in runs]).groupby("group", sort=False).sum().reset_index()
    for c in [c for c in pooled if c.startswith("flagged_")]:
        pooled[c.replace("flagged", "fpr")] = pooled[c] / pooled.honest_users
    summary = {k: {m: {"mean": float(np.nanmean([w[k][m] for w in worlds])), "sd": float(np.nanstd([w[k][m] for w in worlds], ddof=1))}
                   for m in worlds[0][k]} for k in worlds[0] if k != "seed"}
    out = {"seeds": list(seeds), "summary": summary, "fairness_pooled": pooled.to_dict("records"), "worlds": worlds,
           "label_study": _average([r["labels"] for r in runs]), "label_worlds": [r["labels"] for r in runs]}
    if save:
        REPORT_DIR.mkdir(exist_ok=True)
        (REPORT_DIR / "robustness.json").write_text(json.dumps(out, indent=1, default=_json), encoding="utf-8")
        write_validation_report()
    return out
