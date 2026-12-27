"""FastAPI service. Run with `python run.py api`, then open /docs."""
from __future__ import annotations

import hashlib
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .audit import AuditLog
from .cases import CaseError, CaseStore
from .config import CASE_DIR, MODEL_DIR
from .service import RiskService


class Login(BaseModel):
    device: str = Field(max_length=100)
    ip: str = Field(max_length=100)


class Transaction(BaseModel):
    hours_ago: float = Field(ge=0, le=60 * 24)
    direction: Literal["in", "out"]
    amount: float = Field(gt=0, le=1e10)
    channel: Literal["transfer", "crypto", "pos", "airtime", "bills", "ussd", "loan"] = "transfer"
    counterparty: str = Field(max_length=100)
    own_name: bool = Field(False, description="True when the sender is the account holder")


class Application(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    bvn_name: str = Field(min_length=2, max_length=120)
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+$", max_length=200)
    kyc_tier: Literal[1, 2, 3] = 2
    dob_match: bool = True
    liveness_score: float = Field(0.9, ge=0, le=1)
    sim_age_days: int = Field(ge=0)
    bvn_age_days: int = Field(ge=0)
    onboarding: Literal["app", "agent"] = "app"
    account_age_days: float = Field(1, gt=0, le=59)
    address: str | None = Field(None, max_length=200, description="Any stable token, ideally hashed")
    phone: str | None = Field(None, max_length=100)
    next_of_kin: str | None = Field(None, max_length=100)
    watchlist_hits: int = Field(0, ge=0, le=100, description="Times the BVN appeared on the temporary watchlist")
    logins: list[Login] = Field(default_factory=list, max_length=50)
    transactions: list[Transaction] = Field(default_factory=list, max_length=1000)

    model_config = {"json_schema_extra": {"example": {
        "full_name": "Musa Garba", "bvn_name": "GARBA MUSA", "email": "chinedu.okafor88@gmail.com", "kyc_tier": 2,
        "dob_match": True, "liveness_score": 0.71, "sim_age_days": 6, "bvn_age_days": 900, "account_age_days": 5,
        "logins": [{"device": "new-device-1", "ip": "ip-1"}],
        "transactions": [
            {"hours_ago": 100, "direction": "in", "amount": 3000, "counterparty": "payer-1"},
            {"hours_ago": 30, "direction": "in", "amount": 180000, "counterparty": "payer-2"},
            {"hours_ago": 29.8, "direction": "out", "amount": 176000, "channel": "crypto", "counterparty": "wallet-9"},
            {"hours_ago": 6, "direction": "in", "amount": 195000, "counterparty": "payer-3"},
            {"hours_ago": 5.7, "direction": "out", "amount": 192000, "channel": "crypto", "counterparty": "wallet-9"}]}}}


class Reason(BaseModel):
    reason: str
    feature: str
    theme: str
    contribution: float


class Action(BaseModel):
    code: str
    customer_friction: str
    detail: str


class Proposal(BaseModel):
    analyst: str = Field(min_length=1, max_length=80)
    outcome: Literal["confirmed_fraud", "cleared"]
    note: str = Field(min_length=3, max_length=2000)


class Review(BaseModel):
    analyst: str = Field(min_length=1, max_length=80)
    approve: bool


class Appeal(BaseModel):
    decision_id: str = Field(max_length=40)
    message: str = Field(min_length=3, max_length=2000)


class RiskResponse(BaseModel):
    decision_id: str = Field(description="Quote this to appeal")
    model_version: str
    case_id: str | None = None
    human_decision: str | None = Field(None, description="Standing outcome of a human review, if any")
    account_id: str
    risk_score: float = Field(description="0-100, the calibrated fraud probability as a percentage")
    fraud_probability: float
    tier: Literal["allow", "monitor", "step_up", "hold"]
    reasons: list[Reason]
    suggested_action: Action
    contribution_by_area: dict[str, float]
    linked_accounts: int
    cluster_size: int


def _model_version() -> str:
    p = MODEL_DIR / "model.joblib"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else "in-memory"


def create_app(service: RiskService | None = None, cases: CaseStore | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or RiskService.from_disk()
        app.state.cases = cases or CaseStore(CASE_DIR / "cases.db", AuditLog(CASE_DIR / "audit.db"))
        app.state.version = _model_version()
        yield

    app = FastAPI(title="SynthShield", version="1.0", lifespan=lifespan,
                  description="Risk scoring for mule networks and synthetic identities. Synthetic data only.")

    def decide(result: dict, request: Request) -> dict:
        """Record the decision, open a case if a person must look, and respect earlier human outcomes."""
        store: CaseStore = request.app.state.cases
        d = {**result, "decision_id": uuid.uuid4().hex, "model_version": request.app.state.version, "case_id": None, "human_decision": None}
        if d["account_id"] != "APPLICANT":
            d["human_decision"] = store.human_decision(d["account_id"])
        if d["human_decision"] == "cleared" and d["tier"] in ("step_up", "hold"):
            d["suggested_action"] = {"code": "CLEARED_BY_REVIEW", "customer_friction": "none",
                                     "detail": "Two analysts reviewed and cleared this account recently. Keep watching silently."}
        # Names, emails and contact details are deliberately left out of the log.
        store.audit.append("scored", "model", {"decision_id": d["decision_id"], "account_id": d["account_id"], "score": d["risk_score"],
                                               "tier": d["tier"], "action": d["suggested_action"]["code"], "model": d["model_version"],
                                               "features": [r["feature"] for r in d["reasons"]]})
        if d["human_decision"] is None:
            case = store.open_alert(d)
            d["case_id"] = case and case["case_id"]
        return d

    def guarded(fn, *args):
        try:
            return fn(*args)
        except KeyError:
            raise HTTPException(404, "Not found") from None
        except CaseError as e:
            raise HTTPException(409, str(e)) from None

    @app.get("/cases")
    def list_cases(request: Request, status: Literal["open", "awaiting_approval", "closed"] | None = None):
        return request.app.state.cases.list(status)

    @app.post("/cases/{case_id}/propose")
    def propose(case_id: str, body: Proposal, request: Request):
        return guarded(request.app.state.cases.propose, case_id, body.analyst, body.outcome, body.note)

    @app.post("/cases/{case_id}/review")
    def review(case_id: str, body: Review, request: Request):
        return guarded(request.app.state.cases.review, case_id, body.analyst, body.approve)

    @app.post("/appeals", status_code=201)
    def appeal(body: Appeal, request: Request):
        c = guarded(request.app.state.cases.appeal, body.decision_id, body.message)
        return {"case_id": c["case_id"], "status": c["status"], "detail": "A person who did not make the original decision will review this."}

    @app.get("/audit/verify")
    def verify(request: Request, expected_head: str | None = None):
        return request.app.state.cases.audit.verify(expected_head)

    @app.get("/health")
    def health(request: Request):
        s = request.app.state.service
        return {"status": "ok", "accounts_in_graph": len(s.static), "thresholds": s.model.thresholds}

    @app.get("/score/{account_id}", response_model=RiskResponse)
    def score_account(account_id: str, request: Request):
        s = request.app.state.service
        if not s.has(account_id):
            raise HTTPException(404, "Account not found among those opened in the last 60 days")
        return decide(s.score_existing(account_id), request)

    @app.post("/score", response_model=RiskResponse)
    def score_application(body: Application, request: Request):
        d = body.model_dump()
        logins, tx, hits = d.pop("logins"), d.pop("transactions"), d.pop("watchlist_hits")
        if any(t["hours_ago"] > body.account_age_days * 24 for t in tx):
            raise HTTPException(422, "A transaction is older than the account")
        # Audit-only columns the feature code expects; the model never reads them.
        d |= {"home_state": "", "login_state": "", "age": 0, "name_group": ""}
        return decide(request.app.state.service.score_new(d, logins, tx, hits), request)

    return app


app = create_app()
