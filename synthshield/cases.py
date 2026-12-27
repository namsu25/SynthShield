"""Human review queue: maker-checker decisions, expiring holds, and customer appeals.

The model never closes an account. It opens a case; one analyst proposes an outcome and a
different one approves it. An appeal always goes to people who did not make the decision.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .audit import AuditLog, Database

HOLD_HOURS = 24
CLEARED_DAYS = 30           # how long a human "cleared" decision outranks the model
OUTCOMES = ("confirmed_fraud", "cleared")


class CaseError(ValueError):
    """The requested step is not allowed in the case's current state."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


class CaseStore:
    def __init__(self, path: Path | str, audit: AuditLog):
        self.audit, self.db = audit, Database(path)
        self.db.con.execute("""CREATE TABLE IF NOT EXISTS cases (
            case_id TEXT PRIMARY KEY, kind TEXT, decision_id TEXT, account_id TEXT, tier TEXT, score REAL, reasons TEXT, status TEXT,
            opened_at TEXT, hold_until TEXT, assignee TEXT, maker TEXT, checker TEXT, outcome TEXT, note TEXT, closed_at TEXT,
            appeal_of TEXT, excluded TEXT)""")
        # Several decisions can point at one case; a customer may appeal any of them.
        self.db.con.execute("CREATE TABLE IF NOT EXISTS decisions (decision_id TEXT PRIMARY KEY, case_id TEXT)")

    def _one(self, sql: str, args=()):
        rows = self.db.read(sql, args)
        return rows[0] if rows else None

    def _row(self, r: sqlite3.Row) -> dict:
        d = dict(r)
        d["reasons"], d["excluded"] = json.loads(d["reasons"]), json.loads(d["excluded"])
        d["hold_active"] = bool(d["hold_until"] and d["status"] != "closed" and _now().isoformat() < d["hold_until"])
        return d

    def get(self, case_id: str) -> dict:
        r = self._one("SELECT * FROM cases WHERE case_id=?", (case_id,))
        if r is None:
            raise KeyError(case_id)
        return self._row(r)

    def list(self, status: str | None = None, limit: int = 100) -> list[dict]:
        """Appeals first, then highest score."""
        q = "SELECT * FROM cases" + (" WHERE status=?" if status else "") + " ORDER BY kind='appeal' DESC, score DESC LIMIT ?"
        return [self._row(r) for r in self.db.read(q, (status, limit) if status else (limit,))]

    def _insert(self, **v) -> dict:
        v = {"case_id": uuid.uuid4().hex[:12], "status": "open", "opened_at": _now().isoformat(), "excluded": "[]", **v}
        self.db.con.execute(f"INSERT INTO cases ({','.join(v)}) VALUES ({','.join('?' * len(v))})", tuple(v.values()))
        if v["kind"] == "alert":
            self._link(v["decision_id"], v["case_id"])
        self.audit.append("case_opened", "system" if v["kind"] == "alert" else "customer",
                          {k: v.get(k) for k in ("case_id", "kind", "decision_id", "account_id", "tier", "appeal_of")})
        return self.get(v["case_id"])

    def open_alert(self, decision: dict) -> dict | None:
        """Open a case for a light check or a hold. An account has at most one open case."""
        if decision["tier"] not in ("step_up", "hold"):
            return None
        with self.db.write():
            if decision["account_id"] != "APPLICANT":
                r = self._one("SELECT case_id FROM cases WHERE account_id=? AND status!='closed'", (decision["account_id"],))
                if r:
                    self._link(decision["decision_id"], r["case_id"])
                    return self.get(r["case_id"])
            hold = (_now() + timedelta(hours=HOLD_HOURS)).isoformat() if decision["tier"] == "hold" else None
            return self._insert(kind="alert", decision_id=decision["decision_id"], account_id=decision["account_id"], tier=decision["tier"],
                                score=decision["risk_score"], reasons=json.dumps([r["reason"] for r in decision["reasons"]]), hold_until=hold)

    def _link(self, decision_id: str, case_id: str):
        self.db.con.execute("INSERT OR IGNORE INTO decisions VALUES (?,?)", (decision_id, case_id))

    def _update(self, case_id: str, event: str, actor: str, **v) -> dict:
        self.db.con.execute(f"UPDATE cases SET {','.join(f'{k}=?' for k in v)} WHERE case_id=?", (*v.values(), case_id))
        self.audit.append(event, actor, {"case_id": case_id, **v})
        return self.get(case_id)

    @staticmethod
    def _allowed(case: dict, analyst: str):
        if analyst in case["excluded"]:
            raise CaseError("This analyst decided the original case and cannot handle its appeal")

    def propose(self, case_id: str, analyst: str, outcome: str, note: str) -> dict:
        with self.db.write():
            c = self.get(case_id)
            self._allowed(c, analyst)
            if c["status"] != "open":
                raise CaseError(f"Case is {c['status']}, not open")
            if outcome not in OUTCOMES:
                raise CaseError(f"Outcome must be one of {OUTCOMES}")
            if not note.strip():
                raise CaseError("A written reason is required")
            return self._update(case_id, "outcome_proposed", analyst, status="awaiting_approval", assignee=analyst, maker=analyst, outcome=outcome, note=note)

    def review(self, case_id: str, analyst: str, approve: bool) -> dict:
        with self.db.write():
            c = self.get(case_id)
            self._allowed(c, analyst)
            if c["status"] != "awaiting_approval":
                raise CaseError("Nothing to approve yet")
            if analyst == c["maker"]:
                raise CaseError("A second analyst must approve")
            if not approve:
                return self._update(case_id, "outcome_rejected", analyst, status="open", outcome=None, maker=None)
            return self._update(case_id, "case_closed", analyst, status="closed", checker=analyst, outcome=c["outcome"], closed_at=_now().isoformat())

    def appeal(self, decision_id: str, message: str) -> dict:
        """The customer contests a decision. Opens a fresh human review, with the first deciders excluded."""
        with self.db.write():
            r = self._one("SELECT c.* FROM cases c JOIN decisions d USING (case_id) WHERE d.decision_id=?", (decision_id,))
            if r is None:
                raise KeyError(decision_id)
            c = self._row(r)
            pending = self._one("SELECT case_id FROM cases WHERE appeal_of=? AND status!='closed'", (c["case_id"],))
            if pending:
                raise CaseError("An appeal on this decision is already open")
            if c["status"] != "closed":
                # Nobody has decided yet, so the appeal and the review are merged into one.
                self._update(c["case_id"], "case_superseded_by_appeal", "customer", status="closed", closed_at=_now().isoformat(), outcome=None)
            deciders = [a for a in (c["maker"], c["checker"]) if a]
            return self._insert(kind="appeal", decision_id=decision_id, account_id=c["account_id"], tier=c["tier"], score=c["score"],
                                reasons=json.dumps(c["reasons"]), hold_until=c["hold_until"], note=message[:2000], appeal_of=c["case_id"],
                                excluded=json.dumps(deciders))

    def human_decision(self, account_id: str) -> str | None:
        """Latest standing human outcome. A clearance lapses after CLEARED_DAYS."""
        r = self._one("SELECT outcome, closed_at FROM cases WHERE account_id=? AND status='closed' AND outcome IS NOT NULL "
                            "ORDER BY closed_at DESC LIMIT 1", (account_id,))
        if r is None:
            return None
        lapsed = datetime.fromisoformat(r["closed_at"]) < _now() - timedelta(days=CLEARED_DAYS)
        return None if r["outcome"] == "cleared" and lapsed else r["outcome"]
