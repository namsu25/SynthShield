"""Append-only decision log. Every record carries the hash of the one before it, so an edit,
deletion or reordering anywhere in the log is detectable.

Set SYNTHSHIELD_AUDIT_KEY to sign records. Without a key, the chain only protects someone who
kept an earlier head hash, because an attacker could rebuild the whole log.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


class Database:
    """SQLite connection whose write blocks are safe across threads and processes."""

    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.con = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=15)
        self.con.row_factory = sqlite3.Row

    @contextmanager
    def write(self):
        with self.lock:
            self.con.execute("BEGIN IMMEDIATE")     # take the write lock before reading current state
            try:
                yield self.con
                self.con.execute("COMMIT")
            except BaseException:
                self.con.execute("ROLLBACK")
                raise

    def read(self, sql: str, args=()) -> list[sqlite3.Row]:
        with self.lock:
            return self.con.execute(sql, args).fetchall()


class AuditLog:
    def __init__(self, path: Path | str, key: str | None = None):
        self._key = (key if key is not None else os.environ.get("SYNTHSHIELD_AUDIT_KEY", "")).encode()
        self.db = Database(path)
        self.db.con.execute("CREATE TABLE IF NOT EXISTS log (seq INTEGER PRIMARY KEY, body TEXT NOT NULL, hash TEXT NOT NULL)")

    def _digest(self, raw: str) -> str:
        b = raw.encode()
        return hmac.new(self._key, b, hashlib.sha256).hexdigest() if self._key else hashlib.sha256(b).hexdigest()

    def append(self, event: str, actor: str, details: dict) -> dict:
        with self.db.write() as con:
            last = con.execute("SELECT seq, hash FROM log ORDER BY seq DESC LIMIT 1").fetchone()
            seq, prev = (last["seq"] + 1, last["hash"]) if last else (1, GENESIS)
            body = {"seq": seq, "at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event, "actor": actor,
                    "details": details, "prev": prev}
            raw = json.dumps(body, sort_keys=True, ensure_ascii=False)
            con.execute("INSERT INTO log VALUES (?,?,?)", (seq, raw, self._digest(raw)))
        return {**body, "hash": self._digest(raw)}

    def records(self, limit: int | None = None) -> list[dict]:
        rows = self.db.read("SELECT body, hash FROM log ORDER BY seq" + (" DESC LIMIT ?" if limit else ""), (limit,) if limit else ())
        return [{**json.loads(r["body"]), "hash": r["hash"]} for r in rows]

    def verify(self, expected_head: str | None = None) -> dict:
        """Re-walk the log. Pass a head hash saved earlier to also detect removed final records."""
        prev, n, seen = GENESIS, 0, expected_head in (None, GENESIS)
        for r in self.db.read("SELECT seq, body, hash FROM log ORDER BY seq"):
            n += 1
            body = json.loads(r["body"])
            if r["seq"] != n or body["seq"] != n or body["prev"] != prev or not hmac.compare_digest(r["hash"], self._digest(r["body"])):
                return {"valid": False, "records": n, "first_bad_record": n, "head": prev}
            prev = r["hash"]
            seen |= prev == expected_head
        return {"valid": bool(seen), "records": n, "first_bad_record": None, "head": prev}
