"""Landlord-free quorum-replicated epoch journal.

Each ``JournalVoterServer`` is an independent process with its own SQLite file.
A session is replicated across ``N`` voters; a write is durable once ``quorum =
N // 2 + 1`` voters accept it. Ownership moves by *fencing*: a new owner
proposes ``max_epoch + 1`` to a quorum, which closes the previous epoch and
rejects any later write that carries an older epoch.

Because any fencing quorum intersects any commit quorum, the longest verified
prefix among fenced voters contains every token that was ever acknowledged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sqlite3
import sys
import threading
import time
from collections.abc import Iterable
from contextlib import contextmanager
from typing import Any, Iterator

from .auth import ROLE_GATEWAY, NetworkAuthority, TokenError
from .transport import Request, Responder, ThreadedEndpointServer, TransportError, request_json

__all__ = [
    "JournalError",
    "QuorumUnavailableError",
    "StaleEpochError",
    "SessionNotFoundError",
    "JournalConflictError",
    "JournalCorruptError",
    "JournalVoterServer",
    "ReplicatedEpochJournal",
    "main",
]

SESSION_STATUSES = frozenset({"running", "paused", "cancelled", "completed"})
DISCONNECT_POLICIES = frozenset({"continue", "cancel", "pause"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    network_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    revision TEXT NOT NULL,
    prompt TEXT NOT NULL,
    max_tokens INTEGER NOT NULL,
    disconnect_policy TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    synced_epoch INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL,
    status_version INTEGER NOT NULL DEFAULT 0,
    snapshot_meta_json TEXT NOT NULL,
    tool_at_pos INTEGER,
    client_sub TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tokens (
    session_id TEXT NOT NULL,
    pos INTEGER NOT NULL,
    token_id INTEGER NOT NULL,
    token_text TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    PRIMARY KEY (session_id, pos)
);
CREATE TABLE IF NOT EXISTS closures (
    session_id TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    closed_by TEXT NOT NULL,
    last_pos INTEGER NOT NULL,
    cert_hash TEXT NOT NULL,
    PRIMARY KEY (session_id, epoch)
);
"""

_SESSION_COLUMNS = (
    "session_id",
    "network_id",
    "model_id",
    "revision",
    "prompt",
    "max_tokens",
    "disconnect_policy",
    "owner_id",
    "epoch",
    "synced_epoch",
    "status",
    "status_version",
    "snapshot_meta_json",
    "tool_at_pos",
    "client_sub",
    "created_at",
    "updated_at",
)


class JournalError(RuntimeError):
    """Base class for journal failures."""


class QuorumUnavailableError(JournalError):
    """Fewer than a quorum of voters accepted the operation."""


class StaleEpochError(JournalError):
    """A voter rejected the operation because its epoch is no longer current."""

    def __init__(self, message: str, current_epoch: int | None = None) -> None:
        super().__init__(message)
        self.current_epoch = current_epoch


class SessionNotFoundError(JournalError):
    """The session is unknown to a quorum of voters."""


class JournalConflictError(JournalError):
    """A quorum of voters holds a conflicting session definition."""


class JournalCorruptError(JournalError):
    """Voters disagree on committed token content; state cannot be trusted."""


class _Reject(Exception):
    """Internal: a request failed with an HTTP status and JSON payload."""

    def __init__(self, status: int, payload: dict[str, Any]) -> None:
        super().__init__(payload.get("error", "rejected"))
        self.status = status
        self.payload = payload


def _canonical(value: Any) -> str:
    """Return canonical JSON text."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _int_field(body: dict[str, Any], name: str, *, minimum: int = 0) -> int:
    """Return an integer field or raise ValueError."""
    value = body.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _text_field(body: dict[str, Any], name: str, *, allow_empty: bool = False) -> str:
    """Return a string field or raise ValueError."""
    value = body.get(name)
    if not isinstance(value, str) or (not allow_empty and not value):
        raise ValueError(f"{name} must be a non-empty string")
    return value


class JournalVoterServer:
    """One independent journal voter backed by its own SQLite database.

    Args:
        db_path: SQLite file owned exclusively by this voter.
        endpoint: ``http://127.0.0.1:<port>`` or ``unix:///path.sock``.
        voter_id: Stable identifier reported by ``/health``.
        authority: When given, every endpoint except ``/health`` requires a
            ``ROLE_GATEWAY`` token from this authority.
        request_timeout: Per-connection socket timeout in seconds.
    """

    def __init__(
        self,
        db_path: str,
        *,
        endpoint: str,
        voter_id: str,
        authority: NetworkAuthority | None = None,
        request_timeout: float = 5.0,
    ) -> None:
        if not isinstance(voter_id, str) or not voter_id:
            raise ValueError("voter_id must be a non-empty string")
        self.voter_id = voter_id
        self._authority = authority
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            str(db_path), timeout=5.0, isolation_level=None, check_same_thread=False
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.executescript(_SCHEMA)
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(sessions)").fetchall()
        }
        if "synced_epoch" not in cols:
            self._conn.execute(
                "ALTER TABLE sessions ADD COLUMN synced_epoch INTEGER NOT NULL DEFAULT 1"
            )
            self._conn.execute("UPDATE sessions SET synced_epoch = epoch")
        if "status_version" not in cols:
            self._conn.execute(
                "ALTER TABLE sessions ADD COLUMN status_version INTEGER NOT NULL DEFAULT 0"
            )
        if "tool_at_pos" not in cols:
            self._conn.execute("ALTER TABLE sessions ADD COLUMN tool_at_pos INTEGER")
        if "client_sub" not in cols:
            self._conn.execute("ALTER TABLE sessions ADD COLUMN client_sub TEXT")
        self._server = ThreadedEndpointServer(
            endpoint, self._route, request_timeout=request_timeout
        )

    @property
    def endpoint(self) -> str:
        """Endpoint clients should use."""
        return self._server.endpoint

    def start(self) -> None:
        """Start serving in the background."""
        self._server.start()

    def stop(self) -> None:
        """Stop serving and close the database."""
        self._server.stop()
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    # ----- request routing -------------------------------------------------

    def _route(self, req: Request, resp: Responder) -> None:
        """Dispatch one request and always produce exactly one response."""
        try:
            if req.method == "GET" and req.path == "/health":
                resp.send_json(200, {"ok": True, "voter_id": self.voter_id})
                return
            if self._authority is not None:
                try:
                    self._authority.verify_token(
                        req.token or "", required_role=ROLE_GATEWAY
                    )
                except TokenError:
                    resp.send_json(401, {"error": "unauthorized"})
                    return
            body = req.body or {}
            if req.method == "POST" and req.path == "/sessions/create":
                payload = self._create(body)
            elif req.method == "POST" and req.path == "/sessions/fence":
                payload = self._fence(body)
            elif req.method == "POST" and req.path == "/sessions/commit":
                payload = self._commit(body)
            elif req.method == "POST" and req.path == "/sessions/sync":
                payload = self._sync(body)
            elif req.method == "POST" and req.path == "/sessions/status":
                payload = self._status(body)
            elif req.method == "GET" and req.path.startswith("/sessions/"):
                session_id = req.path[len("/sessions/"):]
                if not session_id or "/" in session_id:
                    raise _Reject(404, {"error": "not_found"})
                payload = self._get(session_id)
            else:
                raise _Reject(404, {"error": "not_found"})
            resp.send_json(200, payload)
        except _Reject as rej:
            resp.send_json(rej.status, rej.payload)
        except ValueError as exc:
            resp.send_json(400, {"error": "bad_request", "detail": str(exc)})

    # ----- transactional helpers ------------------------------------------

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """Run a block inside ``BEGIN IMMEDIATE`` under the voter lock."""
        with self._lock:
            if self._conn is None:
                raise _Reject(503, {"error": "shutting_down"})
            conn = self._conn
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _session_dict(conn: sqlite3.Connection, session_id: str) -> dict[str, Any] | None:
        """Return the session row as a dict, or None."""
        row = conn.execute(
            f"SELECT {', '.join(_SESSION_COLUMNS)} FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        session = dict(zip(_SESSION_COLUMNS, row))
        session["snapshot_meta"] = json.loads(session.pop("snapshot_meta_json"))
        return session

    @staticmethod
    def _tokens(conn: sqlite3.Connection, session_id: str) -> list[dict[str, Any]]:
        """Return committed tokens in position order."""
        rows = conn.execute(
            "SELECT pos, token_id, token_text, epoch FROM tokens "
            "WHERE session_id = ? ORDER BY pos",
            (session_id,),
        ).fetchall()
        return [
            {"pos": r[0], "token_id": r[1], "token_text": r[2], "epoch": r[3]}
            for r in rows
        ]

    @staticmethod
    def _closures(conn: sqlite3.Connection, session_id: str) -> list[dict[str, Any]]:
        """Return closure certificates ordered by epoch."""
        rows = conn.execute(
            "SELECT epoch, closed_by, last_pos, cert_hash FROM closures "
            "WHERE session_id = ? ORDER BY epoch",
            (session_id,),
        ).fetchall()
        return [
            {"session_id": session_id, "epoch": r[0], "closed_by": r[1],
             "last_pos": r[2], "cert_hash": r[3]}
            for r in rows
        ]

    # ----- operations ------------------------------------------------------

    def _create(self, body: dict[str, Any]) -> dict[str, Any]:
        session_id = _text_field(body, "session_id")
        owner_id = _text_field(body, "owner_id")
        network_id = _text_field(body, "network_id")
        model_id = _text_field(body, "model_id")
        revision = _text_field(body, "revision")
        prompt = _text_field(body, "prompt", allow_empty=True)
        max_tokens = _int_field(body, "max_tokens", minimum=1)
        policy = _text_field(body, "disconnect_policy")
        if policy not in DISCONNECT_POLICIES:
            raise ValueError("unknown disconnect_policy")
        raw_tool_at = body.get("tool_at_pos")
        tool_at_pos: int | None = None
        if raw_tool_at is not None:
            tool_at_pos = _int_field(body, "tool_at_pos", minimum=0)
        raw_sub = body.get("client_sub")
        client_sub: str | None = None
        if raw_sub is not None:
            client_sub = _text_field(body, "client_sub")
        bootstrap_epoch: int | None = None
        if "bootstrap_epoch" in body and body["bootstrap_epoch"] is not None:
            bootstrap_epoch = _int_field(body, "bootstrap_epoch", minimum=1)
        wanted = {
            "owner_id": owner_id,
            "network_id": network_id,
            "model_id": model_id,
            "revision": revision,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "disconnect_policy": policy,
            "tool_at_pos": tool_at_pos,
            "client_sub": client_sub,
        }
        with self._tx() as conn:
            existing = self._session_dict(conn, session_id)
            if existing is not None:
                if all(existing[key] == value for key, value in wanted.items()):
                    return {"ok": True, "created": False, "session": existing}
                raise _Reject(409, {"error": "session_conflict"})
            now = time.time()
            init_epoch = bootstrap_epoch if bootstrap_epoch is not None else 1
            init_synced = 0 if bootstrap_epoch is not None else 1
            conn.execute(
                "INSERT INTO sessions (session_id, network_id, model_id, revision, prompt, "
                "max_tokens, disconnect_policy, owner_id, epoch, synced_epoch, status, "
                "status_version, snapshot_meta_json, tool_at_pos, client_sub, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', 0, '{}', ?, ?, ?, ?)",
                (session_id, network_id, model_id, revision, prompt, max_tokens,
                 policy, owner_id, init_epoch, init_synced, tool_at_pos, client_sub, now, now),
            )
            session = self._session_dict(conn, session_id)
        return {"ok": True, "created": True, "session": session}

    def _fence(self, body: dict[str, Any]) -> dict[str, Any]:
        session_id = _text_field(body, "session_id")
        new_owner = _text_field(body, "new_owner_id")
        proposed = _int_field(body, "proposed_epoch", minimum=1)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT epoch FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if row is None:
                raise _Reject(404, {"error": "not_found"})
            current = row[0]
            if proposed <= current:
                raise _Reject(
                    409, {"error": "stale_epoch", "current_epoch": current}
                )
            last = conn.execute(
                "SELECT MAX(pos) FROM tokens WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            last_pos = -1 if last is None else int(last)
            cert_hash = hashlib.sha256(
                _canonical({
                    "session_id": session_id,
                    "closed_epoch": current,
                    "closed_by": new_owner,
                    "last_pos": last_pos,
                    "new_epoch": proposed,
                }).encode("utf-8")
            ).hexdigest()
            conn.execute(
                "INSERT INTO closures (session_id, epoch, closed_by, last_pos, cert_hash) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, current, new_owner, last_pos, cert_hash),
            )
            conn.execute(
                "UPDATE sessions SET owner_id = ?, epoch = ?, updated_at = ? "
                "WHERE session_id = ?",
                (new_owner, proposed, time.time(), session_id),
            )
            session = self._session_dict(conn, session_id)
            tokens = self._tokens(conn, session_id)
        return {
            "ok": True,
            "epoch": proposed,
            "previous_epoch": current,
            "last_pos": last_pos,
            "closure_cert": {
                "session_id": session_id,
                "epoch": current,
                "closed_by": new_owner,
                "last_pos": last_pos,
                "cert_hash": cert_hash,
            },
            "session": session,
            "committed_tokens": tokens,
        }

    def _commit(self, body: dict[str, Any]) -> dict[str, Any]:
        session_id = _text_field(body, "session_id")
        epoch = _int_field(body, "epoch", minimum=1)
        if "entry_epoch" in body and body["entry_epoch"] is not None:
            entry_epoch = _int_field(body, "entry_epoch", minimum=1)
            if entry_epoch != epoch:
                raise ValueError("entry_epoch must equal epoch")
        pos = _int_field(body, "pos")
        token_id = _int_field(body, "token_id")
        token_text = _text_field(body, "token_text", allow_empty=True)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT epoch, synced_epoch, status FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise _Reject(404, {"error": "not_found"})
            current, synced_epoch, current_status = row[0], row[1], row[2]
            if epoch < current:
                raise _Reject(409, {"error": "stale_epoch", "current_epoch": current})
            if epoch > current:
                raise _Reject(409, {"error": "lagging_epoch", "current_epoch": current})
            if synced_epoch != current:
                raise _Reject(
                    409,
                    {
                        "error": "unsynced_epoch",
                        "current_epoch": current,
                        "synced_epoch": synced_epoch,
                    },
                )
            if current_status == "cancelled":
                raise _Reject(409, {"error": "session_cancelled", "current_epoch": current})
            existing = conn.execute(
                "SELECT token_id, token_text FROM tokens WHERE session_id = ? AND pos = ?",
                (session_id, pos),
            ).fetchone()
            if existing is not None:
                if existing[0] == token_id and existing[1] == token_text:
                    return {"ok": True, "pos": pos, "epoch": current, "duplicate": True}
                raise _Reject(409, {"error": "token_conflict", "pos": pos})
            max_pos = conn.execute(
                "SELECT MAX(pos) FROM tokens WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            expected = (-1 if max_pos is None else int(max_pos)) + 1
            if pos != expected:
                raise _Reject(409, {"error": "hole", "expected_pos": expected})
            conn.execute(
                "INSERT INTO tokens (session_id, pos, token_id, token_text, epoch) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, pos, token_id, token_text, current),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (time.time(), session_id),
            )
        return {"ok": True, "pos": pos, "epoch": current, "duplicate": False}

    def _sync(self, body: dict[str, Any]) -> dict[str, Any]:
        """Atomically replace a voter's token log, re-stamp to ``epoch``, and mark synced.

        Once a voter is already synced for ``epoch``, duplicate syncs whose
        snapshot is a prefix of the current log return 200 idempotently without
        rolling back post-sync commits; conflicting payloads return 409
        ``already_synced``.
        """
        session_id = _text_field(body, "session_id")
        epoch = _int_field(body, "epoch", minimum=1)
        owner_id = _text_field(body, "owner_id")
        sync_status = body.get("status")
        if sync_status is not None:
            sync_status = _text_field(body, "status")
            if sync_status not in SESSION_STATUSES:
                raise ValueError("unknown status")
        sync_status_version = (
            _int_field(body, "status_version", minimum=0)
            if "status_version" in body and body["status_version"] is not None
            else None
        )
        sync_snapshot_meta = body.get("snapshot_meta")
        if sync_snapshot_meta is not None and not isinstance(sync_snapshot_meta, dict):
            raise ValueError("snapshot_meta must be an object")
        raw_tokens = body.get("tokens")
        if not isinstance(raw_tokens, list):
            raise ValueError("tokens must be a list")
        parsed: list[tuple[int, int, str]] = []
        for idx, item in enumerate(raw_tokens):
            if not isinstance(item, dict):
                raise ValueError("each token must be an object")
            pos = _int_field(item, "pos", minimum=0)
            if pos != idx:
                raise ValueError("sync tokens must be contiguous from pos 0")
            tid = _int_field(item, "token_id")
            ttxt = _text_field(item, "token_text", allow_empty=True)
            parsed.append((pos, tid, ttxt))
        with self._tx() as conn:
            row = conn.execute(
                "SELECT epoch, synced_epoch, owner_id, status, status_version, snapshot_meta_json "
                "FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise _Reject(404, {"error": "not_found"})
            current, synced_epoch, current_owner, cur_status, cur_ver, cur_meta_json = row
            if epoch < current:
                raise _Reject(409, {"error": "stale_epoch", "current_epoch": current})
            if epoch > current:
                raise _Reject(409, {"error": "lagging_epoch", "current_epoch": current})
            if owner_id != current_owner:
                raise _Reject(409, {"error": "owner_mismatch", "owner_id": current_owner})
            if synced_epoch >= current:
                stored = self._tokens(conn, session_id)
                if len(stored) >= len(parsed) and all(
                    stored[idx]["pos"] == pos
                    and stored[idx]["token_id"] == tid
                    and stored[idx]["token_text"] == ttxt
                    and stored[idx]["epoch"] == current
                    for idx, (pos, tid, ttxt) in enumerate(parsed)
                ):
                    return {
                        "ok": True,
                        "idempotent": True,
                        "count": len(stored),
                        "epoch": current,
                        "synced_epoch": current,
                    }
                raise _Reject(
                    409,
                    {
                        "error": "already_synced",
                        "epoch": current,
                        "synced_epoch": synced_epoch,
                    },
                )
            conn.execute("DELETE FROM tokens WHERE session_id = ?", (session_id,))
            if parsed:
                conn.executemany(
                    "INSERT INTO tokens (session_id, pos, token_id, token_text, epoch) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [(session_id, pos, tid, ttxt, current) for pos, tid, ttxt in parsed],
                )
            new_status = cur_status
            new_ver = cur_ver
            new_meta_json = cur_meta_json
            if sync_status is not None and (
                sync_status_version is None or sync_status_version >= cur_ver
            ):
                if cur_status != "cancelled" or sync_status == "cancelled":
                    new_status = sync_status
                if sync_status_version is not None:
                    new_ver = max(cur_ver, sync_status_version)
                if sync_snapshot_meta is not None:
                    new_meta_json = _canonical(sync_snapshot_meta)
            conn.execute(
                "UPDATE sessions SET synced_epoch = ?, status = ?, status_version = ?, "
                "snapshot_meta_json = ?, updated_at = ? WHERE session_id = ?",
                (current, new_status, new_ver, new_meta_json, time.time(), session_id),
            )
        return {"ok": True, "count": len(parsed), "epoch": current, "synced_epoch": current}

    def _status(self, body: dict[str, Any]) -> dict[str, Any]:
        session_id = _text_field(body, "session_id")
        epoch = _int_field(body, "epoch", minimum=1)
        status = _text_field(body, "status")
        if status not in SESSION_STATUSES:
            raise ValueError("unknown status")
        snapshot_meta = body.get("snapshot_meta")
        if snapshot_meta is not None and not isinstance(snapshot_meta, dict):
            raise ValueError("snapshot_meta must be an object")
        with self._tx() as conn:
            row = conn.execute(
                "SELECT epoch, synced_epoch, status, status_version FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise _Reject(404, {"error": "not_found"})
            current, synced_epoch, cur_status, cur_ver = row
            if epoch < current:
                raise _Reject(409, {"error": "stale_epoch", "current_epoch": current})
            if epoch > current:
                raise _Reject(409, {"error": "lagging_epoch", "current_epoch": current})
            if synced_epoch != current:
                raise _Reject(
                    409,
                    {
                        "error": "unsynced_epoch",
                        "current_epoch": current,
                        "synced_epoch": synced_epoch,
                    },
                )
            if cur_status == "cancelled" and status != "cancelled":
                raise _Reject(409, {"error": "session_cancelled", "current_epoch": current})
            next_ver = cur_ver + 1
            if snapshot_meta is None:
                conn.execute(
                    "UPDATE sessions SET status = ?, status_version = ?, updated_at = ? "
                    "WHERE session_id = ?",
                    (status, next_ver, time.time(), session_id),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET status = ?, status_version = ?, snapshot_meta_json = ?, "
                    "updated_at = ? WHERE session_id = ?",
                    (status, next_ver, _canonical(snapshot_meta), time.time(), session_id),
                )
            session = self._session_dict(conn, session_id)
        return {"ok": True, "epoch": current, "session": session}

    def _get(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            if self._conn is None:
                raise _Reject(503, {"error": "shutting_down"})
            session = self._session_dict(self._conn, session_id)
            if session is None:
                raise _Reject(404, {"error": "not_found"})
            return {
                "session": session,
                "tokens": self._tokens(self._conn, session_id),
                "closures": self._closures(self._conn, session_id),
            }


def _log_rank(toks: list[dict[str, Any]]) -> tuple[int, int]:
    """Raft-style up-to-date rank: (last_entry_epoch, length)."""
    return (int(toks[-1]["epoch"]), len(toks)) if toks else (0, 0)


def _verified_longest(
    candidates: Iterable[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Reconcile voter logs by highest ``(last_entry_epoch, length)``.

    Lower-epoch unacknowledged minority suffixes are discarded rather than
    wedging recovery. Two entries at the same position with the *same* epoch
    and conflicting payloads still raise ``JournalCorruptError``.
    """
    lists = [list(c) for c in candidates]
    if not lists:
        return []
    for toks in lists:
        for index, tok in enumerate(toks):
            if tok["pos"] != index:
                raise JournalCorruptError("voter token sequence is not contiguous")
            ep = tok.get("epoch")
            if isinstance(ep, bool) or not isinstance(ep, int) or ep < 1:
                raise JournalCorruptError("voter token entry missing valid epoch")
    best = max(lists, key=_log_rank)
    for other in lists:
        for index in range(min(len(best), len(other))):
            tok = other[index]
            ref = best[index]
            if (tok["token_id"], tok["token_text"]) != (ref["token_id"], ref["token_text"]):
                if tok["epoch"] == ref["epoch"]:
                    raise JournalCorruptError(
                        f"voters disagree at pos {index} within epoch {tok['epoch']}"
                    )
                break
    return best


class ReplicatedEpochJournal:
    """Quorum client over ``N`` independent ``JournalVoterServer`` endpoints.

    Args:
        endpoints: Voter endpoints. ``quorum`` is ``len(endpoints) // 2 + 1``.
        token: Gateway bearer token sent to every voter.
        timeout: Per-request timeout in seconds.

    Raises:
        ValueError: If no endpoints or duplicate endpoints are given.
    """

    def __init__(
        self,
        endpoints: Iterable[str],
        *,
        token: str | None = None,
        timeout: float = 2.0,
    ) -> None:
        eps = list(endpoints)
        if not eps:
            raise ValueError("at least one voter endpoint is required")
        if len(set(eps)) != len(eps):
            raise ValueError("duplicate voter endpoints")
        self.endpoints = eps
        self.quorum = len(eps) // 2 + 1
        self._token = token
        self._timeout = float(timeout)

    def _call(
        self, endpoint: str, method: str, path: str, body: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]] | None:
        """Return ``(status, payload)`` or None when the voter is unreachable."""
        try:
            return request_json(
                endpoint, method, path, body, token=self._token, timeout=self._timeout
            )
        except (TransportError, ValueError):
            return None

    def create_session(
        self,
        session_id: str,
        owner_id: str,
        *,
        network_id: str,
        model_id: str,
        revision: str,
        prompt: str,
        max_tokens: int,
        disconnect_policy: str,
        tool_at_pos: int | None = None,
        client_sub: str | None = None,
    ) -> dict[str, Any]:
        """Create the session on every voter. Requires a quorum of acceptances.

        Raises:
            JournalConflictError: If a quorum holds a conflicting definition.
            QuorumUnavailableError: If fewer than a quorum accepted.
        """
        body: dict[str, Any] = {
            "session_id": session_id,
            "owner_id": owner_id,
            "network_id": network_id,
            "model_id": model_id,
            "revision": revision,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "disconnect_policy": disconnect_policy,
        }
        if tool_at_pos is not None:
            body["tool_at_pos"] = tool_at_pos
        if client_sub is not None:
            body["client_sub"] = client_sub
        ok = 0
        conflicts = 0
        session: dict[str, Any] | None = None
        for ep in self.endpoints:
            result = self._call(ep, "POST", "/sessions/create", body)
            if result is None:
                continue
            status, payload = result
            if status == 200:
                ok += 1
                session = session or payload.get("session")
            elif status == 409:
                conflicts += 1
        if conflicts >= self.quorum:
            raise JournalConflictError("session already exists with different parameters")
        if ok < self.quorum or session is None:
            raise QuorumUnavailableError(
                f"create_session accepted by {ok} of {len(self.endpoints)} voters"
            )
        return session

    def commit_token(
        self,
        session_id: str,
        epoch: int,
        pos: int,
        token_id: int,
        token_text: str,
    ) -> int:
        """Commit one token to all voters. Returns the number of acknowledgements.

        Raises:
            StaleEpochError: Immediately, if any voter reports a newer epoch.
            QuorumUnavailableError: If fewer than a quorum acknowledged.
        """
        body = {
            "session_id": session_id,
            "epoch": epoch,
            "pos": pos,
            "token_id": token_id,
            "token_text": token_text,
        }
        ok = 0
        stale_seen = False
        stale_epoch_hint: int | None = None
        cancelled_seen = False
        for ep in self.endpoints:
            result = self._call(ep, "POST", "/sessions/commit", body)
            if result is None:
                continue
            status, payload = result
            if status == 200:
                ok += 1
            elif status == 409 and payload.get("error") == "stale_epoch":
                voter_epoch = payload.get("current_epoch")
                if voter_epoch is None or voter_epoch > epoch:
                    stale_seen = True
                    if voter_epoch is not None:
                        stale_epoch_hint = max(stale_epoch_hint or 0, int(voter_epoch))
            elif status == 409 and payload.get("error") == "session_cancelled":
                cancelled_seen = True
        if ok >= self.quorum:
            return ok
        if stale_seen:
            raise StaleEpochError(
                f"epoch {epoch} is stale for session {session_id}",
                current_epoch=stale_epoch_hint,
            )
        if cancelled_seen:
            raise StaleEpochError(
                f"session {session_id} is cancelled",
                current_epoch=epoch,
            )
        raise QuorumUnavailableError(
            f"commit pos {pos} acknowledged by {ok} of {len(self.endpoints)} voters"
        )

    def _read_states(
        self, session_id: str
    ) -> tuple[dict[str, dict[str, Any]], list[str]]:
        """Return ``(states, missing_404_eps)`` from responding voters."""
        states: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        responded = 0
        for ep in self.endpoints:
            result = self._call(ep, "GET", f"/sessions/{session_id}")
            if result is None:
                continue
            status, payload = result
            if status == 200:
                responded += 1
                states[ep] = payload
            elif status == 404:
                responded += 1
                missing.append(ep)
        if responded < self.quorum:
            raise QuorumUnavailableError(
                f"only {responded} of {len(self.endpoints)} voters reachable"
            )
        return states, missing

    @staticmethod
    def _session_rank(sess: dict[str, Any], epoch_override: int | None = None) -> tuple[int, int, int]:
        """Monotonic rank for session status metadata: (cancelled, status_version, epoch)."""
        is_cancelled = 1 if sess.get("status") == "cancelled" else 0
        ver = int(sess.get("status_version", 0))
        ep = int(epoch_override if epoch_override is not None else sess.get("epoch", 0))
        return (is_cancelled, ver, ep)

    def acquire_or_fence(
        self, session_id: str, new_owner_id: str
    ) -> tuple[dict[str, Any], int, list[dict[str, Any]], list[dict[str, Any]]]:
        """Take ownership of a session by fencing a quorum to ``max_epoch + 1``.

        Only voters that already hold the session in the initial read may count
        toward the fence and reconciliation quorum (preventing an empty/wiped
        404 voter from shrinking a quorum and losing acknowledged entries). Any
        404 voter is bootstrapped and synced only *after* an existing majority
        has been fenced, reconciled, and synced.
        """
        states, missing = self._read_states(session_id)
        if not states:
            raise SessionNotFoundError(f"session {session_id} unknown to quorum")
        if len(states) < self.quorum:
            raise QuorumUnavailableError(
                f"only {len(states)} of {len(self.endpoints)} voters hold session {session_id}"
            )
        # Fail fast on genuine same-epoch corruption before bumping voter epochs.
        _verified_longest(p["tokens"] for p in states.values())

        existing_eps = list(states.keys())
        next_epoch = max(p["session"]["epoch"] for p in states.values()) + 1
        max_attempts = 5
        last_stale_hint: int | None = None

        for _attempt in range(max_attempts):
            fenced: dict[str, dict[str, Any]] = {}
            highest_stale: int | None = None
            for ep in existing_eps:
                result = self._call(
                    ep,
                    "POST",
                    "/sessions/fence",
                    {
                        "session_id": session_id,
                        "new_owner_id": new_owner_id,
                        "proposed_epoch": next_epoch,
                    },
                )
                if result is None:
                    continue
                status, payload = result
                if status == 200:
                    fenced[ep] = payload
                elif status == 409 and payload.get("error") == "stale_epoch":
                    hint = payload.get("current_epoch")
                    if hint is not None:
                        highest_stale = max(highest_stale or 0, int(hint))
                    else:
                        highest_stale = max(highest_stale or 0, next_epoch)

            if len(fenced) < self.quorum:
                if highest_stale is not None:
                    last_stale_hint = highest_stale
                    next_epoch = max(next_epoch + 1, highest_stale + 1)
                    continue
                raise QuorumUnavailableError(
                    f"fence accepted by {len(fenced)} of {len(self.endpoints)} voters"
                )
            if highest_stale is not None and highest_stale > next_epoch:
                last_stale_hint = highest_stale
                next_epoch = highest_stale + 1
                continue

            committed = _verified_longest(
                p["committed_tokens"] for p in fenced.values()
            )
            best_status_payload = max(
                fenced.values(),
                key=lambda p: self._session_rank(p["session"], p.get("previous_epoch")),
            )
            session_state = dict(best_status_payload["session"])
            session_state["epoch"] = next_epoch
            session_state["synced_epoch"] = next_epoch
            session_state["owner_id"] = new_owner_id

            # Paxos/VR re-proposal: atomically sync and re-stamp every adopted entry
            # and reconciled session status to next_epoch across a quorum of existing
            # voters before exposing the log or bootstrapping any 404 voter.
            sync_tokens = [
                {
                    "pos": tok["pos"],
                    "token_id": tok["token_id"],
                    "token_text": tok["token_text"],
                }
                for tok in committed
            ]
            sync_body = {
                "session_id": session_id,
                "epoch": next_epoch,
                "owner_id": new_owner_id,
                "tokens": sync_tokens,
                "status": session_state["status"],
                "status_version": session_state.get("status_version", 0),
                "snapshot_meta": session_state.get("snapshot_meta", {}),
            }
            synced = 0
            sync_stale: int | None = None
            for ep in fenced:
                res = self._call(ep, "POST", "/sessions/sync", sync_body)
                if res is None:
                    continue
                st, pl = res
                if st == 200:
                    synced += 1
                elif st == 409 and pl.get("error") == "stale_epoch":
                    voter_epoch = pl.get("current_epoch")
                    if voter_epoch is None or voter_epoch > next_epoch:
                        sync_stale = max(sync_stale or 0, int(voter_epoch or next_epoch))
            if synced >= self.quorum:
                # Re-sync any 404 voter ONLY after an existing majority is fenced and synced.
                if missing:
                    create_body: dict[str, Any] = {
                        "session_id": session_id,
                        "owner_id": new_owner_id,
                        "network_id": session_state["network_id"],
                        "model_id": session_state["model_id"],
                        "revision": session_state["revision"],
                        "prompt": session_state["prompt"],
                        "max_tokens": session_state["max_tokens"],
                        "disconnect_policy": session_state["disconnect_policy"],
                        "bootstrap_epoch": next_epoch,
                    }
                    if session_state.get("tool_at_pos") is not None:
                        create_body["tool_at_pos"] = session_state["tool_at_pos"]
                    if session_state.get("client_sub") is not None:
                        create_body["client_sub"] = session_state["client_sub"]
                    for ep in missing:
                        c_res = self._call(ep, "POST", "/sessions/create", create_body)
                        if c_res is not None and c_res[0] == 200:
                            self._call(ep, "POST", "/sessions/sync", sync_body)
                restamped = [{**tok, "epoch": next_epoch} for tok in committed]
                certs = [payload["closure_cert"] for payload in fenced.values()]
                return session_state, next_epoch, restamped, certs
            if sync_stale is not None:
                last_stale_hint = sync_stale
                next_epoch = max(next_epoch + 1, sync_stale + 1)
                continue
            raise QuorumUnavailableError(
                f"sync accepted by {synced} of {len(self.endpoints)} voters"
            )

        raise StaleEpochError(
            "a concurrent owner fenced this session first",
            current_epoch=last_stale_hint,
        )

    def set_status(
        self,
        session_id: str,
        epoch: int,
        status: str,
        snapshot_meta: dict[str, Any] | None = None,
    ) -> int:
        """Set the session status on all voters. Returns the acknowledgement count.

        Raises:
            StaleEpochError: If fewer than a quorum acknowledged and a voter reports a newer epoch.
            QuorumUnavailableError: If fewer than a quorum acknowledged.
        """
        body: dict[str, Any] = {
            "session_id": session_id,
            "epoch": epoch,
            "status": status,
        }
        if snapshot_meta is not None:
            body["snapshot_meta"] = snapshot_meta
        ok = 0
        stale_seen = False
        stale_epoch_hint: int | None = None
        for ep in self.endpoints:
            result = self._call(ep, "POST", "/sessions/status", body)
            if result is None:
                continue
            code, payload = result
            if code == 200:
                ok += 1
            elif code == 409 and payload.get("error") == "stale_epoch":
                voter_epoch = payload.get("current_epoch")
                if voter_epoch is None or voter_epoch > epoch:
                    stale_seen = True
                    if voter_epoch is not None:
                        stale_epoch_hint = max(stale_epoch_hint or 0, int(voter_epoch))
        if ok >= self.quorum:
            return ok
        if stale_seen:
            raise StaleEpochError(
                f"epoch {epoch} is stale for session {session_id}",
                current_epoch=stale_epoch_hint,
            )
        raise QuorumUnavailableError(
            f"status acknowledged by {ok} of {len(self.endpoints)} voters"
        )

    def get_session(self, session_id: str) -> dict[str, Any]:
        """Return the highest-rank reconciled state from a quorum.

        Returns:
            ``{"session", "tokens", "closures", "last_committed_pos"}``.

        Raises:
            SessionNotFoundError: If no reachable voter holds the session.
            QuorumUnavailableError: If fewer than a quorum responded.
            JournalCorruptError: If voters disagree on committed tokens.
        """
        states, _missing = self._read_states(session_id)
        if not states:
            raise SessionNotFoundError(f"session {session_id} unknown to quorum")
        best = max(states.values(), key=lambda p: self._session_rank(p["session"]))
        tokens = _verified_longest(p["tokens"] for p in states.values())
        closures: dict[int, dict[str, Any]] = {}
        for payload in states.values():
            for closure in payload.get("closures", []):
                closures.setdefault(closure["epoch"], closure)
        return {
            "session": best["session"],
            "tokens": tokens,
            "closures": [closures[e] for e in sorted(closures)],
            "last_committed_pos": len(tokens) - 1,
        }


def main(argv: list[str] | None = None) -> int:
    """Run one journal voter process until SIGTERM or SIGINT."""
    parser = argparse.ArgumentParser(prog="swarm_inference.journal")
    parser.add_argument("--db", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--voter-id", required=True)
    parser.add_argument("--network-id")
    parser.add_argument("--secret-hex")
    args = parser.parse_args(argv)

    authority = None
    if args.secret_hex:
        if not args.network_id:
            parser.error("--network-id is required with --secret-hex")
        authority = NetworkAuthority(args.network_id, bytes.fromhex(args.secret_hex))

    server = JournalVoterServer(
        args.db, endpoint=args.endpoint, voter_id=args.voter_id, authority=authority
    )
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    server.start()
    print(json.dumps({"ready": True, "voter_id": args.voter_id,
                      "endpoint": server.endpoint}), flush=True)
    stop.wait()
    server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
