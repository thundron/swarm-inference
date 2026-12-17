"""SQLite-backed idempotent sink for external deterministic effects.

Each ``(session_id, call_id)`` pair executes at most once. The executor runs
inside a ``BEGIN IMMEDIATE`` transaction, so the write lock is held while the
effect runs and while its result is committed. A concurrent or repeated
delivery blocks on that lock and then sees the committed row.

Because the write lock is held during execution, the executor must not call
back into the same sink. Doing so would deadlock.

Thread-safe within a process through an internal lock. Safe across OS
processes sharing the same database file through SQLite locking (WAL mode).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["IdempotentToolSink"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS effects (
    session_id TEXT NOT NULL,
    call_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    epoch INTEGER NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (session_id, call_id)
)
"""

_DEFAULT_BUSY_TIMEOUT_S = 30.0


def _dumps(value: Any) -> str:
    """Serialize to canonical JSON text."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _require_text(name: str, value: Any) -> None:
    """Raise ValueError unless ``value`` is a non-empty string."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


class IdempotentToolSink:
    """Exactly-once execution of tool effects keyed by ``(session_id, call_id)``.

    Args:
        db_path: SQLite database file. Created if missing.
        busy_timeout_s: Seconds to wait for a competing writer before failing.

    Raises:
        sqlite3.Error: If the database cannot be opened or initialized.
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        busy_timeout_s: float = _DEFAULT_BUSY_TIMEOUT_S,
    ) -> None:
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            str(db_path),
            timeout=busy_timeout_s,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute(_SCHEMA)

    def _connection(self) -> sqlite3.Connection:
        """Return the open connection.

        Raises:
            RuntimeError: If the sink has been closed.
        """
        if self._conn is None:
            raise RuntimeError("IdempotentToolSink is closed")
        return self._conn

    def _rollback_if_open(self, conn: sqlite3.Connection) -> None:
        """Roll back an open transaction, ignoring the case where none is open."""
        if conn.in_transaction:
            conn.execute("ROLLBACK")

    def execute_once(
        self,
        *,
        session_id: str,
        call_id: str,
        tool_name: str,
        args: dict[str, Any],
        epoch: int,
        executor: Callable[[str, dict[str, Any]], dict[str, Any]],
    ) -> tuple[dict[str, Any], bool]:
        """Run ``executor`` once for ``(session_id, call_id)`` and return its result.

        If the pair was already committed, the stored result is returned and
        ``executor`` is not called.

        Args:
            session_id: Session identifier.
            call_id: Call identifier, unique within the session.
            tool_name: Tool name passed to the executor.
            args: JSON-serializable arguments passed to the executor.
            epoch: Lease epoch recorded with the effect.
            executor: Callable ``(tool_name, args) -> dict`` that performs the
                effect. Its result must be JSON-serializable.

        Returns:
            ``(result, newly_executed)``. ``newly_executed`` is False when the
            result was replayed from the database.

        Raises:
            ValueError: If identifiers are empty or ``epoch`` is negative.
            TypeError: If ``args`` is not a dict or the executor returns a
                non-dict result.
            Exception: Any exception from ``executor`` is re-raised after the
                transaction is rolled back, so nothing is recorded.
        """
        _require_text("session_id", session_id)
        _require_text("call_id", call_id)
        _require_text("tool_name", tool_name)
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if not isinstance(args, dict):
            raise TypeError("args must be a dict")
        args_json = _dumps(args)

        with self._lock:
            conn = self._connection()
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT result_json FROM effects WHERE session_id = ? AND call_id = ?",
                    (session_id, call_id),
                ).fetchone()
                if row is not None:
                    conn.execute("COMMIT")
                    return json.loads(row[0]), False

                result = executor(tool_name, args)
                if not isinstance(result, dict):
                    raise TypeError("executor must return a dict")
                conn.execute(
                    "INSERT INTO effects "
                    "(session_id, call_id, tool_name, args_json, result_json, epoch, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        call_id,
                        tool_name,
                        args_json,
                        _dumps(result),
                        epoch,
                        time.time(),
                    ),
                )
                conn.execute("COMMIT")
            except BaseException:
                self._rollback_if_open(conn)
                raise
            return result, True

    def effect_count(self, session_id: str | None = None) -> int:
        """Count committed effects, optionally restricted to one session."""
        with self._lock:
            conn = self._connection()
            if session_id is None:
                row = conn.execute("SELECT COUNT(*) FROM effects").fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM effects WHERE session_id = ?", (session_id,)
                ).fetchone()
            return int(row[0])

    def list_effects(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """Return committed effects in commit order, optionally for one session.

        ``args`` and ``result`` are returned as decoded JSON values.
        """
        query = (
            "SELECT session_id, call_id, tool_name, args_json, result_json, "
            "epoch, created_at FROM effects"
        )
        params: tuple[Any, ...] = ()
        if session_id is not None:
            query += " WHERE session_id = ?"
            params = (session_id,)
        query += " ORDER BY created_at, rowid"
        with self._lock:
            rows = self._connection().execute(query, params).fetchall()
        return [
            {
                "session_id": row[0],
                "call_id": row[1],
                "tool_name": row[2],
                "args": json.loads(row[3]),
                "result": json.loads(row[4]),
                "epoch": row[5],
                "created_at": row[6],
            }
            for row in rows
        ]

    def close(self) -> None:
        """Close the database connection. Calling it more than once is safe."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> IdempotentToolSink:
        """Return self so the sink can be used as a context manager."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the sink on context exit."""
        self.close()
