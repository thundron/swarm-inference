"""Zero-weight, zero-listener inference client.

The client holds no model weights, starts no workers, opens no listening
sockets and joins no discovery network. Its only local state is an optional
cursor file (atomic write, mode ``0600``) so a closed-and-recreated client can
resume a session.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .transport import TransportError, request_json, stream_ndjson

__all__ = ["InferenceClient", "SessionResult"]

_CURSOR_VERSION = 1


@dataclass
class SessionResult:
    """Outcome of one start or resume call.

    Attributes:
        session_id: Gateway-assigned session identifier.
        model: Model alias.
        tokens: Deduplicated tokens in position order.
        last_acked_pos: Highest position received and acknowledged locally.
        reason: Terminal reason from the gateway, or ``None`` if the stream was
            closed by the client before completion.
        epoch: Last epoch reported by the gateway.
        closed_early: True when the client closed the stream on purpose.
        duplicates_seen: Repeated deliveries ignored by position.
        replaced_acked: Acknowledged tokens whose content changed (must be 0).
        resume_time_ms: Milliseconds from request to first event on resume.
        events: Non-token control events received, in order.
    """

    session_id: str
    model: str
    tokens: list[dict[str, Any]] = field(default_factory=list)
    last_acked_pos: int = -1
    reason: str | None = None
    epoch: int | None = None
    closed_early: bool = False
    duplicates_seen: int = 0
    replaced_acked: int = 0
    resume_time_ms: float | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def text(self) -> list[str]:
        """Return token texts in position order."""
        return [t["token_text"] for t in self.tokens]

    def verify_contiguous(self) -> bool:
        """Return True when positions are exactly ``0..N-1`` in order."""
        return [t["pos"] for t in self.tokens] == list(range(len(self.tokens)))


class InferenceClient:
    """Client for a gateway or a local self-swarm provider.

    Args:
        endpoint: ``http://`` or ``unix://`` endpoint.
        token: Client bearer token (omit for local self-swarm).
        cursor_store_path: Optional cursor file for resumable sessions.
        timeout: Socket timeout in seconds for every request and stream.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        token: str | None = None,
        cursor_store_path: str | Path | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.endpoint = endpoint
        self._token = token
        self._timeout = float(timeout)
        self._cursor_path = Path(cursor_store_path) if cursor_store_path else None

    # ----- cursor store -----------------------------------------------------

    def _load_cursor(self) -> dict[str, Any] | None:
        """Return the stored cursor record, or None."""
        if self._cursor_path is None or not self._cursor_path.exists():
            return None
        try:
            record = json.loads(self._cursor_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return record if isinstance(record, dict) and record.get("version") == _CURSOR_VERSION else None

    def _save_cursor(self, result: SessionResult) -> None:
        """Atomically persist ``{session_id, model, last_acked_pos, transcript}``."""
        if self._cursor_path is None:
            return
        record = {
            "version": _CURSOR_VERSION,
            "session_id": result.session_id,
            "model": result.model,
            "last_acked_pos": result.last_acked_pos,
            "transcript": result.tokens,
        }
        directory = self._cursor_path.parent
        directory.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(directory), prefix=".cursor-")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self._cursor_path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    # ----- simple calls -----------------------------------------------------

    def health(self) -> dict[str, Any]:
        """Return the endpoint's health payload."""
        path = "/v1/health"
        status, payload = request_json(self.endpoint, "GET", path, token=self._token, timeout=self._timeout)
        if status != 200:
            status, payload = request_json(self.endpoint, "GET", "/health", token=self._token, timeout=self._timeout)
        return payload

    def list_models(self) -> list[dict[str, Any]]:
        """Return ``[{model, revision}]`` visible to this client."""
        status, payload = request_json(self.endpoint, "GET", "/v1/models", token=self._token, timeout=self._timeout)
        if status != 200:
            raise TransportError(f"list_models failed with {status}", status=status, payload=payload)
        models = payload.get("models", [])
        return models if isinstance(models, list) else []

    def infer_local(self, model: str, prompt: str, max_tokens: int = 16) -> list[dict[str, Any]]:
        """Stream tokens directly from a local self-swarm provider."""
        events = stream_ndjson(
            self.endpoint, "POST", "/v1/infer",
            {"model": model, "prompt": prompt, "max_tokens": max_tokens},
            token=self._token, timeout=self._timeout,
        )
        return [e for e in events if "token_id" in e]

    def control_session(self, session_id: str, action: str) -> dict[str, Any]:
        """Send ``cancel`` or ``pause`` to a session. Returns the gateway reply."""
        if action not in ("cancel", "pause"):
            raise ValueError("action must be 'cancel' or 'pause'")
        status, payload = request_json(
            self.endpoint, "POST", f"/v1/sessions/{session_id}/control",
            {"action": action}, token=self._token, timeout=self._timeout,
        )
        if status != 200:
            raise TransportError(f"control failed with {status}", status=status, payload=payload)
        return payload

    # ----- streaming sessions ----------------------------------------------

    def _consume(
        self,
        result: SessionResult,
        events: Any,
        *,
        stop_after_tokens: int | None,
        known: dict[int, dict[str, Any]],
        last_acked_before: int,
        started_at: float | None,
    ) -> None:
        """Fold NDJSON events into ``result`` with position-based deduplication."""
        by_pos: dict[int, dict[str, Any]] = {t["pos"]: t for t in result.tokens}
        for event in events:
            kind = event.get("event")
            if kind == "token":
                if result.resume_time_ms is None and started_at is not None:
                    result.resume_time_ms = (time.monotonic() - started_at) * 1000.0
                pos = int(event["pos"])
                token = {
                    "pos": pos,
                    "token_id": int(event["token_id"]),
                    "token_text": str(event["token_text"]),
                    "epoch": event.get("epoch"),
                }
                if pos in by_pos:
                    result.duplicates_seen += 1
                    if by_pos[pos]["token_id"] != token["token_id"] or by_pos[pos]["token_text"] != token["token_text"]:
                        result.replaced_acked += 1 if pos <= last_acked_before else 0
                    continue
                prior = known.get(pos)
                if prior is not None and pos <= last_acked_before and (
                    prior["token_id"] != token["token_id"] or prior["token_text"] != token["token_text"]
                ):
                    result.replaced_acked += 1
                by_pos[pos] = token
                result.tokens = [by_pos[p] for p in sorted(by_pos)]
                result.last_acked_pos = max(result.last_acked_pos, pos)
                if event.get("epoch") is not None:
                    result.epoch = int(event["epoch"])
                if stop_after_tokens is not None and len(by_pos) >= stop_after_tokens:
                    result.closed_early = True
                    self._save_cursor(result)
                    return
            elif kind == "done":
                result.reason = str(event.get("reason"))
                if event.get("epoch") is not None:
                    result.epoch = int(event["epoch"])
                result.events.append(event)
            else:
                if event.get("epoch") is not None:
                    result.epoch = int(event["epoch"])
                result.events.append(event)
            self._save_cursor(result)

    def start_session(
        self,
        model: str,
        prompt: str,
        *,
        max_tokens: int = 16,
        disconnect_policy: str = "continue",
        protected: bool = True,
        tool_at_pos: int | None = None,
        stop_after_tokens: int | None = None,
    ) -> SessionResult:
        """Start a gateway session and stream it.

        If ``stop_after_tokens`` is set, the client closes the stream after that
        many tokens, simulating a disconnect.
        """
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "disconnect_policy": disconnect_policy,
            "protected": protected,
        }
        if tool_at_pos is not None:
            body["tool_at_pos"] = tool_at_pos
        result = SessionResult(session_id="", model=model)
        events = stream_ndjson(
            self.endpoint, "POST", "/v1/sessions", body, token=self._token, timeout=self._timeout,
        )
        try:
            first = next(events, None)
            if first is None or first.get("event") != "started":
                raise TransportError("session did not start")
            result.session_id = str(first["session_id"])
            result.epoch = int(first.get("epoch", 1))
            result.events.append(first)
            self._save_cursor(result)
            self._consume(
                result, events,
                stop_after_tokens=stop_after_tokens,
                known={}, last_acked_before=-1, started_at=None,
            )
        finally:
            events.close()
        if stop_after_tokens is not None and not result.closed_early:
            result.closed_early = False
        return result

    def resume_session(
        self,
        session_id: str,
        *,
        endpoint: str | None = None,
        token: str | None = None,
        last_acked_pos: int | None = None,
    ) -> SessionResult:
        """Resume a session from ``last_acked_pos + 1``, optionally on another gateway.

        Deduplicates repeated deliveries by position and verifies that
        acknowledged tokens are never replaced.
        """
        if endpoint is not None:
            self.endpoint = endpoint
        if token is not None:
            self._token = token
        cursor = self._load_cursor() or {}
        known = {int(t["pos"]): t for t in cursor.get("transcript", []) if cursor.get("session_id") == session_id}
        if last_acked_pos is None:
            last_acked_pos = int(cursor.get("last_acked_pos", -1)) if cursor.get("session_id") == session_id else -1

        result = SessionResult(session_id=session_id, model=str(cursor.get("model", "")))
        result.last_acked_pos = last_acked_pos
        result.tokens = [known[p] for p in sorted(known) if p <= last_acked_pos]
        started_at = time.monotonic()
        events = stream_ndjson(
            self.endpoint, "POST", f"/v1/sessions/{session_id}/resume",
            {"last_acked_pos": last_acked_pos}, token=self._token, timeout=self._timeout,
        )
        try:
            first = next(events, None)
            if first is None:
                raise TransportError("resume produced no events")
            if first.get("event") != "resumed":
                raise TransportError(f"unexpected first resume event: {first.get('event')}")
            result.epoch = int(first.get("epoch", 0))
            result.model = result.model or str(first.get("model", ""))
            result.events.append(first)
            self._consume(
                result, events,
                stop_after_tokens=None,
                known=known, last_acked_before=last_acked_pos, started_at=started_at,
            )
        finally:
            events.close()
        if not result.verify_contiguous():
            raise TransportError("resumed transcript is not contiguous 0..N-1")
        return result
