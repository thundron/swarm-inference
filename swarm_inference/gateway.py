"""Stateless / recoverable front-door gateway.

The gateway holds no authoritative state. Session truth lives in the
journal voters (``journal.py``, quorum = N // 2 + 1); tool side effects live in
``IdempotentToolSink`` (``sink.py``). The gateway authenticates to voters and
providers with its own ``gateway``-scoped token, and can serve ``https://``
mutual TLS when given an ``ssl_context``.
In-process handles (live generation, lease, cancel/pause flags) are caches
that can be rebuilt by any other gateway from the journal.

Client endpoints:

* ``GET  /v1/health``
* ``GET  /v1/models``                       (client token)
* ``POST /v1/sessions``                     (client token; streams NDJSON)
* ``POST /v1/sessions/<id>/resume``         (client token; streams NDJSON)
* ``POST /v1/sessions/<id>/control``        (client token; cancel | pause)
* ``POST /v1/admin/revoke``                 (gateway token)

Disconnect policies applied when the client socket dies mid-stream:

* ``continue``: keep committing tokens; a resumed client receives the rest.
* ``cancel``: mark the session cancelled and stop calling workers.
* ``pause``: mark the session paused and stop calling workers until resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .auth import ROLE_CLIENT, ROLE_GATEWAY, NetworkAuthority, TokenError
from .budget import ReplayBudgetAdmission
from .journal import (
    DISCONNECT_POLICIES,
    JournalConflictError,
    JournalError,
    QuorumUnavailableError,
    ReplicatedEpochJournal,
    SessionNotFoundError,
    StaleEpochError,
)
from .lease import SlotLease
from .sink import IdempotentToolSink
from .transport import Request, Responder, ThreadedEndpointServer, TransportError, request_json

__all__ = ["SwarmGateway", "main"]

_TOOL_PREFIX = "<tool:"
_PROBE_TIMEOUT_S = 1.0
_STEP_TIMEOUT_S = 2.0


class _Refusal(Exception):
    """Internal: a request is refused before streaming starts."""

    def __init__(self, status: int, payload: dict[str, Any]) -> None:
        super().__init__(payload.get("error", "refused"))
        self.status = status
        self.payload = payload


@dataclass
class _Live:
    """In-memory handle for a session generating on this gateway."""

    session_id: str
    model: str
    prompt: str
    max_tokens: int
    tool_at_pos: int | None
    policy: str
    revision: str
    epoch: int
    last_pos: int
    lease: SlotLease
    lease_epoch: int
    worker: str | None = None
    dead: set[str] = field(default_factory=set)
    generated_token_ids: list[int] = field(default_factory=list)
    cancel: threading.Event = field(default_factory=threading.Event)
    pause: threading.Event = field(default_factory=threading.Event)


class SwarmGateway:
    """A gateway process front-ending a set of providers and journal voters.

    Args:
        endpoint: Client-facing ``http://`` or ``unix://`` endpoint.
        gateway_id: Identifier used as the journal owner id.
        authority: The network authority (shared secret with the swarm).
        voter_endpoints: Journal voter endpoints (quorum over these).
        provider_endpoints: Candidate worker endpoints. Workers are chosen by
            probing ``/health`` and ``/v1/models``, never from test state.
        sink_db: SQLite path of the shared ``IdempotentToolSink``.
        revocation_file: Optional JSON-lines file shared by all gateways. Each
            line ``{"jti": ...}`` revokes a token. Gateways re-read it when it
            changes, so revocations sync live across processes.
        admission: Optional ``ReplayBudgetAdmission`` for session admission.
        request_timeout: Per-connection socket timeout in seconds.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        gateway_id: str,
        authority: NetworkAuthority,
        voter_endpoints: list[str],
        provider_endpoints: list[str],
        sink_db: str,
        revocation_file: str | None = None,
        admission: ReplayBudgetAdmission | None = None,
        request_timeout: float = 5.0,
        step_timeout_s: float = _STEP_TIMEOUT_S,
        probe_timeout_s: float = _PROBE_TIMEOUT_S,
        voter_timeout_s: float = 2.0,
        ssl_context: Any = None,
    ) -> None:
        if not gateway_id:
            raise ValueError("gateway_id must be non-empty")
        self.gateway_id = gateway_id
        self.authority = authority
        self._providers = list(provider_endpoints)
        self._step_timeout_s = float(step_timeout_s)
        self._probe_timeout_s = float(probe_timeout_s)
        self._voter_timeout_s = float(voter_timeout_s)
        self._gw_token = authority.issue_token(
            subject=gateway_id, role=ROLE_GATEWAY, ttl_s=24 * 3600.0
        )
        self._journal = ReplicatedEpochJournal(
            voter_endpoints, token=self._gw_token, timeout=self._voter_timeout_s
        )
        self._sink = IdempotentToolSink(sink_db)
        self._admission = admission or ReplayBudgetAdmission(
            policy="budgeted", gap_budget_s=5.0, max_slots=8
        )
        self._revocation_file = revocation_file
        self._rev_key: tuple[int, int] | None = None
        self._rev_lock = threading.Lock()
        self._live: dict[str, _Live] = {}
        self._live_lock = threading.Lock()
        self._last_pos: dict[str, int] = {}
        self._server = ThreadedEndpointServer(
            endpoint,
            self._route,
            request_timeout=request_timeout,
            ssl_context=ssl_context,
        )

    @property
    def endpoint(self) -> str:
        """Client-facing endpoint string."""
        return self._server.endpoint

    def start(self) -> None:
        """Start serving in the background."""
        self._server.start()

    def stop(self) -> None:
        """Stop serving and close the tool-sink database."""
        self._server.stop()
        self._sink.close()

    # ----- auth and revocation --------------------------------------------

    def _sync_revocations(self) -> None:
        """Apply revocations from the shared file when it changes."""
        path = self._revocation_file
        if not path:
            return
        try:
            st = os.stat(path)
        except OSError:
            return
        key = (st.st_size, st.st_mtime_ns)
        with self._rev_lock:
            if key == self._rev_key:
                return
            try:
                with open(path, encoding="utf-8") as handle:
                    lines = handle.readlines()
            except OSError:
                return
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    jti = json.loads(line)["jti"]
                    self.authority.revoke(jti)
                except (ValueError, KeyError, TypeError):
                    continue
            self._rev_key = key

    def _client_claims(self, req: Request, model: str | None) -> dict[str, Any]:
        """Verify a client token, optionally scoped to ``model``.

        Raises:
            _Refusal: 401 for an invalid token, 403 for a model outside scope.
        """
        self._sync_revocations()
        try:
            return self.authority.verify_token(
                req.token or "", required_role=ROLE_CLIENT, model=model
            )
        except TokenError as exc:
            if "does not authorize" in str(exc):
                raise _Refusal(403, {"error": "model_not_authorized", "model": model}) from None
            raise _Refusal(401, {"error": "unauthorized"}) from None

    # ----- worker selection -----------------------------------------------

    def _select_worker(
        self, model: str, exclude: set[str] | frozenset[str] = frozenset()
    ) -> tuple[str, str] | None:
        """Probe providers and return ``(endpoint, revision)`` of a healthy one."""
        for ep in self._providers:
            if ep in exclude:
                continue
            try:
                status, health = request_json(
                    ep, "GET", "/health", token=self._gw_token, timeout=self._probe_timeout_s
                )
                if status != 200 or not health.get("ok"):
                    continue
                status, models = request_json(
                    ep, "GET", "/v1/models", token=self._gw_token, timeout=self._probe_timeout_s
                )
            except TransportError:
                continue
            if status != 200:
                continue
            for entry in models.get("models", []):
                if entry.get("model") == model:
                    return ep, str(entry.get("revision", ""))
        return None

    def _next_token(self, sess: _Live, pos: int) -> dict[str, Any] | None:
        """Obtain the token at ``pos`` from a healthy worker, failing over as needed."""
        for _ in range(len(self._providers) + 1):
            if sess.worker is None:
                selected = self._select_worker(sess.model, frozenset(sess.dead))
                if selected is None:
                    return None
                sess.worker = selected[0]
            body = {
                "model": sess.model,
                "prompt": sess.prompt,
                "pos": pos,
                "tool_at_pos": sess.tool_at_pos,
                "generated_token_ids": list(sess.generated_token_ids),
            }
            try:
                status, payload = request_json(
                    sess.worker, "POST", "/v1/step", body,
                    token=self._gw_token, timeout=self._step_timeout_s,
                )
            except TransportError:
                status, payload = 0, {}
            if status == 200 and payload.get("pos") == pos:
                return payload
            sess.dead.add(sess.worker)
            sess.worker = None
        return None

    def _tool(self, sess: _Live, pos: int) -> None:
        """Execute the deterministic tool effect for ``pos`` exactly once."""
        self._sink.execute_once(
            session_id=sess.session_id,
            call_id=f"tool-{pos}",
            tool_name="echo",
            args={"pos": pos},
            epoch=sess.epoch,
            executor=lambda name, args: {"echo_pos": args["pos"], "tool": name},
        )

    # ----- generation -------------------------------------------------------

    def _generate(
        self,
        sess: _Live,
        emit: Callable[[dict[str, Any]], None],
        alive: list[bool],
    ) -> str:
        """Generate and commit tokens from ``sess.last_pos + 1`` onward.

        Returns the terminal reason: ``completed``, ``cancelled``, ``paused``,
        ``fenced``, ``quorum_unavailable`` or ``no_eligible_worker``.
        """
        reason = "completed"
        pos = sess.last_pos + 1
        while pos < sess.max_tokens:
            if sess.cancel.is_set():
                reason = "cancelled"
                break
            if sess.pause.is_set():
                reason = "paused"
                break
            if not alive[0] and sess.policy in ("cancel", "pause"):
                reason = "cancelled" if sess.policy == "cancel" else "paused"
                break
            token = self._next_token(sess, pos)
            if token is None:
                return "no_eligible_worker"
            try:
                self._journal.commit_token(
                    sess.session_id, sess.epoch, pos,
                    int(token["token_id"]), str(token["token_text"]),
                )
            except StaleEpochError:
                return "fenced"
            except QuorumUnavailableError:
                return "quorum_unavailable"
            if str(token["token_text"]).startswith(_TOOL_PREFIX):
                self._tool(sess, pos)
            sess.last_pos = pos
            sess.generated_token_ids.append(int(token["token_id"]))
            self._last_pos[sess.session_id] = pos
            emit({
                "event": "token",
                "pos": pos,
                "token_id": int(token["token_id"]),
                "token_text": str(token["token_text"]),
                "epoch": sess.epoch,
            })
            pos += 1
        if reason in ("cancelled", "paused", "completed"):
            try:
                self._journal.set_status(sess.session_id, sess.epoch, reason)
            except JournalError:
                pass
        return reason

    def _register(self, sess: _Live) -> None:
        """Track a live session on this gateway."""
        with self._live_lock:
            self._live[sess.session_id] = sess

    def _unregister(self, sess: _Live) -> None:
        """Remove a live session and release its slot lease."""
        with self._live_lock:
            if self._live.get(sess.session_id) is sess:
                self._live.pop(sess.session_id, None)
        try:
            sess.lease.release(sess.lease_epoch)
        except ValueError:
            pass

    def _serve(
        self,
        resp: Responder,
        sess: _Live,
        header: dict[str, Any],
        replay: list[dict[str, Any]] | None = None,
        last_acked: int = -1,
    ) -> None:
        """Stream a generation to the client, applying the disconnect policy."""
        self._register(sess)
        alive = [True]

        def emit(event: dict[str, Any]) -> None:
            if not alive[0]:
                return
            try:
                resp.send_event(event)
            except OSError:
                alive[0] = False

        try:
            resp.begin_stream(200)
            emit(header)
            for tok in replay or []:
                if tok["pos"] > last_acked:
                    emit({
                        "event": "token",
                        "pos": tok["pos"],
                        "token_id": tok["token_id"],
                        "token_text": tok["token_text"],
                        "epoch": tok["epoch"],
                        "replayed": True,
                    })
            reason = self._generate(sess, emit, alive)
            emit({"event": "done", "reason": reason, "last_pos": sess.last_pos,
                  "session_id": sess.session_id, "epoch": sess.epoch})
        except OSError:
            pass
        finally:
            self._unregister(sess)

    # ----- routing ----------------------------------------------------------

    def _route(self, req: Request, resp: Responder) -> None:
        """Dispatch one request and always produce exactly one response."""
        try:
            path = req.path
            if req.method == "GET" and path == "/v1/health":
                resp.send_json(200, {"ok": True, "gateway_id": self.gateway_id})
            elif req.method == "GET" and path == "/v1/models":
                self._models(req, resp)
            elif req.method == "POST" and path == "/v1/sessions":
                self._create(req, resp)
            elif req.method == "POST" and path == "/v1/admin/revoke":
                self._revoke(req, resp)
            elif req.method == "POST" and path.startswith("/v1/sessions/"):
                parts = path[len("/v1/sessions/"):].split("/")
                if len(parts) == 2 and parts[1] == "resume":
                    self._resume(req, resp, parts[0])
                elif len(parts) == 2 and parts[1] == "control":
                    self._control(req, resp, parts[0])
                else:
                    resp.send_json(404, {"error": "not_found"})
            else:
                resp.send_json(404, {"error": "not_found"})
        except _Refusal as refusal:
            resp.send_json(refusal.status, refusal.payload)
        except ValueError as exc:
            resp.send_json(400, {"error": "bad_request", "detail": str(exc)})

    def _models(self, req: Request, resp: Responder) -> None:
        claims = self._client_claims(req, None)
        allowed = claims.get("models", ["*"])
        found: dict[str, str] = {}
        for ep in self._providers:
            try:
                status, payload = request_json(
                    ep, "GET", "/v1/models", token=self._gw_token, timeout=self._probe_timeout_s
                )
            except TransportError:
                continue
            if status != 200:
                continue
            for entry in payload.get("models", []):
                alias = entry.get("model")
                if alias and ("*" in allowed or alias in allowed):
                    found.setdefault(alias, str(entry.get("revision", "")))
        resp.send_json(200, {
            "models": [{"model": m, "revision": r} for m, r in sorted(found.items())]
        })

    @staticmethod
    def _body(req: Request) -> dict[str, Any]:
        return req.body or {}

    @staticmethod
    def _opt_int(body: dict[str, Any], name: str, default: int | None) -> int | None:
        value = body.get(name, default)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
        return value

    def _create(self, req: Request, resp: Responder) -> None:
        body = self._body(req)
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty string")
        claims = self._client_claims(req, model)
        client_sub = claims.get("sub") if isinstance(claims.get("sub"), str) else None
        prompt = body.get("prompt", "")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        max_tokens = self._opt_int(body, "max_tokens", 16)
        if max_tokens is None or not 1 <= max_tokens <= 256:
            raise ValueError("max_tokens must be in 1..256")
        policy = body.get("disconnect_policy", "continue")
        if policy not in DISCONNECT_POLICIES:
            raise ValueError("unknown disconnect_policy")
        protected = bool(body.get("protected", True))
        tool_at = self._opt_int(body, "tool_at_pos", None)

        with self._live_lock:
            active = len(self._live)
        admitted, reason = self._admission.admit(
            active_sessions=active,
            replay_backlog_s=0.0,
            estimated_restore_s=0.0,
            estimated_decode_s=0.05,
            protected=protected,
        )
        if not admitted:
            raise _Refusal(503, {"error": reason})

        selected = self._select_worker(model)
        if selected is None:
            raise _Refusal(503, {"error": "no_eligible_worker", "last_committed_pos": -1})
        _, revision = selected

        session_id = secrets.token_hex(16)
        try:
            self._journal.create_session(
                session_id,
                self.gateway_id,
                network_id=self.authority.network_id,
                model_id=model,
                revision=revision,
                prompt=prompt,
                max_tokens=max_tokens,
                disconnect_policy=policy,
                tool_at_pos=tool_at,
                client_sub=client_sub,
            )
        except QuorumUnavailableError:
            raise _Refusal(503, {"error": "quorum_unavailable", "last_committed_pos": -1}) from None
        except JournalConflictError:
            raise _Refusal(409, {"error": "session_conflict"}) from None

        lease = SlotLease()
        lease_epoch = lease.reserve(ttl=3600.0)
        lease.claim(lease_epoch)
        sess = _Live(
            session_id=session_id, model=model, prompt=prompt, max_tokens=max_tokens,
            tool_at_pos=tool_at, policy=policy, revision=revision, epoch=1,
            last_pos=-1, lease=lease, lease_epoch=lease_epoch,
        )
        self._serve(resp, sess, {
            "event": "started", "session_id": session_id, "epoch": 1,
            "model": model, "revision": revision, "disconnect_policy": policy,
        })

    def _resume(self, req: Request, resp: Responder, session_id: str) -> None:
        # Authenticate client before touching voters (prevents 404/401 oracle and voter RPC DoS).
        pre_claims = self._client_claims(req, None)
        body = self._body(req)
        last_acked = body.get("last_acked_pos", -1)
        if isinstance(last_acked, bool) or not isinstance(last_acked, int) or last_acked < -1:
            raise ValueError("last_acked_pos must be an integer >= -1")
        try:
            state = self._journal.get_session(session_id)
        except SessionNotFoundError:
            raise _Refusal(404, {"error": "not_found"}) from None
        except QuorumUnavailableError:
            raise _Refusal(503, {"error": "quorum_unavailable",
                                 "last_committed_pos": self._last_pos.get(session_id)}) from None
        session = state["session"]
        model = session["model_id"]
        self._client_claims(req, model)
        owner_sub = session.get("client_sub")
        if owner_sub is not None and pre_claims.get("sub") != owner_sub:
            raise _Refusal(403, {"error": "session_not_owned"})
        if session["status"] == "cancelled":
            raise _Refusal(409, {"error": "session_cancelled"})
        with self._live_lock:
            if session_id in self._live:
                raise _Refusal(409, {"error": "session_active"})

        try:
            fenced_session, epoch, tokens, _certs = self._journal.acquire_or_fence(
                session_id, self.gateway_id
            )
        except QuorumUnavailableError:
            raise _Refusal(503, {"error": "quorum_unavailable",
                                 "last_committed_pos": self._last_pos.get(session_id)}) from None
        except StaleEpochError:
            raise _Refusal(409, {"error": "stale_epoch"}) from None

        if fenced_session.get("status") == "cancelled":
            raise _Refusal(409, {"error": "session_cancelled"})

        last_committed = len(tokens) - 1
        self._last_pos[session_id] = last_committed
        selected = self._select_worker(model)
        if selected is None:
            raise _Refusal(503, {"error": "no_eligible_worker",
                                 "last_committed_pos": last_committed})
        worker, revision = selected

        lease = SlotLease()
        lease_epoch = lease.reserve(ttl=3600.0)
        lease.claim(lease_epoch)
        tool_at = fenced_session.get("tool_at_pos")
        if tool_at is None:
            tool_at = self._tool_pos_from(tokens)
        sess = _Live(
            session_id=session_id, model=model, prompt=session["prompt"],
            max_tokens=session["max_tokens"],
            tool_at_pos=tool_at,
            policy=session["disconnect_policy"], revision=revision, epoch=epoch,
            last_pos=last_committed, lease=lease, lease_epoch=lease_epoch,
            worker=worker,
            generated_token_ids=[int(t["token_id"]) for t in tokens],
        )
        for tok in tokens:
            if str(tok["token_text"]).startswith(_TOOL_PREFIX):
                self._tool(sess, tok["pos"])
        self._serve(
            resp,
            sess,
            {"event": "resumed", "session_id": session_id, "epoch": epoch,
             "last_committed_pos": last_committed, "kv": "replay"},
            replay=tokens,
            last_acked=last_acked,
        )

    @staticmethod
    def _tool_pos_from(tokens: list[dict[str, Any]]) -> int | None:
        """Recover the tool position from committed tool markers, if any."""
        for tok in tokens:
            if str(tok["token_text"]).startswith(_TOOL_PREFIX):
                return int(tok["pos"])
        return None

    def _control(self, req: Request, resp: Responder, session_id: str) -> None:
        pre_claims = self._client_claims(req, None)
        body = self._body(req)
        action = body.get("action")
        if action not in ("cancel", "pause"):
            raise ValueError("action must be 'cancel' or 'pause'")
        with self._live_lock:
            live = self._live.get(session_id)
        if live is not None:
            self._client_claims(req, live.model)
            if action == "cancel":
                live.cancel.set()
            else:
                live.pause.set()
            resp.send_json(200, {"ok": True, "action": action, "live": True})
            return
        try:
            state = self._journal.get_session(session_id)
        except SessionNotFoundError:
            raise _Refusal(404, {"error": "not_found"}) from None
        except QuorumUnavailableError:
            raise _Refusal(503, {"error": "quorum_unavailable"}) from None
        session = state["session"]
        self._client_claims(req, session["model_id"])
        owner_sub = session.get("client_sub")
        if owner_sub is not None and pre_claims.get("sub") != owner_sub:
            raise _Refusal(403, {"error": "session_not_owned"})
        status = "cancelled" if action == "cancel" else "paused"
        # Fence the session to a new epoch before persisting status so a live
        # owner on another gateway cannot keep committing or overwrite status.
        try:
            _fenced_sess, epoch, _toks, _certs = self._journal.acquire_or_fence(
                session_id, self.gateway_id
            )
            self._journal.set_status(session_id, epoch, status)
        except StaleEpochError:
            raise _Refusal(409, {"error": "stale_epoch"}) from None
        except QuorumUnavailableError:
            raise _Refusal(503, {"error": "quorum_unavailable"}) from None
        resp.send_json(200, {"ok": True, "action": action, "live": False, "epoch": epoch})

    def _revoke(self, req: Request, resp: Responder) -> None:
        self._sync_revocations()
        try:
            self.authority.verify_token(req.token or "", required_role=ROLE_GATEWAY)
        except TokenError:
            raise _Refusal(401, {"error": "unauthorized"}) from None
        body = self._body(req)
        target = body.get("token") or body.get("jti")
        if not isinstance(target, str) or not target:
            raise ValueError("token or jti required")
        try:
            jti = self.authority.revoke(target)
        except (TokenError, ValueError) as exc:
            raise ValueError(str(exc)) from None
        if self._revocation_file:
            with open(self._revocation_file, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"jti": jti}) + "\n")
                handle.flush()
        resp.send_json(200, {"ok": True, "jti": jti})


def main(argv: list[str] | None = None) -> int:
    """Run one gateway process until SIGTERM or SIGINT."""
    parser = argparse.ArgumentParser(prog="swarm_inference.gateway")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--gateway-id", required=True)
    parser.add_argument("--network-id", required=True)
    parser.add_argument("--secret-hex", required=True)
    parser.add_argument("--voter", action="append", default=[], required=True)
    parser.add_argument("--provider", action="append", default=[])
    parser.add_argument("--sink-db", required=True)
    parser.add_argument("--revocation-file")
    parser.add_argument("--probe-timeout-s", type=float, default=1.0,
                        help="timeout for /health and /v1/models probes of providers (default 1.0)")
    parser.add_argument("--step-timeout-s", type=float, default=2.0,
                        help="timeout for one session step to a provider (default 2.0)")
    parser.add_argument("--voter-timeout-s", type=float, default=2.0,
                        help="timeout for voter journal calls (default 2.0)")
    parser.add_argument("--request-timeout-s", type=float, default=5.0,
                        help="per-connection socket timeout for client requests (default 5.0)")
    args = parser.parse_args(argv)

    authority = NetworkAuthority(args.network_id, bytes.fromhex(args.secret_hex))
    gateway = SwarmGateway(
        args.endpoint,
        gateway_id=args.gateway_id,
        authority=authority,
        voter_endpoints=args.voter,
        provider_endpoints=args.provider,
        sink_db=args.sink_db,
        revocation_file=args.revocation_file,
        request_timeout=args.request_timeout_s,
        step_timeout_s=args.step_timeout_s,
        probe_timeout_s=args.probe_timeout_s,
        voter_timeout_s=args.voter_timeout_s,
    )
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    gateway.start()
    print(json.dumps({"ready": True, "gateway_id": args.gateway_id,
                      "endpoint": gateway.endpoint}), flush=True)
    stop.wait()
    gateway.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
