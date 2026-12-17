"""Explicitly started provider node.

The engine is either the deterministic ``DeterministicMockEngine`` (default) or,
when ``--llama-server-url`` is given, a ``LlamaServerEngine`` (see
``swarm_inference.llama_engine``) backed by a loopback or private llama-server.
The server listens over plain HTTP on loopback / Unix sockets, or over
``https://`` with mutual TLS when an ``ssl_context`` is supplied.

Modes:

* ``local``: offline self-swarm. No authentication, ``egress_allowed`` is
  ``False``, and unknown models are refused with ``weights_unavailable``.
* ``private`` / ``federated``: requires a ``NetworkAuthority`` built from the
  network id and secret. ``/v1/infer`` and ``/v1/step`` require a
  ``ROLE_GATEWAY`` token; ``/v1/models`` accepts ``ROLE_CLIENT`` or
  ``ROLE_GATEWAY``. Tokens are scoped to a model allowlist.

The provider never exposes peer enumeration, and no endpoint lists other
providers.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import signal
import sys
import threading
import urllib.parse
from dataclasses import dataclass
from typing import Any

from .auth import ROLE_CLIENT, ROLE_GATEWAY, NetworkAuthority, TokenError
from .kv_wire import SnapshotEnvelope
from .transport import Request, Responder, ThreadedEndpointServer

__all__ = [
    "DeterministicMockEngine",
    "ProviderNode",
    "MODE_LOCAL",
    "MODE_PRIVATE",
    "MODE_FEDERATED",
    "TOOL_TOKEN_ID",
    "validate_llama_server_url",
    "main",
]

MODE_LOCAL = "local"
MODE_PRIVATE = "private"
MODE_FEDERATED = "federated"
VALID_MODES = frozenset({MODE_LOCAL, MODE_PRIVATE, MODE_FEDERATED})

TOOL_TOKEN_ID = 31999
_VOCAB = 31998
_TAILSCALE_NET = ipaddress.ip_network("100.64.0.0/10")


@dataclass(frozen=True)
class _Token:
    token_id: int
    token_text: str


class DeterministicMockEngine:
    """Maps ``(model_id, revision, prompt, pos)`` to a token, deterministically.

    Args:
        models: Mapping ``model_alias -> revision`` of loaded models.
    """

    def __init__(self, models: dict[str, str]) -> None:
        self._models = dict(models)

    def loaded(self, model_id: str) -> bool:
        """Return True if ``model_id`` is loaded."""
        return model_id in self._models

    def revision(self, model_id: str) -> str:
        """Return the loaded revision of ``model_id``."""
        return self._models[model_id]

    def token(
        self,
        model_id: str,
        prompt: str,
        pos: int,
        *,
        tool_at_pos: int | None = None,
    ) -> _Token:
        """Return the token at ``pos``. Emits a tool marker at ``tool_at_pos``.

        Raises:
            KeyError: If the model is not loaded.
        """
        revision = self._models[model_id]
        if tool_at_pos is not None and pos == tool_at_pos:
            return _Token(TOOL_TOKEN_ID, f"<tool:echo:{pos}>")
        digest = hashlib.sha256(
            f"{model_id}\x00{revision}\x00{prompt}\x00{pos}".encode("utf-8")
        ).digest()
        token_id = int.from_bytes(digest[:4], "big") % _VOCAB
        return _Token(token_id, f"w{token_id}")

    def kv_envelope(
        self, model_id: str, prompt: str, pos: int, epoch: int
    ) -> SnapshotEnvelope:
        """Return a metadata envelope with a deterministic digest for a KV prefix."""
        revision = self._models[model_id]
        digest = hashlib.sha256(
            f"kv\x00{model_id}\x00{revision}\x00{prompt}\x00{pos}".encode("utf-8")
        ).hexdigest()
        return SnapshotEnvelope(
            model_id=model_id,
            revision=revision,
            epoch=epoch,
            pos=pos,
            byte_length=pos * 8,
            sha256=digest,
        )


class _Refusal(Exception):
    """Internal: a request is refused with status and payload."""

    def __init__(self, status: int, payload: dict[str, Any]) -> None:
        super().__init__(payload.get("error", "refused"))
        self.status = status
        self.payload = payload


class ProviderNode:
    """A provider serving the deterministic engine over HTTP or UDS.

    Args:
        endpoint: ``http://127.0.0.1:<port>`` or ``unix:///path.sock``.
        provider_id: Stable identifier reported by ``/health``.
        mode: One of ``local``, ``private``, ``federated``.
        models: Mapping ``model_alias -> revision``.
        authority: Required for ``private`` and ``federated`` modes.
        step_delay_s: Artificial per-token delay in seconds.
        request_timeout: Per-connection socket timeout in seconds.

    Raises:
        ValueError: On invalid configuration.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        provider_id: str,
        mode: str,
        models: dict[str, str],
        authority: NetworkAuthority | None = None,
        step_delay_s: float = 0.0,
        request_timeout: float = 5.0,
        engine: Any = None,
        ssl_context: Any = None,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"unknown mode: {mode!r}")
        if not provider_id:
            raise ValueError("provider_id must be non-empty")
        if mode != MODE_LOCAL and authority is None:
            raise ValueError("private and federated modes require a NetworkAuthority")
        if mode == MODE_LOCAL and authority is not None:
            raise ValueError("local mode must not carry a NetworkAuthority")
        if step_delay_s < 0:
            raise ValueError("step_delay_s must be non-negative")
        self.provider_id = provider_id
        self.mode = mode
        self.egress_allowed = False
        self.engine = engine if engine is not None else DeterministicMockEngine(models)
        self._authority = authority
        self._step_delay_s = float(step_delay_s)
        self._lock = threading.Lock()
        self._prompt_token_cache: dict[tuple[str, str], list[int]] = {}
        self.active_generations = 0
        self.total_steps_executed = 0
        self._server = ThreadedEndpointServer(
            endpoint,
            self._route,
            request_timeout=request_timeout,
            ssl_context=ssl_context,
        )

    @property
    def endpoint(self) -> str:
        """Endpoint clients should use."""
        return self._server.endpoint

    def start(self) -> None:
        """Start serving in the background."""
        self._server.start()

    def stop(self) -> None:
        """Stop serving and close the listening socket."""
        self._server.stop()

    # ----- auth ------------------------------------------------------------

    def _check_auth(
        self, req: Request, roles: tuple[str, ...], model: str | None
    ) -> dict[str, Any] | None:
        """Verify the bearer token for one of ``roles``. Return claims or None in local mode.

        Raises:
            _Refusal: 401 for an invalid token, 403 for a model outside scope.
        """
        if self._authority is None:
            return None
        last_error: TokenError | None = None
        for role in roles:
            try:
                return self._authority.verify_token(
                    req.token or "", required_role=role, model=model
                )
            except TokenError as exc:
                last_error = exc
        if last_error is not None and "does not authorize model" in str(last_error):
            raise _Refusal(403, {"error": "model_not_authorized", "model": model})
        raise _Refusal(401, {"error": "unauthorized"})

    def _check_model(self, model: str | None) -> str:
        """Return the model alias or refuse it when it is not loaded."""
        if not isinstance(model, str) or not model:
            raise _Refusal(400, {"error": "bad_request", "detail": "model required"})
        if not self.engine.loaded(model):
            if self.mode == MODE_LOCAL:
                raise _Refusal(
                    404,
                    {"error": "weights_unavailable", "offline": True, "model": model},
                )
            raise _Refusal(404, {"error": "model_not_loaded", "model": model})
        return model

    # ----- routing ---------------------------------------------------------

    def _route(self, req: Request, resp: Responder) -> None:
        """Dispatch one request and always produce exactly one response."""
        try:
            if req.method == "GET" and req.path == "/health":
                with self._lock:
                    active = self.active_generations
                    steps = self.total_steps_executed
                resp.send_json(200, {
                    "ok": True,
                    "provider_id": self.provider_id,
                    "mode": self.mode,
                    "egress_allowed": self.egress_allowed,
                    "active_generations": active,
                    "total_steps_executed": steps,
                })
            elif req.method == "GET" and req.path == "/v1/models":
                claims = self._check_auth(req, (ROLE_CLIENT, ROLE_GATEWAY), None)
                allowed = claims.get("models", ["*"]) if claims else ["*"]
                models = [
                    {"model": alias, "revision": self.engine.revision(alias)}
                    for alias in sorted(self.engine._models)
                    if "*" in allowed or alias in allowed
                ]
                resp.send_json(200, {"models": models})
            elif req.method == "POST" and req.path == "/v1/step":
                body = req.body or {}
                raw_model = body.get("model")
                self._check_auth(
                    req,
                    (ROLE_GATEWAY,),
                    raw_model if isinstance(raw_model, str) and raw_model else None,
                )
                model = self._check_model(raw_model)
                self._handle_step(body, model, resp)
            elif req.method == "POST" and req.path == "/v1/infer":
                body = req.body or {}
                raw_model = body.get("model")
                self._check_auth(
                    req,
                    (ROLE_GATEWAY,),
                    raw_model if isinstance(raw_model, str) and raw_model else None,
                )
                model = self._check_model(raw_model)
                self._handle_infer(body, model, resp)
            else:
                resp.send_json(404, {"error": "not_found"})
        except _Refusal as refusal:
            resp.send_json(refusal.status, refusal.payload)

    @staticmethod
    def _parse_int(body: dict[str, Any], name: str, default: int | None) -> int | None:
        """Return an optional non-negative integer field."""
        value = body.get(name, default)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise _Refusal(400, {"error": "bad_request", "detail": f"{name} invalid"})
        return value

    def _compute_step(
        self,
        model: str,
        prompt: str,
        pos: int,
        *,
        tool_at: int | None = None,
        generated_token_ids: list[int] | None = None,
    ) -> Any:
        """Execute one step on either DeterministicMockEngine or LlamaServerEngine."""
        if hasattr(self.engine, "step"):
            prefix_ids: list[int] | None = None
            if hasattr(self.engine, "tokenize"):
                cache_key = (model, prompt)
                with self._lock:
                    base_ids = self._prompt_token_cache.get(cache_key)
                if base_ids is None:
                    base_ids = list(self.engine.tokenize(prompt))
                    with self._lock:
                        self._prompt_token_cache[cache_key] = base_ids
                extra = [
                    tid for tid in (generated_token_ids or [])
                    if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0 and tid != TOOL_TOKEN_ID
                ]
                prefix_ids = base_ids + extra
            return self.engine.step(
                model,
                prompt,
                pos,
                tool_at_pos=tool_at,
                prefix_token_ids=prefix_ids,
            )
        return self.engine.token(model, prompt, pos, tool_at_pos=tool_at)

    def _handle_step(self, body: dict[str, Any], model: str, resp: Responder) -> None:
        """Compute exactly one token at ``pos``."""
        pos = self._parse_int(body, "pos", None)
        if pos is None:
            raise _Refusal(400, {"error": "bad_request", "detail": "pos required"})
        prompt = body.get("prompt", "")
        if not isinstance(prompt, str):
            raise _Refusal(400, {"error": "bad_request", "detail": "prompt must be a string"})
        tool_at = self._parse_int(body, "tool_at_pos", None)
        gen_ids = body.get("generated_token_ids")
        if gen_ids is not None and not isinstance(gen_ids, list):
            raise _Refusal(400, {"error": "bad_request", "detail": "generated_token_ids must be a list"})
        if self._step_delay_s:
            threading.Event().wait(self._step_delay_s)
        token = self._compute_step(
            model, prompt, pos, tool_at=tool_at, generated_token_ids=gen_ids
        )
        with self._lock:
            self.total_steps_executed += 1
        resp.send_json(200, {
            "pos": pos,
            "token_id": token.token_id,
            "token_text": token.token_text,
            "provider_id": self.provider_id,
        })

    def _handle_infer(self, body: dict[str, Any], model: str, resp: Responder) -> None:
        """Stream NDJSON token events from ``start_pos`` to ``max_tokens``."""
        max_tokens = self._parse_int(body, "max_tokens", 16)
        start_pos = self._parse_int(body, "start_pos", 0)
        if max_tokens is None or max_tokens < 1:
            raise _Refusal(400, {"error": "bad_request", "detail": "max_tokens invalid"})
        prompt = body.get("prompt", "")
        if not isinstance(prompt, str):
            raise _Refusal(400, {"error": "bad_request", "detail": "prompt must be a string"})
        tool_at = self._parse_int(body, "tool_at_pos", None)
        resp.begin_stream(200)
        with self._lock:
            self.active_generations += 1
        generated: list[int] = []
        try:
            for pos in range(start_pos or 0, max_tokens):
                if self._step_delay_s:
                    threading.Event().wait(self._step_delay_s)
                token = self._compute_step(
                    model, prompt, pos, tool_at=tool_at, generated_token_ids=generated
                )
                generated.append(int(token.token_id))
                with self._lock:
                    self.total_steps_executed += 1
                resp.send_event({
                    "pos": pos,
                    "token_id": token.token_id,
                    "token_text": token.token_text,
                    "provider_id": self.provider_id,
                })
        finally:
            with self._lock:
                self.active_generations -= 1


def validate_llama_server_url(url: str) -> str:
    """Return a normalized ``http(s)://host:port`` URL for a local llama-server.

    Accepted hosts: ``localhost``, loopback, private (RFC 1918 / unique-local)
    and Tailscale (``100.64.0.0/10``) IP literals. Wildcards, hostnames other
    than ``localhost``, and public addresses are refused.

    Raises:
        ValueError: If the URL is not an acceptable llama-server endpoint.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("--llama-server-url must be a non-empty URL")
    text = url.strip()
    parts = urllib.parse.urlsplit(text)
    if parts.scheme not in ("http", "https"):
        raise ValueError(f"--llama-server-url must use http:// or https://, got {text!r}")
    if parts.username is not None or parts.password is not None:
        raise ValueError("--llama-server-url must not carry credentials")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ValueError("--llama-server-url must be scheme://host:port with no path")
    try:
        port = parts.port
    except ValueError:
        raise ValueError(f"--llama-server-url has an invalid port: {text!r}") from None
    host = parts.hostname or ""
    if port is None or not host:
        raise ValueError("--llama-server-url must include a host and an explicit port")
    if "%" in host:
        raise ValueError("--llama-server-url must not carry an IPv6 zone id")
    if host == "localhost":
        display = host
    else:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            raise ValueError(
                f"--llama-server-url host must be an IP literal or localhost, got {host!r}"
            ) from None
        checked = getattr(address, "ipv4_mapped", None) or address
        if checked.is_unspecified:
            raise ValueError("refusing wildcard --llama-server-url host (0.0.0.0 / ::)")
        is_tailscale = checked.version == 4 and checked in _TAILSCALE_NET
        if not (checked.is_loopback or is_tailscale
                or (checked.is_private and not checked.is_multicast)):
            raise ValueError(
                f"refusing non-private --llama-server-url host {host!r}: use loopback, "
                "a private or Tailscale address"
            )
        display = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{display}:{port}"


def _parse_models(values: list[str]) -> dict[str, str]:
    """Parse ``alias=revision`` arguments."""
    models: dict[str, str] = {}
    for item in values:
        alias, sep, revision = item.partition("=")
        if not sep or not alias or not revision:
            raise ValueError(f"model must be alias=revision, got {item!r}")
        models[alias] = revision
    return models


def main(argv: list[str] | None = None) -> int:
    """Run one provider process until SIGTERM or SIGINT."""
    parser = argparse.ArgumentParser(prog="swarm_inference.provider")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--provider-id", required=True)
    parser.add_argument("--mode", choices=sorted(VALID_MODES), default=MODE_LOCAL)
    parser.add_argument("--model", action="append", default=[], help="alias=revision")
    parser.add_argument("--network-id")
    parser.add_argument("--secret-hex")
    parser.add_argument("--step-delay-s", type=float, default=0.0)
    parser.add_argument("--llama-server-url", default=None,
                        help="back this provider with a local llama-server at http(s)://host:port "
                             "(loopback, private or Tailscale IP) instead of the mock engine")
    parser.add_argument("--llama-slot-id", type=int, default=0,
                        help="llama-server slot id used by LlamaServerEngine (default 0)")
    parser.add_argument("--llama-timeout-s", type=float, default=60.0,
                        help="HTTP timeout for LlamaServerEngine in seconds (default 60)")
    args = parser.parse_args(argv)

    authority = None
    if args.mode != MODE_LOCAL:
        if not args.network_id or not args.secret_hex:
            parser.error("private/federated modes need --network-id and --secret-hex")
        authority = NetworkAuthority(args.network_id, bytes.fromhex(args.secret_hex))

    models = _parse_models(args.model)
    engine = None
    if args.llama_server_url is not None:
        try:
            url = validate_llama_server_url(args.llama_server_url)
        except ValueError as exc:
            parser.error(str(exc))
        if args.llama_slot_id < 0:
            parser.error("--llama-slot-id must be non-negative")
        if not args.llama_timeout_s > 0:
            parser.error("--llama-timeout-s must be positive")
        if not models:
            parser.error("--llama-server-url needs at least one --model alias=revision")
        from .llama_engine import LlamaServerEngine  # local import: avoids a cycle

        try:
            engine = LlamaServerEngine(
                url,
                models,
                slot_id=args.llama_slot_id,
                timeout_s=args.llama_timeout_s,
            )
        except ValueError as exc:
            parser.error(str(exc))

    node = ProviderNode(
        args.endpoint,
        provider_id=args.provider_id,
        mode=args.mode,
        models=models,
        authority=authority,
        step_delay_s=args.step_delay_s,
        engine=engine,
    )
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    node.start()
    print(json.dumps({"ready": True, "provider_id": args.provider_id,
                      "endpoint": node.endpoint, "mode": args.mode}), flush=True)
    stop.wait()
    node.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
