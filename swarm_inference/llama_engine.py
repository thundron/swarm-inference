"""Adapter over a real ``llama-server`` process, with KV slot snapshots.

The adapter mirrors the core surface of ``provider.DeterministicMockEngine``:
``loaded``, ``revision``, ``step`` and ``generate_stream``. Generation is
conditioned on explicit token IDs when they are supplied, so resuming after a
failover is exact at token-ID boundaries.

KV snapshots use ``llama-server``'s own slot save and restore. Each save writes
a sibling ``<filename>.envelope.json`` holding a ``SnapshotEnvelope`` with the
SHA-256 of the saved file. Restore checks that envelope and the file digest
before the server is asked to load anything. Any rejection returns
``(False, reason)`` so the caller can fall back to committed token-ID replay.

Pure standard library. No user-specific paths are embedded.

Security: ``LlamaServerProcess`` binds only to ``127.0.0.1``. RPC peers must
be loopback or private IP literals. Unspecified (``0.0.0.0``, ``::``) and
public addresses are refused.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import ipaddress
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.parse
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .kv_wire import SnapshotEnvelope
from .provider import TOOL_TOKEN_ID

__all__ = [
    "ENV_LLAMA_SERVER",
    "ENVELOPE_SUFFIX",
    "LlamaEngineError",
    "UnsafeBindError",
    "LlamaTokenStep",
    "LlamaServerEngine",
    "LlamaServerProcess",
    "discover_llama_server",
    "file_sha256",
]

ENV_LLAMA_SERVER = "SWARM_INFERENCE_LLAMA_SERVER"
ENVELOPE_SUFFIX = ".envelope.json"
_LOOPBACK = "127.0.0.1"
_HASH_CHUNK = 1024 * 1024


class LlamaEngineError(RuntimeError):
    """Raised when llama-server is unreachable, misbehaves, or fails to start."""


class UnsafeBindError(LlamaEngineError):
    """Raised when a host or RPC endpoint would expose the server publicly."""


@dataclass(frozen=True)
class LlamaTokenStep:
    """One generated token and its timings, in milliseconds."""

    pos: int
    token_id: int
    token_text: str
    prompt_ms: float
    predicted_ms: float


# ----- helpers ---------------------------------------------------------------


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def discover_llama_server(explicit_path: str | Path | None = None) -> Path | None:
    """Locate a ``llama-server`` executable.

    Resolution order: ``explicit_path``, then the ``SWARM_INFERENCE_LLAMA_SERVER``
    environment variable, then ``llama-server`` on ``PATH``. The first candidate
    that is present decides the result. A present but invalid candidate yields
    ``None`` and does not fall through to the next one.

    Returns:
        The executable path, or ``None``.
    """
    if explicit_path is not None:
        candidate = Path(explicit_path).expanduser()
    else:
        env_value = os.environ.get(ENV_LLAMA_SERVER, "").strip()
        if env_value:
            candidate = Path(env_value).expanduser()
        else:
            which = shutil.which("llama-server")
            if which is None:
                return None
            candidate = Path(which)
    return candidate if _is_executable_file(candidate) else None


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in streaming chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _check_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _int_list(values: Any, name: str) -> list[int]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a list of token ids")
    out: list[int] = []
    for item in values:
        out.append(_check_nonneg_int(item, f"{name} entry"))
    return out


def _safe_filename(filename: Any) -> str:
    """Accept only a bare file name: no separators, no traversal, no NULs."""
    if not isinstance(filename, str) or not filename:
        raise ValueError("filename must be a non-empty string")
    if filename in (".", "..") or "/" in filename or "\\" in filename or "\x00" in filename:
        raise ValueError(f"unsafe snapshot filename: {filename!r}")
    if Path(filename).name != filename:
        raise ValueError(f"unsafe snapshot filename: {filename!r}")
    return filename


def _validate_loopback_host(host: str) -> None:
    if host != _LOOPBACK:
        raise UnsafeBindError(f"llama-server must bind to {_LOOPBACK}, not {host!r}")


_TAILSCALE_NET = ipaddress.ip_network("100.64.0.0/10")


def _validate_rpc_endpoint(entry: str) -> str:
    """Return a normalized ``host:port`` RPC endpoint, refusing public addresses."""
    host, sep, port_text = entry.strip().rpartition(":")
    if not sep or not host:
        raise ValueError(f"rpc endpoint must be host:port, got {entry!r}")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    try:
        port = int(port_text)
    except ValueError:
        raise ValueError(f"rpc endpoint has a bad port: {entry!r}") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"rpc endpoint port out of range: {entry!r}")
    if host == "localhost":
        normalized = host
    else:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            raise UnsafeBindError(
                f"rpc host must be a loopback or private IP literal, got {host!r}"
            ) from None
        is_tailscale = isinstance(address, ipaddress.IPv4Address) and address in _TAILSCALE_NET
        if address.is_unspecified or address.is_multicast or not (
            address.is_loopback or address.is_private or address.is_link_local or is_tailscale
        ):
            raise UnsafeBindError(f"refusing non-private rpc host {host!r}")
        normalized = host
    return f"[{normalized}]:{port}" if ":" in normalized else f"{normalized}:{port}"


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((_LOOPBACK, 0))
        return int(sock.getsockname()[1])


# ----- HTTP client engine ----------------------------------------------------


class LlamaServerEngine:
    """Talks to a running ``llama-server`` over HTTP.

    Args:
        base_url: ``http://host:port`` of the server. Must include a port.
        models: Mapping ``model_alias -> revision`` of models this engine serves.
        slot_save_path: Directory the server was started with via
            ``--slot-save-path``. Required for KV snapshots.
        timeout_s: Socket timeout for each HTTP request.

    Raises:
        ValueError: On an invalid base URL or configuration.
    """

    def __init__(
        self,
        base_url: str,
        models: dict[str, str],
        *,
        slot_save_path: str | Path | None = None,
        timeout_s: float = 60.0,
        slot_id: int | None = None,
    ) -> None:
        parts = urllib.parse.urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.port is None:
            raise ValueError("base_url must look like http://host:port or https://host:port")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._scheme = parts.scheme
        self._host = parts.hostname
        self._port = parts.port
        self._default_slot_id = (
            None if slot_id is None else _check_nonneg_int(slot_id, "slot_id")
        )
        self._models = dict(models)
        self._slot_dir = Path(slot_save_path) if slot_save_path is not None else None
        self._timeout = float(timeout_s)

    @property
    def base_url(self) -> str:
        return f"{self._scheme}://{self._host}:{self._port}"

    # ----- model registry ---------------------------------------------------

    def loaded(self, model_id: str) -> bool:
        """Return True if ``model_id`` is served by this engine."""
        return model_id in self._models

    def revision(self, model_id: str) -> str:
        """Return the revision of ``model_id``.

        Raises:
            KeyError: If the model is not served.
        """
        return self._models[model_id]

    def _require_model(self, model_id: str) -> None:
        if model_id not in self._models:
            raise KeyError(model_id)

    # ----- transport --------------------------------------------------------

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> tuple[int, Any]:
        """Send one request. Return ``(status, parsed_json_or_empty_dict)``."""
        body = None
        headers: dict[str, str] = {}
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn_cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(self._host, self._port, timeout=self._timeout)
        try:
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            raw = response.read()
            status = response.status
        except (OSError, http.client.HTTPException) as exc:
            raise LlamaEngineError(f"{method} {path} failed: {exc}") from exc
        finally:
            conn.close()
        if not raw:
            return status, {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise LlamaEngineError(f"{method} {path} returned non-JSON body") from None
        return status, data

    @staticmethod
    def _expect_ok(status: int, data: Any, what: str) -> None:
        if status != 200:
            detail = data.get("error") if isinstance(data, dict) else None
            raise LlamaEngineError(f"{what} failed with HTTP {status}: {detail or data}")

    # ----- server endpoints -------------------------------------------------

    def health(self) -> dict[str, Any]:
        """Return the ``GET /health`` payload.

        Raises:
            LlamaEngineError: If the server is unreachable or not healthy.
        """
        status, data = self._request("GET", "/health")
        self._expect_ok(status, data, "health")
        return data if isinstance(data, dict) else {}

    def tokenize(self, text: str, add_special: bool = True) -> list[int]:
        """Return token IDs for ``text``."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        status, data = self._request(
            "POST", "/tokenize", {"content": text, "add_special": bool(add_special)}
        )
        self._expect_ok(status, data, "tokenize")
        return _int_list(data.get("tokens"), "tokens")

    def detokenize(self, tokens: list[int]) -> str:
        """Return the text for ``tokens``."""
        ids = _int_list(tokens, "tokens")
        status, data = self._request("POST", "/detokenize", {"tokens": ids})
        self._expect_ok(status, data, "detokenize")
        content = data.get("content")
        if not isinstance(content, str):
            raise LlamaEngineError("detokenize returned no content")
        return content

    def step(
        self,
        model_id: str,
        prompt: str,
        pos: int,
        *,
        tool_at_pos: int | None = None,
        prefix_token_ids: list[int] | None = None,
        temperature: float = 0.0,
        seed: int = 77,
        slot_id: int | None = None,
    ) -> LlamaTokenStep:
        """Generate exactly one token at position ``pos``.

        When ``prefix_token_ids`` is given it is the full token sequence the
        model conditions on, and ``prompt`` is ignored. Otherwise ``prompt`` is
        sent as text. ``tool_at_pos`` mirrors ``DeterministicMockEngine``: at
        that position a tool marker is returned and the server is not called.

        Raises:
            KeyError: If the model is not served.
            ValueError: On invalid arguments.
            LlamaEngineError: On transport or server errors.
        """
        self._require_model(model_id)
        _check_nonneg_int(pos, "pos")
        if tool_at_pos is not None and pos == tool_at_pos:
            return LlamaTokenStep(pos, TOOL_TOKEN_ID, f"<tool:echo:{pos}>", 0.0, 0.0)

        if prefix_token_ids is not None:
            ids = _int_list(prefix_token_ids, "prefix_token_ids")
            if not ids:
                raise ValueError("prefix_token_ids must not be empty")
            prompt_value: Any = ids
        else:
            if not isinstance(prompt, str):
                raise ValueError("prompt must be a string")
            prompt_value = prompt

        body: dict[str, Any] = {
            "prompt": prompt_value,
            "n_predict": 1,
            "cache_prompt": True,
            "return_tokens": True,
            "stream": False,
            "temperature": float(temperature),
            "seed": int(seed),
        }
        if slot_id is None:
            slot_id = self._default_slot_id
        if slot_id is not None:
            body["id_slot"] = _check_nonneg_int(slot_id, "slot_id")
        status, data = self._request("POST", "/completion", body)
        self._expect_ok(status, data, "completion")

        tokens = data.get("tokens")
        if not isinstance(tokens, list) or len(tokens) != 1:
            raise LlamaEngineError("completion did not return exactly one token id")
        token_id = _check_nonneg_int(tokens[0], "token id")
        text = data.get("content")
        timings = data.get("timings") or {}
        return LlamaTokenStep(
            pos=pos,
            token_id=token_id,
            token_text=text if isinstance(text, str) else "",
            prompt_ms=float(timings.get("prompt_ms", 0.0)),
            predicted_ms=float(timings.get("predicted_ms", 0.0)),
        )

    def generate_stream(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int,
        *,
        start_pos: int = 0,
        prefix_tokens: list[int] | None = None,
        temperature: float = 0.0,
        seed: int = 77,
        slot_id: int | None = None,
    ) -> Iterator[LlamaTokenStep]:
        """Yield tokens for positions ``start_pos`` up to ``max_tokens``.

        ``prefix_tokens`` are the already committed generated token IDs and must
        number exactly ``start_pos``. The prompt is tokenized once, and every
        step is conditioned on the exact token IDs seen so far.

        Raises:
            ValueError: On invalid arguments, including a prefix length that
                does not equal ``start_pos``. Raised when iteration begins.
        """
        self._require_model(model_id)
        _check_nonneg_int(start_pos, "start_pos")
        _check_nonneg_int(max_tokens, "max_tokens")
        committed = _int_list(prefix_tokens or [], "prefix_tokens")
        if len(committed) != start_pos:
            raise ValueError("prefix_tokens length must equal start_pos")
        base = self.tokenize(prompt, add_special=True)
        for pos in range(start_pos, max_tokens):
            step = self.step(
                model_id,
                prompt,
                pos,
                prefix_token_ids=base + committed,
                temperature=temperature,
                seed=seed,
                slot_id=slot_id,
            )
            committed.append(step.token_id)
            yield step

    # ----- KV snapshots -----------------------------------------------------

    def _slot_file(self, filename: str) -> Path:
        if self._slot_dir is None:
            raise LlamaEngineError("KV snapshots need slot_save_path")
        return self._slot_dir / _safe_filename(filename)

    def save_kv_snapshot(
        self,
        slot_id: int,
        filename: str,
        *,
        model_id: str,
        revision: str,
        epoch: int,
        pos: int,
    ) -> tuple[Path, SnapshotEnvelope]:
        """Save a slot's KV cache and write a verified sibling envelope.

        Returns:
            ``(path, envelope)``. ``path`` is the saved slot file, and the
            envelope is also written beside it as ``<filename>.envelope.json``.

        Raises:
            ValueError: On invalid arguments or an unsafe filename.
            LlamaEngineError: If the server refuses or writes no file.
        """
        _check_nonneg_int(slot_id, "slot_id")
        _check_nonneg_int(epoch, "epoch")
        _check_nonneg_int(pos, "pos")
        if not isinstance(model_id, str) or not isinstance(revision, str):
            raise ValueError("model_id and revision must be strings")
        path = self._slot_file(filename)
        status, data = self._request(
            "POST", f"/slots/{slot_id}?action=save", {"filename": filename}
        )
        self._expect_ok(status, data, "slot save")
        if not path.is_file():
            raise LlamaEngineError("slot save reported success but wrote no file")

        envelope = SnapshotEnvelope(
            model_id=model_id,
            revision=revision,
            epoch=epoch,
            pos=pos,
            byte_length=path.stat().st_size,
            sha256=file_sha256(path),
        )
        record = {
            "format": "llama-slot-save/v1",
            "slot_id": slot_id,
            "filename": filename,
            "model_id": envelope.model_id,
            "revision": envelope.revision,
            "epoch": envelope.epoch,
            "pos": envelope.pos,
            "byte_length": envelope.byte_length,
            "sha256": envelope.sha256,
        }
        envelope_path = path.with_name(path.name + ENVELOPE_SUFFIX)
        tmp_path = envelope_path.with_name(envelope_path.name + ".tmp")
        tmp_path.write_text(json.dumps(record, sort_keys=True, indent=2), encoding="utf-8")
        os.replace(tmp_path, envelope_path)
        return path, envelope

    @staticmethod
    def _load_envelope(path: Path) -> SnapshotEnvelope:
        """Parse and type-check an envelope file.

        Raises:
            ValueError: If the envelope is malformed.
        """
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            raise ValueError("envelope unreadable or not JSON") from None
        if not isinstance(record, dict):
            raise ValueError("envelope is not an object")
        for key in ("model_id", "revision", "sha256"):
            if not isinstance(record.get(key), str):
                raise ValueError(f"envelope {key} must be a string")
        for key in ("epoch", "pos", "byte_length"):
            _check_nonneg_int(record.get(key), f"envelope {key}")
        return SnapshotEnvelope(
            model_id=record["model_id"],
            revision=record["revision"],
            epoch=record["epoch"],
            pos=record["pos"],
            byte_length=record["byte_length"],
            sha256=record["sha256"],
        )

    def restore_kv_snapshot(
        self,
        slot_id: int,
        filename: str,
        *,
        expected_model_id: str,
        expected_revision: str,
        min_epoch: int,
    ) -> tuple[bool, str]:
        """Restore a slot's KV cache only after verifying its envelope and bytes.

        Checks run in this order, and the server is contacted only if all pass:
        file present, envelope present and well-formed, model_id, revision,
        epoch against ``min_epoch``, byte length, then SHA-256 of the file.

        Returns:
            ``(True, "restored")`` on success, or ``(False, reason)``. Callers
            should fall back to committed token-ID replay on ``False``.
        """
        try:
            _check_nonneg_int(slot_id, "slot_id")
            _check_nonneg_int(min_epoch, "min_epoch")
            path = self._slot_file(filename)
        except (ValueError, LlamaEngineError) as exc:
            return False, str(exc)
        if not path.is_file():
            return False, "missing snapshot file"
        envelope_path = path.with_name(path.name + ENVELOPE_SUFFIX)
        if not envelope_path.is_file():
            return False, "missing envelope"
        try:
            envelope = self._load_envelope(envelope_path)
        except ValueError as exc:
            return False, f"invalid envelope: {exc}"
        if envelope.model_id != expected_model_id:
            return False, "model_id mismatch"
        if envelope.revision != expected_revision:
            return False, "revision mismatch"
        if envelope.epoch < min_epoch:
            return False, "stale epoch"
        if path.stat().st_size != envelope.byte_length:
            return False, "snapshot byte length mismatch"
        if not hmac.compare_digest(file_sha256(path), envelope.sha256):
            return False, "snapshot digest mismatch"

        try:
            status, data = self._request(
                "POST", f"/slots/{slot_id}?action=restore", {"filename": filename}
            )
        except LlamaEngineError as exc:
            return False, str(exc)
        if status != 200:
            detail = data.get("error") if isinstance(data, dict) else None
            return False, f"server restore failed: HTTP {status} {detail or ''}".strip()
        return True, "restored"


# ----- process supervisor ----------------------------------------------------


class LlamaServerProcess:
    """Explicit ``llama-server`` child process bound to ``127.0.0.1``.

    Args:
        model_path: Path to a GGUF model file.
        binary: Optional explicit executable. Otherwise discovered with
            :func:`discover_llama_server`.
        host: Must be ``127.0.0.1``. Anything else raises :class:`UnsafeBindError`.
        port: Listen port. ``None`` picks a free loopback port at start.
        ctx_size: Context size passed as ``--ctx-size``.
        n_gpu_layers: Passed as ``--n-gpu-layers``.
        slot_save_path: Directory for ``--slot-save-path`` (KV save/restore).
        rpc: Optional RPC peers as ``host:port`` strings or a comma-separated
            string. Each must be a loopback or private IP literal, or
            ``localhost``.

    Raises:
        UnsafeBindError: On a non-loopback host or a public RPC endpoint.
        ValueError: On invalid numeric or path arguments.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        binary: str | Path | None = None,
        host: str = _LOOPBACK,
        port: int | None = None,
        ctx_size: int = 4096,
        n_gpu_layers: int = 0,
        slot_save_path: str | Path | None = None,
        rpc: str | list[str] | tuple[str, ...] | None = None,
    ) -> None:
        _validate_loopback_host(host)
        if port is not None and (isinstance(port, bool) or not isinstance(port, int)
                                 or not 1 <= port <= 65535):
            raise ValueError("port must be in 1..65535")
        _check_nonneg_int(ctx_size, "ctx_size")
        _check_nonneg_int(n_gpu_layers, "n_gpu_layers")
        if rpc is None:
            endpoints: list[str] = []
        elif isinstance(rpc, str):
            endpoints = [_validate_rpc_endpoint(item) for item in rpc.split(",") if item.strip()]
        else:
            endpoints = [_validate_rpc_endpoint(item) for item in rpc]

        self.model_path = Path(model_path)
        self.host = host
        self.port = port
        self.ctx_size = ctx_size
        self.n_gpu_layers = n_gpu_layers
        self.slot_save_path = Path(slot_save_path) if slot_save_path is not None else None
        self.rpc_endpoints = tuple(endpoints)
        self._binary = discover_llama_server(binary)
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader: threading.Thread | None = None
        self._stderr: deque[str] = deque(maxlen=200)

    @property
    def binary(self) -> Path | None:
        return self._binary

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def base_url(self) -> str:
        if self.port is None:
            raise LlamaEngineError("server has no port yet; call start()")
        return f"http://{_LOOPBACK}:{self.port}"

    def build_command(self, binary: Path, port: int) -> list[str]:
        """Return the argv used to launch the server."""
        cmd = [
            str(binary),
            "--model", str(self.model_path),
            "--host", _LOOPBACK,
            "--port", str(port),
            "--ctx-size", str(self.ctx_size),
            "--n-gpu-layers", str(self.n_gpu_layers),
            "--no-webui",
        ]
        if self.slot_save_path is not None:
            cmd += ["--slot-save-path", str(self.slot_save_path)]
        if self.rpc_endpoints:
            cmd += ["--rpc", ",".join(self.rpc_endpoints)]
        return cmd

    def stderr_tail(self, lines: int = 40) -> str:
        """Return the last ``lines`` lines of captured stderr."""
        return "\n".join(list(self._stderr)[-lines:])

    def _drain_stderr(self, stream: Any) -> None:
        for raw in iter(stream.readline, b""):
            self._stderr.append(raw.decode("utf-8", errors="replace").rstrip())

    def _probe_health(self, port: int) -> bool:
        conn = http.client.HTTPConnection(_LOOPBACK, port, timeout=1.0)
        try:
            conn.request("GET", "/health")
            return conn.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            conn.close()

    def start(self, ready_timeout_s: float = 30.0) -> None:
        """Launch the server and poll ``GET /health`` until it returns HTTP 200.

        Raises:
            LlamaEngineError: If the binary or model is missing, the process
                exits early, or readiness times out. The error includes the
                stderr tail, and the child process is stopped first.
        """
        if self.is_running:
            raise LlamaEngineError("llama-server is already running")
        if self._binary is None:
            raise LlamaEngineError(
                f"llama-server executable not found; pass binary= or set {ENV_LLAMA_SERVER}"
            )
        if not self.model_path.is_file():
            raise LlamaEngineError(f"model file not found: {self.model_path}")
        if ready_timeout_s <= 0:
            raise ValueError("ready_timeout_s must be positive")
        if self.slot_save_path is not None:
            self.slot_save_path.mkdir(parents=True, exist_ok=True)
        if self.port is None:
            self.port = _free_loopback_port()

        self._stderr.clear()
        self._proc = subprocess.Popen(
            self.build_command(self._binary, self.port),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._reader = threading.Thread(
            target=self._drain_stderr, args=(self._proc.stderr,), daemon=True
        )
        self._reader.start()

        deadline = time.monotonic() + ready_timeout_s
        while True:
            returncode = self._proc.poll()
            if returncode is not None:
                self._fail(f"llama-server exited with code {returncode} before ready")
            if self._probe_health(self.port):
                return
            if time.monotonic() >= deadline:
                self._fail(f"llama-server not healthy after {ready_timeout_s:.1f}s")
            time.sleep(0.1)

    def _fail(self, message: str) -> None:
        self.stop()
        time.sleep(0.05)
        tail = self.stderr_tail()
        raise LlamaEngineError(f"{message}\n--- stderr tail ---\n{tail}")

    def stop(self, grace_s: float = 10.0) -> None:
        """Stop the child: ``SIGTERM``, wait ``grace_s``, then ``SIGKILL``."""
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if self._reader is not None:
            self._reader.join(timeout=2.0)
            self._reader = None
        if proc.stderr is not None:
            proc.stderr.close()

    def __enter__(self) -> LlamaServerProcess:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()
