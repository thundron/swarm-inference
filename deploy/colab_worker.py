#!/usr/bin/env python3
"""Worker / voter / gateway launcher for Google Colab, Kaggle, Oracle ARM and Linux.

Stdlib only (Python 3.10+). Two modes:

``--check-env``
    Print a host-manifest JSON document (OS, arch, cores, RAM, NVIDIA GPUs,
    ``llama-server`` / ``rpc-server`` / ``tailscale`` availability, pinned
    revision and model digest when supplied) shaped after Step 1 and the
    inventory table of ``docs/PHYSICAL_HOSTS.md``.

``--role voter|provider|gateway|all``
    Launch the requested ``swarm_inference`` service(s) as child processes
    bound to a loopback or private-mesh address. The network secret is read
    from the ``SWARM_INFERENCE_SECRET_HEX`` environment variable only. It is
    never placed on argv, so it does not appear in ``ps`` output. Children get
    it through their environment and a bootstrap that removes it from the
    child environment before the service starts.

Safety rules enforced here:
  * ``0.0.0.0``, ``::``, hostnames and public (globally routable) addresses are
    refused. There is no unsafe override flag. Private, loopback and Tailscale
    (``100.64.0.0/10``) literals are accepted.
  * Raw ``ggml-rpc`` is never started by this helper.
  * SIGINT / SIGTERM stop every child cleanly (SIGTERM, grace period, SIGKILL).

Examples (addresses are documentation or loopback values)::

    python3 deploy/colab_worker.py --check-env
    export SWARM_INFERENCE_SECRET_HEX=...   # 32+ bytes of hex, never on argv
    python3 deploy/colab_worker.py --role all --network-id lab-net \\
        --model inkling-mini=rev-pinned --bind 127.0.0.1
    python3 deploy/colab_worker.py --role voter --bind 192.0.2.10 \\
        --network-id lab-net --dry-run
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import ipaddress
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "MANIFEST_SCHEMA",
    "SECRET_ENV",
    "BindError",
    "SecretError",
    "ServicePlan",
    "build_service_plans",
    "collect_host_manifest",
    "main",
    "read_secret_from_env",
    "validate_bind",
    "validate_llama_server_url",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_SCHEMA = "swarm-inference/host-manifest/v1"
SECRET_ENV = "SWARM_INFERENCE_SECRET_HEX"
NETWORK_ENV = "SWARM_INFERENCE_NETWORK_ID"
ROLES = ("voter", "provider", "gateway", "all")
DEFAULT_PORTS = {"voter": 8701, "provider": 8801, "gateway": 8901}
DEFAULT_STATE_DIR = "results/colab-state"  # results/ is gitignored
MIN_SECRET_BYTES = 16
TAILSCALE_RANGE = ipaddress.ip_network("100.64.0.0/10")

# Runs ``swarm_inference.cli`` with the secret moved from the environment to
# argv *inside* the child process. The parent's argv never carries it.
_BOOTSTRAP = (
    "import os, sys\n"
    "secret = os.environ.pop('SWARM_INFERENCE_SECRET_HEX', None)\n"
    "args = sys.argv[1:]\n"
    "if secret is not None:\n"
    "    args += ['--secret-hex', secret]\n"
    "from swarm_inference.cli import main\n"
    "sys.exit(main(args))\n"
)


class BindError(ValueError):
    """Raised when a bind address is not an acceptable private address."""


class SecretError(ValueError):
    """Raised when the network secret is missing or malformed."""


# ---------------------------------------------------------------------------
# Bind and secret policy
# ---------------------------------------------------------------------------


def validate_bind(address: str) -> str:
    """Return the bind class of ``address`` or raise :class:`BindError`.

    Accepted classes: ``"loopback"``, ``"tailscale"`` (``100.64.0.0/10``) and
    ``"private"`` (RFC 1918 / unique-local). Wildcards, hostnames and public
    addresses are refused.
    """
    if not isinstance(address, str) or not address.strip():
        raise BindError("bind address must be a non-empty IP literal")
    try:
        ip = ipaddress.ip_address(address.strip())
    except ValueError:
        raise BindError(
            f"bind must be a literal IP address, not a hostname: {address!r}"
        ) from None
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    if ip.is_unspecified:
        raise BindError("refusing wildcard bind (0.0.0.0 / ::): raw services must not listen publicly")
    if ip.is_loopback:
        return "loopback"
    if ip.version == 4 and ip in TAILSCALE_RANGE:
        return "tailscale"
    if ip.is_private and not ip.is_multicast:
        return "private"
    raise BindError(
        f"refusing non-private bind address {address!r}: bind 127.0.0.1 or a "
        "Tailscale/private mesh IP. No unsafe override is provided."
    )


def validate_llama_server_url(url: str) -> str:
    """Return a normalized ``http(s)://host:port`` llama-server URL or raise :class:`BindError`.

    Same policy as :func:`validate_bind`: ``localhost``, loopback, private and
    Tailscale (``100.64.0.0/10``) IP literals only. Wildcards, other hostnames
    and public addresses are refused.
    """
    if not isinstance(url, str) or not url.strip():
        raise BindError("--llama-server-url must be a non-empty URL")
    text = url.strip()
    parts = urllib.parse.urlsplit(text)
    if parts.scheme not in ("http", "https"):
        raise BindError(f"--llama-server-url must use http:// or https://, got {text!r}")
    if parts.username is not None or parts.password is not None:
        raise BindError("--llama-server-url must not carry credentials")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise BindError("--llama-server-url must be scheme://host:port with no path")
    try:
        port = parts.port
    except ValueError:
        raise BindError(f"--llama-server-url has an invalid port: {text!r}") from None
    host = parts.hostname or ""
    if port is None or not host:
        raise BindError("--llama-server-url must include a host and an explicit port")
    if "%" in host:
        raise BindError("--llama-server-url must not carry an IPv6 zone id")
    if host == "localhost":
        display = host
    else:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            raise BindError(
                f"--llama-server-url host must be an IP literal or localhost, got {host!r}"
            ) from None
        checked = getattr(address, "ipv4_mapped", None) or address
        if checked.is_unspecified:
            raise BindError("refusing wildcard --llama-server-url host (0.0.0.0 / ::)")
        is_tailscale = checked.version == 4 and checked in TAILSCALE_RANGE
        if not (checked.is_loopback or is_tailscale
                or (checked.is_private and not checked.is_multicast)):
            raise BindError(
                f"refusing non-private --llama-server-url host {host!r}: use loopback, "
                "a private or Tailscale address"
            )
        display = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{display}:{port}"


def read_secret_from_env(environ: Mapping[str, str] | None = None) -> str:
    """Return the network secret hex from ``SWARM_INFERENCE_SECRET_HEX``.

    The value is never accepted from argv. Error messages never echo it.
    """
    env = os.environ if environ is None else environ
    raw = (env.get(SECRET_ENV) or "").strip()
    if not raw:
        raise SecretError(f"{SECRET_ENV} is not set; the secret is read from the environment only")
    try:
        decoded = bytes.fromhex(raw)
    except ValueError:
        raise SecretError(f"{SECRET_ENV} must be hexadecimal") from None
    if len(decoded) < MIN_SECRET_BYTES:
        raise SecretError(f"{SECRET_ENV} must decode to at least {MIN_SECRET_BYTES} bytes")
    return raw


# ---------------------------------------------------------------------------
# Host manifest
# ---------------------------------------------------------------------------


def _run_text(argv: Sequence[str], run: Callable[..., Any]) -> str | None:
    try:
        proc = run(list(argv), capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if getattr(proc, "returncode", 1) != 0:
        return None
    out = (getattr(proc, "stdout", "") or "").strip()
    return out or None


def _memory_mib(run: Callable[..., Any]) -> int | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return int(pages) * int(size) // (1024 * 1024)
    except (ValueError, OSError, AttributeError):
        pass
    text = _run_text(["sysctl", "-n", "hw.memsize"], run)
    if text and text.isdigit():
        return int(text) // (1024 * 1024)
    return None


def _gpu_inventory(which: Callable[[str], str | None], run: Callable[..., Any]) -> dict[str, Any]:
    binary = which("nvidia-smi")
    if not binary:
        return {"present": False, "devices": []}
    text = _run_text(
        [binary, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
        run,
    )
    devices: list[dict[str, Any]] = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            name, mem, driver = parts
            devices.append({
                "name": name,
                "vram_mib": int(mem) if mem.isdigit() else None,
                "driver": driver,
            })
    return {"present": bool(devices), "devices": devices}


def _platform_hint(environ: Mapping[str, str]) -> str:
    if environ.get("COLAB_RELEASE_TAG") or "COLAB_GPU" in environ:
        return "google-colab"
    if environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if Path("/etc/oracle-release").exists():
        return "oracle-linux"
    system = platform.system()
    if system == "Darwin":
        return "macos"
    if system == "Linux":
        return "linux"
    return system.lower() or "unknown"


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_host_manifest(
    *,
    environ: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    run: Callable[..., Any] = subprocess.run,
    model_file: str | None = None,
) -> dict[str, Any]:
    """Collect the host manifest. Never reads or prints the network secret.

    Pinned-runtime fields come from environment variables so the operator
    records them once per host:
    ``LLAMA_CPP_REVISION``, ``ACCELERATOR_BACKEND``, ``CONTEXT_LIMIT``,
    ``KV_CACHE_FORMAT``, ``NETWORK_INTERFACE``. ``model_file`` is hashed with
    SHA-256 when given (the file is read, not downloaded).
    """
    env = os.environ if environ is None else environ
    gpu = _gpu_inventory(which, subprocess.run if run is None else run)
    tailscale_bin = which("tailscale")
    tailscale_ip = _run_text([tailscale_bin, "ip", "-4"], run) if tailscale_bin else None

    model_sha: dict[str, Any] = {"path_given": bool(model_file), "sha256": None, "error": None}
    if model_file:
        try:
            model_sha["sha256"] = _sha256_file(model_file)
        except OSError as exc:
            model_sha["error"] = f"{type(exc).__name__}: {exc.strerror or exc}"

    cpu_count = os.cpu_count()
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "collected_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "platform_hint": _platform_hint(env),
        "hostname": socket.gethostname(),
        "os": {"system": platform.system(), "release": platform.release(), "platform": platform.platform()},
        "arch": platform.machine(),
        "python": platform.python_version(),
        "cpu": {"logical_cores": cpu_count},
        "memory": {"total_mib": _memory_mib(run)},
        "accelerator": {
            "gpu": gpu,
            "backend": env.get("ACCELERATOR_BACKEND") or ("cuda" if gpu["present"] else "cpu"),
        },
        "binaries": {
            "llama-server": which("llama-server"),
            "rpc-server": which("rpc-server"),
            "tailscale": tailscale_bin,
        },
        "tailscale": {"present": bool(tailscale_bin), "ipv4": tailscale_ip},
        "pinned": {
            "llama_cpp_revision": env.get("LLAMA_CPP_REVISION") or None,
            "model_sha256": model_sha["sha256"],
            "model_hash": model_sha,
            "context_limit": env.get("CONTEXT_LIMIT") or None,
            "kv_cache_format": env.get("KV_CACHE_FORMAT") or None,
            "network_interface": env.get("NETWORK_INTERFACE") or None,
        },
        "secret": {"env_var": SECRET_ENV, "present": bool((env.get(SECRET_ENV) or "").strip())},
    }
    return manifest


# ---------------------------------------------------------------------------
# Service plans
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ServicePlan:
    """One child service. ``argv`` never contains the network secret."""

    name: str
    argv: tuple[str, ...]
    endpoint: str
    host: str
    port: int


def _format_host(address: str) -> str:
    return f"[{address}]" if ":" in address else address


def build_service_plans(
    *,
    role: str,
    bind: str,
    ports: Mapping[str, int],
    network_id: str,
    state_dir: Path,
    models: Mapping[str, str],
    hostname: str,
    voter_endpoints: Sequence[str] = (),
    provider_endpoints: Sequence[str] = (),
    llama_server_url: str | None = None,
    llama_slot_id: int = 0,
    probe_timeout_s: float | None = None,
    step_timeout_s: float | None = None,
    voter_timeout_s: float | None = None,
    python: str = sys.executable,
) -> list[ServicePlan]:
    """Return the ordered service plans for ``role`` without starting anything.

    ``llama_server_url`` (provider role only) makes the provider child back
    itself with a local llama-server instead of the mock engine. It is
    validated with the loopback/private/Tailscale policy before any plan is built.

    Raises:
        ValueError: On an unknown role, an unsafe bind or llama URL, a llama URL
            on a role without a provider, or missing endpoints.
    """
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    validate_bind(bind)
    if not network_id:
        raise ValueError("network_id is required")
    llama_url: str | None = None
    if llama_server_url is not None:
        if role not in ("provider", "all"):
            raise ValueError("--llama-server-url applies only to the provider or all roles")
        try:
            llama_url = validate_llama_server_url(llama_server_url)
        except BindError as exc:
            raise ValueError(str(exc)) from None
        if isinstance(llama_slot_id, bool) or not isinstance(llama_slot_id, int) or llama_slot_id < 0:
            raise ValueError("--llama-slot-id must be a non-negative integer")
    host = _format_host(bind)
    base = (python, "-c", _BOOTSTRAP)
    plans: list[ServicePlan] = []
    local_voter = f"http://{host}:{int(ports['voter'])}"
    local_provider = f"http://{host}:{int(ports['provider'])}"

    want = {"voter", "provider", "gateway"} if role == "all" else {role}
    if "voter" in want:
        db = state_dir / f"voter-{hostname}.sqlite"
        argv = base + ("voter", "--db", str(db), "--endpoint", local_voter,
                       "--voter-id", f"{hostname}-voter", "--network-id", network_id)
        plans.append(ServicePlan("voter", argv, local_voter, bind, int(ports["voter"])))
    if "provider" in want:
        if not models:
            raise ValueError("provider role needs at least one --model alias=revision")
        argv = base + ("provider", "--endpoint", local_provider,
                       "--provider-id", f"{hostname}-provider", "--mode", "private",
                       "--network-id", network_id)
        for alias, revision in sorted(models.items()):
            argv += ("--model", f"{alias}={revision}")
        if llama_url is not None:
            argv += ("--llama-server-url", llama_url, "--llama-slot-id", str(llama_slot_id))
        plans.append(ServicePlan("provider", argv, local_provider, bind, int(ports["provider"])))
    if "gateway" in want:
        voters = ([local_voter] if role == "all" else []) + list(voter_endpoints)
        providers = ([local_provider] if role == "all" else []) + list(provider_endpoints)
        if not voters or not providers:
            raise ValueError("gateway needs at least one voter and one provider endpoint")
        local_gw = f"http://{host}:{int(ports['gateway'])}"
        argv = base + ("gateway", "--endpoint", local_gw,
                       "--gateway-id", f"{hostname}-gateway", "--network-id", network_id,
                       "--sink-db", str(state_dir / f"sink-{hostname}.sqlite"))
        for voter in voters:
            argv += ("--voter", voter)
        for provider in providers:
            argv += ("--provider", provider)
        for flag, value in (
            ("--probe-timeout-s", probe_timeout_s),
            ("--step-timeout-s", step_timeout_s),
            ("--voter-timeout-s", voter_timeout_s),
        ):
            if value is not None:
                argv += (flag, str(float(value)))
        plans.append(ServicePlan("gateway", argv, local_gw, bind, int(ports["gateway"])))
    return plans


# ---------------------------------------------------------------------------
# Supervisor
# ---------------------------------------------------------------------------


def _child_env(base: Mapping[str, str], secret: str) -> dict[str, str]:
    env = dict(base)
    env[SECRET_ENV] = secret
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + existing if existing else "")
    return env


def _wait_listening(host: str, port: int, timeout: float, proc: subprocess.Popen[bytes]) -> bool:
    deadline = time.monotonic() + timeout
    target = host.strip("[]")
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection((target, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def _event(**fields: Any) -> None:
    print(json.dumps(fields, sort_keys=True), flush=True)


def _shutdown(procs: list[tuple[ServicePlan, subprocess.Popen[bytes]]], grace: float) -> None:
    for _, proc in procs:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
    deadline = time.monotonic() + grace
    for plan, proc in procs:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            rc = proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
        _event(service=plan.name, status="stopped", returncode=rc)


def run_services(
    plans: Sequence[ServicePlan],
    secret: str,
    *,
    ready_timeout: float = 30.0,
    grace: float = 10.0,
    stop_event: threading.Event | None = None,
) -> int:
    """Start ``plans`` in order, supervise them, and stop them on signal.

    Returns 0 on a requested shutdown, 1 if a child exits unexpectedly or
    fails to start listening.
    """
    stop = stop_event or threading.Event()
    env = _child_env(os.environ, secret)
    procs: list[tuple[ServicePlan, subprocess.Popen[bytes]]] = []
    exit_code = 0
    previous: dict[int, Any] = {}

    def _on_signal(signum: int, _frame: Any) -> None:
        stop.set()

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, _on_signal)
    try:
        for plan in plans:
            proc = subprocess.Popen(list(plan.argv), cwd=str(REPO_ROOT), env=env)
            procs.append((plan, proc))
            if not _wait_listening(plan.host, plan.port, ready_timeout, proc):
                _event(service=plan.name, status="failed_to_listen", endpoint=plan.endpoint)
                exit_code = 1
                stop.set()
                break
            _event(service=plan.name, status="listening", endpoint=plan.endpoint, pid=proc.pid)
        while not stop.is_set() and exit_code == 0:
            for plan, proc in procs:
                rc = proc.poll()
                if rc is not None:
                    _event(service=plan.name, status="exited_unexpectedly", returncode=rc)
                    exit_code = 1
                    stop.set()
                    break
            stop.wait(0.5)
    finally:
        _shutdown(procs, grace)
        if previous:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return exit_code


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_models(values: Sequence[str]) -> dict[str, str]:
    models: dict[str, str] = {}
    for item in values:
        alias, sep, revision = item.partition("=")
        if not sep or not alias or not revision:
            raise ValueError(f"--model must be alias=revision, got {item!r}")
        models[alias] = revision
    return models


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colab_worker.py",
        description="Launch swarm-inference voter/provider/gateway services bound to a private address.",
    )
    parser.add_argument("--check-env", action="store_true", help="print the host manifest JSON and exit")
    parser.add_argument("--model-file", help="GGUF path to hash (SHA-256) into the manifest; read only")
    parser.add_argument("--role", choices=ROLES, help="service(s) to launch")
    parser.add_argument("--bind", default="127.0.0.1",
                        help="literal loopback, Tailscale or private IP (default 127.0.0.1)")
    parser.add_argument("--network-id", help=f"network identifier (or env {NETWORK_ENV})")
    parser.add_argument("--model", action="append", default=[], help="alias=revision (provider/all)")
    parser.add_argument("--voter-port", type=int, default=DEFAULT_PORTS["voter"])
    parser.add_argument("--provider-port", type=int, default=DEFAULT_PORTS["provider"])
    parser.add_argument("--gateway-port", type=int, default=DEFAULT_PORTS["gateway"])
    parser.add_argument("--voter-endpoint", action="append", default=[],
                        help="extra voter URL for the gateway (e.g. a peer host over the private mesh)")
    parser.add_argument("--provider-endpoint", action="append", default=[],
                        help="extra provider URL for the gateway")
    parser.add_argument("--llama-server-url", default=None,
                        help="back the provider with a local llama-server at http(s)://host:port "
                             "(loopback, private or Tailscale IP); provider/all roles only")
    parser.add_argument("--llama-slot-id", type=int, default=0,
                        help="llama-server slot id forwarded to the provider (default 0)")
    parser.add_argument("--probe-timeout-s", type=float, default=None,
                        help="gateway provider-probe timeout in seconds (default: gateway default)")
    parser.add_argument("--step-timeout-s", type=float, default=None,
                        help="gateway per-step provider timeout in seconds (default: gateway default)")
    parser.add_argument("--voter-timeout-s", type=float, default=None,
                        help="gateway voter journal timeout in seconds (default: gateway default)")
    parser.add_argument("--state-dir", default=DEFAULT_STATE_DIR,
                        help="databases directory, relative to the repo root (gitignored by default)")
    parser.add_argument("--hostname-label", default=None, help="id prefix (default: socket hostname)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the planned commands (no secret, no launch) and exit")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns the process exit code."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.check_env:
        print(json.dumps(collect_host_manifest(model_file=args.model_file), indent=2, sort_keys=True))
        return 0
    if not args.role:
        parser.error("--role is required unless --check-env is given")

    try:
        bind_class = validate_bind(args.bind)
    except BindError as exc:
        print(f"colab_worker: {exc}", file=sys.stderr)
        return 2

    network_id = args.network_id or os.environ.get(NETWORK_ENV, "")
    try:
        models = _parse_models(args.model)
        state_dir = Path(args.state_dir)
        if not state_dir.is_absolute():
            state_dir = REPO_ROOT / state_dir
        plans = build_service_plans(
            role=args.role,
            bind=args.bind,
            ports={"voter": args.voter_port, "provider": args.provider_port, "gateway": args.gateway_port},
            network_id=network_id,
            state_dir=state_dir,
            models=models,
            hostname=args.hostname_label or socket.gethostname(),
            voter_endpoints=args.voter_endpoint,
            provider_endpoints=args.provider_endpoint,
            llama_server_url=args.llama_server_url,
            llama_slot_id=args.llama_slot_id,
            probe_timeout_s=args.probe_timeout_s,
            step_timeout_s=args.step_timeout_s,
            voter_timeout_s=args.voter_timeout_s,
        )
    except ValueError as exc:
        print(f"colab_worker: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps({
            "bind": args.bind,
            "bind_class": bind_class,
            "secret_env": SECRET_ENV,
            "secret_present": bool((os.environ.get(SECRET_ENV) or "").strip()),
            "services": [{"service": p.name, "endpoint": p.endpoint, "argv": list(p.argv)} for p in plans],
        }, indent=2, sort_keys=True))
        return 0

    try:
        secret = read_secret_from_env()
    except SecretError as exc:
        print(f"colab_worker: {exc}", file=sys.stderr)
        return 2
    state_dir.mkdir(parents=True, exist_ok=True)
    return run_services(plans, secret)


if __name__ == "__main__":
    sys.exit(main())
