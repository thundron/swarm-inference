#!/usr/bin/env python3
"""Automated multi-host benchmark for the ``docs/PHYSICAL_HOSTS.md`` evaluation.

Stdlib only (Python 3.10+). For every configured endpoint it measures:

* health (``/v1/health``, falling back to ``/health``),
* RTT: median and p95 over five health probes,
* streaming sessions: TTFT, inter-token latency (p50 / p95), decode tokens/s,
  end-to-end time,
* token-sequence identity against the **local** endpoint (position of the first
  mismatch, or ``None`` when the full output matches),
* optional multi-gateway failover: ``start_session`` on ``--gateway-a`` with
  ``stop_after_tokens``, then resume on ``--gateway-b``. Resume gap, replaced
  acknowledged tokens, duplicates and completeness are recorded.

Run class is derived from the endpoint hosts and, when supplied, from host
manifests (``--manifest name=path`` JSON from ``colab_worker.py --check-env``).
A run where every endpoint is loopback is labelled **single-host loopback** and
is never presented as multi-host evidence. Failed probes and sessions are kept
as results with their error text.

Examples (tailnet addresses; loopback endpoints would be labelled single-host)::

    export SWARM_INFERENCE_CLIENT_TOKEN=...      # client token, never on argv
    python3 deploy/multi_host_bench.py \\
        --local-endpoint http://100.64.0.1:8901 \\
        --remote-endpoint http://100.64.0.5:8901 \\
        --model inkling-mini --prompts prompts.txt --repeats 3 --out results/run1
"""

from __future__ import annotations

import argparse
import datetime as _dt
import ipaddress
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from swarm_inference.client import InferenceClient  # noqa: E402
from swarm_inference.transport import TransportError, request_json, stream_ndjson  # noqa: E402

__all__ = [
    "RUN_CLASS_LABELS",
    "classify_run",
    "describe_endpoint",
    "failover_session",
    "first_mismatch",
    "format_markdown",
    "main",
    "percentile",
    "probe_rtt",
    "run_benchmark",
    "timed_session",
]

SCHEMA = "swarm-inference/multi-host-bench/v1"
DEFAULT_TOKEN_ENV = "SWARM_INFERENCE_CLIENT_TOKEN"
RTT_PROBES = 5

RUN_CLASS_LABELS = {
    "multi-host": "MULTI-HOST",
    "single-host-loopback": "SINGLE-HOST LOOPBACK",
    "single-host-private": "SINGLE-HOST (same non-loopback host)",
    "mixed-unverified": "MIXED / UNVERIFIED",
}


# ---------------------------------------------------------------------------
# Statistics and identity
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile. Returns ``None`` for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100.0 * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


def _median(values: Sequence[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def first_mismatch(reference: Sequence[int] | None, candidate: Sequence[int]) -> int | None:
    """Return the first differing position, or ``None`` when the sequences match exactly."""
    if reference is None:
        return None
    for index, (a, b) in enumerate(zip(reference, candidate)):
        if a != b:
            return index
    if len(reference) != len(candidate):
        return min(len(reference), len(candidate))
    return None


def _identity_status(reference: Sequence[int] | None, mismatch: int | None, candidate: Sequence[int]) -> str:
    if not reference:
        return "no_reference"
    if not candidate:
        return "no_output"
    return "exact" if mismatch is None else "mismatch"


# ---------------------------------------------------------------------------
# Host classification
# ---------------------------------------------------------------------------


def describe_endpoint(endpoint: str) -> dict[str, Any]:
    """Return ``{"host": str, "loopback": bool}`` for an endpoint URL."""
    if endpoint.startswith("unix://"):
        return {"host": "unix-socket", "loopback": True}
    host = urlsplit(endpoint).hostname or ""
    loopback = host == "localhost" or host.endswith(".localhost")
    try:
        loopback = loopback or ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    return {"host": host, "loopback": loopback}


def classify_run(
    hosts: dict[str, dict[str, Any]],
    manifests: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Return ``(run_class, reason)`` for the endpoint set.

    * ``multi-host``: at least two distinct non-loopback hosts, and manifests
      (when given) report distinct hostnames.
    * ``single-host-loopback``: every endpoint is loopback.
    * ``single-host-private``: non-loopback endpoints, but only one host.
    * ``mixed-unverified``: some endpoints are loopback and some are not.
    """
    loopback = [name for name, info in hosts.items() if info["loopback"]]
    remote = [name for name, info in hosts.items() if not info["loopback"]]
    if loopback and not remote:
        return "single-host-loopback", "every endpoint resolves to loopback; not multi-host evidence"
    if loopback:
        return "mixed-unverified", f"loopback endpoints {sorted(loopback)} mixed with remote {sorted(remote)}"
    distinct = {hosts[name]["host"] for name in remote}
    if len(distinct) < 2:
        return "single-host-private", "all endpoints share one non-loopback host"
    if manifests:
        names = [n for n in remote if n in manifests]
        hostnames = {str(manifests[n].get("hostname", "")) for n in names}
        if len(names) >= 2 and len(hostnames) < len(names):
            return "single-host-private", "manifests report the same hostname for distinct endpoints"
    return "multi-host", f"{len(distinct)} distinct non-loopback hosts"


# ---------------------------------------------------------------------------
# Probes and sessions
# ---------------------------------------------------------------------------


def _health_once(endpoint: str, token: str | None, timeout: float) -> tuple[bool, float, str | None]:
    started = time.monotonic()
    try:
        status, _ = request_json(endpoint, "GET", "/v1/health", token=token, timeout=timeout)
        if status != 200:
            status, _ = request_json(endpoint, "GET", "/health", token=token, timeout=timeout)
        elapsed = (time.monotonic() - started) * 1000.0
        return status == 200, elapsed, None if status == 200 else f"health returned {status}"
    except TransportError as exc:
        return False, (time.monotonic() - started) * 1000.0, str(exc)


def probe_rtt(endpoint: str, token: str | None, *, probes: int = RTT_PROBES, timeout: float = 5.0) -> dict[str, Any]:
    """Return median and p95 round-trip times over ``probes`` health probes."""
    samples: list[float] = []
    errors: list[str] = []
    for _ in range(probes):
        ok, elapsed, error = _health_once(endpoint, token, timeout)
        if ok:
            samples.append(elapsed)
        elif error:
            errors.append(error)
    return {
        "probes": probes,
        "ok": len(samples),
        "median_ms": _median(samples),
        "p95_ms": percentile(samples, 95),
        "samples_ms": [round(s, 3) for s in samples],
        "errors": errors,
    }


def timed_session(
    endpoint: str,
    token: str,
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Stream one session and time it. Errors are recorded, not raised."""
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "disconnect_policy": "continue",
        "protected": True,
    }
    record: dict[str, Any] = {
        "session_id": None,
        "reason": None,
        "token_ids": [],
        "ttft_ms": None,
        "itl_ms": [],
        "decode_tok_s": None,
        "e2e_ms": None,
        "error": None,
    }
    start = time.monotonic()
    first_at: float | None = None
    last_at: float | None = None
    done_at: float | None = None
    events = stream_ndjson(endpoint, "POST", "/v1/sessions", body, token=token, timeout=timeout)
    try:
        for event in events:
            kind = event.get("event")
            if kind == "started":
                record["session_id"] = str(event.get("session_id"))
            elif kind == "token":
                now = time.monotonic()
                if first_at is None:
                    first_at = now
                    record["ttft_ms"] = (now - start) * 1000.0
                elif last_at is not None:
                    record["itl_ms"].append((now - last_at) * 1000.0)
                last_at = now
                record["token_ids"].append(int(event["token_id"]))
            elif kind == "done":
                record["reason"] = str(event.get("reason"))
                done_at = time.monotonic()
                break
            elif kind == "error":
                record["error"] = str(event.get("error") or event.get("message") or "error event")
                break
    except TransportError as exc:
        record["error"] = str(exc)
    finally:
        events.close()
    end = done_at if done_at is not None else last_at
    if end is not None:
        record["e2e_ms"] = (end - start) * 1000.0
    count = len(record["token_ids"])
    if count >= 2 and first_at is not None and last_at is not None and last_at > first_at:
        record["decode_tok_s"] = (count - 1) / (last_at - first_at)
    record["tokens"] = count
    return record


def failover_session(
    gateway_a: str,
    gateway_b: str,
    token: str,
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    stop_after: int,
    reference: Sequence[int] | None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Start on ``gateway_a``, disconnect after ``stop_after`` tokens, resume on ``gateway_b``."""
    workdir = tempfile.mkdtemp(prefix="bench-failover-")
    record: dict[str, Any] = {
        "from": gateway_a,
        "to": gateway_b,
        "session_id": None,
        "stop_after": stop_after,
        "stopped_after_tokens": None,
        "resume_gap_ms": None,
        "resume_time_ms": None,
        "replaced_tokens": None,
        "duplicates_seen": None,
        "tokens_total": None,
        "complete": False,
        "reason": None,
        "first_mismatch_pos": None,
        "identity": "no_reference",
        "error": None,
    }
    try:
        client = InferenceClient(
            gateway_a, token=token, cursor_store_path=os.path.join(workdir, "cursor.json")
        )
        started = client.start_session(
            model, prompt, max_tokens=max_tokens, stop_after_tokens=stop_after
        )
        disconnected_at = time.monotonic()
        record["session_id"] = started.session_id
        record["stopped_after_tokens"] = len(started.tokens)
        resume_requested_at = time.monotonic()
        resumed = client.resume_session(started.session_id, endpoint=gateway_b, token=token)
        resume_ms = resumed.resume_time_ms
        record["resume_time_ms"] = resume_ms
        if resume_ms is not None:
            record["resume_gap_ms"] = (resume_requested_at - disconnected_at) * 1000.0 + resume_ms
        record["replaced_tokens"] = resumed.replaced_acked
        record["duplicates_seen"] = resumed.duplicates_seen
        record["reason"] = resumed.reason
        ids = [int(t["token_id"]) for t in resumed.tokens]
        record["tokens_total"] = len(ids)
        record["complete"] = (
            len(ids) == max_tokens and resumed.verify_contiguous() and resumed.reason == "completed"
        )
        mismatch = first_mismatch(reference, ids)
        record["first_mismatch_pos"] = mismatch
        record["identity"] = _identity_status(reference, mismatch, ids)
    except TransportError as exc:
        record["error"] = str(exc)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return record


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _summarise(
    name: str,
    rtt: dict[str, Any],
    health: dict[str, Any],
    sessions: list[dict[str, Any]],
) -> dict[str, Any]:
    ok = [s for s in sessions if not s["error"]]
    ttft = [s["ttft_ms"] for s in ok if s["ttft_ms"] is not None]
    gaps = [g for s in ok for g in s["itl_ms"]]
    decode = [s["decode_tok_s"] for s in ok if s["decode_tok_s"] is not None]
    e2e = [s["e2e_ms"] for s in ok if s["e2e_ms"] is not None]
    return {
        "endpoint": name,
        "health_ok": bool(health.get("ok")),
        "rtt_median_ms": rtt["median_ms"],
        "rtt_p95_ms": rtt["p95_ms"],
        "sessions": len(sessions),
        "session_errors": len(sessions) - len(ok),
        "ttft_median_ms": _median(ttft),
        "itl_p50_ms": percentile(gaps, 50),
        "itl_p95_ms": percentile(gaps, 95),
        "decode_tok_s_median": _median(decode),
        "e2e_median_ms": _median(e2e),
        "identity_mismatches": sum(1 for s in sessions if s["identity"] == "mismatch"),
    }


def run_benchmark(
    *,
    local_endpoint: str,
    remote_endpoint: str,
    model: str,
    token: str,
    prompts: Sequence[str] = ("hello",),
    repeats: int = 1,
    max_tokens: int = 16,
    gateway_a: str | None = None,
    gateway_b: str | None = None,
    failover_stop_after: int | None = None,
    timeout: float = 10.0,
    manifests: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the full benchmark and return the report dictionary.

    The local endpoint is the reference. Its first repeat for each prompt sets the
    expected token sequence for every other endpoint and session.
    """
    if repeats < 1 or max_tokens < 1 or not prompts:
        raise ValueError("repeats, max_tokens and prompts must be positive / non-empty")
    if (gateway_a is None) != (gateway_b is None):
        raise ValueError("failover needs both gateway_a and gateway_b")

    endpoints: OrderedDict[str, str] = OrderedDict()
    endpoints["local"] = local_endpoint
    endpoints["remote"] = remote_endpoint
    if gateway_a:
        endpoints["gateway-a"] = gateway_a
    if gateway_b:
        endpoints["gateway-b"] = gateway_b

    hosts = {name: describe_endpoint(ep) for name, ep in endpoints.items()}
    run_class, reason = classify_run(hosts, manifests)

    health: dict[str, Any] = {}
    rtt: dict[str, Any] = {}
    for name, ep in endpoints.items():
        ok, elapsed, error = _health_once(ep, token, timeout)
        health[name] = {"ok": ok, "latency_ms": round(elapsed, 3), "error": error}
        rtt[name] = probe_rtt(ep, token, probes=RTT_PROBES, timeout=min(timeout, 5.0))

    references: dict[int, list[int] | None] = {}
    sessions: list[dict[str, Any]] = []
    for name, ep in endpoints.items():
        for pi, prompt in enumerate(prompts):
            for repeat in range(repeats):
                rec = timed_session(ep, token, model, prompt, max_tokens, timeout=timeout)
                if name == "local" and repeat == 0:
                    references[pi] = list(rec["token_ids"]) if not rec["error"] else None
                ref = references.get(pi)
                mismatch = first_mismatch(ref, rec["token_ids"])
                rec.update(
                    endpoint=name,
                    prompt_index=pi,
                    repeat=repeat,
                    first_mismatch_pos=mismatch,
                    identity=_identity_status(ref, mismatch, rec["token_ids"]),
                )
                sessions.append(rec)

    failovers: list[dict[str, Any]] = []
    if gateway_a and gateway_b:
        stop_after = failover_stop_after or max(1, max_tokens // 2)
        for pi, prompt in enumerate(prompts):
            for repeat in range(repeats):
                rec = failover_session(
                    gateway_a, gateway_b, token, model, prompt, max_tokens,
                    stop_after=stop_after, reference=references.get(pi), timeout=timeout,
                )
                rec.update(prompt_index=pi, repeat=repeat)
                failovers.append(rec)

    summary = [
        _summarise(name, rtt[name], health[name], [s for s in sessions if s["endpoint"] == name])
        for name in endpoints
    ]
    return {
        "schema": SCHEMA,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "run_class": run_class,
        "run_class_reason": reason,
        "model": model,
        "prompts": len(prompts),
        "repeats": repeats,
        "max_tokens": max_tokens,
        "endpoints": {
            name: {"endpoint": ep, **hosts[name]} for name, ep in endpoints.items()
        },
        "manifests": {name: {k: m.get(k) for k in ("hostname", "platform_hint", "arch", "accelerator")}
                      for name, m in (manifests or {}).items()},
        "health": health,
        "rtt": rtt,
        "sessions": sessions,
        "failover": failovers,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def format_markdown(report: dict[str, Any]) -> str:
    """Render the report as Markdown with a run-class banner and comparison tables."""
    run_class = report["run_class"]
    label = RUN_CLASS_LABELS.get(run_class, run_class)
    if run_class == "multi-host":
        banner = f"> **Run class: {label}** — {report['run_class_reason']}."
    elif run_class == "single-host-loopback":
        banner = (f"> **Run class: {label}** — every endpoint is loopback. "
                  "This is NOT multi-host evidence.")
    else:
        banner = (f"> **Run class: {label}** — {report['run_class_reason']}. "
                  "Not counted as multi-host evidence.")
    lines = [
        "# Multi-host benchmark",
        "",
        banner,
        "",
        f"- Generated: {report['generated_at']}",
        f"- Model: `{report['model']}`, prompts: {report['prompts']}, repeats: {report['repeats']}, "
        f"max tokens: {report['max_tokens']}",
        "- Reference: `local` endpoint, repeat 0 of each prompt.",
        "",
        "## Endpoints",
        "",
        "| Endpoint | URL | Host | Loopback | Health | Hostname (manifest) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, info in report["endpoints"].items():
        health = report["health"][name]
        manifest = report.get("manifests", {}).get(name, {})
        lines.append(
            f"| {name} | `{info['endpoint']}` | {info['host']} | {'yes' if info['loopback'] else 'no'} | "
            f"{'ok' if health['ok'] else 'FAILED'} | {manifest.get('hostname') or '—'} |"
        )
    lines += [
        "",
        "## Comparison",
        "",
        "| Endpoint | RTT med (ms) | RTT p95 (ms) | TTFT med (ms) | ITL p50 (ms) | ITL p95 (ms) | "
        "Decode tok/s (med) | E2E med (ms) | Sessions | Errors | Identity mismatches |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["summary"]:
        lines.append(
            f"| {row['endpoint']} | {_fmt(row['rtt_median_ms'], 2)} | {_fmt(row['rtt_p95_ms'], 2)} | "
            f"{_fmt(row['ttft_median_ms'])} | {_fmt(row['itl_p50_ms'], 2)} | {_fmt(row['itl_p95_ms'], 2)} | "
            f"{_fmt(row['decode_tok_s_median'], 2)} | {_fmt(row['e2e_median_ms'])} | {row['sessions']} | "
            f"{row['session_errors']} | {row['identity_mismatches']} |"
        )
    lines += [
        "",
        "## Token identity vs local reference",
        "",
        "| Endpoint | Prompt | Repeat | Tokens | First mismatch pos | Identity | Error |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rec in report["sessions"]:
        lines.append(
            f"| {rec['endpoint']} | {rec['prompt_index']} | {rec['repeat']} | {rec['tokens']} | "
            f"{_fmt(rec['first_mismatch_pos'], 0) if rec['first_mismatch_pos'] is not None else 'None'} | "
            f"{rec['identity']} | {rec['error'] or '—'} |"
        )
    if report["failover"]:
        lines += [
            "",
            "## Multi-gateway failover",
            "",
            "| Prompt | Repeat | From → To | Stopped after | Resume gap (ms) | Replaced | Duplicates | "
            "Complete | Identity | Error |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for rec in report["failover"]:
            lines.append(
                f"| {rec['prompt_index']} | {rec['repeat']} | {rec['from']} → {rec['to']} | "
                f"{_fmt(rec['stopped_after_tokens'], 0)} | {_fmt(rec['resume_gap_ms'])} | "
                f"{_fmt(rec['replaced_tokens'], 0)} | {_fmt(rec['duplicates_seen'], 0)} | "
                f"{'yes' if rec['complete'] else 'no'} | {rec['identity']} | {rec['error'] or '—'} |"
            )
    lines += ["", "_Latencies are measured at the requesting host. Raw data is in report.json._", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_prompts(path: str | None) -> list[str]:
    if not path:
        return ["hello"]
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    prompts = [line for line in lines if line]
    if not prompts:
        raise ValueError(f"no prompts in {path}")
    return prompts


def _parse_manifests(values: Sequence[str]) -> dict[str, dict[str, Any]]:
    manifests: dict[str, dict[str, Any]] = {}
    for item in values:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"--manifest must be NAME=PATH, got {item!r}")
        manifests[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    return manifests


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="multi_host_bench.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--local-endpoint", required=True, help="reference endpoint (e.g. http://127.0.0.1:8901)")
    parser.add_argument("--remote-endpoint", required=True, help="second host endpoint over the private mesh")
    parser.add_argument("--gateway-a", help="failover origin gateway")
    parser.add_argument("--gateway-b", help="failover target gateway")
    parser.add_argument("--model", required=True)
    parser.add_argument("--token-env", default=DEFAULT_TOKEN_ENV,
                        help=f"env var holding the client token (default {DEFAULT_TOKEN_ENV})")
    parser.add_argument("--prompts", help="file with one prompt per line (default: 'hello')")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--failover-stop-after", type=int, help="tokens before the simulated disconnect")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--manifest", action="append", default=[],
                        help="NAME=PATH to a colab_worker --check-env JSON (names: local, remote, ...)")
    parser.add_argument("--out", help="directory for report.json and report.md")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns the process exit code."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    token = os.environ.get(args.token_env, "")
    if not token:
        print(f"multi_host_bench: {args.token_env} is not set (token is read from the environment only)",
              file=sys.stderr)
        return 2
    try:
        report = run_benchmark(
            local_endpoint=args.local_endpoint,
            remote_endpoint=args.remote_endpoint,
            model=args.model,
            token=token,
            prompts=_load_prompts(args.prompts),
            repeats=args.repeats,
            max_tokens=args.max_tokens,
            gateway_a=args.gateway_a,
            gateway_b=args.gateway_b,
            failover_stop_after=args.failover_stop_after,
            timeout=args.timeout,
            manifests=_parse_manifests(args.manifest),
        )
    except (ValueError, OSError) as exc:
        print(f"multi_host_bench: {exc}", file=sys.stderr)
        return 2
    markdown = format_markdown(report)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (out / "report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
