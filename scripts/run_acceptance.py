#!/usr/bin/env python3
"""Live multi-process acceptance run with real OS subprocesses.

Steps:
  1. Role boundary, offline self-swarm over UDS and HTTP, HTTP vs UDS latency.
  2. Private network isolation (net-alpha / net-beta) and live revocation.
  3. Landlord-free failover: SIGKILL worker, gateway and voter; resume on gateway 2.
  4. cancel / pause disconnect policies and quorum-loss refusal.

Prints a JSON report followed by a human-readable summary. Exits non-zero on
any failed check. Every child process is reaped and every temp socket removed.
"""

from __future__ import annotations

import json
import os
import secrets
import select
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_inference.auth import ROLE_CLIENT, ROLE_GATEWAY, NetworkAuthority  # noqa: E402
from swarm_inference.client import InferenceClient  # noqa: E402
from swarm_inference.journal import ReplicatedEpochJournal  # noqa: E402
from swarm_inference.provider import DeterministicMockEngine  # noqa: E402
from swarm_inference.sink import IdempotentToolSink  # noqa: E402
from swarm_inference.transport import TransportError, request_json  # noqa: E402

MODEL = "inkling-mini"
REVISION = "rev-acceptance"
PROMPT = "hello landlord-free swarm"
TOOL_AT = 6
MAX_TOKENS = 20
STOP_AFTER = 8

CHILDREN: list[subprocess.Popen] = []


def spawn(module: str, args: list[str], timeout: float = 20.0) -> tuple[subprocess.Popen, dict[str, Any]]:
    """Start ``python -m module args`` and wait for its JSON ready line."""
    proc = subprocess.Popen(
        [sys.executable, "-m", module, *args],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    CHILDREN.append(proc)
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    if not ready:
        sigkill(proc)
        raise RuntimeError(f"{module} did not become ready")
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"{module} exited before ready")
    return proc, json.loads(line)


def sigkill(proc: subprocess.Popen) -> None:
    """SIGKILL a child and reap it."""
    if proc.poll() is None:
        os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)
    if proc.stdout is not None and not proc.stdout.closed:
        proc.stdout.close()


def lsof(pid: int, *flags: str) -> list[str]:
    """Return lsof rows for a pid (empty if lsof is unavailable)."""
    if shutil.which("lsof") is None:
        return []
    out = subprocess.run(["lsof", "-Pan", "-p", str(pid), *flags],
                         capture_output=True, text=True, check=False).stdout
    return [line for line in out.splitlines()[1:] if line.strip()]


class Cluster:
    """Real voter, provider and gateway subprocesses for one private network."""

    def __init__(self, tmp: Path, name: str, *, voters: int, providers: int,
                 gateways: int, step_delay_s: float) -> None:
        self.tmp = tmp
        self.name = name
        self.network = name
        self.secret_hex = secrets.token_hex(32)
        self.auth = NetworkAuthority(self.network, bytes.fromhex(self.secret_hex))
        self.sink_db = str(tmp / f"{name}-sink.sqlite")
        self.revocation_file = str(tmp / f"{name}-revocations.jsonl")
        self.voter_procs: dict[int, subprocess.Popen] = {}
        self.voter_eps = [f"unix://{tmp / f'{name}-voter{i}.sock'}" for i in range(voters)]
        self.provider_procs: dict[str, subprocess.Popen] = {}
        self.provider_eps: dict[str, str] = {}
        self.gateway_procs: dict[str, subprocess.Popen] = {}
        self.gateway_eps: dict[str, str] = {}
        for i in range(voters):
            self._start_voter(i)
        for i in range(providers):
            pname = f"{name}-worker{i + 1}"
            proc, info = spawn("swarm_inference.provider", [
                "--endpoint", "http://127.0.0.1:0", "--provider-id", pname,
                "--mode", "private", "--model", f"{MODEL}={REVISION}",
                "--network-id", self.network, "--secret-hex", self.secret_hex,
                "--step-delay-s", str(step_delay_s),
            ])
            self.provider_procs[pname] = proc
            self.provider_eps[pname] = info["endpoint"]
        for i in range(gateways):
            self._start_gateway(f"{name}-gateway{i + 1}")

    def _start_voter(self, i: int) -> None:
        proc, _ = spawn("swarm_inference.journal", [
            "--db", str(self.tmp / f"{self.name}-voter{i}.db"),
            "--endpoint", self.voter_eps[i], "--voter-id", f"{self.name}-voter{i + 1}",
            "--network-id", self.network, "--secret-hex", self.secret_hex,
        ])
        self.voter_procs[i] = proc

    def _start_gateway(self, gname: str) -> None:
        args = ["--endpoint", "http://127.0.0.1:0", "--gateway-id", gname,
                "--network-id", self.network, "--secret-hex", self.secret_hex,
                "--sink-db", self.sink_db, "--revocation-file", self.revocation_file]
        for ep in self.voter_eps:
            args += ["--voter", ep]
        for ep in self.provider_eps.values():
            args += ["--provider", ep]
        proc, info = spawn("swarm_inference.gateway", args)
        self.gateway_procs[gname] = proc
        self.gateway_eps[gname] = info["endpoint"]

    def client_token(self, models: list[str] | None = None) -> str:
        return self.auth.issue_token(subject="acceptance", role=ROLE_CLIENT,
                                     allowed_models=models or [MODEL])

    def gateway_token(self) -> str:
        return self.auth.issue_token(subject="acceptance-ops", role=ROLE_GATEWAY)

    def journal(self) -> ReplicatedEpochJournal:
        return ReplicatedEpochJournal(self.voter_eps, token=self.gateway_token(), timeout=2.0)

    def provider_steps(self, pname: str) -> int:
        _, health = request_json(self.provider_eps[pname], "GET", "/health")
        return int(health["total_steps_executed"])

    def close(self) -> None:
        for proc in [*self.gateway_procs.values(), *self.provider_procs.values(),
                     *self.voter_procs.values()]:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    sigkill(proc)
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()


def reference(max_tokens: int, tool_at: int | None) -> list[str]:
    engine = DeterministicMockEngine({MODEL: REVISION})
    return [engine.token(MODEL, PROMPT, p, tool_at_pos=tool_at).token_text for p in range(max_tokens)]


class Report:
    """Collects named checks and their outcomes."""

    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.data: dict[str, Any] = {}

    def check(self, name: str, ok: bool, detail: Any = None) -> None:
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})

    @property
    def passed(self) -> bool:
        return all(c["ok"] for c in self.checks)


def step1_offline(report: Report, tmp: Path) -> None:
    uds_ep = f"unix://{tmp / 'self-swarm.sock'}"
    local_uds, _ = spawn("swarm_inference.provider", [
        "--endpoint", uds_ep, "--provider-id", "self-uds", "--mode", "local",
        "--model", f"{MODEL}={REVISION}"])
    local_http, info_http = spawn("swarm_inference.provider", [
        "--endpoint", "http://127.0.0.1:0", "--provider-id", "self-http", "--mode", "local",
        "--model", f"{MODEL}={REVISION}"])

    script = (
        "import sys,time;sys.path.insert(0,%r);"
        "from swarm_inference.client import InferenceClient as C;"
        "c=C(%r);c.health();c.list_models();c.infer_local(%r,'offline',max_tokens=4);"
        "print('READY',flush=True);time.sleep(2.5)"
    ) % (str(ROOT), uds_ep, MODEL)
    client_proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    CHILDREN.append(client_proc)
    try:
        client_proc.stdout.readline()
        listening = lsof(client_proc.pid, "-iTCP", "-sTCP:LISTEN")
        external = [r for r in lsof(client_proc.pid, "-iTCP")
                    if "127.0.0.1" not in r and "[::1]" not in r and "localhost" not in r]
    finally:
        sigkill(client_proc)
    report.check("client_listening_sockets_zero", not listening if shutil.which("lsof") else True,
                 {"lsof_available": shutil.which("lsof") is not None, "rows": listening})
    report.check("client_external_connections_zero", not external if shutil.which("lsof") else True,
                 {"rows": external})

    uds_client = InferenceClient(uds_ep)
    http_client = InferenceClient(info_http["endpoint"])
    uds_t = uds_client.infer_local(MODEL, "offline", max_tokens=4)
    http_t = http_client.infer_local(MODEL, "offline", max_tokens=4)
    report.check("offline_uds_http_token_parity",
                 [t["token_text"] for t in uds_t] == [t["token_text"] for t in http_t])

    def latency(endpoint: str) -> list[float]:
        samples = []
        for _ in range(20):
            start = time.perf_counter()
            status, _ = request_json(endpoint, "POST", "/v1/step",
                                     {"model": MODEL, "pos": 0, "prompt": "bench"})
            samples.append((time.perf_counter() - start) * 1000.0)
            if status != 200:
                raise RuntimeError(f"benchmark request failed: {status}")
        return samples

    uds_lat = latency(uds_ep)
    http_lat = latency(info_http["endpoint"])
    report.data["latency_ms"] = {
        "uds_median": round(statistics.median(uds_lat), 3),
        "http_median": round(statistics.median(http_lat), 3),
        "uds_p95": round(sorted(uds_lat)[18], 3),
        "http_p95": round(sorted(http_lat)[18], 3),
        "requests": 20,
    }

    try:
        status, payload = request_json(uds_ep, "POST", "/v1/step",
                                       {"model": "absent-model", "pos": 0, "prompt": "x"})
        report.check("missing_model_weights_unavailable",
                     status == 404 and payload.get("error") == "weights_unavailable"
                     and payload.get("offline") is True, payload)
    finally:
        for proc in (local_uds, local_http):
            sigkill(proc)
        if os.path.exists(tmp / "self-swarm.sock"):
            os.unlink(tmp / "self-swarm.sock")


def step2_isolation(report: Report, tmp: Path) -> None:
    alpha = Cluster(tmp, "net-alpha", voters=3, providers=1, gateways=1, step_delay_s=0.0)
    beta = Cluster(tmp, "net-beta", voters=3, providers=1, gateways=1, step_delay_s=0.0)
    try:
        a_gw = alpha.gateway_eps["net-alpha-gateway1"]
        b_gw = beta.gateway_eps["net-beta-gateway1"]
        a_tok = alpha.client_token()
        b_tok = beta.client_token()
        ra = InferenceClient(a_gw, token=a_tok).start_session(MODEL, "iso", max_tokens=3)
        rb = InferenceClient(b_gw, token=b_tok).start_session(MODEL, "iso", max_tokens=3)
        report.check("both_networks_serve_same_alias", ra.reason == "completed" and rb.reason == "completed")

        status, payload = request_json(beta.provider_eps["net-beta-worker1"], "GET",
                                       "/v1/models", token=a_tok)
        report.check("cross_network_token_rejected", status == 401, payload)
        status, payload = request_json(alpha.provider_eps["net-alpha-worker1"], "POST", "/v1/step",
                                       {"model": MODEL, "pos": 0, "prompt": "x"}, token=a_tok)
        report.check("client_cannot_invoke_provider", status == 401, payload)
        status, _ = request_json(a_gw, "GET", "/v1/peers", token=a_tok)
        report.check("client_cannot_enumerate_peers", status == 404, status)

        scoped = alpha.auth.issue_token(subject="scoped", role=ROLE_CLIENT, allowed_models=["other"])
        try:
            InferenceClient(a_gw, token=scoped).start_session(MODEL, "x", max_tokens=2)
            scoped_ok = False
        except TransportError as exc:
            scoped_ok = exc.status == 403
        report.check("model_scoped_token_rejected", scoped_ok)

        held = InferenceClient(a_gw, token=a_tok, cursor_store_path=tmp / "revoke-cursor.json")
        started = held.start_session(MODEL, "revoke", max_tokens=10,
                                     disconnect_policy="pause", stop_after_tokens=2)
        status, _ = request_json(a_gw, "POST", "/v1/admin/revoke", {"token": a_tok},
                                 token=alpha.gateway_token())
        report.check("revocation_accepted", status == 200)
        blocked_new = False
        try:
            InferenceClient(a_gw, token=a_tok).start_session(MODEL, "after", max_tokens=2)
        except TransportError as exc:
            blocked_new = exc.status == 401
        blocked_resume = False
        try:
            InferenceClient(a_gw, token=a_tok).resume_session(started.session_id)
        except TransportError as exc:
            blocked_resume = exc.status == 401
        report.check("revocation_blocks_new_session", blocked_new)
        report.check("revocation_blocks_resume", blocked_resume)
    finally:
        alpha.close()
        beta.close()


def step3_failover(report: Report, tmp: Path) -> None:
    cluster = Cluster(tmp, "landlord", voters=3, providers=2, gateways=2, step_delay_s=0.05)
    try:
        cursor = tmp / "failover-cursor.json"
        token = cluster.client_token()
        gw1 = cluster.gateway_eps["landlord-gateway1"]
        gw2 = cluster.gateway_eps["landlord-gateway2"]

        c1 = InferenceClient(gw1, token=token, cursor_store_path=cursor)
        first = c1.start_session(MODEL, PROMPT, max_tokens=MAX_TOKENS,
                                 disconnect_policy="continue", tool_at_pos=TOOL_AT,
                                 stop_after_tokens=STOP_AFTER)
        report.check("client_closed_at_token_8", first.closed_early and len(first.tokens) == STOP_AFTER,
                     {"tokens_before_close": len(first.tokens)})
        del c1
        time.sleep(0.3)

        cluster.provider_procs["landlord-worker1"].send_signal(signal.SIGKILL)
        cluster.provider_procs["landlord-worker1"].wait(timeout=10)
        sigkill(cluster.gateway_procs["landlord-gateway1"])
        sigkill(cluster.voter_procs[0])
        report.data["sigkilled"] = ["landlord-worker1", "landlord-gateway1", "landlord-voter1"]

        c2 = InferenceClient(gw2, token=token, cursor_store_path=cursor)
        resumed = c2.resume_session(first.session_id, endpoint=gw2)

        sink = IdempotentToolSink(cluster.sink_db)
        try:
            tool_effects = sink.effect_count(first.session_id)
        finally:
            sink.close()

        expected = reference(MAX_TOKENS, TOOL_AT)
        report.data["failover"] = {
            "session_id": first.session_id,
            "transcript_tokens": len(resumed.tokens),
            "replaced_acked_tokens": resumed.replaced_acked,
            "duplicate_deliveries": resumed.duplicates_seen,
            "tool_effects": tool_effects,
            "new_epoch": resumed.epoch,
            "resume_time_ms": round(resumed.resume_time_ms or -1.0, 3),
            "reason": resumed.reason,
        }
        report.check("transcript_20_of_20", len(resumed.tokens) == MAX_TOKENS)
        report.check("transcript_matches_reference", resumed.text() == expected)
        report.check("contiguous_positions", resumed.verify_contiguous())
        report.check("zero_replaced_acknowledged", resumed.replaced_acked == 0)
        report.check("zero_duplicates", resumed.duplicates_seen == 0)
        report.check("exactly_one_tool_effect", tool_effects == 1, tool_effects)
        report.check("new_epoch_at_least_2", (resumed.epoch or 0) >= 2, resumed.epoch)
        report.check("resume_time_measured", resumed.resume_time_ms is not None)
    finally:
        cluster.close()


def step4_policies_and_quorum(report: Report, tmp: Path) -> None:
    cluster = Cluster(tmp, "policy", voters=3, providers=1, gateways=1, step_delay_s=0.05)
    try:
        token = cluster.client_token()
        gw = cluster.gateway_eps["policy-gateway1"]

        cancelled = InferenceClient(gw, token=token).start_session(
            MODEL, PROMPT, max_tokens=50, disconnect_policy="cancel", stop_after_tokens=3)
        time.sleep(0.6)
        s_before = cluster.provider_steps("policy-worker1")
        time.sleep(1.0)
        s_after = cluster.provider_steps("policy-worker1")
        report.data["cancel"] = {"steps_before": s_before, "steps_after": s_after}
        report.check("cancel_zero_orphaned_steps", s_before == s_after)

        paused = InferenceClient(gw, token=token, cursor_store_path=tmp / "pause-cursor.json").start_session(
            MODEL, PROMPT, max_tokens=12, disconnect_policy="pause", stop_after_tokens=3)
        time.sleep(0.6)
        p_before = cluster.provider_steps("policy-worker1")
        time.sleep(0.8)
        p_after = cluster.provider_steps("policy-worker1")
        resumed = InferenceClient(gw, token=token, cursor_store_path=tmp / "pause-cursor.json").resume_session(
            paused.session_id, endpoint=gw)
        report.data["pause"] = {"steps_frozen": p_before == p_after,
                                "resumed_tokens": len(resumed.tokens)}
        report.check("pause_freezes_compute", p_before == p_after)
        report.check("pause_resume_completes", resumed.reason == "completed"
                     and resumed.text() == reference(12, None))

        cluster.voter_procs[0].send_signal(signal.SIGKILL)
        cluster.voter_procs[1].send_signal(signal.SIGKILL)
        cluster.voter_procs[0].wait(timeout=10)
        cluster.voter_procs[1].wait(timeout=10)
        refusal = None
        try:
            InferenceClient(gw, token=token).start_session(MODEL, "quorum", max_tokens=3)
        except TransportError as exc:
            refusal = {"status": exc.status, "payload": exc.payload}
        report.check("quorum_loss_refused",
                     refusal is not None and refusal["status"] == 503
                     and refusal["payload"].get("error") == "quorum_unavailable", refusal)
        cluster._start_voter(0)
        restored = InferenceClient(gw, token=token).start_session(MODEL, "restored", max_tokens=3)
        report.check("quorum_restored_after_one_voter_restart", restored.reason == "completed")
    finally:
        cluster.close()


def main() -> int:
    report = Report()
    tmp = Path(tempfile.mkdtemp(prefix="swarm-accept-"))
    started = time.time()
    try:
        step1_offline(report, tmp)
        step2_isolation(report, tmp)
        step3_failover(report, tmp)
        step4_policies_and_quorum(report, tmp)
    except Exception as exc:  # noqa: BLE001 - report and fail
        report.check("run_completed", False, repr(exc))
    finally:
        for proc in CHILDREN:
            if proc.poll() is None:
                sigkill(proc)
        shutil.rmtree(tmp, ignore_errors=True)
    summary = {
        "passed": report.passed,
        "checks_total": len(report.checks),
        "checks_failed": [c["name"] for c in report.checks if not c["ok"]],
        "duration_s": round(time.time() - started, 2),
        "data": report.data,
        "checks": report.checks,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    print()
    print("Acceptance:", "PASS" if report.passed else "FAIL")
    for check in report.checks:
        print(f"  [{'ok' if check['ok'] else 'FAIL'}] {check['name']}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
