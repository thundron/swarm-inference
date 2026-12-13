#!/usr/bin/env python3
"""3-Continent Multi-Region Real-WAN Benchmark Orchestrator over Public HyperDHT.

Connects:
  - Local Mac (EU, Apple Silicon Metal, Gemma 2 9B Q4_K_M + DoomSwarm arm64)
  - 2 GCP EU VMs  (europe-west3-a, Frankfurt)
  - 2 GCP US VMs  (us-east1-b, South Carolina)
  - 2 GCP Asia VMs (asia-northeast1-a, Tokyo)
  - Optional live Google Colab Tesla T4 CUDA VM (Gemma 2 9B Q4_K_M)

All service traffic flows strictly over public HyperDHT (Noise E2E encrypted,
zero open inbound service ports). All output JSON is sanitized (no keys,
secrets, IPs, hostnames, or local home paths).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import platform
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from swarm_inference.auth import NetworkAuthority, ROLE_CLIENT, ROLE_GATEWAY  # noqa: E402
from swarm_inference.client import InferenceClient  # noqa: E402
from swarm_inference.llama_engine import LlamaServerEngine, LlamaServerProcess  # noqa: E402
from swarm_inference.transport import request_json  # noqa: E402

DEFAULT_DOOM_REPO = REPO_ROOT.parent / "doom-distributed-rendering"
BEEFY_PROMPT = (
    "You are reviewing the architecture of a peer-to-peer interactive serving system that executes "
    "stateful workloads across heterogeneous consumer GPUs and cloud nodes over a wide-area network. "
    "The design splits session state into two tiers: a tiny append-only command or committed-token log "
    "fenced by monotonically increasing authority epochs, and large derived execution caches such as "
    "GPU key-value caches or rendered framebuffers that are treated as disposable local accelerators. "
    "Every external acknowledgement is durable once committed by a quorum of lightweight voters, while "
    "a client keeps only a compact cursor recording the highest acknowledged sequence number and "
    "switches gateways without losing acknowledged output when an active worker crashes or disconnects. "
    "Suppose a deployment spans both Apple Silicon laptops running Metal and remote Linux servers "
    "running CUDA over links with 50 to 400 millisecond round-trip times. "
    "Write a concise technical analysis covering: (1) why placing synchronous quorum voters across "
    "high-RTT links degrades per-token throughput compared to locality-aligned voter placement, "
    "(2) why cross-architecture floating-point differences require logging committed token IDs rather "
    "than relying on prompt replay alone, and (3) when warm-spare pre-staging improves failover tail latency."
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    ordered = sorted(vals)
    idx = max(0, min(len(ordered) - 1, int((pct / 100.0) * len(ordered) + 0.999999) - 1))
    return round(float(ordered[idx]), 2)


def _wait_ready_json(proc: subprocess.Popen[str], label: str, timeout_s: float = 60.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    assert proc.stdout is not None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"{label} exited early ({proc.returncode}): {err.strip()}")
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.05)
            continue
        line = line.strip()
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                if obj.get("ready"):
                    return obj
            except ValueError:
                pass
    raise TimeoutError(f"{label} did not print ready JSON within {timeout_s:.0f}s")


def _wait_health(endpoint: str, token: str | None = None, timeout_s: float = 45.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        for path in ("/v1/health", "/health"):
            try:
                st, body = request_json(endpoint, "GET", path, token=token, timeout=10.0)
                if st == 200:
                    return
                last_err = f"{path} HTTP {st}: {body}"
            except Exception as exc:
                last_err = str(exc)
        time.sleep(0.3)
    raise TimeoutError(f"{endpoint} health not ready: {last_err}")


def _kill_proc(proc: subprocess.Popen[Any] | None, sig: int = signal.SIGTERM) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(sig)
        proc.wait(timeout=5.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3.0)
        except Exception:
            pass


def _probe_rtt(endpoint: str, count: int = 8, token: str | None = None) -> dict[str, Any]:
    samples: list[float] = []
    retries = 0
    warm_t0 = time.perf_counter()
    health_path = None
    last_st = None
    for path in ("/v1/health", "/health"):
        for attempt in range(3):
            try:
                st, _ = request_json(endpoint, "GET", path, token=token, timeout=20.0)
                break
            except Exception:
                if attempt == 2:
                    raise
                retries += 1
                time.sleep(0.25)
        last_st = st
        if st == 200:
            health_path = path
            break
    warm_ms = (time.perf_counter() - warm_t0) * 1000.0
    if health_path is None:
        raise RuntimeError(f"warmup health failed: HTTP {last_st}")
    for _ in range(count):
        for attempt in range(3):
            t0 = time.perf_counter()
            try:
                st, _ = request_json(endpoint, "GET", health_path, token=token, timeout=15.0)
                dt = (time.perf_counter() - t0) * 1000.0
                break
            except Exception:
                if attempt == 2:
                    raise
                retries += 1
                time.sleep(0.25)
        if st != 200:
            raise RuntimeError(f"probe failed: HTTP {st}")
        samples.append(round(dt, 2))
    return {
        "warmup_ms": round(warm_ms, 2),
        "count": len(samples),
        "transient_retries": retries,
        "min_ms": round(min(samples), 2),
        "p50_ms": round(statistics.median(samples), 2),
        "p95_ms": _percentile(samples, 95),
        "max_ms": round(max(samples), 2),
    }


def _gcloud_ssh(project: str, node: str, zone: str, command: str, timeout_s: float = 180.0) -> str:
    res = subprocess.run(
        [
            "gcloud", "compute", "ssh", node,
            f"--project={project}", f"--zone={zone}", "--quiet",
            "--command", command,
        ],
        capture_output=True, text=True, timeout=timeout_s,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ssh {node} ({zone}) failed ({res.returncode}): {res.stderr.strip()}")
    return res.stdout


def _start_remote_gw(
    project: str,
    node: str,
    zone: str,
    *,
    tag: str,
    network_id: str,
    secret_hex: str,
    voters: list[str],
    providers: list[str],
) -> str:
    cmd_parts = [
        "python3", "/tmp/gcp_start_regional_gw.py",
        "--tag", tag,
        "--network-id", network_id,
        "--secret-hex", secret_hex,
    ]
    for v in voters:
        cmd_parts += ["--voter", v]
    for p in providers:
        cmd_parts += ["--provider", p]
    out = _gcloud_ssh(project, node, zone, " ".join(cmd_parts), timeout_s=90.0)
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            obj = json.loads(line)
            if obj.get("ready") and obj.get("gateway_key"):
                return str(obj["gateway_key"])
    raise RuntimeError(f"remote gateway {tag} on {node} returned no key: {out}")


def _probe_cloud_pair_rtt(
    project: str,
    src_node: str,
    src_zone: str,
    targets: dict[str, str],
    gw_token: str,
) -> dict[str, Any]:
    """Run a quick multi-target HyperDHT RTT probe from a GCP VM to peer regions."""
    payload = json.dumps({"targets": targets, "token": gw_token})
    py_one_liner = r"""
import json, os, pathlib, socket, statistics, subprocess, sys, time
sys.path.insert(0, "/opt/wan/work/swarm-inference")
from swarm_inference.transport import request_json

cfg = json.loads(sys.stdin.read())
targets = cfg["targets"]
tok = cfg["token"]
ports = {}
cmd = ["node", "/opt/wan/work/swarm-inference/deploy/dht_tunnel.mjs"]
for name, key in targets.items():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    ports[name] = p
    cmd += ["--forward", f"127.0.0.1:{p}={key}"]

env = os.environ.copy()
env["NODE_PATH"] = "/opt/wan/dht/node_modules"
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
try:
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        ln = proc.stdout.readline().strip()
        if ln.startswith("{") and json.loads(ln).get("ready"):
            break
    out = {}
    for name, p in ports.items():
        ep = f"http://127.0.0.1:{p}"
        samples = []
        retries = 0
        w0 = time.perf_counter()
        ok = False
        for path in ("/health", "/v1/health"):
            for att in range(3):
                try:
                    st, _ = request_json(ep, "GET", path, token=tok, timeout=15.0)
                    if st == 200:
                        ok = True
                        hp = path
                        break
                except Exception:
                    retries += 1
                    time.sleep(0.2)
            if ok:
                break
        warm_ms = (time.perf_counter() - w0) * 1000.0
        if not ok:
            out[name] = {"error": "unreachable"}
            continue
        for _ in range(6):
            for att in range(3):
                t0 = time.perf_counter()
                try:
                    st, _ = request_json(ep, "GET", hp, token=tok, timeout=15.0)
                    dt = (time.perf_counter() - t0) * 1000.0
                    if st == 200:
                        samples.append(round(dt, 2))
                        break
                except Exception:
                    retries += 1
                    time.sleep(0.2)
        out[name] = {
            "warmup_ms": round(warm_ms, 2),
            "p50_ms": round(statistics.median(samples), 2) if samples else None,
            "min_ms": round(min(samples), 2) if samples else None,
            "max_ms": round(max(samples), 2) if samples else None,
            "transient_retries": retries,
        }
    print(json.dumps(out), flush=True)
finally:
    proc.terminate()
    try: proc.wait(timeout=3)
    except Exception: proc.kill()
"""
    res = subprocess.run(
        [
            "gcloud", "compute", "ssh", src_node,
            f"--project={project}", f"--zone={src_zone}", "--quiet",
            "--command", f"python3 -c {shlex.quote(py_one_liner)}",
        ],
        input=payload, capture_output=True, text=True, timeout=120.0,
    )
    if res.returncode != 0:
        return {"error": res.stderr.strip()[:300]}
    for line in reversed(res.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    return {"error": "no json output"}


def _run_cloud_intra_doom(project: str, runner_node: str, zone: str, left_key: str, right_key: str) -> dict[str, Any]:
    """Run a 35 Hz paced 120-frame intra-region DoomSwarm split benchmark directly inside a GCP region."""
    script = f"""
set -e
TD=$(mktemp -d /tmp/doom-intra.XXXXXX)
trap 'rm -rf "$TD"' EXIT
echo '{left_key}' > "$TD/left.key"
echo '{right_key}' > "$TD/right.key"
cd /opt/wan/work/doom
MODE=split DHT_BOOTSTRAP=public STATE_DIR="$TD" \\
  DOOM_ENGINE=/opt/wan/work/doom/build/doom-worker \\
  DOOM_WAD=/opt/wan/work/doom/build/freedoom1.wad \\
  node session/bench.mjs --frames 120 --paced --output "$TD/out.json" >/dev/null 2>&1 || true
cat "$TD/out.json"
"""
    out = _gcloud_ssh(project, runner_node, zone, script, timeout_s=120.0)
    idx = out.find("{")
    if idx < 0:
        raise RuntimeError(f"no json from intra doom on {runner_node}: {out[:300]}")
    return json.loads(out[idx:])


def _run_session(endpoint: str, token: str, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    cli = InferenceClient(endpoint, token=token, timeout=180.0)
    t0 = time.perf_counter()
    res = cli.start_session(model, prompt, max_tokens=max_tokens, disconnect_policy="continue")
    total_ms = (time.perf_counter() - t0) * 1000.0
    tok_ids = [int(t["token_id"]) for t in res.tokens]
    return {
        "tokens": len(tok_ids),
        "total_ms": round(total_ms, 2),
        "tok_s": round(len(tok_ids) / max(total_ms / 1000.0, 1e-6), 2),
        "ms_per_tok": round(total_ms / max(len(tok_ids), 1), 2),
        "contiguous": res.verify_contiguous(),
        "reason": res.reason,
        "token_ids": tok_ids,
    }


def _first_mismatch(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full 3-continent GCP + Mac + Colab multi-region WAN benchmark")
    ap.add_argument("--nodes-json", type=pathlib.Path, required=True)
    ap.add_argument("--colab-json", type=pathlib.Path, required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--model-file", type=pathlib.Path, required=True)
    ap.add_argument("--llama-server-bin", type=pathlib.Path, required=True)
    ap.add_argument("--doom-repo", type=pathlib.Path, default=DEFAULT_DOOM_REPO)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args()

    nodes = json.loads(args.nodes_json.read_text(encoding="utf-8"))["nodes"]
    colab = json.loads(args.colab_json.read_text(encoding="utf-8"))
    secret_hex = str(colab["secret_hex"]).strip()
    network_id = str(colab.get("network_id", "wan-lab"))
    model_alias = str(colab.get("model_alias", "gemma-2-9b"))
    model_rev = str(colab.get("model_revision", "q4km-pinned"))
    colab_exp = colab["exposed"]

    authority = NetworkAuthority(network_id, bytes.fromhex(secret_hex))
    client_token = authority.issue_token(subject="mr-client", role=ROLE_CLIENT, ttl_s=7200)
    gw_token = authority.issue_token(subject="mr-gw", role=ROLE_GATEWAY, ttl_s=7200)

    node_modules = args.doom_repo / "node_modules"
    env_node = os.environ.copy()
    env_node["NODE_PATH"] = str(node_modules)
    env_py = os.environ.copy()
    env_py["PYTHONPATH"] = str(REPO_ROOT)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="gcp-mr-mac-"))
    slot_dir = tmpdir / "slots"
    slot_dir.mkdir(parents=True, exist_ok=True)

    procs: list[subprocess.Popen[Any]] = []
    llama_srv: LlamaServerProcess | None = None

    def spawn_py(cli_args: list[str], label: str) -> subprocess.Popen[str]:
        p = subprocess.Popen(
            [sys.executable, "-m", "swarm_inference.cli", *cli_args],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env_py,
        )
        procs.append(p)
        _wait_ready_json(p, label, timeout_s=30.0)
        return p

    try:
        # ------------------------------------------------------------------
        # 1. Start Mac High Power Metal llama-server + local voters + Mac provider
        # ------------------------------------------------------------------
        print("[1/5] Starting Mac Metal llama-server + local voters + HyperDHT mesh...", flush=True)
        p_mac_llama = _free_port()
        p_mac_v0, p_mac_v1, p_mac_v2 = _free_port(), _free_port(), _free_port()
        p_mac_prov = _free_port()

        llama_srv = LlamaServerProcess(
            args.model_file, binary=args.llama_server_bin,
            host="127.0.0.1", port=p_mac_llama,
            ctx_size=2048, n_gpu_layers=99, slot_save_path=slot_dir,
        )
        llama_srv.start(ready_timeout_s=60.0)

        mac_v0_ep = f"http://127.0.0.1:{p_mac_v0}"
        mac_v1_ep = f"http://127.0.0.1:{p_mac_v1}"
        mac_v2_ep = f"http://127.0.0.1:{p_mac_v2}"
        mac_prov_ep = f"http://127.0.0.1:{p_mac_prov}"

        mac_v0_proc = spawn_py(["voter", "--endpoint", mac_v0_ep, "--voter-id", "voter-mac-0",
                                "--db", str(tmpdir / "mv0.sqlite"), "--network-id", network_id, "--secret-hex", secret_hex], "mac-v0")
        mac_v1_proc = spawn_py(["voter", "--endpoint", mac_v1_ep, "--voter-id", "voter-mac-1",
                                "--db", str(tmpdir / "mv1.sqlite"), "--network-id", network_id, "--secret-hex", secret_hex], "mac-v1")
        mac_v2_proc = spawn_py(["voter", "--endpoint", mac_v2_ep, "--voter-id", "voter-mac-2",
                                "--db", str(tmpdir / "mv2.sqlite"), "--network-id", network_id, "--secret-hex", secret_hex], "mac-v2")
        mac_prov_proc = spawn_py([
            "provider", "--endpoint", mac_prov_ep, "--provider-id", "provider-mac-metal",
            "--mode", "private", "--model", f"{model_alias}={model_rev}",
            "--network-id", network_id, "--secret-hex", secret_hex,
            "--llama-server-url", llama_srv.base_url, "--llama-slot-id", "0", "--llama-timeout-s", "90",
        ], "mac-prov")

        # Forward all 6 GCP voters + Colab services AND expose Mac voter-0 + Mac Metal provider
        fwd_ports: dict[str, int] = {}
        tun_cmd = [
            "node", str(REPO_ROOT / "deploy" / "dht_tunnel.mjs"),
            "--expose", f"mac_v0=127.0.0.1:{p_mac_v0}",
            "--expose", f"mac_prov=127.0.0.1:{p_mac_prov}",
        ]
        for nname in ("mr-eu-1", "mr-eu-2", "mr-us-1", "mr-us-2", "mr-asia-1", "mr-asia-2"):
            port = _free_port()
            fwd_ports[f"{nname}_va"] = port
            tun_cmd += ["--forward", f"127.0.0.1:{port}={nodes[nname]['exposed']['voter_a']}"]
        for ckey in ("voter1", "provider", "gateway"):
            port = _free_port()
            fwd_ports[f"colab_{ckey}"] = port
            tun_cmd += ["--forward", f"127.0.0.1:{port}={colab_exp[ckey]}"]

        tun_proc = subprocess.Popen(tun_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env_node)
        procs.append(tun_proc)
        tun_info = _wait_ready_json(tun_proc, "mac-dht-mesh", timeout_s=60.0)
        mac_v0_key = tun_info["exposed"]["mac_v0"]
        mac_prov_key = tun_info["exposed"]["mac_prov"]

        ep = {k: f"http://127.0.0.1:{v}" for k, v in fwd_ports.items()}

        # ------------------------------------------------------------------
        # 2. Measure 3-Continent Real HyperDHT RTT Matrix (Mac->All + Cloud<->Cloud)
        # ------------------------------------------------------------------
        print("[2/5] Measuring 3-continent public HyperDHT RTT matrix (Mac + EU + US + Asia + Colab)...", flush=True)
        rtt_from_mac: dict[str, Any] = {}
        for label, key_ep, tok in [
            ("eu-1 (europe-west3-a)", ep["mr-eu-1_va"], gw_token),
            ("eu-2 (europe-west3-a)", ep["mr-eu-2_va"], gw_token),
            ("us-1 (us-east1-b)", ep["mr-us-1_va"], gw_token),
            ("us-2 (us-east1-b)", ep["mr-us-2_va"], gw_token),
            ("asia-1 (asia-northeast1-a)", ep["mr-asia-1_va"], gw_token),
            ("asia-2 (asia-northeast1-a)", ep["mr-asia-2_va"], gw_token),
            ("colab-t4 (gateway)", ep["colab_gateway"], client_token),
        ]:
            rtt_from_mac[label] = _probe_rtt(key_ep, count=8, token=tok)
            print(f"  Mac -> {label:28s}: p50={rtt_from_mac[label]['p50_ms']:6.2f} ms (p95={rtt_from_mac[label]['p95_ms']:6.2f} ms)", flush=True)

        # Cloud-to-cloud RTT probes in parallel!
        print("  Probing cloud-to-cloud intra/inter-region HyperDHT RTTs in parallel...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_eu = ex.submit(
                _probe_cloud_pair_rtt, args.project, "mr-eu-1", "europe-west3-a",
                {
                    "eu-2": nodes["mr-eu-2"]["exposed"]["voter_a"],
                    "us-1": nodes["mr-us-1"]["exposed"]["voter_a"],
                    "asia-1": nodes["mr-asia-1"]["exposed"]["voter_a"],
                    "colab-t4": colab_exp["voter1"],
                },
                gw_token,
            )
            f_us = ex.submit(
                _probe_cloud_pair_rtt, args.project, "mr-us-1", "us-east1-b",
                {
                    "us-2": nodes["mr-us-2"]["exposed"]["voter_a"],
                    "asia-1": nodes["mr-asia-1"]["exposed"]["voter_a"],
                    "colab-t4": colab_exp["voter1"],
                },
                gw_token,
            )
            f_asia = ex.submit(
                _probe_cloud_pair_rtt, args.project, "mr-asia-1", "asia-northeast1-a",
                {
                    "asia-2": nodes["mr-asia-2"]["exposed"]["voter_a"],
                    "colab-t4": colab_exp["voter1"],
                },
                gw_token,
            )
            rtt_cloud = {
                "from_eu_1": f_eu.result(),
                "from_us_1": f_us.result(),
                "from_asia_1": f_asia.result(),
            }
        print(f"  Cloud-to-cloud RTTs: {json.dumps({k: {kk: vv.get('p50_ms') for kk, vv in v.items() if isinstance(vv, dict)} for k, v in rtt_cloud.items()})}", flush=True)

        # ------------------------------------------------------------------
        # 3. Start Regional Cloud Gateways (EU, US, Asia) in parallel + Mac Gateways
        # ------------------------------------------------------------------
        print("[3/5] Launching regional cloud Gateways (EU, US, Asia) + local Mac Gateways...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            f_gw_eu = ex.submit(
                _start_remote_gw, args.project, "mr-eu-1", "europe-west3-a",
                tag="gw-eu-aligned", network_id=network_id, secret_hex=secret_hex,
                voters=["local:8701", f"dht:{nodes['mr-eu-2']['exposed']['voter_a']}", f"dht:{mac_v0_key}"],
                providers=[f"dht:{mac_prov_key}"],
            )
            f_gw_us_cuda = ex.submit(
                _start_remote_gw, args.project, "mr-us-1", "us-east1-b",
                tag="gw-us-aligned-cuda", network_id=network_id, secret_hex=secret_hex,
                voters=["local:8701", f"dht:{nodes['mr-us-2']['exposed']['voter_a']}", f"dht:{nodes['mr-us-2']['exposed']['voter_b']}"],
                providers=[f"dht:{colab_exp['provider']}"],
            )
            f_gw_us_tricon = ex.submit(
                _start_remote_gw, args.project, "mr-us-1", "us-east1-b",
                tag="gw-us-tricon-failover", network_id=network_id, secret_hex=secret_hex,
                voters=[f"dht:{nodes['mr-eu-1']['exposed']['voter_a']}", "local:8701", f"dht:{nodes['mr-asia-1']['exposed']['voter_a']}"],
                providers=[f"dht:{colab_exp['provider']}"],
            )
            f_gw_asia_det = ex.submit(
                _start_remote_gw, args.project, "mr-asia-1", "asia-northeast1-a",
                tag="gw-asia-aligned-det", network_id=network_id, secret_hex=secret_hex,
                voters=["local:8701", f"dht:{nodes['mr-asia-2']['exposed']['voter_a']}", f"dht:{nodes['mr-asia-2']['exposed']['voter_b']}"],
                providers=["local:8802"],
            )
            f_gw_asia_cuda = ex.submit(
                _start_remote_gw, args.project, "mr-asia-1", "asia-northeast1-a",
                tag="gw-asia-aligned-cuda", network_id=network_id, secret_hex=secret_hex,
                voters=["local:8701", f"dht:{nodes['mr-asia-2']['exposed']['voter_a']}", f"dht:{nodes['mr-asia-2']['exposed']['voter_b']}"],
                providers=[f"dht:{colab_exp['provider']}"],
            )
            remote_gw_keys = {
                "gw_eu_aligned": f_gw_eu.result(),
                "gw_us_aligned_cuda": f_gw_us_cuda.result(),
                "gw_us_tricon_failover": f_gw_us_tricon.result(),
                "gw_asia_aligned_det": f_gw_asia_det.result(),
                "gw_asia_aligned_cuda": f_gw_asia_cuda.result(),
            }

        # Forward all 5 remote regional gateways to Mac loopback
        rgw_ports: dict[str, int] = {}
        rgw_cmd = ["node", str(REPO_ROOT / "deploy" / "dht_tunnel.mjs")]
        for name, key in remote_gw_keys.items():
            port = _free_port()
            rgw_ports[name] = port
            rgw_cmd += ["--forward", f"127.0.0.1:{port}={key}"]
        rgw_tun = subprocess.Popen(rgw_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env_node)
        procs.append(rgw_tun)
        _wait_ready_json(rgw_tun, "mac-rgw-fwd", timeout_s=60.0)
        rgw_ep = {k: f"http://127.0.0.1:{v}" for k, v in rgw_ports.items()}

        # Local Mac Gateways for every quorum placement!
        mac_gws: dict[str, tuple[str, subprocess.Popen[str]]] = {}
        gw_specs = {
            "m1_same_host_mac": [mac_v0_ep, mac_v1_ep, mac_v2_ep],
            "m2_same_region_eu": [mac_v0_ep, ep["mr-eu-1_va"], ep["mr-eu-2_va"]],
            "m6_eu_gpu_us_quorum": [mac_v0_ep, ep["mr-us-1_va"], ep["mr-us-2_va"]],
            "m7_eu_gpu_asia_quorum": [mac_v0_ep, ep["mr-asia-1_va"], ep["mr-asia-2_va"]],
            "m8_tri_continent_quorum": [ep["mr-eu-1_va"], ep["mr-us-1_va"], ep["mr-asia-1_va"]],
        }
        for tag, voters in gw_specs.items():
            p = _free_port()
            gep = f"http://127.0.0.1:{p}"
            gcmd = [
                "gateway", "--endpoint", gep, "--gateway-id", tag,
                "--network-id", network_id, "--secret-hex", secret_hex,
                "--provider", mac_prov_ep,
                "--sink-db", str(tmpdir / f"{tag}.sqlite"),
                "--probe-timeout-s", "15", "--step-timeout-s", "90", "--voter-timeout-s", "20",
                "--request-timeout-s", "120",
            ]
            for v in voters:
                gcmd += ["--voter", v]
            gproc = spawn_py(gcmd, tag)
            _wait_health(gep)
            mac_gws[tag] = (gep, gproc)

        # Warmup Mac Metal + Colab CUDA
        metal_engine = LlamaServerEngine(llama_srv.base_url, models={model_alias: model_rev}, slot_id=0, timeout_s=90.0)
        prompt_tokens = len(metal_engine.tokenize(BEEFY_PROMPT, add_special=True))
        _run_session(mac_gws["m1_same_host_mac"][0], client_token, model_alias, "Hi", max_tokens=2)
        _run_session(ep["colab_gateway"], client_token, model_alias, "Hi", max_tokens=2)

        # ------------------------------------------------------------------
        # 4. Run FULL 10-Topology swarm-inference Matrix (241-token prompt!)
        # ------------------------------------------------------------------
        print(f"[4/5] Running FULL 10-topology swarm-inference matrix ({prompt_tokens}-tok prompt)...", flush=True)
        swarm_matrix: dict[str, Any] = {}

        def run_case(key: str, desc: str, gw_url: str, n_tok: int) -> dict[str, Any]:
            r = _run_session(gw_url, client_token, model_alias, BEEFY_PROMPT, max_tokens=n_tok)
            entry = {
                "description": desc,
                "max_tokens": n_tok,
                "tokens": r["tokens"],
                "total_ms": r["total_ms"],
                "tok_s": r["tok_s"],
                "ms_per_tok": r["ms_per_tok"],
                "contiguous": r["contiguous"],
                "reason": r["reason"],
            }
            swarm_matrix[key] = entry
            print(f"  {key:30s}: {entry['tok_s']:6.2f} tok/s ({entry['ms_per_tok']:6.1f} ms/tok, {entry['tokens']}/{n_tok} tok, {entry['reason']})", flush=True)
            return r

        r_m1 = run_case("m1_same_host_mac", "Mac(EU) client -> Mac GW -> Mac Metal + [Mac, Mac, Mac] quorum", mac_gws["m1_same_host_mac"][0], 64)
        run_case("m2_same_region_eu_local_gw", "Mac(EU) client -> Mac GW -> Mac Metal + [Mac, EU1, EU2] quorum", mac_gws["m2_same_region_eu"][0], 64)
        run_case("m3_same_region_eu_cloud_gw", "Mac(EU) client -> EU1(Frankfurt) GW -> Mac Metal + [EU1, EU2, Mac] quorum", rgw_ep["gw_eu_aligned"], 32)
        r_m4 = run_case("m4_remote_us_aligned_cuda", "Mac(EU) client -> US1(SC) GW -> Colab T4 CUDA + [US1, US2, US2b] same-region US quorum", rgw_ep["gw_us_aligned_cuda"], 64)
        run_case("m5a_remote_asia_aligned_det", "Mac(EU) client -> Asia1(Tokyo) GW -> Asia1 local det provider + [Asia1, Asia2, Asia2b] same-region Asia quorum", rgw_ep["gw_asia_aligned_det"], 64)
        run_case("m5b_remote_asia_aligned_cuda", "Mac(EU) client -> Asia1(Tokyo) GW -> Colab T4 CUDA + [Asia1, Asia2, Asia2b] same-region Asia quorum", rgw_ep["gw_asia_aligned_cuda"], 24)
        run_case("m6_eu_gpu_us_quorum", "Mac(EU) client -> Mac GW -> Mac Metal + [Mac, US1, US2] cross-region US quorum", mac_gws["m6_eu_gpu_us_quorum"][0], 24)
        run_case("m7_eu_gpu_asia_quorum", "Mac(EU) client -> Mac GW -> Mac Metal + [Mac, Asia1, Asia2] cross-region Asia quorum", mac_gws["m7_eu_gpu_asia_quorum"][0], 16)
        run_case("m8_tri_continent_quorum", "Mac(EU) client -> Mac GW -> Mac Metal + [EU1, US1, Asia1] 3-continent global quorum", mac_gws["m8_tri_continent_quorum"][0], 16)

        # M9: LIVE 3-CONTINENT SIGKILL FAILOVER (Mac EU Metal -> US1 South Carolina GW + Colab T4 CUDA across [EU1, US1, Asia1]!)
        print("  [M9] LIVE 3-continent SIGKILL failover: Mac Metal (EU) -> US1 GW (South Carolina) + Colab CUDA across [EU1, US1, Asia1]...", flush=True)
        cursor_file = tmpdir / "tricon_cursor.json"
        cli_a = InferenceClient(mac_gws["m8_tri_continent_quorum"][0], token=client_token, cursor_store_path=cursor_file, timeout=180.0)
        part1 = cli_a.start_session(model_alias, BEEFY_PROMPT, max_tokens=48, disconnect_policy="continue", stop_after_tokens=12)
        assert len(part1.tokens) == 12, f"expected 12 pre-kill tokens, got {len(part1.tokens)}"
        pre_kill_ids = [int(t["token_id"]) for t in part1.tokens]

        # SIGKILL ALL Mac compute/gateway/voter processes simultaneously!
        t_kill = time.perf_counter()
        for _, (_, gp) in mac_gws.items():
            _kill_proc(gp, signal.SIGKILL)
        _kill_proc(mac_prov_proc, signal.SIGKILL)
        _kill_proc(mac_v0_proc, signal.SIGKILL)
        _kill_proc(mac_v1_proc, signal.SIGKILL)
        _kill_proc(mac_v2_proc, signal.SIGKILL)
        if llama_srv is not None:
            _kill_proc(getattr(llama_srv, "_proc", None), signal.SIGKILL)
            llama_srv.stop()
            llama_srv = None
        kill_ms = (time.perf_counter() - t_kill) * 1000.0

        # Resume on US1 South Carolina Gateway backed by Colab T4 CUDA across the same [EU1, US1, Asia1] quorum!
        t_res = time.perf_counter()
        cli_b = InferenceClient(rgw_ep["gw_us_tricon_failover"], token=client_token, cursor_store_path=cursor_file, timeout=180.0)
        part2 = cli_b.resume_session(part1.session_id)
        res_total_ms = (time.perf_counter() - t_res) * 1000.0

        final_ids = [int(t["token_id"]) for t in part2.tokens]
        epochs_seen: dict[str, int] = {}
        for tok in part2.tokens:
            epk = str(tok.get("epoch") if tok.get("epoch") is not None else "unknown")
            epochs_seen[epk] = epochs_seen.get(epk, 0) + 1

        failover_tricon = {
            "description": "LIVE 3-continent SIGKILL failover: Mac Metal (EU) -> US1 GW (SC) + Colab CUDA over [EU1, US1, Asia1] quorum",
            "prompt_tokens": prompt_tokens,
            "stop_after_tokens": 12,
            "max_tokens": 48,
            "kill_duration_ms": round(kill_ms, 2),
            "resumed_epoch": part2.epoch,
            "resume_first_token_ms": round(part2.resume_time_ms, 2) if part2.resume_time_ms is not None else None,
            "resume_total_ms": round(res_total_ms, 2),
            "final_token_count": len(final_ids),
            "contiguous": part2.verify_contiguous(),
            "replaced_acked": part2.replaced_acked,
            "duplicates_seen": part2.duplicates_seen,
            "epoch_breakdown": epochs_seen,
            "prefix_12_exact_match": (final_ids[:12] == pre_kill_ids),
            "first_mismatch_vs_metal_48": _first_mismatch(r_m1["token_ids"][:48], final_ids),
            "first_mismatch_vs_cuda_48": _first_mismatch(r_m4["token_ids"][:48], final_ids),
            "reason": part2.reason,
        }
        print(
            f"  [M9] DONE: epoch={failover_tricon['resumed_epoch']}, first_tok={failover_tricon['resume_first_token_ms']} ms, "
            f"tokens={failover_tricon['final_token_count']}/48, prefix12={failover_tricon['prefix_12_exact_match']}, "
            f"replaced={failover_tricon['replaced_acked']}, dup={failover_tricon['duplicates_seen']}, "
            f"mm_vs_metal={failover_tricon['first_mismatch_vs_metal_48']}, mm_vs_cuda={failover_tricon['first_mismatch_vs_cuda_48']}",
            flush=True,
        )

        # Save sanitized swarm report right away before starting Doom matrix!
        swarm_report = {
            "schema": "swarm-inference/multiregion-3continent-report/v1",
            "run_class": "multi-region-3continent-public-hyperdht",
            "transport": "public-hyperdht-noise-e2e",
            "model_alias": model_alias,
            "prompt_tokens": prompt_tokens,
            "regions": {
                "mac": {"os": platform.system(), "arch": platform.machine(), "backend": "Metal", "power_mode": "high-power"},
                "eu": {"zone": "europe-west3-a", "city": "Frankfurt", "nodes": 2},
                "us": {"zone": "us-east1-b", "city": "South Carolina", "nodes": 2},
                "asia": {"zone": "asia-northeast1-a", "city": "Tokyo", "nodes": 2},
                "colab": {"gpu": (colab.get("manifest") or {}).get("gpu", "Tesla T4"), "arch": "x86_64"},
            },
            "latency_matrix_ms": {
                "from_mac_eu": rtt_from_mac,
                "cloud_to_cloud": rtt_cloud,
            },
            "inference_topology_matrix": swarm_matrix,
            "live_3continent_failover": failover_tricon,
        }
        (args.out_dir / "multiregion_swarm_report.json").write_text(json.dumps(swarm_report, indent=2) + "\n", encoding="utf-8")
        print(f"  Saved -> {args.out_dir / 'multiregion_swarm_report.json'}", flush=True)

        # ------------------------------------------------------------------
        # 5. DoomSwarm 3-Continent Real-Internet Matrix (Mac + EU + US + Asia!)
        # ------------------------------------------------------------------
        print("[5/5] Running DoomSwarm 3-continent real-internet matrix (Mac arm64 + EU/US/Asia x86_64)...", flush=True)
        dstate = pathlib.Path(tempfile.mkdtemp(prefix="doom-mr-"))
        doom_procs: list[subprocess.Popen[Any]] = []
        try:
            # Start local Mac left + right workers on public HyperDHT
            for role, kfile in (("left", "mac_left.key"), ("right", "mac_right.key")):
                ed = os.environ.copy()
                ed.update({
                    "ROLE": role,
                    "DHT_BOOTSTRAP": "public",
                    "READY_FILE": str(dstate / kfile),
                    "DOOM_ENGINE": str(args.doom_repo / "build" / "doom-worker"),
                    "DOOM_WAD": str(args.doom_repo / "build" / "freedoom1.wad"),
                })
                dp = subprocess.Popen(
                    ["node", str(args.doom_repo / "transport" / "worker.mjs")],
                    cwd=str(args.doom_repo), env=ed, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                doom_procs.append(dp)
                procs.append(dp)
            deadline = time.monotonic() + 45.0
            while time.monotonic() < deadline:
                if (dstate / "mac_left.key").is_file() and (dstate / "mac_right.key").is_file():
                    break
                time.sleep(0.2)
            else:
                raise TimeoutError("local Mac Doom workers did not become ready")
            mac_left_key = (dstate / "mac_left.key").read_text(encoding="utf-8").strip()
            mac_right_key = (dstate / "mac_right.key").read_text(encoding="utf-8").strip()

            def run_doom_case(
                name: str,
                mode: str,
                frames: int,
                *,
                paced: bool = False,
                switch_at: int | None = None,
                left_k: str | None = None,
                right_k: str | None = None,
                spare_k: str | None = None,
            ) -> dict[str, Any]:
                sdir = dstate / name
                sdir.mkdir(parents=True, exist_ok=True)
                if left_k:
                    (sdir / "left.key").write_text(left_k + "\n", encoding="utf-8")
                if right_k:
                    (sdir / "right.key").write_text(right_k + "\n", encoding="utf-8")
                if spare_k:
                    (sdir / "spare.key").write_text(spare_k + "\n", encoding="utf-8")
                out_p = args.out_dir / f"doom_{name}.json"
                eb = os.environ.copy()
                eb.update({
                    "MODE": mode,
                    "DHT_BOOTSTRAP": "public",
                    "STATE_DIR": str(sdir),
                    "DOOM_ENGINE": str(args.doom_repo / "build" / "doom-worker"),
                    "DOOM_WAD": str(args.doom_repo / "build" / "freedoom1.wad"),
                })
                cmd = ["node", "session/bench.mjs", "--frames", str(frames), "--output", str(out_p)]
                if paced:
                    cmd.append("--paced")
                if switch_at is not None:
                    cmd += ["--switch-at", str(switch_at)]
                r = subprocess.run(cmd, cwd=str(args.doom_repo), env=eb, capture_output=True, text=True, check=False)
                data = json.loads(out_p.read_text(encoding="utf-8")) if out_p.is_file() else {"exit_code": r.returncode, "stderr": r.stderr[-300:]}
                lat = ((data.get("measurement") or {}).get("latencyMs") or {}).get("p50")
                ver = (data.get("verification") or {}).get("matches")
                miss = ((data.get("measurement") or {}).get("pacing") or {}).get("deadlineMisses")
                fail_msg = (data.get("failure") or {}).get("message")
                print(
                    f"  Doom {name:30s}: rc={r.returncode} p50={lat if lat is not None else '-':>6} ms "
                    f"match={ver} misses={miss} fail={fail_msg}",
                    flush=True,
                )
                return data

            # Launch cloud intra-region 35 Hz Doom benchmarks in parallel on EU, US, Asia!
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                f_d_eu = ex.submit(_run_cloud_intra_doom, args.project, "mr-eu-1", "europe-west3-a",
                                   nodes["mr-eu-1"]["doom_left_key"], nodes["mr-eu-2"]["doom_right_key"])
                f_d_us = ex.submit(_run_cloud_intra_doom, args.project, "mr-us-1", "us-east1-b",
                                   nodes["mr-us-1"]["doom_left_key"], nodes["mr-us-2"]["doom_right_key"])
                f_d_asia = ex.submit(_run_cloud_intra_doom, args.project, "mr-asia-1", "asia-northeast1-a",
                                     nodes["mr-asia-1"]["doom_left_key"], nodes["mr-asia-2"]["doom_right_key"])

                doom_results: dict[str, Any] = {}
                doom_results["d1_mac_local_native_paced_120"] = run_doom_case("d1_mac_local_native_paced_120", "local", 120, paced=True)
                doom_results["d2_mac_local_dht_split_paced_120"] = run_doom_case(
                    "d2_mac_local_dht_split_paced_120", "split", 120, paced=True,
                    left_k=mac_left_key, right_k=mac_right_key,
                )
                doom_results["d3_eu_same_region_split_paced_120"] = run_doom_case(
                    "d3_eu_same_region_split_paced_120", "split", 120, paced=True,
                    left_k=mac_left_key, right_k=nodes["mr-eu-1"]["doom_right_key"],
                )
                doom_results["d4_eu_same_region_recovery_paced_120"] = run_doom_case(
                    "d4_eu_same_region_recovery_paced_120", "recovery", 120, paced=True, switch_at=61,
                    left_k=mac_left_key, right_k=nodes["mr-eu-1"]["doom_right_key"], spare_k=nodes["mr-eu-2"]["doom_right_key"],
                )
                doom_results["d5a_us_transatlantic_split_unpaced_60"] = run_doom_case(
                    "d5a_us_transatlantic_split_unpaced_60", "split", 60, paced=False,
                    left_k=mac_left_key, right_k=nodes["mr-us-1"]["doom_right_key"],
                )
                doom_results["d5b_us_to_eu_recovery_paced_120"] = run_doom_case(
                    "d5b_us_to_eu_recovery_paced_120", "recovery", 120, paced=True, switch_at=61,
                    left_k=mac_left_key, right_k=nodes["mr-us-1"]["doom_right_key"], spare_k=nodes["mr-eu-1"]["doom_right_key"],
                )
                doom_results["d5c_us_to_eu_recovery_unpaced_60"] = run_doom_case(
                    "d5c_us_to_eu_recovery_unpaced_60", "recovery", 60, paced=False, switch_at=31,
                    left_k=mac_left_key, right_k=nodes["mr-us-1"]["doom_right_key"], spare_k=nodes["mr-eu-1"]["doom_right_key"],
                )
                doom_results["d6a_asia_intercontinental_split_unpaced_60"] = run_doom_case(
                    "d6a_asia_intercontinental_split_unpaced_60", "split", 60, paced=False,
                    left_k=mac_left_key, right_k=nodes["mr-asia-1"]["doom_right_key"],
                )
                doom_results["d6b_asia_to_eu_recovery_unpaced_60"] = run_doom_case(
                    "d6b_asia_to_eu_recovery_unpaced_60", "recovery", 60, paced=False, switch_at=31,
                    left_k=mac_left_key, right_k=nodes["mr-asia-1"]["doom_right_key"], spare_k=nodes["mr-eu-1"]["doom_right_key"],
                )
                doom_results["d6c_asia_recovery_paced_120"] = run_doom_case(
                    "d6c_asia_recovery_paced_120", "recovery", 120, paced=True, switch_at=61,
                    left_k=mac_left_key, right_k=nodes["mr-asia-1"]["doom_right_key"], spare_k=nodes["mr-eu-1"]["doom_right_key"],
                )

                # Capture 90 live frames of transatlantic US -> EU Frankfurt handoff for GIF/MP4/paper figure!
                cap_sdir = dstate / "cap_us_to_eu"
                cap_sdir.mkdir(parents=True, exist_ok=True)
                (cap_sdir / "left.key").write_text(mac_left_key + "\n", encoding="utf-8")
                (cap_sdir / "right.key").write_text(nodes["mr-us-1"]["doom_right_key"] + "\n", encoding="utf-8")
                (cap_sdir / "spare.key").write_text(nodes["mr-eu-1"]["doom_right_key"] + "\n", encoding="utf-8")
                cap_env = os.environ.copy()
                cap_env.update({
                    "DHT_BOOTSTRAP": "public",
                    "STATE_DIR": str(cap_sdir),
                    "DOOM_ENGINE": str(args.doom_repo / "build" / "doom-worker"),
                    "DOOM_WAD": str(args.doom_repo / "build" / "freedoom1.wad"),
                })
                subprocess.run(
                    [
                        "node", str(args.doom_repo / "scripts" / "capture-wan-frames.mjs"),
                        "--doom-repo", str(args.doom_repo),
                        "--out-dir", str(args.out_dir / "doom_frames_us_to_eu"),
                        "--frames", "90", "--switch-at", "46",
                    ],
                    cwd=str(args.doom_repo), env=cap_env, check=False,
                )

                doom_results["d7_cloud_eu_intra_split_paced_120"] = f_d_eu.result()
                doom_results["d8_cloud_us_intra_split_paced_120"] = f_d_us.result()
                doom_results["d9_cloud_asia_intra_split_paced_120"] = f_d_asia.result()

            for k in ("d7_cloud_eu_intra_split_paced_120", "d8_cloud_us_intra_split_paced_120", "d9_cloud_asia_intra_split_paced_120"):
                d = doom_results[k]
                lat = ((d.get("measurement") or {}).get("latencyMs") or {}).get("p50")
                ver = (d.get("verification") or {}).get("matches")
                miss = ((d.get("measurement") or {}).get("pacing") or {}).get("deadlineMisses")
                print(f"  Doom {k:34s}: p50={lat} ms match={ver} misses={miss}", flush=True)

            doom_report = {
                "schema": "doomswarm/multiregion-3continent-report/v1",
                "run_class": "multi-region-3continent-public-hyperdht",
                "transport": "public-hyperdht-noise-e2e",
                "regions": {
                    "mac": f"{platform.system()} {platform.machine()} (high-power)",
                    "eu": "europe-west3-a (Frankfurt, Linux x86_64)",
                    "us": "us-east1-b (South Carolina, Linux x86_64)",
                    "asia": "asia-northeast1-a (Tokyo, Linux x86_64)",
                },
                "results": doom_results,
            }
            (args.out_dir / "multiregion_doom_report.json").write_text(json.dumps(doom_report, indent=2) + "\n", encoding="utf-8")
            print(f"  Saved -> {args.out_dir / 'multiregion_doom_report.json'}", flush=True)
        finally:
            shutil.rmtree(dstate, ignore_errors=True)
        return 0
    finally:
        if llama_srv is not None:
            llama_srv.stop()
        for p in reversed(procs):
            _kill_proc(p, signal.SIGTERM)
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
