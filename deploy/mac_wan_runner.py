#!/usr/bin/env python3
"""Mac-side orchestrator for live Mac (Metal arm64) <-> Google Colab (CUDA x86_64) WAN benchmarks.

Runs over real public HyperDHT (Noise E2E encrypted, zero VPN, zero public listening ports):
  Part A (swarm-inference, Gemma 2 9B Q4_K_M):
    A1. WAN RTT probe over public HyperDHT (Mac -> Colab Gateway #2 & Provider #2).
    A2. Cross-architecture determinism (Apple Metal arm64 vs. NVIDIA CUDA x86_64, 3 prompts, T=0).
    A3. Live landlord-free failover: start a 48-token session on Mac Gateway #1 (Metal) with 3-voter
        quorum [Mac Voter #0, Colab Voter #1, Colab Voter #2]; at token 12 SIGKILL all 7 Mac processes
        (Mac llama-server, Mac Provider #1, Mac Gateway #1, Mac Local Gateway, and Mac Voters #0-#2);
        resume on Colab Gateway #2 (CUDA) at epoch 2 over public HyperDHT.
    A4. Cross-runtime kv_wire snapshot rejection: save real Metal KV slot envelope, verify acceptance
        on matching Metal pin and deterministic rejection on Colab CUDA pin.
  Part B (DoomSwarm, Freedoom, optional when doom_right_key is present):
    B0a. All-local single-host native baseline (35 Hz paced, 120 frames).
    B0b. Same-host HyperDHT split (Mac left + Mac right over public HyperDHT, 35 Hz paced, 120 frames).
    B1. Real WAN split rendering (Mac arm64 left + Colab x86_64 right over public HyperDHT, 60 frames).
    B2. Real WAN unpaced recovery (60 frames, live switch at tic 31 to the Mac warm spare).
    B3. Real WAN 35 Hz paced recovery (120 frames, admission-window boundary test).
    B4. Capture of 90 live WAN recovery frames with per-frame stats.

Sanitizes all keys, secrets, IPs, and hostnames before saving results/wan_*_report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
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
DEFAULT_OUT_DIR = REPO_ROOT / "results"
PROMPTS = [
    "Explain in two concise sentences why write-ahead logs help crash recovery:",
    "List the first five prime numbers separated by commas:",
    "In one short paragraph, compare TCP and UDP for interactive games:",
]

# ~200-token technical systems prompt for multi-topology WAN & KV-state evaluation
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


def _wait_ready_json(proc: subprocess.Popen[str], label: str, timeout_s: float = 45.0) -> dict[str, Any]:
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


def _wait_health(endpoint: str, token: str | None = None, timeout_s: float = 45.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        for path in ("/v1/health", "/health"):
            try:
                status, body = request_json(endpoint, "GET", path, token=token, timeout=10.0)
                if status == 200:
                    return body
                last_err = f"{path} HTTP {status}: {body}"
            except Exception as exc:
                last_err = str(exc)
        time.sleep(0.3)
    raise TimeoutError(f"{endpoint} health not ready after {timeout_s:.0f}s ({last_err})")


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


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    ordered = sorted(vals)
    idx = max(0, min(len(ordered) - 1, int((pct / 100.0) * len(ordered) + 0.999999) - 1))
    return round(float(ordered[idx]), 2)


def _probe_rtt(endpoint: str, count: int = 10, token: str | None = None) -> dict[str, Any]:
    samples: list[float] = []
    transient_retries = 0
    # 1 warmup probe to establish HyperDHT Noise stream / hole-punch and detect health path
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
                transient_retries += 1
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
                transient_retries += 1
                time.sleep(0.25)
        if st != 200:
            raise RuntimeError(f"probe failed: HTTP {st}")
        samples.append(round(dt, 2))
    return {
        "health_path": health_path,
        "warmup_ms": round(warm_ms, 2),
        "count": len(samples),
        "transient_retries": transient_retries,
        "min_ms": round(min(samples), 2),
        "p50_ms": round(statistics.median(samples), 2),
        "p95_ms": _percentile(samples, 95),
        "max_ms": round(max(samples), 2),
        "samples_ms": samples,
    }


def _run_uninterrupted(endpoint: str, token: str, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    cli = InferenceClient(endpoint, token=token, timeout=90.0)
    t0 = time.perf_counter()
    res = cli.start_session(model, prompt, max_tokens=max_tokens, disconnect_policy="continue")
    total_ms = (time.perf_counter() - t0) * 1000.0
    tok_ids = [int(t["token_id"]) for t in res.tokens]
    return {
        "token_count": len(tok_ids),
        "token_ids": tok_ids,
        "text": "".join(res.text()),
        "total_ms": round(total_ms, 2),
        "tok_s": round(len(tok_ids) / max(total_ms / 1000.0, 1e-6), 2),
        "reason": res.reason,
        "contiguous": res.verify_contiguous(),
    }


def _first_mismatch(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def _run_swarm_wan(
    colab: dict[str, Any],
    *,
    model_file: pathlib.Path,
    llama_bin: pathlib.Path,
    node_modules: pathlib.Path,
    out_dir: pathlib.Path,
    power_mode: str = "unspecified",
) -> dict[str, Any]:
    secret_hex = str(colab["secret_hex"]).strip()
    network_id = str(colab.get("network_id", "wan-lab"))
    model_alias = str(colab.get("model_alias", "gemma-2-9b"))
    model_rev = str(colab.get("model_revision", "q4km-pinned"))
    exposed = colab["exposed"]

    authority = NetworkAuthority(network_id, bytes.fromhex(secret_hex))
    client_token = authority.issue_token(subject="wan-client", role=ROLE_CLIENT, ttl_s=3600)
    gw_token = authority.issue_token(subject="wan-probe", role=ROLE_GATEWAY, ttl_s=3600)

    # Local ports for HyperDHT forwarders to Colab + Mac local services
    p_colab_v1 = _free_port()
    p_colab_v2 = _free_port()
    p_colab_prov = _free_port()
    p_colab_gw = _free_port()

    p_mac_llama = _free_port()
    p_mac_v0 = _free_port()
    p_mac_v1 = _free_port()
    p_mac_v2 = _free_port()
    p_mac_prov = _free_port()
    p_mac_gw_wan = _free_port()
    p_mac_gw_local = _free_port()

    tmpdir = pathlib.Path(tempfile.mkdtemp(prefix="swarm-wan-mac-"))
    slot_dir = tmpdir / "slots"
    slot_dir.mkdir(parents=True, exist_ok=True)

    procs: list[subprocess.Popen[Any]] = []
    llama_srv: LlamaServerProcess | None = None
    tunnel_proc: subprocess.Popen[str] | None = None

    try:
        # 1. Start HyperDHT forwarder tunnel to Colab's 4 exposed services
        print("[A] Starting public HyperDHT tunnel to Colab services...", flush=True)
        env_node = os.environ.copy()
        env_node["NODE_PATH"] = str(node_modules)
        tunnel_cmd = [
            "node", str(REPO_ROOT / "deploy" / "dht_tunnel.mjs"),
            "--bootstrap", "public",
            "--forward", f"127.0.0.1:{p_colab_v1}={exposed['voter1']}",
            "--forward", f"127.0.0.1:{p_colab_v2}={exposed['voter2']}",
            "--forward", f"127.0.0.1:{p_colab_prov}={exposed['provider']}",
            "--forward", f"127.0.0.1:{p_colab_gw}={exposed['gateway']}",
        ]
        tunnel_proc = subprocess.Popen(
            tunnel_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env_node
        )
        procs.append(tunnel_proc)
        _wait_ready_json(tunnel_proc, "mac dht_tunnel", timeout_s=45.0)
        print("[A] Public HyperDHT forwarder ready.", flush=True)

        colab_v1_ep = f"http://127.0.0.1:{p_colab_v1}"
        colab_v2_ep = f"http://127.0.0.1:{p_colab_v2}"
        colab_prov_ep = f"http://127.0.0.1:{p_colab_prov}"
        colab_gw_ep = f"http://127.0.0.1:{p_colab_gw}"

        # Verify Colab gateway reachable over real public HyperDHT
        print("[A1] Probing Colab Gateway #2 and Provider #2 over public HyperDHT...", flush=True)
        rtt_gw = _probe_rtt(colab_gw_ep, count=10, token=client_token)
        rtt_prov = _probe_rtt(colab_prov_ep, count=10, token=gw_token)
        rtt_v1 = _probe_rtt(colab_v1_ep, count=5, token=gw_token)
        print(
            f"[A1] WAN RTT via public HyperDHT: gateway p50={rtt_gw['p50_ms']} ms (p95={rtt_gw['p95_ms']} ms, warmup={rtt_gw['warmup_ms']} ms)",
            flush=True,
        )

        # 2. Start local Mac Metal llama-server + Mac Voter #0 + Mac Provider #1 + Mac Gateway #1
        print("[A] Starting Mac Metal llama-server (Gemma 2 9B Q4_K_M)...", flush=True)
        llama_srv = LlamaServerProcess(
            model_file,
            binary=llama_bin,
            host="127.0.0.1",
            port=p_mac_llama,
            ctx_size=2048,
            n_gpu_layers=99,
            slot_save_path=slot_dir,
        )
        llama_srv.start(ready_timeout_s=60.0)

        mac_v0_ep = f"http://127.0.0.1:{p_mac_v0}"
        mac_v1_ep = f"http://127.0.0.1:{p_mac_v1}"
        mac_v2_ep = f"http://127.0.0.1:{p_mac_v2}"
        mac_prov_ep = f"http://127.0.0.1:{p_mac_prov}"
        mac_gw_ep = f"http://127.0.0.1:{p_mac_gw_wan}"
        mac_local_gw_ep = f"http://127.0.0.1:{p_mac_gw_local}"

        def spawn_py(args: list[str], label: str) -> subprocess.Popen[str]:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT)
            p = subprocess.Popen(
                [sys.executable, "-m", "swarm_inference.cli", *args],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )
            procs.append(p)
            _wait_ready_json(p, label, timeout_s=30.0)
            return p

        mac_v0_proc = spawn_py(
            [
                "voter", "--endpoint", mac_v0_ep, "--voter-id", "voter-mac-0",
                "--db", str(tmpdir / "voter-mac-0.sqlite"),
                "--network-id", network_id, "--secret-hex", secret_hex,
            ],
            "mac voter-0",
        )
        mac_v1_proc = spawn_py(
            [
                "voter", "--endpoint", mac_v1_ep, "--voter-id", "voter-mac-1",
                "--db", str(tmpdir / "voter-mac-1.sqlite"),
                "--network-id", network_id, "--secret-hex", secret_hex,
            ],
            "mac voter-1",
        )
        mac_v2_proc = spawn_py(
            [
                "voter", "--endpoint", mac_v2_ep, "--voter-id", "voter-mac-2",
                "--db", str(tmpdir / "voter-mac-2.sqlite"),
                "--network-id", network_id, "--secret-hex", secret_hex,
            ],
            "mac voter-2",
        )
        mac_prov_proc = spawn_py(
            [
                "provider", "--endpoint", mac_prov_ep, "--provider-id", "provider-mac-metal",
                "--mode", "private", "--model", f"{model_alias}={model_rev}",
                "--network-id", network_id, "--secret-hex", secret_hex,
                "--llama-server-url", llama_srv.base_url, "--llama-slot-id", "0", "--llama-timeout-s", "90",
            ],
            "mac provider-1",
        )
        # Topology 1: Locality-aligned Mac gateway (3 local Mac voters + local Metal provider)
        mac_local_gw_proc = spawn_py(
            [
                "gateway", "--endpoint", mac_local_gw_ep, "--gateway-id", "gw-mac-local",
                "--network-id", network_id, "--secret-hex", secret_hex,
                "--voter", mac_v0_ep, "--voter", mac_v1_ep, "--voter", mac_v2_ep,
                "--provider", mac_prov_ep,
                "--sink-db", str(tmpdir / "mac-local-sink.sqlite"),
                "--probe-timeout-s", "15", "--step-timeout-s", "90", "--voter-timeout-s", "15",
                "--request-timeout-s", "90",
            ],
            "mac gateway-local",
        )
        # Topology 3 (worst-case): Cross-WAN split quorum (Mac Metal + 1 local voter + 2 Colab WAN voters)
        mac_gw_proc = spawn_py(
            [
                "gateway", "--endpoint", mac_gw_ep, "--gateway-id", "gw-mac-1",
                "--network-id", network_id, "--secret-hex", secret_hex,
                "--voter", mac_v0_ep, "--voter", colab_v1_ep, "--voter", colab_v2_ep,
                "--provider", mac_prov_ep,
                "--sink-db", str(tmpdir / "mac-sink.sqlite"),
                "--probe-timeout-s", "15", "--step-timeout-s", "90", "--voter-timeout-s", "15",
                "--request-timeout-s", "90",
            ],
            "mac gateway-1",
        )
        _wait_health(mac_local_gw_ep)
        _wait_health(mac_gw_ep)

        metal_engine = LlamaServerEngine(
            llama_srv.base_url,
            models={model_alias: model_rev},
            slot_id=0,
            slot_save_path=slot_dir,
            timeout_s=90.0,
        )
        beefy_prompt_tok_count = len(metal_engine.tokenize(BEEFY_PROMPT, add_special=True))

        # 3. Warmup + Short-prompt cross-architecture determinism (locality-aligned gateways!)
        print("[A2] Warming up Mac Metal + Colab CUDA (2-token warmup)...", flush=True)
        _run_uninterrupted(mac_local_gw_ep, client_token, model_alias, "Hi", max_tokens=2)
        _run_uninterrupted(colab_gw_ep, client_token, model_alias, "Hi", max_tokens=2)

        print("[A2] Short-prompt cross-arch determinism (Metal local-quorum vs CUDA WAN-stream, 3 x 24 tok)...", flush=True)
        determinism_rows = []
        for idx, prompt in enumerate(PROMPTS):
            metal_r = _run_uninterrupted(mac_local_gw_ep, client_token, model_alias, prompt, max_tokens=24)
            cuda_r = _run_uninterrupted(colab_gw_ep, client_token, model_alias, prompt, max_tokens=24)
            mm = _first_mismatch(metal_r["token_ids"], cuda_r["token_ids"])
            matching_prefix = len(metal_r["token_ids"]) if mm is None else mm
            row = {
                "prompt_index": idx,
                "max_tokens": 24,
                "metal_local_quorum_tok_s": metal_r["tok_s"],
                "metal_local_quorum_total_ms": metal_r["total_ms"],
                "cuda_wan_tok_s": cuda_r["tok_s"],
                "cuda_wan_total_ms": cuda_r["total_ms"],
                "exact_match": mm is None,
                "first_mismatch_pos": mm,
                "matching_prefix_tokens": matching_prefix,
                "metal_token_ids": metal_r["token_ids"],
                "cuda_token_ids": cuda_r["token_ids"],
            }
            determinism_rows.append(row)
            print(
                f"  short prompt {idx}: exact={row['exact_match']} prefix={matching_prefix}/24 "
                f"metal_local_q={metal_r['tok_s']} tok/s, cuda_wan={cuda_r['tok_s']} tok/s",
                flush=True,
            )

        # 3b. Beefy ~200-token prompt across ALL topologies!
        print(
            f"[A2-beefy] Running {beefy_prompt_tok_count}-token prompt across ALL topologies "
            f"(128 tok local/WAN-aligned, 24 tok cross-WAN split quorum)...",
            flush=True,
        )
        # T0: Direct local Metal (no gateway/quorum overhead)
        t_direct0 = time.perf_counter()
        direct_steps = list(
            metal_engine.generate_stream(
                model_alias, BEEFY_PROMPT, 128, temperature=0.0, seed=77, slot_id=0,
            )
        )
        direct_ms = (time.perf_counter() - t_direct0) * 1000.0
        direct_ids = [int(s.token_id) for s in direct_steps]
        direct_tok_s = round(len(direct_ids) / max(direct_ms / 1000.0, 1e-6), 2)

        # T1: Locality-aligned Mac Metal (Mac GW + 3 local Mac voters, 128 output tokens)
        beefy_t1_metal = _run_uninterrupted(mac_local_gw_ep, client_token, model_alias, BEEFY_PROMPT, max_tokens=128)

        # 4. Test A4 (right while slot 0 holds the full T1 beefy+128 context!): Real Metal KV slot snapshot
        print("[A4] Saving real Metal KV slot snapshot on full beefy context & checking runtime pins...", flush=True)
        kv_ref_ids = beefy_t1_metal["token_ids"]
        metal_pin = f"{model_rev}-macos-metal-arm64"
        cuda_pin = f"{model_rev}-linux-cuda-x86_64"
        blob_path, meta = metal_engine.save_kv_snapshot(
            0,
            "wan_probe_beefy.bin",
            model_id=model_alias,
            revision=metal_pin,
            epoch=1,
            pos=len(kv_ref_ids),
        )
        kv_bytes = int(meta.byte_length)
        token_log_bytes = len(kv_ref_ids) * 4
        same_ok, same_reason = metal_engine.restore_kv_snapshot(
            0,
            "wan_probe_beefy.bin",
            expected_model_id=model_alias,
            expected_revision=metal_pin,
            min_epoch=1,
        )
        cross_ok, cross_reason = metal_engine.restore_kv_snapshot(
            0,
            "wan_probe_beefy.bin",
            expected_model_id=model_alias,
            expected_revision=cuda_pin,
            min_epoch=1,
        )
        cross_rejected = not cross_ok
        kv_check = {
            "prompt_tokens": beefy_prompt_tok_count,
            "generated_tokens": len(kv_ref_ids),
            "total_context_tokens": beefy_prompt_tok_count + len(kv_ref_ids),
            "kv_snapshot_bytes": kv_bytes,
            "token_log_bytes": token_log_bytes,
            "state_to_log_ratio": round(kv_bytes / max(token_log_bytes, 1), 1),
            "same_runtime_restore_ok": same_ok,
            "same_runtime_reason": same_reason,
            "cross_runtime_rejected": cross_rejected,
            "cross_runtime_error": cross_reason,
        }
        print(
            f"[A4] Real Metal KV snapshot ({kv_check['total_context_tokens']} ctx tok): "
            f"{kv_bytes/1e6:.2f} MB vs {token_log_bytes} B log ({kv_check['state_to_log_ratio']:.0f}x), "
            f"same_ok={same_ok}, cross_rejected={cross_rejected} ({cross_reason})",
            flush=True,
        )

        # T2: Locality-aligned Colab CUDA streamed over public HyperDHT WAN (Colab GW + 2 local Colab voters, 128 output tokens)
        beefy_t2_colab_wan = _run_uninterrupted(colab_gw_ep, client_token, model_alias, BEEFY_PROMPT, max_tokens=128)
        # T3: Cross-WAN split quorum worst-case (Mac GW + 1 local voter + 2 Colab WAN voters, 24 output tokens)
        beefy_t3_cross_wan = _run_uninterrupted(mac_gw_ep, client_token, model_alias, BEEFY_PROMPT, max_tokens=24)

        beefy_mm_128 = _first_mismatch(beefy_t1_metal["token_ids"], beefy_t2_colab_wan["token_ids"])
        beefy_match_prefix = 128 if beefy_mm_128 is None else beefy_mm_128
        beefy_topologies = {
            "prompt_tokens": beefy_prompt_tok_count,
            "t0_direct_local_metal_128": {
                "tokens": len(direct_ids),
                "total_ms": round(direct_ms, 2),
                "tok_s": direct_tok_s,
                "matches_t1_exact": (direct_ids == beefy_t1_metal["token_ids"]),
            },
            "t1_local_quorum_mac_metal_128": {
                "tokens": beefy_t1_metal["token_count"],
                "total_ms": beefy_t1_metal["total_ms"],
                "tok_s": beefy_t1_metal["tok_s"],
                "contiguous": beefy_t1_metal["contiguous"],
                "reason": beefy_t1_metal["reason"],
            },
            "t2_locality_aligned_colab_wan_128": {
                "tokens": beefy_t2_colab_wan["token_count"],
                "total_ms": beefy_t2_colab_wan["total_ms"],
                "tok_s": beefy_t2_colab_wan["tok_s"],
                "contiguous": beefy_t2_colab_wan["contiguous"],
                "reason": beefy_t2_colab_wan["reason"],
            },
            "t3_cross_wan_split_quorum_24": {
                "tokens": beefy_t3_cross_wan["token_count"],
                "total_ms": beefy_t3_cross_wan["total_ms"],
                "tok_s": beefy_t3_cross_wan["tok_s"],
                "contiguous": beefy_t3_cross_wan["contiguous"],
                "reason": beefy_t3_cross_wan["reason"],
                "matches_t1_prefix_24": (beefy_t3_cross_wan["token_ids"] == beefy_t1_metal["token_ids"][:24]),
            },
            "cross_arch_determinism_128": {
                "exact_match": beefy_mm_128 is None,
                "first_mismatch_pos": beefy_mm_128,
                "matching_prefix_tokens": beefy_match_prefix,
                "metal_token_ids": beefy_t1_metal["token_ids"],
                "cuda_token_ids": beefy_t2_colab_wan["token_ids"],
            },
        }
        print(
            f"[A2-beefy] prompt={beefy_prompt_tok_count} tok | "
            f"T0 direct_metal={direct_tok_s} tok/s | "
            f"T1 local_q_metal={beefy_t1_metal['tok_s']} tok/s | "
            f"T2 colab_wan_aligned={beefy_t2_colab_wan['tok_s']} tok/s | "
            f"T3 cross_wan_quorum={beefy_t3_cross_wan['tok_s']} tok/s | "
            f"Metal vs CUDA prefix={beefy_match_prefix}/128",
            flush=True,
        )

        # 5. Test A3: Live cross-host WAN landlord-free failover on the ~200-token beefy prompt!
        print(
            f"[A3] Running LIVE cross-host WAN failover on {beefy_prompt_tok_count}-tok prompt "
            f"(SIGKILL all Mac procs at tok 12/48 -> Colab CUDA GW2)...",
            flush=True,
        )
        failover_prompt = BEEFY_PROMPT
        cursor_file = tmpdir / "wan_cursor.json"
        client_a = InferenceClient(mac_gw_ep, token=client_token, cursor_store_path=cursor_file, timeout=120.0)
        part1 = client_a.start_session(
            model_alias, failover_prompt, max_tokens=48, disconnect_policy="continue", stop_after_tokens=12
        )
        assert len(part1.tokens) == 12, f"expected 12 pre-kill tokens, got {len(part1.tokens)}"
        pre_kill_ids = [int(t["token_id"]) for t in part1.tokens]

        # SIGKILL ALL Mac inference/gateway/voter processes simultaneously!
        t_kill = time.perf_counter()
        _kill_proc(mac_gw_proc, signal.SIGKILL)
        _kill_proc(mac_local_gw_proc, signal.SIGKILL)
        _kill_proc(mac_prov_proc, signal.SIGKILL)
        _kill_proc(mac_v0_proc, signal.SIGKILL)
        _kill_proc(mac_v1_proc, signal.SIGKILL)
        _kill_proc(mac_v2_proc, signal.SIGKILL)
        if llama_srv is not None:
            _kill_proc(getattr(llama_srv, "_proc", None), signal.SIGKILL)
            llama_srv.stop()
            llama_srv = None
        kill_ms = (time.perf_counter() - t_kill) * 1000.0

        # Fresh client reconnects to Colab Gateway #2 over public HyperDHT!
        t_resume = time.perf_counter()
        client_b = InferenceClient(colab_gw_ep, token=client_token, cursor_store_path=cursor_file, timeout=120.0)
        part2 = client_b.resume_session(part1.session_id)
        resume_total_ms = (time.perf_counter() - t_resume) * 1000.0

        final_ids = [int(t["token_id"]) for t in part2.tokens]
        prefix_preserved = final_ids[:12] == pre_kill_ids
        vs_metal_mm = _first_mismatch(beefy_t1_metal["token_ids"][:48], final_ids)
        vs_cuda_mm = _first_mismatch(beefy_t2_colab_wan["token_ids"][:48], final_ids)
        epochs_seen: dict[str, int] = {}
        for tok in part2.tokens:
            ep = str(tok.get("epoch") if tok.get("epoch") is not None else "unknown")
            epochs_seen[ep] = epochs_seen.get(ep, 0) + 1

        failover_res = {
            "session_id": part1.session_id,
            "prompt_tokens": beefy_prompt_tok_count,
            "killed_components": [
                "llama-server-mac-metal", "provider-mac-metal", "gw-mac-1", "gw-mac-local",
                "voter-mac-0", "voter-mac-1", "voter-mac-2",
            ],
            "stop_after_tokens": 12,
            "max_tokens": 48,
            "kill_duration_ms": round(kill_ms, 2),
            "resumed_epoch": part2.epoch,
            "resume_first_token_ms": round(part2.resume_time_ms, 2) if part2.resume_time_ms is not None else None,
            "resume_total_ms": round(resume_total_ms, 2),
            "final_token_count": len(final_ids),
            "contiguous": part2.verify_contiguous(),
            "replaced_acked": part2.replaced_acked,
            "duplicates_seen": part2.duplicates_seen,
            "epoch_breakdown": epochs_seen,
            "prefix_12_exact_match": prefix_preserved,
            "matches_metal_ref_48": vs_metal_mm is None,
            "first_mismatch_vs_metal": vs_metal_mm,
            "matches_cuda_ref_48": vs_cuda_mm is None,
            "first_mismatch_vs_cuda": vs_cuda_mm,
            "reason": part2.reason,
        }
        print(
            f"[A3] LIVE WAN FAILOVER DONE: epoch={failover_res['resumed_epoch']}, "
            f"first_resumed_tok={failover_res['resume_first_token_ms']} ms, "
            f"tokens={failover_res['final_token_count']}/48, prefix12_exact={prefix_preserved}, "
            f"replaced={failover_res['replaced_acked']}, dup={failover_res['duplicates_seen']}, "
            f"vs_metal_exact={failover_res['matches_metal_ref_48']}, vs_cuda_exact={failover_res['matches_cuda_ref_48']}",
            flush=True,
        )

        # Sanitized report (zero IPs, zero keys, zero hostnames, zero personal paths)
        gguf_sha = hashlib.sha256()
        with model_file.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                gguf_sha.update(chunk)
        local_sha = gguf_sha.hexdigest()
        remote_manifest = colab.get("manifest") or {}
        report = {
            "schema": "swarm-inference/wan-physical-report/v1",
            "run_class": "multi-host-wan-public-hyperdht",
            "transport": "public-hyperdht-noise-e2e",
            "model_alias": model_alias,
            "gguf_sha256_mac": local_sha,
            "gguf_sha256_colab": remote_manifest.get("gguf_sha256"),
            "gguf_sha256_match": (local_sha == remote_manifest.get("gguf_sha256")),
            "hosts": {
                "mac": {
                    "os": platform.system(),
                    "arch": platform.machine(),
                    "backend": "Metal",
                    "power_mode": power_mode,
                },
                "colab": {
                    "os": remote_manifest.get("os", "Linux"),
                    "arch": remote_manifest.get("arch", "x86_64"),
                    "gpu": remote_manifest.get("gpu", "NVIDIA CUDA"),
                    "llama_build": remote_manifest.get("llama_build"),
                },
            },
            "wan_rtt": {
                "gateway": rtt_gw,
                "provider": rtt_prov,
                "voter1": rtt_v1,
            },
            "beefy_topologies": beefy_topologies,
            "cross_arch_determinism": determinism_rows,
            "kv_envelope_cross_runtime": kv_check,
            "live_wan_failover": failover_res,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "wan_swarm_report.json"
        out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[A] Saved sanitized report -> {out_file}", flush=True)
        return report
    finally:
        if llama_srv is not None:
            llama_srv.stop()
        for p in reversed(procs):
            _kill_proc(p, signal.SIGTERM)
        shutil.rmtree(tmpdir, ignore_errors=True)


def _run_doom_wan(
    colab: dict[str, Any],
    *,
    doom_repo: pathlib.Path,
    out_dir: pathlib.Path,
    power_mode: str = "unspecified",
    capture_frames: bool = False,
) -> dict[str, Any] | None:
    right_key = colab.get("doom_right_key")
    if not right_key:
        print("[B] No doom_right_key in Colab JSON; skipping DoomSwarm WAN test.", flush=True)
        return None
    if not (doom_repo / "build" / "doom-worker").is_file():
        print(f"[B] Missing {doom_repo / 'build' / 'doom-worker'}; skipping DoomSwarm WAN test.", flush=True)
        return None

    state_dir = pathlib.Path(tempfile.mkdtemp(prefix="doom-wan-state-"))
    (state_dir / "right.key").write_text(str(right_key).strip() + "\n", encoding="utf-8")
    procs: list[subprocess.Popen[Any]] = []
    try:
        # Start local Mac left worker and local Mac warm right spare on public HyperDHT
        print("[B] Starting local Mac left + warm-spare DoomSwarm workers on public HyperDHT...", flush=True)
        for role, key_name in (("left", "left.key"), ("right", "spare.key")):
            env = os.environ.copy()
            env.update({
                "ROLE": role,
                "DHT_BOOTSTRAP": "public",
                "READY_FILE": str(state_dir / key_name),
                "DOOM_ENGINE": str(doom_repo / "build" / "doom-worker"),
                "DOOM_WAD": str(doom_repo / "build" / "freedoom1.wad"),
            })
            p = subprocess.Popen(
                ["node", str(doom_repo / "transport" / "worker.mjs")],
                cwd=str(doom_repo), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            procs.append(p)

        # Wait until both local key files appear
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if (state_dir / "left.key").is_file() and (state_dir / "spare.key").is_file():
                break
            time.sleep(0.2)
        else:
            raise TimeoutError("local Mac DoomSwarm workers did not become ready on public HyperDHT")

        out_dir.mkdir(parents=True, exist_ok=True)
        local_native_out = out_dir / "wan_doom_local_native_120.json"
        local_split_out = out_dir / "wan_doom_local_dht_split_120.json"
        split_out = out_dir / "wan_doom_split.json"
        rec_unpaced_out = out_dir / "wan_doom_recovery_unpaced.json"
        rec_out = out_dir / "wan_doom_recovery_paced.json"

        env_bench = os.environ.copy()
        env_bench.update({
            "DHT_BOOTSTRAP": "public",
            "STATE_DIR": str(state_dir),
            "DOOM_ENGINE": str(doom_repo / "build" / "doom-worker"),
            "DOOM_WAD": str(doom_repo / "build" / "freedoom1.wad"),
        })

        # B0a: All-local single-host native baseline (35 Hz paced, 120 frames)
        print("[B0a] Running DoomSwarm all-local native 35 Hz baseline (120 frames)...", flush=True)
        r_local_native = subprocess.run(
            ["node", "session/bench.mjs", "--frames", "120", "--paced", "--output", str(local_native_out)],
            cwd=str(doom_repo), env=dict(env_bench, MODE="local"), check=False,
        )

        # B0b: Same-host HyperDHT split (Mac left + Mac right over public HyperDHT, 35 Hz paced, 120 frames)
        local_state = state_dir / "local_only"
        local_state.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(state_dir / "left.key", local_state / "left.key")
        shutil.copyfile(state_dir / "spare.key", local_state / "right.key")
        print("[B0b] Running DoomSwarm local-host HyperDHT split 35 Hz (Mac left + Mac right, 120 frames)...", flush=True)
        r_local_split = subprocess.run(
            ["node", "session/bench.mjs", "--frames", "120", "--paced", "--output", str(local_split_out)],
            cwd=str(doom_repo), env=dict(env_bench, MODE="split", STATE_DIR=str(local_state)), check=False,
        )

        print("[B1] Running DoomSwarm WAN split (Mac arm64 left + Colab x86_64 right, 60 frames)...", flush=True)
        env_split = dict(env_bench, MODE="split")
        r_split = subprocess.run(
            ["node", "session/bench.mjs", "--frames", "60", "--output", str(split_out)],
            cwd=str(doom_repo), env=env_split, check=False,
        )

        print("[B2] Running DoomSwarm WAN unpaced recovery (60 frames, live switch at tic 31 -> Mac warm spare)...", flush=True)
        env_rec_unpaced = dict(env_bench, MODE="recovery")
        r_rec_unpaced = subprocess.run(
            ["node", "session/bench.mjs", "--frames", "60", "--switch-at", "31", "--output", str(rec_unpaced_out)],
            cwd=str(doom_repo), env=env_rec_unpaced, check=False,
        )

        print("[B3] Running DoomSwarm WAN 35 Hz paced recovery (120 frames, admission-window boundary test)...", flush=True)
        env_rec = dict(env_bench, MODE="recovery")
        r_rec = subprocess.run(
            ["node", "session/bench.mjs", "--frames", "120", "--paced", "--switch-at", "61", "--output", str(rec_out)],
            cwd=str(doom_repo), env=env_rec, check=False,
        )

        capture_info: dict[str, Any] | None = None
        if capture_frames:
            frames_dir = out_dir / "doom_frames"
            print(f"[B4] Capturing 90 live WAN recovery frames + per-frame stats -> {frames_dir}...", flush=True)
            cap_script = doom_repo / "scripts" / "capture-wan-frames.mjs"
            r_cap = subprocess.run(
                [
                    "node", str(cap_script),
                    "--doom-repo", str(doom_repo),
                    "--out-dir", str(frames_dir),
                    "--frames", "90",
                    "--switch-at", "46",
                ],
                cwd=str(doom_repo), env=env_bench, check=False,
            )
            meta_file = frames_dir / "frames_meta.json"
            if meta_file.is_file():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                capture_info = {
                    "exit_code": r_cap.returncode,
                    "total_frames": meta.get("totalFrames"),
                    "switch_at": meta.get("switchAt"),
                    "all_exact_match": meta.get("allExactMatch"),
                    "mismatched_frames": meta.get("mismatchedFrames"),
                    "sha256": meta.get("sha256"),
                    "frames_dir": str(frames_dir.name),
                }
            else:
                capture_info = {"exit_code": r_cap.returncode}

        def _load_or(path: pathlib.Path, rc: int) -> dict[str, Any]:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"exit_code": rc}

        summary = {
            "schema": "doomswarm/wan-physical-report/v1",
            "run_class": "multi-host-wan-public-hyperdht",
            "hosts": {
                "left_and_spare": f"{platform.system()} {platform.machine()}",
                "mac_power_mode": power_mode,
                "right_wan": "Linux x86_64 (Google Colab)",
            },
            "local_native_paced_120": _load_or(local_native_out, r_local_native.returncode),
            "local_dht_split_paced_120": _load_or(local_split_out, r_local_split.returncode),
            "split_unpaced_60": _load_or(split_out, r_split.returncode),
            "recovery_unpaced_60": _load_or(rec_unpaced_out, r_rec_unpaced.returncode),
            "recovery_paced_120": _load_or(rec_out, r_rec.returncode),
            "frame_capture": capture_info,
        }
        (out_dir / "wan_doom_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"[B] Saved DoomSwarm WAN report -> {out_dir / 'wan_doom_report.json'} "
            f"(local_native={r_local_native.returncode}, local_split={r_local_split.returncode}, "
            f"wan_split={r_split.returncode}, wan_rec_unpaced={r_rec_unpaced.returncode}, wan_rec_paced={r_rec.returncode})",
            flush=True,
        )
        return summary
    finally:
        for p in reversed(procs):
            _kill_proc(p, signal.SIGTERM)
        shutil.rmtree(state_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Mac <-> Colab real WAN benchmarks over public HyperDHT")
    parser.add_argument("--colab-json", required=True, help="Path to JSON printed by Colab Cell 3 (or '-' for stdin)")
    parser.add_argument("--model-file", type=pathlib.Path, required=True, help="Local Gemma 2 9B Q4_K_M GGUF path")
    parser.add_argument("--llama-server-bin", type=pathlib.Path, required=True, help="Local llama-server binary path")
    parser.add_argument("--doom-repo", type=pathlib.Path, default=DEFAULT_DOOM_REPO)
    parser.add_argument("--node-modules", type=pathlib.Path, help="node_modules containing hyperdht")
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--power-mode", default="unspecified", help="Host power profile tag (e.g. low-power, high-power)")
    parser.add_argument("--capture-doom-frames", action="store_true", help="Also capture 90 RGB frames + stats from live WAN recovery")
    parser.add_argument("--skip-doom", action="store_true")
    args = parser.parse_args()

    raw = sys.stdin.read() if args.colab_json == "-" else pathlib.Path(args.colab_json).read_text(encoding="utf-8")
    colab = json.loads(raw)

    node_modules = args.node_modules or (args.doom_repo / "node_modules")
    if not (node_modules / "hyperdht").exists():
        raise SystemExit(f"hyperdht not found in {node_modules}; pass --node-modules")

    _run_swarm_wan(
        colab,
        model_file=args.model_file,
        llama_bin=args.llama_server_bin,
        node_modules=node_modules,
        out_dir=args.out_dir,
        power_mode=args.power_mode,
    )
    if not args.skip_doom:
        _run_doom_wan(
            colab,
            doom_repo=args.doom_repo,
            out_dir=args.out_dir,
            power_mode=args.power_mode,
            capture_frames=args.capture_doom_frames,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
