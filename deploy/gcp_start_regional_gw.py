#!/usr/bin/env python3
"""Start a regional SwarmGateway on a GCP VM backed by HyperDHT-forwarded voters & provider,
and expose that regional Gateway over public HyperDHT.

Prints a single JSON line with `{"ready": true, "gateway_key": "<64-hex>"}`.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

WORK = pathlib.Path("/opt/wan/work")
STATE = pathlib.Path("/opt/wan/state")
DHT_DIR = pathlib.Path("/opt/wan/dht")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_ready_json(log_path: pathlib.Path, timeout_s: float = 45.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if log_path.is_file():
            for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith("{"):
                    try:
                        obj = json.loads(line)
                        if obj.get("ready"):
                            return obj
                    except ValueError:
                        pass
        time.sleep(0.2)
    tail = log_path.read_text(encoding="utf-8", errors="ignore")[-800:] if log_path.is_file() else ""
    raise TimeoutError(f"{log_path.name} did not report ready JSON:\n{tail}")


def spawn_bg(cmd: list[str], log_path: pathlib.Path, *, env: dict[str, str], cwd: pathlib.Path) -> int:
    f = log_path.open("w", encoding="utf-8")
    p = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return p.pid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Unique short label (e.g. gw-us-aligned)")
    ap.add_argument("--network-id", required=True)
    ap.add_argument("--secret-hex", required=True)
    ap.add_argument("--voter", action="append", required=True, help="'local:PORT' or 'dht:HEXKEY'")
    ap.add_argument("--provider", action="append", required=True, help="'local:PORT' or 'dht:HEXKEY'")
    args = ap.parse_args()

    swarm_root = WORK / "swarm-inference"
    env_node = os.environ.copy()
    env_node["NODE_PATH"] = str(DHT_DIR / "node_modules")
    env_py = os.environ.copy()
    env_py["PYTHONPATH"] = str(swarm_root)

    fwd_specs: list[str] = []
    voter_eps: list[str] = []
    prov_eps: list[str] = []

    def resolve_ep(spec: str) -> str:
        kind, val = spec.split(":", 1)
        if kind == "local":
            return f"http://127.0.0.1:{int(val)}"
        if kind == "dht":
            port = free_port()
            fwd_specs.append(f"127.0.0.1:{port}={val}")
            return f"http://127.0.0.1:{port}"
        raise ValueError(f"bad spec: {spec}")

    for v in args.voter:
        voter_eps.append(resolve_ep(v))
    for p in args.provider:
        prov_eps.append(resolve_ep(p))

    gw_port = free_port()
    gw_ep = f"http://127.0.0.1:{gw_port}"

    pids: list[int] = []
    # Start forwarder + exposer in a single dht_tunnel process!
    tun_cmd = ["node", str(swarm_root / "deploy" / "dht_tunnel.mjs"), "--expose", f"gw=127.0.0.1:{gw_port}"]
    for fs in fwd_specs:
        tun_cmd += ["--forward", fs]
    tun_log = STATE / f"tun_{args.tag}.log"
    pids.append(spawn_bg(tun_cmd, tun_log, env=env_node, cwd=swarm_root))
    tun_info = wait_ready_json(tun_log, timeout_s=60.0)

    sink_db = STATE / f"sink_{args.tag}.sqlite"
    if sink_db.exists():
        sink_db.unlink()
    gw_cmd = [
        sys.executable, "-m", "swarm_inference.cli", "gateway",
        "--endpoint", gw_ep,
        "--gateway-id", args.tag,
        "--network-id", args.network_id,
        "--secret-hex", args.secret_hex,
        "--sink-db", str(sink_db),
        "--probe-timeout-s", "15",
        "--step-timeout-s", "90",
        "--voter-timeout-s", "15",
        "--request-timeout-s", "90",
    ]
    for ve in voter_eps:
        gw_cmd += ["--voter", ve]
    for pe in prov_eps:
        gw_cmd += ["--provider", pe]

    gw_log = STATE / f"gw_{args.tag}.log"
    pids.append(spawn_bg(gw_cmd, gw_log, env=env_py, cwd=swarm_root))
    wait_ready_json(gw_log, timeout_s=30.0)

    # Record pids
    pid_file = STATE / "pids.json"
    existing = json.loads(pid_file.read_text(encoding="utf-8")) if pid_file.is_file() else []
    pid_file.write_text(json.dumps(existing + pids), encoding="utf-8")

    print(json.dumps({"ready": True, "tag": args.tag, "gateway_key": tun_info["exposed"]["gw"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
