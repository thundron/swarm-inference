#!/usr/bin/env python3
"""Bootstrap and launch HyperDHT-exposed swarm-inference + DoomSwarm services on a GCP VM.

Binds all HTTP services strictly to 127.0.0.1 and exposes them only over public
HyperDHT (Noise E2E encrypted, zero open inbound ports).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time

WORK = pathlib.Path("/opt/wan/work")
STATE = pathlib.Path("/opt/wan/state")
DHT_DIR = pathlib.Path("/opt/wan/dht")


def wait_base_ready(timeout_s: float = 240.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pathlib.Path("/opt/wan/.base_ready").is_file() and shutil.which("node"):
            return
        time.sleep(1.0)
    raise TimeoutError("/opt/wan/.base_ready did not appear")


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
        time.sleep(0.25)
    tail = log_path.read_text(encoding="utf-8", errors="ignore")[-800:] if log_path.is_file() else ""
    raise TimeoutError(f"{log_path.name} did not report ready JSON:\n{tail}")


def wait_file(path: pathlib.Path, timeout_s: float = 45.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            val = path.read_text(encoding="utf-8").strip()
            if len(val) == 64:
                return val
        time.sleep(0.25)
    raise TimeoutError(f"{path} did not appear")


def stop_existing() -> None:
    pid_file = STATE / "pids.json"
    if pid_file.is_file():
        try:
            for pid in json.loads(pid_file.read_text(encoding="utf-8")):
                try:
                    os.kill(int(pid), 15)
                except OSError:
                    pass
            time.sleep(0.5)
        except Exception:
            pass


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
    ap.add_argument("--node-name", required=True)
    ap.add_argument("--region", required=True)
    ap.add_argument("--zone", required=True)
    ap.add_argument("--network-id", required=True)
    ap.add_argument("--secret-hex", required=True)
    ap.add_argument("--model-alias", default="gemma-2-9b")
    ap.add_argument("--model-revision", default="q4km-pinned")
    ap.add_argument("--kit-tar", default="/tmp/wan-kit.tar.gz")
    args = ap.parse_args()

    wait_base_ready()
    stop_existing()

    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)
    STATE.mkdir(parents=True, exist_ok=True)
    for f in STATE.glob("*.sqlite*"):
        f.unlink()
    for f in STATE.glob("*.key"):
        f.unlink()

    subprocess.run(["tar", "-xzf", args.kit_tar, "-C", str(WORK)], check=True)
    swarm_root = WORK / "swarm-inference"
    doom_root = WORK / "doom"

    # Install hyperdht once
    if not (DHT_DIR / "node_modules" / "hyperdht").exists():
        DHT_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["npm", "init", "-y"], cwd=str(DHT_DIR), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["npm", "install", "--no-audit", "--no-fund", "hyperdht"], cwd=str(DHT_DIR), check=True, stdout=subprocess.DEVNULL)

    (doom_root / "node_modules").mkdir(parents=True, exist_ok=True)
    link_target = doom_root / "node_modules" / "hyperdht"
    if link_target.is_symlink() or link_target.exists():
        link_target.unlink()
    link_target.symlink_to(DHT_DIR / "node_modules" / "hyperdht")

    # Build DoomSwarm native worker using engine/build.sh (verifies exact pinned SHAs)
    doom_build = doom_root / "build"
    doom_build.mkdir(parents=True, exist_ok=True)
    if not shutil.which("patch"):
        subprocess.run(["sudo", "apt-get", "install", "-y", "-qq", "patch"], check=True, stdout=subprocess.DEVNULL)

    cached_bin = pathlib.Path("/opt/wan/doom-worker")
    cached_wad = pathlib.Path("/opt/wan/freedoom1-pinned.wad")
    if cached_bin.is_file() and cached_wad.is_file():
        shutil.copy2(cached_bin, doom_build / "doom-worker")
        shutil.copy2(cached_wad, doom_build / "freedoom1.wad")
    else:
        subprocess.run(["sh", str(doom_root / "engine" / "build.sh")], cwd=str(doom_root), check=True)
        shutil.copy2(doom_build / "doom-worker", cached_bin)
        shutil.copy2(doom_build / "freedoom1.wad", cached_wad)

    wad_sha = hashlib.sha256((doom_build / "freedoom1.wad").read_bytes()).hexdigest()

    pids: list[int] = []
    env_py = os.environ.copy()
    env_py["PYTHONPATH"] = str(swarm_root)

    # 1. Start two local voters + one fast deterministic provider (for pure network/quorum isolation)
    va_log = STATE / "voter_a.log"
    vb_log = STATE / "voter_b.log"
    pd_log = STATE / "provider_det.log"

    pids.append(spawn_bg(
        [sys.executable, "-m", "swarm_inference.cli", "voter",
         "--endpoint", "http://127.0.0.1:8701", "--voter-id", f"voter-{args.node_name}-a",
         "--db", str(STATE / "voter_a.sqlite"),
         "--network-id", args.network_id, "--secret-hex", args.secret_hex],
        va_log, env=env_py, cwd=swarm_root,
    ))
    pids.append(spawn_bg(
        [sys.executable, "-m", "swarm_inference.cli", "voter",
         "--endpoint", "http://127.0.0.1:8702", "--voter-id", f"voter-{args.node_name}-b",
         "--db", str(STATE / "voter_b.sqlite"),
         "--network-id", args.network_id, "--secret-hex", args.secret_hex],
        vb_log, env=env_py, cwd=swarm_root,
    ))
    pids.append(spawn_bg(
        [sys.executable, "-m", "swarm_inference.cli", "provider",
         "--endpoint", "http://127.0.0.1:8802", "--provider-id", f"prov-{args.node_name}-det",
         "--mode", "private", "--model", f"{args.model_alias}={args.model_revision}",
         "--network-id", args.network_id, "--secret-hex", args.secret_hex],
        pd_log, env=env_py, cwd=swarm_root,
    ))
    wait_ready_json(va_log)
    wait_ready_json(vb_log)
    wait_ready_json(pd_log)

    # 2. Expose voters & det provider over public HyperDHT
    env_node = os.environ.copy()
    env_node["NODE_PATH"] = str(DHT_DIR / "node_modules")
    tun_log = STATE / "dht_expose.log"
    pids.append(spawn_bg(
        ["node", str(swarm_root / "deploy" / "dht_tunnel.mjs"),
         "--expose", "voter_a=127.0.0.1:8701",
         "--expose", "voter_b=127.0.0.1:8702",
         "--expose", "provider_det=127.0.0.1:8802"],
        tun_log, env=env_node, cwd=swarm_root,
    ))
    tun_info = wait_ready_json(tun_log, timeout_s=60.0)

    # 3. Start DoomSwarm left + right workers on public HyperDHT
    for role in ("left", "right"):
        env_d = os.environ.copy()
        env_d.update({
            "ROLE": role,
            "DHT_BOOTSTRAP": "public",
            "READY_FILE": str(STATE / f"doom_{role}.key"),
            "DOOM_ENGINE": str(doom_build / "doom-worker"),
            "DOOM_WAD": str(doom_build / "freedoom1.wad"),
        })
        pids.append(spawn_bg(
            ["node", str(doom_root / "transport" / "worker.mjs")],
            STATE / f"doom_{role}.log",
            env=env_d,
            cwd=doom_root,
        ))
    doom_left_key = wait_file(STATE / "doom_left.key", timeout_s=60.0)
    doom_right_key = wait_file(STATE / "doom_right.key", timeout_s=60.0)

    (STATE / "pids.json").write_text(json.dumps(pids), encoding="utf-8")
    manifest = {
        "ready": True,
        "node_name": args.node_name,
        "region": args.region,
        "zone": args.zone,
        "os": platform.system(),
        "arch": platform.machine(),
        "wad_sha256": wad_sha,
        "exposed": tun_info["exposed"],
        "doom_left_key": doom_left_key,
        "doom_right_key": doom_right_key,
    }
    (STATE / "node_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
