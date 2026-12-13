#!/usr/bin/env python3
"""Package a small, OSS-clean tarball for uploading to Google Colab (no GitHub repo required).

Includes:
  - swarm_inference/ (stdlib Python runtime)
  - deploy/: every non-test, non-.ipynb file (colab_worker.py, multi_host_bench.py,
    dht_tunnel.mjs, mac_wan_runner.py, gcp_*.py, gcp_vm_setup.sh, ...). Test files
    (test_*.py, test_*.mjs) and the .ipynb notebook are excluded.
  - Optional DoomSwarm headless worker build files (engine/, transport/, shared/, swarm/)

Never includes secrets, keys, results/, SQLite files, personal paths, or binaries.
"""
from __future__ import annotations

import argparse
import io
import os
import pathlib
import tarfile

SWARM_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DOOM_ROOT = SWARM_ROOT.parent / "doom-distributed-rendering"
DEFAULT_OUT = SWARM_ROOT / "results" / "wan-kit.tar.gz"

SWARM_DIRS = ("swarm_inference", "deploy")
SWARM_EXCLUDE = {"__pycache__", ".DS_Store"}
SWARM_EXCLUDE_EXT = {".pyc", ".pyo", ".sqlite", ".db", ".ipynb", ".gz", ".tar"}

DOOM_FILES = (
    "package.json",
    "engine/build.sh",
    "engine/worker.c",
    "engine/doomgeneric.patch",
)
DOOM_DIRS = ("shared", "transport", "swarm")


def _add_tree(tf: tarfile.TarFile, root: pathlib.Path, rel_dir: str, prefix: str) -> int:
    count = 0
    base = root / rel_dir
    if not base.is_dir():
        return 0
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SWARM_EXCLUDE and not d.startswith("."))
        for fn in sorted(filenames):
            if fn in SWARM_EXCLUDE or fn.endswith(".test.mjs") or fn.startswith("test_"):
                continue
            p = pathlib.Path(dirpath) / fn
            if p.suffix in SWARM_EXCLUDE_EXT:
                continue
            rel = p.relative_to(root).as_posix()
            tf.add(p, arcname=f"{prefix}/{rel}", recursive=False)
            count += 1
    return count


def build_kit(out_path: pathlib.Path, doom_root: pathlib.Path | None) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    swarm_count = 0
    doom_count = 0
    with tarfile.open(out_path, "w:gz") as tf:
        for d in SWARM_DIRS:
            swarm_count += _add_tree(tf, SWARM_ROOT, d, "swarm-inference")
        if doom_root and doom_root.is_dir():
            for rel in DOOM_FILES:
                p = doom_root / rel
                if p.is_file():
                    tf.add(p, arcname=f"doom/{rel}", recursive=False)
                    doom_count += 1
            for d in DOOM_DIRS:
                doom_count += _add_tree(tf, doom_root, d, "doom")
    return swarm_count, doom_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Build OSS-clean WAN Colab upload tarball")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--doom-root", type=pathlib.Path, default=DEFAULT_DOOM_ROOT)
    parser.add_argument("--no-doom", action="store_true")
    args = parser.parse_args()

    doom_root = None if args.no_doom else args.doom_root
    sc, dc = build_kit(args.out, doom_root)
    size_kb = args.out.stat().st_size / 1024.0
    print(f"Built {args.out} ({size_kb:.1f} KiB): {sc} swarm-inference files, {dc} doom files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
