"""Docker Compose orchestrator for the layer-pipeline lab.

Requires Python 3 and Docker Compose v2 or newer. Run from any directory:
``python -m lab.runner --help``. Artifacts and results are written under
``runs/`` at the repository root, outside the ``lab/`` build context.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from lab.model import HEADER_SIZE, MODEL_SPECS, ModelSpec, parse_checkpoint_header

LAB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = LAB_DIR.parent
RUNS_DIR = PROJECT_ROOT / 'runs'
DOCKERFILE = LAB_DIR / 'Dockerfile'
IMAGE = 'swarm-layer-lab:local'
HEALTHCHECK = ('import socket; socket.create_connection((\'127.0.0.1\', 7801), 2).close()')
CHUNK_BYTES = 1 << 20


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser for the lab runner."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='stories260K', choices=sorted(MODEL_SPECS),
                   help='pinned TinyStories checkpoint to serve')
    p.add_argument('--peers', type=int, default=6, help='resident workers (replicas assigned round robin)')
    p.add_argument('--stages', type=int, default=2, help='active workers per route (1..5)')
    p.add_argument('--rtts', default='0,50,200', help='comma-separated target RTTs (ms) per active link')
    p.add_argument('--rate', type=int, default=100, help='per-worker egress Mbit/s')
    p.add_argument('--tokens', type=int, default=12)
    p.add_argument('--repeat', type=int, default=2)
    p.add_argument('--profile', default=None, help='per-peer one-way delay multipliers, e.g. 1,1,0.5,2')
    p.add_argument('--prompt-ids', default='1', help='comma-separated fixed prompt token IDs (1 = BOS)')
    p.add_argument('--draft-lengths', help='fixed-route speculative sweep, e.g. 0,2,4,8 (0 = ordinary decoding)')
    p.add_argument('--migration', action='store_true', help='three-worker live handoff suite, 64-token budget')
    p.add_argument('--prefix-suite', action='store_true',
                   help='compare full and incremental KV handoffs across prompt lengths')
    p.add_argument('--cutover-suite', action='store_true',
                   help='paired direct-ack and wait-vs-freeze experiments at 384 positions')
    return p


def validate_args(args: argparse.Namespace) -> None:
    """Normalise suite flags in place and reject invalid dimensions.

    Raises:
        ValueError: with a message suitable for ``parser.error``.
    """
    if args.cutover_suite:
        args.prefix_suite = True
    if args.prefix_suite:
        args.migration = True
    if args.migration:
        args.stages, args.peers, args.tokens = 2, 3, 64
    args.lengths = [] if args.draft_lengths is None else [int(v) for v in args.draft_lengths.split(',')]
    if args.lengths and (0 not in args.lengths or any(not 0 <= k <= 32 for k in args.lengths)):
        raise ValueError('draft lengths must include 0 and stay within 0..32')
    args.rtts_list = [float(v) for v in args.rtts.split(',')]
    args.mult = [float(v) for v in args.profile.split(',')] if args.profile else [1.0] * args.peers
    args.prompt = [int(v) for v in args.prompt_ids.split(',')]
    checks = [
        (1 <= args.stages <= 5 and args.stages <= args.peers <= 128, 'stages must be 1..5 and peers stages..128'),
        (len(args.mult) == args.peers and all(0 <= v <= 10 for v in args.mult), 'profile must give one multiplier per peer (0..10)'),
        (all(0 <= v <= 5000 for v in args.rtts_list), 'RTTs must be 0..5000 ms'),
        (1 <= args.rate <= 10000, 'rate must be 1..10000 Mbit/s'),
        (2 <= args.tokens <= 512, 'tokens must be 2..512'),
        (args.repeat >= 1, 'repeat must be at least 1'),
        (0 < len(args.prompt) <= 513 - args.tokens, 'prompt length plus tokens exceeds the 512-position context'),
        (all(v >= 0 for v in args.prompt), 'prompt IDs must be non-negative'),
    ]
    for ok, message in checks:
        if not ok:
            raise ValueError(message)


def validate_against_model(args: argparse.Namespace, cfg) -> None:
    """Check prompt IDs and context length against the checkpoint geometry.

    Raises:
        ValueError: if a prompt token is outside the vocabulary or the context overflows.
    """
    if any(v >= cfg.vocab_size for v in args.prompt):
        raise ValueError(f'prompt IDs must be below the vocabulary size {cfg.vocab_size}')
    if len(args.prompt) + args.tokens > cfg.seq_len + 1:
        raise ValueError(f'prompt plus tokens exceeds the model context of {cfg.seq_len} positions')


def run(cmd, capture: bool = False) -> str:
    """Run ``cmd`` with ``check=True``; return stdout when ``capture`` is set.

    Raises:
        subprocess.CalledProcessError: if the command fails.
    """
    completed = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE if capture else None)
    return completed.stdout or ''


def _digest_file(path: Path) -> str:
    """Stream ``path`` through SHA-256 without loading it fully into memory."""
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b''):
            h.update(block)
    return h.hexdigest()


def fetch_checkpoint(spec: ModelSpec, artifacts: Path) -> Path:
    """Download the pinned checkpoint if needed and verify its digest.

    Raises:
        RuntimeError: if the downloaded or cached file does not match ``spec.sha256``.
    """
    checkpoint = artifacts / spec.filename
    if not checkpoint.exists():
        tmp = checkpoint.with_suffix('.part')
        run(['curl', '-fL', '--retry', '2', spec.url, '-o', str(tmp)])
        if _digest_file(tmp) != spec.sha256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f'downloaded {spec.name} failed its pinned SHA-256 check')
        tmp.replace(checkpoint)
    elif _digest_file(checkpoint) != spec.sha256:
        raise RuntimeError(f'cached {checkpoint} does not match the pinned SHA-256; delete it and rerun')
    return checkpoint


def build_image() -> None:
    """Build the lab image from the repository root."""
    run(['docker', 'build', '-f', str(DOCKERFILE), '-t', IMAGE, str(PROJECT_ROOT)])


def prepare_shards(checkpoint: Path, folder: Path, stages: int) -> None:
    """Write shard archives into ``folder`` inside a throwaway container."""
    run(['docker', 'run', '--rm', '-v', f'{checkpoint}:/checkpoint:ro', '-v', f'{folder}:/out',
         IMAGE, 'python', '-m', 'lab.model', '/checkpoint', '/out', str(stages)])


def build_services(args, folder: Path) -> dict:
    """Describe the Compose services: a local baseline plus ``peers`` workers."""
    services = {}
    stages = args.stages
    for i in range(-1, args.peers):
        name = 'baseline' if i < 0 else f'p{i}'
        shard = 'full' if i < 0 else f'stage{i % stages}'
        service = {
            'image': IMAGE,
            'volumes': [f'{folder}/{shard}.npz:/stage.npz:ro'],
            'healthcheck': {'test': ['CMD', 'python', '-c', HEALTHCHECK], 'interval': '3s',
                            'timeout': '3s', 'retries': 30},
        }
        if args.migration and i in (1, 2):
            service['volumes'] = [f'{folder}/stage1.npz:/stage.npz:ro']
            service['command'] = ['python', '-m', 'lab.migrate', 'serve', 'b' if i == 1 else 'c']
        if i >= 0:
            service['cap_add'] = ['NET_ADMIN']
        if args.lengths and i == 0:
            service['volumes'].append(f'{folder}/draft.npz:/draft.npz:ro')
        services[name] = service
    return services


class Lab:
    """Compose-backed session that runs one benchmark plan and collects results."""

    def __init__(self, args, compose: list, prompt: list):
        self.args = args
        self.compose = compose
        self.prompt = prompt
        self.results: list = []

    def exec_json(self, service: str, *cmd: str) -> dict:
        """Run a command inside ``service`` and decode its JSON stdout."""
        return json.loads(run(self.compose + ['exec', '-T', service, *cmd], capture=True))

    def bench(self, source: str, route: list, repeats: int, prompt: list) -> dict:
        """Time decoding from ``source`` through ``route`` using ``repeats`` trials."""
        req = json.dumps(dict(route=route, n=self.args.tokens, prompt=prompt, repeat=repeats))
        return self.exec_json(source, 'python', '-m', 'lab.worker', req)

    def report(self, target, route, r: dict) -> None:
        """Print a one-line summary and store the raw record."""
        rtts = [round(x, 1) for x in r['trials'][0]['rtts_ms']]
        print(f"{str(target):>8}  {','.join(route):18s} RTTs={rtts} ms  TTFT={r['ttft_ms']:.2f} ms"
              f"  ITL={r['itl_p50_ms']:.2f} ms  {r['decode_tok_s']:.2f} tok/s", flush=True)
        self.results.append(dict(target_rtt_ms=target, route=route, **r))

    def run_prefix_suite(self, tokens: list) -> None:
        """Compare stop-and-copy, prefix, reuse, and decide arms across prompt lengths."""
        args = self.args
        for ctx in ([384] if args.cutover_suite else [1, 128, 384]):
            prompt = [1] + ([403, 407, 261, 378] * ctx)[:ctx - 1]
            ref = self.bench('baseline', [], 1, prompt)['trials'][0]['tokens']
            for rep in range(args.repeat):
                scenarios = [('long', 64), ('short', 23), ('transient', 64)]
                if args.cutover_suite:
                    scenarios.append(('fault', 38))
                for scenario, n in scenarios:
                    arms = ['stop', 'prefix', 'reuse', 'decide'] if args.cutover_suite else ['stop', 'prefix']
                    shift = rep % len(arms)
                    arms = arms[shift:] + arms[:shift]
                    for policy in (['cutfail'] if scenario == 'fault' else arms):
                        r = self.exec_json('p0', 'python', '-m', 'lab.migrate', 'prefix',
                                           scenario, policy, str(n), str(ctx))
                        if r['tokens'] != ref[:n]:
                            raise RuntimeError(f'prefix arm {policy} changed the greedy tokens')
                        if scenario == 'fault' and not (any(e[0] == 'abort' for e in r['events'])
                                                        and not r['switch_after']):
                            raise RuntimeError('fault scenario did not abort cleanly')
                        self.results.append(dict(rep=rep, **r))
                        print(ctx, scenario, policy, round(r['total_s'], 3), r['events'],
                              r['unused_kv_bytes'], flush=True)

    def run_migration_suite(self, tokens: list) -> None:
        """Run live-handoff cases with forced, abort, and policy-driven cutovers."""
        cases = [('long', 'force', 64), ('long', 'abort', 64)] + [
            (s, p, n) for s, n in [('long', 64), ('short', 23), ('transient', 64)]
            for p in ['stay', 'warm', 'adapt']]
        for rep in range(self.args.repeat):
            for scenario, policy, n in (cases if rep % 2 == 0 else cases[::-1]):
                r = self.exec_json('p0', 'python', '-m', 'lab.migrate', scenario, policy, str(n))
                if r['tokens'] != tokens[:n]:
                    raise RuntimeError(f'migration {scenario}/{policy} changed the greedy tokens')
                actions = [e['action'] for e in r['events']]
                if policy == 'force' and 'switch' not in actions:
                    raise RuntimeError('forced cutover did not switch')
                if policy == 'abort' and 'abort' not in actions:
                    raise RuntimeError('abort case did not abort')
                self.results.append(dict(rep=rep, **r))
                print(scenario, policy, round(r['total_s'], 3), r['events'], flush=True)

    def run_rtt_suite(self, tokens: list, target: float) -> None:
        """Apply the RTT profile and run speculative or ordinary route benchmarks."""
        args = self.args
        N, S = args.peers, args.stages

        def shape(i):
            delay = target * args.mult[i] / 2
            run(self.compose + ['exec', '-T', f'p{i}', 'tc', 'qdisc', 'replace', 'dev', 'eth0', 'root',
                                'netem', 'limit', '10000', 'delay', f'{delay:.3f}ms',
                                'rate', f'{args.rate}mbit'])

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, N)) as pool:
            list(pool.map(shape, range(N)))
        if args.lengths:
            route = [f'p{i}' for i in range(S)]
            for rep in range(args.repeat):
                for k in (args.lengths if rep % 2 == 0 else args.lengths[::-1]):
                    req = json.dumps(dict(route=route[1:], k=k, prompt=args.prompt, n=args.tokens))
                    r = self.exec_json(route[0], 'python', '-m', 'lab.spec', req)
                    if r['tokens'] != tokens:
                        raise RuntimeError(f'greedy mismatch at k={k}, RTT={target}')
                    self.results.append(dict(target_rtt_ms=target, route=route, k=k, rep=rep, **r))
                    print(f"RTT={target:g} k={k} TTFT={r['ttft_ms']:.2f}ms "
                          f"commits/call={r['committed_per_call']:.2f} {r['decode_tok_s']:.2f} tok/s",
                          flush=True)
            return
        for rep in range(args.repeat):
            route = [f'p{ids[rep % len(ids)]}' for ids in
                     (list(range(stage, N, S)) for stage in range(S))]
            r = self.bench(route[0], route[1:], 1, args.prompt)
            self.report(target, route, r)
            if r['trials'][0]['tokens'] != tokens:
                raise RuntimeError('split tokens differ from the local reference')


def main(argv=None) -> int:
    """Run the lab plan described by ``argv``; return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    spec = MODEL_SPECS[args.model]
    artifacts = RUNS_DIR / 'artifacts'
    artifacts.mkdir(parents=True, exist_ok=True)
    try:
        build_image()
        checkpoint = fetch_checkpoint(spec, artifacts)
        with checkpoint.open('rb') as handle:
            cfg = parse_checkpoint_header(handle.read(HEADER_SIZE))
        validate_against_model(args, cfg)
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1

    project = 'layerlab-' + uuid.uuid4().hex[:10]
    folder = artifacts / project
    folder.mkdir()
    config = folder / 'compose.json'
    compose = ['docker', 'compose', '-p', project, '-f', str(config)]
    started = False
    status = 0
    try:
        prepare_shards(checkpoint, folder, args.stages)
        config.write_text(json.dumps({'services': build_services(args, folder),
                                      'networks': {'default': {'internal': True}}}))
        lab = Lab(args, compose, args.prompt)
        started = True
        run(compose + ['up', '-d', '--wait', '--wait-timeout', '180'])
        ref = lab.bench('baseline', [], args.repeat, args.prompt)
        lab.report('local', ['baseline'], ref)
        tokens = ref['trials'][0]['tokens']
        if not all(t['tokens'] == tokens for t in ref['trials']):
            raise RuntimeError('local reference trials disagree')
        if args.prefix_suite:
            lab.run_prefix_suite(tokens)
        elif args.migration:
            if args.prompt != [1] or args.lengths:
                raise RuntimeError('migration suites use the BOS-only prompt without speculation')
            lab.run_migration_suite(tokens)
        for target in ([] if args.migration else args.rtts_list):
            lab.run_rtt_suite(tokens, target)
        out = RUNS_DIR / 'results' / f'{project}.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                   'model': args.model, 'args': {k: v for k, v in vars(args).items()
                                                                  if k not in ('rtts_list', 'mult', 'prompt', 'lengths')},
                                   'runs': lab.results}, indent=2))
        print('PASS: identical token IDs. Results:', out, flush=True)
    except (RuntimeError, subprocess.CalledProcessError, OSError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        status = 1
    finally:
        if started:
            subprocess.run(compose + ['down', '--remove-orphans'], check=False)
        shutil.rmtree(folder, ignore_errors=True)
    return status


if __name__ == '__main__':
    raise SystemExit(main())
