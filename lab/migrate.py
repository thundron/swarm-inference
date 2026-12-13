"""Live KV-cache migration between pipeline peers, with cutover policy helpers.

Peers ``p1`` (role ``b``) and ``p2`` (role ``c``) hold interchangeable final
stages. The coordinator streams activations to the live peer and may move the
session's KV cache to the standby. Each peer keeps its state in a
:class:`MigrationState` guarded by one lock.

CLI forms (run inside the coordinator container):

* ``python -m lab.migrate serve {b|c}`` serves a migration peer.
* ``python -m lab.migrate SCENARIO POLICY N`` runs one trial.
* ``python -m lab.migrate prefix SCENARIO POLICY N CONTEXT`` runs a prefix trial.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import socketserver
import statistics
import struct
import subprocess
import sys
import threading
import time
import uuid
import concurrent.futures

from lab.model import Stage, kv_bytes_per_position, require_numpy
from lab.worker import DEFAULT_STAGE_PATH, CHUNK_BYTES, Link, ProtocolError, dial

PEER_B = 'p1'
PEER_C = 'p2'
NETEM_RATE_BITS_S = 100_000_000
NETEM_RATE_BYTES_S = NETEM_RATE_BITS_S // 8
"""Configured link rate; the bandwidth prior until a measured transfer replaces it."""
RECEIPT_TIMEOUT_S = 12
NO_REPLY = object()
clock = time.perf_counter


def frame(obj) -> bytes:
    """Encode a control message as JSON bytes."""
    return json.dumps(obj).encode()


def rpc(conn, op, **kw) -> dict:
    """Send one control message and decode the JSON reply."""
    return json.loads(conn.call(frame(dict(op=op, **kw))))


def shape(ms: float) -> None:
    """Apply a netem delay and 100 Mbit/s rate to ``eth0`` (requires NET_ADMIN)."""
    subprocess.run(['tc', 'qdisc', 'replace', 'dev', 'eth0', 'root', 'netem',
                    'delay', f'{ms}ms', 'rate', '100mbit'], check=True)


# --- Policy helpers (pure stdlib) -------------------------------------------

def estimate_transfer_s(nbytes: int, bandwidth_bytes_s: float) -> float:
    """Seconds to move ``nbytes`` at ``bandwidth_bytes_s``.

    Raises:
        ValueError: on negative sizes or a non-positive bandwidth.
    """
    if nbytes < 0:
        raise ValueError('nbytes must be non-negative')
    if bandwidth_bytes_s <= 0:
        raise ValueError('bandwidth must be positive')
    return nbytes / bandwidth_bytes_s


def update_bandwidth(prior: float, nbytes: int, seconds: float) -> float:
    """Return the measured bandwidth when a transfer completed, else ``prior``."""
    if nbytes > 0 and seconds > 0:
        return nbytes / seconds
    return prior


def moved_kv_bytes_per_position(first: Stage) -> int:
    """KV bytes per position for the shard that holds the rest of the model.

    In a two-stage route the migrating shard owns every layer not held by the
    coordinator's first stage.
    """
    cfg = first.model_config
    return kv_bytes_per_position(cfg, cfg.n_layers - first.n)


def freeze_estimate_ms(bytes_per_position: int, pos: int, gaps_ms, bandwidth_bytes_s: float) -> float:
    """Estimated stop-and-copy freeze: three slow legs plus the full KV transfer."""
    slow_leg_ms = max(gaps_ms[-4:]) if gaps_ms else 0.0
    transfer_ms = 1000 * estimate_transfer_s(pos * bytes_per_position, bandwidth_bytes_s)
    return 3 * slow_leg_ms + transfer_ms


def should_cutover(gaps_ms, remaining: int, near_ms: float, freeze_ms: float) -> bool:
    """Decide whether a cutover pays for its freeze.

    Requires four consecutive slow steps (each at least 40 ms) and a projected
    saving of ``remaining * (median_slow_gap - near_ms)`` that exceeds twice the
    estimated freeze.
    """
    if len(gaps_ms) < 4 or min(gaps_ms[-4:]) < 40:
        return False
    return remaining * (statistics.median(gaps_ms[-4:]) - near_ms) > 2 * freeze_ms


# --- Peer side --------------------------------------------------------------

class MigrationState:
    """Per-peer state shared by all handler threads, guarded by ``lock``.

    ``sessions`` maps ``(sid, epoch)`` to ``(committed_pos, kv_cache)``.
    ``pipes`` maps keys to persistent downstream links. ``receipts`` holds
    direct-acknowledgement outcomes and is signalled through ``cv``.
    """

    def __init__(self, role: str, shard: str, stage_path: str):
        self.role = role
        self.shard = shard
        self.stage_path = stage_path
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.sessions: dict = {}
        self.pipes: dict = {}
        self.receipts: dict = {}
        self.calls = 0
        self.scenario = None
        self.stage = None


class MigrationHandler(socketserver.BaseRequestHandler):
    """Dispatch control messages for one connection."""

    OPS = {
        'reset': '_op_reset', 'prepare': '_op_prepare', 'begin': '_op_begin', 'ping': '_op_ping',
        'step': '_op_step', 'reserve': '_op_reserve', 'open': '_op_open', 'receipt': '_op_receipt',
        'export': '_op_export', 'import': '_op_import', 'status': '_op_status', 'release': '_op_release',
    }

    def handle(self):
        link = Link(self.request)
        state = self.server.state
        try:
            while True:
                m = json.loads(link.recv())
                method = self.OPS.get(m.get('op'))
                if method is None:
                    raise ValueError(f"unknown op {m.get('op')!r}")
                key = (m.get('sid'), m.get('epoch'))
                reply = getattr(self, method)(state, link, m, key)
                if reply is not NO_REPLY:
                    link.send(frame(reply))
        except EOFError:
            pass
        finally:
            link.close()

    def _op_reset(self, state, link, m, key):
        with state.lock:
            pipes = list(state.pipes.values())
            state.pipes.clear()
            state.receipts.clear()
            state.sessions = {}
            state.calls = 0
            state.scenario = m['scenario']
        for pipe in pipes:
            pipe.close()
        shape(2)
        stage = Stage(state.stage_path) if state.role == 'b' else None
        with state.lock:
            state.stage = stage
        return {}

    def _op_prepare(self, state, link, m, key):
        started = clock()
        stage = Stage(state.stage_path)
        cache = stage.cache()
        with state.lock:
            state.stage = stage
            state.sessions[key] = (0, cache)
        return {'load_ms': 1000 * (clock() - started)}

    def _op_begin(self, state, link, m, key):
        cache = state.stage.cache()
        with state.lock:
            state.sessions[key] = (0, cache)
        return {}

    def _op_ping(self, state, link, m, key):
        return {}

    def _op_step(self, state, link, m, key):
        stage = state.stage
        if stage is None:
            raise ValueError('step before the stage was loaded')
        with state.lock:
            if key not in state.sessions:
                raise ValueError('step for unknown session')
            pos, cache = state.sessions[key]
        if pos != m['pos']:
            raise ValueError(f'position mismatch: have {pos}, got {m["pos"]}')
        np = require_numpy()
        x = np.frombuffer(link.recv(), '<f4').reshape(-1, stage.d)
        with state.lock:
            state.calls += 1
            calls = state.calls
        # Scenario injection happens on the worker side; the policy sees only timings.
        if state.role == 'b' and calls == 21:
            shape(200)
        if state.role == 'b' and calls == 24 and state.scenario == 'transient':
            shape(2)
        token = int(stage.step(x, pos, cache)[0])
        with state.lock:
            state.sessions[key] = (pos + len(x), cache)
        return dict(sid=m['sid'], epoch=m['epoch'], pos=pos + len(x), token=token)

    def _op_reserve(self, state, link, m, key):
        cache = state.stage.cache()
        with state.lock:
            state.sessions[key] = (0, cache)
        return {}

    def _op_open(self, state, link, m, key):
        new_link = dial(PEER_C)
        with state.lock:
            state.pipes[key] = new_link
        return {}

    def _op_receipt(self, state, link, m, key):
        tag = (*key, m['pos'])
        with state.cv:
            if not state.cv.wait_for(lambda: tag in state.receipts, timeout=RECEIPT_TIMEOUT_S):
                raise TimeoutError(tag)
            ok = state.receipts.pop(tag)
        return dict(sid=m['sid'], epoch=m['epoch'], pos=m['pos'], ok=ok)

    def _op_export(self, state, link, m, key):
        with state.lock:
            if key not in state.sessions:
                raise ValueError('export for unknown session')
            committed, cache = state.sessions[key]
        pos = m['pos']
        lo = m.get('lo', 0)
        if not 0 <= lo < pos <= committed:
            raise ValueError(f'invalid export window lo={lo} pos={pos} committed={committed}')
        # Greedy-only, append-only source: positions below committed are immutable.
        data = b''.join(a[:, lo:pos].astype('<f4', copy=False).tobytes() for a in cache)
        persistent = m.get('persistent', False)
        direct = m.get('direct', False)
        dest = m.get('dest', m['epoch'] + 1)
        pipe_key = (m['sid'], dest)
        nxt = None
        if persistent:
            with state.lock:
                nxt = state.pipes.get(pipe_key)
            if nxt is None:
                created = dial(PEER_C)
                with state.lock:
                    nxt = state.pipes.setdefault(pipe_key, created)
                if nxt is not created:
                    created.close()
        else:
            nxt = dial(PEER_C)
        half = len(data) // 2
        sent = 0
        try:
            nxt.send(frame(dict(op='import', sid=m['sid'], epoch=dest, pos=pos, lo=lo, direct=direct,
                                size=len(data), sha=hashlib.sha256(data).hexdigest(), shard=state.shard)))
            if not direct and nxt.recv() != b'READY':
                raise ProtocolError('import peer did not reply READY')
            limit = half if m['fail'] else len(data)
            for off in range(0, limit, CHUNK_BYTES):
                payload = data[off:min(off + CHUNK_BYTES, limit)]
                nxt.send(payload)
                sent += len(payload)
            if m['fail']:
                # Close the stream before the final chunk; the importer never publishes partial state.
                out = dict(ok=False, bytes=sent)
            else:
                if not direct and nxt.recv() != b'COMMITTED':
                    raise ProtocolError('import peer did not confirm COMMIT')
                out = dict(ok=True, bytes=sent)
        finally:
            if not persistent or m['fail']:
                nxt.close()
                if persistent:
                    with state.lock:
                        state.pipes.pop(pipe_key, None)
        return NO_REPLY if direct else out

    def _op_import(self, state, link, m, key):
        pos = m['pos']
        lo = m['lo']
        with state.lock:
            if key not in state.sessions:
                raise ValueError('import for unknown session')
            initial, cache = state.sessions[key]
        if not (initial == lo and m['shard'] == state.shard and lo < pos <= cache[0].shape[1]):
            raise ValueError('import rejected: window or shard mismatch')
        np = require_numpy()
        shape_k = cache[0][:, lo:pos].shape
        n = math.prod(shape_k)
        if m['size'] != 2 * n * 4:
            raise ValueError('import size does not match the window')
        direct = m.get('direct', False)
        tag = (*key, pos)
        buf = bytearray()
        if not direct:
            link.send(b'READY')
        while len(buf) < m['size']:
            try:
                piece = link.recv()
            except EOFError:
                if direct:
                    with state.cv:
                        state.receipts[tag] = False
                        state.cv.notify_all()
                raise
            if not piece:
                break
            if len(piece) > min(CHUNK_BYTES, m['size'] - len(buf)):
                raise ProtocolError('import chunk exceeds the declared size')
            buf.extend(piece)
        if len(buf) != m['size']:
            link.send(b'ABORTED')
            return NO_REPLY
        if hashlib.sha256(buf).hexdigest() != m['sha']:
            raise ProtocolError('import checksum mismatch')
        with state.lock:
            for i, a in enumerate(cache):
                a[:, lo:pos] = np.frombuffer(buf, '<f4', count=n, offset=i * n * 4).reshape(shape_k)
            state.sessions[key] = (pos, cache)
        if direct:
            with state.cv:
                state.receipts[tag] = True
                state.cv.notify_all()
        else:
            link.send(b'COMMITTED')
        return NO_REPLY

    def _op_status(self, state, link, m, key):
        with state.lock:
            if key not in state.sessions:
                raise ValueError('status for unknown session')
            return dict(pos=state.sessions[key][0])

    def _op_release(self, state, link, m, key):
        with state.lock:
            state.sessions.pop(key, None)
        return {}


class MigrationServer(socketserver.ThreadingTCPServer):
    """Threaded migration peer carrying its :class:`MigrationState`."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, state: MigrationState):
        self.state = state
        super().__init__(address, MigrationHandler)


def serve(role: str, stage_path: str = DEFAULT_STAGE_PATH) -> None:
    """Serve migration control on the lab port as peer ``role`` (``b`` or ``c``)."""
    if role not in ('b', 'c'):
        raise ValueError(f'role must be b or c, not {role!r}')
    with open(stage_path, 'rb') as handle:
        shard = hashlib.sha256(handle.read()).hexdigest()
    state = MigrationState(role, shard, stage_path)
    with MigrationServer(('0.0.0.0', 7801), state) as server:
        server.serve_forever()


# --- Coordinator side -------------------------------------------------------

def trial(scenario: str, policy: str, n: int) -> dict:
    """Run one live-handoff trial and return token, timing, and event records."""
    first = Stage(os.environ.get('LAB_STAGE_PATH', DEFAULT_STAGE_PATH))
    kv = first.cache()
    pos = 0
    sid = uuid.uuid4().hex
    moved_bytes = moved_kv_bytes_per_position(first)
    b, c = dial(PEER_B), dial(PEER_C)
    epoch = 0
    live = b
    gaps, emissions, events, tokens = [], [], [], []
    for link in (b, c):
        rpc(link, 'reset', scenario=scenario)
    rpc(b, 'begin', sid=sid, epoch=0)
    probes = []
    for _ in range(5):
        t = clock()
        rpc(c, 'ping')
        probes.append(1000 * (clock() - t))
    near_ms = statistics.median(probes) + 1  # link probe plus 1 ms service allowance
    bandwidth = float(NETEM_RATE_BYTES_S)
    future = None
    attempted = False
    old_live = True
    start = clock()
    last = start

    def prep():
        t = clock()
        v = rpc(c, 'prepare', sid=sid, epoch=1)
        return dict(**v, prepare_ms=1000 * (clock() - t))

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        for _ in range(n):
            t = clock()
            x = first.step([tokens[-1] if tokens else 1], pos, kv)
            live.send(frame(dict(op='step', sid=sid, epoch=epoch, pos=pos)))
            live.send(x.astype('<f4', copy=False).tobytes())
            ans = json.loads(live.recv())
            pos += 1
            if (ans['sid'], ans['epoch'], ans['pos']) != (sid, epoch, pos):
                raise ProtocolError(f'unexpected step reply {ans}')
            tokens.append(ans['token'])
            now = clock()
            gaps.append(1000 * (now - t))
            emissions.append(1000 * (now - last))
            last = now
            if epoch == 1 and old_live:
                rpc(b, 'release', sid=sid, epoch=0)
                old_live = False
            # The policy sees a common 64-token budget, not the actual stop length or impairment duration.
            force = policy in ('force', 'abort') and pos == 20
            freeze_ms = freeze_estimate_ms(moved_bytes, pos, gaps, bandwidth)
            want = should_cutover(gaps, min(24, max(0, 64 - pos)), near_ms, freeze_ms)
            if future is None and (force or (policy in ('warm', 'adapt') and want)):
                future = pool.submit(prep)
                events.append(dict(action='prepare', at=pos))
            if not attempted and (force or (policy == 'adapt' and want and future and future.done())):
                tick = clock()
                prep_result = future.result()
                z = rpc(b, 'export', sid=sid, epoch=0, pos=pos, fail=policy == 'abort')
                status = rpc(c, 'status', sid=sid, epoch=1)
                if status['pos'] != (pos if z['ok'] else 0):
                    raise ProtocolError('standby position disagrees with the export result')
                elapsed = clock() - tick
                if z['ok']:
                    live = c
                    epoch = 1
                    bandwidth = update_bandwidth(bandwidth, z['bytes'], elapsed)
                events.append(dict(action='switch' if z['ok'] else 'abort', at=pos,
                                   freeze_ms=1000 * elapsed, **prep_result, **z))
                attempted = True
        elapsed_total = last - start
        if future:
            events.append(dict(action='prepared', **future.result()))
    if old_live:
        rpc(b, 'release', sid=sid, epoch=0)
    if future:
        rpc(c, 'release', sid=sid, epoch=1)
    b.close()
    c.close()
    return dict(scenario=scenario, policy=policy, candidate_rtt_samples_ms=probes, tokens=tokens,
                total_s=elapsed_total, max_gap_ms=max(emissions), emission_ms=emissions,
                step_ms=gaps, events=events)


def main(argv=None) -> int:
    """Dispatch the ``serve``, ``prefix``, and trial command forms."""
    args = sys.argv[1:] if argv is None else list(argv)
    usage = ('usage: python -m lab.migrate serve {b|c} | SCENARIO POLICY N | '
             'prefix SCENARIO POLICY N CONTEXT')
    if not args:
        print(usage, file=sys.stderr)
        return 2
    try:
        if args[0] == 'serve':
            if len(args) != 2:
                print(usage, file=sys.stderr)
                return 2
            serve(args[1])
        elif args[0] == 'prefix':
            if len(args) != 5:
                print(usage, file=sys.stderr)
                return 2
            from lab.prefix import compare
            print(json.dumps(compare(args[1], args[2], int(args[3]), int(args[4]))))
        else:
            if len(args) != 3:
                print(usage, file=sys.stderr)
                return 2
            print(json.dumps(trial(args[0], args[1], int(args[2]))))
    except (OSError, ValueError, RuntimeError, ProtocolError, TimeoutError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
