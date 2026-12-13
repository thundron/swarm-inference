"""Paired stop-and-copy vs append-only prefix copy: one coordinator, one session.

Policies:

* ``stop``: after the switch decision, copy the full KV cache while the stream is frozen.
* ``prefix``: copy the committed prefix in the background, then copy the delta at switch time.
* ``reuse``: like ``prefix``, but the background copy persists on the standby and is
  reused at cutover.
* ``decide``: like ``reuse``, with a measured choice between waiting for the prefix or a full send.
* ``cutfail``: like ``reuse``, with an injected receipt failure followed by a status check.

Prepare time is estimated as bytes divided by measured bandwidth, not a fixed constant.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import uuid

from lab.migrate import (NETEM_RATE_BYTES_S, PEER_B, PEER_C, clock, estimate_transfer_s, frame,
                         moved_kv_bytes_per_position, rpc, update_bandwidth)
from lab.model import Stage
from lab.worker import DEFAULT_STAGE_PATH, dial

FAST_POLICIES = ('reuse', 'decide', 'cutfail')
SLOW_STEP_MS = 80
FRESH_PROBE_S = 0.08


def prompt(length: int) -> list:
    """Deterministic prompt: BOS followed by a repeating fixed-token pattern."""
    return [1] + ([403, 407, 261, 378] * length)[:length - 1]


def _ensure(condition: bool, message: str) -> None:
    """Raise ``RuntimeError`` with ``message`` when ``condition`` is false."""
    if not condition:
        raise RuntimeError(message)


def compare(scenario: str, policy: str, n: int, length: int) -> dict:
    """Run one prefix-handoff trial and return timing, byte, and event records.

    Args:
        scenario: injected fault pattern (``long``, ``short``, ``transient``, ``fault``).
        policy: one of ``stop``, ``prefix``, ``reuse``, ``decide``, ``cutfail``.
        n: number of tokens to generate.
        length: prompt length in tokens (context size).
    """
    first = Stage(os.environ.get('LAB_STAGE_PATH', DEFAULT_STAGE_PATH))
    kv = first.cache()
    kv_per_pos = moved_kv_bytes_per_position(first)
    sid = uuid.uuid4().hex
    b, c = dial(PEER_B), dial(PEER_C)
    pos = 0
    epoch = 0
    live = b
    gaps, steps, tokens, events = [], [], [], []
    for conn in (b, c):
        rpc(conn, 'reset', scenario=scenario)
    rpc(b, 'begin', sid=sid, epoch=0)
    fast = policy in FAST_POLICIES
    tried = False
    warm_at = None
    warm_bytes = 0
    bandwidth = float(NETEM_RATE_BYTES_S)
    future = None
    blocked = 0.0
    delta = 0
    switched = None
    last_b = False

    def prepare(snapshot):
        """Background: load the standby shard and copy the committed prefix."""
        cc = dial(PEER_C)
        bb = dial(PEER_B)
        started = clock()
        try:
            rpc(cc, 'prepare', sid=sid, epoch=1)
            size = 0
            if policy == 'prefix' or fast:
                res = rpc(bb, 'export', sid=sid, epoch=0, lo=0, pos=snapshot, fail=False, persistent=fast)
                _ensure(res['ok'], 'background prefix copy failed')
                size = res['bytes']
            return dict(prefix_bytes=size, copy_to=snapshot if size else 0,
                        bg_ms=1000 * (clock() - started))
        finally:
            cc.close()
            bb.close()

    start = last = clock()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(n):
            t = clock()
            xs = [tokens[-1]] if tokens else prompt(length)
            activations = first.step(xs, pos, kv)
            live.send(frame(dict(op='step', sid=sid, epoch=epoch, pos=pos)))
            live.send(activations.astype('<f4', copy=False).tobytes())
            ans = json.loads(live.recv())
            pos += len(xs)
            _ensure((ans['sid'], ans['epoch'], ans['pos']) == (sid, epoch, pos), f'unexpected step reply {ans}')
            tokens.append(ans['token'])
            now = clock()
            gaps.append(1000 * (now - last))
            steps.append(1000 * (now - t))
            last = now
            if last_b:
                rpc(b, 'release', sid=sid, epoch=0)
                last_b = False
            # Same two-slow-steps trigger for every strategy; the scenario is never visible here.
            if future is None and i >= 2 and min(steps[-2:]) > SLOW_STEP_MS:
                warm_at = clock()
                warm_bytes = pos * kv_per_pos
                future = pool.submit(prepare, pos)
                events.append(['prepare', i + 1, pos])
            if not epoch and not tried and i >= 4 and min(steps[-4:]) > SLOW_STEP_MS and future:
                fallback = False
                if policy == 'decide':
                    probe_start = clock()
                    rpc(b, 'ping')
                    fresh = clock() - probe_start
                    if fresh < FRESH_PROBE_S:
                        events.append(['recovered', i + 1])
                        continue
                    if not future.done():
                        # Wait time: the remaining background copy, estimated from bytes / bandwidth.
                        prepare_s = estimate_transfer_s(warm_bytes, bandwidth)
                        wait = max(0.0, prepare_s - (clock() - warm_at)) + fresh
                        full = 3 * fresh + estimate_transfer_s(pos * kv_per_pos, bandwidth)
                        fallback = full < wait
                        events.append(['cost', i + 1, full, wait, fallback])
                if not fallback and not future.done():
                    continue
                t = clock()
                dest = 2 if fallback else 1
                lo = 0 if fallback else future.result()['copy_to']
                if fast:
                    if fallback:
                        rpc(c, 'reserve', sid=sid, epoch=dest)
                    b.send(frame(dict(op='export', sid=sid, epoch=0, lo=lo, pos=pos, dest=dest,
                                      direct=True, persistent=not fallback, fail=policy == 'cutfail')))
                    ack = rpc(c, 'receipt', sid=sid, epoch=dest, pos=pos)
                    _ensure((ack['sid'], ack['epoch'], ack['pos']) == (sid, dest, pos), 'receipt mismatch')
                    if not ack['ok']:
                        _ensure(policy == 'cutfail' and rpc(c, 'status', sid=sid, epoch=dest)['pos'] == lo,
                                'failed cutover left the standby in an unexpected state')
                        tried = True
                        events.append(['abort', i + 1, pos])
                        continue
                    delta = (pos - lo) * kv_per_pos
                else:
                    r = rpc(b, 'export', sid=sid, epoch=0, lo=lo, pos=pos, fail=False)
                    _ensure(r['ok'] and rpc(c, 'status', sid=sid, epoch=1)['pos'] == pos,
                            'stop-and-copy export did not commit')
                    delta = r['bytes']
                blocked = 1000 * (clock() - t)
                bandwidth = update_bandwidth(bandwidth, delta, blocked / 1000)
                switched = i + 1
                events.append(['switch', switched, pos])
                live = c
                epoch = dest
                last_b = True
        elapsed = last - start
        bg = future.result() if future else dict(prefix_bytes=0, bg_ms=0.0, copy_to=0)
    b.close()
    c.close()  # reset clears caches before each next trial
    return dict(policy=policy, scenario=scenario, context=length, tokens=tokens, total_s=elapsed,
                max_gap_ms=max(gaps[1:]) if len(gaps) > 1 else gaps[0], ttft_ms=gaps[0],
                freeze_ms=blocked, delta_bytes=delta, switch_after=switched,
                unused_kv_bytes=bg['prefix_bytes'] if epoch != 1 else 0,
                events=events, emission_ms=gaps, step_ms=steps, **bg)
