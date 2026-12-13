"""Fixed-route greedy speculative decoding, run inside the ingress peer.

The drafter proposes ``k`` tokens locally. The fixed route verifies them in one
round trip. Greedy acceptance keeps output identical to ordinary decoding.

Run as ``python -m lab.spec '<json request>'``. The request carries ``route``,
``k``, ``prompt``, and ``n``.
"""
from __future__ import annotations

import json
import struct
import sys
import time

from lab.model import Stage
from lab.worker import dial, pack_i32, unpack_i32


def decode(conn, route, draft, k, prompt, n):
    """Generate ``n`` tokens after ``prompt`` over ``conn``.

    Args:
        conn: link to the first pipeline stage (already routed by the caller).
        route: downstream hop list, reported back in the result for provenance.
        draft: drafter :class:`Stage`, or ``None`` when ``k`` is 0.
        k: draft length per block (0 disables speculation).
        prompt: prompt token IDs.
        n: number of tokens to generate.

    Returns:
        A dict with the generated tokens, per-block accounting, TTFT, decode
        throughput, and committed tokens per target call.

    Raises:
        ValueError: if ``k`` is positive without a drafter or the verifier
            returns the wrong number of choices.
    """
    if k and draft is None:
        raise ValueError('speculative decoding needs a drafter')
    clock = time.perf_counter
    rtts = json.loads(conn.call(b'B' + json.dumps(route).encode()))
    cache = draft.cache() if draft else None
    dc = 0  # Valid prefix length in the local draft KV cache.
    start = clock()
    first, = struct.unpack('<i', conn.call(b'S' + pack_i32(prompt)))
    emitted = clock()
    ttft = 1000 * (emitted - start)
    prefix = [*prompt, first]
    blocks = []
    while len(prefix) < len(prompt) + n:
        tc = len(prefix) - 1  # Target KV excludes the newest committed token.
        count = min(k, len(prompt) + n - len(prefix) - 1)  # leave room for correction/bonus
        guesses = []
        for j in range(count):
            pending = [guesses[-1]] if j else prefix[dc:]
            guess, = draft.step(pending, dc, cache)
            guesses.append(int(guess))
            dc += len(pending)
        before_target = clock()
        if k:
            response = conn.call(b'V' + struct.pack('!I', tc) + pack_i32([prefix[-1], *guesses]))
        else:
            response = conn.call(b'S' + pack_i32(prefix[-1:]))
        choices = unpack_i32(response)
        if len(choices) != len(guesses) + 1:
            raise ValueError(f'verifier returned {len(choices)} choices for {len(guesses) + 1} positions')
        accepted = next((j for j, g in enumerate(guesses) if choices[j] != g), len(guesses))
        prefix.extend(choices[:accepted + 1])
        dc = min(dc, len(prefix) - 1)
        now = clock()
        blocks.append(dict(proposed=count, accepted=accepted, committed=accepted + 1,
                           gap_ms=1000 * (now - emitted), target_call_ms=1000 * (now - before_target)))
        emitted = now
    ms = sum(b['gap_ms'] for b in blocks)
    return dict(tokens=prefix[len(prompt):], blocks=blocks, rtts_ms=rtts, ttft_ms=ttft,
                decode_tok_s=1000 * (n - 1) / ms, committed_per_call=(n - 1) / len(blocks))


def main(argv=None) -> int:
    """Run one speculative decode described by the JSON request in ``argv[0]``."""
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print('usage: python -m lab.spec JSON_REQUEST', file=sys.stderr)
        return 2
    try:
        req = json.loads(args[0])
        draft = Stage('/draft.npz') if req['k'] else None
        conn = dial('127.0.0.1')
        try:
            print(json.dumps(decode(conn, draft=draft, **req)))
        finally:
            conn.close()
    except (OSError, ValueError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
