"""Stage server and client for the private layer-pipeline protocol.

Each TCP stream carries length-prefixed frames (4-byte big-endian length, then
body). A stage server forwards activations to the next hop and returns the
final token IDs. Shared bookkeeping (sessions, downstream pipes, call counts)
is guarded by :class:`StageRegistry`.

Serve mode (default) runs ``python -m lab.worker``. Benchmark mode runs
``python -m lab.worker '<json request>'``.
"""
from __future__ import annotations

import itertools
import json
import os
import socket
import socketserver
import statistics
import struct
import sys
import threading
import time

from lab.model import Stage, require_numpy

PORT = 7801
DEFAULT_STAGE_PATH = '/stage.npz'
MAX_FRAME_BYTES = 4 * 1024 * 1024
CHUNK_BYTES = 4096  # payload chunk size for KV transfers
SOCKET_TIMEOUT_S = 300
DIAL_TIMEOUT_S = 15
RTT_SAMPLES = 3


class ProtocolError(RuntimeError):
    """Raised when a peer sends a frame that violates the lab protocol."""


def pack_i32(values) -> bytes:
    """Encode integers as little-endian int32, the wire format for token IDs."""
    values = list(values)
    return struct.pack(f'<{len(values)}i', *values)


def unpack_i32(data: bytes) -> list:
    """Decode a little-endian int32 buffer into a list of integers."""
    if len(data) % 4:
        raise ProtocolError(f'int32 payload has {len(data)} bytes, not a multiple of 4')
    return list(struct.unpack(f'<{len(data) // 4}i', data))


def percentile(values, pct: float) -> float:
    """Linear-interpolated percentile (matches NumPy's default method)."""
    if not values:
        raise ValueError('percentile of empty sequence')
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


class Link:
    """A framed TCP connection with TCP_NODELAY and a bounded receive timeout."""

    def __init__(self, sock: socket.socket):
        self.s = sock
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(SOCKET_TIMEOUT_S)
        self.r = sock.makefile('rb')

    def send(self, body: bytes) -> None:
        """Send one frame."""
        self.s.sendall(struct.pack('!I', len(body)) + body)

    def recv(self) -> bytes:
        """Receive one frame.

        Raises:
            EOFError: if the peer closed the stream.
            ProtocolError: if the frame exceeds ``MAX_FRAME_BYTES``.
        """
        hdr = self.r.read(4)
        if not hdr:
            raise EOFError
        n, = struct.unpack('!I', hdr)
        if n > MAX_FRAME_BYTES:
            raise ProtocolError(f'oversize frame: {n} bytes')
        body = self.r.read(n)
        if len(body) != n:
            raise EOFError
        return body

    def call(self, body: bytes) -> bytes:
        """Send a frame and return the next reply frame."""
        self.send(body)
        return self.recv()

    def close(self) -> None:
        """Close the stream and socket, ignoring errors from an already-dead peer."""
        for closer in (self.r.close, self.s.close):
            try:
                closer()
            except OSError:
                pass


def dial(host: str) -> Link:
    """Open a framed connection to ``host`` on the lab port."""
    return Link(socket.create_connection((host, PORT), timeout=DIAL_TIMEOUT_S))


class StageRegistry:
    """Thread-safe bookkeeping shared by all handler threads of one stage server.

    ``sessions`` maps connection keys to the committed position. ``pipes`` maps
    keys to open downstream links. ``calls`` counts completed step frames.
    Every access holds ``lock``; links are closed outside the lock so blocking
    I/O never runs under it.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.sessions: dict = {}
        self.pipes: dict = {}
        self.calls = 0
        self._keys = itertools.count(1)

    def new_key(self) -> int:
        """Allocate a unique connection key."""
        with self.lock:
            return next(self._keys)

    def set_position(self, key, pos: int) -> None:
        """Record the committed position for ``key``."""
        with self.lock:
            self.sessions[key] = pos

    def add_pipe(self, key, link: Link) -> None:
        """Track the downstream link owned by ``key``."""
        with self.lock:
            self.pipes[key] = link

    def count_call(self) -> int:
        """Increment the step counter and return the new total."""
        with self.lock:
            self.calls += 1
            return self.calls

    def release(self, key) -> None:
        """Forget ``key`` and close its downstream link if one is open."""
        with self.lock:
            self.sessions.pop(key, None)
            link = self.pipes.pop(key, None)
        if link is not None:
            link.close()


class Handler(socketserver.BaseRequestHandler):
    """Serve one client connection: route setup, probes, and step frames."""

    def handle(self):
        stage = self.server.stage
        registry = self.server.registry
        wire = Link(self.request)
        key = registry.new_key()
        nxt = None
        pos = 0
        cache = None
        try:
            while True:
                msg = wire.recv()
                op, body = msg[:1], msg[1:]
                if op == b'P':
                    wire.send(b'P')
                    continue
                if op == b'B':
                    route = json.loads(body)
                    rtts = []
                    cache = stage.cache()
                    pos = 0
                    if bool(route) == stage.last:
                        raise ValueError('incomplete or invalid route')
                    if route:
                        nxt = dial(route[0])
                        registry.add_pipe(key, nxt)
                        samples = []
                        for _ in range(RTT_SAMPLES):
                            started = time.perf_counter()
                            if nxt.call(b'P') != b'P':
                                raise ProtocolError('bad probe reply')
                            samples.append(1000 * (time.perf_counter() - started))
                        downstream = json.loads(nxt.call(b'B' + json.dumps(route[1:]).encode()))
                        rtts = [statistics.median(samples)] + downstream
                    wire.send(json.dumps(rtts).encode())
                    continue
                if op not in (b'S', b'V') or cache is None:
                    raise ValueError('expected route setup before step frames')
                header = op
                if op == b'V':
                    start, = struct.unpack('!I', body[:4])
                    if start > pos:
                        raise ValueError('gap in target KV cache')
                    # The uncommitted suffix is overwritten before reuse; no rollback round trip.
                    pos = start
                    header += body[:4]
                    body = body[4:]
                np = require_numpy()
                x = np.frombuffer(body, '<i4') if stage.first else np.frombuffer(body, '<f4').reshape(-1, stage.d)
                y = stage.step(x, pos, cache, all_positions=(op == b'V'))
                pos += len(x)
                registry.set_position(key, pos)
                registry.count_call()
                wire.send(nxt.call(header + y.tobytes()) if nxt else y.tobytes())
        except EOFError:
            pass
        finally:
            registry.release(key)
            wire.close()


class StageServer(socketserver.ThreadingTCPServer):
    """Threaded stage server carrying its loaded shard and shared registry."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, stage: Stage):
        self.stage = stage
        self.registry = StageRegistry()
        super().__init__(address, Handler)


def bench(route, n, prompt, repeat):
    """Drive ``route`` from this container and time token-by-token decoding.

    Returns medians and raw samples; the first emitted token is TTFT and later
    tokens contribute inter-token latency (ITL).
    """
    trials, times, firsts = [], [], []
    for _ in range(repeat):
        conn = dial('127.0.0.1')
        try:
            rtts = json.loads(conn.call(b'B' + json.dumps(route).encode()))
            x = pack_i32(prompt)
            tokens = []
            started = time.perf_counter()
            for i in range(n):
                t = time.perf_counter()
                raw = conn.call(b'S' + x)
                end = time.perf_counter()
                token, = unpack_i32(raw)
                tokens.append(token)
                x = pack_i32([token])
                if i:
                    times.append(1000 * (end - t))
                else:
                    firsts.append(1000 * (end - started))
        finally:
            conn.close()
        trials.append({'rtts_ms': rtts, 'tokens': tokens})
    if not times:
        raise ValueError('benchmark needs at least two tokens for ITL')
    return {'ttft_ms': statistics.median(firsts), 'itl_p50_ms': statistics.median(times),
            'itl_p95_ms': percentile(times, 95), 'decode_tok_s': 1000 / statistics.mean(times),
            'trials': trials, 'itl_samples_ms': times, 'ttft_samples_ms': firsts}


def serve(path: str = DEFAULT_STAGE_PATH) -> None:
    """Load the shard at ``path`` and serve forever on the lab port."""
    stage = Stage(path)
    with StageServer(('0.0.0.0', PORT), stage) as server:
        server.serve_forever()


def main(argv=None) -> int:
    """Serve by default; with one JSON argument, run a benchmark and print the result."""
    args = sys.argv[1:] if argv is None else list(argv)
    try:
        if args:
            print(json.dumps(bench(**json.loads(args[0]))))
        else:
            serve(os.environ.get('LAB_STAGE_PATH', DEFAULT_STAGE_PATH))
    except (OSError, ValueError, RuntimeError, ProtocolError, json.JSONDecodeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
