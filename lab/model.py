"""TinyStories checkpoints: pinned registry, stdlib header parsing, FP32 inference.

The registry, header parser, and KV-geometry helpers use only the standard
library and import on hosts without NumPy. Array math needs NumPy and is
resolved lazily through :func:`require_numpy`.

Run as ``python -m lab.model CHECKPOINT OUT_DIR STAGES`` to write shard files.
"""
from __future__ import annotations

import hashlib
import importlib
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

HEADER_FORMAT = '<7i'
"""llama2.c legacy header: dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab, seq_len."""
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
FLOAT32_BYTES = 4
RELEASE = '0bd21da7698eaf29a0d7de3992de8a46ef624add'
HUGGING_FACE = f'https://huggingface.co/karpathy/tinyllamas/resolve/{RELEASE}'


@dataclass(frozen=True)
class ModelSpec:
    """A pinned checkpoint: file name, SHA-256 digest, download URL, and summary."""

    name: str
    filename: str
    sha256: str
    url: str
    description: str


MODEL_SPECS = {
    'stories260K': ModelSpec(
        name='stories260K',
        filename='stories260K.bin',
        sha256='b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696',
        url=f'{HUGGING_FACE}/stories260K/stories260K.bin',
        description='TinyStories 260K: 5 layers, dim 64, 8 query / 4 KV heads',
    ),
    'stories15M': ModelSpec(
        name='stories15M',
        filename='stories15M.bin',
        # Digest carried over from the original lab's placement allowlist. The
        # download path follows the 260K layout and is not independently verified.
        sha256='cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a',
        url=f'{HUGGING_FACE}/stories15M/stories15M.bin',
        description='TinyStories 15M: 6 layers, dim 288, 6 query / 6 KV heads',
    ),
}


@dataclass(frozen=True)
class ModelConfig:
    """Transformer geometry read from a checkpoint header."""

    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int
    shared_weights: bool = True

    @property
    def head_dim(self) -> int:
        """Width of one attention head."""
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        """Width of the concatenated key (or value) vector for one position."""
        return self.n_kv_heads * self.head_dim


def _validate(cfg: ModelConfig) -> None:
    """Raise ``ValueError`` if ``cfg`` cannot describe a valid grouped-query model."""
    sizes = {
        'dim': cfg.dim, 'hidden_dim': cfg.hidden_dim, 'n_layers': cfg.n_layers,
        'n_heads': cfg.n_heads, 'n_kv_heads': cfg.n_kv_heads,
        'vocab_size': cfg.vocab_size, 'seq_len': cfg.seq_len,
    }
    for name, value in sizes.items():
        if value <= 0:
            raise ValueError(f'checkpoint field {name}={value} must be positive')
    if cfg.dim % cfg.n_heads or cfg.head_dim % 2:
        raise ValueError('dim must divide evenly into an even head width')
    if cfg.n_kv_heads > cfg.n_heads or cfg.n_heads % cfg.n_kv_heads:
        raise ValueError('n_kv_heads must evenly divide n_heads')


def parse_checkpoint_header(raw: bytes) -> ModelConfig:
    """Parse the 28-byte llama2.c header at the start of ``raw``.

    A negative vocabulary field marks unshared output weights in llama2.c; the
    absolute value is the vocabulary size and ``shared_weights`` is False.

    Raises:
        ValueError: if the buffer is too short or the geometry is inconsistent.
    """
    if len(raw) < HEADER_SIZE:
        raise ValueError(f'checkpoint shorter than its {HEADER_SIZE}-byte header')
    dim, hidden, layers, heads, kv_heads, vocab, seq = struct.unpack(HEADER_FORMAT, raw[:HEADER_SIZE])
    cfg = ModelConfig(
        dim=dim, hidden_dim=hidden, n_layers=layers, n_heads=heads, n_kv_heads=kv_heads,
        vocab_size=abs(vocab), seq_len=seq, shared_weights=vocab > 0,
    )
    _validate(cfg)
    return cfg


def kv_bytes_per_position(cfg: ModelConfig, stage_layers: int) -> int:
    """FP32 KV-cache bytes for one token position across ``stage_layers`` layers.

    Keys and values each store ``kv_dim`` floats per layer, so the cost is
    ``2 * stage_layers * kv_dim * 4``. For the 260K model (kv_dim 32) a 3-layer
    stage costs 768 bytes per position; for 15M (kv_dim 288) a 5-layer stage
    costs 11520 bytes.

    Raises:
        ValueError: if ``stage_layers`` is outside ``1..cfg.n_layers``.
    """
    if not 1 <= stage_layers <= cfg.n_layers:
        raise ValueError(f'stage_layers={stage_layers} outside 1..{cfg.n_layers}')
    return 2 * stage_layers * cfg.kv_dim * FLOAT32_BYTES


def verify_checkpoint(raw: bytes) -> ModelSpec:
    """Return the pinned :class:`ModelSpec` whose digest matches ``raw``.

    Raises:
        ValueError: if the SHA-256 digest matches no entry in ``MODEL_SPECS``.
    """
    digest = hashlib.sha256(raw).hexdigest()
    for spec in MODEL_SPECS.values():
        if spec.sha256 == digest:
            return spec
    raise ValueError(f'checkpoint digest {digest} is not a pinned TinyStories checkpoint')


_NUMPY = None


def require_numpy():
    """Return the NumPy module, importing it on first use.

    Raises:
        RuntimeError: if NumPy is not installed; array code cannot run without it.
    """
    global _NUMPY
    if _NUMPY is None:
        try:
            _NUMPY = importlib.import_module('numpy')
        except ImportError as exc:
            raise RuntimeError('NumPy is required for inference; install numpy==2.2.6 or use the lab image') from exc
    return _NUMPY


def _config_from_array(np, values) -> ModelConfig:
    """Rebuild a :class:`ModelConfig` from the int32 ``config`` array stored in shards."""
    dim, hidden, layers, heads, kv_heads, vocab, seq, shared = (int(v) for v in np.asarray(values).tolist())
    cfg = ModelConfig(dim, hidden, layers, heads, kv_heads, vocab, seq, bool(shared))
    _validate(cfg)
    return cfg


def prepare(filename, folder, stages, *, placement=False):
    """Write FP32 shard archives for a pinned checkpoint into ``folder``.

    Every archive embeds the full model ``config`` so a shard can compute its
    own KV transfer cost. ``full.npz`` holds all layers. ``stage{i}.npz`` are
    contiguous pipeline shards. ``draft.npz`` is a layer-pruned drafter that
    keeps every other layer (0, 2, 4, ...). With ``placement=True``, every
    two-way cut ``a{c}.npz``/``b{c}.npz`` is written instead of the drafter.

    Raises:
        ValueError: on an unpinned digest or an invalid stage count.
        RuntimeError: if NumPy is unavailable.
    """
    raw = Path(filename).read_bytes()
    verify_checkpoint(raw)
    cfg = parse_checkpoint_header(raw)
    if not 1 <= stages <= cfg.n_layers:
        raise ValueError(f'stages={stages} outside 1..{cfg.n_layers}')
    np = require_numpy()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    data = np.frombuffer(raw[HEADER_SIZE:], '<f4')
    d, h, layers = cfg.dim, cfg.hidden_dim, cfg.n_layers
    heads, kvheads, vocab, ctx = cfg.n_heads, cfg.n_kv_heads, cfg.vocab_size, cfg.seq_len
    kv = kvheads * d // heads
    offset = 0

    def take(*shape):
        """Consume ``prod(shape)`` floats from the flat weight buffer."""
        nonlocal offset
        count = math.prod(shape)
        if offset + count > data.size:
            raise ValueError('checkpoint is truncated')
        view = data[offset:offset + count].reshape(shape)
        offset += count
        return view

    embed = take(vocab, d)
    groups = {name: take(layers, *shape) for name, shape in [
        ('att', (d,)), ('q', (d, d)), ('k', (kv, d)), ('v', (kv, d)), ('o', (d, d)),
        ('ff', (d,)), ('w1', (h, d)), ('w2', (d, h)), ('w3', (h, d))]}
    final = take(d)
    cos = take(ctx, d // heads // 2)
    sin = take(ctx, d // heads // 2)
    if offset != data.size:
        raise ValueError('checkpoint has trailing bytes; geometry does not match')
    config = np.array([d, h, layers, heads, kvheads, vocab, ctx, int(cfg.shared_weights)], '<i4')

    def save(name, lo, hi):
        """Write layers ``lo..hi`` plus embeddings (first shard) and head (last shard)."""
        weights = {k: v[lo:hi] for k, v in groups.items()}
        if lo == 0:
            weights['embed'] = embed
        if hi == layers:
            weights.update(final=final, out=embed)  # tied output weights
        np.savez(folder / name, **weights, cos=cos, sin=sin, heads=heads, kvheads=kvheads, config=config)

    save('full', 0, layers)
    if placement:
        for cut in range(1, layers):
            save(f'a{cut}', 0, cut)
            save(f'b{cut}', cut, layers)
        return
    draft_layers = [i for i in range(layers) if i % 2 == 0]
    np.savez(folder / 'draft.npz', **{k: v[draft_layers] for k, v in groups.items()},
             embed=embed, final=final, out=embed, cos=cos, sin=sin, heads=heads, kvheads=kvheads,
             config=config)
    for i in range(stages):
        save(f'stage{i}', i * layers // stages, (i + 1) * layers // stages)


def norm(x, w):
    """RMS-normalise ``x`` and scale by ``w``."""
    np = require_numpy()
    return (x / np.sqrt(np.mean(x * x) + np.float32(1e-5))) * w


class Stage:
    """One pipeline shard loaded from an ``.npz`` archive produced by :func:`prepare`."""

    def __init__(self, filename):
        np = require_numpy()
        with np.load(filename) as archive:
            self.w = dict(archive)
        if 'config' not in self.w:
            raise ValueError(f'{filename} lacks the embedded model config; regenerate shards')
        self.model_config = _config_from_array(np, self.w['config'])
        self.heads = int(self.w['heads'])
        self.kvh = int(self.w['kvheads'])
        self.d = self.w['q'].shape[1]
        self.n = self.w['q'].shape[0]
        self.first = 'embed' in self.w
        self.last = 'out' in self.w

    def kv_bytes_per_position(self) -> int:
        """KV bytes per position for this shard's own layers."""
        return kv_bytes_per_position(self.model_config, self.n)

    def cache(self):
        """Allocate empty key and value caches sized for the full context."""
        np = require_numpy()
        shape = (self.n, len(self.w['cos']), self.kvh, self.d // self.heads)
        return np.empty(shape, np.float32), np.empty(shape, np.float32)

    @staticmethod
    def _rotate(np, v, nh, cos, sin):
        """Apply rotary position embedding to ``nh`` heads of ``v``."""
        pairs = v.reshape(nh, -1, 2)
        a, b = pairs[:, :, 0], pairs[:, :, 1]
        return np.stack((a * cos - b * sin, a * sin + b * cos), axis=-1).reshape(nh, -1)

    def step(self, inputs, pos, cache, all_positions=False):
        """Run this shard over ``inputs`` starting at position ``pos``.

        The first shard takes token IDs and the last shard returns argmax token
        IDs. Other shards return hidden states as ``float32`` rows.
        """
        np = require_numpy()
        w = self.w
        keys, vals = cache
        result = []
        for t, item in enumerate(inputs, start=pos):
            x = w['embed'][item] if self.first else item
            c, s = w['cos'][t], w['sin'][t]
            for i in range(self.n):
                z = norm(x, w['att'][i])
                q = self._rotate(np, w['q'][i] @ z, self.heads, c, s)
                keys[i, t] = self._rotate(np, w['k'][i] @ z, self.kvh, c, s)
                vals[i, t] = (w['v'][i] @ z).reshape(self.kvh, -1)
                k = keys[i, :t + 1].repeat(self.heads // self.kvh, axis=1)
                v = vals[i, :t + 1].repeat(self.heads // self.kvh, axis=1)
                a = np.einsum('hd,thd->ht', q, k) / np.float32(np.sqrt(q.shape[1]))
                a = np.exp(a - a.max(axis=1, keepdims=True))
                a /= a.sum(axis=1, keepdims=True)
                x = x + w['o'][i] @ np.einsum('ht,thd->hd', a, v).reshape(-1)
                z = norm(x, w['ff'][i])
                gate = w['w1'][i] @ z
                x = x + w['w2'][i] @ ((gate / (1 + np.exp(-gate))) * (w['w3'][i] @ z))
            result.append(x)
        if self.last:
            rows = result if all_positions else result[-1:]
            return np.array([np.argmax(w['out'] @ norm(row, w['final'])) for row in rows], dtype='<i4')
        return np.asarray(result, dtype='<f4')


def main(argv=None):
    """Command-line entry point: ``CHECKPOINT OUT_DIR STAGES``."""
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 3:
        print('usage: python -m lab.model CHECKPOINT OUT_DIR STAGES', file=sys.stderr)
        return 2
    try:
        prepare(args[0], args[1], int(args[2]))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
