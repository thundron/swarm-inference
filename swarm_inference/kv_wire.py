"""Streaming wire format for contiguous KV-cache layer buffers.

A snapshot is a metadata header, a payload streamed in chunks of at most
``CHUNK_BYTES``, and a 32-byte SHA-256 trailer over the payload::

    header:  b"SIKV" | u8 version | u32 body_len | body (canonical JSON)
    payload: for each layer, the first ``pos`` bytes, in order
    trailer: sha256(payload) (32 raw bytes)

The body carries ``model_id``, ``revision``, ``epoch``, ``pos`` and
``byte_length``. The digest is only known after streaming, so it appears in
the returned ``SnapshotEnvelope`` rather than in the header.

Layers may be any C-contiguous object that supports the buffer protocol, such
as ``bytearray``, ``memoryview`` or a NumPy array. NumPy is never imported.

Pure standard library.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

__all__ = [
    "CHUNK_BYTES",
    "MAX_SNAPSHOT_BYTES",
    "SnapshotEnvelope",
    "kv_byte_size",
    "export_kv_stream",
    "relay_kv_stream",
    "restore_kv_stream",
]

CHUNK_BYTES = 64 * 1024
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024

_MAGIC = b"SIKV"
_VERSION = 1
_PREFIX = struct.Struct("!4sBI")
_MAX_HEADER_BYTES = 4096
_DIGEST_BYTES = hashlib.sha256().digest_size


class _Writer(Protocol):
    """Anything exposing ``sendall`` or ``write`` for bytes-like chunks."""

    def write(self, data: Any, /) -> Any: ...


class _Reader(Protocol):
    """Anything exposing ``read(n)`` returning up to ``n`` bytes."""

    def read(self, size: int, /) -> bytes: ...


@dataclass(frozen=True)
class SnapshotEnvelope:
    """Verified metadata describing one KV snapshot.

    Attributes:
        model_id: Identifier of the model that produced the cache.
        revision: Revision of the model weights.
        epoch: Lease epoch under which the snapshot was produced.
        pos: Number of leading bytes exported from each layer.
        byte_length: Total payload bytes (``pos`` times the layer count).
        sha256: Hex SHA-256 digest of the payload.
    """

    model_id: str
    revision: str
    epoch: int
    pos: int
    byte_length: int
    sha256: str


def _send(sink: Any, data: Any) -> None:
    """Write bytes-like ``data`` to ``sink`` via ``sendall`` or ``write``."""
    if hasattr(sink, "sendall"):
        sink.sendall(data)
    else:
        sink.write(data)


def _read_exact(src: _Reader, size: int) -> bytes:
    """Read exactly ``size`` bytes.

    Raises:
        EOFError: If the stream ends before ``size`` bytes are available.
    """
    buffer = bytearray()
    while len(buffer) < size:
        chunk = src.read(size - len(buffer))
        if not chunk:
            raise EOFError("incomplete KV stream")
        buffer += chunk
    return bytes(buffer)


def _byte_view(layer: Any) -> memoryview:
    """Return a flat, read-only-or-writable byte view of one contiguous layer.

    Raises:
        ValueError: If the layer is not C-contiguous.
    """
    view = memoryview(layer)
    if not view.c_contiguous:
        raise ValueError("KV layers must be C-contiguous")
    return view.cast("B")


def _validate_pos(pos: int) -> None:
    """Raise ValueError unless ``pos`` is a non-negative integer."""
    if isinstance(pos, bool) or not isinstance(pos, int) or pos < 0:
        raise ValueError("pos must be a non-negative integer")


def _layer_views(tensors: Iterable[Any], pos: int) -> list[memoryview]:
    """Return one byte view per layer, each trimmed to the first ``pos`` bytes.

    Raises:
        ValueError: If any layer is shorter than ``pos`` or not contiguous.
    """
    _validate_pos(pos)
    views: list[memoryview] = []
    for layer in tensors:
        view = _byte_view(layer)
        if pos > len(view):
            raise ValueError(f"layer of {len(view)} bytes is shorter than pos {pos}")
        views.append(view[:pos])
    return views


def kv_byte_size(tensors: Iterable[Any], pos: int) -> int:
    """Return the payload size in bytes for exporting ``pos`` bytes per layer.

    Raises:
        ValueError: If ``pos`` is invalid, a layer is too short, or the total
            exceeds ``MAX_SNAPSHOT_BYTES``.
    """
    total = sum(len(view) for view in _layer_views(tensors, pos))
    if total > MAX_SNAPSHOT_BYTES:
        raise ValueError(f"snapshot of {total} bytes exceeds MAX_SNAPSHOT_BYTES")
    return total


def _encode_header(
    model_id: str, revision: str, epoch: int, pos: int, byte_length: int
) -> bytes:
    """Serialize the snapshot header with canonical JSON."""
    body = json.dumps(
        {
            "model_id": model_id,
            "revision": revision,
            "epoch": epoch,
            "pos": pos,
            "byte_length": byte_length,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _PREFIX.pack(_MAGIC, _VERSION, len(body)) + body


def _read_header(src: _Reader) -> tuple[bytes, dict[str, Any]]:
    """Read and validate one header. Return ``(raw_bytes, fields)``.

    Raises:
        EOFError: If the stream is truncated.
        ValueError: If the header is malformed or fails field validation.
    """
    raw_prefix = _read_exact(src, _PREFIX.size)
    magic, version, body_len = _PREFIX.unpack(raw_prefix)
    if magic != _MAGIC or version != _VERSION:
        raise ValueError("bad KV snapshot header")
    if body_len == 0 or body_len > _MAX_HEADER_BYTES:
        raise ValueError("bad KV snapshot header length")
    raw_body = _read_exact(src, body_len)
    try:
        fields = json.loads(raw_body.decode("utf-8"))
    except ValueError:
        raise ValueError("bad KV snapshot header body") from None
    if not isinstance(fields, dict):
        raise ValueError("bad KV snapshot header body")

    model_id = fields.get("model_id")
    revision = fields.get("revision")
    epoch = fields.get("epoch")
    pos = fields.get("pos")
    byte_length = fields.get("byte_length")
    if not isinstance(model_id, str) or not isinstance(revision, str):
        raise ValueError("snapshot model_id and revision must be strings")
    for name, value in (("epoch", epoch), ("pos", pos), ("byte_length", byte_length)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"snapshot {name} must be a non-negative integer")
    if byte_length > MAX_SNAPSHOT_BYTES:
        raise ValueError("snapshot byte_length exceeds MAX_SNAPSHOT_BYTES")
    return raw_prefix + raw_body, fields


def export_kv_stream(
    sink: _Writer,
    tensors: Iterable[Any],
    pos: int,
    *,
    model_id: str = "",
    revision: str = "",
    epoch: int = 0,
) -> SnapshotEnvelope:
    """Stream the first ``pos`` bytes of each layer to ``sink``.

    Args:
        sink: Object with ``sendall`` or ``write``.
        tensors: Contiguous layer buffers in export order.
        pos: Leading bytes to export from each layer.
        model_id: Model identifier recorded in the header.
        revision: Model revision recorded in the header.
        epoch: Lease epoch recorded in the header.

    Returns:
        The envelope, including the payload SHA-256 digest.

    Raises:
        ValueError: On invalid arguments or oversized or undersized layers.
    """
    if not isinstance(model_id, str) or not isinstance(revision, str):
        raise ValueError("model_id and revision must be strings")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("epoch must be a non-negative integer")
    views = _layer_views(tensors, pos)
    byte_length = sum(len(view) for view in views)
    if byte_length > MAX_SNAPSHOT_BYTES:
        raise ValueError(f"snapshot of {byte_length} bytes exceeds MAX_SNAPSHOT_BYTES")

    _send(sink, _encode_header(model_id, revision, epoch, pos, byte_length))
    digest = hashlib.sha256()
    for view in views:
        for offset in range(0, len(view), CHUNK_BYTES):
            chunk = view[offset : offset + CHUNK_BYTES]
            digest.update(chunk)
            _send(sink, chunk)
    trailer = digest.digest()
    _send(sink, trailer)
    return SnapshotEnvelope(
        model_id=model_id,
        revision=revision,
        epoch=epoch,
        pos=pos,
        byte_length=byte_length,
        sha256=trailer.hex(),
    )


def relay_kv_stream(
    src: _Reader, dst: _Writer, expected_pos: int
) -> tuple[int, bytes]:
    """Forward one snapshot from ``src`` to ``dst`` while verifying its digest.

    Payload chunks are forwarded as they arrive. The trailer is only forwarded
    after it matches the digest of the forwarded bytes, so a corrupt payload is
    detected before its digest is passed on.

    Args:
        src: Reader producing the snapshot stream.
        dst: Writer receiving the relayed stream.
        expected_pos: The ``pos`` the relay expects the header to carry.

    Returns:
        ``(byte_length, digest)`` where ``digest`` is the raw 32-byte SHA-256.

    Raises:
        EOFError: If the stream is truncated.
        ValueError: On a bad header, unexpected ``pos``, or digest mismatch.
    """
    _validate_pos(expected_pos)
    raw_header, fields = _read_header(src)
    if fields["pos"] != expected_pos:
        raise ValueError("unexpected snapshot pos")
    byte_length = fields["byte_length"]
    _send(dst, raw_header)

    digest = hashlib.sha256()
    remaining = byte_length
    while remaining:
        step = min(CHUNK_BYTES, remaining)
        chunk = _read_exact(src, step)
        digest.update(chunk)
        _send(dst, chunk)
        remaining -= step

    trailer = _read_exact(src, _DIGEST_BYTES)
    if not hmac.compare_digest(digest.digest(), trailer):
        raise ValueError("bad snapshot digest")
    _send(dst, trailer)
    return byte_length, trailer


def restore_kv_stream(
    src: _Reader,
    tensors: Iterable[Any],
    *,
    expected_model_id: str | None = None,
    expected_revision: str | None = None,
    min_epoch: int | None = None,
) -> SnapshotEnvelope:
    """Read a snapshot from ``src`` into writable layer buffers.

    Metadata is checked before any payload is read. The payload is written into
    ``tensors`` as it streams. On digest mismatch the destination is left
    partially written, and the caller must discard it.

    Args:
        src: Reader producing the snapshot stream.
        tensors: Writable contiguous layer buffers, one per exported layer.
        expected_model_id: When given, the header ``model_id`` must match.
        expected_revision: When given, the header ``revision`` must match.
        min_epoch: When given, snapshots older than this epoch are rejected.

    Returns:
        The verified envelope.

    Raises:
        EOFError: If the stream is truncated.
        ValueError: On a bad header, identity or epoch mismatch, layout size
            mismatch, or digest mismatch.
    """
    _, fields = _read_header(src)
    if expected_model_id is not None and fields["model_id"] != expected_model_id:
        raise ValueError("snapshot model_id mismatch")
    if expected_revision is not None and fields["revision"] != expected_revision:
        raise ValueError("snapshot revision mismatch")
    if min_epoch is not None and fields["epoch"] < min_epoch:
        raise ValueError("stale snapshot epoch")

    pos = fields["pos"]
    byte_length = fields["byte_length"]
    destinations = [_byte_view(layer) for layer in tensors]
    for destination in destinations:
        if destination.readonly:
            raise ValueError("restore destinations must be writable")
        if pos > len(destination):
            raise ValueError("destination layer is shorter than snapshot pos")
    if pos * len(destinations) != byte_length:
        raise ValueError("snapshot layout size mismatch")

    digest = hashlib.sha256()
    for destination in destinations:
        for offset in range(0, pos, CHUNK_BYTES):
            step = min(CHUNK_BYTES, pos - offset)
            chunk = _read_exact(src, step)
            digest.update(chunk)
            destination[offset : offset + step] = chunk

    trailer = _read_exact(src, _DIGEST_BYTES)
    if not hmac.compare_digest(digest.digest(), trailer):
        raise ValueError("bad snapshot digest")
    return SnapshotEnvelope(
        model_id=fields["model_id"],
        revision=fields["revision"],
        epoch=fields["epoch"],
        pos=pos,
        byte_length=byte_length,
        sha256=trailer.hex(),
    )
