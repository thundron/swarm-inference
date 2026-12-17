"""Untrusted-peer verification: compact activation/logit commitments and audit sampling.

This module lets a verifier check, cheaply and without trusting the provider,
that a peer ran the claimed model revision over a batch of token positions.
It is a *reference protocol model*, not a production verifier.

What is exact and standard:

* ``digest_hex`` is ``sha256`` over the canonical commitment bytes. Any change
  to the serialized commitment changes the digest (collision resistance of
  SHA-256 is assumed).
* ``audit_draw`` uses ``HMAC-SHA256(beacon_seed, "audit/v1:<session>:<i>")``.
  Given the beacon seed, anyone can recompute every draw, so the sample is
  reproducible and auditable. Unpredictability before the seed is revealed is
  an assumption about the beacon, not something this module proves.
* ``verify_fraud_proof`` re-runs ``verify_batch`` on public inputs. A proof is
  accepted only if the verifier reproduces the same failure reason.

What is a reference model (heuristic, not a proof):

* The activation/logit commitment is *TOPLOC-inspired*, not the TOPLOC
  construction. Per step it stores a compact top-k fingerprint of the index set
  (one byte per entry, from a multiplicative hash of the index) and the
  quantized top-1 value (``int16``, scale ``100``). This gives a proof of about
  339 bytes for a 32-token batch with ``k = 8``, slightly above the ~256-320
  byte target. Fingerprint collisions blur the index-overlap measure, and
  checking only the top-1 value means a provider that corrupts only lower
  top-k values is not caught by value drift. The fingerprints and top-1 values
  are NOT a cryptographic binding to the full activation vector.
* The polynomial digest is a Horner hash over the prime field ``P = 2**61 - 1``
  with a fixed base. It is fast and exact integer arithmetic, and it lets a
  verifier check that a commitment matches a claimed token sequence. It is not
  collision resistant against an adversary who chooses inputs, so the
  cryptographic binding comes from ``digest_hex``.
* Tolerances (``abs_tol``, ``min_index_overlap``) are chosen by the caller.
  Cross-GPU and Metal-vs-CUDA numeric drift is modeled as bounded value noise
  and tie swaps in top-k; no measured drift distribution is claimed here.

This module uses only the Python standard library.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import struct
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "SCALE",
    "MERSENNE_P",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_K",
    "BatchCommitment",
    "VerificationResult",
    "FraudProof",
    "quantize",
    "commit_batch",
    "verify_batch",
    "verify_token_binding",
    "sample_audit_indices",
    "make_fraud_proof",
    "verify_fraud_proof",
]

SCALE = 100.0
INT16_MIN = -32768
INT16_MAX = 32767
MERSENNE_P = (1 << 61) - 1
DEFAULT_BATCH_SIZE = 32
DEFAULT_K = 8
COMMITMENT_VERSION = 1
MAX_BATCH_SIZE = 255

_HEADER = struct.Struct(">BBBI4s")  # version, k, count, start_pos, revision tag
_TRAILER = struct.Struct(">Q")  # polynomial digest over the field P
_TOP1 = struct.Struct(">h")  # quantized top-1 value per step
_POLY_BASE = int.from_bytes(hashlib.sha256(b"toploc-poly/v1").digest()[:8], "big") % MERSENNE_P
_AUDIT_PREFIX = "audit/v1:"
_FINGERPRINT_MULT = 0x9E3779B97F4A7C15
_MASK64 = (1 << 64) - 1

REASON_OK = "ok"
REASON_REVISION = "revision_mismatch"
REASON_TRUNCATED = "truncated_context"
REASON_LENGTH = "length_mismatch"
REASON_INDEX = "index_mismatch"
REASON_VALUE = "value_drift"
REASON_NON_FINITE = "non_finite_reference"


def quantize(value: float) -> int:
    """Quantize a float to a clamped signed ``int16`` at fixed scale ``SCALE``.

    Raises:
        ValueError: If ``value`` is NaN or infinite.
    """
    if not math.isfinite(value):
        raise ValueError("cannot quantize a non-finite value")
    quantized = round(value * SCALE)
    return max(INT16_MIN, min(INT16_MAX, quantized))


def _fingerprint(index: int) -> int:
    """One-byte fingerprint of a vocabulary or hidden-dimension index."""
    return ((index * _FINGERPRINT_MULT) & _MASK64) >> 56


def _revision_tag(model_id: str, revision: str) -> bytes:
    return hashlib.sha256(f"{model_id}\x00{revision}".encode("utf-8")).digest()[:4]


def _top_k(step: Sequence[tuple[int, float]], k: int) -> list[tuple[int, float]]:
    """Return the ``k`` largest pairs, ties broken by smaller index."""
    pairs = []
    for index, value in step:
        if index < 0:
            raise ValueError("top-k indices must be non-negative")
        pairs.append((int(index), float(value)))
    pairs.sort(key=lambda pair: (-pair[1], pair[0]))
    return pairs[:k]


def _poly_digest(
    start_pos: int,
    rev_tag: bytes,
    token_ids: Sequence[int],
    fingerprints: Sequence[Sequence[int]],
    top1: Sequence[int],
) -> int:
    """Horner hash over ``P`` of all commitment inputs (see module docstring)."""
    sequence: list[int] = [start_pos, struct.unpack(">I", rev_tag)[0], len(token_ids)]
    sequence.extend(token_ids)
    for fps, q in zip(fingerprints, top1):
        sequence.extend(fps)
        sequence.append(q)
    digest = 0
    for item in sequence:
        digest = (digest * _POLY_BASE + item) % MERSENNE_P
    return digest


@dataclass(frozen=True)
class BatchCommitment:
    """Compact commitment to one batch of top-k steps.

    Attributes:
        k: Top-k size per step.
        start_pos: First token position covered by the batch.
        rev_tag: 4-byte tag derived from ``(model_id, revision)``.
        fingerprints: Per step, sorted one-byte fingerprints of the top-k indices.
        top1: Per step, quantized top-1 value (``int16``).
        poly_digest: Polynomial digest over the field ``P`` (see module docs).
    """

    k: int
    start_pos: int
    rev_tag: bytes
    fingerprints: tuple[tuple[int, ...], ...]
    top1: tuple[int, ...]
    poly_digest: int

    @property
    def count(self) -> int:
        """Number of token positions covered."""
        return len(self.top1)

    def to_bytes(self) -> bytes:
        """Canonical serialization: header, per-step records, trailer."""
        parts = [_HEADER.pack(COMMITMENT_VERSION, self.k, self.count, self.start_pos, self.rev_tag)]
        for fps, q in zip(self.fingerprints, self.top1):
            parts.append(bytes(fps))
            parts.append(_TOP1.pack(q))
        parts.append(_TRAILER.pack(self.poly_digest))
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, raw: bytes) -> BatchCommitment:
        """Parse a canonical commitment.

        Raises:
            ValueError: If the bytes are truncated, have trailing data, or carry
                an unsupported version.
        """
        if len(raw) < _HEADER.size + _TRAILER.size:
            raise ValueError("commitment too short")
        version, k, count, start_pos, rev_tag = _HEADER.unpack_from(raw, 0)
        if version != COMMITMENT_VERSION:
            raise ValueError(f"unsupported commitment version {version}")
        if k < 1 or count < 1:
            raise ValueError("commitment k and count must be >= 1")
        record = k + _TOP1.size
        expected = _HEADER.size + count * record + _TRAILER.size
        if len(raw) != expected:
            raise ValueError("commitment length does not match header")
        fingerprints: list[tuple[int, ...]] = []
        top1: list[int] = []
        offset = _HEADER.size
        for _ in range(count):
            fingerprints.append(tuple(raw[offset : offset + k]))
            (q,) = _TOP1.unpack_from(raw, offset + k)
            top1.append(q)
            offset += record
        (poly,) = _TRAILER.unpack_from(raw, offset)
        return cls(k, start_pos, rev_tag, tuple(fingerprints), tuple(top1), poly)

    @property
    def digest_hex(self) -> str:
        """SHA-256 of the canonical commitment bytes."""
        return hashlib.sha256(self.to_bytes()).hexdigest()

    @property
    def size_bytes(self) -> int:
        """Serialized size in bytes."""
        return len(self.to_bytes())


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of ``verify_batch``.

    ``max_value_delta`` is the largest absolute difference of quantized top-1
    values across steps. ``min_overlap`` is the smallest per-step fraction of
    committed top-k fingerprints that also appear in the reference.
    ``offending_step`` is the first step that failed, or ``None``.
    """

    ok: bool
    reason: str
    max_value_delta: float
    min_overlap: float
    offending_step: int | None


def commit_batch(
    model_id: str,
    revision: str,
    start_pos: int,
    token_ids: list[int],
    topk_steps: list[list[tuple[int, float]]],
    *,
    k: int = DEFAULT_K,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> BatchCommitment:
    """Build a compact commitment for one batch of token positions.

    Args:
        model_id: Model identifier, bound into the revision tag.
        revision: Model revision, bound into the revision tag.
        start_pos: First token position covered by this batch.
        token_ids: Token ids, one per step.
        topk_steps: Per step, ``(index, value)`` pairs. Each step needs at least
            ``k`` pairs; only the ``k`` largest are committed.
        k: Top-k size.
        batch_size: Maximum number of steps accepted in one batch.

    Raises:
        ValueError: On invalid sizes, negative positions or ids, non-finite
            values, or steps with fewer than ``k`` pairs.
    """
    if not 1 <= k <= 255:
        raise ValueError("k must be in [1, 255]")
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f"batch_size must be in [1, {MAX_BATCH_SIZE}]")
    if len(token_ids) != len(topk_steps):
        raise ValueError("token_ids and topk_steps must have the same length")
    if not 1 <= len(topk_steps) <= batch_size:
        raise ValueError("batch must contain between 1 and batch_size steps")
    if not 0 <= start_pos < 2**32:
        raise ValueError("start_pos out of range")
    if any(int(t) < 0 for t in token_ids):
        raise ValueError("token ids must be non-negative")

    fingerprints: list[tuple[int, ...]] = []
    top1: list[int] = []
    for step_index, step in enumerate(topk_steps):
        if len(step) < k:
            raise ValueError(f"step {step_index} has fewer than k={k} pairs")
        top = _top_k(step, k)
        for _, value in top:
            if not math.isfinite(value):
                raise ValueError("cannot commit non-finite values")
        fingerprints.append(tuple(sorted(_fingerprint(idx) for idx, _ in top)))
        top1.append(quantize(top[0][1]))

    rev_tag = _revision_tag(model_id, revision)
    poly = _poly_digest(start_pos, rev_tag, [int(t) for t in token_ids], fingerprints, top1)
    return BatchCommitment(k, start_pos, rev_tag, tuple(fingerprints), tuple(top1), poly)


def verify_token_binding(commitment: BatchCommitment, token_ids: list[int]) -> bool:
    """Check that ``token_ids`` matches the commitment's polynomial digest.

    This is a fast integrity check, not a collision-resistant binding (see
    module docs).
    """
    if len(token_ids) != commitment.count:
        return False
    expected = _poly_digest(
        commitment.start_pos,
        commitment.rev_tag,
        [int(t) for t in token_ids],
        commitment.fingerprints,
        commitment.top1,
    )
    return hmac.compare_digest(str(expected), str(commitment.poly_digest))


def verify_batch(
    commitment: BatchCommitment,
    reference_topk_steps: list[list[tuple[int, float]]],
    *,
    abs_tol: float = 0.05,
    min_index_overlap: float = 0.75,
    model_id: str | None = None,
    revision: str | None = None,
) -> VerificationResult:
    """Check a commitment against a reference recomputation.

    A step fails when its top-k fingerprint overlap is below
    ``min_index_overlap`` (model spoofing) or when its quantized top-1 value
    differs by more than ``abs_tol`` (precision collapse or drift). A batch with
    the wrong length fails as truncated context or length mismatch. When
    ``model_id`` and ``revision`` are given, the revision tag must match.

    Args:
        commitment: The provider's commitment.
        reference_topk_steps: The verifier's recomputed top-k per step.
        abs_tol: Maximum tolerated absolute value difference.
        min_index_overlap: Minimum tolerated per-step fingerprint overlap.
        model_id: Expected model id, checked when given with ``revision``.
        revision: Expected model revision.
    """
    if model_id is not None and revision is not None:
        if commitment.rev_tag != _revision_tag(model_id, revision):
            return VerificationResult(False, REASON_REVISION, 0.0, 0.0, None)

    if len(reference_topk_steps) < commitment.count:
        return VerificationResult(False, REASON_TRUNCATED, 0.0, 0.0, None)
    if len(reference_topk_steps) > commitment.count:
        return VerificationResult(False, REASON_LENGTH, 0.0, 0.0, None)

    max_delta = 0.0
    min_overlap = 1.0
    offending: int | None = None
    reason = REASON_OK
    for step_index, step in enumerate(reference_topk_steps):
        top = _top_k(step, commitment.k)
        if any(not math.isfinite(value) for _, value in top):
            return VerificationResult(False, REASON_NON_FINITE, max_delta, min_overlap, step_index)

        ref_counts = Counter(_fingerprint(idx) for idx, _ in top)
        committed = Counter(commitment.fingerprints[step_index])
        overlap = sum((committed & ref_counts).values()) / commitment.k
        if top:
            delta = abs(commitment.top1[step_index] - quantize(top[0][1])) / SCALE
        else:
            delta = math.inf
        max_delta = max(max_delta, delta) if math.isfinite(delta) else max_delta
        min_overlap = min(min_overlap, overlap)

        if offending is None:
            if overlap < min_index_overlap:
                offending, reason = step_index, REASON_INDEX
            elif not math.isfinite(delta) or delta > abs_tol + 1e-12:
                offending, reason = step_index, REASON_VALUE

    if offending is not None and not math.isfinite(max_delta):
        max_delta = 0.0
    return VerificationResult(offending is None, reason, max_delta, min_overlap, offending)


def sample_audit_indices(
    beacon_seed: bytes,
    session_id: str,
    total_batches: int,
    *,
    sample_rate: float = 0.15,
    min_samples: int = 1,
) -> list[int]:
    """Select batches to audit with a seed-derived HMAC draw per batch.

    Batch ``i`` is audited when ``HMAC-SHA256(beacon_seed, "audit/v1:<session>:<i>")``,
    read as a uniform value in ``[0, 1)``, is below ``sample_rate``. If that
    yields fewer than ``min(min_samples, total_batches)`` batches, the lowest
    draws among the rest fill the gap. The result is sorted and depends only on
    ``(beacon_seed, session_id, total_batches, sample_rate, min_samples)``.

    Args:
        beacon_seed: Public or committed randomness. It must be revealed only
            after the provider has committed to its batches.
        session_id: Session identifier, domain-separating draws per session.
        total_batches: Number of batches in the session.
        sample_rate: Expected fraction of batches audited, in ``[0, 1]``.
        min_samples: Minimum number of audited batches.

    Raises:
        ValueError: On invalid parameters.
    """
    if not isinstance(beacon_seed, (bytes, bytearray)):
        raise ValueError("beacon_seed must be bytes")
    if total_batches < 0:
        raise ValueError("total_batches must be non-negative")
    if not 0.0 <= sample_rate <= 1.0:
        raise ValueError("sample_rate must be in [0, 1]")
    if min_samples < 0:
        raise ValueError("min_samples must be non-negative")

    draws: list[tuple[float, int]] = []
    for index in range(total_batches):
        message = f"{_AUDIT_PREFIX}{session_id}:{index}".encode("utf-8")
        digest = hmac.new(bytes(beacon_seed), message, hashlib.sha256).digest()
        draws.append((int.from_bytes(digest[:8], "big") / 2**64, index))

    selected = {index for value, index in draws if value < sample_rate}
    needed = min(min_samples, total_batches)
    if len(selected) < needed:
        for _, index in sorted(draws):
            if index not in selected:
                selected.add(index)
                if len(selected) >= needed:
                    break
    return sorted(selected)


def _witness_hash(reference_topk_steps: list[list[tuple[int, float]]]) -> str:
    canonical = [[[int(i), float(v)] for i, v in step] for step in reference_topk_steps]
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class FraudProof:
    """Evidence that a committed batch fails verification.

    The proof names the provider and batch, the commitment digest, the failure
    reason and metrics, and a hash of the reference witness. ``auditor_tag`` is an
    optional HMAC for attribution. Anyone holding the public commitment and the
    reference can re-check the proof with ``verify_fraud_proof`` and no key.
    """

    provider_id: str
    session_id: str
    batch_index: int
    commitment_digest: str
    verification_reason: str
    max_value_delta: float
    min_overlap: float
    witness_hash: str
    auditor_tag: str = ""

    def payload_bytes(self) -> bytes:
        """Canonical JSON over every field except ``auditor_tag``."""
        body = {
            "provider_id": self.provider_id,
            "session_id": self.session_id,
            "batch_index": self.batch_index,
            "commitment_digest": self.commitment_digest,
            "verification_reason": self.verification_reason,
            "max_value_delta": self.max_value_delta,
            "min_overlap": self.min_overlap,
            "witness_hash": self.witness_hash,
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def make_fraud_proof(
    provider_id: str,
    session_id: str,
    batch_index: int,
    commitment: BatchCommitment,
    result: VerificationResult,
    reference_topk_steps: list[list[tuple[int, float]]],
    *,
    auditor_key: bytes | None = None,
) -> FraudProof:
    """Package a failing ``VerificationResult`` as a ``FraudProof``.

    Raises:
        ValueError: If ``result`` is a passing verification.
    """
    if result.ok:
        raise ValueError("cannot build a fraud proof from a passing verification")
    proof = FraudProof(
        provider_id=provider_id,
        session_id=session_id,
        batch_index=batch_index,
        commitment_digest=commitment.digest_hex,
        verification_reason=result.reason,
        max_value_delta=float(result.max_value_delta),
        min_overlap=float(result.min_overlap),
        witness_hash=_witness_hash(reference_topk_steps),
    )
    if auditor_key is None:
        return proof
    tag = hmac.new(bytes(auditor_key), proof.payload_bytes(), hashlib.sha256).hexdigest()
    return FraudProof(**{**proof.__dict__, "auditor_tag": tag})


def verify_fraud_proof(
    proof: FraudProof,
    commitment: BatchCommitment,
    reference_topk_steps: list[list[tuple[int, float]]],
    *,
    auditor_key: bytes | None = None,
    model_id: str | None = None,
    revision: str | None = None,
    abs_tol: float = 0.05,
    min_index_overlap: float = 0.75,
) -> bool:
    """Return True only if the proof is reproduced from public inputs.

    The check passes only if the commitment digest and witness hash match, the
    verifier's own ``verify_batch`` fails with the same reason and metrics, and,
    when ``auditor_key`` is given, the auditor tag matches.
    """
    if proof.commitment_digest != commitment.digest_hex:
        return False
    if proof.witness_hash != _witness_hash(reference_topk_steps):
        return False
    if auditor_key is not None:
        expected = hmac.new(bytes(auditor_key), proof.payload_bytes(), hashlib.sha256).hexdigest()
        if not proof.auditor_tag or not hmac.compare_digest(expected, proof.auditor_tag):
            return False
    result = verify_batch(
        commitment,
        reference_topk_steps,
        model_id=model_id,
        revision=revision,
        abs_tol=abs_tol,
        min_index_overlap=min_index_overlap,
    )
    if result.ok or result.reason != proof.verification_reason:
        return False
    return (
        abs(result.max_value_delta - proof.max_value_delta) < 1e-12
        and abs(result.min_overlap - proof.min_overlap) < 1e-12
    )
