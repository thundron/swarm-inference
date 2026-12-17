"""Tests for untrusted-peer verification and the incentive ledger."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_inference.incentives import IncentiveLedger  # noqa: E402
from swarm_inference.verify import (  # noqa: E402
    BatchCommitment,
    commit_batch,
    make_fraud_proof,
    sample_audit_indices,
    verify_batch,
    verify_fraud_proof,
    verify_token_binding,
)

MODEL = "reference-model"
REVISION = "rev-1"
K = 8
BATCH = 32


def _reference_steps(n: int = BATCH, *, index_offset: int = 0) -> list[list[tuple[int, float]]]:
    steps = []
    for s in range(n):
        step = []
        for j in range(K):
            index = (s * 37 + j * 101 + index_offset) % 50000
            step.append((index, 10.0 - j * 0.5 + s * 0.01))
        steps.append(step)
    return steps


def _noisy(steps, amplitude: float, seed: int = 7):
    rng = random.Random(seed)
    return [
        [(idx, val + rng.uniform(-amplitude, amplitude)) for idx, val in step] for step in steps
    ]


def _honest_commitment(reference=None):
    reference = reference if reference is not None else _reference_steps()
    tokens = list(range(1000, 1000 + len(reference)))
    return commit_batch(MODEL, REVISION, 0, tokens, _noisy(reference, 0.02), k=K)


class CommitmentSerializationTests(unittest.TestCase):
    def test_compact_footprint_for_32_token_batch(self) -> None:
        commitment = _honest_commitment()
        raw = commitment.to_bytes()
        # 11-byte header + 32 * (8 fingerprints + int16 top-1) + 8-byte digest.
        self.assertEqual(len(raw), 11 + 32 * 10 + 8)
        self.assertLessEqual(len(raw), 340)
        self.assertGreaterEqual(len(raw), 256)
        self.assertEqual(commitment.size_bytes, len(raw))

    def test_round_trip_preserves_commitment_and_digest(self) -> None:
        commitment = _honest_commitment()
        restored = BatchCommitment.from_bytes(commitment.to_bytes())
        self.assertEqual(restored, commitment)
        self.assertEqual(restored.digest_hex, commitment.digest_hex)
        self.assertEqual(len(commitment.digest_hex), 64)

    def test_from_bytes_rejects_truncated_input(self) -> None:
        raw = _honest_commitment().to_bytes()
        with self.assertRaises(ValueError):
            BatchCommitment.from_bytes(raw[:-1])

    def test_token_binding_detects_substituted_tokens(self) -> None:
        reference = _reference_steps()
        tokens = list(range(1000, 1000 + BATCH))
        commitment = commit_batch(MODEL, REVISION, 0, tokens, _noisy(reference, 0.0), k=K)
        self.assertTrue(verify_token_binding(commitment, tokens))
        tampered = list(tokens)
        tampered[5] += 1
        self.assertFalse(verify_token_binding(commitment, tampered))

    def test_digest_changes_with_revision(self) -> None:
        reference = _reference_steps()
        tokens = list(range(BATCH))
        a = commit_batch(MODEL, "rev-a", 0, tokens, reference, k=K)
        b = commit_batch(MODEL, "rev-b", 0, tokens, reference, k=K)
        self.assertNotEqual(a.digest_hex, b.digest_hex)


class VerifyBatchTests(unittest.TestCase):
    def test_honest_provider_with_float_noise_passes(self) -> None:
        commitment = _honest_commitment()
        result = verify_batch(commitment, _reference_steps())
        self.assertTrue(result.ok, result)
        self.assertEqual(result.reason, "ok")
        self.assertLessEqual(result.max_value_delta, 0.05)
        self.assertEqual(result.min_overlap, 1.0)
        self.assertIsNone(result.offending_step)

    def test_matching_revision_passes_and_wrong_revision_fails(self) -> None:
        commitment = _honest_commitment()
        ok = verify_batch(commitment, _reference_steps(), model_id=MODEL, revision=REVISION)
        self.assertTrue(ok.ok)
        wrong = verify_batch(commitment, _reference_steps(), model_id=MODEL, revision="rev-2")
        self.assertFalse(wrong.ok)
        self.assertEqual(wrong.reason, "revision_mismatch")

    def test_model_spoofing_fails_on_index_overlap(self) -> None:
        commitment = _honest_commitment()
        spoofed = _reference_steps(index_offset=1_000_003)
        result = verify_batch(commitment, spoofed)
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "index_mismatch")
        self.assertLess(result.min_overlap, 0.75)
        self.assertEqual(result.offending_step, 0)

    def test_precision_collapse_fails_on_value_drift(self) -> None:
        commitment = _honest_commitment()
        collapsed = [[(i, v * 0.5) for i, v in step] for step in _reference_steps()]
        result = verify_batch(commitment, collapsed)
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "value_drift")
        self.assertGreater(result.max_value_delta, 0.05)

    def test_truncated_context_fails(self) -> None:
        commitment = _honest_commitment()
        result = verify_batch(commitment, _reference_steps(BATCH - 4))
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "truncated_context")

    def test_longer_reference_fails_as_length_mismatch(self) -> None:
        commitment = _honest_commitment()
        result = verify_batch(commitment, _reference_steps(BATCH + 2))
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "length_mismatch")

    def test_non_finite_reference_fails(self) -> None:
        commitment = _honest_commitment()
        reference = _reference_steps()
        reference[3] = [(i, float("nan")) for i, _ in reference[3]]
        result = verify_batch(commitment, reference)
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "non_finite_reference")
        self.assertEqual(result.offending_step, 3)

    def test_commit_rejects_bad_inputs(self) -> None:
        reference = _reference_steps()
        short_step = [[(i, 1.0) for i in range(K - 1)]]
        with self.assertRaises(ValueError):
            commit_batch(MODEL, REVISION, 0, [1], short_step, k=K)
        with self.assertRaises(ValueError):
            commit_batch(MODEL, REVISION, 0, list(range(33)), _reference_steps(33), k=K)
        bad = [[(0, float("inf"))] * K]
        with self.assertRaises(ValueError):
            commit_batch(MODEL, REVISION, 0, [1], bad, k=K)


class FraudProofTests(unittest.TestCase):
    def _failing(self):
        commitment = _honest_commitment()
        reference = _reference_steps(index_offset=1_000_003)
        result = verify_batch(commitment, reference)
        self.assertFalse(result.ok)
        return commitment, reference, result

    def test_failed_verification_yields_verifiable_fraud_proof(self) -> None:
        commitment, reference, result = self._failing()
        key = b"auditor-key"
        proof = make_fraud_proof(
            "prov-1", "sess-1", 4, commitment, result, reference, auditor_key=key
        )
        self.assertEqual(proof.verification_reason, "index_mismatch")
        self.assertEqual(proof.commitment_digest, commitment.digest_hex)
        self.assertTrue(verify_fraud_proof(proof, commitment, reference, auditor_key=key))
        # Public re-check without the auditor key also works.
        self.assertTrue(verify_fraud_proof(proof, commitment, reference))

    def test_forged_or_mismatched_proofs_are_rejected(self) -> None:
        commitment, reference, result = self._failing()
        key = b"auditor-key"
        proof = make_fraud_proof(
            "prov-1", "sess-1", 4, commitment, result, reference, auditor_key=key
        )
        self.assertFalse(verify_fraud_proof(proof, commitment, reference, auditor_key=b"other"))
        forged_reason = type(proof)(**{**proof.__dict__, "verification_reason": "value_drift"})
        self.assertFalse(verify_fraud_proof(forged_reason, commitment, reference))
        other_witness = _reference_steps(index_offset=7)
        self.assertFalse(verify_fraud_proof(proof, commitment, other_witness))

    def test_passing_batch_cannot_produce_fraud_proof(self) -> None:
        commitment = _honest_commitment()
        result = verify_batch(commitment, _reference_steps())
        with self.assertRaises(ValueError):
            make_fraud_proof("p", "s", 0, commitment, result, _reference_steps())


class AuditSamplingTests(unittest.TestCase):
    def test_deterministic_for_same_seed_and_session(self) -> None:
        a = sample_audit_indices(b"beacon-1", "sess-1", 500, sample_rate=0.15)
        b = sample_audit_indices(b"beacon-1", "sess-1", 500, sample_rate=0.15)
        self.assertEqual(a, b)
        self.assertEqual(a, sorted(a))

    def test_changes_across_beacons_and_sessions(self) -> None:
        base = sample_audit_indices(b"beacon-1", "sess-1", 500, sample_rate=0.15)
        other_beacon = sample_audit_indices(b"beacon-2", "sess-1", 500, sample_rate=0.15)
        other_session = sample_audit_indices(b"beacon-1", "sess-2", 500, sample_rate=0.15)
        self.assertNotEqual(base, other_beacon)
        self.assertNotEqual(base, other_session)

    def test_sample_rate_and_min_samples(self) -> None:
        sample = sample_audit_indices(b"beacon-1", "sess-1", 1000, sample_rate=0.15)
        self.assertTrue(100 <= len(sample) <= 200, len(sample))
        floor = sample_audit_indices(b"beacon-1", "sess-1", 100, sample_rate=0.0, min_samples=3)
        self.assertEqual(len(floor), 3)
        self.assertEqual(sample_audit_indices(b"b", "s", 0), [])

    def test_rejects_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            sample_audit_indices(b"b", "s", 10, sample_rate=1.5)
        with self.assertRaises(ValueError):
            sample_audit_indices("not-bytes", "s", 10)  # type: ignore[arg-type]


def _fraud_fixture():
    commitment = _honest_commitment()
    reference = _reference_steps(index_offset=1_000_003)
    result = verify_batch(commitment, reference)
    return commitment, reference, result


class IncentiveLedgerTests(unittest.TestCase):
    def _ledger(self) -> IncentiveLedger:
        commitment, reference, _ = _fraud_fixture()
        return IncentiveLedger(
            min_stake=10.0,
            fraud_verifier=lambda proof: verify_fraud_proof(proof, commitment, reference),
        )

    def _proof(self, provider_id: str, batch_index: int = 0):
        commitment, reference, result = _fraud_fixture()
        return make_fraud_proof(provider_id, "sess-1", batch_index, commitment, result, reference)

    def test_rejects_under_staked_sybil(self) -> None:
        ledger = self._ledger()
        with self.assertRaises(ValueError):
            ledger.register_provider("sybil", stake=9.99)
        self.assertNotIn("sybil", ledger.accounts)
        ledger.register_provider("honest", stake=10.0)
        self.assertIn("honest", ledger.accounts)

    def test_vouching_requires_active_voucher(self) -> None:
        ledger = self._ledger()
        with self.assertRaises(ValueError):
            ledger.register_provider("p", stake=10.0, vouched_by="ghost")
        ledger.register_provider("voucher", stake=50.0)
        account = ledger.register_provider("p", stake=10.0, vouched_by="voucher")
        self.assertEqual(account.vouched_by, "voucher")
        self.assertEqual(account.vouch_weight, 10.0)

    def test_committed_token_credit_is_idempotent(self) -> None:
        ledger = self._ledger()
        ledger.register_provider("p", stake=10.0)
        first = ledger.credit_committed_tokens(
            "p", session_id="s", epoch=1, token_count=100, closure_cert="cert-a"
        )
        replay = ledger.credit_committed_tokens(
            "p", session_id="s", epoch=1, token_count=100, closure_cert="cert-a"
        )
        diff_voter_cert = ledger.credit_committed_tokens(
            "p", session_id="s", epoch=1, token_count=100, closure_cert="cert-b"
        )
        self.assertGreater(first, 0)
        self.assertEqual(replay, 0.0)
        self.assertEqual(diff_voter_cert, 0.0)
        self.assertAlmostEqual(ledger.accounts["p"].earned_decode, first)

    def test_standby_bounty_only_when_qualified(self) -> None:
        ledger = self._ledger()
        ledger.register_provider("p", stake=10.0)
        unqualified = ledger.credit_standby_protection(
            "p", session_id="s", qualified_seconds=60.0, was_qualified=False
        )
        self.assertEqual(unqualified, 0.0)
        qualified = ledger.credit_standby_protection(
            "p", session_id="s", qualified_seconds=60.0, was_qualified=True
        )
        self.assertGreater(qualified, 0.0)
        self.assertAlmostEqual(ledger.accounts["p"].earned_standby, qualified)

    def test_slash_reduces_stake_and_jails_below_min(self) -> None:
        ledger = self._ledger()
        ledger.register_provider("p", stake=12.0)
        proof = self._proof("p")
        report = ledger.slash_provider("p", proof, slash_fraction=0.5, challenger_id="c")
        account = ledger.accounts["p"]
        self.assertAlmostEqual(account.stake, 6.0)
        self.assertAlmostEqual(report["slashed"], 6.0)
        self.assertTrue(account.jailed)
        self.assertTrue(report["jailed"])
        self.assertAlmostEqual(ledger.challenger_rewards["c"], 3.0)
        self.assertAlmostEqual(ledger.burned, 3.0)

    def test_slash_is_at_most_once_per_batch(self) -> None:
        ledger = self._ledger()
        ledger.register_provider("p", stake=100.0)
        proof = self._proof("p")
        ledger.slash_provider("p", proof)
        with self.assertRaises(ValueError):
            ledger.slash_provider("p", proof)

    def test_slash_refuses_unverified_proof(self) -> None:
        ledger = IncentiveLedger(min_stake=10.0, fraud_verifier=lambda proof: False)
        ledger.register_provider("p", stake=100.0)
        with self.assertRaises(ValueError):
            ledger.slash_provider("p", self._proof("p"))
        self.assertEqual(ledger.accounts["p"].stake, 100.0)
        bare = IncentiveLedger(min_stake=10.0)
        bare.register_provider("p", stake=100.0)
        with self.assertRaises(ValueError):
            bare.slash_provider("p", self._proof("p"))

    def test_slash_penalizes_web_of_trust_voucher(self) -> None:
        ledger = self._ledger()
        ledger.register_provider("voucher", stake=100.0)
        ledger.register_provider("sybil", stake=100.0, vouched_by="voucher")
        report = ledger.slash_provider("sybil", self._proof("sybil"), slash_fraction=0.5)
        self.assertEqual(report["voucher_id"], "voucher")
        self.assertAlmostEqual(report["voucher_penalty"], 0.1 * 50.0)
        self.assertAlmostEqual(ledger.accounts["voucher"].stake, 95.0)
        self.assertFalse(ledger.accounts["voucher"].jailed)

    def test_jailed_provider_earns_nothing(self) -> None:
        ledger = self._ledger()
        ledger.register_provider("p", stake=12.0)
        ledger.slash_provider("p", self._proof("p"))
        self.assertEqual(
            ledger.credit_committed_tokens(
                "p", session_id="s", epoch=2, token_count=50, closure_cert="c2"
            ),
            0.0,
        )

    def test_sybil_attack_is_ev_negative_when_detection_outweighs_gain(self) -> None:
        ledger = self._ledger()
        cheat = ledger.sybil_attack_analysis(
            honest_stake=100.0,
            audit_rate=0.1,
            slash_fraction=0.5,
            cheat_gain_per_batch=1.0,
            stake_per_node=100.0,
        )
        # audit_rate * slash_fraction * stake = 0.05 * 100 = 5 > gain of 1.
        self.assertLess(cheat["expected_profit_per_batch"], 0)
        self.assertTrue(cheat["incentive_compatible"])
        self.assertLessEqual(cheat["min_deterrent_stake"], 100.0)

        profitable = ledger.sybil_attack_analysis(
            honest_stake=100.0,
            audit_rate=0.1,
            slash_fraction=0.5,
            cheat_gain_per_batch=10.0,
            stake_per_node=100.0,
        )
        self.assertGreater(profitable["expected_profit_per_batch"], 0)
        self.assertFalse(profitable["incentive_compatible"])


if __name__ == "__main__":
    unittest.main()
