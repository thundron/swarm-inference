"""Unit tests for the stdlib-only swarm-inference core primitives."""

from __future__ import annotations

import io
import math
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_inference import auth  # noqa: E402
from swarm_inference import kv_wire  # noqa: E402
from swarm_inference.auth import (  # noqa: E402
    ROLE_CLIENT,
    ROLE_GATEWAY,
    ROLE_PROVIDER,
    VALID_ROLES,
    NetworkAuthority,
    TokenError,
    parse_unverified_claims,
)
from swarm_inference.budget import (  # noqa: E402
    ReplayBudgetAdmission,
    choose_borrow_limit,
)
from swarm_inference.lease import SlotLease  # noqa: E402
from swarm_inference.qualification import (  # noqa: E402
    check_qualification,
    monitor_rolling_qualification,
)
from swarm_inference.sink import IdempotentToolSink  # noqa: E402


class FakeClock:
    """Deterministic, manually advanced clock."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class AuthTests(unittest.TestCase):
    """Capability tokens: role separation, isolation, allowlists, expiry, revocation."""

    def setUp(self) -> None:
        self.clock = FakeClock()
        self.secret = b"s" * 32
        self.authority = NetworkAuthority("net-a", self.secret, clock=self.clock)

    def test_role_constants(self) -> None:
        self.assertEqual(ROLE_CLIENT, "client")
        self.assertEqual(ROLE_PROVIDER, "provider")
        self.assertEqual(ROLE_GATEWAY, "gateway")
        self.assertEqual(VALID_ROLES, frozenset({"client", "provider", "gateway"}))

    def test_token_round_trip_and_claims(self) -> None:
        token = self.authority.issue_token(
            subject="alice", role=ROLE_CLIENT, allowed_models=["m1"], ttl_s=60
        )
        claims = self.authority.verify_token(token)
        self.assertEqual(claims["v"], 1)
        self.assertEqual(claims["net"], "net-a")
        self.assertEqual(claims["sub"], "alice")
        self.assertEqual(claims["role"], ROLE_CLIENT)
        self.assertEqual(claims["models"], ["m1"])
        self.assertEqual(claims["exp"], 1060.0)
        self.assertEqual(len(claims["jti"]), 32)

    def test_role_separation(self) -> None:
        client = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        provider = self.authority.issue_token(subject="p", role=ROLE_PROVIDER)
        gateway = self.authority.issue_token(subject="g", role=ROLE_GATEWAY)
        self.authority.verify_token(client, required_role=ROLE_CLIENT)
        self.authority.verify_token(provider, required_role=ROLE_PROVIDER)
        self.authority.verify_token(gateway, required_role=ROLE_GATEWAY)
        with self.assertRaises(TokenError):
            self.authority.verify_token(client, required_role=ROLE_PROVIDER)
        with self.assertRaises(TokenError):
            self.authority.verify_token(provider, required_role=ROLE_GATEWAY)
        with self.assertRaises(TokenError):
            self.authority.verify_token(gateway, required_role=ROLE_CLIENT)

    def test_invalid_role_rejected_at_issue_and_verify(self) -> None:
        with self.assertRaises(ValueError):
            self.authority.issue_token(subject="x", role="admin")
        token = self.authority.issue_token(subject="x", role=ROLE_CLIENT)
        with self.assertRaises(ValueError):
            self.authority.verify_token(token, required_role="admin")

    def test_network_id_isolation_by_name(self) -> None:
        other = NetworkAuthority("net-b", self.secret, clock=self.clock)
        token = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        with self.assertRaises(TokenError):
            other.verify_token(token)

    def test_network_id_isolation_by_secret(self) -> None:
        other = NetworkAuthority("net-a", b"t" * 32, clock=self.clock)
        token = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        with self.assertRaises(TokenError):
            other.verify_token(token)

    def test_generated_secrets_differ(self) -> None:
        first = NetworkAuthority("n", clock=self.clock)
        second = NetworkAuthority("n", clock=self.clock)
        token = first.issue_token(subject="c", role=ROLE_CLIENT)
        self.assertEqual(first.verify_token(token)["sub"], "c")
        with self.assertRaises(TokenError):
            second.verify_token(token)

    def test_model_allowlist(self) -> None:
        token = self.authority.issue_token(
            subject="p", role=ROLE_PROVIDER, allowed_models=("m1", "m2")
        )
        self.authority.verify_token(token, model="m1")
        self.authority.verify_token(token, model="m2")
        with self.assertRaises(TokenError):
            self.authority.verify_token(token, model="m3")

    def test_default_wildcard_allows_any_model(self) -> None:
        token = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        self.assertEqual(self.authority.verify_token(token)["models"], ["*"])
        self.authority.verify_token(token, model="anything")

    def test_empty_allowlist_authorizes_no_model(self) -> None:
        token = self.authority.issue_token(subject="c", role=ROLE_CLIENT, allowed_models=[])
        self.authority.verify_token(token)
        with self.assertRaises(TokenError):
            self.authority.verify_token(token, model="m1")

    def test_expiry(self) -> None:
        token = self.authority.issue_token(subject="c", role=ROLE_CLIENT, ttl_s=10)
        self.clock.advance(9.9)
        self.authority.verify_token(token)
        self.clock.advance(0.1)
        with self.assertRaises(TokenError) as ctx:
            self.authority.verify_token(token)
        self.assertIn("expired", str(ctx.exception))

    def test_token_error_is_permission_error(self) -> None:
        self.assertTrue(issubclass(TokenError, PermissionError))

    def test_tampered_payload_rejected(self) -> None:
        token = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        payload_part, sig_part = token.split(".")
        claims = parse_unverified_claims(token)
        self.assertIsNotNone(claims)
        claims["role"] = ROLE_GATEWAY
        import base64
        import json

        forged_payload = base64.urlsafe_b64encode(
            json.dumps(claims, sort_keys=True, separators=(",", ":")).encode()
        ).rstrip(b"=").decode()
        with self.assertRaises(TokenError):
            self.authority.verify_token(f"{forged_payload}.{sig_part}")
        self.assertNotEqual(payload_part, forged_payload)

    def test_flipped_signature_rejected(self) -> None:
        token = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        payload_part, sig_part = token.split(".")
        flipped = ("A" if sig_part[0] != "A" else "B") + sig_part[1:]
        with self.assertRaises(TokenError):
            self.authority.verify_token(f"{payload_part}.{flipped}")

    def test_malformed_tokens_rejected(self) -> None:
        for bad in ("", "no-dot", "a.b.c", "!!!.???", 123):
            with self.subTest(token=bad):
                with self.assertRaises(TokenError):
                    self.authority.verify_token(bad)  # type: ignore[arg-type]

    def test_live_revocation_by_token(self) -> None:
        token = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        self.authority.verify_token(token)
        jti = self.authority.revoke(token)
        self.assertTrue(self.authority.is_revoked(jti))
        with self.assertRaises(TokenError) as ctx:
            self.authority.verify_token(token)
        self.assertIn("revoked", str(ctx.exception))

    def test_revocation_by_raw_jti(self) -> None:
        token = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        jti = parse_unverified_claims(token)["jti"]
        self.assertEqual(self.authority.revoke(jti), jti)
        with self.assertRaises(TokenError):
            self.authority.verify_token(token)

    def test_revoke_rejects_forged_token_and_bad_jti(self) -> None:
        token = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        payload_part, _ = token.split(".")
        with self.assertRaises(TokenError):
            self.authority.revoke(f"{payload_part}.AAAA")
        with self.assertRaises(ValueError):
            self.authority.revoke("not-a-jti")

    def test_revocation_is_per_token(self) -> None:
        first = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        second = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        self.authority.revoke(first)
        self.authority.verify_token(second)

    def test_verifier_config_is_non_secret(self) -> None:
        token = self.authority.issue_token(subject="c", role=ROLE_CLIENT)
        self.assertEqual(
            self.authority.export_public_verifier_config(),
            {"network_id": "net-a", "revoked_count": 0},
        )
        self.authority.revoke(token)
        config = self.authority.export_public_verifier_config()
        self.assertEqual(config["revoked_count"], 1)
        self.assertNotIn("secret", str(config).lower())
        self.assertNotIn(self.secret.hex(), str(config))

    def test_parse_unverified_claims(self) -> None:
        token = self.authority.issue_token(subject="c", role=ROLE_PROVIDER)
        claims = parse_unverified_claims(token)
        self.assertEqual(claims["role"], ROLE_PROVIDER)
        self.assertIsNone(parse_unverified_claims("garbage"))
        self.assertIsNone(parse_unverified_claims(12))  # type: ignore[arg-type]
        self.assertIsNone(parse_unverified_claims("!!.!!"))

    def test_issue_argument_validation(self) -> None:
        with self.assertRaises(ValueError):
            self.authority.issue_token(subject="", role=ROLE_CLIENT)
        with self.assertRaises(ValueError):
            self.authority.issue_token(subject="   ", role=ROLE_CLIENT)
        for ttl in (0, -1, float("nan"), float("inf")):
            with self.subTest(ttl=ttl):
                with self.assertRaises(ValueError):
                    self.authority.issue_token(subject="c", role=ROLE_CLIENT, ttl_s=ttl)
        with self.assertRaises(ValueError):
            self.authority.issue_token(subject="c", role=ROLE_CLIENT, allowed_models=[""])

    def test_constructor_validation(self) -> None:
        with self.assertRaises(ValueError):
            NetworkAuthority("")
        with self.assertRaises(ValueError):
            NetworkAuthority("n", b"")

    def test_default_secret_is_32_bytes(self) -> None:
        authority = NetworkAuthority("n")
        self.assertEqual(len(authority._secret), auth._SECRET_BYTES)  # noqa: SLF001

    def test_concurrent_revocation_is_consistent(self) -> None:
        tokens = [self.authority.issue_token(subject="c", role=ROLE_CLIENT) for _ in range(16)]
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(self.authority.revoke, tokens))
        self.assertEqual(self.authority.export_public_verifier_config()["revoked_count"], 16)


class BudgetTests(unittest.TestCase):
    """Borrow-limit arithmetic and admission policies."""

    def test_refuse_non_finite_negative_and_zero_rate(self) -> None:
        for rate in (0, -1, float("nan"), float("inf")):
            with self.subTest(rate=rate):
                self.assertEqual(choose_borrow_limit(2, 0.5, rate), 0)
        self.assertEqual(choose_borrow_limit(float("nan"), 0.5, 0.01), 0)
        self.assertEqual(choose_borrow_limit(2, float("inf"), 0.01), 0)
        self.assertEqual(choose_borrow_limit(2, -0.1, 0.01), 0)
        self.assertEqual(choose_borrow_limit(2, 0.5, 0.01, margin=-0.1), 0)
        self.assertEqual(choose_borrow_limit(2, 0.5, 0.01, margin=float("nan")), 0)

    def test_refuses_when_restore_exceeds_budget(self) -> None:
        self.assertEqual(choose_borrow_limit(2, 1.99, 0.01), 0)

    def test_cap_at_max_batch(self) -> None:
        self.assertEqual(choose_borrow_limit(2, 0.1, 0.001), 32)
        self.assertEqual(choose_borrow_limit(2, 0.1, 0.001, max_batch=5), 5)

    def test_reserved_margin_respected(self) -> None:
        for restore in (0.2, 0.8, 1.2, 1.8, 2.5):
            for dt in (0.02, 0.05, 0.1, 0.2):
                with self.subTest(restore=restore, dt=dt):
                    n = choose_borrow_limit(2, restore, dt)
                    if n:
                        self.assertLessEqual(restore + 0.15 + 1.5 * dt * n, 2 + 1e-12)
                    self.assertLessEqual(choose_borrow_limit(2, restore, 2 * dt), n)

    def test_monotonic_in_margin_and_budget(self) -> None:
        base = choose_borrow_limit(2, 0.5, 0.05, margin=0.0)
        self.assertGreaterEqual(base, choose_borrow_limit(2, 0.5, 0.05, margin=0.2))
        self.assertLessEqual(
            choose_borrow_limit(1.0, 0.5, 0.05), choose_borrow_limit(3.0, 0.5, 0.05)
        )

    def test_result_is_int_in_range(self) -> None:
        value = choose_borrow_limit(2, 0.3, 0.07)
        self.assertIsInstance(value, int)
        self.assertTrue(0 <= value <= 32)
        self.assertFalse(math.isnan(value))

    def test_shared_policy(self) -> None:
        policy = ReplayBudgetAdmission(policy="shared", max_slots=2)
        kwargs = dict(replay_backlog_s=99.0, estimated_restore_s=99.0, estimated_decode_s=99.0)
        self.assertEqual(policy.admit(active_sessions=0, **kwargs), (True, "admitted_shared"))
        self.assertEqual(policy.admit(active_sessions=1, **kwargs), (True, "admitted_shared"))
        self.assertEqual(policy.admit(active_sessions=2, **kwargs), (False, "capacity_full"))
        self.assertEqual(
            policy.admit(active_sessions=0, protected=False, **kwargs),
            (False, "queued_unprotected"),
        )

    def test_static_policy_reserves_slots(self) -> None:
        policy = ReplayBudgetAdmission(policy="static", max_slots=3, reserved_slots=1)
        kwargs = dict(replay_backlog_s=0.0, estimated_restore_s=0.0, estimated_decode_s=0.0)
        self.assertEqual(policy.admit(active_sessions=0, **kwargs), (True, "admitted_static"))
        self.assertEqual(policy.admit(active_sessions=1, **kwargs), (True, "admitted_static"))
        self.assertEqual(
            policy.admit(active_sessions=2, **kwargs), (False, "static_reservation_full")
        )
        self.assertEqual(
            policy.admit(active_sessions=0, protected=False, **kwargs),
            (False, "queued_unprotected"),
        )

    def test_static_policy_keeps_at_least_one_slot(self) -> None:
        policy = ReplayBudgetAdmission(policy="static", max_slots=1, reserved_slots=5)
        kwargs = dict(replay_backlog_s=0.0, estimated_restore_s=0.0, estimated_decode_s=0.0)
        self.assertEqual(policy.admit(active_sessions=0, **kwargs)[0], True)
        self.assertEqual(
            policy.admit(active_sessions=1, **kwargs), (False, "static_reservation_full")
        )

    def test_budgeted_policy_projection(self) -> None:
        policy = ReplayBudgetAdmission(policy="budgeted", gap_budget_s=2.0, max_slots=2)
        # Projected: (0 + 0) * 1.25 + 1.0 + 0.15 = 1.15 <= 2.0
        self.assertEqual(
            policy.admit(
                active_sessions=0,
                replay_backlog_s=0.0,
                estimated_restore_s=0.0,
                estimated_decode_s=1.0,
            ),
            (True, "admitted_budgeted"),
        )
        # Projected: (1.0 + 0) * 1.25 + 1.0 + 0.15 = 2.4 > 2.0
        self.assertEqual(
            policy.admit(
                active_sessions=0,
                replay_backlog_s=1.0,
                estimated_restore_s=0.0,
                estimated_decode_s=1.0,
            ),
            (False, "replay_budget_exceeded"),
        )

    def test_budgeted_policy_capacity_checked_first(self) -> None:
        policy = ReplayBudgetAdmission(policy="budgeted", max_slots=2)
        self.assertEqual(
            policy.admit(
                active_sessions=2,
                replay_backlog_s=0.0,
                estimated_restore_s=0.0,
                estimated_decode_s=0.0,
            ),
            (False, "capacity_full"),
        )

    def test_budgeted_boundary_is_inclusive(self) -> None:
        policy = ReplayBudgetAdmission(
            policy="budgeted", gap_budget_s=1.0, safety_margin_s=0.0, backlog_multiplier=1.0
        )
        self.assertEqual(
            policy.admit(
                active_sessions=0,
                replay_backlog_s=0.25,
                estimated_restore_s=0.25,
                estimated_decode_s=0.5,
            ),
            (True, "admitted_budgeted"),
        )

    def test_admission_rejects_invalid_inputs(self) -> None:
        policy = ReplayBudgetAdmission()
        bad_values = (float("nan"), float("inf"), -1.0)
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    policy.admit(
                        active_sessions=0,
                        replay_backlog_s=bad,
                        estimated_restore_s=0.0,
                        estimated_decode_s=0.0,
                    )
        with self.assertRaises(ValueError):
            policy.admit(
                active_sessions=-1,
                replay_backlog_s=0.0,
                estimated_restore_s=0.0,
                estimated_decode_s=0.0,
            )

    def test_constructor_validation(self) -> None:
        with self.assertRaises(ValueError):
            ReplayBudgetAdmission(policy="greedy")
        with self.assertRaises(ValueError):
            ReplayBudgetAdmission(gap_budget_s=0)
        with self.assertRaises(ValueError):
            ReplayBudgetAdmission(max_slots=0)
        with self.assertRaises(ValueError):
            ReplayBudgetAdmission(reserved_slots=-1)
        with self.assertRaises(ValueError):
            ReplayBudgetAdmission(safety_margin_s=float("nan"))

    def test_policies_compared_on_same_load(self) -> None:
        kwargs = dict(
            active_sessions=1,
            replay_backlog_s=3.0,
            estimated_restore_s=0.5,
            estimated_decode_s=0.1,
        )
        shared = ReplayBudgetAdmission(policy="shared", max_slots=2)
        budgeted = ReplayBudgetAdmission(policy="budgeted", max_slots=2)
        static = ReplayBudgetAdmission(policy="static", max_slots=2, reserved_slots=1)
        self.assertEqual(shared.admit(**kwargs), (True, "admitted_shared"))
        self.assertEqual(budgeted.admit(**kwargs), (False, "replay_budget_exceeded"))
        self.assertEqual(static.admit(**kwargs), (False, "static_reservation_full"))


class LeaseTests(unittest.TestCase):
    """Epoch-fenced slot lease semantics."""

    def test_racing_claims_have_single_winner(self) -> None:
        for _ in range(5):
            lease = SlotLease()
            epoch = lease.reserve(15)
            self.assertTrue(lease.borrow(epoch))
            barrier = threading.Barrier(8)
            results: list[bool] = []
            results_lock = threading.Lock()

            def contend() -> None:
                barrier.wait()
                won = lease.claim(epoch)
                with results_lock:
                    results.append(won)

            threads = [threading.Thread(target=contend) for _ in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(sum(results), 1)

    def test_claim_then_release_lifecycle(self) -> None:
        lease = SlotLease()
        epoch = lease.reserve(15)
        self.assertTrue(lease.borrow(epoch))
        self.assertTrue(lease.claim(epoch))
        with self.assertRaises(ValueError):
            lease.release(epoch)
        lease.yield_slot(epoch)
        self.assertFalse(lease.borrow(epoch))
        lease.release(epoch)
        snapshot = lease.snapshot()
        self.assertFalse(snapshot["claimed"])
        self.assertFalse(snapshot["running"])

    def test_expiry_blocks_borrow_and_claim(self) -> None:
        clock = FakeClock(10.0)
        lease = SlotLease(clock)
        epoch = lease.reserve(1)
        self.assertTrue(lease.borrow(epoch))
        clock.advance(2.0)
        self.assertFalse(lease.claim(epoch))
        self.assertFalse(lease.borrow(epoch))
        with self.assertRaises(ValueError):
            lease.reserve(10)
        lease.yield_slot(epoch)

    def test_expired_idle_lease_blocks_borrow(self) -> None:
        clock = FakeClock(0.0)
        lease = SlotLease(clock)
        epoch = lease.reserve(1)
        clock.advance(1.0)
        self.assertFalse(lease.borrow(epoch))
        self.assertFalse(lease.claim(epoch))

    def test_epoch_isolation(self) -> None:
        clock = FakeClock(10.0)
        lease = SlotLease(clock)
        old = lease.reserve(1)
        self.assertTrue(lease.borrow(old))
        clock.advance(2.0)
        lease.yield_slot(old)
        new = lease.reserve(10)
        self.assertNotEqual(new, old)
        self.assertFalse(lease.claim(old))
        self.assertFalse(lease.borrow(old))
        with self.assertRaises(ValueError):
            lease.yield_slot(old)
        with self.assertRaises(ValueError):
            lease.release(old)
        self.assertTrue(lease.claim(new))

    def test_reserve_refused_while_active_or_busy(self) -> None:
        clock = FakeClock(0.0)
        lease = SlotLease(clock)
        epoch = lease.reserve(5)
        with self.assertRaises(ValueError):
            lease.reserve(5)
        self.assertTrue(lease.borrow(epoch))
        clock.advance(10.0)
        with self.assertRaises(ValueError):
            lease.reserve(5)
        lease.yield_slot(epoch)

    def test_invalid_reserve_ttl(self) -> None:
        lease = SlotLease()
        for ttl in (0, -1, float("nan"), float("inf")):
            with self.subTest(ttl=ttl):
                with self.assertRaises(ValueError):
                    lease.reserve(ttl)

    def test_invalid_yield_and_release_rejected(self) -> None:
        lease = SlotLease()
        epoch = lease.reserve(10)
        with self.assertRaises(ValueError):
            lease.yield_slot(epoch)
        with self.assertRaises(ValueError):
            lease.release(epoch)
        self.assertTrue(lease.borrow(epoch))
        with self.assertRaises(ValueError):
            lease.release(epoch)
        lease.yield_slot(epoch)
        with self.assertRaises(ValueError):
            lease.yield_slot(epoch)

    def test_borrow_refused_while_claimed(self) -> None:
        lease = SlotLease()
        epoch = lease.reserve(10)
        self.assertTrue(lease.claim(epoch))
        self.assertFalse(lease.borrow(epoch))
        lease.release(epoch)

    def test_snapshot_reports_state(self) -> None:
        lease = SlotLease(FakeClock(0.0))
        self.assertEqual(lease.snapshot()["epoch"], 0)
        epoch = lease.reserve(3.0)
        snapshot = lease.snapshot()
        self.assertEqual(snapshot["epoch"], epoch)
        self.assertEqual(snapshot["until"], 3.0)
        self.assertFalse(snapshot["running"])


class QualificationTests(unittest.TestCase):
    """Rolling qualification: ack-driven renewal and silence revocation."""

    def test_check_insufficient_samples(self) -> None:
        self.assertEqual(check_qualification(49, [1] * 3, [0.1] * 3, [], 2.0), (False, None))

    def test_check_accepts_fast_catchup(self) -> None:
        lags = [4] * 20
        intervals = [0.01] * 20
        acks = [(0.1 * index, 15 + index) for index in range(1, 6)]
        ok, estimate = check_qualification(49, lags, intervals, acks, 2.0)
        self.assertTrue(ok)
        self.assertIsNotNone(estimate)
        self.assertLessEqual(estimate, 2.0)

    def test_check_rejects_high_lag(self) -> None:
        lags = [40] * 20
        intervals = [0.01] * 20
        acks = [(0.1 * index, 15 + index) for index in range(1, 6)]
        ok, _ = check_qualification(49, lags, intervals, acks, 2.0)
        self.assertFalse(ok)

    def test_check_rejects_nonmonotonic_acks(self) -> None:
        lags = [1] * 20
        intervals = [0.01] * 20
        with self.assertRaises(ValueError):
            check_qualification(49, lags, intervals, [(0.1, 20), (0.2, 20), (0.3, 21)], 2.0)
        with self.assertRaises(ValueError):
            check_qualification(49, lags, intervals, [(0.2, 20), (0.1, 21), (0.3, 22)], 2.0)

    def test_late_progress_then_qualification(self) -> None:
        # The follower does no work for two seconds, then catches up.
        row = dict(
            initial_lag=49,
            intervals=[0.03] * 150,
            mode="follow",
            ack_events=[(i * 0.03 + 0.001, 64 + i) for i in range(72, 149, 4)],
        )
        transitions = monitor_rolling_qualification(row)["transitions"]
        grant = next(q["t"] for q in transitions if q["state"] == "qualified")
        self.assertGreater(grant, 2)

    def test_silence_revokes_within_quarter_budget_plus_tick(self) -> None:
        budget, tick = 2.0, 0.05
        row = dict(
            initial_lag=49,
            intervals=[0.03] * 150,
            mode="follow",
            ack_events=[(i * 0.03 + 0.001, 64 + i) for i in range(72, 149, 4)],
        )
        grant = next(
            q["t"]
            for q in monitor_rolling_qualification(row, budget=budget, tick=tick)["transitions"]
            if q["state"] == "qualified"
        )
        muted = monitor_rolling_qualification(row, budget=budget, tick=tick, mute=grant)
        self.assertNotEqual(muted["state"], "qualified")
        loss = next(
            q["t"]
            for q in muted["transitions"]
            if q["t"] > grant and q["state"] != "qualified"
        )
        self.assertLessEqual(loss - grant, budget / 4 + tick + 1e-9)

    def test_connected_but_not_progressing_stays_unverified(self) -> None:
        row = dict(initial_lag=49, intervals=[0.01] * 200, mode="follow", ack_events=[])
        result = monitor_rolling_qualification(row)
        self.assertEqual(result["state"], "unverified")
        self.assertEqual(result["qualified_fraction"], 0.0)
        self.assertEqual(result["transitions"], [])

    def test_idle_mode_stays_recovery_only(self) -> None:
        row = dict(initial_lag=49, intervals=[0.01] * 50, mode="idle", ack_events=[])
        self.assertEqual(monitor_rolling_qualification(row)["state"], "recovery_only")

    def test_qualified_fraction_is_bounded(self) -> None:
        row = dict(
            initial_lag=49,
            intervals=[0.03] * 150,
            mode="follow",
            ack_events=[(i * 0.03 + 0.001, 64 + i) for i in range(72, 149, 4)],
        )
        fraction = monitor_rolling_qualification(row)["qualified_fraction"]
        self.assertGreaterEqual(fraction, 0.0)
        self.assertLessEqual(fraction, 1.0)

    def test_monitor_argument_validation(self) -> None:
        row = dict(initial_lag=49, intervals=[0.01] * 20, mode="follow", ack_events=[])
        with self.assertRaises(ValueError):
            monitor_rolling_qualification(row, budget=0)
        with self.assertRaises(ValueError):
            monitor_rolling_qualification(row, tick=0)

    def test_non_advancing_ack_rejected(self) -> None:
        row = dict(
            initial_lag=49,
            intervals=[0.03] * 40,
            mode="follow",
            ack_events=[(0.5, 70), (0.6, 70)],
        )
        with self.assertRaises(ValueError):
            monitor_rolling_qualification(row)


class KvWireTests(unittest.TestCase):
    """Chunked KV snapshot export, relay and restore."""

    class RecordingSink:
        """Records the largest and total bytes written."""

        def __init__(self) -> None:
            self.max_write = 0
            self.total = 0
            self.buffer = io.BytesIO()

        def sendall(self, data: object) -> None:
            size = len(memoryview(data))  # type: ignore[arg-type]
            self.max_write = max(self.max_write, size)
            self.total += size
            self.buffer.write(data)  # type: ignore[arg-type]

    @staticmethod
    def make_layers(count: int, size: int, seed: int) -> list[bytearray]:
        return [
            bytearray((index * 7 + layer * 13 + seed) % 256 for index in range(size))
            for layer in range(count)
        ]

    def test_kv_byte_size(self) -> None:
        layers = self.make_layers(3, 100, 1)
        self.assertEqual(kv_wire.kv_byte_size(layers, 40), 120)
        with self.assertRaises(ValueError):
            kv_wire.kv_byte_size(layers, 101)
        with self.assertRaises(ValueError):
            kv_wire.kv_byte_size(layers, -1)

    def test_export_chunks_are_bounded(self) -> None:
        layers = self.make_layers(3, 200_000, 5)
        sink = self.RecordingSink()
        envelope = kv_wire.export_kv_stream(
            sink, layers, 150_000, model_id="m", revision="r1", epoch=3
        )
        self.assertLessEqual(sink.max_write, kv_wire.CHUNK_BYTES)
        self.assertEqual(envelope.byte_length, 450_000)
        self.assertEqual(envelope.pos, 150_000)
        self.assertEqual(len(envelope.sha256), 64)
        self.assertEqual(kv_wire.CHUNK_BYTES, 64 * 1024)
        self.assertEqual(kv_wire.MAX_SNAPSHOT_BYTES, 64 * 1024 * 1024)

    def test_round_trip_through_relay(self) -> None:
        source = self.make_layers(3, 150_000, 9)
        sink = self.RecordingSink()
        envelope = kv_wire.export_kv_stream(
            sink, source, 100_000, model_id="model-x", revision="rev-7", epoch=4
        )
        wire = io.BytesIO(sink.buffer.getvalue())
        relayed = io.BytesIO()
        byte_length, digest = kv_wire.relay_kv_stream(wire, relayed, 100_000)
        self.assertEqual(byte_length, 300_000)
        self.assertEqual(digest.hex(), envelope.sha256)
        self.assertEqual(relayed.getvalue(), sink.buffer.getvalue())

        destination = [bytearray(150_000) for _ in range(3)]
        restored = kv_wire.restore_kv_stream(
            io.BytesIO(relayed.getvalue()),
            destination,
            expected_model_id="model-x",
            expected_revision="rev-7",
            min_epoch=4,
        )
        self.assertEqual(restored.epoch, 4)
        self.assertEqual(restored.model_id, "model-x")
        self.assertEqual(restored.sha256, envelope.sha256)
        for src_layer, dst_layer in zip(source, destination):
            self.assertEqual(bytes(dst_layer[:100_000]), bytes(src_layer[:100_000]))
            self.assertEqual(bytes(dst_layer[100_000:]), bytes(150_000 - 100_000))

    def test_export_to_bytesio_via_write_fallback(self) -> None:
        layers = self.make_layers(2, 32, 2)
        buffer = io.BytesIO()
        kv_wire.export_kv_stream(buffer, layers, 16)
        destination = [bytearray(16), bytearray(16)]
        kv_wire.restore_kv_stream(io.BytesIO(buffer.getvalue()), destination)
        self.assertEqual(bytes(destination[0]), bytes(layers[0][:16]))
        self.assertEqual(bytes(destination[1]), bytes(layers[1][:16]))

    def test_memoryview_layers_are_accepted(self) -> None:
        backing = bytearray(range(64))
        views = [memoryview(backing)[:32], memoryview(backing)[32:]]
        buffer = io.BytesIO()
        kv_wire.export_kv_stream(buffer, views, 16)
        destination = [bytearray(16), bytearray(16)]
        kv_wire.restore_kv_stream(io.BytesIO(buffer.getvalue()), destination)
        self.assertEqual(bytes(destination[0]), bytes(range(16)))
        self.assertEqual(bytes(destination[1]), bytes(range(32, 48)))

    def test_truncated_stream_raises_eof(self) -> None:
        layers = self.make_layers(2, 1000, 3)
        buffer = io.BytesIO()
        kv_wire.export_kv_stream(buffer, layers, 500, model_id="m", revision="r")
        raw = buffer.getvalue()
        destination = [bytearray(500), bytearray(500)]
        for cut in (len(raw) - 1, len(raw) // 2, 5):
            with self.subTest(cut=cut):
                with self.assertRaises(EOFError):
                    kv_wire.restore_kv_stream(io.BytesIO(raw[:cut]), destination)
        with self.assertRaises(EOFError):
            kv_wire.relay_kv_stream(io.BytesIO(raw[:-1]), io.BytesIO(), 500)

    def test_flipped_digest_byte_rejected(self) -> None:
        layers = self.make_layers(2, 512, 4)
        buffer = io.BytesIO()
        kv_wire.export_kv_stream(buffer, layers, 256, model_id="m", revision="r")
        raw = bytearray(buffer.getvalue())
        raw[-1] ^= 0x01
        destination = [bytearray(256), bytearray(256)]
        with self.assertRaises(ValueError):
            kv_wire.restore_kv_stream(io.BytesIO(bytes(raw)), destination)
        with self.assertRaises(ValueError):
            kv_wire.relay_kv_stream(io.BytesIO(bytes(raw)), io.BytesIO(), 256)

    def test_flipped_payload_byte_rejected(self) -> None:
        layers = self.make_layers(1, 512, 6)
        buffer = io.BytesIO()
        kv_wire.export_kv_stream(buffer, layers, 512)
        raw = bytearray(buffer.getvalue())
        raw[kv_wire._PREFIX.size + 20] ^= 0xFF  # noqa: SLF001
        with self.assertRaises(ValueError):
            kv_wire.restore_kv_stream(io.BytesIO(bytes(raw)), [bytearray(512)])

    def test_wrong_model_id_rejected(self) -> None:
        buffer = io.BytesIO()
        kv_wire.export_kv_stream(buffer, self.make_layers(1, 64, 0), 64, model_id="a", revision="r")
        with self.assertRaises(ValueError):
            kv_wire.restore_kv_stream(
                io.BytesIO(buffer.getvalue()), [bytearray(64)], expected_model_id="b"
            )

    def test_wrong_revision_rejected(self) -> None:
        buffer = io.BytesIO()
        kv_wire.export_kv_stream(buffer, self.make_layers(1, 64, 0), 64, model_id="a", revision="r1")
        with self.assertRaises(ValueError):
            kv_wire.restore_kv_stream(
                io.BytesIO(buffer.getvalue()), [bytearray(64)], expected_revision="r2"
            )

    def test_stale_epoch_rejected(self) -> None:
        buffer = io.BytesIO()
        kv_wire.export_kv_stream(buffer, self.make_layers(1, 64, 0), 64, epoch=2)
        with self.assertRaises(ValueError):
            kv_wire.restore_kv_stream(io.BytesIO(buffer.getvalue()), [bytearray(64)], min_epoch=3)
        kv_wire.restore_kv_stream(io.BytesIO(buffer.getvalue()), [bytearray(64)], min_epoch=2)

    def test_layout_mismatch_rejected(self) -> None:
        buffer = io.BytesIO()
        kv_wire.export_kv_stream(buffer, self.make_layers(2, 64, 0), 32)
        with self.assertRaises(ValueError):
            kv_wire.restore_kv_stream(io.BytesIO(buffer.getvalue()), [bytearray(64)])
        with self.assertRaises(ValueError):
            kv_wire.restore_kv_stream(
                io.BytesIO(buffer.getvalue()), [bytearray(16), bytearray(16)]
            )

    def test_relay_rejects_unexpected_pos(self) -> None:
        buffer = io.BytesIO()
        kv_wire.export_kv_stream(buffer, self.make_layers(1, 64, 0), 32)
        with self.assertRaises(ValueError):
            kv_wire.relay_kv_stream(io.BytesIO(buffer.getvalue()), io.BytesIO(), 16)

    def test_bad_header_rejected(self) -> None:
        with self.assertRaises(ValueError):
            kv_wire.restore_kv_stream(io.BytesIO(b"XXXX\x01\x00\x00\x00\x02{}"), [bytearray(4)])
        with self.assertRaises(ValueError):
            kv_wire.relay_kv_stream(io.BytesIO(b"\x00" * 16), io.BytesIO(), 0)

    def test_readonly_destination_rejected(self) -> None:
        buffer = io.BytesIO()
        kv_wire.export_kv_stream(buffer, self.make_layers(1, 16, 0), 16)
        with self.assertRaises(ValueError):
            kv_wire.restore_kv_stream(io.BytesIO(buffer.getvalue()), [b"\x00" * 16])

    def test_non_contiguous_layer_rejected(self) -> None:
        strided = memoryview(bytearray(64))[::2]
        with self.assertRaises(ValueError):
            kv_wire.kv_byte_size([strided], 8)


class IdempotentSinkTests(unittest.TestCase):
    """SQLite-backed exactly-once effect execution."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "effects.sqlite"
        self.sink = IdempotentToolSink(self.db_path)

    def tearDown(self) -> None:
        self.sink.close()
        self._tmp.cleanup()

    def test_wal_mode_enabled(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(mode.lower(), "wal")

    def test_repeated_delivery_runs_executor_once(self) -> None:
        calls: list[tuple[str, dict]] = []

        def executor(tool: str, args: dict) -> dict:
            calls.append((tool, args))
            return {"value": args["x"] * 2}

        kwargs = dict(
            session_id="s1",
            call_id="c1",
            tool_name="double",
            args={"x": 21},
            epoch=1,
            executor=executor,
        )
        first, fresh = self.sink.execute_once(**kwargs)
        self.assertEqual(first, {"value": 42})
        self.assertTrue(fresh)
        for _ in range(3):
            replay, fresh_again = self.sink.execute_once(**kwargs)
            self.assertEqual(replay, {"value": 42})
            self.assertFalse(fresh_again)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.sink.effect_count(), 1)

    def test_stored_result_wins_over_new_executor_output(self) -> None:
        self.sink.execute_once(
            session_id="s", call_id="c", tool_name="t", args={}, epoch=1,
            executor=lambda tool, args: {"n": 1},
        )
        replay, fresh = self.sink.execute_once(
            session_id="s", call_id="c", tool_name="t", args={}, epoch=1,
            executor=lambda tool, args: {"n": 2},
        )
        self.assertEqual(replay, {"n": 1})
        self.assertFalse(fresh)

    def test_concurrent_threads_execute_once(self) -> None:
        counter = {"runs": 0}
        counter_lock = threading.Lock()

        def executor(tool: str, args: dict) -> dict:
            with counter_lock:
                counter["runs"] += 1
            return {"ok": True}

        def deliver(_: int) -> tuple[dict, bool]:
            return self.sink.execute_once(
                session_id="s", call_id="same", tool_name="t", args={"a": 1},
                epoch=1, executor=executor,
            )

        with ThreadPoolExecutor(8) as pool:
            outcomes = list(pool.map(deliver, range(16)))
        self.assertEqual(counter["runs"], 1)
        self.assertEqual(sum(1 for _, fresh in outcomes if fresh), 1)
        self.assertTrue(all(result == {"ok": True} for result, _ in outcomes))

    def test_many_calls_in_parallel(self) -> None:
        counter = {"runs": 0}
        counter_lock = threading.Lock()

        def executor(tool: str, args: dict) -> dict:
            with counter_lock:
                counter["runs"] += 1
            return {"id": args["i"]}

        def deliver(index: int) -> None:
            self.sink.execute_once(
                session_id="s", call_id=f"call-{index % 20}", tool_name="t",
                args={"i": index % 20}, epoch=1, executor=executor,
            )

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(deliver, range(160)))
        self.assertEqual(counter["runs"], 20)
        self.assertEqual(self.sink.effect_count("s"), 20)

    def test_failed_executor_commits_nothing_and_retries(self) -> None:
        def failing(tool: str, args: dict) -> dict:
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            self.sink.execute_once(
                session_id="s", call_id="c", tool_name="t", args={}, epoch=1,
                executor=failing,
            )
        self.assertEqual(self.sink.effect_count(), 0)
        result, fresh = self.sink.execute_once(
            session_id="s", call_id="c", tool_name="t", args={}, epoch=1,
            executor=lambda tool, args: {"ok": 1},
        )
        self.assertEqual(result, {"ok": 1})
        self.assertTrue(fresh)

    def test_non_dict_result_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.sink.execute_once(
                session_id="s", call_id="c", tool_name="t", args={}, epoch=1,
                executor=lambda tool, args: ["not", "a", "dict"],  # type: ignore[arg-type,return-value]
            )
        self.assertEqual(self.sink.effect_count(), 0)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            self.sink.execute_once(
                session_id="", call_id="c", tool_name="t", args={}, epoch=1,
                executor=lambda tool, args: {},
            )
        with self.assertRaises(TypeError):
            self.sink.execute_once(
                session_id="s", call_id="c", tool_name="t", args=[], epoch=1,  # type: ignore[arg-type]
                executor=lambda tool, args: {},
            )
        with self.assertRaises(ValueError):
            self.sink.execute_once(
                session_id="s", call_id="c", tool_name="t", args={}, epoch=-1,
                executor=lambda tool, args: {},
            )

    def test_effect_listing_and_filter(self) -> None:
        for session in ("a", "b"):
            for call in ("1", "2"):
                self.sink.execute_once(
                    session_id=session, call_id=call, tool_name="echo",
                    args={"call": call}, epoch=7,
                    executor=lambda tool, args: {"echo": args["call"]},
                )
        self.assertEqual(self.sink.effect_count(), 4)
        self.assertEqual(self.sink.effect_count("a"), 2)
        self.assertEqual(self.sink.effect_count("missing"), 0)
        rows = self.sink.list_effects("b")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["args"], {"call": "1"})
        self.assertEqual(rows[0]["result"], {"echo": "1"})
        self.assertEqual(rows[0]["epoch"], 7)
        self.assertEqual(len(self.sink.list_effects()), 4)

    def test_persistence_across_instances(self) -> None:
        self.sink.execute_once(
            session_id="s", call_id="c", tool_name="t", args={}, epoch=1,
            executor=lambda tool, args: {"v": 9},
        )
        self.sink.close()
        reopened = IdempotentToolSink(self.db_path)
        try:
            def must_not_run(tool: str, args: dict) -> dict:
                raise AssertionError("executor re-ran after restart")

            result, fresh = reopened.execute_once(
                session_id="s", call_id="c", tool_name="t", args={}, epoch=1,
                executor=must_not_run,
            )
            self.assertEqual(result, {"v": 9})
            self.assertFalse(fresh)
        finally:
            reopened.close()
        self.sink = IdempotentToolSink(self.db_path)

    def test_closed_sink_rejects_use(self) -> None:
        self.sink.close()
        self.sink.close()
        with self.assertRaises(RuntimeError):
            self.sink.effect_count()

    def test_cross_process_exactly_once(self) -> None:
        script = (
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from swarm_inference.sink import IdempotentToolSink\n"
            "sink = IdempotentToolSink(sys.argv[2])\n"
            "result, fresh = sink.execute_once(\n"
            "    session_id='shared', call_id='call-x', tool_name='t', args={'k': 1},\n"
            "    epoch=1, executor=lambda tool, args: {'pid_free': True})\n"
            "print('fresh' if fresh else 'replayed')\n"
            "sink.close()\n"
        )
        self.sink.close()
        processes = [
            subprocess.Popen(
                [sys.executable, "-c", script, str(ROOT), str(self.db_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(4)
        ]
        outputs = []
        for process in processes:
            stdout, stderr = process.communicate(timeout=120)
            self.assertEqual(process.returncode, 0, stderr)
            outputs.append(stdout.strip())
        self.assertEqual(sorted(outputs), ["fresh", "replayed", "replayed", "replayed"])
        self.sink = IdempotentToolSink(self.db_path)
        self.assertEqual(self.sink.effect_count("shared"), 1)


if __name__ == "__main__":
    unittest.main()
