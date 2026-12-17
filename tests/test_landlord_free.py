"""Landlord-free multi-process failover with real subprocesses and SIGKILL.

Every voter, provider and gateway in these tests is an independent OS process
started with ``subprocess.Popen`` and killed with ``os.kill(pid, SIGKILL)``.
Voters listen on Unix-domain sockets so a restarted voter can reuse its path.
"""

from __future__ import annotations

import json
import os
import secrets
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_inference.auth import ROLE_CLIENT, ROLE_GATEWAY, NetworkAuthority  # noqa: E402
from swarm_inference.client import InferenceClient  # noqa: E402
from swarm_inference.journal import (  # noqa: E402
    JournalCorruptError,
    QuorumUnavailableError,
    ReplicatedEpochJournal,
    StaleEpochError,
)
from swarm_inference.provider import DeterministicMockEngine  # noqa: E402
from swarm_inference.sink import IdempotentToolSink  # noqa: E402
from swarm_inference.transport import TransportError, request_json  # noqa: E402

MODEL = "inkling-mini"
REVISION = "rev-test"
PROMPT = "hello landlord-free swarm"
TOOL_AT = 6


def _spawn(module: str, args: list[str], timeout: float = 20.0) -> tuple[subprocess.Popen, dict[str, Any]]:
    """Start ``python -m module args`` and wait for its JSON ready line."""
    proc = subprocess.Popen(
        [sys.executable, "-m", module, *args],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    if not ready:
        _sigkill(proc)
        raise RuntimeError(f"{module} did not become ready")
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"{module} exited before ready")
    return proc, json.loads(line)


def _sigkill(proc: subprocess.Popen) -> None:
    """SIGKILL a child process and reap it."""
    if proc.poll() is None:
        os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)
    if proc.stdout is not None:
        proc.stdout.close()


def _stop(proc: subprocess.Popen) -> None:
    """Terminate a child process, escalating to SIGKILL."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _sigkill(proc)
    if proc.stdout is not None and not proc.stdout.closed:
        proc.stdout.close()


class Cluster:
    """A set of real voter, provider and gateway subprocesses on one network."""

    def __init__(
        self,
        tmp: Path,
        *,
        voters: int = 3,
        providers: int = 2,
        gateways: int = 2,
        step_delay_s: float = 0.05,
    ) -> None:
        self.tmp = tmp
        self.secret_hex = secrets.token_hex(32)
        self.network = "net-landlord"
        self.auth = NetworkAuthority(self.network, bytes.fromhex(self.secret_hex))
        self.step_delay_s = step_delay_s
        self.sink_db = str(tmp / "sink.sqlite")
        self.revocation_file = str(tmp / "revocations.jsonl")
        self.voter_procs: dict[int, subprocess.Popen] = {}
        self.voter_eps: list[str] = []
        self.provider_procs: dict[str, subprocess.Popen] = {}
        self.provider_eps: dict[str, str] = {}
        self.gateway_procs: dict[str, subprocess.Popen] = {}
        self.gateway_eps: dict[str, str] = {}
        for i in range(voters):
            self.voter_eps.append(f"unix://{tmp / f'voter{i}.sock'}")
            self._start_voter(i)
        for i in range(providers):
            name = f"worker{i + 1}"
            proc, info = _spawn("swarm_inference.provider", [
                "--endpoint", "http://127.0.0.1:0",
                "--provider-id", name,
                "--mode", "private",
                "--model", f"{MODEL}={REVISION}",
                "--network-id", self.network,
                "--secret-hex", self.secret_hex,
                "--step-delay-s", str(step_delay_s),
            ])
            self.provider_procs[name] = proc
            self.provider_eps[name] = info["endpoint"]
        for i in range(gateways):
            name = f"gateway{i + 1}"
            self._start_gateway(name)

    def _start_voter(self, i: int) -> None:
        proc, _ = _spawn("swarm_inference.journal", [
            "--db", str(self.tmp / f"voter{i}.db"),
            "--endpoint", self.voter_eps[i],
            "--voter-id", f"voter{i + 1}",
            "--network-id", self.network,
            "--secret-hex", self.secret_hex,
        ])
        self.voter_procs[i] = proc

    def _start_gateway(self, name: str) -> None:
        args = [
            "--endpoint", "http://127.0.0.1:0",
            "--gateway-id", name,
            "--network-id", self.network,
            "--secret-hex", self.secret_hex,
            "--sink-db", self.sink_db,
            "--revocation-file", self.revocation_file,
        ]
        for ep in self.voter_eps:
            args += ["--voter", ep]
        for ep in self.provider_eps.values():
            args += ["--provider", ep]
        proc, info = _spawn("swarm_inference.gateway", args)
        self.gateway_procs[name] = proc
        self.gateway_eps[name] = info["endpoint"]

    def kill_voter(self, i: int) -> None:
        _sigkill(self.voter_procs[i])

    def restart_voter(self, i: int) -> None:
        self._start_voter(i)

    def kill_worker(self, name: str) -> None:
        _sigkill(self.provider_procs[name])

    def kill_gateway(self, name: str) -> None:
        _sigkill(self.gateway_procs[name])

    def client_token(self, models: list[str] | None = None) -> str:
        return self.auth.issue_token(
            subject="tester", role=ROLE_CLIENT, allowed_models=models or [MODEL]
        )

    def journal(self) -> ReplicatedEpochJournal:
        token = self.auth.issue_token(subject="tester-journal", role=ROLE_GATEWAY)
        return ReplicatedEpochJournal(self.voter_eps, token=token, timeout=2.0)

    def provider_steps(self, name: str) -> int:
        _, health = request_json(self.provider_eps[name], "GET", "/health")
        return int(health["total_steps_executed"])

    def sink(self) -> IdempotentToolSink:
        return IdempotentToolSink(self.sink_db)

    def close(self) -> None:
        for proc in list(self.gateway_procs.values()) + list(self.provider_procs.values()) + list(self.voter_procs.values()):
            _stop(proc)


def _reference(prompt: str = PROMPT, max_tokens: int = 20, tool_at: int | None = None) -> list[str]:
    engine = DeterministicMockEngine({MODEL: REVISION})
    return [engine.token(MODEL, prompt, p, tool_at_pos=tool_at).token_text for p in range(max_tokens)]


class LandlordFreeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="landlord-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._cluster_close()
        self._tmp.cleanup()

    def _cluster_close(self) -> None:
        cluster = getattr(self, "cluster", None)
        if cluster is not None:
            cluster.close()
            self.cluster = None

    def test_full_failover_acceptance(self) -> None:
        """Client closes at token 8; worker, gateway and voter are SIGKILLed; fresh client resumes on gateway 2."""
        self.cluster = Cluster(self.tmp, voters=3, providers=2, gateways=2)
        cluster = self.cluster
        cursor = self.tmp / "cursor.json"
        token = cluster.client_token()

        c1 = InferenceClient(cluster.gateway_eps["gateway1"], token=token, cursor_store_path=cursor)
        r1 = c1.start_session(
            MODEL, PROMPT, max_tokens=20, disconnect_policy="continue",
            tool_at_pos=TOOL_AT, stop_after_tokens=8,
        )
        self.assertTrue(r1.closed_early)
        self.assertEqual(len(r1.tokens), 8)
        del c1
        time.sleep(0.3)

        cluster.kill_worker("worker1")
        cluster.kill_gateway("gateway1")
        cluster.kill_voter(0)

        c2 = InferenceClient(cluster.gateway_eps["gateway2"], token=token, cursor_store_path=cursor)
        r2 = c2.resume_session(r1.session_id, endpoint=cluster.gateway_eps["gateway2"])

        self.assertEqual(r2.reason, "completed")
        self.assertEqual(len(r2.tokens), 20)
        self.assertTrue(r2.verify_contiguous())
        self.assertEqual(r2.text(), _reference(max_tokens=20, tool_at=TOOL_AT))
        self.assertEqual(r2.replaced_acked, 0)
        self.assertEqual(r2.duplicates_seen, 0)
        self.assertGreaterEqual(r2.epoch or 0, 2)
        self.assertIsNotNone(r2.resume_time_ms)
        sink = cluster.sink()
        try:
            self.assertEqual(sink.effect_count(r1.session_id), 1)
        finally:
            sink.close()

    def test_stale_owner_is_fenced(self) -> None:
        """After gateway B fences the session, gateway A's old-epoch commit is rejected."""
        self.cluster = Cluster(self.tmp, voters=3, providers=1, gateways=1)
        journal = self.cluster.journal()
        sid = "stale-owner-session"
        journal.create_session(
            sid, "gwA", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        for pos in range(3):
            journal.commit_token(sid, 1, pos, 100 + pos, f"w{pos}")
        _, new_epoch, tokens, _ = journal.acquire_or_fence(sid, "gwB")
        self.assertEqual(new_epoch, 2)
        self.assertEqual(len(tokens), 3)
        with self.assertRaises(StaleEpochError):
            journal.commit_token(sid, 1, 3, 999, "stale")
        self.assertEqual(journal.commit_token(sid, 2, 3, 103, "fresh"), 3)

    def test_quorum_loss_refuses_then_restores(self) -> None:
        """Killing 2 of 3 voters yields quorum_unavailable; restarting one restores service."""
        self.cluster = Cluster(self.tmp, voters=3, providers=1, gateways=1)
        cluster = self.cluster
        token = cluster.client_token()
        gw = cluster.gateway_eps["gateway1"]

        cluster.kill_voter(0)
        cluster.kill_voter(1)
        client = InferenceClient(gw, token=token)
        with self.assertRaises(TransportError) as ctx:
            client.start_session(MODEL, PROMPT, max_tokens=4)
        self.assertEqual(ctx.exception.status, 503)
        self.assertEqual(ctx.exception.payload.get("error"), "quorum_unavailable")

        cluster.restart_voter(0)
        result = InferenceClient(gw, token=token).start_session(MODEL, PROMPT, max_tokens=4)
        self.assertEqual(result.reason, "completed")
        self.assertEqual(len(result.tokens), 4)

    def test_cancel_stops_worker_compute(self) -> None:
        """disconnect_policy=cancel leaves zero orphaned steps after the client closes."""
        self.cluster = Cluster(self.tmp, voters=3, providers=1, gateways=1)
        cluster = self.cluster
        token = cluster.client_token()
        client = InferenceClient(cluster.gateway_eps["gateway1"], token=token)
        r = client.start_session(
            MODEL, PROMPT, max_tokens=50, disconnect_policy="cancel", stop_after_tokens=3
        )
        self.assertTrue(r.closed_early)
        time.sleep(0.6)
        steps_before = cluster.provider_steps("worker1")
        time.sleep(1.0)
        steps_after = cluster.provider_steps("worker1")
        self.assertEqual(steps_before, steps_after, "cancel must stop worker compute")
        with self.assertRaises(TransportError) as ctx:
            InferenceClient(cluster.gateway_eps["gateway1"], token=token).resume_session(
                r.session_id, endpoint=cluster.gateway_eps["gateway1"]
            )
        self.assertEqual(ctx.exception.status, 409)
        self.assertEqual(ctx.exception.payload.get("error"), "session_cancelled")

    def test_pause_freezes_then_resumes(self) -> None:
        """disconnect_policy=pause freezes compute; explicit resume completes the transcript."""
        self.cluster = Cluster(self.tmp, voters=3, providers=1, gateways=1)
        cluster = self.cluster
        token = cluster.client_token()
        gw = cluster.gateway_eps["gateway1"]
        cursor = self.tmp / "pause-cursor.json"
        client = InferenceClient(gw, token=token, cursor_store_path=cursor)
        r = client.start_session(
            MODEL, PROMPT, max_tokens=12, disconnect_policy="pause", stop_after_tokens=3
        )
        self.assertTrue(r.closed_early)
        time.sleep(0.6)
        steps_before = cluster.provider_steps("worker1")
        time.sleep(0.8)
        self.assertEqual(steps_before, cluster.provider_steps("worker1"), "pause must freeze compute")

        resumed = InferenceClient(gw, token=token, cursor_store_path=cursor).resume_session(
            r.session_id, endpoint=gw
        )
        self.assertEqual(resumed.reason, "completed")
        self.assertEqual(len(resumed.tokens), 12)
        self.assertTrue(resumed.verify_contiguous())
        self.assertEqual(resumed.text(), _reference(max_tokens=12, tool_at=None))

    def test_lagging_voter_does_not_wedge_new_owner(self) -> None:
        """A voter that missed a fence and returns at an older epoch must not wedge the new owner."""
        self.cluster = Cluster(self.tmp, voters=3, providers=0, gateways=0)
        gw_token = self.cluster.auth.issue_token(subject="gw", role=ROLE_GATEWAY)
        journal = ReplicatedEpochJournal(self.cluster.voter_eps, token=gw_token)

        sid = "lagging-voter-session"
        journal.create_session(
            sid, "gwA", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        self.assertEqual(journal.commit_token(sid, 1, 0, 10, "a"), 3)

        # V0 misses the fence to epoch 2, then comes back still at epoch 1.
        self.cluster.kill_voter(0)
        _, new_epoch, tokens, _ = journal.acquire_or_fence(sid, "gwB")
        self.assertEqual(new_epoch, 2)
        self.assertEqual([t["token_text"] for t in tokens], ["a"])

        self.cluster.restart_voter(0)
        # V0 returns 409 lagging_epoch (current_epoch=1 < 2); quorum V1+V2 must still succeed.
        self.assertEqual(journal.commit_token(sid, 2, 1, 11, "b"), 2)
        self.assertEqual(journal.set_status(sid, 2, "running"), 2)
        # A genuine stale epoch-1 writer is still fenced by V1+V2.
        with self.assertRaises(StaleEpochError) as ctx:
            journal.commit_token(sid, 1, 2, 99, "stale")
        self.assertEqual(ctx.exception.current_epoch, 2)

        # Next fence catches V0 up to epoch 3 and repairs its missing token.
        _, ep3, tokens3, _ = journal.acquire_or_fence(sid, "gwC")
        self.assertEqual(ep3, 3)
        self.assertEqual([t["token_text"] for t in tokens3], ["a", "b"])
        self.assertEqual(journal.commit_token(sid, 3, 2, 12, "c"), 3)

    def test_unacked_minority_suffix_truncated_on_reconcile(self) -> None:
        """An unacknowledged lower-epoch minority suffix on one voter is truncated cleanly."""
        self.cluster = Cluster(self.tmp, voters=3, providers=0, gateways=0)
        gw_token = self.cluster.auth.issue_token(subject="gw", role=ROLE_GATEWAY)
        journal = ReplicatedEpochJournal(self.cluster.voter_eps, token=gw_token)

        sid = "minority-suffix-session"
        journal.create_session(
            sid, "gwA", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        self.assertEqual(journal.commit_token(sid, 1, 0, 10, "a"), 3)

        # Simulate crashed epoch-1 owner leaving a longer unacked suffix (pos 1 and 2) on V0 only.
        for pos, tid, txt in [(1, 91, "X"), (2, 92, "Y")]:
            st, _ = request_json(
                self.cluster.voter_eps[0], "POST", "/sessions/commit",
                {"session_id": sid, "epoch": 1, "pos": pos, "token_id": tid, "token_text": txt},
                token=gw_token,
            )
            self.assertEqual(st, 200)

        # V0 crashes; gwB fences V1+V2 to epoch 2 and commits pos 1 = "b".
        self.cluster.kill_voter(0)
        _, ep2, tokens2, _ = journal.acquire_or_fence(sid, "gwB")
        self.assertEqual(ep2, 2)
        self.assertEqual([t["token_text"] for t in tokens2], ["a"])
        self.assertEqual(journal.commit_token(sid, 2, 1, 11, "b"), 2)

        # V0 returns carrying longer lower-epoch orphan [a, X, Y].
        self.cluster.restart_voter(0)
        state = journal.get_session(sid)
        self.assertEqual([t["token_text"] for t in state["tokens"]], ["a", "b"])

        # Fencing to epoch 3 reconciles by (last_epoch, len), truncates V0's [X, Y], and repairs V0.
        _, ep3, tokens3, _ = journal.acquire_or_fence(sid, "gwC")
        self.assertEqual(ep3, 3)
        self.assertEqual([t["token_text"] for t in tokens3], ["a", "b"])
        # All 3 voters (including repaired V0) now accept pos 2 cleanly.
        self.assertEqual(journal.commit_token(sid, 3, 2, 12, "c"), 3)
        st, v0_state = request_json(self.cluster.voter_eps[0], "GET", f"/sessions/{sid}", token=gw_token)
        self.assertEqual(st, 200)
        self.assertEqual([t["token_text"] for t in v0_state["tokens"]], ["a", "b", "c"])

    def test_same_epoch_conflict_raises_before_bumping_epochs(self) -> None:
        """Genuine same-epoch divergence still fails stop without advancing voter epochs."""
        self.cluster = Cluster(self.tmp, voters=3, providers=0, gateways=0)
        gw_token = self.cluster.auth.issue_token(subject="gw", role=ROLE_GATEWAY)
        journal = ReplicatedEpochJournal(self.cluster.voter_eps, token=gw_token)

        sid = "corrupt-same-epoch"
        journal.create_session(
            sid, "gwA", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/commit",
            {"session_id": sid, "epoch": 1, "pos": 0, "token_id": 1, "token_text": "A"},
            token=gw_token,
        )
        request_json(
            self.cluster.voter_eps[1], "POST", "/sessions/commit",
            {"session_id": sid, "epoch": 1, "pos": 0, "token_id": 2, "token_text": "B"},
            token=gw_token,
        )
        with self.assertRaises(JournalCorruptError):
            journal.acquire_or_fence(sid, "gwB")
        # Voter epochs must remain at 1 because corruption was detected before fencing.
        for ep in self.cluster.voter_eps:
            st, snap = request_json(ep, "GET", f"/sessions/{sid}", token=gw_token)
            self.assertEqual(st, 200)
            self.assertEqual(snap["session"]["epoch"], 1)

    def test_raft_figure_8_adopted_entry_cannot_be_overwritten(self) -> None:
        """Re-stamping adopted entries to next_epoch prevents Raft Figure 8 loss."""
        self.cluster = Cluster(self.tmp, voters=3, providers=0, gateways=0)
        gw_token = self.cluster.auth.issue_token(subject="gw", role=ROLE_GATEWAY)
        journal = ReplicatedEpochJournal(self.cluster.voter_eps, token=gw_token)

        # Case 1 (non-empty prefix [a]): g2 re-stamping [a] to epoch 2 already
        # supersedes g1's unacked epoch-1 X, so g3 and g4 agree on ["a"].
        sid = "raft-fig8-nonempty"
        journal.create_session(
            sid, "gw1", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        self.assertEqual(journal.commit_token(sid, 1, 0, 10, "a"), 3)
        st, _ = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/commit",
            {"session_id": sid, "epoch": 1, "pos": 1, "token_id": 88, "token_text": "X"},
            token=gw_token,
        )
        self.assertEqual(st, 200)

        self.cluster.kill_voter(0)
        _, ep2, toks2, _ = journal.acquire_or_fence(sid, "gw2")
        self.assertEqual(ep2, 2)
        self.assertEqual([t["token_text"] for t in toks2], ["a"])
        st, _ = request_json(
            self.cluster.voter_eps[1], "POST", "/sessions/commit",
            {"session_id": sid, "epoch": 2, "pos": 1, "token_id": 89, "token_text": "Y"},
            token=gw_token,
        )
        self.assertEqual(st, 200)

        self.cluster.restart_voter(0)
        self.cluster.kill_voter(1)
        _, ep3, toks3, _ = journal.acquire_or_fence(sid, "gw3")
        self.assertEqual(ep3, 3)
        self.assertEqual([t["token_text"] for t in toks3], ["a"])

        self.cluster.restart_voter(1)
        self.cluster.kill_voter(0)
        _, ep4, toks4, _ = journal.acquire_or_fence(sid, "gw4")
        self.assertEqual(ep4, 4)
        self.assertEqual([t["token_text"] for t in toks4], ["a"])

        # Case 2 (empty-prefix adoption, exact Raft Figure 8): g3 genuinely adopts
        # unacked epoch-1 "X" from V0 onto {V0, V2} and re-stamps BOTH to epoch 3,
        # so g4 fencing {V1, V2} MUST preserve "X" and truncate V1's epoch-2 "Y".
        self.cluster.restart_voter(0)
        sid2 = "raft-fig8-adopt"
        journal.create_session(
            sid2, "gw1", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        # Step 1: g1 writes pos 0 = "X" to V0 only (unacked).
        st, _ = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/commit",
            {"session_id": sid2, "epoch": 1, "pos": 0, "token_id": 88, "token_text": "X"},
            token=gw_token,
        )
        self.assertEqual(st, 200)
        # Step 2: g2 fences {V1, V2} -> epoch 2 (empty log), writes pos 0 = "Y" to V1 only.
        self.cluster.kill_voter(0)
        _, ep2b, toks2b, _ = journal.acquire_or_fence(sid2, "gw2")
        self.assertEqual(ep2b, 2)
        self.assertEqual(toks2b, [])
        st, _ = request_json(
            self.cluster.voter_eps[1], "POST", "/sessions/commit",
            {"session_id": sid2, "epoch": 2, "pos": 0, "token_id": 89, "token_text": "Y"},
            token=gw_token,
        )
        self.assertEqual(st, 200)
        # Step 3: g3 fences {V0, V2} -> epoch 3; adopts ["X"] and re-stamps V0+V2 to epoch 3.
        self.cluster.restart_voter(0)
        self.cluster.kill_voter(1)
        _, ep3b, toks3b, _ = journal.acquire_or_fence(sid2, "gw3")
        self.assertEqual(ep3b, 3)
        self.assertEqual([t["token_text"] for t in toks3b], ["X"])
        self.assertEqual([t["epoch"] for t in toks3b], [3])
        # Step 4: g4 fences {V1, V2} -> epoch 4; V2 rank (3,1) > V1 rank (2,1) -> keeps ["X"]!
        self.cluster.restart_voter(1)
        self.cluster.kill_voter(0)
        _, ep4b, toks4b, _ = journal.acquire_or_fence(sid2, "gw4")
        self.assertEqual(ep4b, 4)
        self.assertEqual([t["token_text"] for t in toks4b], ["X"])
        self.assertEqual([t["epoch"] for t in toks4b], [4])
        st, v1_snap = request_json(self.cluster.voter_eps[1], "GET", f"/sessions/{sid2}", token=gw_token)
        self.assertEqual(st, 200)
        self.assertEqual([t["token_text"] for t in v1_snap["tokens"]], ["X"])
        self.assertEqual([t["epoch"] for t in v1_snap["tokens"]], [4])

    def test_bug_d_unsynced_voter_cannot_append_and_overwrite_acked_entry(self) -> None:
        """Unsynced voters (from a losing fence race or lost sync) must reject commits."""
        self.cluster = Cluster(self.tmp, voters=3, providers=0, gateways=0)
        gw_token = self.cluster.auth.issue_token(subject="gw", role=ROLE_GATEWAY)
        journal = ReplicatedEpochJournal(self.cluster.voter_eps, token=gw_token)

        # Variant D1: same-epoch fence race (no message loss).
        sid1 = "bug-d1-fence-race"
        journal.create_session(
            sid1, "g1", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        self.assertEqual(journal.commit_token(sid1, 1, 0, 10, "a"), 3)
        # g1 writes unacked X to V0 only.
        st, _ = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/commit",
            {"session_id": sid1, "epoch": 1, "pos": 1, "token_id": 88, "token_text": "X"},
            token=gw_token,
        )
        self.assertEqual(st, 200)

        # Concurrent epoch-2 race: both g1_loser and g2 read max_epoch=1 and propose epoch=2.
        # g1_loser's fence lands on V0 only (V0 -> epoch 2, synced_epoch stays 1).
        st, _ = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/fence",
            {"session_id": sid1, "new_owner_id": "g1_loser", "proposed_epoch": 2},
            token=gw_token,
        )
        self.assertEqual(st, 200)
        # g2 wins the quorum fence on {V1, V2} at epoch 2 and syncs {V1, V2} to ["a"].
        for ep in self.cluster.voter_eps[1:]:
            st, _ = request_json(
                ep, "POST", "/sessions/fence",
                {"session_id": sid1, "new_owner_id": "g2", "proposed_epoch": 2},
                token=gw_token,
            )
            self.assertEqual(st, 200)
            st, _ = request_json(
                ep, "POST", "/sessions/sync",
                {
                    "session_id": sid1, "epoch": 2, "owner_id": "g2",
                    "tokens": [{"pos": 0, "token_id": 10, "token_text": "a"}],
                },
                token=gw_token,
            )
            self.assertEqual(st, 200)
        # Even an out-of-band sync from g2 to V0 must be rejected with owner_mismatch.
        st, mis = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/sync",
            {
                "session_id": sid1, "epoch": 2, "owner_id": "g2",
                "tokens": [{"pos": 0, "token_id": 10, "token_text": "a"}],
            },
            token=gw_token,
        )
        self.assertEqual(st, 409)
        self.assertEqual(mis.get("error"), "owner_mismatch")

        # g2 commits Y (pos 1) and Z (pos 2): V1+V2 ack, V0 refuses BOTH with 409 unsynced_epoch.
        self.assertEqual(journal.commit_token(sid1, 2, 1, 11, "Y"), 2)
        self.assertEqual(journal.commit_token(sid1, 2, 2, 12, "Z"), 2)
        st, v0_snap = request_json(self.cluster.voter_eps[0], "GET", f"/sessions/{sid1}", token=gw_token)
        self.assertEqual(st, 200)
        self.assertEqual([t["token_text"] for t in v0_snap["tokens"]], ["a", "X"])
        self.assertEqual(v0_snap["session"]["synced_epoch"], 1)

        # Next takeover touching all 3 voters MUST preserve acknowledged Y: ["a", "Y", "Z"].
        _, ep3, toks3, _ = journal.acquire_or_fence(sid1, "g3")
        self.assertEqual(ep3, 3)
        self.assertEqual([t["token_text"] for t in toks3], ["a", "Y", "Z"])

        # Variant D2: lost /sessions/sync to V0 after V0 was fenced by g2.
        sid2 = "bug-d2-lost-sync"
        journal.create_session(
            sid2, "g1", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        self.assertEqual(journal.commit_token(sid2, 1, 0, 10, "a"), 3)
        st, _ = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/commit",
            {"session_id": sid2, "epoch": 1, "pos": 1, "token_id": 88, "token_text": "X"},
            token=gw_token,
        )
        self.assertEqual(st, 200)

        # g2 fences all 3 voters to epoch 2, but /sessions/sync only reaches V1 and V2 (dropped to V0).
        for ep in self.cluster.voter_eps:
            st, _ = request_json(
                ep, "POST", "/sessions/fence",
                {"session_id": sid2, "new_owner_id": "g2", "proposed_epoch": 2},
                token=gw_token,
            )
            self.assertEqual(st, 200)
        for ep in self.cluster.voter_eps[1:]:
            st, _ = request_json(
                ep, "POST", "/sessions/sync",
                {
                    "session_id": sid2, "epoch": 2, "owner_id": "g2",
                    "tokens": [{"pos": 0, "token_id": 10, "token_text": "a"}],
                },
                token=gw_token,
            )
            self.assertEqual(st, 200)

        # g2 commits Y (pos 1) and Z (pos 2); unsynced V0 must reject Z, never forming [a, X, Z].
        self.assertEqual(journal.commit_token(sid2, 2, 1, 11, "Y"), 2)
        self.assertEqual(journal.commit_token(sid2, 2, 2, 12, "Z"), 2)
        st, v0_res = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/commit",
            {"session_id": sid2, "epoch": 2, "pos": 2, "token_id": 12, "token_text": "Z"},
            token=gw_token,
        )
        self.assertEqual(st, 409)
        self.assertEqual(v0_res.get("error"), "unsynced_epoch")

        _, ep3b, toks3b, _ = journal.acquire_or_fence(sid2, "g3")
        self.assertEqual(ep3b, 3)
        self.assertEqual([t["token_text"] for t in toks3b], ["a", "Y", "Z"])

    def test_bug_e_duplicate_sync_does_not_rollback_acked_tokens(self) -> None:
        """A duplicated or delayed /sessions/sync must not roll back post-sync commits."""
        self.cluster = Cluster(self.tmp, voters=3, providers=0, gateways=0)
        gw_token = self.cluster.auth.issue_token(subject="gw", role=ROLE_GATEWAY)
        journal = ReplicatedEpochJournal(self.cluster.voter_eps, token=gw_token)

        sid = "bug-e-duplicate-sync"
        journal.create_session(
            sid, "g1", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        self.assertEqual(journal.commit_token(sid, 1, 0, 10, "a"), 3)

        # Step 1: g2 takes over at epoch 2 and syncs all 3 voters to ["a"].
        _, ep2, toks2, _ = journal.acquire_or_fence(sid, "g2")
        self.assertEqual(ep2, 2)
        self.assertEqual([t["token_text"] for t in toks2], ["a"])

        # Step 2: V2 goes down; g2 commits Y (pos 1), acked by V0 and V1.
        self.cluster.kill_voter(2)
        self.assertEqual(journal.commit_token(sid, 2, 1, 11, "Y"), 2)

        # Step 3: A delayed/duplicated copy of g2's original epoch-2 sync reaches V0.
        # It must succeed idempotently WITHOUT wiping Y from V0.
        st, dup = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/sync",
            {
                "session_id": sid, "epoch": 2, "owner_id": "g2",
                "tokens": [{"pos": 0, "token_id": 10, "token_text": "a"}],
            },
            token=gw_token,
        )
        self.assertEqual(st, 200)
        self.assertTrue(dup.get("idempotent"))
        self.assertEqual(dup.get("count"), 2)

        # A conflicting same-epoch sync payload must be rejected with 409 already_synced.
        st_bad, bad = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/sync",
            {
                "session_id": sid, "epoch": 2, "owner_id": "g2",
                "tokens": [{"pos": 0, "token_id": 99, "token_text": "Z"}],
            },
            token=gw_token,
        )
        self.assertEqual(st_bad, 409)
        self.assertEqual(bad.get("error"), "already_synced")

        # Step 4: V1 goes down, V2 comes back; g3 fences {V0, V2} and MUST keep Y.
        self.cluster.kill_voter(1)
        self.cluster.restart_voter(2)
        _, ep3, toks3, _ = journal.acquire_or_fence(sid, "g3")
        self.assertEqual(ep3, 3)
        self.assertEqual([t["token_text"] for t in toks3], ["a", "Y"])

    def test_partial_create_bootstraps_third_voter_on_takeover(self) -> None:
        """A voter that missed 2-of-3 create_session is bootstrapped on takeover, restoring f=1."""
        self.cluster = Cluster(self.tmp, voters=3, providers=0, gateways=0)
        gw_token = self.cluster.auth.issue_token(subject="gw", role=ROLE_GATEWAY)
        journal = ReplicatedEpochJournal(self.cluster.voter_eps, token=gw_token)

        sid = "partial-create-bootstrap"
        self.cluster.kill_voter(0)
        journal.create_session(
            sid, "g1", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        self.assertEqual(journal.commit_token(sid, 1, 0, 10, "a"), 2)

        # V0 returns (initially 404); takeover bootstraps V0 and syncs all 3 voters.
        self.cluster.restart_voter(0)
        _, ep2, toks2, _ = journal.acquire_or_fence(sid, "g2")
        self.assertEqual(ep2, 2)
        self.assertEqual([t["token_text"] for t in toks2], ["a"])

        # Now kill V1: {V0, V2} MUST still form a working quorum!
        self.cluster.kill_voter(1)
        self.assertEqual(journal.commit_token(sid, 2, 1, 11, "b"), 2)
        _, ep3, toks3, _ = journal.acquire_or_fence(sid, "g3")
        self.assertEqual(ep3, 3)
        self.assertEqual([t["token_text"] for t in toks3], ["a", "b"])

    def test_cancelled_status_survives_lagging_voter_and_blocks_commit_and_resume(self) -> None:
        """Versioned status survives lagging V0 and cannot be resurrected by resume."""
        self.cluster = Cluster(self.tmp, voters=3, providers=1, gateways=1)
        gw_token = self.cluster.auth.issue_token(subject="gw", role=ROLE_GATEWAY)
        journal = ReplicatedEpochJournal(self.cluster.voter_eps, token=gw_token)

        sid = "cancelled-status-survives"
        journal.create_session(
            sid, "g1", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
            client_sub="alice",
        )
        self.assertEqual(journal.commit_token(sid, 1, 0, 10, "a"), 3)

        # V0 misses set_status("cancelled"); V1+V2 persist it with status_version=1.
        self.cluster.kill_voter(0)
        self.assertEqual(journal.set_status(sid, 1, "cancelled"), 2)

        # V0 returns (still status='running', status_version=0) and V2 dies.
        self.cluster.restart_voter(0)
        self.cluster.kill_voter(2)
        state = journal.get_session(sid)
        self.assertEqual(state["session"]["status"], "cancelled")

        # Takeover over {V0, V1} preserves 'cancelled' and syncs it onto V0.
        sess2, ep2, _, _ = journal.acquire_or_fence(sid, "g2")
        self.assertEqual(ep2, 2)
        self.assertEqual(sess2["status"], "cancelled")
        with self.assertRaises(StaleEpochError):
            journal.commit_token(sid, 2, 1, 11, "b")

        # Gateway /resume must reject the cancelled session with 409.
        alice_tok = self.cluster.auth.issue_token(subject="alice", role=ROLE_CLIENT, allowed_models=[MODEL])
        st, body = request_json(
            self.cluster.gateway_eps["gateway1"], "POST", f"/v1/sessions/{sid}/resume",
            {"last_acked_pos": -1}, token=alice_tok,
        )
        self.assertEqual(st, 409)
        self.assertEqual(body.get("error"), "session_cancelled")

    def test_truncate_removed_lower_entry_epoch_rejected_and_sync_requires_owner(self) -> None:
        """Removed /sessions/truncate returns 404; forged lower entry_epoch and ownerless sync are rejected."""
        self.cluster = Cluster(self.tmp, voters=3, providers=0, gateways=0)
        gw_token = self.cluster.auth.issue_token(subject="gw", role=ROLE_GATEWAY)
        journal = ReplicatedEpochJournal(self.cluster.voter_eps, token=gw_token)

        sid = "hardened-voter-surface"
        journal.create_session(
            sid, "g1", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        _, ep2, _, _ = journal.acquire_or_fence(sid, "g2")
        self.assertEqual(ep2, 2)

        # /sessions/truncate must be gone (404).
        st_tr, _ = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/truncate",
            {"session_id": sid, "epoch": 2, "keep_len": 0}, token=gw_token,
        )
        self.assertEqual(st_tr, 404)

        # /sessions/commit with entry_epoch < epoch must fail with 400.
        st_ce, _ = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/commit",
            {"session_id": sid, "epoch": 2, "entry_epoch": 1, "pos": 0, "token_id": 10, "token_text": "a"},
            token=gw_token,
        )
        self.assertEqual(st_ce, 400)

        # /sessions/sync without owner_id must fail with 400.
        st_sy, _ = request_json(
            self.cluster.voter_eps[0], "POST", "/sessions/sync",
            {"session_id": sid, "epoch": 2, "tokens": []}, token=gw_token,
        )
        self.assertEqual(st_sy, 400)

    def test_auth_before_session_lookup_client_isolation_and_early_failover_tool(self) -> None:
        """Unauthenticated /resume gets 401 (no oracle), cross-client resume gets 403, and early failover keeps tool_at_pos."""
        self.cluster = Cluster(self.tmp, voters=3, providers=2, gateways=2)
        cluster = self.cluster
        alice_tok = cluster.auth.issue_token(subject="alice", role=ROLE_CLIENT, allowed_models=[MODEL])
        bob_tok = cluster.auth.issue_token(subject="bob", role=ROLE_CLIENT, allowed_models=[MODEL])

        # Unauthenticated resume on nonexistent session must return 401 (not 404).
        st_noauth, _ = request_json(
            cluster.gateway_eps["gateway1"], "POST", "/v1/sessions/does-not-exist/resume",
            {"last_acked_pos": -1},
        )
        self.assertEqual(st_noauth, 401)

        # Start session with tool_at_pos=12, fail over early at token 4 (< 12).
        cursor = self.tmp / "early-tool-cursor.json"
        c1 = InferenceClient(cluster.gateway_eps["gateway1"], token=alice_tok, cursor_store_path=cursor)
        r1 = c1.start_session(
            MODEL, PROMPT, max_tokens=16, disconnect_policy="pause",
            tool_at_pos=12, stop_after_tokens=4,
        )
        self.assertEqual(len(r1.tokens), 4)

        # Unauthenticated resume on EXISTING session also returns 401.
        st_noauth2, _ = request_json(
            cluster.gateway_eps["gateway1"], "POST", f"/v1/sessions/{r1.session_id}/resume",
            {"last_acked_pos": -1},
        )
        self.assertEqual(st_noauth2, 401)

        # Bob (different client subject, same model scope) gets 403 session_not_owned.
        st_bob, bob_body = request_json(
            cluster.gateway_eps["gateway2"], "POST", f"/v1/sessions/{r1.session_id}/resume",
            {"last_acked_pos": -1}, token=bob_tok,
        )
        self.assertEqual(st_bob, 403)
        self.assertEqual(bob_body.get("error"), "session_not_owned")

        # Kill worker1, gateway1, voter0; Alice resumes on gateway2 and MUST execute tool at pos 12!
        cluster.kill_worker("worker1")
        cluster.kill_gateway("gateway1")
        cluster.kill_voter(0)
        c2 = InferenceClient(cluster.gateway_eps["gateway2"], token=alice_tok, cursor_store_path=cursor)
        r2 = c2.resume_session(r1.session_id, endpoint=cluster.gateway_eps["gateway2"])
        self.assertEqual(r2.reason, "completed")
        self.assertEqual(r2.text(), _reference(max_tokens=16, tool_at=12))
        sink = cluster.sink()
        try:
            self.assertEqual(sink.effect_count(r1.session_id), 1)
        finally:
            sink.close()

    def test_bug_f_wiped_empty_voter_cannot_join_fence_quorum_and_lose_acked_entry(self) -> None:
        """A 404 (wiped/replaced) voter must NEVER count toward the fence/reconcile quorum."""
        self.cluster = Cluster(self.tmp, voters=3, providers=0, gateways=0)
        gw_token = self.cluster.auth.issue_token(subject="gw", role=ROLE_GATEWAY)
        journal = ReplicatedEpochJournal(self.cluster.voter_eps, token=gw_token)

        sid = "bug-f-wiped-voter"
        journal.create_session(
            sid, "g1", network_id=self.cluster.network, model_id=MODEL,
            revision=REVISION, prompt=PROMPT, max_tokens=8, disconnect_policy="continue",
        )
        # Step 1: commit 'a' to all; V2 down; commit 'Y' acked by {V0, V1}.
        self.assertEqual(journal.commit_token(sid, 1, 0, 10, "a"), 3)
        self.cluster.kill_voter(2)
        self.assertEqual(journal.commit_token(sid, 1, 1, 11, "Y"), 2)

        # Step 2: V1 loses its disk (DB wiped, restarted empty -> 404). V0 down, V2 up.
        self.cluster.kill_voter(1)
        for suffix in ("", "-wal", "-shm"):
            p = self.tmp / f"voter1.db{suffix}"
            if p.exists():
                p.unlink()
        self.cluster.restart_voter(1)
        self.cluster.kill_voter(0)
        self.cluster.restart_voter(2)

        # Step 3: Takeover MUST refuse safely (only V2 holds the session; empty V1 cannot
        # form a fence quorum with V2 and lose acknowledged 'Y').
        with self.assertRaises(QuorumUnavailableError):
            journal.acquire_or_fence(sid, "g2")
        st_v1, _ = request_json(self.cluster.voter_eps[1], "GET", f"/sessions/{sid}", token=gw_token)
        self.assertEqual(st_v1, 404)

        # Step 4: Once V0 returns, existing majority {V0, V2} reconciles ['a', 'Y'] and
        # ONLY THEN re-syncs empty V1 to epoch 2 with ['a', 'Y'].
        self.cluster.restart_voter(0)
        _, ep2, toks2, _ = journal.acquire_or_fence(sid, "g2")
        self.assertEqual(ep2, 2)
        self.assertEqual([t["token_text"] for t in toks2], ["a", "Y"])
        st_v1_after, v1_snap = request_json(
            self.cluster.voter_eps[1], "GET", f"/sessions/{sid}", token=gw_token
        )
        self.assertEqual(st_v1_after, 200)
        self.assertEqual(v1_snap["session"]["synced_epoch"], 2)
        self.assertEqual([t["token_text"] for t in v1_snap["tokens"]], ["a", "Y"])


if __name__ == "__main__":
    unittest.main()
