"""Two isolated private networks serving the same model alias."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_inference.auth import ROLE_CLIENT, ROLE_GATEWAY, NetworkAuthority  # noqa: E402
from swarm_inference.client import InferenceClient  # noqa: E402
from swarm_inference.gateway import SwarmGateway  # noqa: E402
from swarm_inference.journal import JournalVoterServer  # noqa: E402
from swarm_inference.provider import ProviderNode  # noqa: E402
from swarm_inference.transport import TransportError, request_json  # noqa: E402

MODEL = "inkling-mini"


class _Network:
    """One private network: authority, 3 voters, 1 provider, 1 gateway."""

    def __init__(self, tmp: str, name: str, secret: bytes) -> None:
        self.name = name
        self.auth = NetworkAuthority(name, secret)
        self.voters = [
            JournalVoterServer(
                os.path.join(tmp, f"{name}-v{i}.db"),
                endpoint=f"unix://{os.path.join(tmp, f'{name}-v{i}.sock')}",
                voter_id=f"{name}-v{i}",
                authority=self.auth,
            )
            for i in range(3)
        ]
        self.provider = ProviderNode(
            "http://127.0.0.1:0",
            provider_id=f"{name}-p1",
            mode="private",
            models={MODEL: "rev-private"},
            authority=self.auth,
        )
        self.revocation_file = os.path.join(tmp, f"{name}-revocations.jsonl")
        self.gateway = SwarmGateway(
            "http://127.0.0.1:0",
            gateway_id=f"{name}-gw",
            authority=self.auth,
            voter_endpoints=[v.endpoint for v in self.voters],
            provider_endpoints=[self.provider.endpoint],
            sink_db=os.path.join(tmp, f"{name}-sink.sqlite"),
            revocation_file=self.revocation_file,
        )

    def start(self) -> None:
        for voter in self.voters:
            voter.start()
        self.provider.start()
        self.gateway.start()

    def stop(self) -> None:
        self.gateway.stop()
        self.provider.stop()
        for voter in self.voters:
            voter.stop()

    def client_token(self, models: list[str] | None = None) -> str:
        return self.auth.issue_token(
            subject=f"{self.name}-client", role=ROLE_CLIENT, allowed_models=models
        )

    def gateway_token(self) -> str:
        return self.auth.issue_token(subject=f"{self.name}-ops", role=ROLE_GATEWAY)


class NetworkIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="iso-")
        self.alpha = _Network(self.tmp, "alpha", b"a" * 32)
        self.beta = _Network(self.tmp, "beta", b"b" * 32)
        self.alpha.start()
        self.beta.start()

    def tearDown(self) -> None:
        self.alpha.stop()
        self.beta.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_each_network_serves_same_alias_independently(self) -> None:
        a = InferenceClient(self.alpha.gateway.endpoint, token=self.alpha.client_token())
        b = InferenceClient(self.beta.gateway.endpoint, token=self.beta.client_token())
        self.assertEqual(MODEL, a.list_models()[0]["model"])
        self.assertEqual(MODEL, b.list_models()[0]["model"])
        self.assertEqual(a.list_models()[0]["revision"], "rev-private")
        ra = a.start_session(MODEL, "same prompt", max_tokens=4)
        rb = b.start_session(MODEL, "same prompt", max_tokens=4)
        self.assertEqual(ra.reason, "completed")
        self.assertEqual(rb.reason, "completed")
        self.assertNotEqual(ra.session_id, rb.session_id)

    def test_cross_network_token_rejected_everywhere(self) -> None:
        alpha_token = self.alpha.client_token()
        with self.assertRaises(TransportError) as ctx:
            InferenceClient(self.beta.gateway.endpoint, token=alpha_token).start_session(
                MODEL, "x", max_tokens=2
            )
        self.assertEqual(ctx.exception.status, 401)
        status, payload = request_json(
            self.beta.provider.endpoint, "GET", "/v1/models", token=alpha_token
        )
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"], "unauthorized")

    def test_client_token_cannot_invoke_provider_endpoints(self) -> None:
        token = self.alpha.client_token()
        status, payload = request_json(
            self.alpha.provider.endpoint, "POST", "/v1/step",
            {"model": MODEL, "pos": 0, "prompt": "x"}, token=token,
        )
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"], "unauthorized")
        with self.assertRaises(TransportError) as ctx:
            list(InferenceClient(self.alpha.provider.endpoint, token=token).infer_local(MODEL, "x", 2))
        self.assertEqual(ctx.exception.status, 401)

    def test_client_cannot_register_as_provider_or_enumerate_peers(self) -> None:
        token = self.alpha.client_token()
        status, payload = request_json(
            self.alpha.gateway.endpoint, "GET", "/v1/peers", token=token
        )
        self.assertEqual(status, 404)
        status, payload = request_json(
            self.alpha.gateway.endpoint, "GET", "/v1/models", token=token
        )
        self.assertEqual(status, 200)
        self.assertEqual(set(payload.keys()), {"models"})
        for entry in payload["models"]:
            self.assertEqual(set(entry.keys()), {"model", "revision"})
        status, _ = request_json(
            self.alpha.gateway.endpoint, "POST", "/v1/admin/revoke",
            {"jti": "0" * 32}, token=token,
        )
        self.assertEqual(status, 401)

    def test_model_scoped_token_rejected_for_other_model(self) -> None:
        token = self.alpha.client_token(models=["other-model"])
        client = InferenceClient(self.alpha.gateway.endpoint, token=token)
        with self.assertRaises(TransportError) as ctx:
            client.start_session(MODEL, "x", max_tokens=2)
        self.assertEqual(ctx.exception.status, 403)
        self.assertEqual(ctx.exception.payload["error"], "model_not_authorized")
        self.assertEqual(client.list_models(), [])

    def test_live_revocation_blocks_new_and_resume_calls(self) -> None:
        token = self.alpha.client_token()
        client = InferenceClient(self.alpha.gateway.endpoint, token=token)
        started = client.start_session(
            MODEL, "revoke me", max_tokens=12, disconnect_policy="pause", stop_after_tokens=2
        )
        self.assertTrue(started.closed_early)

        status, payload = request_json(
            self.alpha.gateway.endpoint, "POST", "/v1/admin/revoke",
            {"token": token}, token=self.alpha.gateway_token(),
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])

        with self.assertRaises(TransportError) as ctx:
            client.start_session(MODEL, "after revoke", max_tokens=2)
        self.assertEqual(ctx.exception.status, 401)
        with self.assertRaises(TransportError) as ctx:
            InferenceClient(self.alpha.gateway.endpoint, token=token).resume_session(
                started.session_id
            )
        self.assertEqual(ctx.exception.status, 401)

    def test_unauthenticated_caller_cannot_probe_private_provider_models(self) -> None:
        # Both loaded and nonexistent model aliases must return 401 (no model-existence oracle).
        for alias in (MODEL, "nonexistent-secret-model"):
            for route in ("/v1/step", "/v1/infer"):
                status, payload = request_json(
                    self.alpha.provider.endpoint,
                    "POST",
                    route,
                    {"model": alias, "pos": 0, "prompt": "probe"},
                )
                self.assertEqual(status, 401)
                self.assertEqual(payload["error"], "unauthorized")

    def test_revocation_does_not_affect_other_network(self) -> None:
        token = self.beta.client_token()
        request_json(
            self.alpha.gateway.endpoint, "POST", "/v1/admin/revoke",
            {"token": self.alpha.client_token()}, token=self.alpha.gateway_token(),
        )
        result = InferenceClient(self.beta.gateway.endpoint, token=token).start_session(
            MODEL, "still fine", max_tokens=3
        )
        self.assertEqual(result.reason, "completed")


if __name__ == "__main__":
    unittest.main()
