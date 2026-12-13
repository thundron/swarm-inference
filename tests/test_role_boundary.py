"""Role boundary, offline self-swarm, and client/provider independence."""

from __future__ import annotations

import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarm_inference.client import InferenceClient  # noqa: E402
from swarm_inference.provider import ProviderNode  # noqa: E402
from swarm_inference.transport import TransportError, request_json  # noqa: E402

MODEL = "inkling-mini"


def _lsof_lines(pid: int, *flags: str) -> list[str]:
    """Return lsof output lines for a pid, or [] when lsof is unavailable."""
    if shutil.which("lsof") is None:
        return []
    out = subprocess.run(
        ["lsof", "-Pan", "-p", str(pid), *flags],
        capture_output=True, text=True, check=False,
    ).stdout
    return [line for line in out.splitlines()[1:] if line.strip()]


class RoleBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.mkdtemp(prefix="rb-")
        self.nodes: list[ProviderNode] = []

    def tearDown(self) -> None:
        for node in self.nodes:
            node.stop()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _local(self, endpoint: str, models: dict[str, str] | None = None) -> ProviderNode:
        node = ProviderNode(
            endpoint, provider_id="self-swarm", mode="local",
            models=models if models is not None else {MODEL: "rev-local"},
        )
        node.start()
        self.nodes.append(node)
        return node

    def test_client_module_has_no_listening_code(self) -> None:
        """The client never binds, listens or spawns discovery."""
        source = (ROOT / "swarm_inference" / "client.py").read_text(encoding="utf-8")
        for forbidden in (".listen(", ".bind(", "ThreadedEndpointServer", "ThreadingHTTPServer"):
            self.assertNotIn(forbidden, source)

    def test_client_process_opens_no_listening_sockets(self) -> None:
        """A real client process performing calls holds zero LISTEN sockets and no external egress."""
        if shutil.which("lsof") is None:
            self.skipTest("lsof unavailable")
        node = self._local(f"unix://{os.path.join(self._tmp, 'self.sock')}")
        script = (
            "import sys,time;"
            "sys.path.insert(0,%r);"
            "from swarm_inference.client import InferenceClient;"
            "c=InferenceClient(%r);"
            "c.health();c.list_models();c.infer_local(%r,'hi',max_tokens=4);"
            "print('READY',flush=True);time.sleep(3)"
        ) % (str(ROOT), node.endpoint, MODEL)
        proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(proc.stdout.readline().strip(), "READY")
            listening = _lsof_lines(proc.pid, "-iTCP", "-sTCP:LISTEN")
            external = [
                line for line in _lsof_lines(proc.pid, "-iTCP")
                if "127.0.0.1" not in line and "[::1]" not in line and "localhost" not in line
            ]
            self.assertEqual(listening, [])
            self.assertEqual(external, [])
        finally:
            proc.kill()
            proc.wait(timeout=5)
            proc.stdout.close()

    def test_offline_self_swarm_uds_and_http_parity(self) -> None:
        """Same tokens over UDS and HTTP; provider reports egress disabled."""
        uds = self._local(f"unix://{os.path.join(self._tmp, 'parity.sock')}")
        http = self._local("http://127.0.0.1:0")
        self.assertFalse(uds.egress_allowed)
        self.assertFalse(http.egress_allowed)
        a = InferenceClient(uds.endpoint).infer_local(MODEL, "parity", max_tokens=8)
        b = InferenceClient(http.endpoint).infer_local(MODEL, "parity", max_tokens=8)
        self.assertEqual(len(a), 8)
        self.assertEqual([t["token_text"] for t in a], [t["token_text"] for t in b])
        self.assertEqual([t["pos"] for t in a], list(range(8)))

    def test_uds_and_http_latency_are_measured(self) -> None:
        """Latency over 20 requests per transport is measurable on both."""
        uds = self._local(f"unix://{os.path.join(self._tmp, 'lat.sock')}")
        http = self._local("http://127.0.0.1:0")
        samples: dict[str, list[float]] = {"uds": [], "http": []}
        for label, node in (("uds", uds), ("http", http)):
            for _ in range(20):
                start = time.perf_counter()
                status, _ = request_json(node.endpoint, "GET", "/health")
                samples[label].append((time.perf_counter() - start) * 1000.0)
                self.assertEqual(status, 200)
        self.assertEqual(len(samples["uds"]), 20)
        self.assertGreater(statistics.median(samples["http"]), 0.0)

    def test_missing_model_is_explicitly_refused(self) -> None:
        """An unloaded model returns weights_unavailable and is never fetched."""
        node = self._local(f"unix://{os.path.join(self._tmp, 'miss.sock')}")
        status, payload = request_json(
            node.endpoint, "POST", "/v1/step", {"model": "not-here", "pos": 0, "prompt": "x"}
        )
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"], "weights_unavailable")
        self.assertTrue(payload["offline"])
        self.assertEqual(payload["model"], "not-here")

    def test_closing_client_does_not_stop_provider(self) -> None:
        node = self._local("http://127.0.0.1:0")
        client = InferenceClient(node.endpoint)
        client.infer_local(MODEL, "x", max_tokens=2)
        del client
        status, health = request_json(node.endpoint, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ok"])

    def test_stopping_provider_lets_client_switch_endpoints(self) -> None:
        first = self._local("http://127.0.0.1:0")
        second = self._local(f"unix://{os.path.join(self._tmp, 'second.sock')}")
        client = InferenceClient(first.endpoint)
        self.assertEqual(len(client.infer_local(MODEL, "switch", max_tokens=3)), 3)
        first.stop()
        with self.assertRaises(TransportError):
            client.infer_local(MODEL, "switch", max_tokens=3)
        client.endpoint = second.endpoint
        self.assertEqual(len(client.infer_local(MODEL, "switch", max_tokens=3)), 3)


if __name__ == "__main__":
    unittest.main()
