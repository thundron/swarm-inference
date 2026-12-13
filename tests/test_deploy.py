"""Tests for the multi-host deployment kit (``deploy/``).

Covers the host manifest and bind/secret policy of ``colab_worker``, a real
child-process launch with signal shutdown, and an end-to-end run of
``multi_host_bench.run_benchmark`` against live in-process loopback servers
(two providers, two gateways, three journal voters).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import signal
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "deploy"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from swarm_inference.auth import ROLE_CLIENT, NetworkAuthority  # noqa: E402
from swarm_inference.gateway import SwarmGateway  # noqa: E402
from swarm_inference.journal import JournalVoterServer  # noqa: E402
from swarm_inference import provider as provider_mod  # noqa: E402
from swarm_inference.llama_engine import LlamaServerEngine  # noqa: E402
from swarm_inference.provider import ProviderNode  # noqa: E402

import colab_worker as cw  # noqa: E402
import multi_host_bench as mhb  # noqa: E402

SECRET_HEX = "ab" * 32
MODEL = "bench-mini"
REVISION = "rev-bench"


def _fake_run(stdout: str = "", returncode: int = 0):
    def run(argv, **kwargs):  # noqa: ARG001
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")

    return run


def _raising_run(argv, **kwargs):  # noqa: ARG001
    raise OSError("binary unavailable")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ColabWorkerManifestTests(unittest.TestCase):
    def test_manifest_structure(self) -> None:
        manifest = cw.collect_host_manifest(
            environ={}, which=lambda name: None, run=_raising_run
        )
        self.assertEqual(manifest["schema"], cw.MANIFEST_SCHEMA)
        for key in ("hostname", "os", "arch", "python", "cpu", "memory",
                    "accelerator", "binaries", "tailscale", "pinned", "secret"):
            self.assertIn(key, manifest)
        self.assertIsInstance(manifest["cpu"]["logical_cores"], int)
        self.assertFalse(manifest["accelerator"]["gpu"]["present"])
        self.assertEqual(manifest["accelerator"]["backend"], "cpu")
        self.assertEqual(
            set(manifest["binaries"]), {"llama-server", "rpc-server", "tailscale"}
        )
        self.assertIsNone(manifest["binaries"]["llama-server"])
        self.assertIsNone(manifest["pinned"]["llama_cpp_revision"])
        self.assertFalse(manifest["secret"]["present"])
        json.dumps(manifest)  # must be serialisable

    def test_manifest_parses_nvidia_smi(self) -> None:
        def which(name: str):
            return "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None

        manifest = cw.collect_host_manifest(
            environ={"LLAMA_CPP_REVISION": "b0000"},
            which=which,
            run=_fake_run("Tesla T4, 15360, 535.104.05\n"),
        )
        gpu = manifest["accelerator"]["gpu"]
        self.assertTrue(gpu["present"])
        self.assertEqual(gpu["devices"][0]["name"], "Tesla T4")
        self.assertEqual(gpu["devices"][0]["vram_mib"], 15360)
        self.assertEqual(manifest["accelerator"]["backend"], "cuda")
        self.assertEqual(manifest["pinned"]["llama_cpp_revision"], "b0000")

    def test_manifest_hashes_model_file_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "m.gguf"
            model.write_bytes(b"not-a-real-model")
            manifest = cw.collect_host_manifest(
                environ={}, which=lambda n: None, run=_raising_run, model_file=str(model)
            )
        self.assertEqual(len(manifest["pinned"]["model_sha256"]), 64)
        missing = cw.collect_host_manifest(
            environ={}, which=lambda n: None, run=_raising_run, model_file="/nonexistent/x.gguf"
        )
        self.assertIsNone(missing["pinned"]["model_sha256"])
        self.assertIsNotNone(missing["pinned"]["model_hash"]["error"])

    def test_manifest_never_leaks_secret(self) -> None:
        manifest = cw.collect_host_manifest(
            environ={cw.SECRET_ENV: SECRET_HEX}, which=lambda n: None, run=_raising_run
        )
        self.assertTrue(manifest["secret"]["present"])
        self.assertNotIn(SECRET_HEX, json.dumps(manifest))


class BindPolicyTests(unittest.TestCase):
    def test_accepts_loopback_tailscale_and_private(self) -> None:
        self.assertEqual(cw.validate_bind("127.0.0.1"), "loopback")
        self.assertEqual(cw.validate_bind("100.64.0.9"), "tailscale")
        self.assertEqual(cw.validate_bind("192.0.2.10"), "private")

    def test_rejects_wildcard_binds(self) -> None:
        for address in ("0.0.0.0", "::", "::ffff:0.0.0.0"):
            with self.subTest(address=address), self.assertRaises(cw.BindError):
                cw.validate_bind(address)

    def test_rejects_public_and_hostname_binds(self) -> None:
        for address in ("8.8.8.8", "example.com", "", "localhost:8901"):
            with self.subTest(address=address), self.assertRaises(cw.BindError):
                cw.validate_bind(address)

    def test_main_refuses_wildcard_bind_with_exit_2(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = cw.main(["--role", "voter", "--bind", "0.0.0.0", "--network-id", "net"])
        self.assertEqual(code, 2)
        self.assertIn("wildcard", err.getvalue())


class SecretPolicyTests(unittest.TestCase):
    def test_secret_read_from_environment_only(self) -> None:
        self.assertEqual(cw.read_secret_from_env({cw.SECRET_ENV: SECRET_HEX}), SECRET_HEX)
        with self.assertRaises(cw.SecretError):
            cw.read_secret_from_env({})

    def test_secret_validation_does_not_echo_value(self) -> None:
        with self.assertRaises(cw.SecretError) as ctx:
            cw.read_secret_from_env({cw.SECRET_ENV: "zz-not-hex"})
        self.assertNotIn("zz-not-hex", str(ctx.exception))
        with self.assertRaises(cw.SecretError):
            cw.read_secret_from_env({cw.SECRET_ENV: "abcd"})

    def test_secret_flag_not_accepted_on_argv(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            cw.main(["--role", "voter", "--secret-hex", SECRET_HEX])
        self.assertEqual(ctx.exception.code, 2)

    def test_planned_argv_never_contains_secret(self) -> None:
        plans = cw.build_service_plans(
            role="all", bind="127.0.0.1",
            ports=dict(cw.DEFAULT_PORTS), network_id="net-test",
            state_dir=Path(tempfile.gettempdir()), models={MODEL: REVISION},
            hostname="unit", python="/usr/bin/python3",
        )
        self.assertEqual([p.name for p in plans], ["voter", "provider", "gateway"])
        for plan in plans:
            self.assertNotIn(SECRET_HEX, " ".join(plan.argv))
            self.assertEqual(plan.host, "127.0.0.1")
            self.assertTrue(plan.endpoint.startswith("http://127.0.0.1:"))
            self.assertNotIn("--secret-hex", plan.argv[:3])
        gateway = plans[2].argv
        self.assertIn("--voter", gateway)
        self.assertIn("--provider", gateway)
        self.assertIn(cw._BOOTSTRAP, gateway)
        self.assertIn("os.environ.pop", cw._BOOTSTRAP)

    def test_dry_run_prints_plan_without_secret(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cw.main([
                "--role", "all", "--bind", "127.0.0.1", "--network-id", "net-test",
                "--model", f"{MODEL}={REVISION}", "--dry-run",
                "--state-dir", tempfile.gettempdir(),
            ])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["bind_class"], "loopback")
        self.assertEqual(len(payload["services"]), 3)
        self.assertNotIn(SECRET_HEX, out.getvalue())


class ServiceSupervisorTests(unittest.TestCase):
    def test_voter_child_starts_and_stops_cleanly_on_signal(self) -> None:
        tmp = tempfile.mkdtemp(prefix="cw-")
        self.addCleanup(shutil.rmtree, tmp, True)
        plans = cw.build_service_plans(
            role="voter", bind="127.0.0.1",
            ports={"voter": _free_port(), "provider": 1, "gateway": 1},
            network_id="unit-net", state_dir=Path(tmp), models={},
            hostname="unit", python=sys.executable,
        )
        stop = threading.Event()
        timer = threading.Timer(2.0, stop.set)
        timer.start()
        self.addCleanup(timer.cancel)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = cw.run_services(plans, SECRET_HEX, ready_timeout=20.0, grace=5.0, stop_event=stop)
        self.assertEqual(code, 0)
        self.assertIn('"status": "listening"', out.getvalue())
        self.assertIn('"status": "stopped"', out.getvalue())
        self.assertNotIn(SECRET_HEX, out.getvalue())


class BenchHelperTests(unittest.TestCase):
    def test_percentile_and_mismatch(self) -> None:
        self.assertEqual(mhb.percentile([1, 2, 3, 4, 5], 95), 5.0)
        self.assertEqual(mhb.percentile([1, 2, 3, 4, 5], 50), 3.0)
        self.assertIsNone(mhb.percentile([], 50))
        self.assertIsNone(mhb.first_mismatch([1, 2, 3], [1, 2, 3]))
        self.assertEqual(mhb.first_mismatch([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(mhb.first_mismatch([1, 2, 3], [1, 2]), 2)

    def test_describe_endpoint(self) -> None:
        self.assertTrue(mhb.describe_endpoint("http://127.0.0.1:8901")["loopback"])
        self.assertTrue(mhb.describe_endpoint("http://localhost:8901")["loopback"])
        self.assertTrue(mhb.describe_endpoint("unix:///tmp/x.sock")["loopback"])
        self.assertFalse(mhb.describe_endpoint("http://192.0.2.20:8901")["loopback"])

    def test_run_class_labels(self) -> None:
        loop = {"a": mhb.describe_endpoint("http://127.0.0.1:1"),
                "b": mhb.describe_endpoint("http://127.0.0.1:2")}
        self.assertEqual(mhb.classify_run(loop)[0], "single-host-loopback")
        mixed = {"a": loop["a"], "b": mhb.describe_endpoint("http://192.0.2.20:8901")}
        self.assertEqual(mhb.classify_run(mixed)[0], "mixed-unverified")
        remote = {"a": mhb.describe_endpoint("http://192.0.2.10:8901"),
                  "b": mhb.describe_endpoint("http://192.0.2.20:8901")}
        self.assertEqual(mhb.classify_run(remote)[0], "multi-host")
        same = {"a": mhb.describe_endpoint("http://192.0.2.10:8901"),
                "b": mhb.describe_endpoint("http://192.0.2.10:8902")}
        self.assertEqual(mhb.classify_run(same)[0], "single-host-private")
        manifests = {"local": {"hostname": "box"}, "remote": {"hostname": "box"}}
        remote_named = {"local": remote["a"], "remote": remote["b"]}
        self.assertEqual(mhb.classify_run(remote_named, manifests)[0], "single-host-private")

    def test_markdown_multi_host_banner_and_table(self) -> None:
        report = {
            "run_class": "multi-host",
            "run_class_reason": "2 distinct non-loopback hosts",
            "generated_at": "2026-01-01T00:00:00+00:00",
            "model": MODEL, "prompts": 1, "repeats": 1, "max_tokens": 4,
            "endpoints": {"local": {"endpoint": "http://192.0.2.10:8901", "host": "192.0.2.10", "loopback": False},
                          "remote": {"endpoint": "http://192.0.2.20:8901", "host": "192.0.2.20", "loopback": False}},
            "health": {"local": {"ok": True}, "remote": {"ok": True}},
            "manifests": {},
            "summary": [{"endpoint": "local", "rtt_median_ms": 1.0, "rtt_p95_ms": 2.0, "ttft_median_ms": 3.0,
                         "itl_p50_ms": 4.0, "itl_p95_ms": 5.0, "decode_tok_s_median": 6.0,
                         "e2e_median_ms": 7.0, "sessions": 1, "session_errors": 0,
                         "identity_mismatches": 0}],
            "sessions": [], "failover": [],
        }
        md = mhb.format_markdown(report)
        self.assertIn("**Run class: MULTI-HOST**", md)
        self.assertIn("| Endpoint | RTT med (ms) |", md)
        self.assertNotIn("SINGLE-HOST", md)
        report["run_class"] = "single-host-loopback"
        report["run_class_reason"] = "loopback"
        self.assertIn("SINGLE-HOST LOOPBACK", mhb.format_markdown(report))
        self.assertNotIn("**Run class: MULTI-HOST**", mhb.format_markdown(report))


class LoopbackBenchmarkTests(unittest.TestCase):
    """Two gateways, two providers and three journal voters, all in-process."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="deploy-test-")
        self.auth = NetworkAuthority("bench-net", b"c" * 32)
        self.voters = [
            JournalVoterServer(
                os.path.join(self.tmp, f"v{i}.db"),
                endpoint="http://127.0.0.1:0",
                voter_id=f"v{i}",
                authority=self.auth,
            )
            for i in range(3)
        ]
        self.providers = [
            ProviderNode(
                "http://127.0.0.1:0",
                provider_id=f"p{i}",
                mode="private",
                models={MODEL: REVISION},
                authority=self.auth,
            )
            for i in range(2)
        ]
        self.gateways = [
            SwarmGateway(
                "http://127.0.0.1:0",
                gateway_id=f"gw{i}",
                authority=self.auth,
                voter_endpoints=[v.endpoint for v in self.voters],
                provider_endpoints=[self.providers[i].endpoint],
                sink_db=os.path.join(self.tmp, f"sink{i}.sqlite"),
            )
            for i in range(2)
        ]
        for server in (*self.voters, *self.providers, *self.gateways):
            server.start()
        self.addCleanup(self._stop_all)
        self.token = self.auth.issue_token(subject="bench-client", role=ROLE_CLIENT)

    def _stop_all(self) -> None:
        for server in (*self.gateways, *self.providers, *self.voters):
            server.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_end_to_end_exact_match_and_failover(self) -> None:
        gw_a, gw_b = self.gateways[0].endpoint, self.gateways[1].endpoint
        report = mhb.run_benchmark(
            local_endpoint=gw_a,
            remote_endpoint=gw_b,
            gateway_a=gw_a,
            gateway_b=gw_b,
            model=MODEL,
            token=self.token,
            prompts=["alpha prompt", "beta prompt"],
            repeats=2,
            max_tokens=8,
            failover_stop_after=3,
            timeout=5.0,
        )
        self.assertEqual(report["schema"], mhb.SCHEMA)
        self.assertEqual(report["run_class"], "single-host-loopback")
        self.assertNotIn(self.token, json.dumps(report))

        self.assertEqual(len(report["sessions"]), 4 * 2 * 2)
        for rec in report["sessions"]:
            with self.subTest(endpoint=rec["endpoint"], prompt=rec["prompt_index"], repeat=rec["repeat"]):
                self.assertIsNone(rec["error"])
                self.assertIsNone(rec["first_mismatch_pos"])
                self.assertEqual(rec["identity"], "exact")
                self.assertEqual(rec["tokens"], 8)
                self.assertIsNotNone(rec["ttft_ms"])
                self.assertIsNotNone(rec["e2e_ms"])
                self.assertGreater(rec["decode_tok_s"], 0)

        for name, rtt in report["rtt"].items():
            with self.subTest(endpoint=name):
                self.assertEqual(rtt["ok"], mhb.RTT_PROBES)
                self.assertIsNotNone(rtt["median_ms"])
                self.assertIsNotNone(rtt["p95_ms"])
                self.assertTrue(report["health"][name]["ok"])

        self.assertEqual(len(report["failover"]), 2 * 2)
        for rec in report["failover"]:
            with self.subTest(prompt=rec["prompt_index"], repeat=rec["repeat"]):
                self.assertIsNone(rec["error"])
                self.assertEqual(rec["stopped_after_tokens"], 3)
                self.assertIsNotNone(rec["resume_gap_ms"])
                self.assertEqual(rec["replaced_tokens"], 0)
                self.assertTrue(rec["complete"])
                self.assertEqual(rec["tokens_total"], 8)
                self.assertIsNone(rec["first_mismatch_pos"])
                self.assertEqual(rec["identity"], "exact")

        self.assertEqual(len(report["summary"]), 4)
        for row in report["summary"]:
            self.assertEqual(row["session_errors"], 0)
            self.assertIsNotNone(row["ttft_median_ms"])
            self.assertIsNotNone(row["itl_p95_ms"])
            self.assertIsNotNone(row["decode_tok_s_median"])

        md = mhb.format_markdown(report)
        self.assertIn("SINGLE-HOST LOOPBACK", md)
        self.assertIn("NOT multi-host evidence", md)
        self.assertNotIn("**Run class: MULTI-HOST**", md)
        self.assertIn("| Endpoint | RTT med (ms) |", md)
        self.assertIn("## Multi-gateway failover", md)
        json.dumps(report)

    def test_cli_writes_json_and_markdown(self) -> None:
        gw = self.gateways[0].endpoint
        out_dir = os.path.join(self.tmp, "run")
        env_name = "DEPLOY_TEST_CLIENT_TOKEN"
        os.environ[env_name] = self.token
        self.addCleanup(os.environ.pop, env_name, None)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = mhb.main([
                "--local-endpoint", gw,
                "--remote-endpoint", self.gateways[1].endpoint,
                "--model", MODEL,
                "--token-env", env_name,
                "--repeats", "1",
                "--max-tokens", "4",
                "--out", out_dir,
            ])
        self.assertEqual(code, 0)
        self.assertTrue(Path(out_dir, "report.json").exists())
        self.assertIn("SINGLE-HOST LOOPBACK", Path(out_dir, "report.md").read_text(encoding="utf-8"))
        self.assertNotIn(self.token, stdout.getvalue())

    def test_cli_refuses_missing_token(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            code = mhb.main([
                "--local-endpoint", "http://127.0.0.1:1",
                "--remote-endpoint", "http://127.0.0.1:2",
                "--model", MODEL,
                "--token-env", "DEPLOY_TEST_UNSET_TOKEN_VAR",
            ])
        self.assertEqual(code, 2)


# ----- llama-server wiring: provider.main() and colab_worker ----------------


class _MockLlamaHandler(BaseHTTPRequestHandler):
    """Minimal stand-in for a local llama-server: /health and /completion."""

    def log_message(self, *args: object) -> None:  # noqa: ARG002
        pass

    def _send(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        self.server.requests.append(("GET", self.path, {}))  # type: ignore[attr-defined]
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        self.server.requests.append(("POST", self.path, body))  # type: ignore[attr-defined]
        if self.path == "/completion":
            self._send(200, {"content": "w", "tokens": [7],
                             "timings": {"prompt_ms": 1.0, "predicted_ms": 0.5}})
        else:
            self._send(404, {"error": "not found"})


class _FakeProviderNode:
    """Replaces ProviderNode: records kwargs, runs one engine step, then SIGINTs main()."""

    instances: list = []
    endpoint = "http://127.0.0.1:0"

    def __init__(self, endpoint: str, **kwargs: object) -> None:
        self.endpoint_arg = endpoint
        self.kwargs = kwargs
        self.probe = None
        type(self).instances.append(self)

    def start(self) -> None:
        engine = self.kwargs.get("engine")
        if engine is not None:
            self.probe = engine.step(MODEL, "hello", 0)
        # main() waits on a stop event; SIGINT sets it so main() returns.
        threading.Timer(0.05, os.kill, (os.getpid(), signal.SIGINT)).start()

    def stop(self) -> None:
        pass


class ProviderLlamaServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockLlamaHandler)
        self.httpd.requests = []  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_mock)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        _FakeProviderNode.instances.clear()
        patcher = mock.patch.object(provider_mod, "ProviderNode", _FakeProviderNode)
        patcher.start()
        self.addCleanup(patcher.stop)
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

        def _restore() -> None:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

        self.addCleanup(_restore)

    def _stop_mock(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def _base_argv(self, *extra: str) -> list[str]:
        return ["--endpoint", "http://127.0.0.1:0", "--provider-id", "p-test", *extra]

    def test_validator_accepts_loopback_localhost_private_and_tailscale(self) -> None:
        for url in (
            "http://127.0.0.1:8085",
            "http://localhost:8085",
            "https://127.0.0.1:8443",
            "http://[::1]:8085",
            "http://100.64.0.9:8085",
            "http://192.0.2.10:8085",
        ):
            with self.subTest(url=url):
                provider_mod.validate_llama_server_url(url)
        self.assertEqual(
            provider_mod.validate_llama_server_url("http://localhost:8085/"),
            "http://localhost:8085",
        )

    def test_validator_refuses_public_wildcard_and_malformed_urls(self) -> None:
        for url in (
            "http://8.8.8.8:8085",
            "http://100.128.0.1:8085",  # just outside the Tailscale CGNAT range
            "http://0.0.0.0:8085",
            "http://[::]:8085",
            "http://example.com:8085",
            "http://127.0.0.1",  # no explicit port
            "ftp://127.0.0.1:8085",
            "http://127.0.0.1:8085/v1",
            "http://user:pw@127.0.0.1:8085",
            "",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                provider_mod.validate_llama_server_url(url)

    def test_main_selects_llama_engine_against_mock_server(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = provider_mod.main(self._base_argv(
                "--model", f"{MODEL}={REVISION}",
                "--llama-server-url", self.url,
                "--llama-slot-id", "2",
                "--llama-timeout-s", "5",
            ))
        self.assertEqual(code, 0)
        node = _FakeProviderNode.instances[-1]
        engine = node.kwargs["engine"]
        self.assertIsInstance(engine, LlamaServerEngine)
        self.assertEqual(engine.base_url, self.url)
        self.assertEqual(node.probe.token_id, 7)
        completions = [body for _, path, body in self.httpd.requests if path == "/completion"]  # type: ignore[attr-defined]
        self.assertTrue(completions)
        self.assertEqual(completions[-1]["id_slot"], 2)
        self.assertIn('"ready": true', out.getvalue())

    def test_main_keeps_mock_engine_when_flag_omitted(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            code = provider_mod.main(self._base_argv("--model", f"{MODEL}={REVISION}"))
        self.assertEqual(code, 0)
        node = _FakeProviderNode.instances[-1]
        self.assertIsNone(node.kwargs["engine"])
        self.assertEqual(self.httpd.requests, [])  # type: ignore[attr-defined]

    def test_main_refuses_public_llama_urls_with_exit_2(self) -> None:
        before = len(_FakeProviderNode.instances)
        for url in ("http://8.8.8.8:8085", "http://0.0.0.0:8085", "http://example.com:8085"):
            with self.subTest(url=url), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as ctx:
                    provider_mod.main(self._base_argv(
                        "--model", f"{MODEL}={REVISION}", "--llama-server-url", url))
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("llama-server-url", err.getvalue())
        self.assertEqual(len(_FakeProviderNode.instances), before)

    def test_main_rejects_llama_flags_without_model_or_with_bad_numbers(self) -> None:
        cases = (
            ["--llama-server-url", self.url],
            ["--model", f"{MODEL}={REVISION}", "--llama-server-url", self.url, "--llama-slot-id", "-1"],
            ["--model", f"{MODEL}={REVISION}", "--llama-server-url", self.url, "--llama-timeout-s", "0"],
        )
        for extra in cases:
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    provider_mod.main(self._base_argv(*extra))
                self.assertEqual(ctx.exception.code, 2)


class ColabLlamaServerTests(unittest.TestCase):
    def _plans(self, role: str, **extra: object) -> list:
        return cw.build_service_plans(
            role=role, bind="127.0.0.1", ports=dict(cw.DEFAULT_PORTS),
            network_id="net-test", state_dir=Path(tempfile.gettempdir()),
            models={MODEL: REVISION}, hostname="unit", python="/usr/bin/python3",
            **extra,
        )

    def test_forwards_llama_url_and_slot_to_provider_argv(self) -> None:
        plans = self._plans("provider", llama_server_url="http://127.0.0.1:8085", llama_slot_id=3)
        argv = list(plans[0].argv)
        self.assertEqual(argv[argv.index("--llama-server-url") + 1], "http://127.0.0.1:8085")
        self.assertEqual(argv[argv.index("--llama-slot-id") + 1], "3")
        self.assertNotIn(SECRET_HEX, " ".join(argv))

    def test_all_role_forwards_only_to_provider_service(self) -> None:
        plans = self._plans("all", llama_server_url="http://127.0.0.1:8085")
        for plan in plans:
            with self.subTest(service=plan.name):
                self.assertEqual("--llama-server-url" in plan.argv, plan.name == "provider")

    def test_without_llama_flag_argv_is_unchanged(self) -> None:
        argv = list(self._plans("provider")[0].argv)
        self.assertNotIn("--llama-server-url", argv)
        self.assertNotIn("--llama-slot-id", argv)

    def test_accepts_private_and_tailscale_urls(self) -> None:
        for url in ("http://100.64.0.9:8085", "http://192.0.2.10:8085", "http://localhost:8085"):
            with self.subTest(url=url):
                plans = self._plans("provider", llama_server_url=url)
                self.assertIn(url, plans[0].argv)

    def test_refuses_public_wildcard_and_hostname_urls(self) -> None:
        for url in ("http://8.8.8.8:8085", "http://0.0.0.0:8085", "http://[::]:8085",
                    "http://worker.example.com:8085", "http://100.128.0.1:8085"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                self._plans("provider", llama_server_url=url)

    def test_rejects_llama_url_for_roles_without_provider(self) -> None:
        for role in ("voter", "gateway"):
            with self.subTest(role=role), self.assertRaises(ValueError):
                self._plans(role, llama_server_url="http://127.0.0.1:8085",
                            voter_endpoints=["http://127.0.0.1:8701"],
                            provider_endpoints=["http://127.0.0.1:8801"])

    def test_rejects_negative_slot_id(self) -> None:
        with self.assertRaises(ValueError):
            self._plans("provider", llama_server_url="http://127.0.0.1:8085", llama_slot_id=-1)

    def test_main_dry_run_forwards_llama_url(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cw.main([
                "--role", "provider", "--bind", "127.0.0.1", "--network-id", "net-test",
                "--model", f"{MODEL}={REVISION}", "--llama-server-url", "http://127.0.0.1:8085",
                "--llama-slot-id", "4", "--dry-run", "--state-dir", tempfile.gettempdir(),
            ])
        self.assertEqual(code, 0)
        argv = json.loads(out.getvalue())["services"][0]["argv"]
        self.assertEqual(argv[argv.index("--llama-server-url") + 1], "http://127.0.0.1:8085")
        self.assertEqual(argv[argv.index("--llama-slot-id") + 1], "4")

    def test_main_refuses_public_llama_url_with_exit_2(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            code = cw.main([
                "--role", "provider", "--bind", "127.0.0.1", "--network-id", "net-test",
                "--model", f"{MODEL}={REVISION}", "--llama-server-url", "http://8.8.8.8:8085",
                "--dry-run", "--state-dir", tempfile.gettempdir(),
            ])
        self.assertEqual(code, 2)
        self.assertIn("non-private", err.getvalue())


if __name__ == "__main__":
    unittest.main()
