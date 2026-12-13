"""Offline tests for ``swarm_inference.llama_engine``.

A fake ``llama-server`` HTTP stub runs in-process, so no model weights are
needed. The live test at the bottom is opt-in via environment variables.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from swarm_inference.kv_wire import SnapshotEnvelope
from swarm_inference.provider import validate_llama_server_url
from swarm_inference.llama_engine import (
    ENV_LLAMA_SERVER,
    ENVELOPE_SUFFIX,
    LlamaEngineError,
    LlamaServerEngine,
    LlamaServerProcess,
    UnsafeBindError,
    discover_llama_server,
    file_sha256,
)

MODEL = "tiny"
REVISION = "rev-1"


# ----- fake llama-server stub -----------------------------------------------


def _next_token(ids: list[int]) -> int:
    """Deterministic next-token function that depends on the full sequence."""
    acc = len(ids) * 7
    for index, value in enumerate(ids):
        acc += (index + 1) * value
    return acc % 200 + 32


class FakeLlamaServer:
    """In-process stand-in for ``llama-server`` with real-looking endpoints."""

    def __init__(self, save_dir: Path) -> None:
        self.save_dir = save_dir
        self.slots: dict[int, list[int]] = {}
        self.requests: list[tuple[str, str, dict]] = []
        self._lock = threading.Lock()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self))
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def calls(self, path_prefix: str) -> list[dict]:
        with self._lock:
            return [body for method, path, body in self.requests if path.startswith(path_prefix)]

    # Handlers ----------------------------------------------------------------

    def handle(self, method: str, path: str, body: dict) -> tuple[int, dict]:
        with self._lock:
            self.requests.append((method, path, body))
        url = urlsplit(path)
        route = url.path
        if method == "GET" and route == "/health":
            return 200, {"status": "ok"}
        if method == "POST" and route == "/tokenize":
            ids = [ord(ch) for ch in body.get("content", "")]
            if body.get("add_special", True):
                ids = [1] + ids
            return 200, {"tokens": ids}
        if method == "POST" and route == "/detokenize":
            text = "".join(chr(t) for t in body.get("tokens", []) if t >= 32)
            return 200, {"content": text}
        if method == "POST" and route == "/completion":
            return self._completion(body)
        if method == "POST" and route.startswith("/slots/"):
            return self._slot(route, parse_qs(url.query), body)
        return 404, {"error": "not found"}

    def _completion(self, body: dict) -> tuple[int, dict]:
        prompt = body.get("prompt")
        if isinstance(prompt, list):
            ids = [int(x) for x in prompt]
        elif isinstance(prompt, str):
            ids = [1] + [ord(ch) for ch in prompt]
        else:
            return 400, {"error": "prompt required"}
        token = _next_token(ids)
        slot = body.get("id_slot")
        if isinstance(slot, int):
            self.slots[slot] = ids + [token]
        return 200, {
            "content": chr(token),
            "tokens": [token],
            "tokens_predicted": 1,
            "stop": True,
            "timings": {"prompt_ms": 1.5, "predicted_ms": 0.25},
        }

    def _slot(self, route: str, query: dict, body: dict) -> tuple[int, dict]:
        try:
            slot_id = int(route.rsplit("/", 1)[1])
        except ValueError:
            return 400, {"error": "bad slot id"}
        action = query.get("action", [""])[0]
        filename = body.get("filename")
        if not isinstance(filename, str) or "/" in filename or filename in ("", ".", ".."):
            return 400, {"error": "bad filename"}
        target = self.save_dir / filename
        if action == "save":
            ids = self.slots.get(slot_id, [])
            target.write_bytes(b"KVSTUB1\n" + json.dumps({"ids": ids}).encode("utf-8"))
            return 200, {"id_slot": slot_id, "filename": filename, "n_saved": len(ids)}
        if action == "restore":
            if not target.is_file():
                return 404, {"error": "file not found"}
            raw = target.read_bytes()
            if not raw.startswith(b"KVSTUB1\n"):
                return 400, {"error": "corrupt slot file"}
            ids = json.loads(raw[len(b"KVSTUB1\n"):].decode("utf-8"))["ids"]
            self.slots[slot_id] = ids
            return 200, {"id_slot": slot_id, "filename": filename, "n_restored": len(ids)}
        return 400, {"error": "unknown action"}


def _make_handler(server: FakeLlamaServer) -> type:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:  # silence test output
            return

        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw.decode("utf-8")) if raw else {}
            status, payload = server.handle(method, self.path, body)
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

    return Handler


class StubTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.save_dir = Path(self._tmp.name)
        self.stub = FakeLlamaServer(self.save_dir)
        self.stub.start()
        self.addCleanup(self.stub.stop)
        self.engine = LlamaServerEngine(
            self.stub.base_url,
            {MODEL: REVISION},
            slot_save_path=self.save_dir,
        )


# ----- discovery -------------------------------------------------------------


class DiscoverTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _exe(self, name: str) -> Path:
        path = self.root / name
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def test_explicit_executable_wins(self) -> None:
        exe = self._exe("llama-explicit")
        with mock.patch.dict(os.environ, {ENV_LLAMA_SERVER: str(self._exe("env"))}):
            self.assertEqual(discover_llama_server(exe), exe)

    def test_env_var_used_when_no_explicit(self) -> None:
        exe = self._exe("from-env")
        with mock.patch.dict(os.environ, {ENV_LLAMA_SERVER: str(exe)}):
            self.assertEqual(discover_llama_server(None), exe)

    def test_invalid_explicit_returns_none_without_fallback(self) -> None:
        exe = self._exe("from-env")
        missing = self.root / "nope"
        with mock.patch.dict(os.environ, {ENV_LLAMA_SERVER: str(exe)}):
            self.assertIsNone(discover_llama_server(missing))

    def test_non_executable_file_rejected(self) -> None:
        plain = self.root / "plain.txt"
        plain.write_text("not a binary", encoding="utf-8")
        plain.chmod(0o644)
        self.assertIsNone(discover_llama_server(plain))

    def test_directory_rejected(self) -> None:
        self.assertIsNone(discover_llama_server(self.root))

    def test_path_lookup_when_nothing_else(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != ENV_LLAMA_SERVER}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("shutil.which", return_value=None):
                self.assertIsNone(discover_llama_server(None))
            found = self._exe("llama-server")
            with mock.patch("shutil.which", return_value=str(found)):
                self.assertEqual(discover_llama_server(None), found)


# ----- engine over the stub --------------------------------------------------


class EngineBasicsTests(StubTestCase):
    def test_registry_and_health(self) -> None:
        self.assertTrue(self.engine.loaded(MODEL))
        self.assertFalse(self.engine.loaded("other"))
        self.assertEqual(self.engine.revision(MODEL), REVISION)
        self.assertEqual(self.engine.health(), {"status": "ok"})

    def test_tokenize_detokenize_round_trip(self) -> None:
        ids = self.engine.tokenize("hello", add_special=True)
        self.assertEqual(ids[0], 1)
        self.assertEqual(self.engine.detokenize(ids), "hello")
        self.assertEqual(self.engine.tokenize("hi", add_special=False), [ord("h"), ord("i")])

    def test_single_step_text_prompt(self) -> None:
        step = self.engine.step(MODEL, "abc", 0)
        ids = [1, ord("a"), ord("b"), ord("c")]
        self.assertEqual(step.token_id, _next_token(ids))
        self.assertEqual(step.pos, 0)
        self.assertEqual(step.prompt_ms, 1.5)
        self.assertEqual(step.predicted_ms, 0.25)
        call = self.stub.calls("/completion")[-1]
        self.assertEqual(call["n_predict"], 1)
        self.assertTrue(call["cache_prompt"])
        self.assertTrue(call["return_tokens"])

    def test_step_with_token_ids_sends_ids(self) -> None:
        step = self.engine.step(MODEL, "ignored", 3, prefix_token_ids=[1, 5, 6])
        self.assertEqual(step.token_id, _next_token([1, 5, 6]))
        self.assertEqual(self.stub.calls("/completion")[-1]["prompt"], [1, 5, 6])

    def test_tool_marker_matches_mock_contract(self) -> None:
        from swarm_inference.provider import TOOL_TOKEN_ID

        before = len(self.stub.calls("/completion"))
        step = self.engine.step(MODEL, "x", 2, tool_at_pos=2)
        self.assertEqual(step.token_id, TOOL_TOKEN_ID)
        self.assertEqual(step.token_text, "<tool:echo:2>")
        self.assertEqual(len(self.stub.calls("/completion")), before)

    def test_unknown_model_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.engine.step("other", "x", 0)

    def test_resumed_token_id_generation_matches_uninterrupted(self) -> None:
        full = [s.token_id for s in self.engine.generate_stream(MODEL, "seed text", 6)]
        head = [s.token_id for s in self.engine.generate_stream(MODEL, "seed text", 3)]
        resumed = [
            s.token_id
            for s in self.engine.generate_stream(
                MODEL, "seed text", 6, start_pos=3, prefix_tokens=head
            )
        ]
        self.assertEqual(len(full), 6)
        self.assertEqual(head, full[:3])
        self.assertEqual(resumed, full[3:])

    def test_resume_requires_prefix_length_to_match_start_pos(self) -> None:
        with self.assertRaises(ValueError):
            list(self.engine.generate_stream(MODEL, "p", 4, start_pos=2, prefix_tokens=[1]))

    def test_stream_positions_are_contiguous(self) -> None:
        steps = list(self.engine.generate_stream(MODEL, "p", 4, start_pos=1, prefix_tokens=[9]))
        self.assertEqual([s.pos for s in steps], [1, 2, 3])


# ----- KV snapshot save / restore --------------------------------------------


class SnapshotTests(StubTestCase):
    def setUp(self) -> None:
        super().setUp()
        list(self.engine.generate_stream(MODEL, "kv prompt", 3, slot_id=0))
        self.assertIn(0, self.stub.slots)
        self.expected_ids = list(self.stub.slots[0])
        self.path, self.envelope = self.engine.save_kv_snapshot(
            0, "slot0.bin", model_id=MODEL, revision=REVISION, epoch=5, pos=3
        )

    def _restore(self, **overrides: object) -> tuple[bool, str]:
        kwargs = dict(
            expected_model_id=MODEL,
            expected_revision=REVISION,
            min_epoch=5,
        )
        kwargs.update(overrides)
        return self.engine.restore_kv_snapshot(1, "slot0.bin", **kwargs)

    def _restore_calls(self) -> int:
        return len(self.stub.calls("/slots/1?action=restore"))

    def test_save_writes_file_and_envelope(self) -> None:
        self.assertTrue(self.path.is_file())
        self.assertIsInstance(self.envelope, SnapshotEnvelope)
        self.assertEqual(self.envelope.sha256, file_sha256(self.path))
        self.assertEqual(self.envelope.byte_length, self.path.stat().st_size)
        envelope_path = self.path.with_name(self.path.name + ENVELOPE_SUFFIX)
        record = json.loads(envelope_path.read_text(encoding="utf-8"))
        self.assertEqual(record["model_id"], MODEL)
        self.assertEqual(record["revision"], REVISION)
        self.assertEqual(record["epoch"], 5)
        self.assertEqual(record["pos"], 3)
        self.assertEqual(record["sha256"], self.envelope.sha256)

    def test_round_trip_restores_slot(self) -> None:
        ok, reason = self._restore()
        self.assertTrue(ok, reason)
        self.assertEqual(reason, "restored")
        self.assertEqual(self.stub.slots[1], self.expected_ids)
        self.assertEqual(self._restore_calls(), 1)

    def test_corrupted_bytes_rejected_before_server_call(self) -> None:
        data = bytearray(self.path.read_bytes())
        data[-1] ^= 0xFF
        self.path.write_bytes(bytes(data))
        ok, reason = self._restore()
        self.assertFalse(ok)
        self.assertIn("digest", reason)
        self.assertEqual(self._restore_calls(), 0)

    def test_wrong_model_id_rejected(self) -> None:
        ok, reason = self._restore(expected_model_id="other-model")
        self.assertFalse(ok)
        self.assertEqual(reason, "model_id mismatch")
        self.assertEqual(self._restore_calls(), 0)

    def test_wrong_revision_rejected(self) -> None:
        ok, reason = self._restore(expected_revision="rev-2")
        self.assertFalse(ok)
        self.assertEqual(reason, "revision mismatch")
        self.assertEqual(self._restore_calls(), 0)

    def test_stale_epoch_rejected(self) -> None:
        ok, reason = self._restore(min_epoch=6)
        self.assertFalse(ok)
        self.assertEqual(reason, "stale epoch")
        self.assertEqual(self._restore_calls(), 0)

    def test_missing_envelope_rejected(self) -> None:
        self.path.with_name(self.path.name + ENVELOPE_SUFFIX).unlink()
        ok, reason = self._restore()
        self.assertFalse(ok)
        self.assertEqual(reason, "missing envelope")
        self.assertEqual(self._restore_calls(), 0)

    def test_missing_file_rejected(self) -> None:
        self.path.unlink()
        ok, reason = self._restore()
        self.assertFalse(ok)
        self.assertEqual(reason, "missing snapshot file")
        self.assertEqual(self._restore_calls(), 0)

    def test_unsafe_filename_rejected(self) -> None:
        ok, _ = self.engine.restore_kv_snapshot(
            1, "../escape.bin",
            expected_model_id=MODEL, expected_revision=REVISION, min_epoch=0,
        )
        self.assertFalse(ok)
        with self.assertRaises(ValueError):
            self.engine.save_kv_snapshot(
                0, "sub/dir.bin", model_id=MODEL, revision=REVISION, epoch=0, pos=0
            )

    def test_save_requires_slot_dir(self) -> None:
        bare = LlamaServerEngine(self.stub.base_url, {MODEL: REVISION})
        with self.assertRaises(LlamaEngineError):
            bare.save_kv_snapshot(
                0, "x.bin", model_id=MODEL, revision=REVISION, epoch=0, pos=0
            )
        ok, reason = bare.restore_kv_snapshot(
            0, "x.bin", expected_model_id=MODEL, expected_revision=REVISION, min_epoch=0
        )
        self.assertFalse(ok)
        self.assertIn("slot_save_path", reason)


# ----- process supervisor ----------------------------------------------------


class ProcessRefusalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.model = Path(self._tmp.name) / "m.gguf"
        self.model.write_bytes(b"GGUF")

    def test_refuses_public_host(self) -> None:
        with self.assertRaises(UnsafeBindError):
            LlamaServerProcess(self.model, host="0.0.0.0")

    def test_refuses_unspecified_rpc_host(self) -> None:
        for entry in ("0.0.0.0:50052", "[::]:50052"):
            with self.subTest(entry=entry), self.assertRaises(UnsafeBindError):
                LlamaServerProcess(self.model, rpc=entry)

    def test_refuses_public_rpc_host(self) -> None:
        with self.assertRaises(UnsafeBindError):
            LlamaServerProcess(self.model, rpc="8.8.8.8:50052")

    def test_refuses_rpc_hostname_that_is_not_localhost(self) -> None:
        with self.assertRaises(UnsafeBindError):
            LlamaServerProcess(self.model, rpc=["worker.example.com:50052"])

    def test_accepts_private_rpc_peers(self) -> None:
        proc = LlamaServerProcess(self.model, rpc="100.64.0.5:50052,127.0.0.1:50053")
        cmd = proc.build_command(Path("/bin/true"), 9999)
        self.assertIn("--rpc", cmd)
        self.assertEqual(cmd[cmd.index("--rpc") + 1], "100.64.0.5:50052,127.0.0.1:50053")
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        self.assertIn("--no-webui", cmd)

    def test_rpc_port_range_checked(self) -> None:
        with self.assertRaises(ValueError):
            LlamaServerProcess(self.model, rpc="100.64.0.5:70000")

    def test_command_never_contains_public_bind(self) -> None:
        proc = LlamaServerProcess(self.model, slot_save_path=Path(self._tmp.name) / "slots")
        cmd = proc.build_command(Path("/bin/true"), 9999)
        self.assertNotIn("0.0.0.0", " ".join(cmd))
        self.assertEqual(cmd[cmd.index("--slot-save-path") + 1], str(Path(self._tmp.name) / "slots"))


def _write_fake_binary(directory: Path, body: str) -> Path:
    """Write a Python script with a shebang pointing at this interpreter."""
    path = directory / "fake-llama-server"
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


_HEALTHY_FAKE = """
import http.server, socketserver, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = b'{"status":"ok"}'
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
with socketserver.TCPServer(("127.0.0.1", port), H) as s:
    s.serve_forever()
"""

_CRASHING_FAKE = """
import sys
sys.stderr.write("error: failed to load model\\n")
sys.exit(3)
"""

_HUNG_FAKE = """
import signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
time.sleep(600)
"""


class ProcessLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.model = self.root / "m.gguf"
        self.model.write_bytes(b"GGUF")

    def test_start_polls_health_and_stop_terminates(self) -> None:
        binary = _write_fake_binary(self.root, _HEALTHY_FAKE)
        proc = LlamaServerProcess(self.model, binary=binary, slot_save_path=self.root / "slots")
        proc.start(ready_timeout_s=20.0)
        try:
            self.assertTrue(proc.is_running)
            self.assertTrue(proc.base_url.startswith("http://127.0.0.1:"))
            self.assertTrue((self.root / "slots").is_dir())
        finally:
            proc.stop()
        self.assertFalse(proc.is_running)

    def test_crash_on_start_reports_stderr(self) -> None:
        binary = _write_fake_binary(self.root, _CRASHING_FAKE)
        proc = LlamaServerProcess(self.model, binary=binary)
        with self.assertRaises(LlamaEngineError) as ctx:
            proc.start(ready_timeout_s=10.0)
        self.assertIn("failed to load model", str(ctx.exception))
        self.assertFalse(proc.is_running)

    def test_ready_timeout_stops_child(self) -> None:
        binary = _write_fake_binary(self.root, _HUNG_FAKE)
        proc = LlamaServerProcess(self.model, binary=binary)
        with self.assertRaises(LlamaEngineError) as ctx:
            proc.start(ready_timeout_s=1.0)
        self.assertIn("not healthy", str(ctx.exception))
        self.assertFalse(proc.is_running)

    def test_stop_escalates_to_kill(self) -> None:
        proc = LlamaServerProcess(self.model, binary=self.root / "unused")
        child = subprocess.Popen([sys.executable, "-c", _HUNG_FAKE])
        proc._proc = child
        proc.stop(grace_s=0.5)
        self.assertIsNotNone(child.returncode)

    def test_missing_binary_is_clear_error(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != ENV_LLAMA_SERVER}
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("shutil.which", return_value=None):
                proc = LlamaServerProcess(self.model)
                with self.assertRaises(LlamaEngineError) as ctx:
                    proc.start()
        self.assertIn("executable not found", str(ctx.exception))


# ----- opt-in live integration ----------------------------------------------


@unittest.skipUnless(
    os.environ.get("SWARM_INFERENCE_GGUF") and os.environ.get("SWARM_INFERENCE_LLAMA_SERVER"),
    "set SWARM_INFERENCE_GGUF and SWARM_INFERENCE_LLAMA_SERVER to run the live test",
)
class LiveLlamaServerTests(unittest.TestCase):
    def test_live_generation_and_kv_round_trip(self) -> None:
        model = Path(os.environ["SWARM_INFERENCE_GGUF"])
        with tempfile.TemporaryDirectory() as tmp:
            slots = Path(tmp) / "slots"
            proc = LlamaServerProcess(model, slot_save_path=slots, ctx_size=512)
            proc.start(ready_timeout_s=120.0)
            try:
                engine = LlamaServerEngine(
                    proc.base_url, {"live": file_sha256(model)}, slot_save_path=slots
                )
                steps = list(engine.generate_stream("live", "The capital of France is", 4, slot_id=0))
                self.assertEqual(len(steps), 4)
                self.assertTrue(all(isinstance(s.token_id, int) for s in steps))
                path, env = engine.save_kv_snapshot(
                    0, "live.bin", model_id="live",
                    revision=file_sha256(model), epoch=1, pos=4,
                )
                self.assertTrue(path.is_file())
                ok, reason = engine.restore_kv_snapshot(
                    0, "live.bin", expected_model_id="live",
                    expected_revision=file_sha256(model), min_epoch=1,
                )
                self.assertTrue(ok, reason)
            finally:
                proc.stop()


# ----- constructor-level slot default, scheme and URL policy -----------------


class SlotDefaultTests(StubTestCase):
    def test_constructor_slot_id_is_sent_when_no_per_call_slot(self) -> None:
        engine = LlamaServerEngine(self.stub.base_url, {MODEL: REVISION}, slot_id=2)
        engine.step(MODEL, "abc", 0)
        self.assertEqual(self.stub.calls("/completion")[-1]["id_slot"], 2)

    def test_per_call_slot_overrides_constructor_default(self) -> None:
        engine = LlamaServerEngine(self.stub.base_url, {MODEL: REVISION}, slot_id=2)
        engine.step(MODEL, "abc", 0, slot_id=5)
        self.assertEqual(self.stub.calls("/completion")[-1]["id_slot"], 5)

    def test_no_default_and_no_per_call_slot_sends_no_slot(self) -> None:
        self.engine.step(MODEL, "abc", 0)
        self.assertNotIn("id_slot", self.stub.calls("/completion")[-1])

    def test_https_base_url_is_accepted(self) -> None:
        engine = LlamaServerEngine("https://127.0.0.1:9443", {MODEL: REVISION})
        self.assertEqual(engine.base_url, "https://127.0.0.1:9443")

    def test_bad_constructor_arguments_rejected(self) -> None:
        for bad_url in ("ftp://127.0.0.1:1", "http://127.0.0.1"):
            with self.subTest(url=bad_url), self.assertRaises(ValueError):
                LlamaServerEngine(bad_url, {MODEL: REVISION})
        with self.assertRaises(ValueError):
            LlamaServerEngine(self.stub.base_url, {MODEL: REVISION}, slot_id=-1)


class LlamaUrlPolicyTests(unittest.TestCase):
    def test_accepts_local_private_and_tailscale_hosts(self) -> None:
        self.assertEqual(
            validate_llama_server_url("http://127.0.0.1:8085"), "http://127.0.0.1:8085"
        )
        self.assertEqual(
            validate_llama_server_url("https://localhost:8085"), "https://localhost:8085"
        )
        self.assertEqual(
            validate_llama_server_url("http://100.64.0.5:8085"), "http://100.64.0.5:8085"
        )
        self.assertEqual(
            validate_llama_server_url("http://192.0.2.10:8085"), "http://192.0.2.10:8085"
        )

    def test_refuses_public_and_wildcard_hosts(self) -> None:
        for url in ("http://8.8.8.8:8085", "http://0.0.0.0:8085", "http://[::]:8085",
                    "http://example.com:8085", "http://100.127.255.255.nip.io:8085"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_llama_server_url(url)


if __name__ == "__main__":
    unittest.main()
