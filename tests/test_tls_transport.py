"""Mutual-TLS transport tests using ephemeral certificates."""

from __future__ import annotations

import os
import ssl
import stat
import tempfile
import unittest
from pathlib import Path

from swarm_inference.tls import (
    TLSConfig,
    build_client_ssl_context,
    build_server_ssl_context,
    generate_ephemeral_mtls_bundle,
)
from swarm_inference.transport import (
    ThreadedEndpointServer,
    TransportError,
    parse_endpoint,
    request_json,
    stream_ndjson,
)


def _route(request, responder):  # noqa: ANN001
    if request.path == "/ping":
        responder.send_json(200, {"ok": True})
    elif request.path == "/stream":
        responder.begin_stream()
        responder.send_event({"n": 1})
        responder.send_event({"n": 2})
    else:
        responder.send_json(404, {"error": "not_found"})


class MTLSTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.good = generate_ephemeral_mtls_bundle(root / "good")
        cls.bad = generate_ephemeral_mtls_bundle(root / "bad")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _server(self, server_bundle, *, require_client_cert: bool = True):  # noqa: ANN001
        cfg = TLSConfig(
            cert_file=server_bundle["server_cert"],
            key_file=server_bundle["server_key"],
            ca_file=server_bundle["ca_cert"],
            require_client_cert=require_client_cert,
        )
        srv = ThreadedEndpointServer(
            "https://127.0.0.1:0",
            _route,
            ssl_context=build_server_ssl_context(cfg),
        )
        srv.start()
        self.addCleanup(srv.stop)
        return srv

    def _client_ctx(self, bundle, *, with_cert: bool = True) -> ssl.SSLContext:  # noqa: ANN001
        cfg = TLSConfig(
            cert_file=bundle["client_cert"],
            key_file=bundle["client_key"],
            ca_file=bundle["ca_cert"],
        )
        if with_cert:
            return build_client_ssl_context(cfg)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_verify_locations(cafile=str(bundle["ca_cert"]))
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
        return ctx

    def test_private_keys_are_0600(self) -> None:
        for key in ("ca_key", "server_key", "client_key"):
            mode = stat.S_IMODE(os.stat(self.good[key]).st_mode)
            self.assertEqual(mode, 0o600, key)

    def test_valid_mtls_json_and_stream(self) -> None:
        srv = self._server(self.good)
        ctx = self._client_ctx(self.good)
        status, body = request_json(srv.endpoint, "GET", "/ping", ssl_context=ctx)
        self.assertEqual((status, body), (200, {"ok": True}))
        events = list(stream_ndjson(srv.endpoint, "GET", "/stream", ssl_context=ctx))
        self.assertEqual(events, [{"n": 1}, {"n": 2}])

    def test_untrusted_client_rejected_server_stays_healthy(self) -> None:
        srv = self._server(self.good)
        rogue = self._client_ctx(self.bad)
        with self.assertRaises(TransportError):
            request_json(srv.endpoint, "GET", "/ping", ssl_context=rogue)
        good = self._client_ctx(self.good)
        status, body = request_json(srv.endpoint, "GET", "/ping", ssl_context=good)
        self.assertEqual((status, body), (200, {"ok": True}))

    def test_missing_client_cert_rejected(self) -> None:
        srv = self._server(self.good, require_client_cert=True)
        no_cert = self._client_ctx(self.good, with_cert=False)
        with self.assertRaises(TransportError):
            request_json(srv.endpoint, "GET", "/ping", ssl_context=no_cert)

    def test_client_rejects_server_with_wrong_ca(self) -> None:
        srv = self._server(self.good)
        ctx = self._client_ctx(self.bad)
        with self.assertRaises((ssl.SSLError, TransportError)) as cm:
            request_json(srv.endpoint, "GET", "/ping", ssl_context=ctx)
        if isinstance(cm.exception, TransportError):
            self.assertIsInstance(cm.exception.__cause__, ssl.SSLError)

    def test_parse_endpoint_https(self) -> None:
        self.assertEqual(
            parse_endpoint("https://127.0.0.1:8443"), ("https", "127.0.0.1", 8443)
        )
        for bad in (
            "ftp://127.0.0.1:21",
            "https://127.0.0.1:8443/\n",
            "https://127.0.0.1:8443\x00",
            "https://127.0.0.1",
        ):
            with self.assertRaises(ValueError, msg=bad):
                parse_endpoint(bad)

    def test_https_requires_ssl_context_on_server(self) -> None:
        with self.assertRaises(ValueError):
            ThreadedEndpointServer("https://127.0.0.1:0", _route)


if __name__ == "__main__":
    unittest.main()
