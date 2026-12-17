"""HTTP/1.1, HTTPS, and Unix-domain-socket transport helpers (stdlib only).

Endpoints are ``http://host:<port>``, ``https://host:<port>``, or
``unix:///abs/path.sock``. ``https://`` uses the stdlib ``ssl`` module; pass an
``ssl_context`` (for example one built by ``swarm_inference.tls``) to enable
mutual TLS with ``CERT_REQUIRED``. Without an explicit context, a default
verified client context is used. Plain HTTP is for loopback and Unix sockets.
Clients and servers behave identically over all transports.

Streaming responses use close-delimited HTTP/1.0 framing: the server writes
one JSON object per line, flushes after each, and closes the connection when
done. Non-streaming responses carry ``Content-Length``.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import socketserver
import ssl
import threading
import urllib.parse
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

__all__ = [
    "TransportError",
    "UnixHTTPConnection",
    "ThreadedEndpointServer",
    "Request",
    "Responder",
    "parse_endpoint",
    "request_json",
    "stream_ndjson",
]

_ALLOWED_METHODS = frozenset({"GET", "POST", "PUT", "DELETE"})
_MAX_BODY_BYTES = 4 * 1024 * 1024


class TransportError(OSError):
    """Raised when a remote call fails at the transport or HTTP level.

    Attributes:
        status: HTTP status when a response was received, else ``None``.
        payload: Decoded JSON error body when available, else ``None``.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.payload = payload


def parse_endpoint(endpoint: str) -> tuple[str, str, int | None]:
    """Parse an endpoint string.

    Returns:
        ``("http", host, port)`` for ``http://host:port``,
        ``("https", host, port)`` for ``https://host:port`` or
        ``("unix", abs_path, None)`` for ``unix:///abs/path``.

    Raises:
        ValueError: On a non-string, control characters, an unsupported scheme,
            or a malformed host, port or path.
    """
    if not isinstance(endpoint, str) or not endpoint:
        raise ValueError("endpoint must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in endpoint):
        raise ValueError("endpoint contains control characters")
    parts = urllib.parse.urlsplit(endpoint)
    if parts.scheme in ("http", "https"):
        host = parts.hostname
        try:
            port = parts.port
        except ValueError:
            raise ValueError(f"invalid {parts.scheme} port") from None
        if not host or port is None:
            raise ValueError(f"{parts.scheme} endpoint requires host and port")
        if parts.path not in ("", "/") or parts.query or parts.fragment:
            raise ValueError(f"{parts.scheme} endpoint must not carry a path")
        return (parts.scheme, host, port)
    if parts.scheme == "unix":
        if parts.netloc or not parts.path.startswith("/"):
            raise ValueError("unix endpoint must be unix:///absolute/path")
        if parts.query or parts.fragment:
            raise ValueError("unix endpoint must not carry query or fragment")
        return ("unix", parts.path, None)
    raise ValueError(f"unsupported endpoint scheme: {parts.scheme!r}")


class UnixHTTPConnection(http.client.HTTPConnection):
    """``HTTPConnection`` that connects to a Unix-domain socket path.

    Args:
        socket_path: Absolute filesystem path of the socket.
        timeout: Socket timeout in seconds.
    """

    def __init__(self, socket_path: str, timeout: float = 5.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        """Open an ``AF_UNIX`` stream socket to the configured path."""
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self._socket_path)
        except BaseException:
            sock.close()
            raise
        self.sock = sock


def _open(
    endpoint: str,
    timeout: float,
    ssl_context: ssl.SSLContext | None = None,
) -> http.client.HTTPConnection:
    """Create an unconnected HTTP connection for ``endpoint``.

    For ``https`` a verified default context is used when ``ssl_context`` is
    not given; certificate verification is never disabled implicitly.
    """
    scheme, target, port = parse_endpoint(endpoint)
    if scheme == "https":
        ctx = ssl_context if ssl_context is not None else ssl.create_default_context()
        return http.client.HTTPSConnection(target, port, timeout=timeout, context=ctx)
    if ssl_context is not None:
        raise ValueError("ssl_context requires an https:// endpoint")
    if scheme == "http":
        return http.client.HTTPConnection(target, port, timeout=timeout)
    return UnixHTTPConnection(target, timeout=timeout)


def _check_request(method: str, path: str) -> None:
    """Validate the method and request-target."""
    if method not in _ALLOWED_METHODS:
        raise ValueError(f"unsupported method: {method!r}")
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("path must start with '/'")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise ValueError("path contains control characters")


def _headers(body: Any, token: str | None) -> tuple[bytes | None, dict[str, str]]:
    """Build request body bytes and headers."""
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body, sort_keys=True).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(data))
    if token is not None:
        if not isinstance(token, str) or any(ord(ch) < 33 for ch in token):
            raise ValueError("token must be a printable string without spaces")
        headers["Authorization"] = f"Bearer {token}"
    return data, headers


def request_json(
    endpoint: str,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    *,
    token: str | None = None,
    timeout: float = 5.0,
    ssl_context: ssl.SSLContext | None = None,
) -> tuple[int, dict[str, Any]]:
    """Send one JSON request and return ``(status, decoded_body)``.

    Non-2xx responses are returned, not raised, so callers can inspect error
    payloads such as ``{"error": "stale_epoch"}``.

    Raises:
        TransportError: On connection failure, timeout, or a non-JSON body.
        ValueError: On invalid arguments.
    """
    _check_request(method, path)
    data, headers = _headers(body, token)
    conn = _open(endpoint, timeout, ssl_context)
    try:
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        status = resp.status
    except (OSError, http.client.HTTPException) as exc:
        raise TransportError(f"request to {endpoint} failed: {exc}") from exc
    finally:
        conn.close()
    if not raw:
        return status, {}
    try:
        payload = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise TransportError(
            f"non-JSON response from {endpoint}", status=status
        ) from None
    if not isinstance(payload, dict):
        payload = {"value": payload}
    return status, payload


def stream_ndjson(
    endpoint: str,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    *,
    token: str | None = None,
    timeout: float = 10.0,
    ssl_context: ssl.SSLContext | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield NDJSON events from a streaming endpoint as they arrive.

    Closing the generator early closes the socket, which is how a client
    simulates a disconnect.

    Raises:
        TransportError: On connection failure, a non-2xx status (``status`` and
            ``payload`` are set), or a malformed event line.
    """
    _check_request(method, path)
    data, headers = _headers(body, token)
    conn = _open(endpoint, timeout, ssl_context)
    try:
        try:
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            raise TransportError(f"request to {endpoint} failed: {exc}") from exc
        if resp.status >= 400:
            raw = resp.read()
            payload: dict[str, Any] | None = None
            try:
                decoded = json.loads(raw.decode("utf-8")) if raw else {}
                payload = decoded if isinstance(decoded, dict) else None
            except ValueError:
                payload = None
            raise TransportError(
                f"stream {method} {path} returned {resp.status}",
                status=resp.status,
                payload=payload,
            )
        while True:
            try:
                line = resp.readline()
            except (OSError, http.client.HTTPException) as exc:
                raise TransportError(f"stream from {endpoint} broke: {exc}") from exc
            if not line:
                break
            text = line.strip()
            if not text:
                continue
            try:
                event = json.loads(text.decode("utf-8"))
            except ValueError:
                raise TransportError("malformed NDJSON event") from None
            if not isinstance(event, dict):
                raise TransportError("NDJSON event must be an object")
            yield event
    finally:
        conn.close()


class Request:
    """A parsed inbound request passed to the route callable.

    Attributes:
        method: HTTP method.
        path: Request target without query string.
        query: Parsed query parameters (first value per key).
        headers: Case-insensitive header mapping.
        body: Decoded JSON object, or ``None`` when the body is empty.
        token: Bearer token from the ``Authorization`` header, if any.
    """

    def __init__(
        self,
        method: str,
        path: str,
        query: dict[str, str],
        headers: Any,
        body: dict[str, Any] | None,
        token: str | None,
    ) -> None:
        self.method = method
        self.path = path
        self.query = query
        self.headers = headers
        self.body = body
        self.token = token


class Responder:
    """Writes one response for a request. Created per request by the handler."""

    def __init__(self, handler: BaseHTTPRequestHandler) -> None:
        self._handler = handler
        self.started = False

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        """Send a complete JSON response with ``Content-Length``."""
        if self.started:
            raise RuntimeError("response already started")
        data = json.dumps(payload, sort_keys=True).encode("utf-8")
        h = self._handler
        h.send_response(status)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(data)))
        h.send_header("Connection", "close")
        h.end_headers()
        h.wfile.write(data)
        h.wfile.flush()
        self.started = True

    def begin_stream(self, status: int = 200) -> None:
        """Start a close-delimited NDJSON response."""
        if self.started:
            raise RuntimeError("response already started")
        h = self._handler
        h.send_response(status)
        h.send_header("Content-Type", "application/x-ndjson")
        h.send_header("Connection", "close")
        h.end_headers()
        h.wfile.flush()
        self.started = True

    def send_event(self, event: dict[str, Any]) -> None:
        """Write one NDJSON event and flush it immediately."""
        if not self.started:
            raise RuntimeError("begin_stream must be called first")
        line = json.dumps(event, sort_keys=True).encode("utf-8") + b"\n"
        self._handler.wfile.write(line)
        self._handler.wfile.flush()


class _Handler(BaseHTTPRequestHandler):
    """Single request handler shared by the TCP and UDS servers."""

    protocol_version = "HTTP/1.0"
    server_version = "swarm-inference/0.1"
    timeout = 5.0

    def setup(self) -> None:
        self.timeout = float(getattr(self.server, "request_timeout", self.timeout))
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Suppress default stderr access logging."""

    def address_string(self) -> str:
        """Return a printable peer name that is safe for UDS peers."""
        return "local"

    def _dispatch(self) -> None:
        responder = Responder(self)
        try:
            length_text = self.headers.get("Content-Length") or "0"
            try:
                length = int(length_text)
            except ValueError:
                responder.send_json(400, {"error": "bad_content_length"})
                return
            if length < 0 or length > _MAX_BODY_BYTES:
                responder.send_json(413, {"error": "body_too_large"})
                return
            raw = self.rfile.read(length) if length else b""
            body: dict[str, Any] | None = None
            if raw:
                try:
                    decoded = json.loads(raw.decode("utf-8"))
                except ValueError:
                    responder.send_json(400, {"error": "bad_json"})
                    return
                if not isinstance(decoded, dict):
                    responder.send_json(400, {"error": "body_must_be_object"})
                    return
                body = decoded
            target = self.path
            path, _, query_text = target.partition("?")
            query = {
                key: values[0]
                for key, values in urllib.parse.parse_qs(query_text).items()
            }
            auth = self.headers.get("Authorization") or ""
            token = auth[len("Bearer "):] if auth.startswith("Bearer ") else None
            request = Request(self.command, path, query, self.headers, body, token)
            self.server.route(request, responder)  # type: ignore[attr-defined]
            if not responder.started:
                responder.send_json(500, {"error": "no_response"})
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            return
        except Exception as exc:  # noqa: BLE001 - boundary handler
            if not responder.started:
                try:
                    responder.send_json(500, {"error": "internal", "detail": str(exc)})
                except OSError:
                    return

    def do_GET(self) -> None:  # noqa: N802
        """Handle GET requests."""
        self._dispatch()

    def do_POST(self) -> None:  # noqa: N802
        """Handle POST requests."""
        self._dispatch()

    def do_DELETE(self) -> None:  # noqa: N802
        """Handle DELETE requests."""
        self._dispatch()


class _TCPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    block_on_close = False


class _TLSServer(_TCPServer):
    """TCP server that wraps each accepted socket in TLS.

    The handshake runs in ``finish_request`` (inside the per-connection thread)
    so a failed or untrusted client handshake only drops that one connection.
    """

    ssl_context: ssl.SSLContext
    handshake_timeout: float = 5.0

    def get_request(self) -> tuple[socket.socket, Any]:
        """Accept a TCP connection and wrap it without handshaking yet."""
        conn, addr = super().get_request()
        conn.settimeout(self.handshake_timeout)
        tls_conn = self.ssl_context.wrap_socket(
            conn, server_side=True, do_handshake_on_connect=False
        )
        return tls_conn, addr

    def finish_request(self, request: Any, client_address: Any) -> None:
        """Complete the handshake, then serve; drop the peer on TLS failure."""
        try:
            request.do_handshake()
        except (ssl.SSLError, OSError, ValueError):
            return
        super().finish_request(request, client_address)


class _UnixServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    block_on_close = False

    def get_request(self) -> tuple[socket.socket, Any]:
        """Accept a connection and give it a short timeout."""
        conn, _ = super().get_request()
        conn.settimeout(float(getattr(self, "request_timeout", _Handler.timeout)))
        return conn, ("local", 0)


class ThreadedEndpointServer:
    """Background HTTP server over TCP or a Unix-domain socket.

    Args:
        endpoint: ``http://127.0.0.1:<port>`` (port 0 picks a free port) or
            ``unix:///abs/path.sock``. Any existing file at a UDS path is
            replaced.
        route: Callable ``(Request, Responder) -> None`` that handles every
            request and must write exactly one response.
        request_timeout: Socket timeout for each connection in seconds.

    Raises:
        ValueError: On an invalid endpoint.
        OSError: If the address cannot be bound.
    """

    def __init__(
        self,
        endpoint: str,
        route: Callable[[Request, Responder], None],
        *,
        request_timeout: float = 5.0,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        scheme, target, port = parse_endpoint(endpoint)
        req_timeout = float(request_timeout)
        self._scheme = scheme
        self._uds_path: str | None = None
        self._thread: threading.Thread | None = None
        self._stopped = False
        if scheme == "https":
            if ssl_context is None:
                raise ValueError("https endpoint requires ssl_context")
            tls_server = _TLSServer((target, port), _Handler)
            tls_server.ssl_context = ssl_context
            tls_server.request_timeout = req_timeout
            self._server: socketserver.BaseServer = tls_server
            host, bound_port = self._server.server_address[:2]
            self._endpoint = f"https://{host}:{bound_port}"
        elif ssl_context is not None:
            raise ValueError("ssl_context requires an https:// endpoint")
        elif scheme == "http":
            tcp_server = _TCPServer((target, port), _Handler)
            tcp_server.request_timeout = req_timeout  # type: ignore[attr-defined]
            self._server = tcp_server
            host, bound_port = self._server.server_address[:2]
            self._endpoint = f"http://{host}:{bound_port}"
        else:
            if os.path.exists(target):
                os.unlink(target)
            self._uds_path = target
            uds_server = _UnixServer(target, _Handler)
            uds_server.request_timeout = req_timeout  # type: ignore[attr-defined]
            self._server = uds_server
            os.chmod(target, 0o600)
            self._endpoint = f"unix://{target}"
        self._server.route = route  # type: ignore[attr-defined]

    @property
    def endpoint(self) -> str:
        """The endpoint string clients should use, with any ephemeral port resolved."""
        return self._endpoint

    def start(self) -> None:
        """Start serving in a daemon thread. Calling it twice is an error."""
        if self._thread is not None:
            raise RuntimeError("server already started")
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="endpoint-server",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop serving, close the listening socket and unlink any UDS file.

        Safe to call more than once.
        """
        if self._stopped:
            return
        self._stopped = True
        if self._thread is not None:
            self._server.shutdown()
            self._thread.join(timeout=5.0)
        self._server.server_close()
        if self._uds_path is not None and os.path.exists(self._uds_path):
            try:
                os.unlink(self._uds_path)
            except FileNotFoundError:
                pass
