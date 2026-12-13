"""Mutual-TLS helpers (stdlib ``ssl`` only).

Builds server and client ``ssl.SSLContext`` objects with TLS 1.2 as the floor,
and can generate an ephemeral CA / server / client bundle for tests through
the system ``openssl`` CLI (invoked without a shell).
"""

from __future__ import annotations

import os
import secrets
import ssl
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "TLSConfig",
    "build_server_ssl_context",
    "build_client_ssl_context",
    "generate_ephemeral_mtls_bundle",
]

_OPENSSL_TIMEOUT = 60.0
_CURVE = "prime256v1"


@dataclass
class TLSConfig:
    """File locations and policy for one side of an mTLS connection.

    Attributes:
        cert_file: PEM certificate (chain) for this side.
        key_file: PEM private key matching ``cert_file``.
        ca_file: PEM CA bundle used to verify the peer.
        require_client_cert: Server side only; demand a verified client cert.
        server_hostname: Optional name the client expects in the server cert.
    """

    cert_file: Path
    key_file: Path
    ca_file: Path
    require_client_cert: bool = True
    server_hostname: str | None = None


def build_server_ssl_context(cfg: TLSConfig) -> ssl.SSLContext:
    """Return a server-side context that presents ``cfg``'s cert.

    When ``cfg.require_client_cert`` is true, clients must present a
    certificate chaining to ``cfg.ca_file``.
    """
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=str(cfg.cert_file), keyfile=str(cfg.key_file))
    ctx.load_verify_locations(cafile=str(cfg.ca_file))
    ctx.verify_mode = ssl.CERT_REQUIRED if cfg.require_client_cert else ssl.CERT_NONE
    return ctx


def build_client_ssl_context(cfg: TLSConfig) -> ssl.SSLContext:
    """Return a client-side context that verifies the server and presents a cert."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_verify_locations(cafile=str(cfg.ca_file))
    ctx.load_cert_chain(certfile=str(cfg.cert_file), keyfile=str(cfg.key_file))
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def _openssl(*args: str) -> None:
    """Run ``openssl`` with an argv list (never through a shell)."""
    try:
        subprocess.run(
            ["openssl", *args],
            check=True,
            capture_output=True,
            timeout=_OPENSSL_TIMEOUT,
        )
    except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as exc:
        detail = ""
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            detail = ": " + exc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"openssl {args[0]} failed{detail}") from exc


def _serial() -> str:
    """Random positive serial number as hex for ``-set_serial``."""
    return "0x" + secrets.token_hex(15)


def _write_ext(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _make_ca(out: Path, name: str) -> tuple[Path, Path]:
    cert = out / f"{name}.crt"
    key = out / f"{name}.key"
    ext = out / f"{name}.ext"
    _write_ext(ext, [
        "basicConstraints=critical,CA:TRUE",
        "keyUsage=critical,keyCertSign,cRLSign",
        "subjectKeyIdentifier=hash",
    ])
    csr = out / f"{name}.csr"
    _openssl(
        "req", "-new", "-newkey", "ec",
        "-pkeyopt", f"ec_paramgen_curve:{_CURVE}", "-nodes",
        "-keyout", str(key), "-out", str(csr),
        "-subj", f"/CN=swarm-test-ca-{name}",
    )
    _openssl(
        "x509", "-req", "-in", str(csr),
        "-signkey", str(key), "-set_serial", _serial(),
        "-days", "2", "-extfile", str(ext), "-out", str(cert),
    )
    csr.unlink()
    ext.unlink()
    return cert, key


def _make_leaf(
    out: Path,
    name: str,
    ca_cert: Path,
    ca_key: Path,
    *,
    subject: str,
    usage: str,
    sans: list[str] | None,
) -> tuple[Path, Path]:
    cert = out / f"{name}.crt"
    key = out / f"{name}.key"
    csr = out / f"{name}.csr"
    ext = out / f"{name}.ext"
    lines = [
        "basicConstraints=critical,CA:FALSE",
        "keyUsage=critical,digitalSignature,keyEncipherment",
        f"extendedKeyUsage={usage}",
        "authorityKeyIdentifier=keyid,issuer",
    ]
    if sans:
        lines.append("subjectAltName=" + ",".join(sans))
    _write_ext(ext, lines)
    _openssl(
        "req", "-new", "-newkey", "ec",
        "-pkeyopt", f"ec_paramgen_curve:{_CURVE}", "-nodes",
        "-keyout", str(key), "-out", str(csr), "-subj", f"/CN={subject}",
    )
    _openssl(
        "x509", "-req", "-in", str(csr),
        "-CA", str(ca_cert), "-CAkey", str(ca_key),
        "-set_serial", _serial(), "-days", "2",
        "-extfile", str(ext), "-out", str(cert),
    )
    csr.unlink()
    ext.unlink()
    return cert, key


def generate_ephemeral_mtls_bundle(
    out_dir: str | Path,
    *,
    common_name: str = "localhost",
    san_ips: tuple[str, ...] = ("127.0.0.1",),
    san_dns: tuple[str, ...] = ("localhost",),
) -> dict[str, Path]:
    """Create a fresh CA plus server and client certificates in ``out_dir``.

    Every ``.key`` file is chmod'ed to ``0600``. Intended for tests and local
    experiments; the certificates are valid for two days.

    Returns:
        Mapping with keys ``ca_cert``, ``ca_key``, ``server_cert``,
        ``server_key``, ``client_cert``, ``client_key``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sans = [f"IP:{ip}" for ip in san_ips] + [f"DNS:{dns}" for dns in san_dns]
    ca_cert, ca_key = _make_ca(out, "ca")
    server_cert, server_key = _make_leaf(
        out, "server", ca_cert, ca_key,
        subject=common_name, usage="serverAuth", sans=sans or None,
    )
    client_cert, client_key = _make_leaf(
        out, "client", ca_cert, ca_key,
        subject="swarm-client", usage="clientAuth", sans=None,
    )
    for key in (ca_key, server_key, client_key):
        os.chmod(key, 0o600)
    return {
        "ca_cert": ca_cert,
        "ca_key": ca_key,
        "server_cert": server_cert,
        "server_key": server_key,
        "client_cert": client_cert,
        "client_key": client_key,
    }
