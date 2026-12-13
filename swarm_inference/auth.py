"""Scoped HMAC-SHA256 capability tokens for swarm roles.

Tokens separate the ``client``, ``provider`` and ``gateway`` roles per
``network_id``. A token is ``<b64url(payload)>.<b64url(signature)>`` where the
payload is canonical JSON and the signature is an HMAC-SHA256 over a domain
separation prefix plus the payload bytes.

This module uses only the Python standard library.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import re
import secrets
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

__all__ = [
    "ROLE_CLIENT",
    "ROLE_PROVIDER",
    "ROLE_GATEWAY",
    "VALID_ROLES",
    "TOKEN_VERSION",
    "WILDCARD_MODEL",
    "TokenError",
    "NetworkAuthority",
    "parse_unverified_claims",
]

ROLE_CLIENT = "client"
ROLE_PROVIDER = "provider"
ROLE_GATEWAY = "gateway"
VALID_ROLES = frozenset({ROLE_CLIENT, ROLE_PROVIDER, ROLE_GATEWAY})

TOKEN_VERSION = 1
WILDCARD_MODEL = "*"

_SIGNING_PREFIX = b"swarm-inference-auth/v1\n"
_JTI_PATTERN = re.compile(r"[0-9a-f]{32}")
_JTI_BYTES = 16
_SECRET_BYTES = 32


class TokenError(PermissionError):
    """Raised when a capability token is malformed, forged, expired or unauthorized."""


def _b64encode(raw: bytes) -> str:
    """Encode bytes as unpadded base64url text."""
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    """Decode unpadded base64url text.

    Raises:
        ValueError: If the text is not valid base64url.
    """
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode((text + padding).encode("ascii"))


def _canonical_json(claims: dict[str, Any]) -> bytes:
    """Serialize claims deterministically so signatures are reproducible."""
    return json.dumps(claims, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _is_finite_number(value: Any) -> bool:
    """Return True for finite real numbers that are not booleans."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


class NetworkAuthority:
    """Issues, verifies and revokes capability tokens for one network.

    Args:
        network_id: Non-empty identifier of the private network. Tokens issued
            for one network are rejected by authorities of another network.
        secret: HMAC key. When omitted, 32 random bytes are generated.
        clock: Callable returning the current time in seconds. Injectable for
            deterministic expiry testing.

    Raises:
        ValueError: If ``network_id`` is empty or ``secret`` is empty.
    """

    def __init__(
        self,
        network_id: str,
        secret: bytes | None = None,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not isinstance(network_id, str) or not network_id:
            raise ValueError("network_id must be a non-empty string")
        if secret is None:
            secret = secrets.token_bytes(_SECRET_BYTES)
        if not isinstance(secret, (bytes, bytearray)) or not secret:
            raise ValueError("secret must be non-empty bytes")
        self.network_id = network_id
        self._secret = bytes(secret)
        self._clock = clock
        self._revoked: set[str] = set()
        self._lock = threading.Lock()

    def _sign(self, payload: bytes) -> bytes:
        """Return the HMAC-SHA256 signature over the domain-separated payload."""
        return hmac.new(
            self._secret, _SIGNING_PREFIX + payload, hashlib.sha256
        ).digest()

    def issue_token(
        self,
        *,
        subject: str,
        role: str,
        allowed_models: list[str] | tuple[str, ...] | None = None,
        ttl_s: float = 3600.0,
    ) -> str:
        """Issue a signed token for ``subject`` with the given ``role``.

        Args:
            subject: Non-empty principal identifier.
            role: One of ``VALID_ROLES``.
            allowed_models: Model identifiers the token may use. ``None`` grants
                the wildcard ``"*"``.
            ttl_s: Lifetime in seconds; must be finite and positive.

        Returns:
            The encoded token string.

        Raises:
            ValueError: If any argument is invalid.
        """
        if role not in VALID_ROLES:
            raise ValueError(f"unknown role: {role!r}")
        if not isinstance(subject, str) or not subject.strip():
            raise ValueError("subject must be a non-empty string")
        if not _is_finite_number(ttl_s) or ttl_s <= 0:
            raise ValueError("ttl_s must be a finite positive number")
        if allowed_models is None:
            models: list[str] = [WILDCARD_MODEL]
        else:
            models = list(allowed_models)
            if not all(isinstance(model, str) and model for model in models):
                raise ValueError("allowed_models must contain non-empty strings")
        now = float(self._clock())
        claims: dict[str, Any] = {
            "v": TOKEN_VERSION,
            "net": self.network_id,
            "jti": secrets.token_hex(_JTI_BYTES),
            "sub": subject,
            "role": role,
            "models": models,
            "iat": now,
            "exp": now + float(ttl_s),
        }
        payload = _canonical_json(claims)
        return f"{_b64encode(payload)}.{_b64encode(self._sign(payload))}"

    def _decode_signed(self, token: str) -> dict[str, Any]:
        """Verify the signature and return claims without checking time or policy.

        Raises:
            TokenError: If the token is malformed or the signature does not match.
        """
        if not isinstance(token, str):
            raise TokenError("token must be a string")
        parts = token.split(".")
        if len(parts) != 2:
            raise TokenError("malformed token")
        try:
            payload = _b64decode(parts[0])
            provided = _b64decode(parts[1])
        except ValueError:
            raise TokenError("malformed token encoding") from None
        if not hmac.compare_digest(self._sign(payload), provided):
            raise TokenError("signature mismatch")
        try:
            claims = json.loads(payload.decode("utf-8"))
        except ValueError:
            raise TokenError("malformed token payload") from None
        if not isinstance(claims, dict):
            raise TokenError("malformed token payload")
        return claims

    def verify_token(
        self,
        token: str,
        *,
        required_role: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Verify a token and return its claims.

        Args:
            token: Encoded token string.
            required_role: When given, the token role must equal it.
            model: When given, the token must allow this model.

        Returns:
            The decoded claims dictionary.

        Raises:
            TokenError: On any signature, version, network, expiry, revocation,
                role or model violation.
            ValueError: If ``required_role`` is not a valid role.
        """
        claims = self._decode_signed(token)
        if claims.get("v") != TOKEN_VERSION:
            raise TokenError("unsupported token version")
        if claims.get("net") != self.network_id:
            raise TokenError("token belongs to another network")
        expires_at = claims.get("exp")
        if not _is_finite_number(expires_at) or float(self._clock()) >= expires_at:
            raise TokenError("token expired")
        jti = claims.get("jti")
        if not isinstance(jti, str):
            raise TokenError("token has no jti")
        if self.is_revoked(jti):
            raise TokenError("token revoked")
        if required_role is not None:
            if required_role not in VALID_ROLES:
                raise ValueError(f"unknown role: {required_role!r}")
            if claims.get("role") != required_role:
                raise TokenError(
                    f"token role {claims.get('role')!r} does not match "
                    f"required role {required_role!r}"
                )
        if model is not None:
            allowed = claims.get("models")
            if not isinstance(allowed, list):
                raise TokenError("token has no model allowlist")
            if WILDCARD_MODEL not in allowed and model not in allowed:
                raise TokenError(f"token does not authorize model {model!r}")
        return claims

    def revoke(self, token_or_jti: str) -> str:
        """Revoke a token (after verifying its signature) or a raw jti.

        Args:
            token_or_jti: Either a full signed token or a 32-character lowercase
                hex jti.

        Returns:
            The revoked jti.

        Raises:
            TokenError: If a full token has an invalid signature.
            ValueError: If a raw jti is not 32 lowercase hex characters.
        """
        if not isinstance(token_or_jti, str):
            raise TypeError("token_or_jti must be a string")
        if "." in token_or_jti:
            jti = self._decode_signed(token_or_jti).get("jti")
        else:
            jti = token_or_jti
        if not isinstance(jti, str) or not _JTI_PATTERN.fullmatch(jti):
            raise ValueError("invalid jti")
        with self._lock:
            self._revoked.add(jti)
        return jti

    def is_revoked(self, jti: str) -> bool:
        """Return True if ``jti`` has been revoked."""
        with self._lock:
            return jti in self._revoked

    def export_public_verifier_config(self) -> dict[str, Any]:
        """Return non-secret verifier metadata suitable for sharing with peers."""
        with self._lock:
            revoked_count = len(self._revoked)
        return {"network_id": self.network_id, "revoked_count": revoked_count}


def parse_unverified_claims(token: str) -> dict[str, Any] | None:
    """Decode a token payload WITHOUT verifying the signature.

    This is only for inspection and logging. Never use the result for
    authorization decisions.

    Returns:
        The payload dictionary, or ``None`` if the token cannot be parsed.
    """
    if not isinstance(token, str):
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    try:
        claims = json.loads(_b64decode(parts[0]).decode("utf-8"))
    except ValueError:
        return None
    return claims if isinstance(claims, dict) else None
