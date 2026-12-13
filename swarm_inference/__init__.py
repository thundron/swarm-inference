"""Zero-dependency core primitives for distributed swarm inference.

Modules:
    auth: Scoped HMAC-SHA256 capability tokens per network role (client,
        provider, gateway).
    budget: Replay-budget arithmetic and session admission policies.
    lease: Epoch-fenced single-slot lease.
    qualification: Rolling qualification of follower replicas.
    kv_wire: Streaming KV-cache snapshot wire format with digest verification.
    sink: SQLite-backed idempotent effect sink.
    transport: HTTP, HTTPS (mTLS-capable), and Unix-domain-socket transport.
    tls: Stdlib ``ssl`` mutual-TLS context builders (TLS 1.2+, CERT_REQUIRED).
    journal: Quorum-replicated epoch journal voters and closure certificates.
    provider: Explicitly started provider node (mock or llama-server engine).
    llama_engine: ``LlamaServerEngine`` adapter over a real llama-server process.
    gateway: Stateless session gateway that fences epochs through the journal.
    client: Client-side session and resume helpers.
    cli: ``swarm-inference`` command-line entry point.
    verify: Standalone TOPLOC-style batch commitments (local protocol model).
    incentives: Standalone staking, bounty, and slashing model (local protocol model).

The runtime uses only the Python standard library. NumPy is required only by the
``lab`` benchmark package.
"""

from __future__ import annotations

from .auth import (
    ROLE_CLIENT,
    ROLE_GATEWAY,
    ROLE_PROVIDER,
    VALID_ROLES,
    NetworkAuthority,
    TokenError,
    parse_unverified_claims,
)
from .budget import ReplayBudgetAdmission, choose_borrow_limit
from .client import InferenceClient, SessionResult
from .gateway import SwarmGateway
from .incentives import IncentiveLedger, ProviderAccount
from .journal import (
    JournalVoterServer,
    QuorumUnavailableError,
    ReplicatedEpochJournal,
    StaleEpochError,
)
from .kv_wire import (
    CHUNK_BYTES,
    MAX_SNAPSHOT_BYTES,
    SnapshotEnvelope,
    export_kv_stream,
    kv_byte_size,
    relay_kv_stream,
    restore_kv_stream,
)
from .lease import SlotLease
from .llama_engine import (
    LlamaEngineError,
    LlamaServerEngine,
    LlamaServerProcess,
    LlamaTokenStep,
    discover_llama_server,
    file_sha256,
)
from .provider import DeterministicMockEngine, ProviderNode
from .qualification import check_qualification, monitor_rolling_qualification
from .sink import IdempotentToolSink
from .tls import (
    TLSConfig,
    build_client_ssl_context,
    build_server_ssl_context,
    generate_ephemeral_mtls_bundle,
)
from .transport import ThreadedEndpointServer, TransportError, parse_endpoint
from .verify import (
    BatchCommitment,
    FraudProof,
    VerificationResult,
    commit_batch,
    make_fraud_proof,
    sample_audit_indices,
    verify_batch,
    verify_fraud_proof,
)

__version__ = "0.1.0"

__all__ = [
    "ROLE_CLIENT",
    "ROLE_PROVIDER",
    "ROLE_GATEWAY",
    "VALID_ROLES",
    "NetworkAuthority",
    "TokenError",
    "parse_unverified_claims",
    "choose_borrow_limit",
    "ReplayBudgetAdmission",
    "SlotLease",
    "check_qualification",
    "monitor_rolling_qualification",
    "CHUNK_BYTES",
    "MAX_SNAPSHOT_BYTES",
    "SnapshotEnvelope",
    "kv_byte_size",
    "export_kv_stream",
    "relay_kv_stream",
    "restore_kv_stream",
    "IdempotentToolSink",
    "ThreadedEndpointServer",
    "TransportError",
    "parse_endpoint",
    "TLSConfig",
    "build_server_ssl_context",
    "build_client_ssl_context",
    "generate_ephemeral_mtls_bundle",
    "JournalVoterServer",
    "ReplicatedEpochJournal",
    "QuorumUnavailableError",
    "StaleEpochError",
    "DeterministicMockEngine",
    "ProviderNode",
    "LlamaEngineError",
    "LlamaServerEngine",
    "LlamaServerProcess",
    "LlamaTokenStep",
    "discover_llama_server",
    "file_sha256",
    "SwarmGateway",
    "InferenceClient",
    "SessionResult",
    "BatchCommitment",
    "VerificationResult",
    "FraudProof",
    "commit_batch",
    "verify_batch",
    "sample_audit_indices",
    "make_fraud_proof",
    "verify_fraud_proof",
    "ProviderAccount",
    "IncentiveLedger",
    "__version__",
]
