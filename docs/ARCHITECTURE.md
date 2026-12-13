# Architecture

This document specifies the roles, deployment modes, and protocol contracts of
swarm-inference. It separates what is implemented and unit-tested from what is
specified but only partly demonstrated. See [EVIDENCE.md](EVIDENCE.md) for
measurements and [SECURITY.md](../SECURITY.md) for threats.

## 1. Logical roles

Five logical components: four network services or clients (Client, Provider Node, Stateless Gateway, and the Quorum Epoch Journal voters) plus one local SQLite component (the Idempotent Tool Sink). Three HMAC token scopes exist: `client`, `provider`, and `gateway`. Journal voters authenticate `gateway`-scoped tokens. Each component has one job.

```mermaid
flowchart LR
    C["Client<br/>submits requests<br/>receives tokens"]
    G["Stateless Gateway<br/>routes sessions<br/>no weights, no log of record"]
    P["Provider Node<br/>explicitly started<br/>serves stages or a whole model"]
    J["Quorum Epoch Journal<br/>N voters, quorum = N//2+1<br/>committed token IDs + closures"]
    S["Idempotent Tool Sink<br/>keyed by session_id, call_id<br/>executes each effect once"]

    C -->|"client token"| G
    G -->|"gateway token"| P
    G -->|"fence, commit, status"| J
    P -->|"tool calls"| S
    G -->|"tool calls"| S
```

| Role | Responsibility | Holds | Does not |
| --- | --- | --- | --- |
| **Client** | Asks for inference, receives tokens. | Client token, its own prompt. | Start a provider, load weights, open a listener, join a DHT. |
| **Provider Node** | Serves a stage or whole model, only when started on purpose. | Weights for allowed models, provider token. | Accept unauthenticated traffic in private or federated mode. |
| **Stateless Gateway** | Routes a session to providers, relays tokens, commits through the journal. | Gateway token; ephemeral session state. | Be the record of truth. Any gateway can be replaced. |
| **Quorum Epoch Journal** | Holds the committed token log and closure certificates per session. | Its own SQLite file per voter. | Serve inference. |
| **Idempotent Tool Sink** | Runs external effects at most once per `(session_id, call_id)`. | Effect results. | Decide which effects to request. |

Implementation modules that back these roles: `llama_engine.py` (`LlamaServerEngine`, a real llama-server adapter with KV slot envelopes), `qualification.py` (rolling qualification of follower replicas), `tls.py` (mTLS context builders), `verify.py` (a standalone TOPLOC-style commitment and VRF sampling model), and `incentives.py` (a standalone staking, bounty, and slashing model).

The gateway is stateless with respect to correctness. Losing a gateway loses
a connection, not a committed token.

## 2. Deployment modes

```mermaid
flowchart LR
    subgraph L["Local Offline Self Swarm"]
        L1["Client"] -->|"UDS, no auth<br/>no egress"| L2["Provider<br/>local mode"]
    end
    subgraph P["Private Isolated Network"]
        P1["Client"] -->|"HTTP on loopback/UDS, or https:// mTLS<br/>network-bound token"| P2["Gateway"]
        P2 -->|"private RPC<br/>over verified relay"| P3["Provider A"]
        P2 --> P4["Provider B"]
        P2 --> P5["Journal voters"]
    end
    subgraph F["Federated / Shared Fleet"]
        F1["Client"] --> F2["Gateway"]
        F2 --> F3["Provider, tenant X"]
        F2 --> F4["Provider, tenant Y"]
        F2 --> F5["Journal voters"]
    end
```

| Mode | Authority | Network surface | Status |
| --- | --- | --- | --- |
| **Local Offline "Self Swarm"** | None. Provider in `local` mode, egress disabled, unknown models refused. | Unix domain socket or loopback only. | Implemented. Zero-egress role separation is verified live in `tests/test_role_boundary.py` and `scripts/run_acceptance.py`. |
| **Private Isolated Network** | One `NetworkAuthority` per network (id + secret), its own bootstrap, its own credentials. | Authenticated listeners on a private interface. | Implemented, unit-tested, and verified live for isolation. Physical multi-host WAN operation is demonstrated in `data/wan/` and [EVIDENCE.md](EVIDENCE.md). |
| **Federated / Shared Fleet** | Per-tenant authority and model allowlists. | Authenticated, with explicit admission. | Specified. Not demonstrated. No public untrusted peers. |

A private topic on a public DHT is **not** an isolated network. Isolation is
the authority, the bootstrap, and the credentials, all separate.

## 3. Protocol contracts

### 3.1 Capability tokens: scopes and revocation

Tokens are `<b64url(payload)>.<b64url(signature)>`, where the payload is
canonical JSON and the signature is HMAC-SHA256 over a domain-separation
prefix plus the payload.

| Claim | Meaning |
| --- | --- |
| `v` | Token format version (currently `1`). |
| `net` | The network this token is valid in. Verification fails on any other network. |
| `jti` | Token id (32 hex characters). The unit of revocation. |
| `sub` | Who the token was issued to. |
| `role` | `client`, `provider`, or `gateway`. A token verifies only for the role it was issued for. |
| `models` | Allowlist of model ids. The wildcard `*` is used when no list is given. |
| `iat` | Issued-at time. |
| `exp` | Expiry. |

Verification checks the signature, network, role, expiry, model allowlist, and
the revocation set on every call. Revocation takes effect on the next
verification, not at expiry. Covered by `AuthTests`.

### 3.2 Quorum epoch fencing and closure certificates

Ownership of a session moves by fencing, not by a leader lease.

```mermaid
sequenceDiagram
    participant O1 as Owner epoch 1
    participant V as Voters (N)
    participant O2 as New owner
    O1->>V: commit token at pos p (epoch 1)
    V-->>O1: ack (quorum reached)
    Note over O2: owner lost, takeover begins
    O2->>V: fence, propose epoch 2
    V-->>O2: closure cert epoch 1 (closed_by, last_pos, cert_hash)
    O1->>V: commit at epoch 1
    V-->>O1: rejected, stale epoch
    O2->>V: commit at epoch 2
    V-->>O2: ack, quorum reached
```

Rules:

1. A fence proposes `max_epoch + 1` to a quorum. Each voter that accepts closes the previous epoch and writes a **closure certificate** (`epoch`, `closed_by`, `last_pos`, `cert_hash`).
2. Any later write carrying an older epoch is rejected with a stale-epoch error.
3. A commit is durable once `quorum = N // 2 + 1` voters accept it.
4. Any fencing quorum intersects any commit quorum. The longest verified prefix among fenced voters therefore contains every token that was ever acknowledged. This is the safety argument. The journal is exercised by `tests/test_landlord_free.py`, `tests/test_network_isolation.py`, `tests/test_deploy.py`, and `scripts/run_acceptance.py`. The argument itself is the design contract, and durability is also evidenced in the native runs with real process exits.

### 3.3 Disconnect semantics: `continue`, `cancel`, `pause`

A session stores a `disconnect_policy` at creation, and a `status` in
`running`, `paused`, `cancelled`, or `completed`.

| Policy | Intended behaviour when the client disconnects |
| --- | --- |
| `continue` | Keep generating and committing tokens. The client can reattach and read the committed log. |
| `pause` | Stop after the current committed token. Status becomes `paused`. A reconnecting client resumes from the last committed position. |
| `cancel` | Stop, status becomes `cancelled`. No further tool effects are issued. |

All three disconnect-to-policy transitions (`continue`, `pause`, `cancel`) are
exercised end to end in `tests/test_landlord_free.py` and
`scripts/run_acceptance.py` against real gateway, worker, and voter
subprocesses (including zero orphaned worker steps under `cancel` and frozen
compute under `pause`).

### 3.4 Durable execution without a landlord

There is no coordinator that owns a session for its lifetime. Two mechanisms
work together, with different jobs:

```mermaid
flowchart LR
    subgraph Record["Coordination log (the record)"]
        T["Committed token IDs<br/>replicated to quorum<br/>fenced by epoch"]
    end
    subgraph Accel["Distribution accelerator"]
        K["KV snapshots<br/>envelope: model_id, revision,<br/>epoch, pos, SHA-256"]
    end
    T -->|"always authoritative"| R["Resume: any gateway<br/>or provider"]
    K -->|"verified restore if envelope matches"| R
    K -.->|"on any mismatch: discard"| T
```

- **Committed token IDs are the coordination log.** They define the output. A new owner reads the longest verified prefix, fences the epoch, and continues. Any gateway or provider can reconstruct a session from this log by replaying tokens.
- **KV snapshots are accelerators.** They make resumption cheap by avoiding a prefill of the committed prefix. They are used only if the envelope matches the expected model, revision, epoch, and digest. Any mismatch discards the snapshot and replays from the token log.

The native benchmarks measured the cost difference between these paths on the pinned
Inkling target (see [EVIDENCE.md](EVIDENCE.md) §Native Inkling & SQLite benchmarks).

### 3.5 Replay budget and admission

Admission decides whether a new session may be taken on a slot. Three policies:

- `budgeted`: admit when the projected worst gap, computed from prefix length, fixed overhead, multiplier, and recovery backlog, fits the budget.
- `static`: hold reserved slots back for protected sessions.
- `shared`: admit up to the slot limit with no replay accounting.

The `budgeted` policy's arithmetic is in `swarm_inference/budget.py`; its
fitted parameters are recorded in `data/native/batch-continuity/admit-frozen.json`.

### 3.6 Slot leases

A single-coordinator slot lease fences borrowing: `reserve(ttl) → epoch`, then
`borrow(epoch)`, `yield_slot(epoch)`, and `claim(epoch)`. Operations with a
stale epoch are refused, and racing claims have one winner. Covered by `LeaseTests`.

## 4. What is not in this specification

- Transport security is partial. mTLS (`swarm_inference/tls.py`) is proven at the transport layer and on inbound provider and gateway listeners; the CLI, voter, and client wiring is still open. HyperDHT Noise E2E (`deploy/dht_tunnel.mjs`) is used for the WAN runs. Required before any internet deployment; see SECURITY.md.
- Automatic peer discovery and placement. Placement in the lab is supplied by the harness.
- Multi-tenant scheduling fairness on shared hardware.
- Large-scale open adversarial swarms beyond the 8-host WAN lab. See [PHYSICAL_HOSTS.md](PHYSICAL_HOSTS.md) for what the WAN lab did and did not test.
