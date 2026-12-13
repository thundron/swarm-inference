# Security

swarm-inference is a research prototype. Do not run it on a network you do not
fully control.

## Reporting a vulnerability

Do not open a public issue. Report privately to **la@thundron.dev** or via the
repository's private security advisory feature. Include the commit, the mode
(`local`, `private`, or `federated`), and a minimal reproduction.

## Network binding

- Listeners bind to loopback (`127.0.0.1`) or a Unix socket by default.
- Bind a private interface only on explicitly started nodes, behind a firewall.
- Never expose `ggml-rpc`, worker, or voter ports publicly.
- `local` mode has no authentication and must never listen publicly.

## Role boundaries

- Three token scopes: `client`, `provider`, and `gateway`. Journal voters authenticate `gateway`-scoped tokens.
- `private` and `federated` modes require a network authority (id and secret).
- Tokens are HMAC-signed, role-bound, network-bound, model-scoped, and expiring.
- Revocation takes effect on the next verification.
- Mutual TLS is proven at the transport layer and on inbound provider and
  gateway listeners (`swarm_inference/tls.py`, `CERT_REQUIRED`, TLS 1.2+). The
  CLI, voter, and client mTLS wiring is still open. Plain HTTP is for loopback
  and Unix sockets only. WAN runs use HyperDHT Noise end-to-end encryption
  (`deploy/dht_tunnel.mjs`) instead.
- Requesting inference never starts a provider or loads weights.

## Isolation and integrity

- Separate networks need distinct authorities, bootstraps, and credentials.
  A topic name on a public DHT is not isolation.
- KV snapshots are verified before restore; on failure, replay from the
  committed token IDs, which are authoritative.
- Tool effects are idempotent per `(session_id, call_id)`.

## Not covered

Untrusted public peers, Sybil attacks, traffic analysis, hardware side
channels, rate limiting, and network-secret rotation. `verify.py` and
`incentives.py` are standalone local protocol models, not a live adversarial
network. No external audit has been performed.
