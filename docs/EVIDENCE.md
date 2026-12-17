# Evidence ledger

This ledger records what was measured, on what, and what it does not show.
It is organised in four layers that must not be pooled:

| Layer | Environment | Clock |
| --- | --- | --- |
| **Emulated** | Docker containers with `tc netem` shaping, TinyStories 260K, FP32 NumPy | Wall clock inside one host, emulated RTT |
| **Native** | One Apple M4 Max, native runtimes, etcd and SQLite | Wall clock on one host, real processes |
| **Multi-process** | Multi-process acceptance tests and driver | Verified live via `tests/` + `scripts/run_acceptance.py` (wall clock on one host, real OS subprocesses) |
| **WAN** | Physical hosts on three continents, public HyperDHT | Wall clock across real networks |

Single-host timings are observations of a specific configuration. They are not
latency distributions, deployment SLOs, or predictions for a larger model.

**Provenance.** Numbers marked **verified** were recomputed from the curated
files in `data/` by `python3 -m lab.summarize` in this repository, or read
directly from those files. Numbers marked **reported** come from recorded lab
runs whose raw files are not vendored here; they are stated for context and
should be reproduced before being cited as results.

---

## Emulated Docker/netem benchmarks, TinyStories 260K (verified)

Model: real trained TinyStories 260K checkpoint, five grouped-query blocks,
64-dimensional hidden state, FP32 NumPy. Every trial is checked against the
unsharded greedy reference, token by token.

### 1.1 RTT sweep and route locality

`data/emulated/8-peers.json`, `data/emulated/24-peers.json`.

| Setup | Route | Nominal RTT | Decode tok/s | TTFT (ms) |
| --- | --- | --- | --- | --- |
| 8 peers, 2 stages | whole model, local | none | 3,604 | 0.40 |
| 8 peers, 2 stages | p0,p1 | 0 ms | 1,869 | 0.75 |
| 8 peers, 2 stages | p2,p3 | 0 ms | 2,935 | 2.52 |
| 8 peers, 2 stages | p0,p1 | 50 ms | 18.5 | 56 |
| 8 peers, 2 stages | p0,p1 | 200 ms | 4.86 | 208 |
| 24 peers, 3 stages | whole model, local | none | 3,154 | 0.82 |
| 24 peers, 3 stages | **slow route** p0,p1,p2 | 200 ms | **2.47** | 421 |
| 24 peers, 3 stages | **fast route** p3,p4,p5 | 200 ms | **23.33** | 42 |

At 200 ms nominal RTT, the same 24-peer pool gives **9.5×** more decode
throughput when the three-stage route is made of nearby peers instead of
distant ones. The fast group was preplaced by the harness; it was not chosen by
a scheduler. The curated file holds one route trial per condition.

### 1.2 Speculative decoding across a fixed stage boundary

`data/emulated/spec-fixed-route.json`. Two peers, 40 tokens, two repetitions.
The drafter is a pruned three-block model, not an oracle. Every run reproduces
the greedy stream.

| RTT | k = 0 (greedy) | k = 2 | k = 4 | k = 8 |
| --- | --- | --- | --- | --- |
| 0 ms | **1,386** tok/s | 622 | 494 | 318 |
| 50 ms | 17.7 | 24.2 | 24.9 | 25.1 |
| 200 ms | 4.82 | 6.89 | 7.13 | **7.28 (+51%)** |

- At 200 ms, speculation raises throughput by **+51%** at k = 8.
- At 0 ms, speculation makes throughput **2.2–4.4× lower** across k = 2–8, because verification and drafting cost more than the saved round trips.
- Acceptance at k = 8 is 8.4% of drafted tokens (1.56 committed per call).

### 1.3 Live KV migration

`data/emulated/live-migration.json` (6 peers, 64 tokens, two repetitions per cell).
Worst inter-token gap per policy in the long-context scenario:

| Policy | Worst gap (ms) | Switched | Freeze (ms) |
| --- | --- | --- | --- |
| stay (no move) | 207 | no | — |
| force (immediate handoff) | **39** | yes | 35 |
| abort (cut-over aborted) | 225 | aborted | 19 |
| adapt (threshold policy) | 1,027 | yes | **1,024** |

The adaptive policy's switch paid a one-second freeze in this run. That is a
negative result: an adaptive trigger without a pre-staged standby can cost more
than staying put.

### 1.4 Prefix copy, reuse, and cut-over

`data/emulated/cutover-5.json` (five repetitions, 384-token context, long scenario).
Worst inter-token gap, median:

| Policy | Worst gap (ms) | Notes |
| --- | --- | --- |
| stop-and-copy | 1,652 | full KV copy while the stream is frozen |
| prefix | 831 | committed prefix copied in background; delta at switch |
| **reuse** | **211** | background prefix persisted on standby and reused at cut-over |
| decide | 1,446 | chooses between wait and full send; **worse than reuse in 5/5 pairs** |

Reuse beats prefix copy in **5 of 5** paired repetitions (median saving 621 ms).
Stop-and-copy → reuse is **1,652 ms → 211 ms** on the worst gap, which is the
headline cut-over result for this lab. A forced abort (`cutfail`) returned to
the primary in 5 of 5 repetitions, with a 411 ms worst gap.

Context sweep (`data/emulated/prefix-handoff.json`, worst gap in long scenario):
stop-and-copy 1,135 / 1,437 / 1,654 ms and prefix copy 822 / 823 / 825 ms at
1 / 128 / 384 context tokens.

### Emulated benchmark boundaries

Tiny model, 256-byte activations, short prompts. These isolate communication
latency. Do not use the CPU tok/s or wire byte counts to forecast a large
model's throughput. No NAT, TLS, relays, churn, or concurrent foreground load.

---

## Native Inkling & SQLite benchmarks, single M4 Max (verified unless marked)

Pinned Inkling target (Q8) with a BF16 optional drafter, from
`data/native/batch-continuity/` (verified with `lab.summarize`), and a
replicated-journal and sink suite (`data/native/*.json`). Listeners are on
loopback. The instrumented runtime is built from the patch in
`patches/inkling_rpc_banded.patch` and is not safe to expose.

### 2.1 Checkpoint restore vs. replay (state economics)

`state.json`, one run per row, 64 / 512 / 1,536 positions. All rows reproduce the greedy tokens.

| Positions | Replay prompt (ms) | Prefix prompt (ms) | Restore prompt (ms) | Replay 8 tokens (s) | Restore 8 tokens (s) | KV snapshot size |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 528 | 300 | 87 | 0.93 | 0.45 | 30.1 MB |
| 512 | 1,906 | 308 | 81 | 2.34 | 0.39 | 191.6 MB |
| 1,536 | **5,768** | 284 | **83** | 6.09 | 0.39 | 564.6 MB |

Restore is ~70× faster than replay on prompt processing at 1,536 positions.
### 2.2 Stage split calibration

`calibration.json`, three repetitions. Whole-model TTFT at 64 / 512 / 1,536
positions: 0.28 / 0.99 / 3.15 s, decode 0.033 s/token. Split rows (labelled
`31` for 3:1 and `11` for 1:1) at 1,536 positions: 3.46 s and 4.65 s, decode
0.046 and 0.054 s/token.

### 2.3 Route split: 3:1 vs 1:1

`links.json` is an impairment sweep: 24 runs, 3 repetitions per cell, with
rate limits (0 / 150 / 65 / 90 Mbit/s) and per-chunk delays on the forwarding link.

- Under the same tokens (identical IDs in both ratios), the **3:1 split runs faster** at every impairment level. Unimpaired: 0.72 s vs 0.88–1.11 s wall, the summary's clean run: 0.92 s vs 1.50 s.
- **RPC bytes.** The wire counters `[request, response]` total **276.5 MB** for 1:1 and **88.8 MB** for 3:1, i.e. **~3.1× fewer RPC bytes, 88.8 MB vs 276.5 MB**.

### 2.4 Replay-budgeted admission under failure

`admission.json`: 20 held-out trace blocks × three policies × {healthy, loss},
each block offering 2 arrivals per policy (40 offered per policy and state).
Deadline = worst post-start gap ≤ 2 s with all 12 tokens delivered.

| Policy | Healthy: timely / offered | Loss: timely / offered | Loss: refused |
| --- | --- | --- | --- |
| **budgeted** | 23 / 40 | **23 / 40** | 17 |
| static | 20 / 40 | 13 / 40 | 20 |
| shared | 40 / 40 | 20 / 40 | 0 |

Under loss, budgeted admission delivers **23 timely** where static reservation
delivers **13** and shared admission delivers **20**. Budgeted admission
refuses 17 protected requests up front rather than admitting them late. That is
the designed trade-off, and it is the only refusal class measured in this experiment.

Fitted parameters (`admit-frozen.json`, seed 19000): fixed overhead 0.15 s,
multiplier 1.25, decode 0.033 s/token, TTFT interpolated across prefix length
from the isolated whole-model calibration. The admission oracle never chooses
admission; the harness controls faults.

### 2.5 Rebuild after a second fault: immediate vs gated vs drain

`rebuild.json`, three repetitions per cell (18 two-loss physical-process tests).

| Policy | Onset | First gap (s) | Ready (s) | Worst resident gap (s) |
| --- | --- | --- | --- | --- |
| immediate | after | 1.30 | 1.93 | 1.02 |
| gated | after | 1.29 | 3.66 | 1.02 |
| drain | after | 1.31 | 7.36 | 1.03 |
| gated | during | 1.53 | 3.87 | 1.23 |
| immediate | during | censored | 1.89 | 0.10 |
| drain | during | 1.36 | 8.14 | 1.07 |

"Censored" means the first intermediate gap did not complete under the
rebuild, so no value is reported. The gated policy starts rebuild after 12
survivor tokens. Drain waits for resident work to finish. These are conditional
second-fault tests, not equal-time random hazards.

The recorded headline for sharded worker loss is **0.65 s to the first new
token vs 15.84 s for spare rebuild** (**reported**; not reproduced from the
vendored files above).

### 2.6 Bounded MoE expert prefetch (negative result)

`bounded-prefetch.json`. Prefetch of routed experts was predicted from the prior
trace and read from the real GGUF file. Of **16** prefetches, **4** were useful
and **12** were wasted. Misses and evictions rose compared with no prefetch
(misses 196 / 165 → 204 / 169; evictions 345 → 373). Keep the prefetch path disabled unless a new predictor beats this.

### 2.7 Memory pressure

`pressure.json`, three repetitions. Worst recovery gap (seconds, `gap` field; `after_signal` is `0.38 / 0.11 / 0.90 s`):
always-release 0.55, never-release 0.43, drop-on-pressure 1.22. Neighbour gap:
0.20, 0.07, 0.77. Dropping state under pressure stalls neighbours. Releasing
always is not better than never in this trace.

### 2.8 Churn soak

`soak.json`, `soak-final.json`: 12 rebuild/kill cycles, grammar-constrained
external effects through the idempotent sink.

- **24 deliveries → 12 effects, 0 duplicate effects.** Each cycle redelivers the
  same call; the sink returns the stored result.
- Gap after each previous loss: about 3.1 s. Load-and-qualify: about 1.6 s.
- Accelerated repeated faults, not natural long-duration churn.

### 2.9 Snapshot envelope negatives

`snapshot-negative.json`: six corrupted or mismatched caches (epoch, revision,
runtime, layout, input-token digest, state digest) — **6 of 6 rejected**.
This is an integrity and compatibility check, not authentication of the author.

### 2.10 Cold artifacts and first token

`cold-selection.json`, five repetitions per case.

| Case | First token (ms) | Behaviour |
| --- | --- | --- |
| cold, two seeders | 7.4 | fetched 1.21 MB |
| one seed lost mid-transfer | 11.5 | range supplied by the surviving seed |
| disk-warm | 2.2 | no fetch |
| no seed | — | first token withheld; decision in 0.5 ms |
| rare stage evicted | — | first token withheld |

These are tiny loopback artifacts. They are not estimates for multi-GiB downloads,
and they do not authenticate the publisher.

### 2.11 Failure detection

`detector-wire.json`: 30 loopback trials (90 sessions), 96 committed positions per trial.

- A one-miss threshold detects a vanished worker in about 39 ms (worst gap); a three-miss threshold in about 104 ms.
- A flapping worker with threshold 1 produces 3 stale commits and 0 duplicates; with threshold 3, 0 stale and 21 duplicates. Neither setting dominates.
- SQLite fences the commit sink. All traces contain exactly 32 positions per session.
- Does not solve asynchronous failure detection or long partitions.

### 2.12 Durable commit under coordinator loss

`durable-faults.json`: 3 policies (sync, batch-4, client) × 12 fault points × 2 loss scopes (72 trials; 24 for sync). A fault point is one of four injection events (`before_send`, `before_commit`, `before_ack`, `after_ack`) at cut position 8, 10 or 11. Loss scopes are zone, and zone plus client. Real coordinator process exits.

| Policy | Lost acknowledged tokens (zone) | Lost (zone + client) | Mean per-token cost at 30 ms RTT |
| --- | --- | --- | --- |
| sync per token | **0** | **0** | 37 ms |
| batch of four | 0 | 15 (max 3 per trial) | 9.5 ms |
| client-side only | 0 | 122 (max 12 per trial) | 0.3 ms |

Only the synchronous policy has zero acknowledged loss. Client-side-only
durability is cheap and loses tokens under combined loss. Acknowledgement
after durable insert models client deduplication, not exactly-once network delivery.

---

## Multi-process live failover & acceptance (verified live, single host)

Implemented in `swarm_inference/{transport,journal,provider,gateway,client,cli}.py`
and verified by 20 real-socket / real-subprocess tests (`tests/test_role_boundary.py`,
`tests/test_network_isolation.py`, `tests/test_landlord_free.py`) plus the
26-check live acceptance driver (`python3 scripts/run_acceptance.py`):

1. **Role boundary & offline self-swarm (`test_role_boundary.py`):**
   - Pure `InferenceClient` holds zero model weights, opens **0 listening sockets** (`lsof` verified), and makes **0 external connections**.
   - Local offline `"self swarm"` provider serves identical tokens over Unix-domain sockets and loopback HTTP (`0.25 ms` UDS median vs `0.38 ms` HTTP median over 20 requests); missing models return explicit `404 weights_unavailable (offline: true)` without downloading or falling back remotely.
   - Closing the client does not stop the provider; stopping a local provider does not prevent the client from switching to another endpoint.
2. **Private network isolation & revocation (`test_network_isolation.py`):**
   - Two independent private networks (`alpha`, `beta`) simultaneously serve the same model alias (`inkling-mini`) with separate authorities, voters, providers, and gateways.
   - Cross-network tokens are rejected (`401`); client tokens cannot invoke provider/admin routes or enumerate peers; unauthenticated callers cannot probe loaded model aliases on private providers (`401` before model lookup); model-scoped tokens are rejected for other aliases (`403`); live revocation immediately blocks both new sessions and resumes (`401`).
3. **Landlord-free multi-gateway failover (`test_landlord_free.py`):**
   - 3 independent SQLite-backed `JournalVoterServer` subprocesses (quorum = 2), 2 provider subprocesses, 2 stateless gateway subprocesses, and 1 shared `IdempotentToolSink`.
   - Client starts a protected 20-token session with a deterministic tool call at position 6 (`disconnect_policy="continue"`), closes at token 8, then **Worker 1, Gateway 1, and Voter 1 are all `SIGKILL`ed**.
   - A fresh `InferenceClient` reconnects to **Gateway 2**, which fences the session at **epoch 2** with quorum closure certificates and resumes cleanly (`~8.3 ms` resume time): `20/20` tokens matching the deterministic reference, **0 replaced acknowledged tokens**, **0 duplicates**, **exactly 1 tool effect**.
   - Stale-owner epoch commits from Gateway 1 are rejected (`StaleEpochError` / `409`).
   - Killing 2 of 3 voters yields an explicit `503 quorum_unavailable` refusal (never split-brain); restarting 1 voter restores quorum.
   - `disconnect_policy="cancel"` stops worker compute with **0 orphaned steps**; `disconnect_policy="pause"` freezes compute until explicit resume.

4. **Interactive live native `Gemma 2 9B` failover on `llama.cpp b13199` (`305f2a129`) + mTLS + Untrusted-Peer Protocol.** This is an interactive live run; its raw log is not vendored in `data/`. The physical WAN Gemma 2 9B failover is vendored in `data/wan/` (see the WAN evaluation below).
   - Wired real `LlamaServerEngine` (`swarm_inference/llama_engine.py`) into `ProviderNode` + `SwarmGateway` with exact committed `generated_token_ids` handoff: killing `llama-server` #1, Provider #1, Gateway #1, and Voter #0 at token 5 resumed on Gateway #2 + `llama-server` #2 (`epoch=2`) in **`133.5 ms` to first resumed token** (`890.7 ms` total for remaining 7 tokens), producing **`12/12` exact token-ID match** against the uninterrupted Metal reference (`0` replaced, `0` duplicates).
   - Mutual TLS (`swarm_inference/tls.py`, `tests/test_tls_transport.py`): verified `https://` JSON + NDJSON streaming with TLS 1.2+ and `CERT_REQUIRED`; untrusted and missing client certificates rejected at handshake without affecting healthy sessions. Scope: proven at the transport layer and on inbound provider and gateway listeners. CLI, voter, and client wiring for mTLS is still open.
   - Untrusted-peer verification & incentives (`swarm_inference/verify.py`, `swarm_inference/incentives.py`, `tests/test_untrusted_peers.py`): compact `339 B` per-32-token batch commitments tolerate cross-GPU FP drift (`±0.02`), catch spoofing/truncation/precision-collapse with verifiable fraud proofs, slash provider + web-of-trust voucher stake, and pay standby protection bounties strictly when `was_qualified=True`.

### Multi-process boundaries

- The multi-process suite runs on **one physical host** (loopback TCP/mTLS + Unix-domain sockets). Cross-gateway revocation currently syncs via a shared revocation file. Physical multi-host and three-continent execution is documented below in the **WAN evaluation**.
- Note on upstream `llama.cpp b13199`: upstream `master` (`305f2a129`) now natively includes `LLM_ARCH_INKLING2` / `LLM_ARCH_INKLING2_LOOP` and `ggml_backend_rpc_device_supports_op_prefetch`; older pre-merge Unsloth Inkling GGUF snapshots use a different tensor naming scheme and require either a matching GGUF conversion or the pinned release runtime.

---

## Physical multi-host & 3-continent WAN evaluation (verified live, public HyperDHT)

Sanitized JSON reports live in `data/wan/` (`wan_low_power_swarm.json`, `wan_high_power_swarm.json`, `multiregion_3continent_swarm.json`). All WAN traffic runs over public HyperDHT (Noise E2E encrypted via `deploy/dht_tunnel.mjs`, zero VPN, zero open inbound service ports).

### 4.1 Two-host heterogeneous GPU link (Apple M4 Max Metal `arm64` <-> Google Colab NVIDIA Tesla T4 CUDA `x86_64`)

Identical `Gemma 2 9B Q4_K_M` GGUF on both machines (verified matching SHA-256 `13b2a7b4...`), measured gateway RTT `p50 = 395.4–398.7 ms`, 241-token technical prompt:

| Topology | Low Power Mac | High Power Mac | Notes |
| --- | ---: | ---: | --- |
| Direct local Metal (128 tok, no voters) | `7.73 tok/s` | `17.28 tok/s` | `2.24×` compute speedup |
| Locality-aligned Mac Metal (3 local voters, 128 tok) | `7.70 tok/s` | `16.53 tok/s` | `0.4%` / `4.3%` durable quorum overhead |
| Locality-aligned Colab T4 streamed over WAN (128 tok) | `6.14 tok/s` | `6.56 tok/s` | Local Colab voters, zero per-token WAN stalls |
| Cross-WAN split quorum (2 Colab WAN voters, 24 tok) | `0.99 tok/s` | `1.04 tok/s` | `7.8×` / `15.9×` synchronous cross-WAN quorum tax |
| Live `SIGKILL` failover (all 7 Mac procs at tok 12/48 -> Colab CUDA) | `1,274.0 ms` 1st tok | `958.6 ms` 1st tok | `epoch 2`, `48/48` contiguous, `0` replaced, `0` dup, `12/12` prefix exact |

- **Cross-architecture determinism:** Greedy (`T=0`) Metal vs. CUDA matched `24/24` on two of three short prompts (diverging at pos `17` on the third) and diverged at **position `18` of `128`** on the 241-token prompt under **both** Low Power and High Power Mac profiles (deterministic backend floating-point divergence, not thermal jitter). After live failover at token 12, epoch-2 CUDA preserved all 12 epoch-1 Metal tokens unchanged and matched the CUDA reference identically from pos 18 onward.
- **Real `llama-server` KV slot snapshot (369 active tokens in a pre-allocated `ctx=2048` buffer):** `2,045,280,072 B` (`2.05 GB`) vs. `512 B` committed output token log (`1.48 KB` with prompt IDs); excluded from Paper 1's per-session KV ratios because `llama-server` dumps the full pre-allocated context buffer regardless of active length. Accepted on Metal runtime pin and rejected on Colab CUDA pin (`revision mismatch`).

### 4.2 Three-continent placement matrix (8 physical hosts: Mac EU + 6 GCP VMs in Frankfurt, South Carolina, Tokyo + Colab T4)

241-token prompt, High Power Mac M4 Max Metal + Colab Tesla T4 CUDA + 2 VMs each in `europe-west3-a` (Frankfurt), `us-east1-b` (South Carolina), and `asia-northeast1-a` (Tokyo):

- **Quorum reach on High Power Metal:** `15.95 tok/s` (same-host) → `3.57 tok/s` (EU Frankfurt DHT) → `2.48 tok/s` (EU1 cloud gateway) → `1.13 tok/s` (US South Carolina DHT) → `0.64 tok/s` (3-continent `[EU1, US1, Asia1]` DHT) → `0.47 tok/s` (Asia Tokyo DHT).
- **Live 3-continent `SIGKILL` failover:** Killing all Mac processes at token 12/48 under `[EU1, US1, Asia1]` and resuming on South Carolina GW + Colab T4 CUDA fenced epoch `1 -> 2` across three continents (`6.92 s` to first resumed token under unpooled DHT dials) and completed `48/48` contiguous tokens (`12` epoch-1 Metal + `36` epoch-2 CUDA, `0` replaced, `0` duplicates, `12/12` prefix match).
- **Transport-pooling discovery (negative result):** Unpooled one-shot HTTP/1.1 voter dials over public HyperDHT behind GCP NAT cost `314–360 ms` intra-zone in US and Asia, holding even same-region US/Asia gateways to `1.09–1.10 tok/s`. Keeping the EU client on a single persistent HyperDHT NDJSON stream while moving Asia's voters on the zero-compute deterministic provider onto same-region VPC TCP raised throughput **25×** (`1.10 -> 27.79 tok/s`), while EU and US VPC controls reached `33.11` and `34.27 tok/s` (the US unpooled `1.09 tok/s` row ran the real Colab T4 model; pooled HyperDHT voter streams were not measured). Leaving the US gateway's Colab provider call unpooled over DHT stayed at `1.76 tok/s`.

---

## What is not yet proven

- **Large-scale churning internet swarm.** The WAN evaluation tested 8 physical hosts across 3 continents rather than hundreds of churning consumer peers.
- **Pooled / parallel voter RPCs.** Gateways currently issue voter commits sequentially over unpooled HTTP/1.1 connections; persistent multiplexed streams and majority-first parallel fan-out are future engineering work directly motivated by the WAN evaluation.
- **No live economic / adversarial public network.** `verify.py` and `incentives.py` are verified local protocol & expected-value models, not a live adversarial public network.
- **No production SLO.** Deadline results come from small fixed traces (20 paired blocks, 2 offered arrivals per policy per state, 12 tokens per session).
- **No energy or cost claim.** GPU joule counters are system-wide and are not attributable to processes.
- **No automatic placement.** Fast and slow groups were preplaced by the harness.

## Reproduce

From the repository root, the verified numbers in this document come from:

```sh
python3 -m unittest discover -s tests -v   # 275 offline (+1 opt-in live GGUF) stdlib + multi-process tests
python3 scripts/run_acceptance.py          # 26-check live multi-process acceptance suite
python3 -m lab.summarize                   # verified emulated and native tables and checks
```

Reproducing emulated timings requires Docker with `sch_netem`, and the native runs require the pinned runtime and model files; see
`python3 -m lab.runner --help` and [PHYSICAL_HOSTS.md](PHYSICAL_HOSTS.md) for the
pinning rules.
