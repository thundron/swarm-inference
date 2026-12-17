# swarm-inference

> **Asking a model a question should never mean joining a swarm.**
>
> **Committed token IDs are the source of truth; KV snapshots are accelerators, not the record.**

swarm-inference is a research prototype for distributed LLM inference with
explicit role separation, private-network isolation, and session continuity
that does not depend on a landlord (a single coordinator that owns the session).
A client asks for inference; it never starts a provider, loads weights, opens a
listener, or joins a DHT. Providers are started on purpose. Sessions survive
the loss of gateways, workers, and voters because the committed token log is
replicated and fenced, and KV caches are only ever an optimization that is
verified before use.

Evidence is organized in two strictly separated tiers: controlled single-host
runs (emulated, native, and multi-process) and live physical multi-host / three-continent WAN runs over
public HyperDHT (a 2-host Mac ↔ Colab run and an 8-host run across Europe, North America, and Asia). Read
the table below before the rest of this page.

<p align="center">
  <img src="docs/media/wan_multiregion_throughput.png" alt="8-host three-continent public HyperDHT throughput evaluation" width="840" />
</p>
<p align="center">
  <em>Physical 8-host evaluation over public HyperDHT (zero open inbound ports): Gemma 2 9B across Apple M4 Max Metal, Colab NVIDIA T4 CUDA, and GCP nodes in Frankfurt, South Carolina, and Tokyo, plus deterministic transport controls showing a 25× Asia throughput gain when moving voters off unpooled per-RPC DHT dials onto same-region VPC TCP (1.10 → 27.79 tok/s; EU/US VPC controls 33.11 / 34.27 tok/s).</em>
</p>

---

## What is proven vs. what remains open

| Question | Status | Where to look |
| --- | --- | --- |
| Capability tokens separate `client`, `provider`, `gateway` roles & prevent private model probing (voters authenticate `gateway` tokens) | **Proven** (unit + multi-process tests) | `tests/test_primitives.py`, `tests/test_network_isolation.py`, [SECURITY.md](SECURITY.md) |
| Client opens zero listeners & makes zero external egress in local offline "self swarm" (UDS + HTTP) | **Proven** (real process + `lsof` checks) | `tests/test_role_boundary.py`, `scripts/run_acceptance.py` |
| Two isolated private networks serving the same model alias; client-only credentials & live revocation | **Proven** (real multi-process suite) | `tests/test_network_isolation.py`, `scripts/run_acceptance.py` |
| Stale or mismatched KV snapshots are rejected (model id, revision, epoch, SHA-256) | **Proven** (unit tests + native negatives, 6/6 rejected) | `tests/test_primitives.py`, `data/native/batch-continuity/snapshot-negative.json` |
| Live KV migration / prefix copy cuts worst stream gap | **Measured** on a 6-peer Docker/`tc netem` lab (`1,652 ms → 211 ms`) | `data/emulated/cutover-5.json` |
| Speculative decoding helps only when RTT is high | **Measured** (`+51%` at 200 ms, `2.2–4.4×` slower at 0 ms) | `data/emulated/spec-fixed-route.json` |
| Replay-budgeted admission beats static and shared reservation under failure | **Measured** on native Inkling runs, 40 offered arrivals per policy under loss (`23` vs `13` vs `20` timely) | `data/native/batch-continuity/admission.json` |
| Landlord-free multi-gateway resume after worker + gateway + voter `SIGKILL`, `cancel`/`pause`/`continue`, quorum-loss refusal, and exactly-once tool effects | **Proven** (real OS subprocesses, mock engine). Live `Gemma 2 9B` on `llama.cpp b13199` (`133.5 ms` to first resumed token, `12/12` exact token-ID match) is an interactive live run, reported (live run) with raw logs not vendored. The physical WAN Gemma 2 9B failover is vendored in `data/wan/`. | `tests/test_landlord_free.py`, `tests/test_llama_engine.py`, `scripts/run_acceptance.py`, [EVIDENCE.md](docs/EVIDENCE.md) §Multi-process live failover |
| Mutual TLS (`https://` mTLS) at the transport layer, on inbound provider and gateway listeners | **Proven at the transport layer** (stdlib `ssl`, TLS 1.2+, `CERT_REQUIRED`; untrusted/missing client cert rejected without disrupting the server). CLI, voter, and client mTLS wiring is still open. | `swarm_inference/tls.py`, `swarm_inference/transport.py`, `tests/test_tls_transport.py` |
| Untrusted public peer verification (TOPLOC-inspired compact batch commitments + keyed HMAC audit sampling) & continuity-aligned incentives / slashing / Sybil analysis | **Proven as standalone local protocol models** (`339 B` per 32-token batch, cross-GPU float tolerance, spoofing caught & slashed, standby bounty gated on qualification). Not a live network. | `swarm_inference/verify.py`, `swarm_inference/incentives.py`, `tests/test_untrusted_peers.py` |
| Behaviour across **multiple physical hosts & three continents** (real public HyperDHT WAN RTT, Metal↔CUDA determinism/drift, cross-runtime KV rejection, live 3-continent `SIGKILL` failover, VPC TCP vs. unpooled overlay dials) | **Proven (WAN lab):** a complete 2-host Apple M4 Max Metal ↔ Colab NVIDIA Tesla T4 CUDA run, and a complete 8-host run (Mac EU + 6 GCP VMs in Frankfurt, South Carolina, Tokyo + Colab T4). Live Metal→CUDA failover (`958.6 ms` 1st tok 2-host; `6.92 s` 3-continent under unpooled DHT dials; `48/48` contiguous, `0` replaced), deterministic pos-18 cross-GPU drift, `2.05 GB` KV snapshot rejected on CUDA pin, `25×` Asia deterministic-provider gain (`1.10 → 27.79 tok/s` VPC TCP; EU/US VPC controls `33.11 / 34.27 tok/s`, US unpooled `1.09 tok/s` ran Colab T4). **Still open:** the static `ggml-rpc` layer split and the physical power/UPS cut. | `data/wan/`, [deploy/README.md](deploy/README.md), [PHYSICAL_HOSTS.md](docs/PHYSICAL_HOSTS.md), [EVIDENCE.md](docs/EVIDENCE.md) §Physical multi-host & 3-continent WAN |

**Provenance labels.** `verified` numbers are recomputed from `data/` by `python3 -m lab.summarize`, or read directly from those files. Some numbers are marked **reported (live run)**: they come from interactive live runs whose raw logs are not vendored in this repository. [EVIDENCE.md](docs/EVIDENCE.md) states which label applies to each figure.

---

## Quickstart

Requires Python 3.10+. No runtime dependencies; the lab needs NumPy and Docker
only for the optional benchmark runs.

```sh
# 1. Full unit & multi-process test suite (stdlib only; live llama-server test is opt-in)
python3 -m unittest discover -s tests -v

# 2. Verified benchmark summary from curated data/ JSON (stdlib only)
python3 -m lab.summarize

# 3. Live multi-process acceptance suite (26 checks, real SIGKILLs)
python3 scripts/run_acceptance.py

# 4. Offline JavaScript tests for the HyperDHT tunnel helper (Node 22+)
node --test deploy/test_dht_tunnel.mjs
```

All three Python commands run out of the box with zero third-party dependencies on
Python 3.10+. To regenerate the emulated Docker/`tc netem` benchmarks from
scratch, see `python3 -m lab.runner --help`.

### Command-line entry point

The package provides a `swarm-inference` console script (after `pip install .`), and the same entry point runs without installing as `python3 -m swarm_inference.cli`:

```sh
python3 -m swarm_inference.cli voter    --help   # journal voter (forwards args)
python3 -m swarm_inference.cli provider --help   # provider node (forwards args)
python3 -m swarm_inference.cli gateway  --help   # gateway (forwards args)
python3 -m swarm_inference.cli client health|models|start|resume|control
```

### Opt-in tests

Two tests need external artifacts and are skipped unless the environment is set:

| Variable | Purpose |
| --- | --- |
| `SWARM_INFERENCE_GGUF` | Path to a GGUF model file for the live `llama-server` test in `tests/test_llama_engine.py`. |
| `SWARM_INFERENCE_LLAMA_SERVER` | Path to a `llama-server` binary (`discover_llama_server` also searches `PATH`). Both variables must be set for the live test to run. |

```sh
SWARM_INFERENCE_GGUF=/path/to/model.gguf \
SWARM_INFERENCE_LLAMA_SERVER=/path/to/llama-server \
python3 -m unittest tests.test_llama_engine -v
```

The loopback HyperDHT integration test in `deploy/test_dht_tunnel.mjs` is also opt-in:

```sh
DHT_TUNNEL_INTEGRATION=1 NODE_PATH=/path/to/node_modules node --test deploy/test_dht_tunnel.mjs
```

---

## Key results (single physical host, plus the WAN lab)

Numbers marked **verified** are reproduced from `data/` by `python3 -m lab.summarize`.
Rows marked **live run** come from an interactive run whose raw logs are not
vendored. Timings are wall-clock observations and are not deployment SLOs.

| Result | Setup | Number | Source |
| --- | --- | --- | --- |
| Remote route vs. local whole model, 200 ms RTT | 8 peers, 2 stages, TinyStories 260K | `4.85–4.86 tok/s` vs `3,604 tok/s` local, tokens identical | `lab.summarize` (verified) |
| Route locality at 200 ms RTT | 24 peers, 3 stages; far route vs near route | `2.47` vs `23.33 tok/s` (TTFT `421` vs `42 ms`) | `lab.summarize` (verified) |
| Speculative decoding, fixed route, 200 ms | k = 0 vs k = 8 | `4.82` → `7.28 tok/s` (**+51%**) | `lab.summarize` (verified) |
| Speculative decoding, fixed route, 0 ms | k = 0 vs k = 2 / 4 / 8 | `1,386` vs `622` / `494` / `318 tok/s` (**2.2–4.4× slower**) | `lab.summarize` (verified) |
| Stop-and-copy vs reuse cutover, worst gap, long context | 6 peers, 5 reps, 384-token prefix | `1,652 ms` → `211 ms` median | `lab.summarize` (verified) |
| Replay-budgeted admission under failure | Native Inkling, 40 offered arrivals per policy | budget `23`, static `13`, shared `20` timely | `lab.summarize` (verified) |
| Checkpoint restore vs. replay, 1,536 positions | Native Inkling state economics (`state.json`) | prompt phase `83 ms` restore vs `5.77 s` replay | `lab.summarize` (verified) |
| Churn soak, 12 rebuild/kill cycles | Native, grammar-constrained tool effects | `24` deliveries → `12` effects, `0` duplicates | `lab.summarize` (verified) |
| Durable commit under coordinator loss, sync policy | 3 policies × 12 fault points × 2 loss scopes (72 trials; 24 for sync), real process exits | `0` lost acknowledged tokens (sync) | `lab.summarize` (verified) |
| Role boundary + offline UDS vs HTTP | 20 requests, pure client, local offline provider | UDS `0.25 ms` vs HTTP `0.38 ms` median; `0` client listeners/egress | `tests/test_role_boundary.py`, `scripts/run_acceptance.py` |
| Multi-gateway failover | `SIGKILL` worker 1 + gateway 1 + voter 1 at tok 8 | `20/20` tokens on gateway 2 (`~8.3 ms` resume, epoch 2, `1` tool effect) | `scripts/run_acceptance.py` |
| Live native `Gemma 2 9B` multi-gateway failover (`llama.cpp b13199`) | Kill `llama-server` 1 + provider 1 + gw 1 + voter 0 at tok 5 | `12/12` exact token-ID match on gw 2 + `llama-server` 2 (`133.5 ms` first resumed token, epoch 2, `0` replaced) | **reported (live run)**; raw log not vendored |
| Physical WAN Gemma 2 9B failover (Mac Metal → Colab CUDA) | Kill all 7 Mac processes at tok 12/48 | `48/48` contiguous (`958.6 ms` first resumed token from Colab CUDA, epoch 2, `0` replaced) | `data/wan/` (sanitized) |

<p align="center">
  <img src="docs/media/cutover_failover.png" alt="Authoritative token log vs disposable GPU KV state and pre-staged cutover gap" width="840" />
</p>
<p align="center">
  <img src="docs/media/kv_economics_speculation.png" alt="Verified KV restore vs cold log replay and speculative decoding RTT inversion" width="840" />
</p>

---

## Repository layout

```
swarm_inference/   Stdlib-only runtime & primitives: auth (scoped HMAC capability
                   tokens + revocation), budget (replay-budget admission), lease
                   (epoch-fenced slot), qualification, kv_wire (snapshot envelope),
                   sink (SQLite idempotent tool sink), transport (HTTP/HTTPS/UDS),
                   tls (stdlib mTLS), journal (quorum-replicated epoch voters +
                   closure certs), provider, llama_engine (LlamaServerEngine: real
                   llama-server + KV slot envelope adapter), gateway, client, cli,
                   verify (standalone TOPLOC-style commitments + keyed HMAC sampling model),
                   incentives (standalone staking, standby bounties, slashing &
                   Sybil analysis model)
deploy/            Colab / Kaggle / Oracle ARM / Linux multi-host worker kit
                   (colab_worker.py, multi_host_bench.py), and the HyperDHT +
                   three-continent WAN harness (dht_tunnel.mjs, mac_wan_runner.py,
                   gcp_*.py, colab_wan_bench.ipynb, build_wan_kit.py). See deploy/README.md.
lab/               Layer-pipeline lab: TinyStories 260K/15M checkpoint loader,
                   FP32 stage workers, live KV migration (migrate.py), parametric
                   prefix/cutover policies (prefix.py), fixed-route speculative
                   decoding (spec.py), Docker orchestration (runner.py),
                   unified summarizer (summarize.py)
tests/             Unit, multi-process, mTLS, untrusted-peer, llama-engine, and
                   deploy suites (all stdlib-only offline; opt-in live GGUF test)
data/emulated/     Curated emulated benchmark JSON (Docker + tc netem)
data/native/       Curated native benchmark JSON (native Inkling, etcd, SQLite)
data/wan/          Sanitized physical multi-host & 3-continent WAN JSON
patches/           llama.cpp Metal RPC banded-op capability guard patch
scripts/           run_acceptance.py (26-check live acceptance)
docs/              ARCHITECTURE.md, EVIDENCE.md, PHYSICAL_HOSTS.md, media/ (README charts)
SECURITY.md        Threat model and operational rules
```

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): roles, deployment modes, and protocol contracts.
- [docs/EVIDENCE.md](docs/EVIDENCE.md): the evidence ledger, split by evidence layer, with explicit boundaries.
- [docs/PHYSICAL_HOSTS.md](docs/PHYSICAL_HOSTS.md): the multi-host validation checklist. Status **Partially executed**: the 2-host and 8-host three-continent WAN runs are complete (`data/wan/`). The static `ggml-rpc` layer split and the physical power/UPS cut remain open.
- [deploy/README.md](deploy/README.md): the multi-host kit and the HyperDHT + three-continent WAN harness (`--nodes-json` schema, VPC quorum controls).
- [SECURITY.md](SECURITY.md): threat model, role rules, and what must hold before any internet exposure.

## License

See [LICENSE](LICENSE).
