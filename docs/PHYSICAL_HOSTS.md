# Physical multi-host validation

Status: **Partially executed.** The two-host Mac ↔ Colab link (Apple M4 Max Metal
↔ NVIDIA Tesla T4 CUDA, identical Gemma 2 9B Q4_K_M digest) and the 8-host,
three-continent (Europe, North America, Asia) HyperDHT WAN benchmarks are
complete. Their sanitized results are in `data/wan/` and summarised in
[EVIDENCE.md](EVIDENCE.md) §4. Two items remain open: the static multi-host
`ggml-rpc` layer split (§4 below) and the physical power/UPS cut (§6). Do not
claim either until its own test is run and recorded.

## Ground rules

- Use two explicitly available hosts that you control and trust.
- Do not expose `ggml-rpc`, stage ports, or voter ports to the public internet. Bind to a private interface and firewall it. See [SECURITY.md](../SECURITY.md).
- Do not download a large model as part of these steps. Pin the model you already have and record its digest.
- Record everything in a results directory that is excluded from version control.
- Keep failures. A failed fit, a load error, or a token mismatch is a result, not a gap in the data.

## Inventory (fill in for each host)

| Field | Host A | Host B |
| --- | --- | --- |
| Machine model and OS version | | |
| Accelerator (name, driver, backend) | | |
| Available RAM / VRAM | | |
| Thread count and governor | | |
| Network interface and link speed | | |
| Power source and UPS (if any) | | |
| llama.cpp revision (commit or release tag) | | |
| Quantized model file and SHA-256 | | |
| Context limit and KV cache format | | |
| Concurrent background load during test | | |

## 1. Pin the runtime and the model on both hosts

- Build the same llama.cpp revision on each host. Record the exact commit or merged source asset and its SHA-256.
- Record the quantized model file's SHA-256 on each host and confirm it matches.
- Record backend, quantization, accelerator, and KV format.
- Verify architecture support for the chosen model **before** increasing context length.
- Exclude download time. Measure cold load separately from warm.
- If a whole-model baseline cannot load on a host, save the error and the placement log. Do not record a throughput of zero.

## 2. Whole-model local baseline on each host

Isolated prefill and decode:

```sh
llama-bench -m MODEL.gguf -p 128,2048 -n 128 -r 5 -o json
```

Isolated decode is not the same as decode after a long prefill. Also run a
representative combined prompt-plus-generation request, or a streaming request,
and measure:

- user time to first token,
- stream gaps (inter-token latency p50 and p95),
- queue time,
- end-to-end completion time at the requesting host.

For a memory-constrained local baseline, explicitly select the feasible CPU
offload and check the placement log to confirm where each layer lives.

## 3. Whole-model remote baseline over a private path

- Run a whole-model server on the second host, on a private reachable interface only.
- Measure one stream, then two independent concurrent requests over the same path.
- Compare with the **local** whole-model baseline from step 2, not with the split candidate alone.
- Keep fixed: model revision, prompt token IDs, output budget, sampling parameters, and concurrency.

## 4. Private RPC split verification

Only after steps 2 and 3 are complete.

- Use the pinned build's trusted `ggml` RPC backend on the second host, built with the RPC option enabled.
- Enumerate devices on both hosts. Specify the local and remote devices explicitly, plus the layer split.
- Keep logs that prove **non-empty allocations on each device**.
- Record interface byte counters for each leg during the run.
- Compare LAN and a verified private relay only if both genuinely carry RPC traffic. Never publish raw RPC.

A successful RPC run demonstrates a **static device split**. It does not
demonstrate independent stage ownership, failover, or portable session state.

## 5. Reporting

For each configuration, report:

- per-client latency (TTFT, inter-token p50 and p95, end-to-end),
- aggregate tokens per second,
- peak memory per host,
- failed fits, with error text,
- bytes sent and received per leg,
- the **position of the first token mismatch** against the reference, or "none" over the full output.

Do not port scheduling decisions from a result just because aggregate
throughput improved. Identify a feasible placement that the scheduler would
actually choose, and show it is feasible on the chosen model and backend.

Independent residency and portable session state must each be demonstrated
separately on the chosen model and backend before either is claimed.

## 6. Independent failure domains

These are the claims that single-host evidence cannot support. Each needs its own test.

| Domain | Test | Pass condition to report |
| --- | --- | --- |
| Host power | Remove power from one host mid-session (with UPS on the other). | Session resumes from committed tokens on the surviving host. No replaced tokens. |
| Network path | Cut the private link between hosts. Restore it. | Stall is bounded and reported; no duplicate tool effects. |
| Quorum | Stop one journal voter on each host in turn, keeping a quorum. | Commits continue; stopping a second voter stops commits, not corrupts them. |
| Relay or bootstrap | Stop the relay while workers remain reachable. | Documented behaviour: the relay is a shared dependency and is reported as one. |

Record, for every failure, the injection time, the detection time, the first
post-recovery token time, and the number of tokens replaced (expected zero).

## 7. Exit criteria

This checklist is complete when, for each host pair tested:

- [x] Runtime and model digests recorded and matched.
- [x] Whole-model local and remote baselines recorded, with logs.
- [ ] Private RPC split placement logs show non-empty allocations on each device. *(open: static `ggml-rpc` split not yet run)*
- [x] Token-level equivalence to the reference reported for every configuration (including the first token mismatch position).
- [ ] At least one independent power or network failure test executed, with the results above. *(open: power/UPS cut not yet run. The live cross-host `SIGKILL` failover is recorded in `data/wan/` as a process-failure result, but it is not a power or network cut.)*
- [x] Raw result files are kept out of the repository (excluded by `.gitignore`); only sanitized summaries are added (`data/wan/`).

The completed boxes support the claims recorded in `data/wan/` for the two-host
and 8-host three-continent configurations. The two open boxes (static RPC split
and power or network failure test) are not claimed. Until they are checked,
the documentation must not state that independent power or network failure
behaviour has been demonstrated.
