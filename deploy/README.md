# Multi-host deployment kit

Run the [physical multi-host checklist](../docs/PHYSICAL_HOSTS.md) on hosts you
control, at zero extra cost, using:

- `colab_worker.py`: host manifest (`--check-env`) and a launcher for voter,
  provider, gateway or all three, bound to a loopback or private-mesh address.
- `multi_host_bench.py`: the automated harness. It writes `report.json` and a
  Markdown comparison table, and labels every run's class from its hosts.

Both are Python 3.10+ standard library only. Nothing here installs packages.

> **Status:** multi-host runs are no longer hypothetical. The 2-host Mac ↔ Colab
> and 8-host, three-continent HyperDHT runs are complete and their sanitized
> results are in `data/wan/`, summarised in [EVIDENCE.md](../docs/EVIDENCE.md)
> §4. `colab_worker.py` and `multi_host_bench.py` still enforce strict run-class
> labelling for any new run: a run from one machine is labelled
> `single-host-loopback`, and mixed or same-host runs are never counted as
> multi-host evidence. The static `ggml-rpc` layer split and the physical
> power/UPS cut remain open (see [PHYSICAL_HOSTS.md](../docs/PHYSICAL_HOSTS.md)).

## Topology

The example in Steps 4–5 uses three hosts on a tailnet, so that losing any one
host still leaves two of the three journal voters (quorum = 2):

```mermaid
flowchart LR
  subgraph MAC["Local Mac, 100.64.0.1: client host"]
    CLI["Client"]
    V1["Voter V1 :8701"]
    G1["Gateway 1 :8901"]
    MW["Metal worker :8801"]
  end
  subgraph COLAB["Colab GPU, 100.64.0.5"]
    V3["Voter V3 :8701"]
    CW["CUDA worker :8801"]
    G2["Gateway 2 :8901"]
  end
  subgraph ORA["Oracle ARM VM, 100.64.0.9"]
    V2["Voter V2 :8701"]
  end
  CLI --> G1
  G1 --- V1
  G1 --- MW
  MAC <-->|"Tailscale userspace or HyperDHT tunnel"| COLAB
  COLAB <-->|"private tunnel"| ORA
```

Every service binds to a private address (`127.0.0.1` or a tailnet IP such as
`100.64.0.5`). Nothing listens on a public interface. Journal voters, gateways
and providers talk to each other only over the tunnel.

## Security rules (read before starting)

- **Never expose raw `ggml-rpc`, stage ports or voter ports on public
  addresses.** `colab_worker.py` refuses `0.0.0.0`, `::`, hostnames and public
  IPs, and it has no override flag. Restrict the tailnet with ACLs so only your
  hosts can reach the service ports.
- **Verify the pinned runtime and model on both hosts before comparing
  anything.** Record the llama.cpp commit or release tag and the GGUF SHA-256:

  ```sh
  sha256sum MODEL.gguf
  python3 deploy/colab_worker.py --check-env --model-file MODEL.gguf
  ```

  Export `LLAMA_CPP_REVISION`, `KV_CACHE_FORMAT` and `CONTEXT_LIMIT` before
  `--check-env` so they appear in the manifest. The two hosts must report the
  same revision and digest.
- **In `colab_worker.py` the network secret is read from `SWARM_INFERENCE_SECRET_HEX`
  only.** The launcher never accepts it on argv (`--secret-hex` exits with code 2),
  so it does not appear in `ps`. Do not paste it into notebooks, commit it, or
  write it to a file. Use Colab secrets or a `getpass` prompt.
- **Scope note:** the low-level CLI subcommands (`python3 -m swarm_inference.cli`)
  and the WAN benchmark helpers (`mac_wan_runner.py`, `gcp_*.py`) also accept
  `--secret-hex` so that ephemeral lab sessions can be driven from a script. Use
  those only on hosts you control and only with a throwaway secret, since the
  value is then visible to `ps` on that host.
- **Client tokens are read from an environment variable** (default
  `SWARM_INFERENCE_CLIENT_TOKEN`). The benchmark never writes them to a report.
- **Results go in `results/`.** That directory and `*.sqlite` are gitignored.
  Do not commit raw results.

## Step 0: local checks

```sh
cd swarm-inference
python3 -m unittest tests/test_deploy.py -v
```

## Step 1: the host manifest (Colab, Kaggle, Oracle ARM, Linux)

```sh
mkdir -p results
python3 deploy/colab_worker.py --check-env > results/manifest-$(hostname).json
```

The JSON records OS, arch, cores, memory, NVIDIA GPUs (via `nvidia-smi`),
`llama-server`, `rpc-server` and `tailscale` availability, and your pinned fields.
It never contains the secret.

## Step 2: Colab GPU worker (copy-paste cells)

Cell 1: get the code and check the host.

```sh
!git clone https://github.com/thundron/swarm-inference.git
%cd swarm-inference
!python3 deploy/colab_worker.py --check-env
```

Cell 2: bring up a private tailnet in userspace networking (Colab has no TUN
device). Put the auth key in Colab secrets as `TS_AUTHKEY`, and do not inline it.

```sh
!tailscaled --tun=userspace-networking --socks5-server=localhost:1055 &
!tailscale up --authkey="$TS_AUTHKEY" --hostname=colab-gpu-1
!tailscale ip -4
```

Cell 3: load the secret into the notebook process (not a shell variable on argv).
Use an ephemeral session secret, and clear cell outputs before sharing the notebook.

```python
import getpass, os
os.environ["SWARM_INFERENCE_SECRET_HEX"] = getpass.getpass("network secret hex: ")
os.environ["SWARM_INFERENCE_NETWORK_ID"] = "lab-net"
```

Cell 4: start the voter (V3) and provider, bound to the tailnet IP reported above.
Replace `100.64.0.5` with your address and `inkling-mini=<revision>` with your
pinned alias and revision.

```sh
!python3 deploy/colab_worker.py --role voter --bind 100.64.0.5 --network-id lab-net --voter-port 8701 &
!python3 deploy/colab_worker.py --role provider --bind 100.64.0.5 --network-id lab-net --provider-port 8801 --model inkling-mini=<revision> &
```

Stop everything cleanly with `SIGTERM` to the launcher (for example `!pkill -TERM -f colab_worker.py`).
The launcher forwards the stop to every child.

For a full gateway on the same host, use `--role gateway` with
`--voter-endpoint` and `--provider-endpoint` pointing at the peers you want:

```sh
!python3 deploy/colab_worker.py --role gateway --bind 100.64.0.5 --network-id lab-net --gateway-port 8901 --voter-endpoint http://100.64.0.1:8701 --voter-endpoint http://100.64.0.9:8701 --voter-endpoint http://100.64.0.5:8701 --provider-endpoint http://100.64.0.5:8801 &
```

### Optional: back the provider with llama-server

By default the provider serves the deterministic mock engine. To serve a real
model, start `llama-server` yourself on a loopback or private address, then pass
its URL to the provider or `all` role:

```sh
!python3 deploy/colab_worker.py --role provider --bind 100.64.0.5 --network-id lab-net \
  --provider-port 8801 --model inkling-mini=<revision> \
  --llama-server-url http://127.0.0.1:8085 --llama-slot-id 0
```

- `--llama-server-url` accepts `http://` or `https://` with an explicit port.
  The host must be `localhost`, a loopback, private (RFC 1918 / unique-local) or
  Tailscale (`100.64.0.0/10`) IP literal. Wildcards, hostnames and public
  addresses are refused with exit code 2, with no override.
- `--llama-slot-id` (default 0) is forwarded to the provider as the slot used for
  generation and KV snapshots. Only the `provider` and `all` roles accept
  `--llama-server-url`.
- Without the flag, nothing changes.

## Step 3: Oracle ARM or Linux worker (voter V2)

On the third host, run the journal voter (V2) bound to its tailnet IP:

```sh
python3 deploy/colab_worker.py --check-env
SWARM_INFERENCE_SECRET_HEX=... python3 deploy/colab_worker.py --role voter \
  --bind 100.64.0.9 --network-id lab-net --voter-port 8701
```

The same commands work over SSH. `--role all` runs voter, provider and gateway
on one host, which is useful for single-host runs. Bind to the host's tailnet
IP, not `0.0.0.0`. Pass the secret through the environment (for example `read -rs`
into the variable), never inline on the command line in a shared history file.

## Step 4: local Mac (client, voter V1, gateway 1, Metal worker)

```sh
# V1 + Gateway 1 + Metal provider, bound to the Mac's tailnet IP (not loopback)
SWARM_INFERENCE_SECRET_HEX=... python3 deploy/colab_worker.py --role all \
  --bind 100.64.0.1 --network-id lab-net --model inkling-mini=<revision> \
  --voter-endpoint http://100.64.0.1:8701 \
  --voter-endpoint http://100.64.0.9:8701 \
  --voter-endpoint http://100.64.0.5:8701 \
  --provider-endpoint http://100.64.0.1:8801 \
  --provider-endpoint http://100.64.0.5:8801
```

Issue a client token with the same secret (no secret on argv):

```sh
export SWARM_INFERENCE_SECRET_HEX=...
SWARM_INFERENCE_CLIENT_TOKEN="$(python3 -c '
import os
from swarm_inference.auth import NetworkAuthority, ROLE_CLIENT
auth = NetworkAuthority("lab-net", bytes.fromhex(os.environ["SWARM_INFERENCE_SECRET_HEX"]))
print(auth.issue_token(subject="bench-client", role=ROLE_CLIENT))
')"
export SWARM_INFERENCE_CLIENT_TOKEN
```

## Step 5: run the benchmark

Write one prompt per line in `prompts.txt`. The local endpoint is the Mac's
tailnet address, not loopback, so the run is classified as multi-host. Then run:

```sh
python3 deploy/multi_host_bench.py \
  --local-endpoint http://100.64.0.1:8901 \
  --remote-endpoint http://100.64.0.5:8901 \
  --gateway-a http://100.64.0.1:8901 \
  --gateway-b http://100.64.0.5:8901 \
  --model inkling-mini \
  --prompts prompts.txt --repeats 3 --max-tokens 64 \
  --failover-stop-after 16 \
  --manifest local=results/manifest-mac.json \
  --manifest remote=results/manifest-colab-1.json \
  --out results/run-$(date +%Y%m%d-%H%M)
```

Both endpoints are distinct non-loopback hosts (`100.64.0.1` and `100.64.0.5`),
and the manifests report distinct hostnames, so `classify_run()` labels the run
`MULTI-HOST`. The third voter (V2 on `100.64.0.9`) means quorum = 2 survives the
loss of any one host, which is what the failover table exercises.

The output is `report.json` and `report.md` in the `--out` directory. The
Markdown banner states the run class:

- `MULTI-HOST`: at least two distinct non-loopback hosts. Manifests must report
  distinct hostnames if supplied.
- `SINGLE-HOST LOOPBACK`: every endpoint is loopback.
- `SINGLE-HOST (same non-loopback host)` and `MIXED / UNVERIFIED`: not counted as multi-host evidence.

The table reports RTT (median and p95 over five probes), TTFT, inter-token p50
and p95, decode tokens/s, end-to-end time, and the first token mismatch against
the local reference (`None` means exact). The failover table reports the resume
gap, replaced acknowledged tokens (expected 0), duplicates and completeness.

## Failure handling

Keep failed runs. A failed health probe, a session error or a token mismatch is
a result. The harness records the error text and continues. For the
independent-failure tests in `PHYSICAL_HOSTS.md` section 6, stop the relevant
service with `SIGTERM` and record injection and detection times yourself. The
harness does not inject faults.

## HyperDHT + three-continent WAN harness

The WAN evidence in `data/wan/` was produced by the scripts below. They carry
all service traffic over public HyperDHT (Noise end-to-end encrypted) with no
VPN and no open inbound service ports. Every service binds to loopback, and the
tunnel is the only path off the host.

| File | Role |
| --- | --- |
| `dht_tunnel.mjs` | HyperDHT Noise TCP bridge. `--expose NAME=HOST:PORT` serves a loopback service over Noise streams. `--forward LHOST:LPORT=PK` binds a loopback port that tunnels to peer public key `PK`. Needs Node 22+ and `hyperdht` (via `NODE_PATH`). |
| `test_dht_tunnel.mjs` | Offline argument and validation tests: `node --test deploy/test_dht_tunnel.mjs`. The loopback HyperDHT integration test is opt-in: `DHT_TUNNEL_INTEGRATION=1 NODE_PATH=/path/to/node_modules node --test deploy/test_dht_tunnel.mjs`. |
| `build_wan_kit.py` | Packages the Colab upload tarball (`results/wan-kit.tar.gz`): `swarm_inference/` and every non-test, non-`.ipynb` file in `deploy/`, plus the optional DoomSwarm build files (`--no-doom` to skip them). |
| `colab_wan_bench.ipynb` | Colab notebook for the Tesla T4 CUDA side (Cells 0–5). Cell 4 is optional. Use ephemeral session secrets and clear outputs before sharing. |
| `mac_wan_runner.py` | Mac-side orchestrator for the Metal ↔ CUDA runs: Part A (determinism, live `SIGKILL` failover of a 48-token session at token 12, cross-runtime KV rejection) and Part B (DoomSwarm WAN steps). |
| `gcp_vm_setup.sh` | VM base bootstrap: apt packages (including `patch`), Node 22, `/opt/wan`. It does not download a WAD or doomgeneric source. `engine/build.sh` fetches the SHA-256-verified Freedoom 0.12.1 and pinned doomgeneric at build time. |
| `gcp_node_start.py` | Per-VM bootstrap. Launches voters and providers on loopback, exposes them with `dht_tunnel.mjs`, and builds the DoomSwarm worker through `engine/build.sh`. Takes `--secret-hex` (ephemeral lab use only). |
| `gcp_start_regional_gw.py` | Starts a regional `SwarmGateway` on a VM backed by HyperDHT-forwarded voters and provider. Prints one JSON line, `{"ready": true, "gateway_key": "<64-hex>"}`. |
| `gcp_multiregion_runner.py` | Mac-side three-continent orchestrator (EU, US, Asia VMs plus the local Mac and optional Colab T4). Reads the node and Colab JSON files described below. |

### `--nodes-json` schema

`gcp_multiregion_runner.py --nodes-json nodes.json` expects one top-level
object with a `nodes` map. Each key is a node name (the runner uses
`mr-eu-1`, `mr-eu-2`, `mr-us-1`, `mr-us-2`, `mr-asia-1`, `mr-asia-2`). Each value
has:

```json
{
  "nodes": {
    "mr-eu-1": {
      "exposed": { "voter_a": "<64-hex Noise public key>", "voter_b": "<64-hex>", "gw": "<64-hex>" },
      "doom_left_key": "<64-hex>",
      "doom_right_key": "<64-hex>"
    }
  }
}
```

- `exposed` maps each HyperDHT service name to the Noise public key that
  `dht_tunnel.mjs --expose` printed on that VM. The runner uses `voter_a`,
  `voter_b` and `gw`, and the `--forward` lines are built from these keys.
- `doom_left_key` and `doom_right_key` are the DoomSwarm stream keys; they are
  only read by the optional Part B steps.
- The runner also takes `--colab-json` (the Colab side: `secret_hex`,
  `network_id`, `model_alias`, `model_revision`, and an `exposed` map), which
  contains the ephemeral secret. Keep it under `results/` and delete it after
  the run.

### VPC quorum control arms

`data/wan/multiregion_3continent_swarm.json` records the same-region VPC
quorum controls under `same_region_vpc_quorum_controls`: `eu_vpc_quorum_det`,
`us_vpc_quorum_det`, `asia_vpc_quorum_det` and `us_vpc_quorum_colab_cuda`. In
these arms each regional gateway's voters sit on the same region's internal VPC
TCP, and the cross-region voters are reached over HyperDHT. Compare these arms
against the HyperDHT-voter rows to separate quorum transport cost from
cross-continent RTT. See [EVIDENCE.md](../docs/EVIDENCE.md) §4.2 for the measured
throughput.
