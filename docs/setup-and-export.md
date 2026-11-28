# Setup, Build & Export Guide (4× NVIDIA DGX Spark `--roce-ring`)

This guide reproduces the full **2026-11-28 Inkling 2 Small NVFP4 GB10** stack from source across four NVIDIA DGX Spark nodes (`GB10 SM121`, 121 GiB unified LPDDR5X each).

---

## 1. Hardware & Switchless ConnectX-7 Ring Topology

- **4× NVIDIA DGX Spark** connected point-to-point in a physical 200 Gb/s ConnectX-7 ring (MTU 9000), e.g.:
  - `node1 ↔ node2` (`192.168.100.1 ↔ .2`)
  - `node2 ↔ node3` (`192.168.101.1 ↔ .2`)
  - `node3 ↔ node4` (`192.168.102.1 ↔ .2`)
  - `node4 ↔ node1` (`192.168.103.1 ↔ .2`)
- **Critical rule:** `--nodes` rank order in `flare orbit run` (and `ignition export`/`join` rank assignment) **must follow physical ring adjacency** (e.g. `node2,node1,node4,node3` or `node2,node3,node4,node1`) so opposite pairs relay cleanly through a single neighbor via `--roce-ring`.
- Keep bulk model transfers, export payloads, and RoCEv2 collectives on the ConnectX-7 fabric, never on 1 Gb/s LAN or overlay VPNs.

---

## 2. DGX Spark OS Hygiene

1. **Zone watermark (`vm.watermark_scale_factor = 10`):**
   Some DGX Spark images ship `/etc/sysctl.d/99-zram.conf` with `vm.watermark_scale_factor = 125`, which reserves `~4.7–5.4 GiB/node` out of `MemAvailable` and reduces the KV cache budget across all 4 ranks (since Helios sizes KV to the minimum across ranks). Set it persistently to `10` on all 4 Sparks:
   ```bash
   sudo sed -i 's/vm.watermark_scale_factor *= *125/vm.watermark_scale_factor = 10/' /etc/sysctl.d/99-zram.conf
   sudo sysctl -w vm.watermark_scale_factor=10
   ```
2. **Drop Linux page caches before export and before serving:**
   ```bash
   sudo sh -c 'sync && echo 3 > /proc/sys/vm/drop_caches'
   ```
3. **File descriptor limit before export:**
   ```bash
   ulimit -Sn 65536
   ```

---

## 3. Build the Companion ARM64 `flare` Binary (On a Spark)

Always compile the `flare` serving binary natively on `aarch64` (a DGX Spark), not on an `x86_64` host:

```bash
git clone -b inkling-spark https://github.com/fordbmorris/hyperflare-inference.git
cd hyperflare-inference
cargo build --locked --release --manifest-path flare-cli/Cargo.toml
```

Copy `target/release/flare` to your Orbit controller and Sparks (pass via `--executable /path/to/flare` to `flare orbit run`).

---

## 4. Reproduce the Full 4-Spark TP4 Export From Source

### 4.1 Check Out All Three Forks (`inkling-spark` Branch)

```bash
git clone -b inkling-spark https://github.com/fordbmorris/hyperflare-inference.git
git clone -b inkling-spark https://github.com/fordbmorris/hyperflare-recipes.git
git clone -b inkling-spark https://github.com/fordbmorris/flashinfer.git

# Required for multimodal vision RoPE C++ JIT on CUDA 13 / SM121:
git -C flashinfer submodule update --init --depth 1 3rdparty/cccl 3rdparty/cutlass 3rdparty/spdlog
```

Install editable inside your preparation container/venv (on all 4 Sparks, synced over ConnectX-7):

```bash
uv pip install --no-build-isolation --no-deps -e ./hyperflare-inference
BUILD_NVEP=0 uv pip install --no-build-isolation --no-deps --link-mode=copy -e ./flashinfer
uv pip install --no-build-isolation --no-deps -e ./hyperflare-recipes
```

### 4.2 Checkpoint Input

The `inkling-spark` recipe supports **both**:
- Direct CSF loading (`local-inference-lab/Inkling-2-Small-NVFP4-CSF` — no offline scale expansion required), and
- Expanded native-scale NVFP4 checkpoints (`weight_scale` in `float8_e4m3fn`), and
- Mixed NVFP4 + MXFP8 checkpoints (auto-detected per layer from tensor dtypes, e.g., `L0–39` NVFP4 + `L40–47` MXFP8 for the high-fidelity hybrid build).

### 4.3 Export Command (Rank 0 Coordinator + Ranks 1–3 Join)

Drop page caches on all 4 Sparks and set `ulimit -Sn 65536`, then run on rank 0 (with `ignition join` on ranks 1–3 over the ConnectX-7 ring):

```bash
ignition export /models/Inkling-2-Small-NVFP4 \
  --ranks 4 \
  --roce-ring \
  --max-concurrency 32 \
  --image-concurrency 4 \
  --prefill-chunk-size 8192 \
  --mtp-draft-tokens 7 \
  --speculative-token-capacity 128 \
  --speculative-graph-budget 64 \
  --draft-head-quantization nvfp4 \
  --markov-head-quantization fp8 \
  --online-mxfp8 \
  --online-mxfp8-scope with-vocabulary-head \
  --vocabulary-parallel-sampling \
  --autotune-effort default
```

*(For strictly zero target-weight quantization — BF16 target attention & vocabulary head — pass `--online-mxfp8-scope dspark` instead of `with-vocabulary-head`.)*

---

## 5. Serving & Verification

### 5.1 Launch via Orbit

```bash
flare orbit run <rank0>:/path/to/gb10-tp4-202611271425/model.safetensors \
  --name inkling2 \
  --nodes <rank0>,<rank1>,<rank2>,<rank3> \
  --roce-ring \
  --memory-limit=-0G \
  --mtp-draft-tokens 7 \
  --no-history-drafts \
  --mtp-adaptive-verification-alpha 0.5 \
  --executable /path/to/flare \
  --host 0.0.0.0 --port 8000 \
  --detach
```

### 5.2 Sanity Checks

1. **HTTP Health & Models:** `curl http://<rank0-lan-ip>:8000/health` and `/v1/models`
2. **Thread Affinity (`Cortex-X925`):** Verify `flare-roce` and `flare-model` / rank executor threads have `Cpus_allowed_list: 5-9,15-19` on all 4 Sparks.
3. **RoCEv2 Fabric Integrity:** Verify `rdma statistic show` reports zero increments on `out_of_sequence`, `rnr_nak_retry_err`, `packet_seq_err`, `local_ack_timeout_err`, and `roce_adp_retrans` across all ConnectX-7 ports.
4. **Benchmarking Discipline:** Always benchmark directly against `<rank0-lan-ip>:8000` (bypassing any external HTTP router).
