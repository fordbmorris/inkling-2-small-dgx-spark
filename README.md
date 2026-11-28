# Inkling 2 Small NVFP4 on 4× NVIDIA DGX Spark (GB10, SM121)

Community optimization, qualification, and deployment guide for serving Thinking Machines' **Inkling 2 Small** (594B total / ~17B active MoE, 5-layer DSpark drafter, 23-layer vision encoder) with **Hyperflare (Flare)** on **four NVIDIA DGX Spark (GB10, SM121, 121 GiB unified LPDDR5X)** nodes connected in a switchless 200 Gb/s ConnectX-7 RoCEv2 ring (`--roce-ring`).

- **Pre-built FLARE Package (Hugging Face):** [`woooflet/Inkling-2-Small-NVFP4-FLARE-GB10`](https://huggingface.co/woooflet/Inkling-2-Small-NVFP4-FLARE-GB10) (`gb10` branch: core `gb10-tp4-202611271425`)
- **Runtime Fork (`hyperflare-inference`):** [`fordbmorris/hyperflare-inference`](https://github.com/fordbmorris/hyperflare-inference) — integrated [`inkling-spark`](https://github.com/fordbmorris/hyperflare-inference/tree/inkling-spark) (`814a2d51`) + clean upstream PR branches
- **Kernel Fork (`flashinfer`):** [`fordbmorris/flashinfer`](https://github.com/fordbmorris/flashinfer) — integrated [`inkling-spark`](https://github.com/fordbmorris/flashinfer/tree/inkling-spark) (`a19356c8`) + clean upstream PR branches
- **Recipe Fork (`hyperflare-recipes`):** [`fordbmorris/hyperflare-recipes`](https://github.com/fordbmorris/hyperflare-recipes) — integrated [`inkling-spark`](https://github.com/fordbmorris/hyperflare-recipes/tree/inkling-spark) (`8ffc75e`)
- **Full Setup, Build & Export Guide:** [docs/setup-and-export.md](docs/setup-and-export.md)

> Unofficial community work by `woooflet` (`Discord: woooflet`). Not affiliated with Thinking Machines, Local Inference Lab, or NVIDIA.

---

## Headline Results (4× DGX Spark, Switchless `--roce-ring`)

All benchmarks ran directly against rank 0 (`:8000`, bypassing HTTP proxies) on 4× DGX Spark (`GB10 SM121`, `273 GB/s` unified memory per node, direct 200 Gb/s ConnectX-7 ring cables, MTU 9000).

| Metric | Initial 2026-11-22 Release (`21a40f05`, chunk `4096`) | 2026-11-23 Baseline (`e091689`, chunk `8192`) | **2026-11-28 Qualified Release (`gb10-tp4-202611271425`)** | Gain vs 2026-11-22 |
|---|---:|---:|---:|---:|
| **Decode C1 (`0k / 16k / 64k`)** | `22.2 / 22.4 / 21.8` tok/s | `38.8 / 32.3 / 34.4` | **`48.7 / 51.4 / 42.8` tok/s** (`M=1` round **`21.14 ms`**) | **`2.19× / 2.29× / 1.96×`** |
| **Decode C1 Coding (5-prompt / 4 pure-code)** | — | `49.4 / 51.7` | **`62.1 / 67.9` tok/s** (peak **`75.0 tok/s`**) | **`+31.4%`** vs Nov 23 |
| **Decode C2 (`0k / 16k / 64k`)** | — | `52.4 / 51.1 / 52.7` | **`65.3 / 69.6 / 67.0` tok/s** | **`+25%–36%`** vs Nov 23 |
| **Decode C4 (`0k / 16k / 64k`)** | `73.4 / 93.2 / 71.7` tok/s | `76.5 / 76.9 / 72.7` | **`92.2 / 93.1 / 91.4` tok/s** | **`+26% / 0% / +27%`** |
| **Decode C8 (`0k / 16k / 64k`)** | `163.4 / 140.0 / 139.5` tok/s | `144.6 / 126.0 / 133.6` | **`134.5w / 146.2 / 155.7` tok/s** (64k record) | **`+12%`** @ 64k |
| **Cold Prefill (`8k / 16k / 32k / 64k / 128k`)** | `— / 1588 / 1500 / 1566 / 1533` tok/s | `1527 / 1716 / 1706 / 1808 / 1729` | **`3,479 / 3,121 / 3,224 / 3,374 / 3,174` tok/s** (`128k` TTFT `74.5 → 40.55 s`; `M=7168` exact **`2.001×`**) | **`1.97×–2.15×`** |
| **Mixed Prefill + 8 BG Decode (`32k / 64k`)** | — | `126.0s (42%)` / `248.5s (53%)` | **`61.85s (70% bg)` / `115.20s (59% bg)`** | **`2.04×–2.16×`** faster |
| **Warm Prefix Cache (`40.1k` multi-turn)** | `~0.14s` exact (`37.5k`) | `0.133s` exact / `0.661s` branch (`36k`) | **`0.191s` exact (`66.9×`) / `0.254s` branch (`50.5×`)** | **`2.61×`** faster branch |
| **Tinker KL — November (`3,600` pos)** | `0.08928` (`am 0.9372`) | `0.08832` (`am 0.9289`) | **`0.07674`** (**`argmax 0.9419`**) | **`-14.0%`** KL |
| **Tinker KL — Expanded 7-Domain (`20,480` pos)** | `0.08695` (ctrl `0.00108`) | — | **`0.07894`** (**`argmax 0.9472`**) | **`-9.2%`** KL |
| **Accuracy (`2,517` items, McNemar `p=1.0`)** | GPQA `73.23%`, GSM8K `97.35%`, MMLU-Pro `85.10%` | — | **GPQA `73.74%` (`+0.51`), GSM8K `97.35%` (`+0.00`), MMLU-Pro `85.20%` (`+0.10`)** (`1.44×–1.68×` faster C30) | Zero regression |
| **Fixed VRAM / Mapped Host / Live KV** | `~85.6 GiB` / — / `4.23M` (4k chunk) | `85.59 GiB` / `707 MiB` / `2.56M` | **`78.83 GiB/rank`** / **`238.6 MiB/rank`** / **`4,788,224` KV tokens** (`156` snapshots) | **`-6.8 GiB/rank`**, **`+87%` KV vs Nov 23** |
| **Stability, Tools & RoCE Fabric** | `0.74s → 26s` rot | `5/7` sched, `13/14` func | **2h soak `+0.91 ms/hr`** (`0` leaks, `+18.05M` prefill tok, `24.6×` snapshot turnover), **`35/35`** strict TMLv0 tools, `0/0/0/0` drain, **`0/16` RoCE errors** | Production qualified |

---

## What Was Accomplished Across the Stack

### 1. Runtime & Fabric (`fordbmorris/hyperflare-inference`)
- **Solved DGX Spark ~10–17% launch-to-launch variance ([`pr/cpu-capacity-pinning`](https://github.com/fordbmorris/hyperflare-inference/tree/pr/cpu-capacity-pinning)):** GB10 mixes 10 slow `Cortex-A725` cores (`cap 718–731`) with 10 fast `Cortex-X925` cores (`cap 997–1024`). Added portable Linux `cpu_capacity` affinity narrowing in `flare-eos` and `roce_proxy.c` (intersecting `sched_getaffinity`, zero env vars, no-op on homogeneous CPUs), collapsing `b1w8` launch CV **`6.7×`** (`4.82% → 0.72%`), p90 host wake gap **`61×`** (`1,880 → 30.9 µs`), and eliminating `+17.2%` `A725` drift.
- **Tuned `--roce-ring` proxy to 98.6% of 200 Gb/s line rate ([`pr/roce-ring-window16-eager-drain`](https://github.com/fordbmorris/hyperflare-inference/tree/pr/roce-ring-window16-eager-drain)):** Widened `RING_WINDOW` from `8 → 16` (`1 MiB`/rail) with eager CQ draining inside `run_pipe_op` (ABI 14 unchanged), driving **`24.2–24.7 GB/s`** TX+RX/Spark and cutting `ReduceScatter`/`GatherShards`/`Twoshot` `-6.2%` to `-9.8%` with zero decode `Oneshot` regression and `0` port errors.
- **Fixed strict TMLv0 function-tool parser bug ([`pr/tml-output-raw-json-args`](https://github.com/fordbmorris/hyperflare-inference/tree/pr/tml-output-raw-json-args)):** Switched `TmlOutput::call` to preserve raw JSON argument slices (`&serde_json::value::RawValue`), fixing HTTP 500s on >64-bit integers (`35/35` strict TMLv0 cases passing).
- **Fixed post-split AOT guard serialization ([`pr/aot-guard-pickler-hyperflare-recipes`](https://github.com/fordbmorris/hyperflare-inference/tree/pr/aot-guard-pickler-hyperflare-recipes)):** Included `'hyperflare_recipes.'` in unguarded-attribute stripping during forward metadata serialization.

### 2. SM121 Kernels (`fordbmorris/flashinfer`)
- **Unlocked `MMA_PACKED` W4A16 + online CSF on Inkling 2 (`situ`) ([`pr/a4-packed-prefill-situ`](https://github.com/fordbmorris/flashinfer/tree/pr/a4-packed-prefill-situ)):** Added gated `situ` (`beta=4.0, linear_beta=25.0`) to `A4PackedPrefillGemm` (compile key v6). Nsight Compute (`ncu`) verified `MMA_PACKED + CSF` **triples SM occupancy (`8.4%–8.8% → 23.6%–24.5%`)**, **>2× Tensor Core utilization**, and lifts effective GB10 LPDDR5X bandwidth to **`233.1 GB/s` (`85.4%` of 273 GB/s peak)**, cutting decode MoE `-16%` to `-21%` while reclaiming **`-4.72 GiB/rank`**.
- **Enabled `w8a8_mx` `situ` MoE ([`pr/w8a8-mxfp8-moe-situ`](https://github.com/fordbmorris/flashinfer/tree/pr/w8a8-mxfp8-moe-situ)):** Unblocked checkpoint-driven mixed NVFP4/MXFP8 layers (`L40–47` MXFP8 hybrid core reaching `0.07371 / 0.07647` KL).
- **Lockstep `_roce_proxy.c` ([`pr/roce-proxy-cpu-capacity-and-window16`](https://github.com/fordbmorris/flashinfer/tree/pr/roce-proxy-cpu-capacity-and-window16)):** Mirrors `hyperflare-inference`'s `cpu_capacity` pinning and `RING_WINDOW=16` + eager drain.
- **Ported & SM121-hardened community kernels on `inkling-spark`:** Rebased `@original-el8`'s `#110`–`#112` (cutting `8192×4608×384` router `9.7×` and eliminating the `302.5 ms` `_split_gated_nvfp4_scale_views` prefill bug) and selectively ported/hardened `@brandonmmusic-max`'s `#131` (global-only `relative_prefill` `-56` to `-194 ms`, `relative_decode` `write_staged=False` `-120..232` nodes, `SmallK16` capped at `M <= 96`, `Int64` >3.4 GiB verified).

### 3. Model Recipe & Precision (`fordbmorris/hyperflare-recipes`, `inkling-spark`)
- **4-Way Tinker KL Decomposition & GB10 `W4A16` Prefill Crossover (`PREFILL_A16_MAX_TOKENS = 2048`):** Decomposed Inkling 2's `~0.091` KL gap (`a4→a16` prefill `-22.5%`, `bf16→fp32` RoCE `≈ 0%`, `L40–47` MXFP8 `-8.1%`, `L0–39` PTQ NVFP4 `70.7%`). Routing prefill capacities `<= 2048` (`<= 42.7` tok/expert) through `W4A16` at `+0.00 GiB` workspace cut Tinker KL `-0.012` to `-0.017`, giving `4×–6×` headroom to enable `--online-mxfp8-scope with-vocabulary-head` (`-45%` target attention, `-49%` LM head) while setting all-time KL records.
- **Vocabulary-Parallel Sampling (`--vocabulary-parallel-sampling`):** Shrank RoCE gather channels `196×` (`51.5 MiB → 256 KiB`), cutting mapped host memory **`-66.3%` (`707.4 → 238.6 MiB/rank`, `-1.83 GiB` cluster-wide)** and cubins `-33 MiB`.
- **`TerminalPrefill` split + per-shard DSpark `mix_features`:** Skips final LM head/sampling on non-terminal chunks and replaces `8 × GatherShards` with `5 × GatherShards` (`~-10 ms/chunk` at `M=8192`, bit-exact).
- **Direct CSF loading (`#313` hardened) + mixed NVFP4/MXFP8 layers + `-1.04 GiB` scratch hygiene:** Supports loading `local-inference-lab/Inkling-2-Small-NVFP4-CSF` directly without offline expansion, supports per-layer mixed NVFP4/MXFP8 checkpoints, and shares `VisionScratch`/`PreparedContext` buffers.
- **Spark OS hygiene (`vm.watermark_scale_factor=10`):** Fixed `99-zram.conf` (`125 → 10`) on Sparks where it reserved `4.7–5.4 GiB/rank` out of `MemAvailable`.

---

## Repository & Branch Map

| Repository | Integrated Branch (Full Stack) | Minimal Upstream PR Review Branches (Rebased on Upstream `main`) |
|---|---|---|
| [`fordbmorris/hyperflare-inference`](https://github.com/fordbmorris/hyperflare-inference) | [`inkling-spark`](https://github.com/fordbmorris/hyperflare-inference/tree/inkling-spark) (`814a2d51`) | [`pr/aot-guard-pickler-hyperflare-recipes`](https://github.com/fordbmorris/hyperflare-inference/compare/main...pr/aot-guard-pickler-hyperflare-recipes), [`pr/tml-output-raw-json-args`](https://github.com/fordbmorris/hyperflare-inference/compare/main...pr/tml-output-raw-json-args), [`pr/cpu-capacity-pinning`](https://github.com/fordbmorris/hyperflare-inference/compare/main...pr/cpu-capacity-pinning), [`pr/roce-ring-window16-eager-drain`](https://github.com/fordbmorris/hyperflare-inference/compare/main...pr/roce-ring-window16-eager-drain) |
| [`fordbmorris/flashinfer`](https://github.com/fordbmorris/flashinfer) | [`inkling-spark`](https://github.com/fordbmorris/flashinfer/tree/inkling-spark) (`a19356c8`) | [`pr/roce-proxy-cpu-capacity-pinning`](https://github.com/fordbmorris/flashinfer/compare/main...pr/roce-proxy-cpu-capacity-pinning), [`pr/roce-proxy-window16-eager-drain`](https://github.com/fordbmorris/flashinfer/compare/main...pr/roce-proxy-window16-eager-drain), [`pr/a4-packed-prefill-situ`](https://github.com/fordbmorris/flashinfer/compare/main...pr/a4-packed-prefill-situ) |
| [`fordbmorris/hyperflare-recipes`](https://github.com/fordbmorris/hyperflare-recipes) | [`inkling-spark`](https://github.com/fordbmorris/hyperflare-recipes/tree/inkling-spark) (`8ffc75e`) | [`pr/inkling2-transient-scratch-hygiene`](https://github.com/fordbmorris/hyperflare-recipes/compare/main...pr/inkling2-transient-scratch-hygiene) |
| [`woooflet/Inkling-2-Small-NVFP4-FLARE-GB10`](https://huggingface.co/woooflet/Inkling-2-Small-NVFP4-FLARE-GB10) | `gb10` (core) · `main` (model card) | Pre-built 154-graph multimodal GB10 TP4 package (`gb10-tp4-202611271425`) |

> **Reviewing changes before upstreaming?** See [docs/upstream-prs.md](docs/upstream-prs.md) for a plain-English walkthrough of every minimal, cross-architecture-safe PR branch above and why GB10-specific or larger changes are intentionally held back.

---

## Quick Start: Serve the Pre-Built Hugging Face Package on 4× DGX Spark

See [docs/setup-and-export.md](docs/setup-and-export.md) for full ConnectX-7 ring setup, building from source, and re-exporting from weights.

### 1. Build the Companion ARM64 `flare` Binary (on a Spark / `aarch64`)

```bash
git clone -b inkling-spark https://github.com/fordbmorris/hyperflare-inference.git
cd hyperflare-inference
cargo build --locked --release --manifest-path flare-cli/Cargo.toml
# Binary: target/release/flare (copy to your Orbit controller & Sparks)
```

### 2. OS Hygiene on All 4 Sparks

```bash
# Ensure vm.watermark_scale_factor=10 (avoids losing ~5 GiB/rank of MemAvailable to zram defaults)
for h in dgx1 dgx2 dgx3 dgx4; do
  ssh "$h" "sudo sysctl -w vm.watermark_scale_factor=10 && sudo sh -c 'sync && echo 3 > /proc/sys/vm/drop_caches'"
done
```

### 3. Download & Launch via Orbit (`--roce-ring`)

Trust the local-development publisher key (`development-publisher.json` in the Hugging Face repo), download the `gb10` revision, and launch with rank order matching physical ConnectX-7 ring adjacency:

```bash
flare download woooflet/Inkling-2-Small-NVFP4-FLARE-GB10 --revision gb10

flare orbit run dgx2:/path/to/gb10-tp4-202611271425/model.safetensors \
  --name inkling2 \
  --nodes dgx2,dgx1,dgx4,dgx3 \
  --roce-ring \
  --memory-limit=-0G \
  --mtp-draft-tokens 7 \
  --no-history-drafts \
  --mtp-adaptive-verification-alpha 0.5 \
  --executable /path/to/flare \
  --host 0.0.0.0 --port 8000 \
  --detach
```

---

## Future Directions

1. **Direct ingestion of `thinkingmachines/Inkling-2-Small` native QAT `L0–39` weights:** Shard inspection confirmed `100%` of `L0–39` QAT weights use standard `1×16` E2M1 + E4M3 (`max=6.0, denom=2688.0`) directly compatible with `b12x` (Four-over-Six is activation-only), whereas double-quantizing `Inkling-2-Small-MXFP8 → NVFP4` accounts for ~71% of the remaining KL gap. For future Tinker LoRA merges onto `Inkling-2-Small-MXFP8`, a 9-point MSE E4M3 scale search adds `+1.20 dB` weight SQNR at zero runtime cost.
2. **Fused FC2 top-`k` scatter-add (`local-inference-lab/flashinfer#145`):** Composing `A4PackedPrefillGemm(situ)` with `#145`'s fused FC2 scatter-add epilogue targets the remaining `162 ms/48L` (`3.38 ms/L`) `W4A16TopKSumKernel` in `M = 8,192` prefill.

## Attribution

- **Base model:** Thinking Machines (`thinkingmachines/Inkling-2-Small`, `thinkingmachines/Inkling-2-Small-MXFP8`) — Apache-2.0
- **CSF NVFP4 checkpoint:** Local Inference Lab (`local-inference-lab/Inkling-2-Small-NVFP4-CSF`)
- **Upstream Hyperflare ecosystem & community PRs:** NVIDIA (`NVIDIA/hyperflare-inference`), Local Inference Lab (`local-inference-lab/hyperflare-recipes`, `local-inference-lab/flashinfer`), `@original-el8`, `@jon-nielsen`, `@brandonmmusic-max`, and `@FujitsuPolycom`
- **GB10 profiling, optimizations, qualification & packaging:** `woooflet` (`Discord: woooflet`)
