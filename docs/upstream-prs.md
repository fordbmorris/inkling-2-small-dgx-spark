# Minimal Upstream PR Review Guide

This page organizes the **minimal, transferable, cross-architecture-safe** changes from the Inkling 2 Small GB10 optimization work into small, single-purpose branches on the `fordbmorris/*` forks — all freshly rebased on live upstream `main` (`2026-11-28`).

Every branch listed in **Ready to Upstream** below was filtered against four strict safety rules:
1. **Minimal & human-reviewable** — small, focused diffs with unit tests.
2. **Safe on unvalidated GPU/CPU architectures** (GB202 / RTX 5090 SM120, B200, H100, x86_64 servers) — no GB10-only tuning heuristics forced onto other GPUs.
3. **Safe on non-Inkling models** (DeepSeek, Qwen, GLM, Kimi, Gemma, Llama) — either generic bug fixes / infrastructure or compile-time opt-in (`cutlass.const_expr`).
4. **Safe on other Inkling 2 Small/Mini FLARE variants** (MXFP8, NVFP4, BF16, switched RoCE, PCIe, TP1–TP8) — zero forced precision/layout changes.

---

## Tier 1 — Zero-Risk Bug Fixes & Generic Infrastructure (Safest First PRs)

### 1. Fix `torch.compile` export crash for `hyperflare_recipes` objects
- **Upstream target:** `NVIDIA/hyperflare-inference`
- **Review exact diff on GitHub:** [`fordbmorris/hyperflare-inference@main...pr/aot-guard-pickler-hyperflare-recipes`](https://github.com/fordbmorris/hyperflare-inference/compare/main...pr/aot-guard-pickler-hyperflare-recipes)
- **Diff size:** **1 line of production code** + 53-line unit test (`2 files, +54/-1`)
- **Plain-English explanation:** When Flare exports a model using `torch.compile`, PyTorch saves "guards" (checks that inputs still match what was compiled) by pickling Python objects attached to the model. Flare already tells Python to strip out unpicklable GPU kernel handles from objects inside `ignition.*` and `b12x.*`. After model recipes moved out of `ignition` into the separate `hyperflare_recipes` package, `hyperflare_recipes.*` wasn't added to that list — so any recipe class holding a compiled CUDA kernel handle crashes export with `TypeError`. Adding `'hyperflare_recipes.'` fixes that oversight.
- **Why it cannot hurt GB202 / non-Inkling / other Inkling variants:** Pure Python export helper; identical to existing `ignition.` / `b12x.` behavior; zero runtime or GPU kernel change.

### 2. Preserve exact JSON tool-call arguments for large integers (Inkling 2 TMLv0)
- **Upstream target:** `NVIDIA/hyperflare-inference`
- **Review exact diff on GitHub:** [`fordbmorris/hyperflare-inference@main...pr/tml-output-raw-json-args`](https://github.com/fordbmorris/hyperflare-inference/compare/main...pr/tml-output-raw-json-args)
- **Diff size:** **~41 lines of production Rust** + unit tests (`3 files, +237/-10`)
- **Plain-English explanation:** When serving Inkling 2 with `strict: true` function/tool calling, if the model outputs a huge integer (e.g., a 30-digit ID), the Rust parser (`TmlOutput::call`) previously parsed the JSON into a generic `serde_json::Value` and turned it back into text. Because `serde_json::Value` converts integers larger than 64 bits into floating-point scientific notation (e.g. `1.2345e29`), the strict JSON schema validator then rejected it and returned HTTP 500. This changes `TmlOutput` to keep the raw JSON object text verbatim (`&RawValue`), matching what Qwen, GLM, and DeepSeek parsers already do (and closing an existing item in upstream `docs/TODO.txt`).
- **Why it cannot hurt GB202 / non-Inkling / other Inkling variants:** CPU-only Rust text parser used only by `ToolParserKind::TmlJson`. Zero GPU code; fixes a real HTTP 500 bug for *every* Inkling 2 variant (Small, Mini, NVFP4, MXFP8).

### 3. Pin GPU-feeder & RoCE proxy threads to performance cores on asymmetric Linux CPUs (Lockstep Pair)
- **Upstream targets:**
  - `NVIDIA/hyperflare-inference`: [`main...pr/cpu-capacity-pinning`](https://github.com/fordbmorris/hyperflare-inference/compare/main...pr/cpu-capacity-pinning) (`7 files, +226/-1`, including unit tests)
  - `local-inference-lab/flashinfer`: [`main...pr/roce-proxy-cpu-capacity-pinning`](https://github.com/fordbmorris/flashinfer/compare/main...pr/roce-proxy-cpu-capacity-pinning) (`1 file, +71`, identical C helper in `_roce_proxy.c`)
- **Plain-English explanation:** On hybrid ARM SoCs like NVIDIA GB10 (DGX Spark), half the CPU cores are slow "efficiency" cores (`Cortex-A725`) and half are fast "performance" cores (`Cortex-X925`). Linux sometimes schedules Flare's GPU-submission threads or busy-polling RoCE network thread onto slow efficiency cores, causing random launch-to-launch slowdowns (inter-graph host gaps jumping from `31 µs` to `1,880 µs`). This reads Linux's standard `/sys/devices/system/cpu/cpuN/cpu_capacity` file and—*only* if the machine has mixed core tiers—restricts those threads to the fast tier (while always respecting any user `taskset`/cpuset).
- **Why it cannot hurt GB202 / non-Inkling / other Inkling variants:** On normal x86_64 servers (AMD EPYC / Intel Xeon hosting GB202, B200, or H100), `cpu_capacity` is either absent or identical across all cores, so the function returns immediately as a **100% no-op**. On asymmetric Linux SoCs (GB10), it improves *every* model (DeepSeek, Qwen, Inkling, etc.) with zero ABI/core changes.

### 4. Improve switchless `--roce-ring` prefill collective throughput by 6%–10% (Lockstep Pair)
- **Upstream targets:**
  - `NVIDIA/hyperflare-inference`: [`main...pr/roce-ring-window16-eager-drain`](https://github.com/fordbmorris/hyperflare-inference/compare/main...pr/roce-ring-window16-eager-drain) (**4 lines of C**, `1 file, +4/-1`)
  - `local-inference-lab/flashinfer`: [`main...pr/roce-proxy-window16-eager-drain`](https://github.com/fordbmorris/flashinfer/compare/main...pr/roce-proxy-window16-eager-drain) (**4 lines of C**, `1 file, +4/-1`)
- **Plain-English explanation:** When 4 machines are wired in a switchless ring (`--roce-ring`), opposite nodes relay data through a neighbor. Two tiny bottlenecks existed in `roce_proxy.c`: the in-flight mailbox window (`RING_WINDOW = 8`, 512 KiB) was slightly too small to keep a 200 Gb/s link full while waiting for round-trip acknowledgments, and the sender didn't forward incoming relay packets while posting its own chunks. Doubling `RING_WINDOW` to `16` (1 MiB per rail, +4 MiB host RAM) and calling `drain_all(c)` between chunks speeds up large prefill collectives by **6.2%–9.8%** across all models on `--roce-ring`.
- **Why it cannot hurt GB202 / non-Inkling / other Inkling variants:** Only active when `--roce-ring` is enabled; zero effect on single-node, PCIe, NVLink, or switched RoCE setups, and zero GPU kernel changes.
- **Reviewer note:** All ranks in a `--roce-ring` cluster must run matching builds (since `RING_WINDOW` sizes the shared RDMA mailbox offsets). `flare orbit` deploys identical binaries to every rank; if maintainers want mixed-binary detection, a 1-line `ROCE_PROXY_ABI_VERSION` bump can be added on request.

---

## Tier 2 — Small, Opt-In / Pure Memory-Hygiene Uplifts

### 5. Add opt-in `activation="situ"` to FlashInfer's packed NVFP4 prefill MoE kernel
- **Upstream target:** `local-inference-lab/flashinfer`
- **Review exact diff on GitHub:** [`fordbmorris/flashinfer@main...pr/a4-packed-prefill-situ`](https://github.com/fordbmorris/flashinfer/compare/main...pr/a4-packed-prefill-situ)
- **Diff size:** ~60 lines production + 86 lines unit test (`4 files, +146/-7`)
- **Plain-English explanation:** Most MoE models (DeepSeek, Qwen) use the `SiLU` activation function inside their expert FFN layers, whereas Inkling 2 (and ERNIE 5.5) uses a bounded variant called `SiTU`. FlashInfer's fast packed-NVFP4 prefill kernel (`A4PackedPrefillGemm`) already existed for `SiLU` — this adds the 10-line `SiTU` formula behind an opt-in `activation="situ"` parameter (default stays `"silu"`).
- **Why it cannot hurt GB202 / non-Inkling / other Inkling variants:**
  - **Non-Inkling models (`"silu"`):** Guarded by `cutlass.const_expr(self.is_situ)`, so the `SiTU` code is completely stripped out at compile time — bit-for-bit identical GPU code for every existing model.
  - **GB202 (SM120) vs GB10 (SM121):** Uses the exact same standard CuTe math intrinsics (`tanh`, `exp`, `rcp`) already used in the kernel, and is strictly opt-in.
  - **Other Inkling variants:** Does not modify any recipe by itself — it simply makes the kernel available for recipes that opt in.

### 6. Inkling 2 export memory hygiene (reuse vision/context scratch & scope transient pools)
- **Upstream target:** `local-inference-lab/hyperflare-recipes`
- **Review exact diff on GitHub:** [`fordbmorris/hyperflare-recipes@main...pr/inkling2-transient-scratch-hygiene`](https://github.com/fordbmorris/hyperflare-recipes/compare/main...pr/inkling2-transient-scratch-hygiene)
- **Diff size:** `2 files, +66/-42` (~25 lines of actual logic change; rest is indentation under `with core_storage.transient():`)
- **Plain-English explanation:** During Inkling 2 model export (`bootstrap.py` and `dspark.py`), several temporary buffers used only while building CUDA graphs were allocated permanently or duplicated across graph sizes:
  1. Allocates **one** `VisionScratch` at `max(patches)` and slices views (`vision_scratch.rows(capacity)`) instead of allocating a fresh `VisionScratch` for every image resolution.
  2. Reuses `declaration_tensor(examples, ...)` for `PreparedContext`'s dummy tracing tensors instead of allocating 3 fresh GPU tensors per graph.
  3. Scopes `ModelWeights.load` and `prefill_storage` inside `core_storage.transient()` and releases them before kernel tuning.
  4. On unified-memory GPUs (`is_integrated`, e.g., GB10 — no-op on discrete GPUs like GB202), also drops the draft checkpoint file (`DRAFT_FILE`) from the OS page cache and re-drops cached pages after rank 0 finishes streaming weights to peer ranks.
- **Why it cannot hurt GB202 / non-Inkling / other Inkling variants:** Touches only `recipes/inkling2/`, changes **zero math, zero kernels, zero precision, and zero weight layouts**, and frees ~1–2 GiB of VRAM for *every* Inkling 2 variant (Small & Mini, NVFP4 & MXFP8) on *every* GPU (GB202, GB10, B200).

---

## Intentionally Held Back (Not Proposed Upstream Yet)

| Change (on `inkling-spark`) | Why We Are Holding It Back |
|---|---|
| `pr/w8a8-mxfp8-moe-situ` (`flashinfer`) | Overlaps with open upstream PR `flashinfer#131` by `@brandonmmusic-max`, which already adds W8A8-MXFP8 `situ`. Better not to duplicate an open contributor PR. |
| `PREFILL_A16_MAX_TOKENS = 2048` (`hyperflare-recipes`) | Huge KL win on GB10 (`-0.012` to `-0.017` KL), but W4A16 uses BF16 tensor cores instead of NVFP4 tensor cores — on compute-heavy **GB202 (RTX 5090)** it could slow medium-prompt prefill (`512–2048` tokens) unless benchmarked or gated on GB202 first. |
| `MMA_PACKED` + online CSF + `A4PackedPrefillGemm` recipe wiring (`hyperflare-recipes`) | Depends on `pr/a4-packed-prefill-situ` landing in FlashInfer first, and changes the default NVFP4 expert weight layout — should be validated on GB202 before changing the recipe default. |
| `--vocabulary-parallel-sampling`, `TerminalPrefill` split, per-shard DSpark `mix_features` (`hyperflare-recipes`) | Larger recipe diffs (`350–1,200` lines) with coupling to open upstream PRs (`#312`, `#60`). Better as a clean Wave 2 once Tier 1/2 land and upstream settles. |
| Community PR ports (`#494`, `#495`, `#497`, `#110`–`#112`, `#131`, `#312`, `#313`, `#7`) | Written by other contributors (`@original-el8`, `@FujitsuPolycom`, `@brandonmmusic-max`, `@jon-nielsen`) — credited to them, never duplicated. |
