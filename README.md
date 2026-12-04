# Strata-Turing

**Strata-Turing** is a Turing (`sm_75`) + Broadwell AVX2 inference-optimization fork of [Strata](https://github.com/Niko1221/Strata) tailored for a single **NVIDIA TITAN RTX (24 GiB, `sm_75`) + Xeon E5-2680 v4 + 64 GB DDR4** workstation.

It currently covers **two verified models** on this node:
1. **Qwen3.8-Flash-Next (QFN)** — primary `main` branch (`v0.2.24` / engine `0.1.72` with custom `sm_75` CUDA optimizations, `IQ3_XXS` + BF16 N-grams + DFlash2 + 256K context).
2. **Qwen4-35B-A3B (`q4_lite`)** — isolated build from upstream PR `#7774` + `#7782` (engine `0.1.73`, Unsloth `UD-Q4_K_XL` + `MTP Q8_0`), measured at 256K (`c=1` and `parallel=4`) with additional 1M-context (`--kv int8`) + `BF16 PLE` serving scripts.

> **Upstream attribution**: This repository is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT License, see [LICENSE](LICENSE)). All upstream licenses, credits, and documentation remain intact.

---

## Target Hardware & Owner Constraints

| Component | Target Specification |
|---|---|
| **GPU** | 1× NVIDIA TITAN RTX (24 GiB VRAM, Turing `sm_75`, 72 SMs, 64 KiB opt-in smem, PCIe 3.0 x16 @ 9.8 GB/s) |
| **CPU** | Intel Xeon E5-2680 v4 (14 cores / 28 threads, Broadwell AVX2/FMA/F16C) |
| **RAM** | 64 GB DDR4 (2× 32 GB DIMMs, ~60.4 GiB usable, ~24 GB/s CPU pool bandwidth) |
| **Enforced Zero Flags** | `STRATA_ROUTE_PRIOR=0`, `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_KVA=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_HC_Q8=0` |

---

## Side-by-Side Comparison on This TITAN RTX (Measured)

All numbers below were measured on the **same TITAN RTX workstation** using identical prompts (`code`, `korean`, `19K` 3-code retrieval, `max-new 256`) and the five enforced zero flags.

| Metric | **Qwen3.8-Flash-Next (QFN)** (`IQ3_XXS` + BF16 N-grams + DFlash2, `0.1.72` opt, 256K) | **Qwen4-35B-A3B (`q4_lite`)** (`UD-Q4_K_XL` + `IQ4_NL PLE` + `MTP Q8_0`, 256K `c=1`) | **Qwen4-35B-A3B (`q4_lite`)** (`parallel=4`, 4×256K = 1M KV) |
|---|---|---|---|
| **Role / Strength** | Higher raw reasoning / FrontierCode / GPQA ceiling (~125B / 6B active) | Faster decode & prefill, 84.8% experts in VRAM, strong DeepSWE/NL2Repo | Multi-subagent concurrency without serial queue stalls |
| **`code` decode (256 tok)** | `104.3 tok/s` | `129.1` (`--spec 2`, Turing opt) / **`141.7 tok/s`** (`--spec 4`) | `129.2 tok/s` wall agg (`34.1–39.4 tok/s × 4`) |
| **`korean` decode (256 tok)** | `79.2 tok/s` | **`125.9`** (`--spec 2`, Turing opt; Heretic `131.6`) | Included in 4-way mix above |
| **`19K` prefill / TTFT** | `2,280.3 tok/s` (`8.414 s`) | **`3,897.5 tok/s` (`4.944 s`, +43.8% Turing opt)** | `1,288.8 tok/s` while 3 writers decode @ `15.2–15.7 tok/s` |
| **`19K` 3-code retrieval** | Exact (`True`, 2/2) | Exact (`True`) | Exact (`True`) |
| **VRAM resident experts** | `10,330` (~50%) | **`8,688 / 10,240` (84.8%)** | **`7,344 / 10,240` (71.7%)** |
| **Decode VRAM hit rate** | ~80%+ | **97.3% – 98.2%** | **95.3%** (4-way batch) / **99.5%** (2-way live) |
| **Host RAM RSS** | `48.52 GiB` | **`38.13 GiB`** | `48.19 GiB` |
| **VRAM free (after graphs)** | `559 MiB` | `579 – 613 MiB` | `665 MiB` |

Full reports:
- **QFN `0.1.72` Turing Report**: [bench/results/2026-12-02-titan-rtx-0172-turing/README.md](bench/results/2026-12-02-titan-rtx-0172-turing/README.md)
- **Qwen4-35B-A3B TITAN RTX Report**: [bench/results/2026-12-04-titan-rtx-qwen4-35b-a3b/README.md](bench/results/2026-12-04-titan-rtx-qwen4-35b-a3b/README.md)

---

## 1. Qwen3.8-Flash-Next (QFN) — `v0.2.24` / Engine `0.1.72` Turing Optimizations

- **Upstream synced**: Merged `Niko1221/Strata` tag `v0.2.24` (engine `0.1.72`), enabling `STRATA_SM75_PERF=1`, `dense_i8_tc` `sm_75` support, and `STRATA_GDN_TC=1` / `STRATA_GDN_CONVL2=2`.
- **Four Turing (`sm_75`) source-level CUDA optimizations implemented & verified**:
  1. **Pure-ALU IQ2/IQ3 sign negation (decode)** ([`engine/src/kernels/cuda/iq_kernels.cu`](engine/src/kernels/cuda/iq_kernels.cu)) — replaces emulated `__vcmpne4`/`__vsub4` chains and bank-conflicted smem sign-mask LUTs with zero-smem bit-parallel `iq_apply_sign_nib4` / `iq_apply_ksigns` (**100% bitwise identical**, reduces `EdGrid` smem by 1–2 KiB).
  2. **Pure-ALU IQ2/IQ3 sign negation (fused prefill)** ([`engine/src/prefill/moe_fused_iq.cu`](engine/src/prefill/moe_fused_iq.cu)) — replaces CUDA's emulated `__vcmpne4`/`__vsub4` + `unpack_ksigns` across all five IQ prefill formats with `signed4_nib` / `signed8_ksigns` / `signed8_byte` (**0 of 5,242,880 values differ**, 144/144 golden digests identical, 11/11 pairs PASS).
  3. **Turing FP16 Tensor-Core chunked GDN prefill** ([`engine/src/prefill/gdn_tc.cuh`](engine/src/prefill/gdn_tc.cuh), [`engine/src/prefill/kernels.cu`](engine/src/prefill/kernels.cu)) — ports `gdn_tc_scan_kernel` to `sm_75` using `ldmatrix.sync.aligned.m8n8.x4[.trans]`, 2× `mma.sync.aligned.m16n8k8`, and a single-buffered 62.5 / 63.5 KiB smem plan (including fused output RMSNorm).
  4. **Turing DFlash2 Q4_0 GEMM tuning & INT8 TC batch kernel** ([`engine/src/kernels/cuda/dflash2.cu`](engine/src/kernels/cuda/dflash2.cu)) — selects bitwise-identical `sm_75` variants `41` (`rows > 640`) and `30` (`rows <= 640`), and ports `df2_mma_s8_m16n8k32` to `sm_75` for `ncols > 8` batch updates.
- **Verified Turing serving profile** ([`tools/qfn_iq3xxs_0172_profile.py`](tools/qfn_iq3xxs_0172_profile.py)) — enables `STRATA_PF_FUSED_TILE=64`, `STRATA_SM86_DOWN_WS=1`, `STRATA_SPEC_COST=1`, and bit-exact pipeline switches while keeping `STRATA_ADAPT_NOWAIT=0` and all five zero flags.
- **Tested & rejected after A/B measurement**: IQ2 smem LUT, Broadwell `iq_avx2.cpp` `scale_vecs` LUT, DFlash2 small-batch INT8 TC, `dense_i8_tc` `sm_75` thresholds 5/7/8 (-1.4% to -4.5% E2E), Turing FP16 TC `gr_upmix` (0.90x due to 6 MB L2 thrashing), `--spec 7`, `--spec 5`, and `STRATA_ADAPT_NOWAIT=1`.

### QFN Measured End-to-End & Kernel Micro-Benchmarks

| Benchmark / Kernel | Metric | Before | After (`0.1.72` opt) | Gain / Parity |
|---|---|---:|---:|---|
| **E2E vs Live `0.1.67`** | `code` / `korean` decode (256 tok) | `97.4` / `71.2 tok/s` | **`104.3`** / **`79.2 tok/s`** | **+7.1% / +11.2%** |
| **E2E vs Clean `0.1.72` (Round 2)** | `19K` prefill / `korean` / `code` | `2158.8` / `76.8` / `103.5` | **`2280.3`** / **`79.2`** / **`104.3 tok/s`** | **+5.6% (-467 ms TTFT) / +3.1% / +0.8%** |
| MoE Decode `IQ3_XXS / Q2_0` (`EXP_MODE=8`) | 16 groups, `m=1 / 4 / 8` | `125.6 / 170.0 / 313.8 us` | **`97.7 / 140.3 / 264.1 us`** | **1.19x–1.29x** (bitwise equal) |
| MoE Down (`STRATA_SM86_DOWN_WS=1`) | `IQ3_XXS / Q2_0` `m=4 / 8` | `140.7 / 265.0 us` | **`135.8 / 255.9 us`** | **1.04x** (bitwise equal) |
| Fused Prefill (`moe_fused_iq` ALU + `TILE=64`) | `IQ3_XXS / IQ4_NL` (`T=1024, E=64`) | `3.222 ms` (`TILE=128`) | **`2.681 ms`** (`TILE=64` + ALU) | **1.20x** (0/5.24M diff) |
| Prefill GDN Recurrence (`T=2048`) | 1 layer (48 value heads) | `2.24 ms` (`pipe`) | **`0.95 ms`** (FP16 TC) | **2.36x** (`<= 1.27e-6` vs FP64) |
| DFlash2 Q4_0 GEMM (`ncols=8` / `ncols=64`) | Draft / 5-layer batch | `56.3 us` / `1,374 us` | **`46.9 us`** / **`1,274 us`** | **1.20x–1.49x** / **1.08x** |

---

## 2. Qwen4-35B-A3B (`q4_lite`) — Isolated TITAN RTX Setup & Profiles

Built in complete isolation (`.turing/worktrees/qwen4-pr7774` → `.turing/build-q4lite/strata`) from upstream PR `#7774` + PR `#7782` without altering `main` or QFN files.

- **Measured (`IQ4_NL PLE`, 256K, `UD-Q4_K_XL` + `MTP Q8_0`)**:
  - Single-user (`c=1`): `141.7 tok/s` code (`--spec 4`), `123.3 tok/s` Korean (`--spec 2`), `2,711.3 tok/s` 19K prefill (`7.08 s` TTFT, exact 3-code retrieval), `38.13 GiB` RAM, `8,688 / 10,240` (84.8%) experts in VRAM.
  - 4-slot parallel (`parallel=4`, 4×256K = 1M KV, `STRATA_PIPED_CONCURRENT=1`): `129.2 tok/s` wall aggregate (`34.1–39.4 tok/s × 4`), `7,344 / 10,240` (71.7%) experts in VRAM, `48.19 GiB` RAM. Live sustained sessions held `111–113 tok/s` single-stream at `163K–176.8K` context (`98.4–98.8%` VRAM hit) and `127.0 rows/s` in 2-way parallel batches (`99.5%` VRAM hit, `RLIMIT_MEMLOCK=infinity`).
- **Turing `sm_75` Engine Optimizations on `q4_lite` (Measured A/B vs Clean `q4_lite`)**:
  - Ported Turing FP16 Tensor-Core chunked GDN prefill (`gdn_tc.cuh` + `kernels.cu`, 30/40 layers) and added `D_ROWS_K % 256 == 0` Turing INT8 Tensor-Core K-quant down prefill (`Q4_K`/`Q5_K`/`Q6_K` in `moe_fused_iq.cu` → **`40 of 40 layers`** on fused kernels) + Turing profile flags.
  - **Measured A/B (`UD-Q4_K_XL`, `--spec 2`, 256K)**: `19K` prefill **`2,709.7 → 3,897.5 tok/s` (+43.8%, TTFT `7.09s → 4.94s`)**, `code` `127.9 → 129.1 tok/s`, `korean` `124.4 → 125.9 tok/s`, `19K` decode `138.0 → 140.8 tok/s`, exact 3-code retrieval (`True`).
- **1M Native Max Context + `BF16 PLE` + Uncensored `Heretic` + Soft CJK Penalty**:
  - **BF16 PLE (`Qwen4-35B-A3B-engram-BF16.gguf`, `38.15 GiB`)**: SHA-256 & GGUF header verified, NVMe `--ple-io direct` (`79–104K rows/s`).
  - **Verified `p1` (`1×1M`, `--kv int8`)**: `37 s` boot, `38 GiB` RAM (`22 GiB` available), `8,096/10,240` (79.1%) VRAM experts, `116.5 tok/s` cold Korean smoke test.
  - **Verified `p2-1m-k8v4` (`2×1M`, `--kv k8v4`)**: `43 s` boot, `50 GiB` RAM (`9.7 GiB` available), `107.7 tok/s` single-stream, **`55.2 + 50.7 tok/s` (`105.9 tok/s` agg) 2× simultaneous 1M decode**. *(Note: `--batch N` allocates `N+1` KV copies, so `2×1M --kv int8` OOMs 64 GB RAM; use `p2-1m-k8v4`, `p1`, or `p2-512k`.)*
  - **Verified Uncensored `Heretic-Q4_K_M` (`tools/turing-serve-qwen4-heretic.sh`, `1M`, `BF16 PLE`, `Heretic MTP Q8_0`)**: `34 s` boot, `36 GiB` RAM (`23 GiB` available), **`9,264/10,240` (90.5%) VRAM experts**, `40/40` fused prefill layers, **`131.6 tok/s`** cold Korean decode (`97.9%` hit rate).
  - **Soft CJK Penalty (`soft_cjk_penalty: -5.0`) + Anti-Language-Mixing Defaults**: Applies GPU `-5.0` `logit_bias` to `58,903` CJK/Kana tokens (0 Hangul/ASCII touched, `8.7 μs` cached) plus `presence_penalty: 0.0`, `min_p: 0.05`, `top_k: 20`, `top_p: 0.9`, `temperature: 0.7` → **`0` CJK leakage** in Korean tests while preserving explicit Chinese output.

### Serving Scripts & Systemd Templates (Checkout-Isolated)

| Model / Profile | Serving Script | Systemd Drop-in Template |
|---|---|---|
| **QFN `IQ3_XXS` + BF16 N-grams (256K, `parallel=1`)** | [`tools/turing-serve.sh`](tools/turing-serve.sh) | [`tools/systemd/strata-turing.conf.in`](tools/systemd/strata-turing.conf.in) |
| **QFN `IQ3_XXS` + Refusal-Direction Projection (`0.1.72` opt)** | [`tools/turing-serve-qfn-proj.sh`](tools/turing-serve-qfn-proj.sh) | — |
| **Qwen4-35B-A3B `parallel=4` (4×256K, `--kv int8`)** | [`tools/turing-serve-qwen4-p4.sh`](tools/turing-serve-qwen4-p4.sh) | [`tools/systemd/strata-turing-qwen4-p4.conf.in`](tools/systemd/strata-turing-qwen4-p4.conf.in) |
| **Qwen4-35B-A3B 1M (`p1` 1×1M `int8` / `p2-1m-k8v4` 2×1M `k8v4` / `p2-512k`)** | [`tools/turing-serve-qwen4-1m.sh`](tools/turing-serve-qwen4-1m.sh) | [`tools/systemd/strata-turing-qwen4-1m.conf.in`](tools/systemd/strata-turing-qwen4-1m.conf.in) |
| **Qwen4-35B-A3B-Heretic Uncensored (`1m` / `p2-512k` / `p4`, `BF16 PLE`)** | [`tools/turing-serve-qwen4-heretic.sh`](tools/turing-serve-qwen4-heretic.sh) | — |

---

## Build, Profile & Benchmark (Checkout-Isolated)

All builds, caches, and experiments stay inside this directory via [`tools/turing-run.sh`](tools/turing-run.sh) (bubblewrap read-only mounts outside this checkout; project-local CUDA 13.0 / GCC 14.4 toolchain under `.turing/toolchain`):

```sh
# 1. Bootstrap project-local CUDA 13.0 / GCC 14.4 toolchain (once)
bash tools/bootstrap_turing_toolchain.sh

# 2. Build the Turing sm_75 QFN engine (build/qfn-turing/strata)
bash tools/build_qfn_turing.sh

# 3. Serve QFN (256K, parallel=1)
bash tools/turing-serve.sh

# 4. Serve Qwen4-35B-A3B (parallel=4 x 256K, or 1M max context p1 / 2x512K p2-512k)
bash tools/turing-serve-qwen4-p4.sh
bash tools/turing-serve-qwen4-1m.sh                      # default: p1 (1x1M, --kv int8, BF16 PLE)
STRATA_PROFILE=p2-512k bash tools/turing-serve-qwen4-1m.sh  # 2x512K parallel
```

---

## Documentation & Upstream Links

- **Strata-Turing docs**: [docs/TURING.md](docs/TURING.md) · [2026-12-04 Qwen4-35B-A3B Report](bench/results/2026-12-04-titan-rtx-qwen4-35b-a3b/README.md) · [2026-12-02 QFN 0.1.72 Report](bench/results/2026-12-02-titan-rtx-0172-turing/README.md) · [2026-11-16 QFN Practical Report](bench/results/2026-11-16-titan-rtx-iq3xxs-practical/README.md) · [Workspace Rules (AGENTS.md)](AGENTS.md)
- **Upstream Strata**: [Niko1221/Strata](https://github.com/Niko1221/Strata) · [Engine Details](docs/DETAILS.md) · [Models](docs/MODELS.md) · [Terminal Guide](docs/TERMINAL_LAUNCH.md) · [MIT License](LICENSE)
