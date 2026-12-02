# Strata-Turing

**Strata-Turing** is a Turing (`sm_75`) + Broadwell AVX2 inference-optimization fork of [Strata](https://github.com/Niko1221/Strata), synced with upstream **`v0.2.24` (engine `0.1.72`)** and tuned specifically for running **Qwen3.8-Flash-Next (QFN)** at **256K context** on a single 24 GiB Turing GPU + 64 GB DDR4 workstation.

> **Upstream attribution**: This repository is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT License, see [LICENSE](LICENSE)). All upstream licenses, credits, and documentation remain intact.

---

## Target Hardware & Serving Configuration

| Component | Target Specification |
|---|---|
| **GPU** | 1× NVIDIA TITAN RTX (24 GiB VRAM, Turing `sm_75`, 72 SMs, 64 KiB opt-in smem, PCIe 3.0 x16 @ 9.8 GB/s) |
| **CPU** | Intel Xeon E5-2680 v4 (14 cores / 28 threads, Broadwell AVX2/FMA/F16C) |
| **RAM** | 64 GB DDR4 (2× 32 GB DIMMs, ~60.4 GiB usable) |
| **Model** | Qwen3.8-Flash-Next (QFN), ISTA-DASLab `IQ3_XXS` + BF16 N-grams |
| **Speculative Decoding** | DFlash2 (`q4_0-selq4`, `--spec 6 --draft-conf 0.5`) |
| **Context & KV** | 262,144 (256K) total context, INT8 KV (32,768 resident VRAM cells + pinned RAM streaming) |
| **Priority & Constraints** | Single-user latency & output quality first; `STRATA_ROUTE_PRIOR=0`, `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_KVA=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_HC_Q8=0` explicitly enforced |

---

## Current Status (`v0.2.24` / Engine `0.1.72`)

- **Upstream synced**: Merged `Niko1221/Strata` tag `v0.2.24` (engine `0.1.72`), absorbing earlier fork patches (`IQ2_XS` fused decode, Turing native IQ prefill, `ple_gguf_table_only`) and enabling `STRATA_SM75_PERF=1`, `dense_i8_tc` `sm_75` support, and `STRATA_GDN_TC=1` / `STRATA_GDN_CONVL2=2`.
- **Four Turing (`sm_75`) source-level CUDA optimizations implemented & verified**:
  1. **Pure-ALU IQ2/IQ3 sign negation (decode)** ([`engine/src/kernels/cuda/iq_kernels.cu`](engine/src/kernels/cuda/iq_kernels.cu)) — replaces emulated `__vcmpne4`/`__vsub4` chains (`IQ2_XXS/IQ2_XS/IQ2_S`) and bank-conflicted smem sign-mask LUTs (`IQ3_XXS/IQ3_S`) with zero-smem bit-parallel `iq_apply_sign_nib4` / `iq_apply_ksigns` (**100% bitwise identical**, reduces `EdGrid` smem by 1–2 KiB).
  2. **Pure-ALU IQ2/IQ3 sign negation (fused prefill)** ([`engine/src/prefill/moe_fused_iq.cu`](engine/src/prefill/moe_fused_iq.cu)) — replaces CUDA's emulated `__vcmpne4`/`__vsub4` + `unpack_ksigns` across all five IQ prefill formats with `signed4_nib` / `signed8_ksigns` / `signed8_byte` (**0 of 5,242,880 values differ**, 144/144 golden digests identical, 11/11 pairs PASS).
  3. **Turing FP16 Tensor-Core chunked GDN prefill** ([`engine/src/prefill/gdn_tc.cuh`](engine/src/prefill/gdn_tc.cuh), [`engine/src/prefill/kernels.cu`](engine/src/prefill/kernels.cu)) — ports `gdn_tc_scan_kernel` (previously `sm_80+` only) to `sm_75` using `ldmatrix.sync.aligned.m8n8.x4[.trans]`, 2× `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` per `k16` step, and a single-buffered 62.5 / 63.5 KiB shared-memory plan (including fused output RMSNorm) that fits Turing's 64 KiB opt-in smem limit.
  4. **Turing DFlash2 Q4_0 GEMM tuning & INT8 TC batch kernel** ([`engine/src/kernels/cuda/dflash2.cu`](engine/src/kernels/cuda/dflash2.cu)) — selects bitwise-identical `sm_75` variants `41` (`rows > 640`) and `30` (`rows <= 640`) instead of `sm_120`'s `variant 17`, and ports `df2_mma_s8_m16n8k32` to `sm_75` via 4× `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` for `ncols > 8` batch updates.
- **Verified Turing serving profile** ([`tools/qfn_iq3xxs_0172_profile.py`](tools/qfn_iq3xxs_0172_profile.py)) — enables `STRATA_PF_FUSED_TILE=64`, `STRATA_SM86_DOWN_WS=1`, `STRATA_SPEC_COST=1`, and bit-exact pipeline switches (`STRATA_TSUM=1`, `STRATA_SMALL_UNR=3`, `STRATA_GR_NORM_FAST=1`, `STRATA_SH_STREAM=1`, `STRATA_TOPK_SAMPLE=1`, `STRATA_SCORES_HALVE=1`, `STRATA_SCORES_THREAD=1`, `STRATA_FUSE_WAIT=2`, `STRATA_FUSE_DECODE=1`) while keeping `STRATA_ADAPT_NOWAIT=0` and all 5 owner-required zero flags.
- **Tested & rejected after A/B measurement**: IQ2 smem sign-mask LUT (-20–25% on `expdec_gu_kernel`), Broadwell `iq_avx2.cpp` `scale_vecs` LUT (-3–5% on `iq3_xxs`), DFlash2 small-batch (`ncols <= 8`) INT8 TC (slower than `variant 41`, kept opt-in), `dense_i8_tc` `sm_75` thresholds 5/7/8 (-1.4% to -4.5% E2E CUDA-graph decode despite micro-bench wins), Turing FP16 TC `gr_upmix` (0.90x due to 6 MB L2 thrashing), `--spec 7` (-6.2% code), `--spec 5` (-5.8% long decode), and `STRATA_ADAPT_NOWAIT=1` (-1.4% to -3.1% + non-deterministic).

---

## Measured Results (TITAN RTX `sm_75` + Xeon E5-2680 v4)

Full methodology, hashes, and per-round raw numbers: **[2026-12-02 TITAN RTX 0.1.72 Turing Report](bench/results/2026-12-02-titan-rtx-0172-turing/README.md)** · **[Hardware & Profile Guide](docs/TURING.md)**

### End-to-End QFN `IQ3_XXS` + BF16 N-grams + DFlash2 + 256K (Interleaved AB/BA)

| Benchmark | Workload | Baseline | Optimized `0.1.72` (Final) | Gain | Quality / Memory |
|---|---|---:|---:|---:|---|
| **vs Live `0.1.67`** | `code` decode (256 tok) | `97.4 tok/s` | **`102.6 tok/s`** (Round 2: **`104.3`**) | **+5.3% (+7.1%)** | Identical opening, 48.5 GiB RSS |
| **vs Live `0.1.67`** | `korean` decode (256 tok) | `71.2 tok/s` | **`79.2 tok/s`** | **+11.2%** | Identical opening, 48.5 GiB RSS |
| **vs Clean `0.1.72` (Round 2 Final)** | `19,048`-tok prefill | `2158.8 tok/s` (`8.881 s` TTFT) | **`2280.3 tok/s` (`8.414 s` TTFT)** | **+5.6% (-467 ms)** | 2/2 exact 3-code retrieval (`True`) |
| **vs Clean `0.1.72` (Round 2 Final)** | `korean` decode (256 tok) | `76.8 tok/s` | **`79.2 tok/s`** | **+3.1%** | 48.5 GiB RSS, 10,330 resident slots |
| **vs Clean `0.1.72` (Round 2 Final)** | `code` decode (256 tok) | `103.5 tok/s` | **`104.3 tok/s`** | **+0.8%** | 559 MiB VRAM free after 8 verify graphs |

### Kernel Micro-Benchmarks (TITAN RTX `sm_75`, vs Clean `0.1.72`)

| Kernel / Subsystem | Metric | Before (`0.1.72` base) | After (`0.1.72` opt) | Speedup | Parity |
|---|---|---:|---:|---:|---|
| MoE Decode `IQ3_XXS / Q2_0` (`EXP_MODE=8`) | 16 groups, `m=1 / 4 / 8` | `125.6 / 170.0 / 313.8 us` | **`97.7 / 140.3 / 264.1 us`** | **1.19x–1.29x** | Bitwise equal (0 failures) |
| MoE Decode `IQ3_S / Q2_0` (`EXP_MODE=8`) | 16 groups, `m=1 / 4 / 8` | `135.7 / 177.2 / 338.9 us` | **`105.5 / 147.5 / 278.9 us`** | **1.20x–1.29x** | Bitwise equal (0 failures) |
| MoE Down (`STRATA_SM86_DOWN_WS=1`) | `IQ3_XXS / Q2_0` `m=4 / 8` | `140.7 / 265.0 us` | **`135.8 / 255.9 us`** | **1.04x** | Bitwise equal (0 failures) |
| Fused Prefill (`moe_fused_iq` ALU + `TILE=64`) | `IQ3_XXS / IQ4_NL` (`T=1024, E=64`) | `3.222 ms` (`TILE=128`) | **`2.681 ms`** (`TILE=64` + ALU) | **1.20x** | 0/5.24M diff, 11/11 pairs PASS |
| Prefill GDN Recurrence (`gdn_rec_parity`, `T=2048`) | 1 layer (48 value heads) | `2.24 ms` (`pipe`) | **`0.95 ms`** (FP16 TC) | **2.36x** | `<= 1.27e-6` vs FP64 (0 failures) |
| Prefill GDN Layer (`gdn_harness`, `T=512`, fused norm) | Recurrence / Full layer | `0.752 / 0.895 ms` | **`0.343 / 0.485 ms`** | **2.19x / 1.85x** | PASS (`ref_y=2.89e-4`) |
| DFlash2 Q4_0 Draft GEMM (`ncols=8`) | `gate+up` / `qkv` / `fc` / `sel` | `56.3 / 29.6 / 57.2 / 6.2 us` | **`46.9 / 23.7 / 38.5 / 5.0 us`** | **1.20x–1.49x** | Bitwise equal (40/40 PASS) |
| DFlash2 Q4_0 Batch GEMM (`ncols=64`) | Full 5-layer batch update | `1,374 us` (`8×v41`) | **`1,274 us`** (INT8 TC) | **1.08x** (~1.26x vs `8×v17`) | 9-digit match |

---

## Build, Profile & Benchmark (Checkout-Isolated)

All builds, caches, and experiments run inside this directory via [`tools/turing-run.sh`](tools/turing-run.sh) (bubblewrap read-only mounts outside this checkout; project-local CUDA 13.0 / GCC 14.4 toolchain under `.turing/toolchain`):

```sh
# 1. Bootstrap project-local CUDA 13.0 / GCC 14.4 toolchain (once)
bash tools/bootstrap_turing_toolchain.sh

# 2. Build the Turing sm_75 Flash-Next engine (build/qfn-turing/strata)
bash tools/build_qfn_turing.sh

# 3. Generate an isolated 0.1.72 Turing launch/benchmark profile (enforces all 5 zero flags)
bash tools/turing-run.sh python3 tools/qfn_iq3xxs_0172_profile.py \
  --source .turing/launch/qfn-iq3s-256k.json \
  --out .turing/launch/bench-qfn-0172-opt.json \
  --strip-api-key

# 4. Run interleaved end-to-end A/B benchmark (requires GPU free)
bash tools/turing-run.sh /home/eesdf/.local/share/strata/terminal/0.1.56/python/bin/python3 \
  tools/qfn_turing_bench.py \
  --config .turing/launch/bench-qfn-0172-base.json \
  --candidate-config .turing/launch/bench-qfn-0172-opt.json \
  --compare-builds \
  --out .turing/bench-ab-run \
  --rounds 2 --max-new 256 --long-words 18000 --retrieval
```

---

## Documentation & Upstream Links

- **Strata-Turing docs**: [docs/TURING.md](docs/TURING.md) · [2026-12-02 0.1.72 Report](bench/results/2026-12-02-titan-rtx-0172-turing/README.md) · [2026-11-16 IQ3_XXS Practical Report](bench/results/2026-11-16-titan-rtx-iq3xxs-practical/README.md) · [Workspace Rules (AGENTS.md)](AGENTS.md)
- **Upstream Strata**: [Niko1221/Strata](https://github.com/Niko1221/Strata) · [Engine Details](docs/DETAILS.md) · [Models](docs/MODELS.md) · [Terminal Guide](docs/TERMINAL_LAUNCH.md) · [MIT License](LICENSE)
