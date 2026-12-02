# TITAN RTX End-to-End & Kernel A/B Report — Strata 0.1.72 Turing Optimizations (2026-12-02)

## Node & Workload

- **GPU**: 1× NVIDIA TITAN RTX (24 GiB VRAM, Turing `sm_75`, 72 SMs, 64 KiB opt-in shared memory, PCIe 3.0 x16 @ 9.8 GB/s)
- **CPU**: Intel Xeon E5-2680 v4 (14C / 28T Broadwell, AVX2/FMA/F16C)
- **RAM**: 64 GB DDR4 (2× 32 GB DIMMs, ~60.4 GiB usable)
- **Model**: Qwen3.8-Flash-Next (QFN), ISTA-DASLab `IQ3_XXS` + BF16 N-gram table, DFlash2 (`q4_0-selq4`, `--spec 6 --draft-conf 0.5`), 262,144 context, INT8 KV (32,768 resident cells), `--pool-workers 13 --aux-cpus 14 --vram-reserve-mib 512 --prefill auto:32768`
- **Owner-required zero flags**: `STRATA_ROUTE_PRIOR=0`, `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_KVA=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_HC_Q8=0` (explicitly set to `0` in all runs)
- **Toolchain**: project-local CUDA 13.0 / GCC 14.4 (`.turing/toolchain`)
- **Server**: `terminal/serve/server.py` (Strata `v0.2.24`, SHA-256 `bee0bc228ad7b201`)
- **Commit**: `97285a6c7` (on top of upstream `v0.2.24` / engine `0.1.72`)
- **Executables**:
  - Live `0.1.67` baseline: `.turing/engines/upstream-0.1.67/strata` (`46ea34650f416bb4`)
  - Clean `0.1.72` baseline: `.turing/engines/local-0.1.72-base/strata` (`f58bfc3b04747713`)
  - Round 1 optimized `0.1.72`: `build/qfn-turing/strata` (`0e4e7bb68919e8f7`)
  - Round 2 final optimized `0.1.72`: `build/qfn-turing/strata` (`afa5f34fa93b171b`)

## Experiment 1: Live `0.1.67` vs Optimized `0.1.72` + Turing Profile

Interleaved AB / BA (`--rounds 2 --max-new 256 --long-words 4096 --retrieval --warmup-rounds 1 --warmup-tokens 64`), same model files, same server, same prompts and sampling (`tools/qfn_turing_bench.py`).

| Case | Metric | `0.1.67` live (r0 / r1, mean) | Optimized `0.1.72` (r0 / r1, mean) | Delta |
|---|---|---:|---:|---:|
| `code` (34→256 tok) | Decode tok/s | 97.6 / 97.1 (**97.4**) | 104.1 / 101.0 (**102.6**) | **+5.3%** |
| `code` (34→256 tok) | Decode ms | 2623.8 / 2636.0 (2629.9) | 2458.0 / 2534.1 (2496.1) | **-5.1%** |
| `korean` (37→256 tok) | Decode tok/s | 71.3 / 71.1 (**71.2**) | 79.0 / 79.3 (**79.2**) | **+11.2%** |
| `korean` (37→256 tok) | Decode ms | 3588.5 / 3600.9 (3594.7) | 3242.3 / 3227.6 (3235.0) | **-10.0%** |
| `long` (4,409→23 tok) | Prefill tok/s | 1256.7 / 1259.4 (1258.1) | 1255.8 / 1253.5 (1254.7) | -0.3% (PCIe-bound) |
| `long` (4,409→23 tok) | Decode tok/s | 74.9 / 74.8 (74.9) | 74.9 / 75.9 (75.4) | +0.7% |
| `long` retrieval | Exact 3-code match | 2 / 2 (`True`) | 2 / 2 (`True`) | Pass |
| Host RAM | `strata-host` RSS | 48.46 GiB | 48.51 GiB | +43 MiB |
| GPU VRAM | Free after 8 verify graphs | 599 MiB | 559 MiB | 10,330 resident slots |

## Experiment 2: Clean `0.1.72` vs Optimized `0.1.72` (Identical Profile, 19K Prompt)

Isolates our three `sm_75` CUDA source patches (`iq_kernels.cu` pure-ALU sign negation, `gdn_tc.cuh` Turing FP16 tensor-core chunked GDN, `dflash2.cu` Turing Q4_0 variant tuning + INT8 TC batch) with identical `0.1.72` base code and identical environment flags (`--rounds 2 --max-new 256 --long-words 18000 --retrieval --warmup-rounds 1 --warmup-tokens 64`).

| Case | Metric | Clean `0.1.72` (r0 / r1, mean) | Optimized `0.1.72` (r0 / r1, mean) | Delta |
|---|---|---:|---:|---:|
| `long` (19,048→23 tok) | Prefill tok/s | 2150.0 / 2138.6 (**2144.3**) | 2260.1 / 2256.7 (**2258.4**) | **+5.3%** |
| `long` (19,048→23 tok) | Prefill ms | 8859.5 / 8906.8 (**8883.2**) | 8428.0 / 8440.5 (**8434.3**) | **-448.9 ms (-5.1%)** |
| `long` (19,048→23 tok) | TTFT | 8.921 / 8.969 s (**8.945 s**) | 8.489 / 8.502 s (**8.496 s**) | **-449 ms (-5.0%)** |
| `long` (19,048→23 tok) | Total time | 9.239 / 9.287 s (**9.263 s**) | 8.823 / 8.836 s (**8.830 s**) | **-433 ms (-4.7%)** |
| `long` retrieval | Exact 3-code match | 2 / 2 (`True`) | 2 / 2 (`True`) | Pass |
| `korean` (37→256 tok) | Decode tok/s | 76.3 / 76.2 (**76.3**) | 78.8 / 78.6 (**78.7**) | **+3.2%** |
| `code` (34→256 tok) | Decode tok/s | 103.2 / 103.2 (**103.2**) | 104.0 / 104.0 (**104.0**) | **+0.8%** |
| Host RAM | `strata-host` RSS | 48.52 GiB | 48.52 GiB | +4 MiB |

Note: on the 23-token tail after the 19K prompt, clean `0.1.72` offered 22 drafts (16 accepted, 68.2 tok/s) vs optimized `0.1.72` offering 24 drafts (16 accepted, 65.1 tok/s, +15 ms), well outweighed by the -449 ms prefill reduction.

## Experiment 3: Round 2 Final — Clean `0.1.72` vs Round 2 Optimized `0.1.72` (19K Prompt)

Adds pure-ALU IQ2/IQ3 sign negation to `engine/src/prefill/moe_fused_iq.cu` (`signed4_nib` / `signed8_ksigns` / `signed8_byte`) plus the verified Round 2 Turing profile switches (`STRATA_PF_FUSED_TILE=64`, `STRATA_SM86_DOWN_WS=1`, `STRATA_SPEC_COST=1`, and bit-exact pipeline switches `STRATA_TSUM=1`, `STRATA_SMALL_UNR=3`, `STRATA_GR_NORM_FAST=1`, `STRATA_SH_STREAM=1`, `STRATA_TOPK_SAMPLE=1`, `STRATA_SCORES_HALVE=1`, `STRATA_SCORES_THREAD=1`, `STRATA_FUSE_WAIT=2`, `STRATA_FUSE_DECODE=1`, keeping `STRATA_ADAPT_NOWAIT=0` and all five zero flags). Same interleaved AB/BA protocol (`--rounds 2 --max-new 256 --long-words 18000 --retrieval --warmup-rounds 1 --warmup-tokens 64`).

| Case | Metric | Clean `0.1.72` (r0 / r1, mean) | Round 2 Final `0.1.72` (r0 / r1, mean) | Delta |
|---|---|---:|---:|---:|
| `long` (19,048→23 tok) | Prefill tok/s | 2166.3 / 2151.3 (**2158.8**) | 2284.0 / 2276.6 (**2280.3**) | **+5.6%** |
| `long` (19,048→23 tok) | Prefill ms | 8792.8 / 8854.3 (**8823.6**) | 8339.9 / 8366.7 (**8353.3**) | **-470.3 ms (-5.3%)** |
| `long` (19,048→23 tok) | TTFT | 8.854 / 8.907 s (**8.881 s**) | 8.401 / 8.427 s (**8.414 s**) | **-467 ms (-5.3%)** |
| `long` (19,048→23 tok) | Total time | 9.171 / 9.223 s (**9.197 s**) | 8.733 / 8.761 s (**8.747 s**) | **-450 ms (-4.9%)** |
| `long` retrieval | Exact 3-code match | 2 / 2 (`True`) | 2 / 2 (`True`) | Pass |
| `korean` (37→256 tok) | Decode tok/s | 76.7 / 76.8 (**76.8**) | 79.3 / 79.0 (**79.2**) | **+3.1%** |
| `korean` (37→256 tok) | Decode ms | 3337.2 / 3332.1 (**3334.7**) | 3227.3 / 3241.9 (**3234.6**) | **-100.1 ms (-3.0%)** |
| `code` (34→256 tok) | Decode tok/s | 103.7 / 103.2 (**103.5**) | 104.3 / 104.2 (**104.3**) | **+0.8%** |
| `code` (34→256 tok) | Decode ms | 2468.9 / 2480.7 (**2474.8**) | 2454.9 / 2456.5 (**2455.7**) | **-19.1 ms (-0.8%)** |
| GPU VRAM | Free after 8 verify graphs | 559 MiB | 559 MiB | 10,330 resident slots |

## Round 2 Tested & Rejected (Reverted / Not Enabled)

All candidates below were directly A/B benchmarked on this TITAN RTX and discarded because they regressed E2E latency or throughput:

- **`dense_i8_tc` `sm_75` per-format thresholds (`T>=5/7/8` in `native_mmvq.cu`)**: faster in standalone micro-benchmarks (`1.05x–1.73x` at `T=5..8`), but regressed E2E CUDA-graph multi-stream decode (`code` `104.0 -> 102.6 tok/s` -1.4%, `korean` `79.0 -> 77.5 tok/s` -1.9%, `long` decode `67.1 -> 64.1 tok/s` -4.5%, identical `code` drafts 227/205) due to SM occupancy/overlap contention with `STRATA_SIDE_MIXER=2`. Reverted to upstream `min_t=9`.
- **Turing FP16 TC `gr_upmix` fusion (`kernels.cu`, `STRATA_HC_UPMIX=1`)**: bitwise identical to `cuBLAS FP16 + gr_mix_r` for `T=7..2048` (`0.00e+00`), but `0.86x–0.90x` slower (`0.777` vs `0.698 ms` at `T=2048`) due to Turing's 6 MB L2 cache thrashing on the epilogue's strided `R` reads. Reverted.
- **`--spec 7` (window 8)**: `code` `102.7 -> 96.3 tok/s` (-6.2%), `korean` `77.2 -> 75.9 tok/s` (-1.7%) — extra CPU expert misses on rejected 7th drafts overwhelm the dual-channel DDR4 CPU pool (23.6 GB/s).
- **`--spec 5` (window 6)**: `code` `104.1 -> 102.0 tok/s` (-2.0%), `long` decode `67.05 -> 63.15 tok/s` (-5.8%), only `korean` +0.8% (`78.9 -> 79.6`). `--spec 6` + `STRATA_SPEC_COST=1` remains the optimal balance.
- **`STRATA_ADAPT_NOWAIT=1`**: `code` `103.9 -> 103.7`, `korean` `78.8 -> 77.7`, `long` decode `67.1 -> 65.0` (-3.1%) plus non-deterministic replies; kept `0`.

## Kernel Micro-Benchmarks (TITAN RTX `sm_75`)

- **Pure-ALU IQ2/IQ3 sign negation in fused prefill (`moe_fused_iq.cu`)**:
  - Parity: `prefill_decode_golden` **0 of 5,242,880 values differ, 144/144 digests identical**; `prefill_fused_iq_test --no-timing` **11/11 pairs PASS**.
  - Warm interleaved micro-bench (`T=1024, E=64`, `TILE=128`): `-1.0% to -1.8%` across all 6 IQ pairs (`IQ3_XXS/IQ4_NL 3.222 -> 3.190 ms`, `IQ2_XXS/Q2_0 2.817 -> 2.766 ms`).
  - `STRATA_PF_FUSED_TILE=64` vs `128` at `avg=160` on full-power TITAN RTX: **`+14.1% to +20.4%`** (`IQ3_XXS/IQ4_NL 3.190 -> 2.681 ms`, `IQ2_XXS/Q2_0 2.766 -> 2.298 ms`, bitwise equal).
- **Zero-spill MoE down kernels (`STRATA_SM86_DOWN_WS=1`, `iq_multi_parity --bench`, `EXP_MODE=8`, 0 failures bitwise equal)**:
  - `+3.3% to +5.1%` across all IQ2/IQ3 formats (`IQ3_XXS/Q2_0 m=4: 140.7 -> 135.8 us`, `m=8: 265.0 -> 255.9 us`; eliminates 64 B stack spills on `IQ4_NL` down).

- **Pure-ALU IQ2/IQ3 sign negation (`iq_kernels.cu`, `iq_multi_parity --bench`, `STRATA_EXP_MODE=8`, 0 failures, bitwise equal)**:
  - `IQ3_XXS / Q2_0`: `m=1 125.6→97.7 us` (1.29x), `m=2 135.8→111.2 us` (1.22x), `m=4 170.0→140.3 us` (1.21x), `m=8 313.8→264.1 us` (1.19x)
  - `IQ3_S / Q2_0`: `m=1 135.7→105.5 us` (1.29x), `m=2 148.3→118.7 us` (1.25x), `m=4 177.2→147.5 us` (1.20x), `m=8 338.9→278.9 us` (1.22x)
  - `IQ2_XXS / IQ2_XS / IQ2_S`: +1–2% across `m=1..8`
- **Turing FP16 TC chunked GDN (`gdn_tc.cuh`, `kernels.cu`)**:
  - `gdn_rec_parity --bench --max-t 2048`: `2.24 → 0.95 ms/layer` (**2.36x**), 0 failures (`<= 1.27e-6` vs FP64)
  - Production-linked `gdn_harness --T 512 --bench` (fused output norm): recurrence `0.752 → 0.343 ms` (**2.19x**), total GDN layer `0.895 → 0.485 ms` (**1.85x**), PASS (`ref_y=2.89e-4`)
- **Turing DFlash2 Q4_0 GEMM (`dflash2.cu`, `dflash2_q4_parity` 40/40 PASS)**:
  - `ncols=8` (`variant 41`/`30` vs `variant 17`, bitwise identical): `gate+up 56.3→46.9 us` (1.20x, 471.7 GB/s), `down 35.3→30.9 us` (1.14x), `qkv 29.6→23.7 us` (1.25x), `fc 57.2→38.5 us` (1.49x), `akp 6.8→5.8 us` (1.17x), `sel 6.2→5.0 us` (1.24x)
  - `ncols=64` batch (`STRATA_DF2_BATCH_TC=1` vs `8×v41`): 1.05x–1.29x across `down/qkv/o/fc` (~20.5% faster than upstream `8×v17`)

## Limits & Not Tested Yet

- End-to-end prompts tested up to 19,048 tokens (2 rounds AB/BA each), not a 35-request sustained 256K session or 2-concurrent-request run.
- All three retrieval checks (`4,409` and `19,048` tokens) passed exact 3-marker extraction; broader quality benchmarks (perplexity/KL) were not run beyond unit parity tests.
