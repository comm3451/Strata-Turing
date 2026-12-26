# TITAN RTX 24 GiB (`sm_75`) — NemoChonk-Nano-95B-A7B Ultra (`v0.2.44-turing`)

**Date**: 2026-12-26  
**Base Upstream**: `Niko1221/Strata` `v0.2.44` / engine `0.1.96` (`464a7bde8`)  
**Fork Branch**: `comm3451/Strata-Turing` `main` (built from `local-strata-0244-turing` `d01f5be07`, `sm_75-real`, Release, CUDA 13.0.88, GCC 14.4.0)

## Hardware & Environment

| Item | Value |
|---|---|
| GPU | 1× NVIDIA TITAN RTX 24 GiB (`sm_75`, 72 SMs, 6 MiB L2, PCIe 3.0 x16 @ 11.3–11.4 GB/s pinned H2D) |
| CPU | Intel Xeon E5-2680 v4 (14 cores / 28 threads, Broadwell AVX2/FMA) |
| RAM | 64 GB DDR4 (2× 32 GB, `--ram-gib 42.2` pinned expert tier) |
| Model | `NemoChonk-Nano-95B-A7B-Ultra.strata` (50.70 GB) + `NemoChonk-Nano-95B-A7B-DMTP5.strata` (1.07 GiB VRAM) |
| Enforced Zero Flags | `STRATA_ROUTE_PRIOR=0`, `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_KVA=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_HC_Q8=0` |
| Runtime Env | `NCX_PP_CHUNK=12288`, `NCX_PP_DEFER=1`, `NCX_SCRATCH_MAX=32`, `--tmax 1024`, `--cpu-experts 14`, `--ctx 32768` |
| Thermals (Cold Room ~8–10 °C) | Idle `18–22 °C` (`17.7 W`, 40% fan); 271 W full load peaked at **`51 °C`**, 40% min fan, `1920 MHz` boost |

## 1. Parity Verification (`s5check`)

```text
S2_E8P  code=7 n=2560 max|dec-ref16|=3.052e-05 (max|ref|=0.122) dot=1.07400 (want 1.07400) dot_fwht=-0.23514 (want -0.23514) OK
S3_K    code=3 n=2560 max|dec-ref16|=2.988e-05 (max|ref|=0.109) dot=1.46376 (want 1.46376) dot_fwht=-0.12287 (want -0.12287) OK
S8_K    code=8 n=2560 max|dec-ref16|=4.959e-05 (max|ref|=0.136) dot=1.24581 (want 1.24581) dot_fwht=0.06993 (want 0.06993) OK
MXFP4   code=9 n=2560 max|dec-ref16|=0.000e+00 (max|ref|=0.125) dot=-0.81887 (want -0.81887) dot_fwht=-0.66467 (want -0.66467) OK
s5check: PASS
```

## 2. Head-to-Head: `v0.2.40-turing` vs `v0.2.44-turing` (Same Session & Prompts)

### A. `ncx bench` (`--ids 512,4096,16384 --gen 128 --spec 0`)

| Metric | `v0.2.40-turing` (FP16 wmma PP) | `v0.2.44-turing` (`peer_oldtc` unpatched, `OVERLAP=0/1`) | **`v0.2.44-turing` (INT8 `m8n8k16` PP + `OVERLAP=1`)** | Gain vs `v0.2.40` |
|---|---:|---:|---:|---:|
| **Prefill 512** | `349.2 tok/s` (1.47 s) | — | **`400.8 tok/s`** (1.28 s) | **+14.8%** |
| **Prefill 4096** | `935.7 tok/s` (4.38 s) | `935.4 / 933.5 tok/s` | **`1,119.0 tok/s`** (3.66 s) | **+19.6%** |
| **Prefill 16384** | `1,197.9 tok/s` (13.68 s) | — | **`1,525.0 tok/s`** (10.74 s) | **+27.3%** |
| **Decode 128 (`--spec 0`)** | `72.74 tok/s` (hit `0.964`) | `74.77` (`OVERLAP=0`) / `78.70` (`OVERLAP=1`) | **`78.90 tok/s`** (hit `0.966`, `1.28 GiB` fetched, `0` SSD) | **+8.5%** |

### B. `ncx spec` (6 Prompts × 256 Tokens, Plain vs DMTP-5 Greedy)

| Prompt | `v0.2.40-turing` Plain / DMTP-5 | `v0.2.44-turing` (`OVERLAP=0`) Plain / DMTP-5 | `v0.2.44-turing` (`OVERLAP=1`) Plain / DMTP-5 | Match (`v0.2.44`) |
|---|---|---|---|---|
| `p0` | `54.9 / 59.6 tok/s` | `56.8 / 60.3 tok/s` (tau 1.35) | `59.2 / 61.5 tok/s` (tau 1.35) | `256/256` |
| `p1` | `47.1 / 44.7 tok/s` | `51.4 / 52.5 tok/s` (tau 1.48) | `49.8 / 51.1 tok/s` (tau 1.48) | `256/256` |
| `p2` | `51.2 / 47.7 tok/s` | `55.2 / 50.5 tok/s` (tau 1.34) | `53.6 / 49.0 tok/s` (tau 1.34) | `58/256` |
| `p3` | `55.4 / 96.3 tok/s` | `58.0 / 97.5 tok/s` (tau 3.20) | `58.4 / 97.5 tok/s` (tau 3.20) | `256/256` |
| `p4` | `49.2 / 95.5 tok/s` | `59.8 / 108.9 tok/s` (tau 4.40) | `62.1 / 109.2 tok/s` (tau 4.40) | `256/256` |
| `p5` | `55.0 / 65.2 tok/s` | `57.6 / 72.4 tok/s` (tau 2.56) | `57.5 / 72.2 tok/s` (tau 2.56) | `256/256` |
| **TOTAL** | **`51.9 / 62.3 tok/s`** (`50.3%` prefix match) | **`56.3 / 67.7 tok/s`** (`87.1%` prefix match, **+8.7%**) | **`56.5 / 67.0 tok/s`** (`87.1%` prefix match) | **5/6 exact** |

### C. `ncx serve` Protocol — Lossless Sampled (`T=1.0, top_p=1.0, min_p=0.005`) & Reversible `--cvec`

Using `ncx serve --dmtp5 ... --spec 1 --cvec ... --cvec-scale 0.7 --tmax 1024 --ram-gib 42.2 --cpu-experts 14`:

| Case (256 tokens generated) | Decode Time (`tg_ms`) | Decode Speed | Notes |
|---|---:|---:|---|
| `GREEDY_CVEC0` (`p0`, `cvec=0`) | `2,070.58 ms` | **`123.6 tok/s`** | Stock greedy + history-lookup/MTP |
| `GREEDY_CVEC1` (`p0`, `cvec=1`, `scale=0.7`) | `1,971.56 ms` | **`129.8 tok/s`** | Active cvec steering (`168/196` MTP accepted) |
| `GREEDY_CVEC0_REV` (`p0`, `cvec=0`) | `1,987.59 ms` | **`128.8 tok/s`** | Reversible return to stock |
| `SAMPLED_P0_T1` (`T=1.0, min_p=0.005, cvec=1`) | `3,461.02 ms` | **`74.0 tok/s`** | Lossless P20 `NcxBatchSampler` (`62/119` MTP acc) |
| `SAMPLED_P3_T1` (`T=1.0, min_p=0.005, cvec=1`) | `2,322.72 ms` | **`110.2 tok/s`** | Peak lossless sampled speed |
| `SAMPLED_P4_T1` (`T=1.0, min_p=0.005, cvec=1`) | `3,651.43 ms` | **`70.1 tok/s`** | Lossless sampled |
| `SAMPLED_P5_T1` (`T=1.0, min_p=0.005, cvec=1`) | `3,952.35 ms` | **`64.8 tok/s`** | Lossless sampled |

## Key Engineering Takeaway

In upstream `v0.2.44`, `ncx_oldtc_experts.cuh` introduced a `peer_oldtc` fallback (`g_grouped_on && !g_grouped_h_on && dev_sm >= 70 && dev_sm < 80`) that intercepted `sm_75` before `launch_expert_pairs_grouped` could invoke the Turing INT8 `m8n8k16` grouped expert kernel. Guarding `peer_oldtc` with `!(g_grouped_i8 > 0 && dev_sm >= 75)` unlocked **+19.9% 4K prefill (`933.5 → 1,119.0 tok/s`)** and **`1,525.0 tok/s` at 16K prefill**.
