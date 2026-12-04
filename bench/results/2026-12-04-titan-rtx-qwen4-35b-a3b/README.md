# TITAN RTX End-to-End Report — Qwen4-35B-A3B (`q4_lite`, PR #7774 + #7782) (2026-12-04)

## Node & Workload

- **GPU**: 1× NVIDIA TITAN RTX (24 GiB VRAM, Turing `sm_75`, 72 SMs, 64 KiB opt-in shared memory, PCIe 3.0 x16 @ 9.8 GB/s)
- **CPU**: Intel Xeon E5-2680 v4 (14C / 28T Broadwell, AVX2/FMA/F16C)
- **RAM**: 64 GB DDR4 (2× 32 GB DIMMs, ~60.4 GiB usable)
- **Engine build**: Isolated `q4_lite` build (`.turing/build-q4lite/strata`, engine `0.1.73`, CUDA `75-real;75-virtual`, project-local CUDA 13.0 / GCC 14.4) from upstream `Niko1221/Strata` PR `#7774` (`ac85058ca`) + server commits from PR `#7782` (`c938e3ff9`, `411887d78`) in an isolated worktree (`.turing/worktrees/qwen4-pr7774`). Main branch (`v0.2.24` / `0.1.72` QFN) remained untouched.
- **Model**: `unsloth/Qwen4-35B-A3B-GGUF` — `UD-Q4_K_XL` (40-layer trunk split + `--compat-bf16` pack, 10,240 uniform 40×256 expert profile) + `MTP Q8_0` sidecar (`mtp/rt`, 1,955–1,958 MiB VRAM)
- **Owner-required zero flags**: `STRATA_ROUTE_PRIOR=0`, `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_KVA=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_HC_Q8=0` (explicitly set to `0` in all configs)

---

## Experiment 1: Single-User (`c=1`, 256K Context, `IQ4_NL PLE`) — Qwen4-35B-A3B vs QFN `0.1.72` Final

Same prompts, sampling (`temperature=0`, `enable_thinking=False`), `max-new 256`, `19K` 3-code retrieval (`--long-words 18000 --retrieval --warmup-rounds 1 --warmup-tokens 64`) via `tools/qfn_turing_bench.py` (`--rounds 1` for Qwen4 `--spec 2` vs `--spec 4`; QFN reference is the 2-round AB/BA mean from [2026-12-02 TITAN RTX 0.1.72 Report](../2026-12-02-titan-rtx-0172-turing/README.md)).

| Metric | QFN `IQ3_XXS` + BF16 N-grams + DFlash2 (`0.1.72` opt) | Qwen4-35B `UD-Q4_K_XL` + MTP (`--spec 2`) | Qwen4-35B `UD-Q4_K_XL` + MTP (`--spec 4`) |
|---|---:|---:|---:|
| **`code`** (256 tok decode) | 104.3 tok/s (2455.7 ms) | 128.3 tok/s (1995.1 ms, 129/132 drafts) | **141.7 tok/s** (1806.5 ms, 163/186 drafts) |
| **`korean`** (256 tok decode) | 79.2 tok/s (3234.6 ms) | **123.3 tok/s** (2076.5 ms, 122/138 drafts) | 117.9 tok/s (2170.6 ms, 139/216 drafts) |
| **`19K` prefill** (19,059 / 19,048 tok) | 2,280.3 tok/s (TTFT 8.414 s) | 2,703.1 tok/s (TTFT 7.105 s) | **2,711.3 tok/s** (TTFT 7.083 s) |
| **`19K` decode** (23 tok) | 65–75 tok/s | 106.6 tok/s (11/17 drafts) | **124.7 tok/s** (15/19 drafts) |
| **`19K` retrieval** (`729183, 416927, 853204`) | Exact (`True`) | Exact (`True`) | Exact (`True`) |
| **VRAM resident experts** | 10,330 / ~20,480 (~50%) | **8,688 / 10,240 (84.8%)** | **8,688 / 10,240 (84.8%)** |
| **Decode VRAM hit rate** | ~80%+ | **97.3% – 97.9%** | **97.5% – 98.2%** |
| **Host RAM RSS** | 48.52 GiB | **38.13 GiB** | **38.13 GiB** |
| **VRAM free after graph capture** | 559 MiB | 613 MiB | 579 MiB |

---

## Experiment 2: 4-Slot Parallel Subagent Workload (`--parallel 4`, 4 × 256K, `IQ4_NL PLE`)

Config: `parallel: 4`, `--max-context 262144 --kv int8 --kv-resident 20480 --prefill 2048 --spec 2 --spec-min-p 0.5`, `STRATA_PIPED_CONCURRENT=1`, `IQ4_NL PLE` (`--ple-io ram`).
Allocation: 4 slot sessions on CUDA0 (`2.60 GiB` VRAM), **7,344 / 10,240 experts (71.7%)** resident in VRAM (`665 MiB` free after verify graph capture), `2.58 GiB` pinned KV RAM per slot, **48.19 GiB** Host RAM RSS.

### 2A. 4 Simultaneous 256-Token Writers (2 Code + 2 Korean, 1,024 Tokens Total)

- **Wall-clock time**: `7.92 s` → **129.2 tok/s wall aggregate** (engine batch throughput: **134.3 rows/s**, `25.51 ms/window`, **95.3% VRAM hit rate**)
- **Per-stream speeds**: `39.4`, `34.1`, `35.9`, `37.6 tok/s` (`TTFT 0.30–1.44 s`)

### 2B. Mixed Subagent Workload: 3 Simultaneous 256-Token Writers + 1 Simultaneous 19K-Token Reader

- **Writers (`mix_w0_sql`, `mix_w1_rust`, `mix_w2_ko_db`)**: Started with **no serial queue stall** (`TTFT 0.36–0.96 s`) and streamed continuously at **15.2 – 15.7 tok/s each** during concurrent prefill.
- **19K Reader (`mix_r_19k`, 19,059 tok)**: Prefilled at **1,288.8 tok/s** (`TTFT 15.79 s`), decoded `33.8 tok/s`, exact 3-code retrieval (`729183, 416927, 853204`).

### Sustained Live Session Observations (`IQ4_NL PLE`, `parallel=4`, `RLIMIT_MEMLOCK=infinity`)

Observed in real interactive multi-turn agent usage (`qwen4-35b-p4-256k.engine.log`, 2026-12-04):
- **163K – 176.8K context single-stream turns**: sustained **111.1 – 112.7 tok/s** (including a 10,802-token generation at `111.1 tok/s`), **98.4% – 98.8%** decode VRAM hit rate, **94.6% – 95.2%** KV streaming VRAM hit rate.
- **Sustained 2-way parallel batch (`RLIMIT_MEMLOCK=infinity`, PLE locked in RAM)**: 4,078 windows, avg `2.00 rows`, `15.73 ms/window`, **127.0 rows/s**, **99.5% VRAM hit rate**.

---

## Experiment 3: 1M Native Max Context + `BF16 PLE` Verification (`parallel=1`, `2026-12-05`)

- **PLE table**: `unsloth/Qwen4-35B-A3B-GGUF` `engram/Qwen4-35B-A3B-engram-BF16.gguf_file` (`38.15 GiB`, `dims=(128, 160003584)`, `GGML_TYPE_BF16`, SHA-256 verified) via NVMe `--ple-io direct` (**`104,477 rows/s`** direct read probe).
- **Important 64 GB RAM constraint discovered (`--batch N` allocates `N + 1` KV copies)**:
  - With `--max-context 1048576 --kv int8 --kv-resident 20480`, each KV copy takes **`10.31 GiB` pinned RAM**.
  - `parallel=2` at `1M` allocated `1 main + 2 batch = 30.93 GiB` non-swappable pinned KV RAM before loading the `19.92 GiB` expert arena, causing Linux OOM / system freeze on 64 GB RAM (`60.4 GiB` usable). Removed and replaced with `p1` (`parallel=1`, 1×1M) as default and `p2-512k` (`parallel=2`, 2×512K = `15.47 GiB` pinned KV) as the multi-slot option.
- **Verified Smoke Test (`tools/turing-serve-qwen4-1m.sh`, `p1`, `1,048,576` context, `--kv int8`, `BF16 PLE`, anti-language-mixing `sampling` defaults: `temperature=0.7`, `top_p=0.9`, `top_k=20`, `min_p=0.05`, `presence_penalty=0.0`, `repetition_penalty=1.0`)**:
  - **Boot time**: **`37 s`** (including `18.7 s` cuBLAS GEMM warmup), zero swap growth (`131 MiB` flat).
  - **Memory**: **`38 GiB` RAM used / `22 GiB` available**; **`8,096 / 10,240` (79.1%) experts in VRAM** (`15.75 GiB`), **`572 MiB` VRAM free** after all verify graphs.
  - **Cold 1st Korean request (`200` tokens, `enable_thinking=false`)**: **`116.5 tok/s`** (`95 / 103` MTP drafts accepted = `92.2%`, `94.2%` cold hit rate, clean Korean output without Chinese/English mixing).

---

## Experiment 4: Turing `sm_75` Engine Optimizations on `q4_lite` (A/B, `2026-12-05`)

Ported and implemented three `sm_75` CUDA optimizations in the isolated `q4_lite` worktree (`.turing/worktrees/qwen4-pr7774`):
1. **Turing FP16 Tensor-Core chunked GDN prefill** (`gdn_tc.cuh`, `kernels.cu`, 30 of 40 layers).
2. **Turing INT8 Tensor-Core fused K-quant prefill for `D_ROWS_K % 256 == 0`** (`moe_fused_iq.cu` adding `Q4_K`/`Q5_K`/`Q6_K` down under `STRATA_PF_FUSED_KQ=1` → **`40 of 40 layers`** on fused Tensor-Core kernels instead of plain dp4a int8).
3. **Turing `sm_75` serving profile flags** (`STRATA_GDN_TC=1`, `STRATA_GDN_CONVL2=2`, `STRATA_PA_V2T=1`, `STRATA_SELECT_SIMT=2`, `STRATA_SM86_DOWN_WS=1`, `STRATA_TSUM=1`, `STRATA_GR_UP75=1`, `STRATA_GU_SWIGLU=1`, `STRATA_SIDE_MIXER=2`, `STRATA_SH_STREAM=1`, `STRATA_FUSE_WAIT=2`, `STRATA_FUSE_DECODE=1`, etc.; all five owner zero flags kept `0`).

Same-day build comparison (`strata.base` vs optimized `strata`, `UD-Q4_K_XL` + `IQ4_NL PLE` + `MTP Q8_0`, `--spec 2`, 256K):

| Workload | Clean `q4_lite` (`strata.base`) | **Turing `sm_75` Optimized `q4_lite`** | Gain |
|---|---:|---:|---:|
| **`19K` prefill (`19,059` tok)** | `2,709.7 tok/s` (`7.087 s` TTFT) | **`3,897.5 tok/s` (`4.944 s` TTFT)** | **+43.8% (-2.143 s TTFT)** |
| **`code` decode (`256` tok)** | `127.9 tok/s` (`129/132` drafts) | **`129.1 tok/s` (`129/132` drafts)** | **+1.0%** |
| **`korean` decode (`256` tok)** | `124.4 tok/s` (`124/139` drafts) | **`125.9 tok/s` (`124/139` drafts)** | **+1.2%** |
| **`19K` decode (`23` tok)** | `138.0 tok/s` (`14/14` drafts) | **`140.8 tok/s` (`14/14` drafts)** | **+2.0%** |
| **`19K` 3-code retrieval** | Exact (`True`) | Exact (`True`) | Pass |

---

## Experiment 5: `soft_cjk_penalty: -5.0`, `1M × 2 (--kv k8v4)`, and Uncensored `Heretic-Q4_K_M` (`2026-12-05`)

- **`soft_cjk_penalty: -5.0`** (`logit_bias.py`, `server.py`): precomputes a `-5.0` GPU `logit_bias` over `58,903` CJK Hanzi + Japanese Kana tokens (0 Hangul/ASCII/code tokens touched, `8.7 μs` cached lookup per request):
  - Korean tech answers (`220` tok, `200` tok, `220` tok across `k8v4` and `Heretic`): **`0` CJK/Kana characters leaked** across all runs.
  - Explicit Chinese translation prompt: `"您好，今天天气真好！"` (**preserved**).
  - Explicit Japanese translation prompt: started in Japanese (`こんにちは、今日は`) then drifted back to Korean under `-5.0` (so `-5.0` strongly suppresses CJK/Kana leakage in Korean; use `-3.5` to `-4.0` if frequent Japanese output is needed).
- **`1M × 2 (--kv k8v4, BF16 PLE)` (`STRATA_PROFILE=p2-1m-k8v4`)**:
  - **Boot**: **`43.0 s`**, **`50 GiB` RAM used (`9.7 GiB` available)**, **`23,324 MiB` VRAM (`698 MiB` free)**.
  - **Single-stream Korean**: **`107.7 tok/s`** (`106/120` drafts, `0` CJK).
  - **2× simultaneous 1M-slot decode**: **`55.2 tok/s` + `50.7 tok/s` = `105.9 tok/s` aggregate** (`4.28 s` wall, `0` CJK).
- **Uncensored `synthetic0x/Qwen4-35B-A3B-Heretic-GGUF` (`Q4_K_M` + `Heretic MTP Q8_0` + `BF16 PLE`, `1M` `p1`, Turing `40/40` fused prefill)**:
  - **Boot**: **`34.0 s`**, **`36 GiB` RAM used (`23 GiB` available)**, **`9,264 / 10,240` (90.5%) experts resident in VRAM** (`532 MiB` free).
  - **Cold 1st Korean request (`220` tok, `soft_cjk_penalty: -5.0`)**: **`131.6 tok/s`** (`107/118` drafts = `90.7%`, **`97.9%`** cold VRAM hit rate, `0` CJK characters).
- **Not yet run**: multi-round A/B of `BF16 PLE` vs `IQ4_NL PLE`, `STRATA_EXPERT_V2K=1` decode A/B, and live run of `p2-512k`.
