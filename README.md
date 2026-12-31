# Strata-Turing

[![Base](https://img.shields.io/badge/Strata-v0.2.47%20%7C%20engine%200.1.99-blue)](https://github.com/Niko1221/Strata)
[![Target](https://img.shields.io/badge/CUDA-Turing%20sm__75-76B900)](docs/TURING.md)
[![CPU](https://img.shields.io/badge/CPU-AVX2%20Zero--Skip-orange)](engine/src/nemochonk/ncx/ncx_cpu_expert_avx2.cpp)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Strata-Turing** is a high-performance **NVIDIA Turing (`sm_75`) + AVX2 CPU** optimization fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (upgraded to **`v0.2.47` / engine `0.1.99`**) for running 95B MoE models (**`NemoChonk-Nano-95B-A7B Ultra`**, supporting up to **256K context** via `--ctx 262144`) on a single 2018 **TITAN RTX (24 GiB, `sm_75`) + Xeon E5-2680 v4 + 64 GB DDR4** workstation — reaching **2,213.9 tok/s** at 16K prefill (`--ctx 262144`, P15 super-batch `NCX_PP_CHUNK=4096`), **67.7 tok/s** 6-prompt DMTP-5 average, and **109.2 tok/s** greedy / **110.2 tok/s** sampled lossless DMTP-5 peaks (measured at `--ctx 32768`).

Built for Turing GPU owners (**TITAN RTX**, **RTX 2080 Ti**, **RTX 2080 / 2070 / 2060**, **Tesla T4**, **Quadro RTX 5000–8000**) running large sparse MoE models with PCIe 3.0 expert tiering + AVX2 CPU miss offload.

> **Upstream attribution**: Forked from [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT License, see [LICENSE](LICENSE)). All upstream licenses, credits, and documentation remain intact. Selected Turing/AVX2 patches have been merged or submitted upstream ([#11384](https://github.com/Niko1221/Strata/pull/11384) **merged in Strata `v0.2.47`**, [#11385](https://github.com/Niko1221/Strata/pull/11385), [#11395](https://github.com/Niko1221/Strata/pull/11395)).

---

## Headline Results — `v0.2.44-turing` on TITAN RTX 24 GiB (`sm_75`)

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B Ultra`, 95B / 7B active, MXFP4 experts)

Measured head-to-head on the same TITAN RTX (`sm_75`, 72 SMs, PCIe 3.0) + Xeon E5-2680 v4 (14c/28t, AVX2) + 64 GB DDR4 (`--ctx 32768 --ram-gib 42.2 --cpu-experts 14 --tmax 1024`, `NCX_PP_CHUNK=12288`, all five quality shortcuts explicitly disabled; serving supports up to `--ctx 262144` via elastic VMM KV):

| Benchmark | Stock `v0.2.41` (baseline) | Old `v0.2.40-turing` | **`v0.2.44-turing` (this branch)** | Gain |
|---|---:|---:|---:|---|
| **`s5check` quant parity** | PASS | PASS | **PASS** (`MXFP4 max_err = 0.000`) | Bit-exact |
| **Prefill 512** (`ncx bench`) | `350.2 tok/s` | `349.2 tok/s` | **`400.8 tok/s`** | **+14.8%** vs `v0.2.40` |
| **Prefill 4096** (`ncx bench`) | `543.5 tok/s` | `935.7 tok/s` | **`1,119.0 tok/s`** | **+19.6%** vs `v0.2.40` (**2.06×** vs stock) |
| **Prefill 16384** (`ncx bench`) | `532.1 tok/s` | `1,197.9 tok/s` (13.68 s) | **`1,525.0 tok/s`** (10.74 s) | **+27.3%** vs `v0.2.40` (**2.87×** vs stock) |
| **Plain Decode 128 (`--spec 0`)** | `58.1 tok/s` | `72.74 tok/s` | **`78.90 tok/s`** (`NCX_OVERLAP=1`) / `74.77` (`0`) | **+8.5%** vs `v0.2.40` (**+35.8%** vs stock) |
| **SPEC 6-Prompt Plain Avg** | — | `51.9 tok/s` | **`56.3 – 56.5 tok/s`** | **+8.5% – +8.9%** |
| **SPEC 6-Prompt DMTP-5 Avg** | — | `62.3 tok/s` | **`67.7 tok/s`** (`OVERLAP=0`) | **+8.7%** |
| **SPEC DMTP-5 Greedy Peak (p4)** | — | `95.5 tok/s` (p3 `96.3`) | **`109.2 tok/s`** (`OVERLAP=0`: `108.9`) | **+14.3%** (5/6 prompts 256/256 bit-exact) |
| **`serve` Lossless Sampled (`T=1.0, min_p=0.005`)** | — | — | **`64.8 – 110.2 tok/s`** (DMTP-5 + P20 batch sampler) | 100% lossless rejection sampling |
| **`serve` Greedy + Reversible `--cvec 0.7`** | — | — | **`123.6 – 129.8 tok/s`** (`cvec=0/1` toggle verified) | Per-request reversible steering |

Full reproducible report: [bench/results/2026-12-26-titan-rtx-nemochonk-v0244-turing/README.md](bench/results/2026-12-26-titan-rtx-nemochonk-v0244-turing/README.md)

---

## What's Optimized for Turing (`sm_75`) & AVX2

Every optimization below is verified with parity tests (`s5check`, Golden KL = `0.0`, byte-exact CPU/GPU layout verification) and real hardware benchmarks:

| Optimization | Files | What It Does | Measured Effect / Upstream PR |
|---|---|---|---|
| **Single-stage SMEM `ncx_pp_trunk` (`PP_STAGES=1`)** | [`ncx_pp_trunk.cuh`](engine/src/nemochonk/ncx/ncx_pp_trunk.cuh) | Turing lacks `cp.async`; `PP_STAGES=1` halves SMEM (`50 → 25 KiB` X16, `34 → 17 KiB` X8) for 2× CTA occupancy | +0.75%–1.12% PP, `KL=0.0` ([PR #11384](https://github.com/Niko1221/Strata/pull/11384), **merged in `v0.2.47`**) |
| **AVX2 Col-Major Zero-Skip W2 + Pure-DMA `stc`** | [`ncx_cpu_expert_avx2.cpp`](engine/src/nemochonk/ncx/ncx_cpu_expert_avx2.cpp), [`ncx_kernels.cu`](engine/src/nemochonk/ncx/ncx_kernels.cu), [`ncx_main.cu`](engine/src/nemochonk/ncx/ncx_main.cu) | Repacks host-RAM MXFP4 W2 col-major for AVX2 zero-skip (`6`-strip batch-invariant, E8M0 spec-exact), while GPU VRAM stays native row-major via coalesced 4-expert batched `st`-only unrepack (copy stream `stc` stays 100% pure DMA) | +2–3% decode on TITAN RTX / +3–6% on 11 GiB cards, `0/46,080` split diff, `KL=0.0` ([PR #11385](https://github.com/Niko1221/Strata/pull/11385)) |
| **`sm_75` INT8 `m8n8k16` Grouped MoE Prefill** | [`ncx_expert_grouped_i8.inc`](engine/src/nemochonk/ncx/ncx_expert_grouped_i8.inc), [`ncx_expert_grouped.inc`](engine/src/nemochonk/ncx/ncx_expert_grouped.inc), [`ncx_oldtc_experts.cuh`](engine/src/nemochonk/ncx/ncx_oldtc_experts.cuh) | Enables 1-plane INT8 `mma.sync.aligned.m8n8k16` fused grouped prefill on `sm_75` and prevents `peer_oldtc` from intercepting `sm_75` into FP16 WMMA | **+19.6% 4K PP** (`935 → 1,119`), **+27.3% 16K PP** (`1,198 → 1,525 tok/s`) |
| **`sm_75` FP16 TC DSA (up to 256K) & GDP Chunk Prefill** | [`ncx_dsa_prefill.cuh`](engine/src/nemochonk/ncx/ncx_dsa_prefill.cuh), [`ncx_gdp_prefill.cuh`](engine/src/nemochonk/ncx/ncx_gdp_prefill.cuh), [`ncx_main.cu`](engine/src/nemochonk/ncx/ncx_main.cu) | Ports Turing FP16 Tensor-Core MQA attention & WY-chunked GDP recurrence to `sm_75`, and raises 256K `idx_tile()` from `16 → 32` (`+16 MiB` VRAM) so TC DSA indexer stays active at 128K–256K | Eliminates prefill attention/recurrence bottlenecks across 16K–256K; P15 `NCX_PP_CHUNK=4096` hits **`2,213.9 tok/s`** at 16K (`--ctx 262144`) |
| **`dp4a x16` Single-Token Trunk GEMV** | [`ncx_sm86_trunk.cuh`](engine/src/nemochonk/ncx/ncx_sm86_trunk.cuh), [`ncx_arch.hpp`](engine/src/nemochonk/ncx/ncx_arch.hpp) | Enables `k.trunk_dp = true` + 2-plane `expert_i8 = 2` + lossless `spec_mtp`/`spec_sampled` (`d=5`) defaults for `ArchClass::TURING` | Major decode trunk speedup + lossless sampled DMTP-5 out of the box |
| **Reversible `--cvec` Control Vectors & Image Super-Batch** | [`nc_kernels.cu`](engine/src/nemochonk/nc_kernels.cu), [`ncx_main.cu`](engine/src/nemochonk/ncx/ncx_main.cu), [`ncx_serve.inc`](engine/src/nemochonk/ncx/ncx_serve.inc) | Loads NCV1 steering vectors with full per-request `cvec=0/1` & `cvec_scale` isolation across live checkpoints, P15 super-batch checkpoints, and parked host-RAM conversations; enables P15 super-batch prefill on image-bearing prompts too | Instant stock ↔ steered toggle without cache cross-contamination; fast long-prompt vision prefill |
| **Codex CLI `/compact` Prefix-Cache Fix** | [`terminal/serve/responses.py`](terminal/serve/responses.py), [`terminal/serve/server.py`](terminal/serve/server.py) | Copies HTTP `x-codex-turn-metadata` / `session_id` headers into `client_metadata` and adds opt-in `codex_compaction_cache_fallback` history-prefix matching | Prevents full 50K–200K re-prefill during Codex `/compact` |

---

## Quickstart for Turing (`sm_75`) Owners

### 1. Clone & Build `ncx` (`sm_75-real`, Release)

Works with either a standard Linux CUDA 12/13 + GCC/CMake/Ninja environment or the checkout-isolated toolchain (`tools/bootstrap_turing_toolchain.sh`):

```sh
git clone https://github.com/comm3451/Strata-Turing.git
cd Strata-Turing

# Build the Turing sm_75 NemoChonk engine (outputs build/ncx-turing/ncx)
bash tools/build_nemochonk_turing.sh
```

### 2. Verify Quant Parity (`s5check`) & Run Benchmark

```sh
# 1) Quantization parity check (should print "s5check: PASS")
./build/ncx-turing/ncx s5check --model /path/to/NemoChonk-Nano-95B-A7B-Ultra.strata

# 2) Plain prefill + decode benchmark (--spec 0; try NCX_OVERLAP=1 on 24 GiB cards)
NCX_PP_CHUNK=12288 NCX_PP_DEFER=1 NCX_OVERLAP=1 \
./build/ncx-turing/ncx bench \
  --model /path/to/NemoChonk-Nano-95B-A7B-Ultra.strata \
  --prompts /path/to/prompts.json \
  --ids 512,4096,16384 --gen 128 \
  --ctx 32768 --ram-gib 42.2 --cpu-experts 14 --tmax 1024 --spec 0

# 3) Lossless DMTP-5 speculative decode benchmark (--spec 1; NCX_OVERLAP=0 recommended for DMTP-5)
NCX_PP_CHUNK=12288 NCX_PP_DEFER=1 \
./build/ncx-turing/ncx spec \
  --model /path/to/NemoChonk-Nano-95B-A7B-Ultra.strata \
  --dmtp5 /path/to/NemoChonk-Nano-95B-A7B-DMTP5.strata \
  --prompts /path/to/prompts.json --gen 256 \
  --ctx 32768 --ram-gib 42.2 --cpu-experts 14 --tmax 1024
```

> **Tip for RTX 2080 Ti (11 GiB) / RTX 2080 (8 GiB) / Tesla T4 (16 GiB)**: Lower `--ram-gib` to match your free host RAM (keep 6–10 GiB headroom for OS), adjust `--cpu-experts` to your physical CPU cores, and try `--tmax 1024` + `NCX_PP_CHUNK=4096` (or `8192`) to keep maximum VRAM slots available for hot experts.

---

## All Measured Models on This TITAN RTX 24 GiB Workstation

| Model | Branch / Engine | Context | Prefill | Decode (`--spec 0` / Speculative) | Detailed Report |
|---|---|---:|---|---|---|
| **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B Ultra` + DMTP-5) | `main` (`v0.2.44` / `0.1.96`) | **256K** | **`1,525 tok/s`** (16K) / `1,119` (4K) | `78.9 tok/s` plain / **`67.7` avg, `109.2` greedy & `110.2` sampled peak** | [2026-12-26 Report](bench/results/2026-12-26-titan-rtx-nemochonk-v0244-turing/README.md) |
| **Qwen4-35B-A3B** (`UD-Q4_K_XL` + `BF16/IQ4_NL PLE` + `MTP Q8_0`) | `archive/v0.2.24-qfn-qwen4` (`q4_lite` `0.1.73`) | **256K–1M** | **`3,897.5 tok/s`** (19K, +43.8% Turing opt) | **`129.1 – 141.7 tok/s`** (`c=1`), `129.2 tok/s` agg (`parallel=4`) | [2026-12-04 Report](bench/results/2026-12-04-titan-rtx-qwen4-35b-a3b/README.md) |
| **Qwen3.8-Flash-Next (QFN)** (`IQ3_XXS` + BF16 N-grams + DFlash2) | `archive/v0.2.24-qfn-qwen4` (`v0.2.24` / `0.1.72`) | **256K** | **`2,280.3 tok/s`** (19K) | **`104.3 tok/s`** code / `79.2 tok/s` Korean | [2026-12-02 Report](bench/results/2026-12-02-titan-rtx-0172-turing/README.md) |

All benchmarks enforce the owner's zero-shortcut quality policy: `STRATA_ROUTE_PRIOR=0`, `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_KVA=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_HC_Q8=0`.

---

## Documentation & Links

- **Fork Technical Notes**: [docs/TURING.md](docs/TURING.md) · [AGENTS.md](AGENTS.md)
- **Benchmark Archive**:
  - [2026-12-26 NemoChonk-Nano-95B-A7B `v0.2.44-turing` Report](bench/results/2026-12-26-titan-rtx-nemochonk-v0244-turing/README.md)
  - [2026-12-04 Qwen4-35B-A3B TITAN RTX Report](bench/results/2026-12-04-titan-rtx-qwen4-35b-a3b/README.md)
  - [2026-12-02 QFN `0.1.72` Turing Report](bench/results/2026-12-02-titan-rtx-0172-turing/README.md)
  - [2026-11-16 QFN Practical Report](bench/results/2026-11-16-titan-rtx-iq3xxs-practical/README.md)
- **Upstream Strata**: [Niko1221/Strata](https://github.com/Niko1221/Strata) · [Engine Details](docs/DETAILS.md) · [Models](docs/MODELS.md) · [Terminal Guide](docs/TERMINAL_LAUNCH.md) · [MIT License](LICENSE)
