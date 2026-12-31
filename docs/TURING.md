# Strata-Turing (`sm_75`) Notes — TITAN RTX 24 GiB + Xeon E5-2680 v4

This fork targets one **NVIDIA TITAN RTX (24 GiB, `sm_75`, 72 SMs, PCIe 3.0)** with a
**Xeon E5-2680 v4 (14c/28t, Broadwell AVX2)** and **64 GB DDR4 (2× 32 GB)**.
As of **2026-12-31**, `main` is upgraded to **Strata `v0.2.47` (engine `0.1.99`, upstream `03bfd7fa6`)**
— which now natively includes our upstreamed Turing `PP_STAGES=1` patch ([PR #11384](https://github.com/Niko1221/Strata/pull/11384), commit `214cc4599b`),
ALL-GPU elastic vision (`VisionElasticScope`), AVX-VNNI / hoisted Q8_K CPU expert support (`#10604`, `#11446`),
parallel VRAM hot-slot seeding (`seed_parallel`), `#12326` NemoChonk `tool_choice="none"` prompt-tool guard,
and `serve/caller.py` telemetry — layered with our full Turing `sm_75` + AVX2 optimization stack and all post-audit fixes below.
The previous `v0.2.24` QFN / `q4_lite` Qwen4 branch is preserved intact on `archive/v0.2.24-qfn-qwen4`.

## Strata `v0.2.47` (engine `0.1.99`) — Upstream Sync & `#11384` Native Absorption (2026-12-31)

- Merged upstream `v0.2.47` (`03bfd7fa6`), absorbing PR `#11384` (`PP_STAGES=1` in `ncx_pp_trunk.cuh`) directly from upstream `main` (`214cc4599b`).
- Preserved all `Strata-Turing` optimizations and audit fixes on top of `v0.2.47`:
  - `sm_75` INT8 `m8n8k16` grouped prefill, `dp4a x16` trunk GEMV, FP16 TC DSA (with 256K `idx_tile() = 32`) & WY-chunked GDP prefill, and `NCX_I8_NT=1` `i8_need2` fix.
  - AVX2 col-major zero-skip W2 (`NCX_W2_COL`, extended to `"avxvnni"` alongside `"avx2"`/`"avx512"`, compatible with `seed_parallel` and upstream `quant_iq_w2_unit`).
  - Reversible `cvec` cache isolation across live checkpoints (`ncx_ckpt_save(..., mtp_has_prev)`), super-batch checkpoints, parked host-RAM conversations, and CUDA graph capture keys (`* 128` E9 wide verify + bit 62 `cvec_eff`).
  - Image-prompt P15 super-batch prefill + `new_grids` expansion under upstream `VisionElasticScope`.
  - Codex `/compact` prefix-cache header injection + fallback combined cleanly with upstream `#12326` `hide_prompt_tools` (`tool_choice="none"`) and `identify_caller`.

## Strata `v0.2.45` (engine `0.1.97`) — Post-Audit Fixes & 256K P15 Super-Batch (2026-12-29)

On top of upstream `v0.2.45` (`233fe3b3d`) and the `v0.2.44-turing` stack below:
1. **Reversible `cvec` cache isolation fix (`ncx_serve.inc`)**: Propagated `cvec_on` and `cvec_scale` into `publish_super_ckpt()`, `NcxParkedConv`, `ncx_park_save()` (including synthetic `end_c`), `park_live()`, and `existing_start` rollback matching so `cvec ON ↔ OFF` never cross-contaminates or misses super-batch checkpoints.
2. **256K DSA FP16 Tensor Core tile fix (`ncx_main.cu`)**: Raised `idx_tile()` at `--ctx 262144` from `16 → 32` (`IDX_TILE`, `+16 MiB` VRAM) so Turing's FP16 Tensor Core DSA indexer stays active at 128K–256K instead of falling back below 32 rows.
3. **P15 super-batch serving tune + image-prompt super-batch (`ncx_serve.inc`, `.turing/launch/mistral5-nano-ultra.json`)**: Switched `NCX_PP_CHUNK` from `12288 → 4096` with `NCX_PP_LM_FRAC=0.65`, `NCX_PP_LM_MAX=65536`, `NCX_SCRATCH_MAX=64`, and enabled `pp_begin` + `prefill_super_chunks` on image-bearing prompts (clearing `e.img_active = false` after prefill). Measured on TITAN RTX (`--ctx 262144`, `16K` prefill): **`2,213.9 tok/s` (`7.40 s`)**, borrowing `3.04 GiB` (`19%`) and `28.38 GiB` PCIe (vs `1,525.0 tok/s`, `7.14 GiB`, `54.67 GiB` PCIe with `NCX_PP_CHUNK=12288`).
4. **AVX2 W2 col-major invariants, guards & coalesced GPU unrepack (`ncx_cpu_expert*.cpp`, `ncx_kernels.cu`, `ncx_main.cu`)**: Fixed E8M0 scale code `0 → 2^-127`, fixed 6-strip batch invariance (`0 / 46,080` across `n=1..7` on 8/14 threads), added `M=2..8` built-in regression test in `ncx_cpu_expert_test.cpp`, added `NCX_CPU_INT8=1` & AVX2/AVX-512 guards, synchronized `st` before `pool_arena.trim_to` / multi-group slot reuse, and upgraded GPU inverse to 4-expert coalesced `k_unrepack_w2_col2row_batch`.
5. **`NCX_I8_NT=1` work-item capacity fix (`ncx_expert_grouped.inc`)**: Sized CUDA `gs.wl` for 8-pair work items and passed exact `i8_need2 = 512 + (np + 8*NTV - 1) / (8*NTV)` into `launch_i8_chain` (verified `NCX_I8_NT=1` prefill/decode smoke PASS).

## Strata `v0.2.44` (engine `0.1.96`) — NemoChonk-Nano-95B-A7B Turing Stack (2026-12-26)

Full measured report: [2026-12-26 TITAN RTX NemoChonk `v0.2.44-turing` report](../bench/results/2026-12-26-titan-rtx-nemochonk-v0244-turing/README.md).

### Summary of Patches on `v0.2.44` (`464a7bde8`)
1. **PR `#11384` — Single-stage SMEM (`PP_STAGES=1`) in `ncx_pp_trunk.cuh`**:
   Turing (`sm_75`) has no `cp.async`, so using `PP_STAGES=1` cuts SMEM from `50 → 25 KiB` (X16) and `34 → 17 KiB` (X8) for 2× CTA occupancy (`+0.75% – +1.12%` prefill, `Golden KL = 0.0`).
2. **PR `#11385` — AVX2 col-major zero-skip W2 for MXFP4 CPU experts**:
   Repacks host-RAM MXFP4 W2 weights into `[6 strips × 128 groups × 2176 B]` for AVX2 zero-skip (`~2.57×` W2 speedup on CPU misses), while keeping GPU VRAM 100% native row-major via a 6 μs SM-only `launch_unrepack_w2_col2row_inplace` on compute stream `st` (copy stream `stc` stays pure DMA). Verified `0/1,671,168` byte diffs, `Golden KL = 0.0`, `+5–6%` decode.
3. **`sm_75` INT8 `m8n8k16` Grouped MoE Prefill (`ncx_expert_grouped_i8.inc`, `ncx_oldtc_experts.cuh`)**:
   Activates 1-plane INT8 `mma.sync.aligned.m8n8k16` grouped prefill on `sm_75` and guards `peer_oldtc` in `ncx_oldtc_experts.cuh` (`!(g_grouped_i8 > 0 && dev_sm >= 75)`) so `sm_75` is not intercepted by the slower FP16 WMMA fallback (`933.5 → 1,119.0 tok/s` at 4K, **`1,525.0 tok/s`** at 16K).
4. **`sm_75` FP16 TC DSA/GDP Prefill + `dp4a x16` Trunk GEMV (`ncx_dsa_prefill.cuh`, `ncx_gdp_prefill.cuh`, `ncx_sm86_trunk.cuh`, `ncx_arch.hpp`)**:
   Enables Turing FP16 TC MQA & WY-chunked GDP prefill, `k.trunk_dp = true`, `k.grouped_i8 = 1`, `k.expert_i8 = 2`, and lossless `spec_mtp`/`spec_sampled` (`d=5`) defaults for `ArchClass::TURING`.
5. **Reversible `--cvec` + Codex `/compact` Prefix-Cache Fix (`nc_kernels.cu`, `ncx_serve.inc`, `terminal/serve/responses.py`, `server.py`)**:
   Supports per-request reversible NCV1 control vectors (`cvec=0/1`, `cvec_scale`, checkpoint isolation) and fixes Codex CLI `/compact` cache misses via HTTP header injection + opt-in `codex_compaction_cache_fallback`.

### Measured Head-to-Head (`v0.2.40-turing` vs `v0.2.44-turing`, Same Room & Prompts)
- **Parity**: `s5check: PASS` (`MXFP4 max|dec-ref16| = 0.000e+00`), `SPEC` plain vs DMTP-5 exact prefix agreement jumped from `50.3%` (2/6) → **`87.1%` (5/6 256/256 bit-exact)**.
- **Prefill (`ncx bench`, `--tmax 1024`, `NCX_PP_CHUNK=12288`)**:
  - `512`: `349.2 → 400.8 tok/s` (**+14.8%**)
  - `4096`: `935.7 → 1,119.0 tok/s` (**+19.6%**)
  - `16384`: `1,197.9 → 1,525.0 tok/s` (**+27.3%**, `13.68 s → 10.74 s`)
- **Decode**:
  - `bench` 128 tok (`--spec 0`): `72.74 → 78.90 tok/s` (`NCX_OVERLAP=1`, **+8.5%**) / `74.77 tok/s` (`NCX_OVERLAP=0`)
  - `spec` 6-prompt plain avg: `51.9 → 56.3 – 56.5 tok/s` (**+8.5% – +8.9%**)
  - `spec` 6-prompt DMTP-5 avg: `62.3 → 67.7 tok/s` (`OVERLAP=0`, **+8.7%**) / `67.0 tok/s` (`OVERLAP=1`)
  - `spec` DMTP-5 peak (`p4`): `95.5 → 109.2 tok/s` (`OVERLAP=0`: `108.9`, **+14.3%**)
  - `serve` lossless sampled (`T=1.0, top_p=1.0, min_p=0.005, cvec=1`): `64.8 – 110.2 tok/s` (256 tok across prompts `p0/p3/p4/p5`)
- **`NCX_OVERLAP` policy on TITAN RTX 24 GiB**: `NCX_OVERLAP=1` wins on `--spec 0` plain decode (`+5.5%`), whereas `NCX_OVERLAP=0` edges out on `--spec 1` DMTP-5 (`67.7 vs 67.0 tok/s`) and stays default for DMTP-5 serving.

---

## Historical: Qwen4-35B-A3B (`q4_lite`, PR #7774 + #7782) on TITAN RTX (2026-12-04 / 2026-12-05)

Built in an isolated worktree (`.turing/worktrees/qwen4-pr7774` → `.turing/build-q4lite/strata`,
`sm_75`, engine `0.1.73`) without modifying `main` or QFN files. See full measurements in
[2026-12-04 TITAN RTX Qwen4-35B-A3B report](../bench/results/2026-12-04-titan-rtx-qwen4-35b-a3b/README.md).

- **Measured (`UD-Q4_K_XL` + `IQ4_NL PLE` + `MTP Q8_0`, 256K, `--kv int8 --kv-resident 20480`, five zero flags)**:
  - `c=1`: `code` `141.7 tok/s` (`--spec 4`) / `128.3` (`--spec 2`), `korean` `123.3` (`--spec 2`) / `117.9` (`--spec 4`), `19K` prefill `2,711.3 tok/s` (`7.08 s` TTFT, exact 3-code retrieval), `8,688 / 10,240` (84.8%) experts in VRAM, `97.3–98.2%` decode hit rate, `38.13 GiB` Host RAM RSS.
  - `parallel=4` (`4 × 256K`, `STRATA_PIPED_CONCURRENT=1`): 4 simultaneous 256-tok writers hit `129.2 tok/s` wall aggregate (`34.1–39.4 tok/s` each, `95.3%` VRAM hit); 3 writers + 1×19K reader streamed without queue stall (`15.2–15.7 tok/s` writers, `1,288.8 tok/s` reader, exact match); `7,344 / 10,240` (71.7%) experts in VRAM, `48.19 GiB` RSS.
  - Live sustained session (`RLIMIT_MEMLOCK=infinity`): `111.1–112.7 tok/s` single stream at `163K–176.8K` context (`98.4–98.8%` VRAM hit), `127.0 rows/s` 2-way batch (`99.5%` VRAM hit).
- **1M Native Max Context + `BF16 PLE` (`tools/turing-serve-qwen4-1m.sh`)**:
  - Verified `p1` (`parallel=1`, `1,048,576` context, `--kv int8 --kv-resident 20480`, `BF16 PLE` via NVMe `--ple-io direct` @ `104K rows/s`, anti-language-mixing `sampling` defaults with `presence_penalty: 0.0`, `min_p: 0.05`, `top_k: 20`, `top_p: 0.9`, `temperature: 0.7`): `37 s` boot, `38 GiB` RAM used (`22 GiB` available), `8,096 / 10,240` (79.1%) experts in VRAM (`572 MiB` free), `116.5 tok/s` cold 200-tok Korean smoke test (`95/103` drafts).
  - Note: `--batch N` allocates `(N + 1)` pinned KV copies (`10.31 GiB` each at `1M --kv int8`), so `parallel=2` at `1M` OOMs on 64 GB RAM; `STRATA_PROFILE=p2-512k` provides `2 × 512K` safely (configured, not yet E2E benchmarked).

### Q4 launch profile (2026-12-06)

The checkout-local Q4 entry point uses `UD-Q4_K_XL`, the existing BF16 PLE
table, and the existing MTP Q8_0 sidecar:

```sh
bash tools/turing-serve-qwen4-q4.sh
```

It reads `.turing/launch/qwen4-35b-q4-1m-p1.json`: one request slot,
1,048,576 tokens of context capacity, `--kv int8`, `--kv-resident 20480`,
and `--spec 2`. The downloaded GGUF declares a 262,144-token trained context,
so this profile explicitly uses `--rope-scaling yarn --rope-scale 4` for 1M.
It sets `--ple-io direct` to keep the BF16 PLE table on disk.
At the owner's request, it listens on `0.0.0.0:8080` for LAN access and
keeps the existing API key. `STRATA_PORT` selects another port.
All five owner-required zero flags are explicitly `0`.
The model, pack, config, caches, and logs stay under `.turing/`.

On 2026-12-06, short Korean generation and exact three-code retrieval passed
through the host's LAN IP. The download was checked by size; the owner requested
that SHA verification be skipped. Full 1M-context generation and access from a
second physical device were not tested in this setup check.

## Strata v0.2.24 (engine 0.1.72) Turing kernel optimizations (QFN)

Upstream Strata `v0.2.24` (engine `0.1.72`) was merged onto `main`, absorbing the
earlier fork patches (`IQ2_XS` fused decode, Turing native IQ prefill, and
`ple_gguf_table_only`) and bringing `STRATA_SM75_PERF=1` by default, `dense_i8_tc`
support for `sm_75`, and `STRATA_GDN_TC=1` / `STRATA_GDN_CONVL2=2` defaults.

Four Turing (`sm_75`) source-level kernel optimizations and a verified Turing serving
profile were implemented and validated with both kernel micro-benchmarks and interleaved
end-to-end A/B serving benchmarks on this TITAN RTX (`sm_75`, 72 SMs, 64 KiB opt-in
shared memory, CUDA 13.0 / GCC 14.4 local toolchain). See the full report in
[2026-12-02 TITAN RTX 0.1.72 Turing report](../bench/results/2026-12-02-titan-rtx-0172-turing/README.md).

**End-to-end A/B summary (QFN `IQ3_XXS` + BF16 N-grams + DFlash2 + 256K, AB/BA 2 rounds each):**
- **vs live `0.1.67` (`4.4K` retrieval + 256-tok decode)**: `code` decode `97.4 → 102.6 tok/s` (**+5.3%**; `104.3 tok/s` on final Round 2 profile),
  `korean` decode `71.2 → 79.2 tok/s` (**+11.2%**), `long` retrieval 2/2 exact (`True`), host RSS unchanged (~48.5 GiB).
- **vs clean `0.1.72` (Round 2 final build + profile, `19,048`-tok retrieval + 256-tok decode)**:
  `19K` prefill `2158.8 → 2280.3 tok/s` (**+5.6%**, TTFT `8.881 → 8.414 s`, **-467 ms**),
  `korean` decode `76.8 → 79.2 tok/s` (**+3.1%**), `code` decode `103.5 → 104.3 tok/s` (**+0.8%**),
  `long` retrieval 2/2 exact (`True`), `559 MiB` VRAM free after capturing all 8 verify graphs.

1. **Pure-ALU IQ2/IQ3 sign negation (`engine/src/kernels/cuda/iq_kernels.cu`)**:
   Replaces emulated `__vcmpne4`/`__vsub4` chains (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`) and
   bank-conflicted shared-memory sign-mask LUTs (`IQ3_XXS`, `IQ3_S`) on CUDA with
   zero-smem bit-parallel `iq_apply_sign_nib4` / `iq_apply_ksigns`, reducing `EdGrid`
   shared memory by 1 KiB (`IQ3_XXS`) and 2 KiB (`IQ3_S`).
   - Parity: `iq_multi_parity` **0 failures**, bitwise equal to the old kernels on all formats.
   - `iq_multi_parity --bench` (`STRATA_EXP_MODE=8`, 16 groups of `m` entries, us):
     - `IQ3_XXS / Q2_0`: `m=1: 125.6 -> 97.7` (1.29x), `m=2: 135.8 -> 111.2` (1.22x), `m=4: 170.0 -> 140.3` (1.21x), `m=8: 313.8 -> 264.1` (1.19x).
     - `IQ3_S / Q2_0`: `m=1: 135.7 -> 105.5` (1.29x), `m=2: 148.3 -> 118.7` (1.25x), `m=4: 177.2 -> 147.5` (1.20x), `m=8: 338.9 -> 278.9` (1.22x).
     - `IQ2_XXS`, `IQ2_XS`, `IQ2_S`: +1–2% across `m=1..8`.
     - Baseline `STRATA_EXP_MODE=8` itself is 1.39x–1.66x faster than `STRATA_EXP_MODE=0` on TITAN RTX.
2. **Turing FP16 tensor-core chunked GDN prefill (`engine/src/prefill/gdn_tc.cuh`, `kernels.cu`)**:
   Ports `gdn_tc_scan_kernel` to `sm_75` using `ldmatrix.sync.aligned.m8n8.x4[.trans]`,
   two `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` instructions per `k16` step,
   and a single-buffered shared-memory plan (`62,480 B` unfused / `63,504 B` fused norm
   <= Turing's `65,536 B` opt-in limit), running 48 blocks across 72 SMs in one wave.
   - Parity: `gdn_rec_parity --selftest-frag` **0 failures**; `gdn_rec_parity --max-t 2048`
     **0 failures** (`output <= 1.27e-6`, `state <= 8.5e-7` vs FP64); production-linked
     `gdn_harness --T 512 --chunk 512 --cuts 128 --paths auto,tcs,pipe` **PASS** (`ref_y 2.89e-4`, `ref_state 2.84e-7`).
   - Timing:
     - `gdn_rec_parity --bench --max-t 2048`: `2.24 ms -> 0.95 ms` per layer (**2.36x** over `gdn_rec_cols_pipe_kernel`).
     - `gdn_harness --T 512 --bench` (fused output norm): recurrence `0.752 -> 0.343 ms` (**2.19x**), total GDN layer `0.895 -> 0.485 ms` (**1.85x**).
3. **Turing DFlash2 Q4_0 GEMM tuning & INT8 TC batch (`engine/src/kernels/cuda/dflash2.cu`)**:
   - Auto-selects `variant 41` (`rows > 640`, 1 warp/CTA, 4 rows/warp, unroll 1) and
     `variant 30` (`rows <= 640`, 2 warps/CTA, 2 rows/warp, unroll 4) on `sm_75`,
     **bitwise identical** to upstream `variant 17` (`dflash2_q4_parity`: 40/40 PASS).
   - `dflash2_gemm_bench 25 q4` (`ncols=8`, cold weights): `gate+up 56.3 -> 46.9 us` (1.20x, 471.7 GB/s),
     `down 35.3 -> 30.9 us` (1.14x), `qkv 29.6 -> 23.7 us` (1.25x), `fc 57.2 -> 38.5 us` (1.49x),
     `akp 6.8 -> 5.8 us` (1.17x), `sel 6.2 -> 5.0 us` (1.24x); ~15.5% faster across a full Q4_0 draft round.
   - Ports `df2_mma_s8_m16n8k32` to `sm_75` via 4× `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`.
     Batch prefill (`ncols=64`, `STRATA_DF2_BATCH_TC=1`) is 1.05x–1.29x faster than 8× `variant 41`
     (~20.5% faster than upstream 8× `variant 17`). Small-batch `STRATA_DF2_GEMM_TC` stays opt-in
     (slower than `variant 41` at `ncols=8`).
4. **Pure-ALU IQ2/IQ3 sign negation in fused prefill (`engine/src/prefill/moe_fused_iq.cu`) + `STRATA_PF_FUSED_TILE=64` + `STRATA_SM86_DOWN_WS=1`**:
   - Replaces CUDA's emulated `__vcmpne4`/`__vsub4` + `unpack_ksigns` in `moe_fused_iq.cu` with pure-ALU `signed4_nib` / `signed8_ksigns` / `signed8_byte` (`prefill_decode_golden`: 0 of 5,242,880 values differ, 144/144 digests identical; `prefill_fused_iq_test --no-timing`: 11/11 pairs PASS; -1.0% to -1.8% warm micro-bench).
   - Enables `STRATA_PF_FUSED_TILE=64` (+14%–20% fused prefill micro-bench at `avg=160` on full-power TITAN RTX; -78 ms vs Round 1 at 19K), `STRATA_SM86_DOWN_WS=1` (`iq_multi_parity` 0 failures bitwise equal, +3.3%–5.1% MoE down micro-bench), `STRATA_SPEC_COST=1`, and bit-exact pipeline switches (`STRATA_TSUM=1`, `STRATA_SMALL_UNR=3`, `STRATA_GR_NORM_FAST=1`, `STRATA_SH_STREAM=1`, `STRATA_TOPK_SAMPLE=1`, `STRATA_SCORES_HALVE=1`, `STRATA_SCORES_THREAD=1`, `STRATA_FUSE_WAIT=2`, `STRATA_FUSE_DECODE=1`).
   - Tested and rejected after E2E A/B: `dense_i8_tc` `sm_75` thresholds 5/7/8 (-1.4% to -4.5% E2E CUDA-graph decode), Turing FP16 TC `gr_upmix` (0.90x due to 6 MB L2 thrashing), `--spec 7` (-6.2% code), `--spec 5` (-5.8% long decode), `STRATA_ADAPT_NOWAIT=1` (-1.4% to -3.1% + non-deterministic).
5. **Additional verified `0.1.72` Turing micro-benchmarks (already in engine, tested on TITAN RTX)**:
   - `STRATA_PA_V2T=1` (`qsa_prompt_attn_parity`, INT8 KV): `ctx 16384`: `3.589 -> 2.630 ms` (**+36.5%**), `ctx 1500`: `1.745 -> 1.093 ms` (**+59.7%**), 0 failures.
   - `STRATA_BF16_TC=1` (`gemm_bf16_parity`): `hc down` `4164 -> 1264 us` (**3.30x**, rel err `1.70e-5`).
   - `STRATA_SELECT_SIMT=2` (`qsa_select_bench`, `ctx 65536`): `0.739 -> 0.586 ms` (**1.26x**, 256/256 identical selections).
   - `prefill_fused_iq_test` (`STRATA_PF_FUSED_SM75=1 STRATA_PF_FUSED_NATIVE_SM75=1`): all 6 QFN native IQ pairs passed.

`tools/qfn_iq3xxs_0172_profile.py` generates an isolated `0.1.72` serving or benchmark
config pointing at `build/qfn-turing/strata` while preserving the QFN `IQ3_XXS` + BF16
N-grams + DFlash2 + 256K configuration and explicitly setting all five required zero flags.

## Current IQ3_XXS configuration

On 2026-11-16, after the IQ3_S continuous-service test, the owner requested
switching back to IQ3_XXS. Only model paths and identity changed; BF16
N-grams, DFlash2, 256K context, auxiliary CPU 14, the 8 GiB conversation
cache budget and five zero flags stay fixed. The existing installation and
model files are reused read-only. The system service reads the same private
`.turing/launch/qfn-iq3s-256k.json` filename, but its live API and engine
arguments now identify IQ3_XXS.

The [model comparison](../bench/results/2026-11-16-titan-rtx-iq3xxs-practical/README.md)
repeats all 35 requests with the same engine, primary inputs, sampling,
caps and order. Default-xhigh medians are 80.5 tokens/s for Korean, 74.4
for Python, 75.0 after a 30K document and 69.3 after a 125K code input.
Across the 12 default requests, actual engine tokens / decode time is
74.2 tokens/s, versus 28.8 for IQ3_S. Both runs cap output at 4,096 tokens
and use the server's existing thinking wrap-up behavior. The report keeps
all repetitions and full request times. This sequential model comparison
does not establish broad quality parity or isolate every cause of the gain.

## Earlier IQ3_S tuning and sustained measurements

On 2026-11-16, the owner selected ISTA-DASLab IQ3_S with BF16 N-grams
again. The [IQ3_S tuning report](../bench/results/2026-11-16-titan-rtx-iq3s/README.md)
compares that model on this node, including the official engine
0.1.60, CPU worker counts, DFlash2 settings and larger prefill chunks.
Three alternating pairs confirm that `--aux-cpus 14` raises median code
decode from 87.0 to 96.1 tokens/s and Korean decode from 62.8 to 69.2.
Code after a 4K input rises from 71.0 to 76.1. Short summaries do not
improve consistently; prefill is about 1–2% slower. This moves helper
threads to the host core's SMT sibling, with 13 expert workers unchanged.
The model, BF16 table, context, DFlash2 window 6 / confidence 0.5 and
five required zero flags stay fixed. Automatic PCIe sharing and 32K
prefill remain selected. The official 0.1.60 pilot did not establish
a speed gain over the local Turing executable.

The later [continuous-service benchmark](../bench/results/2026-11-16-titan-rtx-iq3s-practical/README.md)
keeps the same service running for 35 requests. Its three-run medians with
the server's default xhigh thinking are 34.1 tokens/s for Korean, 28.6 for
Python, 29.9 after a 30K document and 24.9 after a 125K code input. These
count thinking as well as the final answer; full request times are in the
report. The 4,096-token request cap also activates the server's existing
thinking wrap-up behavior. Throughput and expert-cache hit rates fell during
continued use. The earlier short greedy results do not predict sustained
conversation speed. The benchmark did not change serving settings or
establish the cause of the decline.

## Previous IQ3_XXS configuration

On 2026-11-12, the owner requested replacing IQ3_S with IQ3_XXS while keeping
the other serving settings. Earlier IQ3_S measurements below remain specific
to IQ3_S; they do not establish IQ3_XXS performance.

The model-only change preserves BF16 N-grams, 262,144 context, INT8 KV,
stock DFlash2 (window 6, confidence 0.5), prompt cache 2 and all five required
zero flags. The existing IQ3_XXS files are reused read-only. The tokenizer
files match the IQ3_S tokenizer byte for byte. The private service config
keeps its historical filename, `.turing/launch/qfn-iq3s-256k.json`, so the
system service does not need a new unit or override.

After the service restart, the actual engine arguments and environment
matched this configuration. The authenticated API reported IQ3_XXS and
262,144 context, and a short synthetic request returned the expected answer.
The owner canceled the proposed model comparison. The model-only handoff
used a short load check; it did not establish a speedup or broad quality.
The subsequent cache validation below covers a synthetic near-limit input.

That IQ3_XXS service also used an 8 GiB parked-conversation budget,
up to eight parked conversations and eight prompt checkpoints. A park must
leave at least 3 GiB of available host memory; older parked conversations
are evicted when needed. The budget is a limit on demand, not an allocation
at startup or the engine's maximum accepted value. Eight slots do not imply
that eight full 256K conversations fit in 64 GB RAM.

The [cache validation](../bench/results/2026-11-12-titan-rtx-iq3xxs-cache/README.md)
stored and restored a 252K-token synthetic conversation while the service
also processed user requests. All four content checks passed. Returning to
the same 252,146-token input reused 252,139 tokens and read seven; its engine
input phase took 1.021 seconds versus 127.655 seconds for the cold read.
These are engine timings, not client TTFTs: other requests added queue time.
The lowest sampled available RAM was 4.28 GiB, with no new swap-out pages.
The short numeric answers are not a sustained decode or reasoning benchmark.

`tools/qfn_iq3xxs_cache_profile.py` copies the IQ3_XXS/BF16 profile with these
cache settings. It preserves the model, N-grams, environment, credentials,
network settings and other engine arguments.
`tools/qfn_iq3s_speed_profile.py` describes the earlier IQ3_S tuning profile;
the current IQ3_XXS service preserves its non-model settings. The IQ3_XXS
cache measurement above is not an IQ3_S capacity measurement.

```sh
bash tools/turing-run.sh /path/to/python tools/qfn_iq3xxs_cache_profile.py \
  --source .turing/launch/qfn-iq3s-256k.json \
  --out .turing/launch/qfn-iq3xxs-cache8g.json
```

## Keep work inside the checkout

The working directory is `/home/eesdf/Strata-Turing`. The existing Strata install
and models under `/home/eesdf` may be read, but must not be modified.
Run experiments through:

```sh
bash tools/turing-run.sh COMMAND [ARG ...]
```

This Linux wrapper uses bubblewrap to mount ordinary files outside the checkout
read-only. Temporary files, CUDA/Python package caches and XDG state go under
`.turing/`, which Git ignores. GPU devices and networking remain available.
The wrapper requires user namespaces and `bwrap`; it fails rather than running
without the read-only mounts. It does not install packages or modify `HOME`.
Give log, config, session and report paths inside the checkout explicitly.
Do not use a home-directory installer or system package manager for this fork.

## Build

The `qfn-turing` CMake preset selects Flash-Next geometry, `sm_75` native code
plus compute-75 PTX, and Strata's AVX2 CPU baseline. It inherits the release
CUDA build options and keeps the quantization kernels available. It limits
build parallelism to four jobs as an initial build-memory precaution; this is
unrelated to inference worker count. Existing presets are unchanged.

With a compatible C++ compiler, CMake 3.24+, Ninja and CUDA Toolkit available:

```sh
bash tools/turing-run.sh cmake --preset qfn-turing
bash tools/turing-run.sh cmake --build --preset qfn-turing
```

The preset is a build target, not evidence of a speedup. Record the compiler,
toolkit, driver, source commit and executable hash with each measured build.

This fork also includes a project-local CUDA 13.0 / GCC 14.4 toolchain recipe:

```sh
bash tools/bootstrap_turing_toolchain.sh
bash tools/build_qfn_turing.sh
```

Both scripts enter `turing-run.sh` automatically. The bootstrap verifies the
micromamba archive and installs the exact packages in
`tools/turing-toolchain-linux-64.txt` into `.turing/toolchain`. It uses an empty
local Conda prefix with `install`, avoiding `create`'s home-directory environment
registration. It never activates a shell environment or changes a driver.
The engine is `build/qfn-turing/strata`; its toolchain libraries stay in `.turing/`.

## Native IQ prompt kernels on Turing

The CUDA dispatch adapts [c3c's upstream PR #3277](https://github.com/Niko1221/Strata/pull/3277),
revision `4450012270c81f89bbf415cc77ab04adf731e5fb`, to this fork's newer kernel
code. It admits six IQ gate/up formats with Q2_0 or IQ4_NL down on sm_75.
Each specialization must pass CUDA shared-memory and occupancy checks. IQ layers
use the qualified 128-row shape (`WW=2`) to fit Turing's 64 KiB shared-memory
limit. Other formats retain their previous fallback.

The new path requires all three switches:

```text
STRATA_PF_FUSED=1
STRATA_PF_FUSED_SM75=1
STRATA_PF_FUSED_NATIVE_SM75=1
```

It is separate from `STRATA_SM75_PERF` and the older Q2_0 opt-in. Set the new
variable to `0` to compare MMQ using the same binary. It changes prompt expert
arithmetic; answers need not be byte-identical. Decode dispatch is unchanged.
The test matrix covers all 12 IQ format pairs, Q2_0, and token counts around
tile boundaries. Dispatch tests check both opt-in gates and unsupported pairs.

Run the focused checks on a Turing GPU after building:

```sh
bash tools/turing-run.sh .turing/toolchain/bin/ctest --test-dir build/qfn-turing \
  -R 'prefill_fused_iq_(test_sm75|sm75_)' --output-on-failure
```

The source retains the upstream MIT license and attribution. The original PR's
RTX 2080 Super Max-Q speedup is not a measurement of this TITAN RTX.

## Local launch profiles

`tools/qfn_turing_profile.py` creates a separate JSON config for this exact node.
It reads the recent QFN IQ3_XXS MTP config and preserves its model paths,
tokenizer, vision, API key, network settings and conversation-cache budget.
The output must be new and inside this checkout; it is created with mode 0600.
The engine log and working directory are moved inside the checkout.

The conservative profile keeps INT8 KV with 32,768 resident cells, 262,144 total
context, MTP depth 4 / confidence 0.5, automatic PCIe sharing and the default
expert-cache adaptation. It pins the worker count to 13, keeps the existing
SM75 series and expert mode 8, and uses the 2048 MiB reserve from the recent
resolved launch. Forced share 0.10 and the combined tuner candidate were not
adopted because the mixed-workload comparison did not support them.

Use the same Python/server/engine version as the measurements. For example,
from the checkout, with your actual paths substituted:

```sh
bash tools/turing-run.sh /path/to/python tools/qfn_turing_profile.py \
  --source /path/to/recent-qfn-launch.json --exe /path/to/strata \
  --out .turing/launch/qfn-balanced.json
bash tools/turing-run.sh /path/to/python /path/to/serve/server.py \
  --engine strata --config .turing/launch/qfn-balanced.json
```

`--fp16-prefill` creates an **opt-in** alternative with `STRATA_BF16_TC=1`.
This converts BF16 projection operands to FP16 for Turing tensor cores, with
FP32 accumulation. Rounding and replies can change; values outside FP16 range
are clamped by the existing engine. It does not change the IQ3_XXS model files.
Keep this separate from the conservative profile and inspect the measurements
before choosing it. The original profiles were measured with the installed
0.1.57 engine; the newly compiled fork has its own results below.

The measured FP16 gain was 4.0% prefill throughput on a 4,349-token input (three
rounds). One 252,146-token pair reduced TTFT from 184.580 to 156.039 seconds;
both paths retrieved three markers correctly. The longer case needs more
repetitions and broader quality evaluation. This is an opt-in speed/rounding
tradeoff, not a universal quality-preserving acceleration.

Keep `parallel: 1` for now. Two short simultaneous requests worked through its
queue; a `parallel: 2` / `--batch-mtp` attempt at 262,144 capacity failed to
become ready within 600 seconds and was stopped. The server started vision
eagerly in that mode, and host swap use increased. Do not turn on two slots
automatically based on the short-request queue test.

## Profiles for the newly compiled engine

`--native-iq-prefill` opts into the new IQ kernels and requires this fork's
compiled engine. On the same TITAN RTX build, three alternating pairs measured
4,349-token prefill at 1157.6 → 1184.5 tok/s (+2.3%) and 31,610-token prefill at
1485.1 → 1548.5 tok/s (+4.3%). Short code/Korean generation was essentially flat.

The faster profile also adds `--fp16-prefill --turing-attention`. The latter
selects the FP32 tiled QSA scorer (`STRATA_SELECT_SIMT=2`) and the Turing v2
prompt attention kernel (`STRATA_PA_V2T=1`). It retains IQ3_XXS weights, INT8 KV,
262,144 total capacity, 32,768 resident KV cells, 13 workers and one request slot.
It changes summation order and can change generated tokens. These are explicit
options in the generated config; the engine's global defaults are unchanged.

One 252,146-token retrieval pair measured 1361.8 → 1733.7 prefill tok/s and
185.432 → 145.714 seconds to the first response; both retrieved all three
markers. With the production conversation-cache budget restored, nine short
requests from one/two clients completed without errors through one slot's queue.
Neither result establishes general 256K answer quality or two-slot capacity.

```sh
bash tools/turing-run.sh /path/to/python tools/qfn_turing_profile.py \
  --source /path/to/recent-qfn-launch.json \
  --exe "$PWD/build/qfn-turing/strata" --out .turing/launch/qfn-turing-fast.json \
  --native-iq-prefill --fp16-prefill --turing-attention
```

See the [new CUDA build measurements](../bench/results/2026-11-11-titan-rtx-native-iq/README.md)
for the comparison against the installed engine, numerical checks and quality
limits. `STRATA_PREFILL_ROUTED_STREAM=1` was tested but is not selected: its
median prefill gains were only 0.3% at 4K and 0.8% at 32K on this node.

### TITAN RTX pipeline profile

`--titan-throughput` includes the three fast switches above and adds the
measured CPU/GPU scheduling group, cost-aware MTP (still capped at four
tokens), and `--prefill auto:32768`. The larger prompt chunk reuses streamed
expert weights across more tokens. It borrows more of the expert cache for
temporary GPU buffers; it does not reduce the 262,144-token context limit.

```sh
bash tools/turing-run.sh /path/to/python tools/qfn_turing_profile.py \
  --source /path/to/recent-qfn-launch.json \
  --exe "$PWD/build/qfn-turing/strata" --out .turing/launch/qfn-turing-tuned.json \
  --titan-throughput
```

This profile is specific to this 24 GB GPU / 64 GB RAM node. It uses
`STRATA_ADAPT_OVERLAP=1`, `STRATA_SPEC_COST=1`, `STRATA_CPU_IQ_ALL_EXACT1=1`,
`STRATA_SIDE_MIXER=2`, `STRATA_B6_MMVQ_ROWS=1`, `STRATA_ATTN_DAILY=1` and
`STRATA_QSA_ROWS=1`. It explicitly restores `STRATA_ADAPT_NOWAIT=0` and
`STRATA_ADAPT_LAG=1`, which are required by the overlap schedule. Check the
engine log for `adaptive overlap` being active: explicit asynchronous-tier,
pipeline-window, DMA-batch or resident-expert overrides can prevent it.
Other hardware and memory budgets need their own comparison.

The [pipeline measurements](../bench/results/2026-11-11-titan-rtx-pipeline/README.md)
compare it with the previous fast profile using the **same executable**.
Three alternating pairs improved short code decode by 14.0%, Korean decode
by 3.2%, and 31,610-token prefill by 15.9%. A separate pair after 252,100 input
tokens improved decode of the same 466-token program from 76.4 to 84.4 tok/s.
They include larger-window MTP candidates, fresh-engine repetitions, near-256K
retrieval, answer checks and memory observations. These are measured workload
improvements, not proof of the hardware's absolute maximum throughput.

`tools/qfn_mtp_sweep.py` can explore draft windows and confidence thresholds
without restarting for every request. Its cache adapts across requests and
it uses the calibrator's direct token template, so use it to select candidates;
confirm a winner with the HTTP A/B harness below. Do not report a warmed
repeated answer as an independent configuration speedup.

## Further IQ3_XXS fusion and memory options

`--titan-fused` includes `--titan-throughput` and adds the CUDA-only
`STRATA_SM75_IQ2XS_FUSED=1`, CPU `STRATA_Q2_BITPLANE=1`, and shared prefill
scratch `STRATA_PF_HC_REGION=1`. It keeps the engine's normal arena huge-page
policy and does not change OS settings. Do not force `STRATA_ARENA_THP=1`
on fragmented RAM. Later IQ3_S trials timed out during arena startup with
and without THP, and succeeded when CUDA registration was capped at 40 GiB;
THP alone did not explain that failure. All old profile options keep their
previous behavior.

On this node, three warmed alternating pairs on the same binary measured
short code decode 102.2 to 103.7 tok/s, Korean 91.5 to 93.7 tok/s, and 31,610-token
prefill 2,206.3 to 2,232.8 tok/s. Both arms requested huge pages and used the
same memory budgets. This is a small additional improvement. A 252,146-token
retrieval pair passed in both arms but prefilled slightly slower with the new
options, 2,131.6 versus 2,108.8 tok/s. It is not faster in every case.

The [fusion report](../bench/results/2026-11-11-titan-rtx-iq2xs/README.md) includes
120 bitwise kernel checks, 72 basic answer checks, complete outputs, memory
samples and a separate two-client queue test. IQ3_S has no IQ2_XS layers, so
the new fused kernel does not directly accelerate that model's experts.

## IQ3_S on this 64 GB node

The ISTA-DASLab IQ3_S pack needs a 46.84 GiB expert arena. Full-arena starts
timed out here both with and without THP. Limiting CUDA registration to
40 GiB allowed it to start. `--titan-iq3s` uses that limit, registers the
estimated hot misses first with `STRATA_PIN_BY_NEED=1`, disables arena THP
requests, and keeps 262,144 context. The parked conversation cache is
1 GiB with a 4 GiB free-RAM floor. System settings are unchanged.

Three alternating pairs on the same IQ3_S files measured prefix pinning
versus pin by need: code decode 76.0 to 80.1 tok/s, Korean 69.4 to 71.1 tok/s,
and 31,610-token prefill 2,077.5 to 2,131.5 tok/s. Code output lengths differ;
these are workload measurements, not a pure kernel comparison. The normal
IQ4_NL N-gram table was used. The BF16 N-gram comparison below measures
that separate change with DFlash2 kept fixed.

The [IQ3_S report](../bench/results/2026-11-11-titan-rtx-iq3s/README.md) records
the failed starts as well as working configurations, exact model hashes,
raw answers and memory observations. The profile source must already
reference the IQ3_S model, pack, tokenizer and chosen N-gram table; it does
not change model files implicitly.

### DFlash2 versus MTP on IQ3_S

The [same-build drafter comparison](../bench/results/2026-11-11-titan-rtx-dflash2/README.md)
uses the stock Q4_0 DFlash2 pack with Q4_0 selector codebooks. Three
alternating pairs compare MTP window 4/min-p 0.5 with DFlash2 window
6/confidence 0.5. Short-code decode rises from 79.9 to 96.4 tok/s; code
after 4,393 input tokens rises from 64.2 to 74.0 tok/s. Korean is tied,
4K word-list summary decode is 6.6% slower, and prefill is essentially
unchanged. This is a choice for the measured code workloads, not a universal
replacement for MTP or proof of maximum throughput.

One separate pair with 252,100 input tokens measures code decode at
81.9 versus 94.5 tok/s. Both paths recover the three long-document values
correctly. Keep the one-pair limitation and the actual prompt length visible.
These measurements retain IQ4_NL N-grams; the next section records the
separate BF16 comparison.

The profile generator continues to emit MTP. To select the measured
DFlash2 candidate on server 0.1.57, start from the IQ3_S profile, set
`"drafting": "dflash2"`, and add `"--spec", "6", "--draft-conf", "0.5"`
to `user_args`. Keep the raw MTP path as the source of the draft vocabulary;
the server removes the MTP layer's flags when resolving DFlash2. The verified
stock pack must be in `<data>/dflash2` next to `<data>/packs` (on this node,
`.turing/dflash2` next to `.turing/packs`). Check the engine log for
`DFlash2 drafter on` and `no MTP layer is loaded`; an unavailable drafter
can make the server choose MTP. Do not load both drafters for this comparison.
Keep 262,144 context, one actual request slot and the IQ3_S memory limits.
Newer server policies or a separately tuned pack need their own measurement.

### BF16 N-grams with IQ3_S and DFlash2

The [BF16 report](../bench/results/2026-11-11-titan-rtx-bf16-ngram/README.md)
compares only the N-gram table. Main weights stay IQ3_S, DFlash2 stays at
window 6/confidence 0.5, and context remains 262,144. The verified shared
BF16 file has one `per_layer_token_embd.weight` tensor and works with this
fork's PLE-only GGUF handling. Change the existing `--ple-gguf` value to
that file; keep the model, native pack, tokenizer and API model name.

Three alternating pairs measure short-code decode at 96.5 → 92.6 tok/s,
Korean at 74.2 → 76.2 tok/s, and code after 4,393 input tokens at
74.2 → 77.1 tok/s. Prefill is nearly unchanged in the tested word-list
inputs. Responses and lengths change, so faster token generation can still
mean a longer complete response. These checks do not establish a broad
accuracy improvement from BF16.

The file uses about 102.4 GB of disk, but the direct reader fetches needed
rows from SSD. It does not allocate the whole table in RAM or VRAM. With
the existing 1,048,576-row cache, the cache payload rises by 230 MiB;
warmed engine RSS measures about 52.70 → 52.92 GiB. Keep the IQ3_S pinning
limit and one actual request slot. File hashes, actual long-context checks
and the limits of the answer checks are in the report.

### Repeated conversations and GPU memory

The [serving-speed report](../bench/results/2026-11-12-titan-rtx-iq3s-speed/README.md)
compares the owner's IQ3_S/BF16 configuration with additional CPU, GPU-cache
and DFlash2 settings. The previous serving config had `--prompt-cache 0`,
so even an unchanged long history was read again. Cache reuse reduces the
time before an answer on matching prefixes; it does not increase cold-input
prefill throughput by the same factor.

`tools/qfn_iq3s_speed_profile.py` copies the existing IQ3_S/BF16/DFlash2
configuration with eight prompt checkpoints, an 8 GiB parked-conversation
budget, eight parked slots, a 3 GiB parking RAM floor, 512 MiB additional
VRAM reserve and auxiliary threads on logical CPU 14. It requires the
measured 13-worker placement, automatic PCIe sharing, 32K prefill and
32,768 resident KV cells. The older measurements in this section used
two checkpoints and a 1 GiB budget; see the
[2026-11-16 report](../bench/results/2026-11-16-titan-rtx-iq3s/README.md)
for the new profile. A cache budget is an upper bound, not a promise that
eight 256K conversations fit beside IQ3_S in 64 GB RAM.
It sets `STRATA_ADAPT_FETCH=2` with `STRATA_ADAPT_OVERLAP=0` to use
fetch admission into the GPU expert cache on this node.
It avoids parking chats shorter than 4,096 tokens and avoids replacing a
parked prefix until it advances another 4,096 tokens. Model paths, KV
precision, 262,144 context, one serving slot, credentials and network
settings stay unchanged. The output is a new mode-0600 file inside the
checkout. Both node profile generators now explicitly set
`STRATA_ROUTE_PRIOR`, `STRATA_ROUTE_TAIL_SKIP`, `STRATA_KVA`,
`STRATA_PREFILL_CPU_SHARE` and `STRATA_HC_Q8` to `0`, as required by the
owner. Earlier measurements with these features enabled are a separate
configuration and cannot establish the speed of this profile.

```sh
bash tools/turing-run.sh /path/to/python tools/qfn_iq3s_speed_profile.py \
  --source .turing/launch/qfn-iq3s-256k.json \
  --out .turing/launch/qfn-iq3s-speed.json
```

Use `tools/qfn_cache_bench.py --config <cache-off.json>
--candidate-config <cache-on.json> --server <server.py> --out <new-directory>
--words 30000 --rounds 3` through the isolation wrapper to compare repeated
turns, edits, an interleaved conversation and two queued clients. Both
benchmark configs must omit the API key. A separate `--words 240000
--continuity-only --prime-parked` run checks near-limit continuity while a
smaller conversation remains parked. The actual token counts and content
checks are in its results; this is a synthetic smoke test.

In three alternating pairs with all five flags off, median short-code
decode rose from 75.0 to 86.9 tok/s, and code after 4K input rose from
56.7 to 71.0 tok/s. Korean throughput was effectively unchanged. With
prompt caching, median 32K follow-up TTFT fell from 14.538 to 0.444 seconds.

Filling the GPU with expert weights is not always faster: a zero-reserve
pilot under the earlier feature defaults repeatedly discarded CUDA graphs
and more than doubled the 32K prefill time. That diagnostic is separate
from the all-five-off confirmation. The selected reserve leaves room for
working allocations.
Two clients still queue through one actual slot. A 1 GiB parked cache cannot
retain two independent full 256K histories; switching away from a large
history or editing its prefix can require another cold prefill. At 252K,
ordinary continuation took 0.417 seconds to its first token, but changing
the last question took 110.109 seconds because most tokens were read again.

### Start the measured profile from the system service

`bash tools/turing-serve.sh` starts the private profile at
`.turing/launch/qfn-iq3s-256k.json` through `tools/turing-run.sh`. It uses
the measured Python installation 0.1.56 and server 0.1.57 under the service
user's home directory. The profile contains the API key and stays untracked.
Its N-gram path, model, context, drafter and network settings are preserved.
This launcher requires the existing installation, converted pack and model
files; it does not install or download them.

`tools/systemd/strata-turing.conf.in` is a drop-in template for this node's
existing `strata.service`. Replace `@CHECKOUT@` with the absolute checkout
path and keep the rendered file in `.turing/service/` before installing it
as `/etc/systemd/system/strata.service.d/90-turing.conf`. It replaces only
the launch command, working directory, output destination and file-creation
mask. The existing unit supplies `User=eesdf`, the restart policy, resource
limits and boot-time enablement. Logs go to `.turing/launch/` and the runtime
wrapper keeps ordinary files outside the checkout read-only.

Installing a system-service override and reloading the service manager
requires administrator authentication. This is a host configuration change;
perform it only as part of the owner's requested service setup. Before
starting the service, wait for active and queued requests to finish, stop
the existing checkout server and verify that the GPU and port 8080 are free.
Do not start a second engine while the first is still loaded. After starting,
check the authenticated API, actual BF16/DFlash2 startup log, 262,144 context
and one serving slot. A successful start is not a reboot test.

Validated on this node on 2026-11-11: shell syntax, `systemd-analyze verify`,
service start with the override, enabled boot configuration, one GPU engine
in the service's cgroup, authenticated API response and HTTP 401 without
authentication. The service inherits its existing unlimited MEMLOCK limit;
the engine now locks the arena's 7,060 MiB of unregistered ranges as well
as retaining the 40 GiB CUDA pinning cap. No new speed claim or reboot test
is attached to this service change.

## RustingStrata candidate

RustingStrata was built at `e1c2d6e1722a33ca75da9757761c9df6246cba60` for Broadwell
and run on the same model at 262,144 capacity. It loaded on sm_75, but currently
disables MTP for QFN's hyper-connections. After cache adaptation, its repeated
128-token code responses decoded at about 18 tok/s; the matched Strata fast
probe decoded the identical response at 69.2 tok/s. Its warm 4K TTFT was about
6.2 seconds against 3.7 seconds in the Strata probe.

Keep the Strata engine selected. This is a limited engine comparison, not a
language benchmark or a full tuning sweep. See the
[Rust compatibility and repeated-run report](../bench/results/2026-11-11-titan-rtx-rusting-probe/README.md)
for the official-release failure, latest-source success, exact configurations,
warmup effects and raw responses. RustingStrata was tested as a separate
executable; no code from its custom-licensed implementation was imported.

## Run the A/B measurement

`tools/qfn_turing_bench.py` compares the existing `STRATA_SM75_PERF` switch at
0 and 1 with a fresh server for each arm, alternating order over three rounds.
It records complete response text, engine timings and client time to first token.
Its default cases are a coding prompt, a Korean prompt and a synthetic long input.

Prepare a **separate local JSON config** under `.turing/` with an absolute `exe`,
the existing read-only model/tokenizer paths and local output paths. Start from
the **recent launch config and resolved engine command**, not an old installer
config. Set `drafting: "mtp"` explicitly for the owner's current workload; keep
its vision configuration and VRAM reserve equal between arms (no images are
sent). Use `parallel: 1` and replace the cache options with `--prompt-cache 0
--conversation-cache-mib 0` for cold-input comparisons. Do not modify the original
config. Use the same server and Python environment for both arms:

The benchmark binds to loopback and requires a separate config without an
`api_key`. Keep the generated launch profiles, which preserve authentication,
in the ignored `.turing/` directory.

```sh
bash tools/turing-run.sh /path/to/python tools/qfn_turing_bench.py \
  --config .turing/bench/base.json --server /path/to/serve/server.py \
  --out .turing/bench/sm75-ab --rounds 3 --long-words 4096 --max-new 128
```

The output directory must be new. To check a near-limit prompt, use another
output directory with `--only-long --retrieval --long-words 240000 --max-new 64`.
Use the **reported token count**, not the word count, when describing its length.
The three-marker retrieval is a smoke test, not a general long-context quality
evaluation. Inspect the engine command in the log: newer servers may resolve
an old MTP config to DFlash2 automatically. The harness does not freeze that
policy across server versions, so keep the server version fixed.

To compare a CPU/GPU tuning candidate against the real current configuration,
pass `--candidate-config .turing/bench/candidate.json`. Both configs must use the
same executable; their SM75 settings are preserved. Without this argument the
harness tests only the SM75 switch. Keep all changes outside the candidate's
intended tuning settings identical.

An explicit `--compare-builds` permits different executables and records both
SHA-256 hashes. Keep compiler/version comparisons separate from a kernel flag
comparison on one binary. `--cases` accepts a local JSON list of `[name, prompt]`
pairs, and `--dump-first-logits` saves the FP32 first-token logits per arm (file
0 is the warmup). These are diagnostics, not a general quality score.

## Automatic calibration and this CPU/GPU pair

`tools/calibrate.py` now confirms candidates against requests with no tuning
override. The engine can refine its PCIe share after startup, so forcing the
old share from startup `INFO` does not measure its current automatic policy.
Confirmation alternates A/B, B/A, A/B, including when a candidate equals that
startup value. If automatic sharing wins, worker-count tests keep it automatic.
The sweep explicitly includes 0.10, a useful candidate on this node.

The installed 0.1.57 calibrator was used to explore this machine before that
fix. Its confirmation numbers are retained as exploratory data, not as gains
over the owner's actual automatic configuration. Its English corpus is also
insufficient for selecting the owner's mixed Korean/code/long-input profile;
all proposed settings need a separate workload comparison. See the
[node measurements](../bench/results/2026-11-11-titan-rtx-qfn-sm75/README.md).

## First comparisons

The fork starts from Strata commit `dbb2d168`. Upstream already supports Turing
and has an optional group of Turing kernels. Basalt is useful for architectural
ideas, but its current build requires Blackwell sm_120 and cannot run on TITAN RTX.

1. Reproduce the installed engine's current configuration at 262,144 context.
   Record the actual model files, KV format and resident capacity, draft mode,
   worker count, expert slots, vision state and memory budgets.
2. Compare `STRATA_SM75_PERF=0` with `STRATA_SM75_PERF=1`, restarting the engine
   between arms. Individual kernel overrides must match between arms. Upstream
   describes this group as bitwise equivalent; confirm output on this node.
3. Measure CPU expert workers around the engine's physical-core default, rather
   than choosing 28 workers from the logical CPU count. Measure memory bandwidth
   and CPU/GPU expert sharing before changing it. Two DIMMs do not establish the
   active memory-channel layout or its bandwidth.
4. Examine the 256K memory budget: GPU-resident KV versus host-backed KV, expert
   cache, prefill workspace, drafting and optional vision. Compare `--kv-grow`
   only when its documented preconditions hold. Keep INT8 KV as the reference;
   changing KV quantization requires a separate quality comparison.
5. Compare FP16 projection conversion (`STRATA_BF16_TC`) and alternate attention
   paths separately. These may change rounding and output. Do not include them
   silently in a supposedly bitwise-preserving profile.
6. Once the solo profile is measured, evaluate two requests. Record per-request
   time to first token and latency as well as aggregate throughput and the slots
   actually admitted. Keep the 256K requirement visible; a short-prompt batch
   measurement does not prove two full 256K sessions fit.

Use interleaved A/B rounds with identical prompts and output limits, a warmup,
and medians from at least three rounds. Separate cold prefill, cached follow-ups
and steady decode. Include short, 32K, 128K and near-limit prompts as practical;
reserve room for generation and record the actual token counts. Merely setting
`--max-context 262144` is not a 256K prompt test.

For quality, compare fixed-seed greedy outputs for scheduling-only changes and
use long-context retrieval, summarization, Korean text and coding/tool-use tasks
for changes to arithmetic. A single matching response is only a smoke check.
Store raw logs and local configurations under `.turing/`; publish sanitized,
reproducible measurement summaries with their limitations.

## References

- [Upstream Turing switches](DETAILS.md#rtx-20-turing-sm_75-kernels-opt-in),
  [dispatch code](../engine/include/strata/core/sm75_series.hpp),
  [precision-changing options](OLDER_GPUS.md#quadro-rtx-8000-and-other-turing-cards).
- [Memory modes](DETAILS.md#memory-modes), [batching](BATCHING.md),
  [community benchmark reporting](COMMUNITY_BENCHMARKS.md).
- [NVIDIA compute capabilities](https://developer.nvidia.com/cuda/gpus) and
  [Turing tuning guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html).
- [Basalt source and build requirements](https://github.com/jesdga95/basalt).
