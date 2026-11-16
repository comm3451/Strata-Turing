# IQ3_S on TITAN RTX: scheduling and update checks

Measured on 2026-11-16 on one TITAN RTX 24 GiB, Xeon E5-2680 v4
(14 cores / 28 threads, AVX2) and 64 GB DDR4. GPU power limit: 280 W.
The model is ISTA-DASLab Qwen3.8-Flash-Next GSQ-RCO IQ3_S with the
existing BF16 N-gram table, INT8 KV and 262,144 total context tokens.
The production service was stopped for these tests. Every experiment ran
through `tools/turing-run.sh`, with writes confined to this checkout.

The later [continuous-service measurements](../2026-11-16-titan-rtx-iq3s-practical/README.md)
show substantially lower sampled/default-thinking rates after varied requests
on one running engine. The short greedy comparisons below establish their
specific scheduling effect, not sustained conversation throughput.

All runs explicitly disable `STRATA_ROUTE_PRIOR`, `STRATA_ROUTE_TAIL_SKIP`,
`STRATA_KVA`, `STRATA_PREFILL_CPU_SHARE` and `STRATA_HC_Q8`. No result with
those features enabled is used here. Model identities are unchanged from
the [BF16 report](../2026-11-11-titan-rtx-bf16-ngram/README.md).

## Reference and method

The reference already includes the earlier Turing optimizations: fused
native prefill, 13 CPU workers, automatic expert cache and PCIe sharing,
32K prefill chunks, 32,768 resident KV cells, 512 MiB additional GPU
reserve, fetch admission 2, adaptive overlap off, and stock DFlash2
window 6 / confidence 0.5. See the [earlier IQ3_S measurements](../2026-11-12-titan-rtx-iq3s-speed/README.md).

The local executable is SHA-256
`1b50bc01e1f3b6957b6fe8a58b577096bb5546278899691e3ab6f2578cfc4c49`.
It is the previously measured CUDA 13 Turing build, based on engine
0.1.59. The server is the installed Control 0.1.57 server, reused read-only.
Work began at fork commit `257f0b9b8171feb00542c1a44d7904c832205285`.

The five performance inputs are the existing
[prompt set](../2026-11-11-titan-rtx-dflash2/performance-prompts.json).
Each fresh engine receives three 256-token warmups. Requests use greedy
sampling, thinking off and a 768-token output cap. Prompt caching is off
for throughput comparisons; every successful throughput row must report
zero reused tokens. The Korean answer reaches the output cap, so it is
a throughput case, not a complete-answer quality score.

The word-list inputs are synthetic. Short summary answers can change
their text and length when CPU/GPU placement changes rounding. Their
decode rates alone do not establish an execution-speed gain. The code
answers are separately checked against reviewed function ASTs and 100
seeded inputs each; this is not a broad coding or reasoning benchmark.

## Single-run screening

Rates below are decode tokens/s. These are exploratory runs, not the
confirmation medians. Every row uses the same model files and prompts.

| Candidate | Short code | Korean | 4K summary | 32K summary | Code after 4K |
|---|---:|---:|---:|---:|---:|
| Reference | 90.8 | 65.5 | 42.2 | 62.4 | 74.7 |
| Official engine 0.1.60, explicit dense shard | 88.0 | 64.4 | 47.6 | 70.7 | 70.9 |
| Experimental IQ3_S CPU gather | 87.5 | 63.1 | 49.4 | 68.3 | 71.4 |
| 10 CPU workers | 90.2 | 66.1 | 49.3 | 77.9 | 74.5 |
| 26 workers, including SMT siblings | 86.2 | 60.9 | 48.8 | 64.1 | 70.4 |
| PCIe fraction 0.35 | 82.1 | 66.3 | 46.5 | 65.3 | 74.1 |
| DFlash2 window 4 | 83.7 | 62.8 | 46.4 | 69.1 | 72.5 |
| DFlash2 window 8 | 86.9 | 60.5 | 49.1 | 72.5 | 72.3 |
| `auto:65536`, actually capped at 32768 | 86.6 | 62.7 | 49.1 | 67.7 | 71.0 |
| Auxiliary threads on CPU 14 | 96.6 | 66.5 | 52.0 | 76.7 | 77.4 |
| PCIe fraction 0.20 | 91.0 | 68.3 | 52.1 | 66.4 | 76.0 |
| DFlash2 confidence 0.7 | 93.9 | 64.3 | 47.5 | 67.6 | 75.0 |

The CPU gather experiment speeds up an isolated IQ3_S gate/up operation,
but did not improve full inference in its pilot. On this Broadwell CPU,
enabling gather for IQ2_S also made that format slower. The IQ3_S file
contains mixed expert formats, including 20 IQ2_S gate/up layers and
10 IQ3_S gate/up layers. The experiment selected gather only for IQ3_S.
Both CPU parity tests passed, and full dispatch output hashes matched
with the option off/on. The source patch was removed and the original
executable restored. Its patch and microbenchmark output are retained
as experimental evidence, not as a deployed optimization. The archived
zero-context patch uses `git apply --unidiff-zero` when reproducing it.

## Upstream update

The official [v0.2.14 release](https://github.com/Niko1221/Strata/releases/tag/v0.2.14)
ships engine 0.1.60. Its subsequent Terminal 0.2.14.1 / Control 0.1.60.1
patch concerns drafter setup; the engine package is unchanged. The new
engine was downloaded and extracted inside this checkout, without
updating the existing installation. Archive SHA-256 was verified:
`a72c194c8f6de96629ed53079b5e344ab81223d45667a53f6a6d79398895aa50`.
The executable hash is
`5f474a3de9264853ca58179b447facf84d10543d03be10a0e3e765c842dc7b6e`.

Its first start with the separate BF16 table failed with
`native dense: duplicate split shard number`. Explicitly supplying
`--native-dense-gguf` with the first IQ3_S shard fixed that start without
changing either model file. The successful pilot used that argument.
Its 31,610-token prefill was 2,207.1 tokens/s versus 2,203.6 for the
local build; code decode was slower. This one pair does not establish
a general regression, but gives no reason to replace the local build
for this profile. Published results on other GPUs are not node results.

## Larger prefill chunks

`auto:65536` resolves to 32768 in this engine. The actual startup log,
not just the launch JSON, determines the chunk that was measured.

A later comparison combined auxiliary CPU 14 with fixed PCIe fraction
0.20. Its 32K arm read 126,195 tokens at 2,161.5 tokens/s, then generated
589 code tokens at 95.6 tokens/s. The 64K fixed arm passed the short
cases but stopped on the 128K input with `iq_embed_rows: invalid argument`.
The server also changed that arm's resident KV count to 4096. Its short
case numbers therefore do not isolate chunk size at equal memory settings
and are not used to select a serving configuration. The failure is
retained in the raw results and logs.

A further 32K/48K comparison explicitly kept 32,768 resident KV cells
in both arms through `user_args`. Both used auxiliary CPU 14 and automatic
PCIe sharing. The 126,195-token prefill was 2,161.7 versus 2,158.3 tokens/s;
TTFT was 58.535 versus 58.630 seconds. Code decode after it was 94.6
versus 92.9 tokens/s, with different answer lengths (503/595 tokens).
Both completed and passed the code checker. The 48K setting offered no
gain in this pair, so the serving profile keeps `auto:32768`.

## Confirmed CPU scheduling change

Three alternating pairs (A/B, B/A, A/B), 30 successful requests, all with
zero prompt reuse. The only changed engine argument is `--aux-cpus 14`.
Thirteen workers stay on physical cores 1–13, the host stays on logical
CPU 0, and auxiliary engine threads move to CPU 14, its SMT sibling.
This separates their scheduling from the host without changing model
weights, expert selection or quantization. The engine's startup log
confirms the actual placement.

| Median of three | Reference | Auxiliary CPU 14 | Change |
|---|---:|---:|---:|
| Short code decode | 87.0 | 96.1 | +10.5% |
| Korean decode, capped | 62.8 | 69.2 | +10.2% |
| 4K summary decode | 49.2 | 52.6 | +6.9% |
| 32K summary decode | 67.8 | 64.4 | −5.0% |
| Code decode after 4K | 71.0 | 76.1 | +7.2% |
| 4,349-token prefill | 1015.6 | 995.6 | −2.0% |
| 31,610-token prefill | 2163.1 | 2148.7 | −0.7% |

Throughput units are tokens/s. Short-code decode ranges from 95.4 to
96.2 in the candidate, versus 86.7–87.0 in the reference. Korean ranges
from 68.6 to 69.3 versus 62.8–62.9; code after 4K from 76.0 to 78.4
versus 70.8–71.2. All three pairs favor the candidate for these cases.
Short-code answers contain 503 versus 509 tokens; Korean always contains
768 and the code-after-4K case 321. Client latency and output lengths are
retained in the raw results. The shorter summary cases do not improve
consistently, and prefill is slightly slower. This is a useful single-user
decode tradeoff, not a universal speedup.

## Serving validation and limits

The selected profile keeps 32K automatic prefill, 13 workers, automatic
PCIe sharing, DFlash2 window 6 / confidence 0.5 and the original executable.
It adds auxiliary CPU 14. Eight prompt checkpoints, an 8 GiB parked-cache
budget, eight parked slots and the 3 GiB parking floor are retained from
the owner's previous profile. The engine's actual arguments and environment
were checked, including the model, BF16 table, context, KV window, drafter
and all five required zero flags.

One server lifecycle passed all 35 final checks: 18 small code, Korean,
arithmetic, logic and structured-output checks; nine 32K cache checks;
one near-limit code answer; and seven near-limit retrieval checks.
The separate answer checker also passed all 82 checked answers across
screening, confirmation and final validation. It retains the failed 64K
request separately, rather than treating it as a successful answer.
Tool-shaped JSON is not an end-to-end tool-call protocol test. Vision,
non-greedy sampling and broad reasoning accuracy were not evaluated.

A 252,100-token cold input read at 2,020.2 tokens/s and generated 592
code tokens at 85.5 tokens/s. Client TTFT was 125.066 seconds and total
time 131.973 seconds. Its merge function passed the reviewed AST check
and 100 seeded inputs. This is a serving-capacity check, not a paired
near-limit speedup claim.

| Client TTFT in this validation | 31,670-token document | 252,146-token document |
|---|---:|---:|
| Cold input | 15.525 s | 125.623 s |
| Repeat | 0.102 s | 0.191 s |
| Follow-up | 0.300 s | 0.392 s |
| Change the last question | 0.452 s | 0.564 s |

The near-limit repeat reused 252,139 tokens and read seven. The follow-up
reused 252,169 and read 22. Two clients were also submitted together at
both lengths; all four answers returned their different expected values.
They queued through one actual serving slot. Their sorted TTFTs were
0.099/0.533 seconds at 32K and 0.282/0.843 seconds near 252K. This does
not establish that two independent resident 256K contexts fit.

Parking remains constrained by physical RAM. After the many preceding
quality requests, returning to the 32K chat from an unrelated question
required a cold read (15.030 seconds). A parking refusal reported 768 MiB
needed plus the 3,072 MiB floor, with only 3,788 MiB available. An 8 GiB
budget cannot override this guard. The same live conversation and its
checkpoints still reused the near-limit prefix correctly. The budget is
an upper bound, not 8 GiB reserved at startup or eight guaranteed long chats.

Final validation reached 23,692 MiB of GPU use and a minimum sampled 2,977.9 MiB
(2.91 GiB) of host MemAvailable, with zero new host swap-out pages and
nine swap-in pages. The 3 GiB setting guards **parking**, not every active
checkpoint allocation; total available RAM can fall below it. Engine
parking logs also recorded 2,954 MiB available between samples. GPU
temperature peaked at 83 C during the long reads at the unchanged 280 W
limit. Two-second samples can miss brief peaks. These host counters do
not identify which process caused paging. The earlier scheduling
confirmation recorded 93 swap-out pages (about 0.36 MiB), not zero.

## Reproduction and handoff

`tools/qfn_iq3s_speed_profile.py` now generates this node's profile. It
preserves model files, credentials and network settings and rejects a
different CPU/PCIe/prefill base rather than calling it the measured profile.
The new service candidate was compared with the benchmark arguments and
the original configuration was backed up privately inside `.turing/`.
The owner started the system service after the checkout-local configuration
was applied. [Runtime verification](production-verification.json) confirmed
an active service, the IQ3_S API model, the BF16 N-gram path, 262,144 context
tokens, DFlash2 with no MTP loaded, and all five required flags at zero.
The actual engine arguments matched the measured profile, including the
8 GiB cache budget. Thread affinity confirmed the host on CPU 0, workers
on CPUs 1–13 and auxiliary threads on CPU 14. One short authenticated API
request returned the expected answer. Its three output tokens are a
readiness check, not a throughput measurement. The service remains running.

The throughput confirmation used:

```sh
bash tools/turing-run.sh /path/to/python tools/qfn_turing_bench.py \
  --config .turing/repro/baseline.json --candidate-config .turing/repro/aux14.json \
  --server /path/to/serve/server.py --out .turing/repro/confirm \
  --cases bench/results/2026-11-11-titan-rtx-dflash2/performance-prompts.json \
  --rounds 3 --max-new 768 --warmup-rounds 3 --warmup-tokens 256
```

Archived configuration and metadata paths use `<strata>` and `<home>`
placeholders. Restore local paths before replaying, use a fresh output
directory, and keep benchmark API keys empty. The 252K code prompt is
recreated by the [earlier generator](../2026-11-11-titan-rtx-iq3s/make-near-prompts.py).
For 128K, the same seed-7 word list contains 120,000 words, with the same
code instruction. Final validation uses the archived `validate-serving.py`
and RAM monitor; both are node-specific scripts. The source model and
the older installation remain unchanged.
