# IQ3_XXS model-only switch: continuous-service comparison

Measured on 2026-11-16 on the same TITAN RTX 24 GiB, Xeon E5-2680 v4
and 64 GB DDR4 as the [IQ3_S run](../2026-11-16-titan-rtx-iq3s-practical/README.md).
The owner requested switching to ISTA-DASLab IQ3_XXS and measuring speed.

Only the native model/pack paths, model name, tokenizer path and matching
vision model path changed. Tokenizer files are byte-identical. The engine
executable, environment and all remaining resolved engine arguments match
the IQ3_S configuration. BF16 N-grams, DFlash2 window 6 / confidence 0.5,
262,144 context, INT8 KV, 13 workers, auxiliary CPU 14, 32K resident KV,
automatic PCIe/prefill, 512 MiB VRAM reserve, 8 GiB conversation budget and
all five owner-required zero flags are preserved. Power limit stays 280 W.
The private old configuration is backed up inside `.turing/`; no original
model file or existing installation was changed. Systemd loads IQ3_XXS now.
The private configuration retains its historical `qfn-iq3s-256k.json`
filename; the live model identity and native path were verified as IQ3_XXS.

## Method and comparability

Both services received the same three-token readiness check, followed by
the same 23-request explicit-sampling phase and the same 12 default-xhigh
requests. The exact primary prompt bytes, rendered token counts, seed order,
caps and sampling fields were checked against the IQ3_S artifacts. Follow-up
messages naturally differ because they contain each model's previous answer.
Each single-user case has three repetitions; round two reverses the order.
All slow runs are retained. Primary prompt reuse is zero; production caching
stays on, with follow-ups measured separately. No warm-up is discarded.
The service is not restarted between benchmark requests or phases.

This is a same-day, sequential comparison of two serving sessions, not
randomized model alternation or a proof about every task. Initial idle time
and temperature differ. The xhigh phase follows the same preceding workload
in both sessions. Automatic expert-cache placement and admission can change
with model size and request history; preserving the settings does not freeze
those internal states. This measures the resulting configurations. Different
answer lengths also affect wall time. These are public/synthetic tasks,
not a distribution of the owner's personal traffic or a broad quality exam.

## Default xhigh results

Requests omit effort and sampling overrides apart from seeds 101–103.
The installed template/server resolve to xhigh, temperature 1.0,
top_p 0.95 and top_k 20. Each row is a three-run median. Decode is tokens/s
and includes thinking plus the final answer; completion includes input,
thinking and answer time. Both models use a 4,096-token output cap.

| Workload | IQ3_S decode | IQ3_XXS decode median (min–max) | Change | IQ3_S completion | IQ3_XXS completion |
|---|---:|---:|---:|---:|---:|
| Korean | 34.1 | 80.5 (76.0–85.7) | +136.1% | 101.16 s | 43.91 s |
| Python function + tests | 28.6 | 74.4 (72.8–76.5) | +160.1% | 117.98 s | 52.26 s |
| 30,200-token document | 29.9 | 75.0 (68.6–76.7) | +150.8% | 131.64 s | 64.72 s |
| 125,216-token source review | 24.9 | 69.3 (65.5–74.3) | +178.3% | 193.26 s | 109.89 s |

For the 12 default requests, total engine-generated tokens / total decode
time is **74.2 tok/s**, versus
**28.8 tok/s** for IQ3_S (+157.5%).
Including complete request times gives
**51.7 tok/s**, versus
24.3 for IQ3_S. These are workload-weighted
aggregates. Engine logs exclude 200 tokens inserted by the server
from the IQ3_XXS aggregate. API completion counts and `timings.predicted_n`
include that text, so API-only aggregates in `summary.json` can differ.
`request-engine-accounting.json` maps the engine operations to all requests.

The existing answer-room behavior can close thinking at 3,072 tokens to
leave space for the final answer. 12 wrap events occurred in the default
phase. A normal stop does not mean unlimited natural thinking. Settings
and output limits were not changed to make IQ3_XXS look faster.

## Thinking off and medium

Thinking off uses temperature 0.7 / top_p 0.8 / top_k 20 / presence penalty
1.5 and a 2,048-token cap. Medium uses temperature 1.0 / top_p 0.95 /
top_k 20 / presence penalty zero and a 4,096-token primary cap. Its
follow-ups cap at 2,048. These are the same requests as the IQ3_S phase.

| Workload | IQ3_S decode | IQ3_XXS decode median (min–max) | Change | IQ3_S completion | IQ3_XXS completion |
|---|---:|---:|---:|---:|---:|
| Korean, thinking off | 39.9 | 65.6 (63.5–80.2) | +64.4% | 11.90 s | 7.39 s |
| Python, thinking off | 50.7 | 104.0 (103.5–104.3) | +105.1% | 18.11 s | 9.47 s |
| Korean, medium | 43.3 | 79.5 (74.8–85.9) | +83.6% | 33.33 s | 17.64 s |
| Python, medium | 53.4 | 97.0 (94.7–99.0) | +81.6% | 31.84 s | 15.75 s |
| 30K document, medium | 50.1 | 80.6 (79.5–81.6) | +60.9% | 67.84 s | 43.24 s |
| 125K source, medium | 48.0 | 71.2 (68.2–73.2) | +48.3% | 94.72 s | 85.99 s |

The 18 primary explicit-sampling requests together measured
81.8 engine-generated tok/s during decode,
or 45.6 including complete request times.
Do not attribute differences between this phase and xhigh solely to the
thinking level: they run at different times in the same changing session.

With the same automatic-cache policy, startup allocated 10415 GPU-resident
expert slots (16.88 GiB) for IQ3_XXS, compared with 8703 slots
(16.50 GiB) for IQ3_S. The smaller model permits more experts in the
GPU cache. This observed capacity difference accompanies the timing change;
the run does not isolate every contributor to the speed difference.

## Every repetition and latency

| Workload | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|
| korean-none | 65.6 | 63.5 | 80.2 |
| code-none | 103.5 | 104.0 | 104.3 |
| korean-medium | 85.9 | 74.8 | 79.5 |
| code-medium | 99.0 | 97.0 | 94.7 |
| docs-30k-medium | 80.6 | 81.6 | 79.5 |
| docs-followup-medium | 79.8 | 76.9 | 68.7 |
| code-125k-medium | 73.2 | 71.2 | 68.2 |
| korean-default | 85.7 | 80.5 | 76.0 |
| code-default | 72.8 | 74.4 | 76.5 |
| docs-30k-default | 75.0 | 76.7 | 68.6 |
| code-125k-default | 69.3 | 74.3 | 65.5 |

Default-xhigh first-token medians (thinking counts) are
1.51 s for Korean,
1.38 s for Python,
15.61 s for 30K and
59.29 s for 125K.
The first visible final answer begins at medians of
41.09,
44.84,
61.90 and
105.79 seconds, respectively.

The three 30K follow-ups reused 30,153 tokens each. Their median first-token
wait was 2.01 s, versus
16.11 s for cold medium document requests.
One simultaneous pair was measured separately with the existing single
serving slot: Korean first-token/completion times were
1.67/15.24 s;
Python times were 16.37/32.54 s.
They queue rather than decode in two independent resident slots.

## Validation and limits

All 35 requests completed through the real API; 0 reached the output cap.
10/10 generated Python functions passed 200 independent inputs each.
Only the reviewed function was tested, including ordering, ties and identity;
generated imports and unit-test scripts were not executed. This small test
does not establish quality parity between IQ3_XXS and IQ3_S. Explanations
and long code reviews were not scored as fully correct.

Minimum sampled MemAvailable was 4390.4 MiB;
peak sampled GPU memory was 23694 MiB and
temperature 85 C. New host swap-out pages:
0 across the two sampled phases. Samples are two seconds apart,
can miss brief peaks, and include other host/client memory. The 8 GiB cache
budget is a cap, not eight guaranteed full-context conversations.

The configured context stays 256K; the largest actual input in this suite
is 125K. No new 256K-full-input, vision or multi-slot capacity claim is made.
The final read-only verification confirms IQ3_XXS, BF16, DFlash2, 256K,
auxiliary CPU 14, five zero flags and the same engine/service session.

## Reproduction and artifacts

Copy `run.py`, `run-default.py` and `summarize.py` into a fresh directory
under `.turing/bench/`; run the first two sequentially through
`tools/turing-run.sh`. Run the summarizer in that directory and a copy in
`default/`. The harness reads this node's private serving configuration;
the key and backup configurations are not published. Do not run inside this
archive, whose output files already exist. `switch-model.py` records the
applied model-only transition and refuses the wrong source model or an
existing backup. The source model files are reused read-only.

Raw responses, summaries, memory samples, redacted engine logs, per-request
engine accounting, switch preflight and runtime checks are retained here.
This is not the Strata standard benchmark protocol and has no protocol ID.
