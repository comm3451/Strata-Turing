# IQ3_S continuous-service workload timings

Measured on 2026-11-16, on the owner's TITAN RTX 24 GiB, Xeon E5-2680 v4
and 64 GB DDR4. This measures requests through the running production HTTP
service, not a freshly restarted engine for each short test.

The practical sustained rates are lower than the earlier 87–96 tokens/s
short greedy code measurements. Those are valid for their workload, not a
prediction of normal conversation speed. This run keeps every slow sample.

## Serving configuration and method

ISTA-DASLab IQ3_S, BF16 N-grams, 262,144 total context, INT8 KV,
DFlash2 window 6 / confidence 0.5, 13 expert workers, auxiliary CPU 14,
32K resident KV, automatic PCIe sharing and prefill, and an 8 GiB
conversation-cache budget. All five owner-required flags remain zero.
The engine is the same local 0.1.59.1 executable as the earlier tuning report.
No service settings, model files or power limit were changed. Power limit
remained 280 W. The service was not restarted or its caches cleared.

There were no retained real user requests after the restart except the
three-token readiness check. Therefore these are practical benchmark tasks,
**not a distribution of the owner's personal traffic**. They use a Korean
explanation, a Python deduplication function with tests, and public document
and source excerpts. The exact inputs are in `cases.json`; the source
revision and hashes are in `metadata.json`. Inputs contain no random word
padding, repeated filler or private conversation contents.

Each main case ran three times with seeds 101–103. Round two reverses the
case order. A unique identifier at the start of each request prevents reuse
of the long prefix; every primary request reported zero reused tokens.
Prompt caching stays enabled for normal serving, and three follow-ups
measure it separately. No warm-up or slow run was discarded. The benchmark
client monitors RAM/GPU every two seconds. Request counts were checked
between requests: no unrelated API requests appeared.

The first phase has 18 primary requests, three follow-ups and one pair of
simultaneous clients. The second phase has 12 server-default requests and
runs immediately afterward on the same engine. **The phases are not an
isolated A/B test of thinking levels**: engine/cache state changes over time.

## Server defaults: xhigh thinking and sampled decoding

These requests omit the thinking and sampling fields, apart from a seed.
The current template resolves to xhigh; the installed server resolves to
temperature 1.0, top_p 0.95 and top_k 20. Shared settings and configured
sampling overrides were empty. Every row below is the median of three;
the range includes the slowest and fastest request.

| Workload | Decode median (min–max), tok/s | First token, s | Final answer starts, s | Request completes, s | API completion tokens |
|---|---:|---:|---:|---:|---:|
| Korean explanation | 34.1 (29.2–39.7) | 3.04 | 94.65 | 101.16 | 3379 |
| Python function + tests | 28.6 (27.0–30.9) | 2.92 | 100.40 | 117.98 | 3563 |
| 30,200-token document analysis | 29.9 (27.9–30.9) | 15.53 | 123.41 | 131.64 | 3448 |
| 125,216-token code review | 24.9 (22.7–26.5) | 61.05 | 181.33 | 193.26 | 3471 |

Decode counts **reasoning plus final-answer tokens** and excludes prefill
and queue time. First token includes reasoning; "final answer starts" is
the first visible answer content. Request completion includes all phases.
API completion-token counts are medians, so do not reconstruct a median duration
by dividing the other medians.

The 12 default requests generated 40,335 tokens according to the engine log.
Total tokens / total decode time is **28.8 tok/s**;
including complete request times it is **24.3 tok/s**.
These aggregates reflect this chosen mix of tasks and context lengths.
They use the engine's actual decoded-token count. API completion usage
also includes 147 server-inserted thinking wrap-up tokens;
those are excluded from both aggregate rates above.
The per-request table uses the server's reported decode rate. `summary.json`
retains API-based aggregates; `default/engine-accounting.json` records the
engine-log correction. API `timings.predicted_n` includes the inserted text too.

Default requests cap output at 4,096 tokens, including reasoning. The
server's existing `answer_room` behavior reserves answer space and can
close thinking at 3,072 tokens. 9 such wrap events were recorded in
`default/budget-events.json`. A normal stop therefore does not necessarily
mean unrestricted thinking. This is the deployed API behavior under this
output cap, not an unlimited-reasoning quality benchmark.

## Explicit medium and thinking off

Thinking-off requests use temperature 0.7, top_p 0.8, top_k 20 and presence
penalty 1.5. Medium uses temperature 1.0, top_p 0.95, top_k 20 and presence
penalty zero. Caps are 2,048 with thinking off, 4,096 for medium primary
requests and 2,048 for follow-ups. Existing answer-room behavior also applies.

| Workload | Decode median (min–max), tok/s | First token, s | Final answer starts, s | Request completes, s | API completion tokens |
|---|---:|---:|---:|---:|---:|
| Korean, thinking off | 39.9 (39.4–54.6) | 2.39 | 2.39 | 11.90 | 376 |
| Python, thinking off | 50.7 (47.8–91.4) | 2.46 | 2.46 | 18.11 | 748 |
| Korean, medium | 43.3 (38.1–66.8) | 2.42 | 23.02 | 33.33 | 1341 |
| Python, medium | 53.4 (42.7–78.9) | 2.38 | 17.46 | 31.84 | 1492 |
| 30K document, medium | 50.1 (35.0–64.0) | 15.45 | 53.78 | 67.84 | 2430 |
| 125K code, medium | 48.0 (30.6–52.5) | 60.47 | 77.73 | 94.72 | 1451 |
| 30K conversation follow-up, medium | 46.1 (33.5–58.1) | 3.42 | 8.83 | 14.98 | 534 |

The primary 18-request mix averages **48.4 tok/s** by
total generated tokens / total decode time, or
**31.9 tok/s** including full request time.

## Sustained use and cache evidence

Raw decode rates in request order within each case (tok/s):

| Workload | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|
| korean-none | 54.6 | 39.9 | 39.4 |
| code-none | 91.4 | 50.7 | 47.8 |
| korean-medium | 66.8 | 43.3 | 38.1 |
| code-medium | 78.9 | 53.4 | 42.7 |
| docs-30k-medium | 64.0 | 50.1 | 35.0 |
| docs-followup-medium | 58.1 | 46.1 | 33.5 |
| code-125k-medium | 52.5 | 48.0 | 30.6 |
| korean-default | 39.7 | 34.1 | 29.2 |
| code-default | 30.9 | 28.6 | 27.0 |
| docs-30k-default | 29.9 | 30.9 | 27.9 |
| code-125k-default | 26.5 | 24.9 | 22.7 |

The first Python thinking-off request reported 91.4 tok/s and 86.2%
expert-cache hits. Its second repeat reported 50.7 tok/s and 61.2% hits.
The third repeat was 47.8 tok/s. Expert-cache hit rate measures GPU-resident
weights, not reuse of the conversation's prompt. Automatic expert swapping
continued during the run. The logged correlation identifies a follow-up
investigation; it does **not** isolate a cache-policy defect or prove why
throughput fell. Seeds, routed experts and answer lengths also vary.

The 30K follow-ups reused 30,153 prompt tokens each, but re-read the final
answer and new question because the client did not resend hidden reasoning.
Their median first-token wait was 3.42 seconds versus
15.45 seconds for the initial cold document requests.
Parking of 125K conversations was refused by the physical-RAM guard.
The 8 GiB cache setting is a limit, not guaranteed free storage.

Two simultaneous medium requests were tested separately after the primary
phase. The service has one real slot. Korean completed in 38.285 seconds;
the queued Python request saw its first token at 40.884 seconds and
completed at 77.794 seconds. This is queueing, not two-way parallel decode.

## Validation and limits

All 35 requests are retained. 0 reached the output cap. All returned final
text. 10/10 generated Python functions passed 200 independently
generated input cases each, including empty input, ties, sorting, unchanged
input and payload identity. Only the reviewed pure function was evaluated,
not arbitrary generated imports or test scripts. The generated unit tests
themselves were not executed. This checks one function specification;
it is not a broad coding benchmark.

Korean explanations and long code reviews were not scored as fully correct.
For example, one answer asserted that changing temperature invalidates a
prefix cache and suggested unverified command flags. A fluent completed
answer is not evidence of factual correctness. Code-review suggestions are
model outputs, not confirmed engine findings.

Minimum sampled MemAvailable across the phases was 3340.6 MiB;
peak sampled GPU memory was 23696 MiB and temperature 83 C.
There were 0 new host swap-out pages during the sampled phases.
These are host-wide counters, not process attribution, and samples can
miss short peaks. The first-phase Python client retained its tokenizer
(about 160 MiB process RSS at one check); the default phase loaded saved
inputs without a tokenizer. Benchmark-client memory is part of these
host-memory measurements.

The 256K context setting stayed enabled, but this run's largest prompt was
about 125K. The earlier 252K capacity check remains separate. No claim is
made about two resident 256K contexts, vision, tool execution or an absolute
maximum speed. Service remained loaded and idle at the end.

## Reproduction

Copy `run.py`, `run-default.py` and `summarize.py` into a new directory under
this checkout's `.turing/bench/`. They use this node's existing private
configuration without publishing its key. Run `run.py` through
`tools/turing-run.sh`, then `run-default.py` through the same wrapper once
the first script finishes. For summaries, run `summarize.py` in the first
directory and copy it into `default/` to summarize that phase. Do not run
inside this archived results directory: output files must be new.

The scripts refuse a busy service or unexpected request-count changes;
do not use the API concurrently except for their explicit two-client test.
Raw request results, timing summaries, hardware samples, server readiness
and the redacted engine excerpt are archived alongside this report.
This is not the Strata standard benchmark protocol and claims no protocol ID.
