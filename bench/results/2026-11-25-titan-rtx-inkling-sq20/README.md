# Inkling 2 Mini SQ-20 on TITAN RTX

Measured with Strata Inkling and Control 0.1.67, CUDA 13 sm_75, native SQ-20 (SHA-256 0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97), DSpark, one slot and 262144 context. All 3072 experts were GPU-resident and FP16 global KV occupied 8192 MiB of mapped host RAM. The five fork flags were explicitly zero.

The first three prompts from the November 11 DFlash2 performance suite ran in order for three rounds with temperature zero, thinking off, and up to 384 output tokens. The November 25 QFN comparison ran the same prompt bytes once. Tokenizers and output lengths differ. All nine Inkling requests had zero reused prompt tokens. Korean replies reached the 384-token limit. The merge function passed 200 independently generated pairs of sorted lists and the arithmetic check returned 323.

| Task | Prompt tokens | Decode median (tok/s) | TTFT median (s) | End-to-end median (s) |
|---|---:|---:|---:|---:|
| code | 38 | 84.5 | 0.21 | 4.19 |
| korean | 51 | 57.6 | 0.23 | 6.89 |
| long4k | 5787 | 23.9 | 3.45 | 12.43 |

The long retrieval prompt placed archive code 827461 between 125000 repetitions each of “ apple” and “ blue”. Input 250044 tokens, prefill 344.7 tok/s, first token 725.9 s, completion 728.5 s. Output: '827461'.

Samples every two seconds during requests: peak GPU memory 23128 MiB, minimum host MemAvailable 49804 MiB.
