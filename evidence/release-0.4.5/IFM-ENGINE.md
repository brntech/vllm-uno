# Uno for vLLM v0.4.5 beside IFM's reference engine

IFM's own engine ([MBZUAI-IFM/uno-plus](https://github.com/MBZUAI-IFM/uno-plus) at `288b1b6`, on SGLang v1.0.0) served
the same three adapters on the same RTX 3090, the same day, with the same 24 prompts, completion cap, samplings and
requests in flight as this release's session. Its base model runs in bf16 with a draft block of 8, and this release serves
the FP8 base at K=7. Both columns use the 512-token cells: the mean of the two runs per cell, then the geometric mean
of the six cells (three domains, two samplings) at each concurrency, the method of `TABLES.md`.

## Speedups

| requests in flight | head on / head off, v0.4.5 | head on / head off, IFM's engine | head on / earlier LoRA, v0.4.5 | head on / earlier LoRA, IFM's engine |
|---:|---:|---:|---:|---:|
| 1 | 1.29 | 1.31 | 1.21 | 1.25 |
| 8 | 1.31 | 1.26 | 1.19 | 1.19 |
| 32 | 1.29 | 1.29 | 1.22 | 1.20 |

## Tokens per draft step (acceptance length), head on, one request at a time

| sampling | domain | v0.4.5 | IFM's engine |
|---|---|---:|---:|
| greedy | math | 6.07 | 6.33 |
| greedy | code | 4.65 | 4.66 |
| greedy | prose | 3.30 | 3.29 |
| ifm | math | 5.70 | 5.97 |
| ifm | code | 4.33 | 4.59 |
| ifm | prose | 3.17 | 3.37 |
