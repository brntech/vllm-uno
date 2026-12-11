# Uno for vLLM v0.4.5: tables derived from this folder's JSON files

Every figure is recomputed from `cells.jsonl` by the kit's `make_public_evidence.py`; nothing is copied from a summary. Two reps per arm per cell; the per-cell figure is the mean of the two reps (the rep spread is listed). Arms: plain, earlier-lora (no head shipped), uno-plus-head-off, uno-plus-head-on.

## Tokens per second at a 512-token completion cap

| sampling | domain | requests | plain | earlier-lora | uno-plus-head-off | uno-plus-head-on | rep spread P/O/N/H % |
|---|---|---:|---:|---:|---:|---:|---|
| greedy | math | 1 | 79.8 | 151.5 | 125.4 | 197.7 | 0.0/0.2/0.8/2.9 |
| greedy | math | 8 | 567.5 | 730.6 | 596.3 | 909.6 | 2.7/0.1/5.1/1.3 |
| greedy | math | 32 | 1951.2 | 688.7 | 585.2 | 893.6 | 0.9/3.5/1.7/3.0 |
| greedy | code | 1 | 79.7 | 120.4 | 124.0 | 151.8 | 0.0/4.5/3.4/3.1 |
| greedy | code | 8 | 593.5 | 597.1 | 566.2 | 711.0 | 0.1/2.0/2.1/7.0 |
| greedy | code | 32 | 2019.6 | 529.3 | 548.3 | 664.1 | 0.2/1.0/0.1/0.3 |
| greedy | prose | 1 | 79.6 | 95.4 | 90.8 | 108.6 | 0.0/0.3/3.5/2.7 |
| greedy | prose | 8 | 545.5 | 460.8 | 435.9 | 502.3 | 0.8/3.6/0.2/2.9 |
| greedy | prose | 32 | 1871.1 | 418.0 | 407.0 | 494.6 | 0.0/1.6/0.5/8.3 |
| ifm | math | 1 | 78.6 | 138.6 | 119.7 | 181.0 | 0.1/6.7/4.6/1.6 |
| ifm | math | 8 | 535.3 | 676.0 | 554.8 | 833.9 | 1.3/5.1/1.8/1.8 |
| ifm | math | 32 | 1876.7 | 619.1 | 522.5 | 786.3 | 0.4/1.9/3.7/5.1 |
| ifm | code | 1 | 78.7 | 120.1 | 121.5 | 139.6 | 0.1/0.8/6.9/0.2 |
| ifm | code | 8 | 582.0 | 550.9 | 556.0 | 698.9 | 0.1/1.3/2.3/0.5 |
| ifm | code | 32 | 1958.5 | 487.0 | 509.2 | 621.6 | 0.0/5.3/3.1/0.3 |
| ifm | prose | 1 | 78.6 | 93.0 | 88.4 | 103.2 | 0.1/3.0/6.4/1.3 |
| ifm | prose | 8 | 537.5 | 450.0 | 426.7 | 513.6 | 2.4/2.0/1.0/0.2 |
| ifm | prose | 32 | 1836.8 | 416.2 | 383.2 | 436.1 | 0.3/9.0/2.4/7.1 |

## The math cells at a 2,048-token completion cap (8 requests in flight)

| sampling | domain | requests | plain | earlier-lora | uno-plus-head-off | uno-plus-head-on | rep spread P/O/N/H % |
|---|---|---:|---:|---:|---:|---:|---|
| greedy | math | 8 | 359.7 | 560.2 | 461.4 | 769.3 | 5.3/5.6/23.5/4.2 |
| ifm | math | 8 | 386.2 | 526.5 | 416.4 | 655.9 | 42.0/11.5/8.7/12.7 |

The plain arm's two reps spread 42.0 % in the IFM-sampling 2,048-token cell (greedy: 5.3 %), so these two cells are listed and not used for a call.

## Geometric mean tokens per second per arm (the 512-token cells)

| arm | 1 request | 8 requests | 32 requests |
|---|---:|---:|---:|
| plain | 79.2 | 559.8 | 1918.0 |
| earlier-lora | 118.0 | 568.3 | 517.1 |
| uno-plus-head-off | 110.5 | 518.2 | 486.8 |
| uno-plus-head-on | 142.8 | 678.1 | 630.1 |

## Geometric means over the 512-token cells (three domains x two samplings)

| sampling | requests | head on / head off | head on / earlier LoRA | head off / earlier LoRA | head on / plain |
|---|---:|---:|---:|---:|---:|
| greedy | 1 | 1.32 | 1.23 | 0.93 | 1.86 |
| greedy | 8 | 1.30 | 1.17 | 0.90 | 1.21 |
| greedy | 32 | 1.31 | 1.24 | 0.95 | 0.34 |
| ifm | 1 | 1.27 | 1.19 | 0.94 | 1.75 |
| ifm | 8 | 1.32 | 1.21 | 0.92 | 1.21 |
| ifm | 32 | 1.28 | 1.19 | 0.93 | 0.32 |
| all | 1 | 1.29 | 1.21 | 0.94 | 1.80 |
| all | 8 | 1.31 | 1.19 | 0.91 | 1.21 |
| all | 32 | 1.29 | 1.22 | 0.94 | 0.33 |

## Tokens per draft step (acceptance length), one request at a time, 512-token completion cap

| sampling | domain | earlier-lora | uno-plus-head-off | uno-plus-head-on |
|---|---|---:|---:|---:|
| greedy | math | 4.60 | 3.81 | 6.07 |
| greedy | code | 3.64 | 3.74 | 4.65 |
| greedy | prose | 2.86 | 2.72 | 3.30 |
| ifm | math | 4.30 | 3.67 | 5.70 |
| ifm | code | 3.68 | 3.74 | 4.33 |
| ifm | prose | 2.82 | 2.68 | 3.17 |

## Greedy one-at-a-time texts against plain rep 1 (hashes in `greedy-texts.jsonl`)

The `plain r2` row is the same plain arm repeated in this session: its count is the baseline for the other rows. Counts are reported as measured.

| arm rep | identical | of |
|---|---:|---:|
| plain r2 | 5 | 24 |
| earlier-lora r1 | 5 | 24 |
| earlier-lora r2 | 2 | 24 |
| uno-plus-head-off r1 | 4 | 24 |
| uno-plus-head-off r2 | 5 | 24 |
| uno-plus-head-on r1 | 2 | 24 |
| uno-plus-head-on r2 | 4 | 24 |
