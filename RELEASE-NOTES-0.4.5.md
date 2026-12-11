# Uno for vLLM v0.4.5

Uno for vLLM v0.4.5 serves the **causal head** that IFM's Uno-Plus adapters ship. Adapters from
[Uno-Plus](https://github.com/MBZUAI-IFM/uno-plus) can carry a rectifier next to the LoRA. With `UNO_HEAD=auto`, the
default, the server scores each noise row's drafts with the token drafted before it, and the adapter's own head is what
does it. Adapters without a head, such as our Gemma 4 adapters, serve exactly as in v0.4.4.

On IFM's K2-Horizon-7B FP8 model with its Uno-Plus adapter (K=7), v0.4.5 decodes **1.80x** as fast as plain decoding
one request at a time, and **2.48x** on math prompts. The head adds **1.29x to 1.31x** over the same adapter without it,
and puts Uno-Plus **1.19x to 1.22x** ahead of IFM's earlier Uno adapter at one, eight and 32 requests in flight. IFM's
own reference engine, run on the same GPU and prompts, gives the same speedups to within 0.05. The output is the
model's own.

## What changed

- **The causal head.** Uno drafts K rows per request in one forward. Row 0 reads the last verified token. Rows 1..K-1 are
  noise rows, and none of them saw what the row before it drafted. The head adds `W1[previous draft] . W2[candidate]` to
  each noise row's top candidates and the rows are drafted left to right. Row 0 is unchanged. Every other logit is
  `-inf`, so the proposal the rejection sampler checks against is exactly the distribution the draft was drawn from.
- **Enabled by the adapter.** `UNO_HEAD=auto` (the default) uses the head when the LoRA's own directory (the one
  holding `adapter_config.json`) also holds `rectifier_config.json` and `rectifier_model.safetensors`. `UNO_HEAD=on` requires a head and refuses to start without
  one. `UNO_HEAD=off` never uses one. The launcher does not read these variables. The engine does.
- **The candidate count.** `UNO_HEAD_CANDIDATES` sets the candidates per noise row. Unset, the server serves the count
  the export records (`num_candidates`), else 256. An explicit value must agree with a recorded count and fit the
  vocabulary. A conflict is refused at startup.
- **The adapter directory is untrusted.** The config is opened first, must be a regular file, and is read through that
  descriptor at most 64 KiB + 1 byte before decoding. It must parse as a JSON object of the declared shape, and the
  config and active settings (including the candidate count) are validated before any tensor is loaded. Either rectifier
  file without the other is an incomplete export and is refused in `auto` and `on`. A headless adapter is still the
  v0.4.4 path. The safetensors header (names, shapes, dtypes) is checked before any tensor is loaded: the two tables must
  both be `[vocab, rank]`, floating point, match the config's rank, rank at most 4096, each table at most 256 MiB and both
  at most 512 MiB. Weights must stay finite and within 10,000 through conversion, and the largest bias the two tables
  can produce must be at most 128 (IFM's K2-Horizon-7B export: 48). A rectified score that is ever non-finite falls
  back to its base candidate value and is kept within the draft row's number format before sampling, and a candidate
  masked out of the vocabulary stays masked. A malformed export is refused at startup with a
  message naming the file.
- **Which adapters ship a head.** IFM's Uno-Plus exports that carry the two rectifier files, such as
  `IFM/K2-Horizon-7B-Uno-Plus`. Our Gemma 4 adapters (`Broadnet/gemma-4-26B-A4B-uno-adapter`) serve exactly as in v0.4.4.
- Nothing else moves: the image is the v0.4.4 release image plus the head module and its hook in `uno.py`. Same vLLM
  build, profiles, draft vocabulary and LoRA kernel configs. The launcher adds the rectifier pair to a Hub-id download,
  and its measured `UNO_RECOMMENDED=1` Gemma command is unchanged. With an adapter that ships no head, a v0.4.5 server
  runs the v0.4.4 path.

## Measured

One RTX 3090 (24 GB), IFM's K2-Horizon-7B FP8 model with the Uno-Plus adapter, K=7, 24 open prompts (8 each in math,
code and prose), a 512-token completion cap, two samplings (greedy, and temperature 1.0 with top-p 0.95 and top-k 20), one, eight and
32 requests in flight. Four arms on the same image and session: plain decoding, the earlier IFM LoRA (which ships no
head), the Uno-Plus LoRA with `UNO_HEAD=off`, and the same LoRA with `UNO_HEAD=on`. Every arm ran twice, with the arm order
rotated.

| requests in flight | head on, tok/s | head off, tok/s | earlier LoRA, tok/s | plain, tok/s |
| --- | ---: | ---: | ---: | ---: |
| one | **143** | 110 | 118 | 79 |
| eight | **678** | 518 | 568 | 560 |
| 32 | **630** | 487 | 517 | 1,918 |

Figures are the geometric mean of the six cells at that concurrency (three domains, two samplings), 512-token
completion cap. The head on is 1.29x, 1.31x and 1.29x the same LoRA with the head off, and 1.21x, 1.19x and 1.22x the
earlier LoRA. Uno is built for latency. At eight requests in flight the head on serves 678 tok/s against 560 plain. At
32 requests in flight the GPU is already busy with real work, and every request also checks its drafts at each step,
so plain decoding gives the most total throughput (1,918 tok/s here). Memory is not the limit: all 32 requests run at
once and the KV cache stays under a third full.

IFM's own reference engine served the same three adapters on the same GPU, the same day, with the same prompts and
cells (bf16 base, draft block of 8). Head on over head off is 1.31x, 1.26x and 1.29x there against 1.29x, 1.31x and
1.29x here, and head on over the earlier LoRA 1.25x, 1.19x and 1.20x against 1.21x, 1.19x and 1.22x.
`IFM-ENGINE.md` in `evidence/release-0.4.5/` has both engines side by side, acceptance lengths included.

| one request at a time | math | code | prose |
| --- | ---: | ---: | ---: |
| tokens per draft step (acceptance length), head on, greedy / IFM sampling | 6.07 / 5.70 | 4.65 / 4.33 | 3.30 / 3.17 |
| tokens per draft step (acceptance length), head off, greedy / IFM sampling | 3.81 / 3.67 | 3.74 / 3.74 | 2.72 / 2.68 |
| tokens per second, head on / head off (greedy) | 198 / 125 | 152 / 124 | 109 / 91 |

The head raises the draft's acceptance on every domain and both samplings: on the math prompts the acceptance length goes
from 3.81 to 6.07 under greedy decoding, and from 3.67 to 5.70 under the IFM sampling settings. `cells.jsonl`,
`greedy-texts.jsonl` and `TABLES.md` in `evidence/release-0.4.5/` carry the per-cell rows, the per-rep spread and the
tables.

## Lossless

The head only proposes. Every candidate still goes through vLLM's own rejection sampler against the exact draft
distribution it was drawn from, so the output distribution is the model's. The head's rows are truncated to their
candidates with `-inf` elsewhere and the sampled row is what the sampler caches as the proposal, so the acceptance test
is exact. The tests build the chain against a brute-force reference and check the cached row equals the base logits
plus the bias on the previous draft, as the measured build wrote it.

## Upgrade and rollback

```bash
docker pull ghcr.io/brntech/vllm-uno:0.4.5
hf download IFM/K2-Horizon-7B-Uno-Plus --local-dir /path/to/k2-uno-plus
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
  -v /path/to/hf-cache:/root/.cache/huggingface -v /path/to/k2-uno-plus:/adapter:ro \
  -e UNO_PROFILE=qwen3 -e UNO_K=7 -e UNO_MASK_TOKEN_ID=250624 \
  ghcr.io/brntech/vllm-uno:0.4.5 IFM/K2-Horizon-7B-FP8 /adapter -- --trust-remote-code --chat-template-content-format string
```

The head is used automatically (the server logs `Uno causal head: on` with the rank and the candidate count). Rollback
is `UNO_HEAD=off` in the same image, or `ghcr.io/brntech/vllm-uno:0.4.4` with the adapter. The Qwen3-8B and Gemma 4
profiles serve as in v0.4.4.

## Credit

IFM (MBZUAI-IFM) built the causal head and the Uno-Plus adapters (MIT). BroadNet built the vLLM serving port. Uno's concept DOI
is [10.5281/zenodo.22820511](https://doi.org/10.5281/zenodo.22820511). The method is
[Sahoo et al.](https://arxiv.org/abs/2609.04010). IFM's implementation is
[MBZUAI-IFM/uno-plus](https://github.com/MBZUAI-IFM/uno-plus).
