# Uno for vLLM v0.4.5: measurement evidence

One session on 2026-12-10, one NVIDIA RTX 3090 (24 GB): IFM's K2-Horizon-7B FP8 model with the
[Uno-Plus](https://github.com/MBZUAI-IFM/uno-plus) adapter at K=7, on the v0.4.4 release image plus the causal-head overlay at vllm-uno commit
`6b05f93` (the measured build; v0.4.5 adds load checks and the launcher's rectifier fetch around the same head math). The 24 open prompts are 8 each in math, code and prose, served with a 512-token completion cap, under
two samplings (greedy; temperature 1.0, top-p 0.95, top-k 20) at one, eight and 32 requests in flight; two further
cells serve the math prompts with a 2,048-token completion cap at eight requests. Every arm ran twice and the arm order was
rotated.

Four arms, same image and session:

- `plain`: decoding without the adapter and without speculative decoding.
- `earlier-lora`: IFM's earlier K2-Horizon-7B Uno LoRA, which ships no head, on the v0.4.4 path.
- `uno-plus-head-off`: the Uno-Plus LoRA with `UNO_HEAD=0`.
- `uno-plus-head-on`: the same LoRA with `UNO_HEAD=1` (its shipped rectifier).

| file | what it holds |
| --- | --- |
| `cells.jsonl` | one row per arm, rep and cell: domain, requests in flight, sampling, completion tokens, cell wall time, aggregate tokens per second, per-request median, speculative counters and the acceptance length. Prompt and answer text is not included. |
| `greedy-texts.jsonl` | the greedy one-at-a-time outputs: arm, rep, domain, prompt index, sha256 of the text and its token count. The text itself is not included. |
| `session.json` | the workload, hardware, image, arms, serve settings and method of the session. |
| `TABLES.md` | every table in the release notes, recomputed from `cells.jsonl`: per cell and per rep spread, the geometric means, the acceptance lengths and the greedy text-identity counts. |
| `IFM-ENGINE.md` | IFM's reference engine on the same GPU, day, prompts and cells, beside this release: the speedups and the head-on acceptance lengths. |
| `image-files.sha256` | the release image's ten runtime file hashes, written by the box gate from the built release image and committed before the tag. |

The release notes quote the geometric mean of the six 512-token cells per concurrency (three domains, two samplings):
head on / head off 1.29x, 1.31x and 1.29x at one, eight and 32 requests in flight. The 2,048-token cells are listed in
`TABLES.md` for completeness. They hold few long requests and vary more between runs (up to 42 % for plain).

Greedy decoding drifts between runs on this GPU for every arm, plain included: plain's two runs kept 5 of the 24
greedy texts identical, and the adapter arms keep 2 to 5 (`TABLES.md`). The output distribution claim rests on the sampler: the head only proposes, and every
candidate still goes through vLLM's rejection sampler against the exact draft distribution.

IFM (MBZUAI-IFM) built the causal head and the Uno-Plus adapters it serves (MIT). BroadNet built the vLLM serving port. Uno's
concept DOI is [10.5281/zenodo.22820511](https://doi.org/10.5281/zenodo.22820511); the method is
[Sahoo et al.](https://arxiv.org/abs/2609.04010).
