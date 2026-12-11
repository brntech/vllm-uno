# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.4.5] - 2026-12-11

### Added

- The causal head (rectifier) that IFM's Uno-Plus adapters ship, used when the Uno LoRA's own directory carries `rectifier_config.json` and `rectifier_model.safetensors` (`UNO_HEAD=auto`, the default). Each noise row is scored with `W1[previous draft] . W2[candidate]` over its top candidates, and the rows are drafted left to right; row 0 is unchanged. `UNO_HEAD=on` requires a head, `UNO_HEAD=off` never uses one, and an adapter without the files (our Gemma 4 adapters) runs the v0.4.4 path under the default. Either rectifier file alone is an incomplete export and is refused in `auto` and `on`. `UNO_HEAD_CANDIDATES` sets the candidates per noise row; unset, it serves the count the export records (`num_candidates`) or 256 when the export records none, and a value that conflicts with the recorded count is refused. The draft logits outside the candidates are `-inf`, so the cached proposal distribution is exact for the unchanged rejection sampler. The adapter directory is untrusted: the config is opened first, must be a regular file, is read at most 64 KiB + 1 byte through that descriptor, and is validated before any tensor loads; the safetensors header (names, shapes, dtypes, rank at most 4096, each table at most 256 MiB and both at most 512 MiB) is checked before any tensor is loaded, and weights must stay finite and within 10,000 through conversion. A rectified score that is ever non-finite falls back to its base candidate value before sampling; a malformed export is refused at startup.
- Measured with IFM's K2-Horizon-7B FP8 model and Uno-Plus adapter (K=7): 24 open prompts in math, code and prose, 512-token completions, two samplings, one, eight and 32 requests in flight. v0.4.5 decodes 1.80x as fast as plain decoding one request at a time (2.48x on math). The head adds 1.29x to 1.31x over the same adapter without it, and Uno-Plus runs 1.19x to 1.22x ahead of IFM's earlier Uno adapter (geometric means of tokens per second). IFM's own reference engine gives the same speedups on the same GPU and prompts to within 0.05 (`evidence/release-0.4.5/IFM-ENGINE.md`). Uno is built for latency: for throughput at 32 requests in flight, plain decoding serves the most tokens per second. `RELEASE-NOTES-0.4.5.md`, `evidence/release-0.4.5/`.
- CPU tests in `tests/v0.4.5/` (the head's draft chain against a brute-force reference, the loader's refusals and the untrusted export, the v0.4.4 draft dispatch for a headless adapter or `UNO_HEAD=off`, the launcher's dry run and engine argv unchanged with a Hub-id download tested against a stub, and the unrecorded-count path against the vendored measured build). The v0.4.4 and v0.4.3 suites are unchanged.

### Changed

- Image `ghcr.io/brntech/vllm-uno:0.4.5` = the v0.4.4 release image (literal digest) plus the overlay in `patch/0006-head/` (`uno_head.py` and its hook in `uno.py`) and the v0.4.5 launcher, built from the repository root (`docker build -f patch/0006-head/Dockerfile .`). Same vLLM build, profiles, draft vocabulary and LoRA kernel configs; the launcher adds the rectifier pair to a Hub-id download without changing the measured engine command, does not read the head switches, and with an adapter that ships no head the server runs the v0.4.4 path.
- IFM (MBZUAI-IFM) built the causal head and the Uno-Plus adapters (MIT). BroadNet built the vLLM serving port. Uno's concept DOI: 10.5281/zenodo.22820511.

## [0.4.4-rocm] - 2026-10-08

### Added

- A ROCm image of v0.4.4 for the AMD Radeon AI PRO R9700 (RDNA4, gfx1201), `ghcr.io/brntech/vllm-uno:0.4.4-rocm`, built from the stock `vllm/vllm-openai-rocm:v0.30.0` image (pinned by digest) with `patch/rocm-0.4.4/Dockerfile`: the v0.4.4 patches ported onto vLLM v0.30.0 as one diff (Python only; the build refuses any other base and checks every engine file against `engine-files.sha256`), and the launcher of v0.4.4 with gfx12 defaults. The proposal, acceptance and sampling code is v0.4.4's.
- gfx1201 admission: Uno, its 4-expert drafts and the AWQ MoE path keep their CUDA condition first and, on ROCm, admit gfx1201 only; the 4-expert drafts run on vLLM's Triton MoE kernel there.
- R9700 tuning, on by default on gfx12: a fused-MoE config for Gemma 4 26B A4B's AWQ experts (`release/gfx12-moe`, the launcher's default `VLLM_TUNED_CONFIG_FOLDER` on gfx12), a dispatch table for the dense 4-bit layers, the adapter's LoRA kernel configs, larger attention tiles for prefill-shaped launches (patched into the container's vLLM at start; `R9700_PREFILL_TILES=0` skips it), and the adapter on the main stream. `docs/configuration.md`.
- Measured with the recommended settings and the v0.4.4 adapter on one Radeon AI PRO R9700, BroadNet's production traffic: 310 tokens per second with eight requests in flight (stock DFlash K8 in vLLM 0.30.0 ROCm: 298), 241 with four (stock DFlash K8 in vLLM 0.30.0 ROCm: 197); one request at a time 25.0 % less time per token than stock DFlash K8 in vLLM 0.30.0 ROCm; 14k and 28k-token documents 60.0 % and 68.4 % less time per token than stock DFlash K8 in vLLM 0.30.0 ROCm. KV cache at 32k context: 215,042 tokens on every Uno server. `RELEASE-NOTES-0.4.4-rocm.md`, `evidence/release-0.4.4-rocm/`.
- Speed-up over plain decoding in vLLM 0.30.0 ROCm, in a second session on the same card with the same settings and workloads: 1.40x one request at a time; 1.25x, 1.23x and 1.18x on 2k, 14k and 28k-token documents. `evidence/release-0.4.4-rocm/plain-rerun/`.
- `tests/rocm-0.4.4/`: the v0.4.4 CPU suites with the v0.4.3 exactness suites on the ROCm image (three test-side lines differ: the version string and a field vLLM v0.30.0 reads on a test double); 174 CPU tests pass, rc 0 in every group (`evidence/release-0.4.4-rocm/cpu/`).

## [0.4.4] - 2026-10-07

### Added

- Split-KV attention for steps with several requests in the Gemma 4 profile (`UNO_GEMMA_SPLITKV_MULTI=1`, needs `UNO_GEMMA_SPLITKV=1`). Uno's split-KV attention kernel, used for its draft and verify passes, ran only when one request was in the step; v0.4.4 admits a step to it when every request in the step has the same number of query rows, with one launch for the whole step. Each request's attention is computed exactly as when it runs alone: a GPU test on the release image checks the outputs are bit for bit equal for steps of 2, 4 and 8 requests and for steps of 2, 4 and 7 requests plus one padded request from a CUDA graph, both Gemma 4 attention layouts, widths 5, 6 and 8 (`evidence/release-0.4.4/gpu/`). Steps whose requests have different widths keep vLLM's general kernel. Against that general kernel, which v0.4.3 used for these steps, the attention output of a step with several requests can differ in the last bits (bfloat16).
- With `UNO_GEMMA_SPLITKV_MULTI=1` the launcher adds CUDA graph capture sizes 48, 56 and 64, so steps with 6 to 8 requests at 8 verify rows each run in a captured graph. It refuses the switch without split-KV attention, on the Qwen3 profile, or with more than 9 verify rows per request (`UNO_K` + `UNO_PLOOKUP_L` + 1).
- One switch for the recommended Gemma 4 settings, `UNO_RECOMMENDED=1`: `UNO_K=5`, `UNO_PLOOKUP_L=2`, `UNO_PLOOKUP_MAX_CTX=4096`, `UNO_DRAFT_MOE_TOPK=4` and `UNO_GEMMA_SPLITKV_MULTI=1`. A variable you set yourself wins; set to empty, `UNO_PLOOKUP_L=`, `UNO_DRAFT_MOE_TOPK=` and `UNO_GEMMA_SPLITKV_MULTI=` turn their part off, while an empty `UNO_K=`, or an empty `UNO_PLOOKUP_MAX_CTX=` with lookup on, is refused at startup. The launcher prints the settings it used (`Uno settings: ...`) and refuses `UNO_RECOMMENDED=1` with the Qwen3 profile. Numeric settings must be whole numbers (surrounding spaces are ignored).
- Measured with the recommended settings and the new adapter on one RTX 3090, BroadNet's production traffic: 721 tokens per second with eight requests in flight (stock DFlash K8 in vLLM 0.30.0: 679), 523 with four (stock DFlash K8 in vLLM 0.30.0: 497); one request at a time 1.69x faster than plain decoding (stock DFlash K8 in vLLM 0.30.0: 1.56x); 14k and 28k-token documents decode 1.37x and 1.31x faster than plain. KV cache at 32k context: 75,731 to 75,768 tokens. `RELEASE-NOTES-0.4.4.md`, `evidence/release-0.4.4/`.
- CPU tests in `tests/v0.4.4/` (the launcher, multi-request admission, the startup checks at both capture lists, and the multi-request kernel against the one-request kernel in Triton's interpreter); with the v0.4.3 suites, run unchanged, 174 CPU tests pass on the release image (`evidence/release-0.4.4/cpu/`).

### Changed

- Image `ghcr.io/brntech/vllm-uno:0.4.4` = the v0.4.3 release image plus the overlay in `patch/0005-v0.4.4/` (two attention files and the launcher), built from the repository root (`docker build -f patch/0005-v0.4.4/Dockerfile .`). Same vLLM build, profile defaults, draft vocabulary and LoRA kernel configs; with neither `UNO_RECOMMENDED` nor `UNO_GEMMA_SPLITKV_MULTI` set, a v0.4.4 server runs the v0.4.3 path.
- The startup check for `UNO_DRAFT_MOE_TOPK=4` finds graphs for up to 8 requests with the recommended settings; `--max-num-seqs` above 8 still stops at startup.
- The Gemma 4 instructions point at a new adapter on the main branch of `Broadnet/gemma-4-26B-A4B-uno-adapter`: the v0.4.3 adapter continued for 2,000 updates with five-row draft blocks and with the draft passes routed as they are served (4 of the 8 experts, the 64k draft vocabulary); same rank and `adapter_config.json`, `adapter_model.safetensors` sha256 `5eda8f7879489737246b86c56f2836e2d4cd359e0bc994ea193ac9f9f658e534` (75,627,016 bytes). The v0.4.3 adapter stays at Hub revision `s5`, the v0.4.2 adapter at `s3`, the 10k-prompt adapter at `p10k`; the v0.4.3 instructions now name revision `s5`.

## [0.4.3] - 2026-10-04

### Added

- Prompt lookup after Uno's drafts in the Gemma 4 profile (`UNO_PLOOKUP_L=L`, 1 to 8; unset or `0` is off). Each proposal is K Uno drafts followed by L tokens copied from the request: the tokens that followed the most recent earlier occurrence of the longest matching suffix (up to 4 tokens) of the prompt, the answer so far and this step's drafts. `release/serve.sh` sets `num_speculative_tokens = K + L`, so one target pass verifies all K + L candidates. A copied token is a point-mass proposal that vLLM's rejection sampler accepts with exactly the model's probability for it, so the output is the model's own.
- A per-request length gate (`UNO_PLOOKUP_MAX_CTX=N`): a request whose context (prompt plus output) is above N tokens verifies only Uno's K drafts. The choice depends on the request's length alone and is made before the step runs. The target also captures full CUDA graphs at the gated width.
- Startup checks for `UNO_DRAFT_MOE_TOPK=4`: the server refuses to start when it will capture no draft graph (`--enforce-eager`, a CUDA graph mode without full decode graphs, or capture sizes too small for one request's drafts), and when a reachable draft batch (up to `max_num_seqs` x `UNO_K` rows) has no captured graph, naming the missing batch sizes. Under the profile defaults `UNO_K` of 5 or less starts; `UNO_K=6` or more, or `--max-num-seqs` above 8 at `UNO_K=5`, is refused.
- Recommended Gemma 4 settings, measured: `UNO_K=5 UNO_PLOOKUP_L=2 UNO_PLOOKUP_MAX_CTX=4096 UNO_DRAFT_MOE_TOPK=4` (`UNO_DRAFT_MOE_TOPK=4` on compute-capability-8.6 GPUs only). On one RTX 3090, BroadNet's production traffic one request at a time decodes 1.68x faster than plain (DFlash K8 in vLLM 0.30.0: 1.57x); 14k and 28k-token documents decode 1.41x and 1.28x faster than plain. KV cache at 32k context: 74,161 tokens (79,022 for v0.4.2). `RELEASE-NOTES-0.4.3.md`, `evidence/release-0.4.3/`.
- 96 CPU tests in `tests/v0.4.3/`, run on the release image with vLLM's real rejection kernels in Triton's interpreter (`evidence/release-0.4.3/cpu/`).

### Changed

- Image `ghcr.io/brntech/vllm-uno:0.4.3` = the v0.4.1 release image plus the overlay in `patch/0004-v0.4.3/`, built from the repository root (`docker build -f patch/0004-v0.4.3/Dockerfile .`). Uno's static-width verify attention covers up to 9 rows (K + L + 1). Same base image, vLLM build, profile defaults, draft vocabulary and LoRA kernel configs; an unconfigured v0.4.3 server runs the v0.4.2 path.
- The Gemma 4 instructions point at a new adapter at `Broadnet/gemma-4-26B-A4B-uno-adapter` (Hub revision `s5` since v0.4.4), trained on 38,560 open prompts (`adapter_model.safetensors` sha256 `e784e5df1c2235f354de2161894f9b244b0cd72930888a0600cdaccf7d842c60`, 75,627,016 bytes, same `adapter_config.json`). The v0.4.2 adapter stays at Hub revision `s3`, the 10k-prompt adapter at `p10k`; the v0.4.2 instructions now download `--revision s3`.

## [0.4.2] - 2026-10-01

### Changed

- New Gemma 4 26B A4B adapter at `Broadnet/gemma-4-26B-A4B-uno-adapter` (Hub commit `90e7186d225d7d0c5746e6f84ba5280e6d3077a0`), trained on 28,560 open prompts: the previous 10k-prompt adapter continued through three more stages of new open rows, published at the last stage's step 17,120. Same rank-16 shape and `adapter_config.json`; `adapter_model.safetensors` sha256 `abfdde5cfefad7bbbd8525ca38da4da2464b07aa0724beb65dca1fa7f592f2ee` (75,627,016 bytes). On one RTX 3090 it runs BroadNet's production traffic 1.57x faster than plain decoding (DFlash K=8 1.56x in the same session) and decodes 2k-28k-token prompts 1.31x-1.49x faster than plain and 1.29x-1.98x faster than DFlash; Uno-versus-plain distribution distances match plain-versus-plain ones (`docs/validation.md`, `evidence/release-0.4.2/`).
- The previous 10k-prompt adapter stays available at Hub revision `p10k`.
- No change to the image (`ghcr.io/brntech/vllm-uno:0.4.1`), the patch series, the profile or the draft vocabulary.

## [0.4.1] - 2026-09-27

### Added

- Tuned Triton configs for the adapter's LoRA kernels on the RTX 3090 (`release/lora-configs/NVIDIA_GeForce_RTX_3090_SHRINK.json` and `_EXPAND_FALSE.json`), enabled by default in the Gemma 4 profile through `VLLM_TUNED_CONFIG_FOLDER`. They cover the shapes Uno's draft pass launches on Gemma 4 26B A4B with the rank-16 adapter (shrink over 2,112-8,192 inputs, expand to 2,112-8,192 outputs, 4 to 40 rows) and were chosen by timing every candidate under CUDA graphs and checking each winner against a reference product. vLLM matches the files by GPU name, so any other GPU keeps its default configs; `VLLM_TUNED_CONFIG_FOLDER=` (empty) turns them off. Only the draft pass runs these kernels (verification skips the adapter branch), so the output is the model's own.
- No change to the patch series, the reconstructed release tree (`4aa655488f2c8d86fcc3692b037e03a991dcc9ba`) or the base image.

## [0.4.0] - 2026-09-26

### Added

- Hybrid-KV drafting: Uno now drafts on Gemma 4's hybrid KV layout (five sliding-window groups and one full-attention group) instead of forcing every layer into full attention. `set_attn` accepts several KV groups when every layer spec is full attention or a plain sliding window (chunked, circular or compressed allocations are still refused, as are specs whose `tokens_per_state` is not 1), and one Triton launch writes the draft rows' slot mappings for groups 1..G-1 after the fused preparation writes group 0. The Gemma 4 profile keeps vLLM's hybrid KV cache manager on and starts at 32k context.
- Draft-vocabulary head (`UNO_DRAFT_VOCAB=<json of token ids>`): the draft pass scores only the listed token ids (the matching rows of the target's tied LM head, copied once at load), writes them into a full-vocabulary buffer filled with minus infinity and samples with the unchanged Gumbel sampler, which also stores it as the proposal distribution. Verification scores the full vocabulary, so the emitted distribution is unchanged. The release ships a 65,536-id Gemma 4 list ranked on open data (`release/gemma4-draft-vocab-65536.json`, installed at `/opt/uno-kit/release/`), enabled by default in the Gemma 4 profile; `UNO_DRAFT_VOCAB=` (empty) restores the full-vocabulary draft head.
- Inactive-adapter bypass in the LoRA linear layer: when no token in the batch carries an adapter (the verify pass), the dual-stream path skips the whole auxiliary LoRA branch and runs the base layer alone.

### Fixed

- Prefix caching could make Uno emit `<pad>` tokens. When a new request's cached prefix left exactly one prompt token to compute (an exact repeat of a prompt whose length is one more than a multiple of the KV block size, e.g. a retry or `n > 1`), vLLM's scheduler padded it like a resumed decode, with placeholder draft tokens; Uno's probabilistic verification accepted them. The scheduler no longer pads Uno requests (`vllm/v1/core/sched/scheduler.py`, regression test `test_uno_never_pads_a_cached_one_token_prefill`). **Affects v0.3.0**, which enables prefix caching in both profiles; upgrade, or serve v0.3.0 with `--no-enable-prefix-caching`.
- A sliding-window layer promoted to a full KV allocation (hybrid KV cache manager off) is admitted again; v0.4.0's hybrid-KV admission had refused it.

### Changed

- The patch manifest is an ordered three-layer series: `0003-uno-hybrid-kv-draft-vocab.patch` (`vllm/v1/worker/gpu/spec_decode/uno.py`, `vllm/lora/layers/base_linear.py`, `vllm/v1/core/sched/scheduler.py`, and the KV-admission, draft-vocabulary and scheduler tests) on top of v0.3.0's two layers. The reconstructed release tree is `4aa655488f2c8d86fcc3692b037e03a991dcc9ba`.
- Gemma 4 profile: `max_model_len=32768` (`UNO_MAX_MODEL_LEN` overrides), `max_num_seqs=8`, `gpu_memory_utilization=0.90`, hybrid KV cache manager on, capture sizes covering every draft shape up to 32 rows (8 requests x K=4) and the 40-row verify batch.

## [0.3.0] - 2026-09-15

### Added

- Gemma 4 26B A4B support on the Model Runner V2 Uno path: MoE drafting, sliding-window attention, and language-only multimodal admission, shipped as a second serving profile beside Qwen3-8B (`UNO_PROFILE=gemma4`: AWQ 4-bit weights, `TRITON_ATTN`, K=4, `max_num_seqs=4`, `max_model_len=8192`, `gpu_memory_utilization=0.85`). The twelve configured capture sizes cover the 16-draft-row bound. The Gemma 4 profile is certified: Uno is as close to plain as plain is to itself across sessions on this hardware, under greedy and sampled decoding alike. The gate outcomes, kept as history in `docs/validation.md`, carry the earlier reading. See **Verified** and **Scope** below.
- `gates/lossless_floor.py`: the profile evaluation's floor-matched distributional instrument (per prefix and position, plain-versus-plain floor from a same-session same-arm pass pair, Bonferroni cutoff over the tests that ran, permutation budget derived at ten grid steps below that cutoff), shipped beside the permutation comparator with the source identity recorded in `docs/validation.md`.
- A `--chunk` comparison contract in `gates/lossless_spec.py` and `gates/lossless_spec_compare.py`: every sampled pass records the request chunking it ran at, and a comparison — or a floor — declared at a different chunk is refused by name instead of being reported.
- Split-KV attention opt-in for the Gemma draft path (`UNO_GEMMA_SPLITKV=1`), which segments the draft attention over the KV axis and logs the engaged `width`, `head_size`, `q_heads`, `kv_heads` and `segments` per head family.
- Draft MoE top-k opt-in (`UNO_DRAFT_MOE_TOPK=4`): the drafter's MoE routers are captured and replayed at top-4 while the verifier keeps the configured top-8, with a partial-capture path that restores every router and clears the draft LoRA hook.
- Fail-closed admission for the top-k variant: an uncaptured serving shape is refused by dispatch key, environment variable and variant name instead of silently falling back to eager routing, and the startup receipt names the captured draft-row counts.
- A draft-graph coverage receipt and a dispatch-key diagnostic, so a captured-versus-dispatched `(num_tokens, effective_loras)` disagreement is visible in the log rather than inferred.
- `UNO_PROFILE` in `release/serve.sh`: the Gemma 4 profile is launched from the same pinned tooling as the Qwen3-8B profile, with `UNO_NOISE_LOW`, `UNO_GEMMA_SPLITKV` and `UNO_DRAFT_MOE_TOPK` documented and passed through.

### Changed

- The patch manifest is an ordered two-layer series against the digest-pinned upstream commit `00972dfd72988942138a7a6089eaee08580210b8`: `0001-uno-mrv2-base.patch` (the Model Runner V2 Uno base, tree `6ceef9dfa043d9a2d3f930522ecc7480105aa5a7`, the same tree v0.2.0 shipped) and `0002-uno-gemma4.patch` (the Gemma 4 port, head `cf87916880b051e8782521dfe2afa12e0627e172`). The reconstructed release tree is `0149f03eb8287bdfdcc916752b3851405695d350`, the squashed head's own tree.
- The base image is the postmerge CI image for that upstream commit, pinned by amd64 manifest digest `sha256:d55cb6858435cda5ab080987213b4a6b6bfce14ca9e0ffa2ecfab2b222818497`; the release remains Linux AMD64 only and preserves the base image's compiled CUDA libraries.

### Verified

- Qwen3-8B BF16 K=8 re-passes its v0.2.0 gate set on the v0.3.0 image: the shipped verifier reports PASS for the functional greedy pass and for the sampled chunk-1 and mixed chunk-8 distributional gates against a matched plain reference, speculation counters advance (2,751 drafts, 22,008 draft tokens, 8,131 accepted tokens across the candidate run), the live API and capacity checks pass, and the serving slice contains zero `JIT compilation during inference` warnings.
- The Gemma 4 profile is certified: Uno is as close to plain as plain is to itself across sessions on this hardware, under greedy and sampled decoding alike. The certification interprets the sampled comparisons alongside the cross-session same-arm controls. The kit's permutation gate does not apply to this profile on Ampere because the quantized model's own sampled output is not reproducible across sessions on near-tie tokens (docs/validation.md).
- Gemma-specific gates that do pass and are recorded with receipts: functional greedy decoding, the live API and capacity checks (health, models, greedy, sampled, streaming, shared-prefix, C=8, C=32), the fail-closed vision refusal (`Uno requires a language-only model`, exit 1), and the draft MoE top-k variant, which boots, serves a captured request, and refuses the uncaptured 16-draft-row shape by dispatch key, environment variable and variant name.
- The port evaluation measured Uno at 166.713 tokens/s and plain decoding at 143.694 tokens/s over five 384-token greedy requests, a 1.16× speedup. This measurement establishes throughput for the stated workload; the certification evidence is reported separately in docs/validation.md.

### Scope

- G2 preparation/KV, G3 attention, and broader G4/G7 qualification remain CUDA_UNVERIFIED; the available receipts support only the bounded scenarios exercised.
- The Gemma 4 profile is certified: Uno is as close to plain as plain is to itself across sessions on this hardware, under greedy and sampled decoding alike. The Qwen3-8B profile re-passes its v0.2.0 gate set on this image.

## [0.2.0] - 2026-09-14

### Changed

- The package is now the Model Runner V2 Uno implementation on vLLM `b87339888d29329c42c42573e34cc2beebdcc48b`, distributed for Linux AMD64 only; an ARM64 image follows when vLLM tags a release image containing this base.
- Upstream PR #55947 updated to the Model Runner V2 implementation agreed in RFC #55267, rebased onto vLLM main `b87339888d` (tensor parallelism supported; pipeline, data and context parallelism, KV transfer and KV-sharing fast prefill refuse at startup).
- Documented the PR revision's compatibility runs: Ampere (RTX 3090), Hopper (H100, FlashAttention 3 and 2), Blackwell (GB10, RTX 5090 at tensor-parallel 2).
- The PR revision's throughput over plain vLLM, same card and serving shape: 2.6x single-stream on an H100 (2.2x at eight streams, 1.7x at 32), 2.1 to 2.4x on a GB10 (1.1 to 1.6x at four and sixteen streams), 1.7 to 1.9x on an RTX 3090; faster than the Model Runner V1 build in every measured cell; SGLang's independent Uno integration within 3% at every concurrency.
- The PR revision's first-token latency is level with plain vLLM (same card and client, single-stream 28–31 ms against plain's 27–29 ms; zero kernel compilations in serving): the draft-input kernel no longer specialises on prompt length, every served draft launch is warmed at startup under a JIT-monitor self-check, and a request stops drafting once its remaining budget cannot consume another draft. Throughput on the same card 1.7–1.85x plain single-stream and 1.15–1.5x at four streams.
- The PR's continuous-batching test now forces a real preemption under a pinned KV pool and checks the resumed request's tokens against its solo run; the greedy exact-token comparison carries a plain-vs-plain control with a tie-aware verdict, since a CUDA-graph engine on Ampere does not reproduce itself bit-exactly across processes.

## [0.1.0] - 2026-09-08

- Prebuilt NVIDIA containers for Linux AMD64 and ARM64, using the same pinned Uno implementation.
- Native build-platform selection and an explicit `PLATFORM` override.
- Direct pull-and-run instructions, with source builds and validation details in their own sections.
- Versioned per-platform image identities and hardware integration records.
- GPU serving checks passed on RTX 3090 (Ampere) and GB10 (Blackwell), including streaming, shared-prefix requests and batches of 8 and 32 concurrent requests.

## [0.1.0rc1] - 2026-09-08

First public tagged version of Uno for vLLM.

### Added

- Consolidated, sanitized Uno integration patch pinned to vLLM commit `e962733e08d10f7ca65dac4df99e116460b8b174`.
- Native two-pass Uno serving with draft-only LoRA routing, asynchronous scheduling, private draft graphs, first-draft replay, overlapping LoRA work, prefix caching, and seed-row reuse.
- Reproducible source audit, patch application, local image build, serving, verification, and bundle helpers under `release/`.
- Selected sampled, mixed-batch, greedy, and execution-path gates under `gates/`.
- Pinned Qwen3-8B BF16, `K=8`, single-GPU Linux AMD64 serving profile, including an explicit FlashAttention 2 setting for Ampere.
- Reader-facing configuration and validation guides, citation metadata, and upstream attribution.

### Validated

- 368 source-level CPU tests passed with no skips on the public source under Python 3.12.
- 16 package and HTTP-gate regression tests passed, including mixed-load failure detection.
- A Linux AMD64 image build preserved all 17 checked compiled libraries.
- A bounded RTX 3090 integration run loaded compiled CUDA, the pinned Qwen model, and the Uno adapter; served a 256-token completion; and observed active drafting, private graph replay, and seed-row reuse.

### Scope

- Published source and a prebuilt Linux AMD64 container at `ghcr.io/brntech/vllm-uno:0.1.0rc1`; local image builds remain available.
- Included matched sampled-distribution and strict greedy reference/candidate verification tools.
- Historical H100 research results are documented in the companion paper. ARM64/Blackwell packaging was added in `0.1.0`; multi-GPU execution requires separate engineering and validation.

[0.1.0rc1]: https://github.com/brntech/vllm-uno/releases/tag/v0.1.0rc1

[0.1.0]: https://github.com/brntech/vllm-uno/releases/tag/v0.1.0

[0.2.0]: https://github.com/brntech/vllm-uno/releases/tag/v0.2.0

[0.3.0]: https://github.com/brntech/vllm-uno/releases/tag/v0.3.0

[0.4.0]: https://github.com/brntech/vllm-uno/releases/tag/v0.4.0

[0.4.1]: https://github.com/brntech/vllm-uno/releases/tag/v0.4.1

[0.4.2]: https://github.com/brntech/vllm-uno/releases/tag/v0.4.2

[0.4.3]: https://github.com/brntech/vllm-uno/releases/tag/v0.4.3

[0.4.4]: https://github.com/brntech/vllm-uno/releases/tag/v0.4.4

[0.4.4-rocm]: https://github.com/brntech/vllm-uno/releases/tag/v0.4.4-rocm

[0.4.5]: https://github.com/brntech/vllm-uno/releases/tag/v0.4.5
