#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Linux/Bash + Python 3. Profiles: qwen3 (Qwen3-8B BF16) and gemma4 (Gemma 4 26B A4B AWQ).
set -euo pipefail
if [[ ${1:-} == --help ]]; then
  cat <<'HELP'
Usage: bash release/serve.sh [MODEL [LOCAL_ADAPTER_OR_HF_REPO]] [-- VLLM_ARGS...]
Profiles, chosen by UNO_PROFILE:
  qwen3 (default) Qwen/Qwen3-8B BF16, K=8, s-sahoo/uno-qwen3-8B (adapter/ subdirectory),
        FlashAttention 2, max_num_seqs=16, explicit 2 GiB KV cache,
        capture sizes [1,2,4,8,16,32,64,128,144].
  gemma4 Gemma 4 26B A4B AWQ, K=4, language-only, TRITON_ATTN, hybrid KV cache
        manager on, max_model_len=32768 (UNO_MAX_MODEL_LEN), max_num_seqs=8,
        gpu_memory_utilization 0.90, capture sizes covering 32 draft rows and
        40-row verify batches (64 with UNO_GEMMA_SPLITKV_MULTI=1), split-KV
        draft attention and the 64k Gemma 4 draft vocabulary on by default.
        Pass the model and the local adapter directory.
        UNO_RECOMMENDED=1 turns on the recommended settings in one switch:
        UNO_K=5 UNO_PLOOKUP_L=2 UNO_PLOOKUP_MAX_CTX=4096 UNO_DRAFT_MOE_TOPK=4
        UNO_GEMMA_SPLITKV_MULTI=1 (and so capture sizes to 64). A variable you
        set yourself wins. Set empty: UNO_PLOOKUP_L= turns prompt lookup off,
        UNO_DRAFT_MOE_TOPK= drafts with all 8 experts, UNO_GEMMA_SPLITKV_MULTI=
        turns the multi-request path off; UNO_K= and, with lookup on,
        UNO_PLOOKUP_MAX_CTX= are refused at startup (no measured meaning).
        With UNO_GEMMA_SPLITKV_MULTI=1, K + UNO_PLOOKUP_L + 1 above 9 is
        refused (wider verify steps never reach the split-KV kernel).
        UNO_DRAFT_MOE_TOPK=4 needs an SM86 GPU (RTX 3090 class) and refuses
        to start elsewhere: there, add UNO_DRAFT_MOE_TOPK= (empty).
Environment: UNO_PROFILE, UNO_K, UNO_MASK_TOKEN_ID, UNO_NOISE_SEED, UNO_NOISE_LOW,
  MODEL_REVISION / UNO_ADAPTER_REVISION (recorded Qwen and Gemma model pins by
  default), UNO_MAX_MODEL_LEN (gemma4 context, default 32768),
  SERVED_MODEL_NAME=uno-qwen3-8b, HOST=0.0.0.0, PORT=8000, PYTHON=python3.
  Engine-side switches read by the runner: UNO_GEMMA_SPLITKV (split-KV draft
  attention; gemma4 default 1, 0 turns it off), UNO_DRAFT_VOCAB (draft
  vocabulary JSON; gemma4 default the shipped 64k list, empty turns it off),
  VLLM_TUNED_CONFIG_FOLDER (LoRA kernel configs; gemma4 default the shipped
  RTX 3090 files, empty turns them off), UNO_DRAFT_MOE_TOPK=4 (draft MoE
  top-k opt-in; gemma4 only), UNO_PLOOKUP_L / UNO_PLOOKUP_MAX_CTX (prompt
  lookup after the K drafts, and the context length above which a request
  skips it) and UNO_GEMMA_SPLITKV_MULTI=1 (split-KV attention also for steps
  with several requests in flight; gemma4 only, needs UNO_GEMMA_SPLITKV=1).
  UNO_RECOMMENDED=1 sets the recommended values of these (gemma4 only).
UNO_DRY_RUN=1 prints the command without importing vLLM/downloading weights.
Numeric settings (UNO_K, UNO_PLOOKUP_L, UNO_PLOOKUP_MAX_CTX, UNO_MASK_TOKEN_ID,
  UNO_NOISE_SEED, UNO_NOISE_LOW, UNO_MAX_MODEL_LEN) must be whole numbers;
  surrounding spaces are ignored, anything else is refused at startup.
Extra flags after -- override defaults; re-gate any changed configuration.
HELP
  exit 0
fi
profile=${UNO_PROFILE:-qwen3}
is_on() { case ${1,,} in 1|true|yes|on) return 0;; *) return 1;; esac; }
# v0.4.4: ONE parser for every numeric override. A set, non-empty value is stripped of surrounding whitespace and must
# then be digits; anything else (+8, 8x, a lone space) is refused here. The width check below, the settings line and
# the Python block that builds the speculative config all read the parsed value; the engine reads it from the env.
uint() {
  local n v
  for n; do
    [[ -n ${!n:-} ]] || continue
    v=${!n}; v=${v#"${v%%[![:space:]]*}"}; v=${v%"${v##*[![:space:]]}"}
    [[ $v =~ ^[0-9]+$ ]] || { echo "$n must be a whole number (got '${!n}')." >&2; exit 2; }
    printf -v "$n" '%s' "$v"
  done
}
uint UNO_K UNO_PLOOKUP_L UNO_PLOOKUP_MAX_CTX UNO_MASK_TOKEN_ID UNO_NOISE_SEED UNO_NOISE_LOW UNO_MAX_MODEL_LEN
case ${UNO_RECOMMENDED:-0} in
  0) ;;
  1) if [[ $profile != gemma4 ]]; then echo 'UNO_RECOMMENDED=1 applies to UNO_PROFILE=gemma4 only.' >&2; exit 2; fi
     # v0.4.4: the measured recipe in one switch. ${VAR-default}: a variable already set, even to empty, is kept. An empty
     # override must mean what the help says, or be refused: an empty UNO_K would fall back to the profile's K=4 and an
     # empty UNO_PLOOKUP_MAX_CTX with lookup on would drop the length gate, both unmeasured with the rest of the recipe.
     [[ ${UNO_K-unset} != '' ]] || { echo 'UNO_K= (empty) has no meaning with UNO_RECOMMENDED=1: unset it for K=5, or set a value.' >&2; exit 2; }
     export UNO_K=${UNO_K-5} UNO_PLOOKUP_L=${UNO_PLOOKUP_L-2} UNO_PLOOKUP_MAX_CTX=${UNO_PLOOKUP_MAX_CTX-4096} \
       UNO_DRAFT_MOE_TOPK=${UNO_DRAFT_MOE_TOPK-4} UNO_GEMMA_SPLITKV_MULTI=${UNO_GEMMA_SPLITKV_MULTI-1}
     if [[ -z $UNO_PLOOKUP_MAX_CTX ]] && ((10#${UNO_PLOOKUP_L:-0} > 0)); then
       echo 'UNO_PLOOKUP_MAX_CTX= (empty) with prompt lookup on would run lookup at every context length: set a length, or UNO_PLOOKUP_L= to turn lookup off.' >&2
       exit 2
     fi ;;
  *) echo 'UNO_RECOMMENDED must be 0 or 1.' >&2; exit 2 ;;
esac
# UNO_GEMMA_SPLITKV_MULTI is read here, before the profiles, so that a value no profile handles is refused on any profile.
case ${UNO_GEMMA_SPLITKV_MULTI:-} in
  ''|0|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo]|[Oo][Ff][Ff]) multi=0 ;;
  1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn])
    multi=1
    if [[ $profile != gemma4 ]]; then echo 'UNO_GEMMA_SPLITKV_MULTI=1 applies to UNO_PROFILE=gemma4 only.' >&2; exit 2; fi ;;
  *) echo 'UNO_GEMMA_SPLITKV_MULTI must be 1 or 0 (or true/false, yes/no, on/off).' >&2; exit 2 ;;
esac
case $profile in
  qwen3)
    model=Qwen/Qwen3-8B
    adapter=s-sahoo/uno-qwen3-8B
    served=uno-qwen3-8b
    k=${UNO_K:-8}
    mask=${UNO_MASK_TOKEN_ID:-151669}
    seed=${UNO_NOISE_SEED:-0}
    noise_low=${UNO_NOISE_LOW:-}
    flags=(--attention-backend FLASH_ATTN --attention-config '{"flash_attn_version":2}' --enable-prefix-caching
      --max-model-len 4096 --max-num-seqs 16 --max-num-batched-tokens 2048
      --kv-cache-memory-bytes 2147483648 --dtype bfloat16
      --enable-lora --max-lora-rank 128 --max-loras 2
      --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,144]}')
    ;;
  gemma4)
    model=cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit
    adapter=
    served=uno-gemma4-26b-a4b
    k=${UNO_K:-4}
    mask=${UNO_MASK_TOKEN_ID:-262144}
    seed=${UNO_NOISE_SEED:-29}
    noise_low=${UNO_NOISE_LOW:-0}
    # v0.4.0: Uno drafts on Gemma 4's hybrid (sliding-window + full) KV layout, so the hybrid KV cache manager stays on
    # and the profile starts at 32k context; the draft head scores the shipped 64k Gemma 4 draft vocabulary
    # (UNO_DRAFT_VOCAB= empty restores the full-vocabulary draft head). Verification always scores the full vocabulary.
    export UNO_DRAFT_VOCAB=${UNO_DRAFT_VOCAB-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/gemma4-draft-vocab-65536.json}
    # Split-KV draft attention is on by default for Gemma 4 since v0.4.0: at 32k context the draft rows' attention over a
    # long cache dominates, and every v0.4.0 measurement (speed and lossless) ran with it. UNO_GEMMA_SPLITKV=0 turns it off.
    export UNO_GEMMA_SPLITKV=${UNO_GEMMA_SPLITKV-1}
    # v0.4.4: UNO_GEMMA_SPLITKV_MULTI=1 admits steps with several requests in flight (every request at the same width) to
    # the same split-KV attention kernel; one request per step is unchanged. It needs split-KV on, and it brings capture
    # sizes 48, 56 and 64 so that 6 to 8 requests at verify width 8 replay FULL CUDA graphs. The two go together: the
    # larger capture sizes alone, with the stock attention kernel, cost about 21k tokens of KV cache at startup.
    # The kernel admits verify widths 2 to 9 (K drafts + L lookup tokens + 1): a wider step would silently take the
    # general kernel and outgrow the uniform graphs, so the launcher refuses it.
    caps=1,2,3,4,5,6,7,8,9,10,12,14,16,20,24,28,32,40
    if ((multi)); then
      is_on "$UNO_GEMMA_SPLITKV" || { echo 'UNO_GEMMA_SPLITKV_MULTI=1 needs UNO_GEMMA_SPLITKV=1.' >&2; exit 2; }
      if ((10#$k + 10#${UNO_PLOOKUP_L:-0} + 1 > 9)); then  # both parsed by uint(): no value can skip this check
        echo "UNO_GEMMA_SPLITKV_MULTI=1 needs UNO_K + UNO_PLOOKUP_L + 1 <= 9 (got $k + ${UNO_PLOOKUP_L:-0} + 1)." >&2; exit 2
      fi
      export UNO_GEMMA_SPLITKV_MULTI
      caps+=,48,56,64
    elif [[ -n ${UNO_GEMMA_SPLITKV_MULTI:-} ]]; then
      export UNO_GEMMA_SPLITKV_MULTI
    fi
    # v0.4.1: tuned Triton configs for the adapter's LoRA kernels on the RTX 3090 (Uno's draft-pass shapes, m 4-40).
    # vLLM loads <GPU name>_SHRINK.json / _EXPAND_FALSE.json from this folder; any other GPU finds no file for its name
    # and keeps vLLM's default configs. VLLM_TUNED_CONFIG_FOLDER= (empty) turns the tuned configs off.
    export VLLM_TUNED_CONFIG_FOLDER=${VLLM_TUNED_CONFIG_FOLDER-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/lora-configs}
    [[ -n $VLLM_TUNED_CONFIG_FOLDER ]] || unset VLLM_TUNED_CONFIG_FOLDER
    flags=(--dtype bfloat16 --attention-backend TRITON_ATTN --language-model-only
      --enable-prefix-caching --seed 29
      --max-model-len ${UNO_MAX_MODEL_LEN:-32768} --max-num-seqs 8 --max-num-batched-tokens 2048
      --gpu-memory-utilization 0.90
      --enable-lora --lora-dtype bfloat16 --max-lora-rank 16 --max-loras 2 --max-cpu-loras 2
      --lora-target-modules qkv_proj o_proj gate_up_proj down_proj
      --compilation-config "{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"cudagraph_capture_sizes\":[$caps]}")
    ;;
  *)
    echo 'UNO_PROFILE must be qwen3 or gemma4.' >&2
    exit 2
    ;;
esac
if (($#)) && [[ $1 != --* ]]; then model=$1; shift; fi
if (($#)) && [[ $1 != --* ]]; then adapter=$1; shift; fi
if [[ ${1:-} == -- ]]; then shift; fi
py=${PYTHON:-python3}
model_rev=${MODEL_REVISION:-}
adapter_rev=${UNO_ADAPTER_REVISION:-}
if [[ $model == Qwen/Qwen3-8B && -z $model_rev ]]; then
  model_rev=b968826d9c46dd6066d109eabc6255188de91218
fi
if [[ $model == cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit && -z $model_rev ]]; then
  model_rev=0ef577a5710035bd2d3a3f27e4f5cb2e86a9a9ba
fi
if [[ $adapter == s-sahoo/uno-qwen3-8B && -z $adapter_rev ]]; then
  adapter_rev=8819e09ac901e7290d8d89d62c98b9f756c602fe
fi
if [[ $profile == gemma4 && -z $adapter ]]; then
  echo 'The gemma4 profile needs an adapter: pass the local adapter directory as the second argument.' >&2
  exit 2
fi
if [[ ${UNO_DRY_RUN:-0} != 1 ]]; then
  adapter=$("$py" - "$adapter" "$adapter_rev" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1]).expanduser()
if not root.is_dir():
    from huggingface_hub import snapshot_download
    # The rectifier pair lives next to the Uno LoRA, at the repository root or under adapter/. A headless adapter has
    # neither file; allow_patterns ignores the absent names, so a normal adapter download still succeeds.
    root = pathlib.Path(snapshot_download(sys.argv[1], revision=sys.argv[2] or None,
                        allow_patterns=['adapter/*', 'adapter_config.json',
                                        'adapter_model.safetensors', 'adapter_model.bin',
                                        'rectifier_config.json', 'rectifier_model.safetensors',
                                        'adapter/rectifier_config.json', 'adapter/rectifier_model.safetensors']))
if not (root / 'adapter_config.json').is_file() and (root / 'adapter/adapter_config.json').is_file():
    root /= 'adapter'
if not (root / 'adapter_config.json').is_file():
    raise SystemExit(f'No adapter_config.json found at {root} or its adapter/ directory')
print(root.resolve())
PY
)
elif [[ $adapter == s-sahoo/uno-qwen3-8B ]]; then
  adapter="<HF_CACHE>/models--s-sahoo--uno-qwen3-8B/snapshots/$adapter_rev/adapter"
fi
spec=$("$py" - "$adapter" "$k" "$mask" "$seed" "$noise_low" <<'PY'
import json,sys
k=int(sys.argv[2])
if k < 1: raise SystemExit('UNO_K must be positive')
mask_token_id=int(sys.argv[3])
if mask_token_id <= 1: raise SystemExit('UNO_MASK_TOKEN_ID must be greater than 1')
noise_seed=int(sys.argv[4])
# Prompt lookup: UNO_PLOOKUP_L lookup tokens are verified after the K Uno drafts (engine reads the same variable).
import os
pl=os.environ.get('UNO_PLOOKUP_L','').strip() or '0'
if not pl.isdigit() or int(pl) > 8: raise SystemExit('UNO_PLOOKUP_L must be an integer in 0..8')
c=dict(method='uno', uno_lora_path=sys.argv[1],
       uno_mask_token_id=mask_token_id, uno_noise_seed=noise_seed,
       num_speculative_tokens=k+int(pl))
if sys.argv[5]:
    noise_low=int(sys.argv[5])
    if not 0 <= noise_low < mask_token_id: raise SystemExit('UNO_NOISE_LOW must satisfy 0 <= UNO_NOISE_LOW < UNO_MASK_TOKEN_ID')
    c['uno_noise_low']=noise_low
print(json.dumps(c,separators=(',',':')))
PY
)
cmd=(env VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_LORA_ENABLE_DUAL_STREAM=1
  "$py" -m vllm.entrypoints.cli.main serve "$model"
  --served-model-name "${SERVED_MODEL_NAME:-$served}"
  --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
  --tensor-parallel-size 1 --api-server-count 1
  --async-scheduling --enable-log-requests --jit-monitor-verbose
  --generation-config vllm "${flags[@]}"
  --speculative-config "$spec")
[[ -z $model_rev ]] || cmd+=(--revision "$model_rev")
[[ -z ${VLLM_TUNED_CONFIG_FOLDER:-} ]] || cmd=("${cmd[0]}" "VLLM_TUNED_CONFIG_FOLDER=$VLLM_TUNED_CONFIG_FOLDER" "${cmd[@]:1}")
cmd+=("$@")
if [[ $profile == gemma4 ]]; then
  printf 'Uno settings: UNO_RECOMMENDED=%s UNO_K=%s UNO_PLOOKUP_L=%s UNO_PLOOKUP_MAX_CTX=%s UNO_DRAFT_MOE_TOPK=%s UNO_GEMMA_SPLITKV=%s UNO_GEMMA_SPLITKV_MULTI=%s capture_sizes=[%s]\n' \
    "${UNO_RECOMMENDED:-0}" "$k" "${UNO_PLOOKUP_L:-}" "${UNO_PLOOKUP_MAX_CTX:-}" "${UNO_DRAFT_MOE_TOPK:-}" "${UNO_GEMMA_SPLITKV:-}" "${UNO_GEMMA_SPLITKV_MULTI:-}" "$caps" >&2
fi
printf 'Uno launch (profile=%s adapter_revision=%s): ' "$profile" "$adapter_rev" >&2
printf '%q ' "${cmd[@]}" >&2
printf '\n' >&2
if [[ ${UNO_DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "${cmd[@]}"; printf '\n'
  exit 0
fi
exec "${cmd[@]}"
