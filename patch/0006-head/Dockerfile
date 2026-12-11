# syntax=docker/dockerfile:1
# SPDX-License-Identifier: Apache-2.0
# Uno for vLLM v0.4.5 = the published v0.4.4 image + patch/0006-head: the causal head (rectifier) that IFM's Uno-Plus
# adapters ship. With UNO_HEAD=auto (the default) a server uses the head when the Uno adapter has rectifier_config.json
# and rectifier_model.safetensors; an adapter without them (our Gemma 4 adapters), or UNO_HEAD=off, runs the v0.4.4 path
# unchanged. The build runs the head's CPU tests and the import check; it fails if the overlay is not installed.
# Build from the repository root, so the image carries this release's own documentation:
#   docker build -f patch/0006-head/Dockerfile -t vllm-uno:0.4.5 .
# The base is a literal digest, not a build arg: a caller cannot replace the v0.4.4 image the release is measured against.
FROM ghcr.io/brntech/vllm-uno:0.4.4@sha256:01b918ad11ff2dcb62c0773e59989b83e104f46d68ef6a8eaa0c3498ab446fe1
ARG VP=/usr/local/lib/python3.12/dist-packages/vllm
ARG P=patch/0006-head
COPY ${P}/uno_head.py ${VP}/v1/worker/gpu/spec_decode/uno_head.py
COPY ${P}/uno.py.diff /tmp/head/uno.py.diff
COPY tests/test_uno_head.py /tmp/head/test_uno_head.py
COPY release/serve.sh /opt/uno-kit/release/serve.sh
# pipefail needs bash: the base image's /bin/sh is dash.
SHELL ["/bin/bash", "-c"]
RUN set -euo pipefail; \
    patch --forward --batch ${VP}/v1/worker/gpu/spec_decode/uno.py /tmp/head/uno.py.diff; \
    find ${VP} -name '*.orig' -delete; \
    python3 -c "import vllm.v1.worker.gpu.spec_decode.uno as u, vllm.v1.worker.gpu.spec_decode.uno_head as h; assert u.UnoSpeculator.causal_head is None; assert h.head_mode_from_env() == 'auto'; assert h.DEFAULT_CANDIDATES == 256; assert h.resolve_candidates(None, None, 1000, 'build') == 256; print('vllm-uno causal head overlay: import ok')"; \
    python3 /tmp/head/test_uno_head.py; \
    bash -n /opt/uno-kit/release/serve.sh; \
    echo 0.4.5 > /opt/uno-kit/release/VERSION; \
    UNO_PROFILE=gemma4 UNO_RECOMMENDED=1 UNO_DRY_RUN=1 bash /opt/uno-kit/release/serve.sh m /tmp 2>&1 >/dev/null | grep -qx 'Uno settings: UNO_RECOMMENDED=1 UNO_K=5 UNO_PLOOKUP_L=2 UNO_PLOOKUP_MAX_CTX=4096 UNO_DRAFT_MOE_TOPK=4 UNO_GEMMA_SPLITKV=1 UNO_GEMMA_SPLITKV_MULTI=1 capture_sizes=\[1,2,3,4,5,6,7,8,9,10,12,14,16,20,24,28,32,40,48,56,64\]' ||{ echo 'UNO_RECOMMENDED dry run failed (the launcher must be the v0.4.4 one)'; exit 1; }; \
    env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root LANG=C.UTF-8 UNO_PROFILE=gemma4 UNO_RECOMMENDED=1 UNO_DRY_RUN=1 bash /opt/uno-kit/release/serve.sh m /tmp > /tmp/head/dry-run.txt 2>/dev/null; \
    [ "$(sha256sum < /tmp/head/dry-run.txt | cut -d' ' -f1)" = 3eaf58c655fc6b41c726369360ea1e832db7a148ec0e9eafd78bf63d0c8ea75d ] || { echo 'the launcher no longer prints the measured v0.4.4 engine command'; exit 1; }; \
    rm -f /opt/uno-runtime.sha256; \
    sha256sum ${VP}/v1/worker/gpu/spec_decode/uno.py ${VP}/v1/worker/gpu/spec_decode/uno_head.py \
      ${VP}/v1/worker/gpu/spec_decode/uno_plookup.py ${VP}/v1/worker/gpu/model_runner.py \
      ${VP}/v1/attention/backends/triton_attn.py ${VP}/v1/attention/ops/triton_unified_attention.py \
      /opt/uno-kit/release/serve.sh ${VP}/v1/core/sched/scheduler.py ${VP}/v1/core/sched/async_scheduler.py \
      ${VP}/v1/worker/gpu/cudagraph_utils.py > /opt/uno-runtime.sha256; \
    rm -rf /tmp/head; \
    rm -rf /opt/uno-kit/docs /opt/uno-kit/README.md /opt/uno-kit/CHANGELOG.md /opt/uno-kit/CITATION.cff /opt/uno-kit/RELEASE-NOTES-*.md
# The kit text in /opt/uno-kit is this release's (the base layers carry the v0.4.4 text): exactly the documents
# release/assets.json lists, plus the release notes. Named, never a directory or a glob.
COPY README.md CHANGELOG.md CITATION.cff RELEASE-NOTES-0.4.0.md RELEASE-NOTES-0.4.1.md RELEASE-NOTES-0.4.2.md \
     RELEASE-NOTES-0.4.3.md RELEASE-NOTES-0.4.4.md RELEASE-NOTES-0.4.5.md /opt/uno-kit/
COPY docs/PR-DESCRIPTION-GEMMA.md docs/configuration.md docs/validation.md /opt/uno-kit/docs/
LABEL org.opencontainers.image.version="0.4.5" \
      ai.uno.release.base="vllm-uno:0.4.4" \
      ai.uno.overlay="causal head (UNO_HEAD) for Uno-Plus adapters (v0.4.5)"
