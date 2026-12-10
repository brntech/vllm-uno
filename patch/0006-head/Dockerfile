# syntax=docker/dockerfile:1
# SPDX-License-Identifier: Apache-2.0
# Uno for vLLM, causal head (development overlay on v0.4.4): uno_head.py and its hook in uno.py. With UNO_HEAD=auto
# (the default) a server uses the head when the Uno adapter ships rectifier_config.json and rectifier_model.safetensors
# (IFM's Uno-Plus export); an adapter without them, or UNO_HEAD=0, runs the v0.4.4 path unchanged.
# Build from the repository root:
#   docker build -f patch/0006-head/Dockerfile -t vllm-uno:0.4.4-head .
ARG BASE_IMAGE=ghcr.io/brntech/vllm-uno:0.4.4
FROM ${BASE_IMAGE}
ARG VP=/usr/local/lib/python3.12/dist-packages/vllm
ARG P=patch/0006-head
COPY ${P}/uno_head.py ${VP}/v1/worker/gpu/spec_decode/uno_head.py
COPY ${P}/uno.py.diff /tmp/head/uno.py.diff
COPY tests/test_uno_head.py /opt/uno-kit/tests/test_uno_head.py
RUN set -e; \
    patch --forward --batch ${VP}/v1/worker/gpu/spec_decode/uno.py /tmp/head/uno.py.diff; \
    find ${VP} -name '*.orig' -delete; \
    rm -rf /tmp/head; \
    python3 -c "import vllm.v1.worker.gpu.spec_decode.uno as u, vllm.v1.worker.gpu.spec_decode.uno_head as h; assert u.UnoSpeculator.causal_head is None and h.head_mode_from_env() == 'auto'; print('vllm-uno causal head overlay: import ok')"; \
    python3 /opt/uno-kit/tests/test_uno_head.py
LABEL ai.uno.overlay="causal head (UNO_HEAD), development overlay on v0.4.4"
