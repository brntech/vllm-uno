"""CPU test setup for the v0.4.5 release image (no GPU, no network; Triton interpreter for vLLM's imports)."""

import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import triton.backends as _tb  # noqa: E402

if "nvidia" in _tb.backends:
    _tb.backends["nvidia"].driver.is_active = staticmethod(lambda: True)
