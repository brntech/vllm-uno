# SPDX-License-Identifier: Apache-2.0
"""Uno causal head: a previous-token bias on Uno's noise rows.

Uno drafts K rows per request in one forward. Row 0 reads the last verified token; rows 1..K-1 are noise rows, and none
of them sees what the row before it drafted. A causal head (IFM's Uno-Plus "rectifier", the vanilla Markov head of
DSpark) adds ``W1[prev] . W2[c]`` to the logit of each candidate ``c`` of a noise row, where ``prev`` is the token drafted
by the row before it. Rows are then sampled left to right, so each noise row is conditioned on the draft before it.
Row 0 is left alone: it already reads its previous token, and IFM trains the head on noise rows only.

Only the top-K base candidates of each noise row are biased, as in vLLM's DSpark top-k path and IFM's engine; every
other entry becomes -inf. A probabilistic draft samples from, and caches, exactly that truncated distribution, so the
rejection sampler stays exact. A greedy draft takes the argmax chain over the same candidates.

The bias is added to the model's final draft logits (after any soft cap and scale), which is where IFM's trainer adds
it and where a trainer of ours must add it too.

Weights: ``rectifier_config.json`` and ``rectifier_model.safetensors`` next to the Uno LoRA (IFM's export:
``markov_w1`` and ``markov_w2``, both ``[vocab, rank]``, optionally prefixed ``rectifier.``).

``UNO_HEAD``: ``auto`` (default) uses the head when the adapter ships one, ``1`` requires one, ``0`` never uses it.
``UNO_HEAD_CANDIDATES``: candidates per noise row (default 256, IFM's value).
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable

import torch

CONFIG_FILE = "rectifier_config.json"
WEIGHTS_FILE = "rectifier_model.safetensors"
DEFAULT_CANDIDATES = 256


def head_mode_from_env() -> str:
    mode = os.environ.get("UNO_HEAD", "auto").strip().lower() or "auto"
    if mode not in ("auto", "1", "0"):
        raise ValueError(f"UNO_HEAD must be auto, 1 or 0; got {mode!r}")
    return mode


def candidates_from_env() -> int | None:
    """UNO_HEAD_CANDIDATES as an int, or None when unset (then the export's recorded count, else the default)."""
    raw = os.environ.get("UNO_HEAD_CANDIDATES", "").strip()
    if not raw:
        return None
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"UNO_HEAD_CANDIDATES must be a positive integer; got {raw!r}")
    return int(raw)


def resolve_candidates(recorded: object, explicit: int | None, vocab_size: int, where: str) -> int:
    """The candidate count to serve: the one the export records, an explicit one that must agree with it, else the
    default. A recorded or explicit count must fit the vocabulary; only the unrecorded default shrinks to a tiny one."""
    if recorded is not None and (type(recorded) is not int or not 1 <= recorded <= vocab_size):
        raise ValueError(
            f"Uno causal head num_candidates must be an integer in [1, {vocab_size}]; got {recorded!r} in {where}"
        )
    if explicit is not None and not 1 <= explicit <= vocab_size:
        raise ValueError(f"Uno causal head candidates {explicit} must be in [1, {vocab_size}]")
    if recorded is not None and explicit is not None and explicit != recorded:
        raise ValueError(f"UNO_HEAD_CANDIDATES={explicit} conflicts with num_candidates={recorded} recorded in {where}")
    if recorded is not None:
        return recorded
    return explicit if explicit is not None else min(DEFAULT_CANDIDATES, vocab_size)


class UnoCausalHead:
    """The two head tables on the device, and the left-to-right draft chain."""

    def __init__(self, w1: torch.Tensor, w2: torch.Tensor, num_candidates: int = DEFAULT_CANDIDATES):
        if w1.ndim != 2 or w1.shape != w2.shape:
            raise ValueError(
                f"Uno causal head tables must both be [vocab, rank]; got {tuple(w1.shape)} and {tuple(w2.shape)}"
            )
        self.w1 = w1
        self.w2 = w2
        self.vocab_size, self.rank = (int(d) for d in w1.shape)
        self.num_candidates = min(int(num_candidates), self.vocab_size)

    def bias(self, prev: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
        """fp32 [n, K]: bias of each candidate ``cand[i, c]`` given the previous token ``prev[i]``."""
        # Padded rows (CUDA-graph padding, idx_mapping -1) can carry an out-of-vocabulary id from the sampler's
        # block argmax; their drafts are discarded, but the lookup must stay in bounds.
        embed = self.w1.index_select(0, prev.long().clamp(0, self.vocab_size - 1))  # [n, r]
        rows = torch.nn.functional.embedding(cand, self.w2)  # [n, K, r]
        return torch.bmm(rows, embed.unsqueeze(-1)).squeeze(-1).float()

    def candidates(self, logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-K values (fp32) and ids of the noise rows of ``logits`` viewed as [n, k, V]: [n, k-1, K] each."""
        view = logits.view(-1, k, logits.shape[-1])
        values, ids = view[:, 1:].topk(self.num_candidates, dim=-1)
        return values.float(), ids

    def check_vocab(self, logits: torch.Tensor) -> None:
        if logits.shape[-1] != self.vocab_size:
            raise RuntimeError(
                f"Uno causal head vocabulary ({self.vocab_size}) does not match the draft logits ({logits.shape[-1]})"
            )

    def greedy(self, logits: torch.Tensor, k: int) -> torch.Tensor:
        """Greedy draft chain. ``logits`` is [n*k, V], k rows per request; returns [n*k] token ids."""
        self.check_vocab(logits)
        n = logits.shape[0] // k
        view = logits.view(n, k, -1)
        out = torch.empty((n, k), dtype=torch.int64, device=logits.device)
        out[:, 0] = view[:, 0].argmax(dim=-1)
        if k > 1:
            values, ids = self.candidates(logits, k)
            prev = out[:, 0]
            for j in range(1, k):
                score = values[:, j - 1] + self.bias(prev, ids[:, j - 1])
                prev = ids[:, j - 1].gather(1, score.argmax(dim=-1, keepdim=True)).squeeze(1)
                out[:, j] = prev
        return out.view(-1)

    def sample(
        self,
        logits: torch.Tensor,
        k: int,
        sample_row: Callable[[int, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Probabilistic draft chain. ``sample_row(j, row_logits)`` samples row j of every request from
        ``row_logits`` [n, V] and caches those logits as the draft distribution. Noise rows are rewritten in place
        (``logits`` must be scratch): -inf except their candidates, which get value + bias given the previous draft."""
        self.check_vocab(logits)
        n = logits.shape[0] // k
        view = logits.view(n, k, -1)
        out = torch.empty((n, k), dtype=torch.int64, device=logits.device)
        if k > 1:
            values, ids = self.candidates(logits, k)  # before any row is rewritten
        for j in range(k):
            row = view[:, j]
            if j > 0:
                rectified = values[:, j - 1] + self.bias(out[:, j - 1], ids[:, j - 1])
                row.fill_(float("-inf"))
                row.scatter_(1, ids[:, j - 1], rectified.to(row.dtype))
            out[:, j] = sample_row(j, row)
        return out.view(-1)


def resolve_adapter_dir(adapter_path: str) -> str | None:
    """A local adapter directory, or the cached snapshot of a Hub id (None when neither has a head config)."""
    if os.path.isdir(adapter_path):
        return adapter_path
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(adapter_path, allow_patterns=[CONFIG_FILE, WEIGHTS_FILE])
    except Exception:  # noqa: BLE001 - an unreachable id simply has no head
        return None


def load_causal_head(
    adapter_path: str,
    vocab_size: int,
    dtype: torch.dtype,
    device: torch.device,
    mode: str | None = None,
    num_candidates: int | None = None,
) -> UnoCausalHead | None:
    """Load the head that ships next to the Uno LoRA, per ``UNO_HEAD``. None when it is off or absent in auto mode."""
    mode = head_mode_from_env() if mode is None else mode
    if mode == "0":
        return None
    adapter_dir = resolve_adapter_dir(adapter_path)
    config_path = os.path.join(adapter_dir, CONFIG_FILE) if adapter_dir else None
    if config_path is None or not os.path.isfile(config_path):
        if mode == "1":
            raise ValueError(f"UNO_HEAD=1 but the Uno adapter {adapter_path} has no {CONFIG_FILE}")
        return None
    with open(config_path, encoding="utf-8") as fh:
        config = json.load(fh)
    if config.get("type") != "vanilla":
        raise ValueError(f"Only the vanilla Uno causal head is supported; got {config.get('type')!r} in {config_path}")
    if int(config.get("vocab_size", -1)) != vocab_size:
        raise ValueError(
            f"Uno causal head vocabulary ({config.get('vocab_size')}) does not match the model's ({vocab_size})"
        )
    from safetensors.torch import load_file

    state = {
        name.removeprefix("rectifier."): tensor
        for name, tensor in load_file(os.path.join(adapter_dir, WEIGHTS_FILE)).items()
    }
    missing = {"markov_w1.weight", "markov_w2.weight"} - state.keys()
    if missing:
        raise ValueError(f"Uno causal head weights miss {sorted(missing)} in {adapter_dir}")
    w1 = state["markov_w1.weight"]
    if "rank" in config and int(config["rank"]) != w1.shape[-1]:
        raise ValueError(f"Uno causal head rank: config says {config['rank']}, weights have {w1.shape[-1]}")
    count = resolve_candidates(
        config.get("num_candidates"),
        candidates_from_env() if num_candidates is None else num_candidates,
        vocab_size,
        config_path,
    )
    return UnoCausalHead(
        w1.to(device=device, dtype=dtype).contiguous(),
        state["markov_w2.weight"].to(device=device, dtype=dtype).contiguous(),
        count,
    )
