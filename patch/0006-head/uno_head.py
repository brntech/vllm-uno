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
``markov_w1`` and ``markov_w2``, both ``[vocab, rank]``, optionally prefixed ``rectifier.``). Either file without the
other is an incomplete export and is refused in ``auto`` and ``on``; an adapter with neither is headless in ``auto`` and
``off`` keeps the v0.4.4 path.

``UNO_HEAD``: ``auto`` (default) uses the head when the adapter ships one, ``on`` requires one, ``off`` never uses it.
``auto``/``on``/``off`` also accept ``1``/``true``/``yes`` and ``0``/``false``/``no``; anything else is refused.
``UNO_HEAD_CANDIDATES``: candidates per noise row; unset serves the count the export records, else 256 (IFM's value).
The config, the environment and the candidate count are validated before any tensor is read.

The adapter directory is untrusted input. The config file is opened first, must be a regular file, and is read through
that descriptor at most 64 KiB + 1 byte, refused before decoding if longer. The safetensors header (names, shapes,
dtypes) is checked before any tensor is loaded: rank is at most 4096, each table at most 256 MiB and both at most 512 MiB
(measured K2 at BF16 is about 122 MiB per table), weights must stay finite and within 10,000 through conversion, and
rectified scores fall back to their base candidate values if a bias would ever make them non-finite.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Callable

import torch

CONFIG_FILE = "rectifier_config.json"
WEIGHTS_FILE = "rectifier_model.safetensors"
DEFAULT_CANDIDATES = 256  # the count the measured 0.4.5 image served for an export that records none
MAX_CONFIG_BYTES = 64 * 1024
# Bounds: the measured export is rank 256 and about 122 MiB per BF16 table on a 250,624-token vocabulary. Rank 4096
# and 256 MiB per table leave room for larger vocabularies and F32 exports while keeping a hostile header from asking
# the process for an unbounded allocation; two tables together may take 512 MiB.
MAX_RANK = 4096
MAX_TENSOR_BYTES = 256 * 1024 * 1024
MAX_TOTAL_TENSOR_BYTES = 512 * 1024 * 1024
MAX_ABS_WEIGHT = 10_000.0
MAX_BIAS_BOUND = 128.0  # largest |W1[p] . W2[c]| the tables can produce; IFM's K2 export: 48.2. Keeps head-on rows in the
# magnitude class of ordinary model logits, where vLLM's fp32 verifier rounding is ~4e-4 of mass at T=0.01, ~3e-6 at T=1
_FLOAT_DTYPES = frozenset({"F16", "BF16", "F32", "F64"})
_DTYPE_BYTES = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}
_ON = frozenset({"1", "on", "true", "yes"})
_OFF = frozenset({"0", "off", "false", "no"})
_NAMES = {"markov_w1.weight": None, "markov_w2.weight": None}
_MISSING = object()


def normalize_mode(value: object) -> str:
    """``auto``, ``1`` (require a head) or ``0`` (off), from a raw ``UNO_HEAD`` spelling."""
    raw = str(value).strip().lower()
    if not raw or raw == "auto":
        return "auto"
    if raw in _ON:
        return "1"
    if raw in _OFF:
        return "0"
    raise ValueError(f"UNO_HEAD must be auto, on or off (or 1/0); got {raw!r}")


def head_mode_from_env() -> str:
    """The ``UNO_HEAD`` mode: ``auto``, ``1`` (require a head) or ``0`` (off)."""
    return normalize_mode(os.environ.get("UNO_HEAD", ""))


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
    if explicit is not None and (type(explicit) is not int or not 1 <= explicit <= vocab_size):
        raise ValueError(f"Uno causal head candidates {explicit!r} must be in [1, {vocab_size}]")
    if recorded is not None and explicit is not None and explicit != recorded:
        raise ValueError(f"UNO_HEAD_CANDIDATES={explicit} conflicts with num_candidates={recorded} recorded in {where}")
    if recorded is not None:
        return recorded
    return explicit if explicit is not None else min(DEFAULT_CANDIDATES, vocab_size)


def _rectified_scores(base: torch.Tensor, bias: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The values written into a noise row, in the row's own dtype: the fp32 base value plus the bias, cast to
    ``dtype`` exactly as the measured build cast it. Tensor operations only (no host read, so CUDA graphs capture it).

    The load-time bias bound keeps a real export's sums far inside every dtype's range, so for those this is the
    measured cast. The guards only touch values that cast could not represent: a non-finite fp32 sum falls back to the
    candidate's base value, a sum beyond ``dtype``'s finite range is clamped to it, and a candidate whose base is not
    finite (masked out of a reduced vocabulary) stays ``-inf``.
    """
    base = base.float()
    masked = ~torch.isfinite(base)
    scores = base + bias.float()
    scores = torch.where(torch.isfinite(scores), scores, base)
    limit = torch.finfo(dtype).max
    scores = scores.clamp(-limit, limit).to(dtype)
    return torch.where(masked, torch.full_like(scores, float("-inf")), scores)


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
                score = _rectified_scores(values[:, j - 1], self.bias(prev, ids[:, j - 1]), torch.float32)  # greedy ranks in fp32, as measured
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
                rectified = _rectified_scores(values[:, j - 1], self.bias(out[:, j - 1], ids[:, j - 1]), row.dtype)
                row.fill_(float("-inf"))
                row.scatter_(1, ids[:, j - 1], rectified)
            out[:, j] = sample_row(j, row)
        return out.view(-1)


def resolve_adapter_dir(adapter_path: str) -> str | None:
    """The directory the head is read from: the local LoRA directory itself, or the cached snapshot of a Hub id.

    The head belongs to the LoRA the engine loads, so only that directory is searched: never its parent or an
    ``adapter/`` child, where an unrelated export's files could be picked up (or refuse a headless adapter).
    """
    if os.path.isdir(adapter_path):
        return adapter_path
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(adapter_path, allow_patterns=[CONFIG_FILE, WEIGHTS_FILE])
    except Exception:  # noqa: BLE001 - an unreachable id simply has no head
        return None


def _read_config_bytes(path: str) -> bytes:
    """Read at most MAX_CONFIG_BYTES + 1 bytes from an already-opened regular file descriptor."""
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"Uno causal head config {path} is not readable: {exc}") from exc
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError(f"Uno causal head config {path} must be a regular file; got mode {opened.st_mode:#o}")
        chunks = []
        remaining = MAX_CONFIG_BYTES + 1
        while remaining:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)
    if len(data) > MAX_CONFIG_BYTES:
        raise ValueError(f"Uno causal head config {path} exceeds the {MAX_CONFIG_BYTES}-byte limit")
    return data


def _read_config(path: str) -> dict:
    """The head config, refused unless it is a bounded, valid JSON object read through the opened descriptor."""
    data = _read_config_bytes(path)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Uno causal head config {path} is not UTF-8: {exc}") from exc
    try:
        config = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Uno causal head config {path} is not valid JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Uno causal head config {path} must be a JSON object; got {type(config).__name__}")
    return config


def _field_type(config: dict, key: str, path: str):
    """An optional integer field: omitted is _MISSING, an explicit null or any non-int is invalid."""
    if key not in config:
        return _MISSING
    value = config[key]
    if value is None:
        raise ValueError(f"Uno causal head config {path} has {key}=null; omit the field or give an integer")
    if type(value) is not int:
        raise ValueError(f"Uno causal head config {path} has {key}={value!r}; expected an integer")
    return value


def _load_tables(path: str, vocab_size: int, config: dict):
    """The two [vocab, rank] tables, after the safetensors header and the bounds are checked; raises before any tensor
    is read."""
    from safetensors import SafetensorError, safe_open

    try:
        fh = safe_open(path, framework="pt", device="cpu")
    except (OSError, ValueError, SafetensorError) as exc:
        raise ValueError(f"Uno causal head weights {path} are not a readable safetensors file: {exc}") from exc
    with fh:
        keys = list(fh.keys())
        plain = [name.removeprefix("rectifier.") for name in keys]
        missing = sorted(set(_NAMES) - set(plain))
        if missing:
            raise ValueError(f"Uno causal head weights miss {missing} in {path}")
        if len(set(plain)) != len(plain):
            raise ValueError(f"Uno causal head weights carry a table twice (with and without the rectifier. prefix)")
        source = {name.removeprefix("rectifier."): name for name in keys}
        shapes, dtypes, sizes = {}, {}, {}
        for name in _NAMES:
            view = fh.get_slice(source[name])
            shapes[name] = tuple(view.get_shape())
            dtypes[name] = view.get_dtype()
            if len(shapes[name]) != 2 or shapes[name][0] != vocab_size:
                raise ValueError(
                    f"Uno causal head {name} must be [vocab={vocab_size}, rank]; got {shapes[name]} in {path}"
                )
            if dtypes[name] not in _FLOAT_DTYPES:
                raise ValueError(f"Uno causal head {name} must be a floating-point table; got {dtypes[name]} in {path}")
            rank = int(shapes[name][1])
            if not 1 <= rank <= MAX_RANK:
                raise ValueError(
                    f"Uno causal head rank must be in [1, {MAX_RANK}]; got {rank} in {path} "
                    f"(measured K2 exports use 256)"
                )
            sizes[name] = int(shapes[name][0]) * rank * _DTYPE_BYTES[dtypes[name]]
            if sizes[name] > MAX_TENSOR_BYTES:
                raise ValueError(
                    f"Uno causal head {name} is {sizes[name]} bytes; the per-table limit is {MAX_TENSOR_BYTES} in {path}"
                )
        if shapes["markov_w1.weight"] != shapes["markov_w2.weight"]:
            raise ValueError(f"Uno causal head tables differ in shape: {shapes} in {path}")
        if sum(sizes.values()) > MAX_TOTAL_TENSOR_BYTES:
            raise ValueError(
                f"Uno causal head tables total {sum(sizes.values())} bytes; the limit is "
                f"{MAX_TOTAL_TENSOR_BYTES} in {path}"
            )
        rank = shapes["markov_w1.weight"][1]
        configured = _field_type(config, "rank", path)
        if configured is not _MISSING and configured != rank:
            raise ValueError(f"Uno causal head rank: config says {configured!r}, weights have {rank}")
        w1 = fh.get_tensor(source["markov_w1.weight"])
        w2 = fh.get_tensor(source["markov_w2.weight"])
    return w1, w2


def _converted(w: torch.Tensor, name: str, dtype: torch.dtype, device: torch.device, path: str) -> torch.Tensor:
    """Convert one table, then refuse non-finite values or weights that could make a bias row invalid."""
    out = w.to(device=device, dtype=dtype).contiguous()
    if not bool(torch.isfinite(out).all()):
        raise ValueError(f"Uno causal head {name} has non-finite weights after conversion in {path}")
    if out.numel() and float(out.abs().max().item()) > MAX_ABS_WEIGHT:
        raise ValueError(
            f"Uno causal head {name} has weights above {MAX_ABS_WEIGHT:g} after conversion in {path}"
        )
    return out


def load_causal_head(
    adapter_path: str,
    vocab_size: int,
    dtype: torch.dtype,
    device: torch.device,
    mode: str | None = None,
    num_candidates: int | None = None,
) -> UnoCausalHead | None:
    """Load the head that ships next to the Uno LoRA, per ``UNO_HEAD``. None when it is off or absent in auto mode."""
    mode = head_mode_from_env() if mode is None else normalize_mode(mode)
    if mode == "0":
        return None
    adapter_dir = resolve_adapter_dir(adapter_path)
    config_path = os.path.join(adapter_dir, CONFIG_FILE) if adapter_dir else None
    weights_path = os.path.join(adapter_dir, WEIGHTS_FILE) if adapter_dir else None
    config_present = bool(config_path and os.path.lexists(config_path))
    weights_present = bool(weights_path and os.path.lexists(weights_path))
    if not config_present and not weights_present:
        if mode == "1":
            raise ValueError(f"UNO_HEAD=1 but the Uno adapter {adapter_path} has no {CONFIG_FILE}")
        return None
    if config_present != weights_present:
        missing = WEIGHTS_FILE if config_present else CONFIG_FILE
        raise ValueError(f"Uno causal head export {adapter_dir} is incomplete: it is missing {missing}")
    config = _read_config(config_path)
    if config.get("type") != "vanilla":
        raise ValueError(f"Only the vanilla Uno causal head is supported; got {config.get('type')!r} in {config_path}")
    declared = _field_type(config, "vocab_size", config_path)
    if declared is not _MISSING and declared != vocab_size:
        raise ValueError(f"Uno causal head vocabulary ({declared!r}) does not match the model's ({vocab_size})")
    if declared is _MISSING:
        raise ValueError(f"Uno causal head config {config_path} must declare vocab_size")
    recorded = _field_type(config, "num_candidates", config_path)
    recorded = None if recorded is _MISSING else recorded
    explicit = candidates_from_env() if num_candidates is None else num_candidates
    count = resolve_candidates(recorded, explicit, vocab_size, config_path)
    w1, w2 = _load_tables(weights_path, vocab_size, config)
    t1 = _converted(w1, "markov_w1.weight", dtype, device, config_path)
    t2 = _converted(w2, "markov_w2.weight", dtype, device, config_path)
    # The largest bias any (previous, candidate) pair can get: sum over rank of the column maxima. A head whose bias can
    # exceed MAX_BIAS_BOUND would push draft rows toward the dtype's limits; it is refused before serving.
    bound = float((t1.float().abs().amax(dim=0) * t2.float().abs().amax(dim=0)).sum().item())
    if not bound <= MAX_BIAS_BOUND:
        raise ValueError(
            f"Uno causal head in {config_path} can produce a bias of up to {bound:g}; the limit is {MAX_BIAS_BOUND:g}"
        )
    return UnoCausalHead(t1, t2, count)
