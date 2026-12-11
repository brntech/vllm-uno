"""The measured serving path is unchanged for an export that records no candidate count.

The measured image (vllm-uno:0.4.4-head) was built from the head at 6b05f93. That module is vendored here as
``measured_uno_head_6b05f93.py`` with its git blob sha recorded below; the release module is compared against that
independent reference, not against another copy of itself. 9638519 changed only the count source: the export's recorded
num_candidates wins, an explicit UNO_HEAD_CANDIDATES must agree, and an unrecorded export keeps the default (256).

These tests build one export with no recorded count, load it through both loaders, and check that both select the same
drafts: the greedy chain token for token, and the sampled chain with the same generator, including the cached proposal
rows. A control zeroes the release module's bias and requires the comparison to fail; a second control uses a strong,
known bias where the biased chain must differ from the zero-bias chain.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import conftest  # noqa: F401
from vllm.v1.worker.gpu.spec_decode import uno_head as H

MEASURED_CANDIDATES = 256  # 6b05f93's DEFAULT_CANDIDATES, and the measured image's preflight line
MEASURED_MODULE = Path(__file__).resolve().parent / "measured_uno_head_6b05f93.py"
MEASURED_BLOB_SHA1 = "a43d5b43ebf90e4edfeecb1d1a29a0bf4ad16395"


def _load_measured():
    spec = importlib.util.spec_from_file_location("measured_uno_head_6b05f93", MEASURED_MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = _load_measured()


def export(directory, vocab=300, rank=8, num_candidates=None, seed=7, strong=False):
    if strong:
        w1 = torch.zeros(vocab, rank)
        w2 = torch.zeros(vocab, rank)
        w1[5, 0] = 10.0
        w2[9, 0] = 10.0
    else:
        g = torch.Generator().manual_seed(seed)
        w1 = torch.randn(vocab, rank, generator=g)
        w2 = torch.randn(vocab, rank, generator=g)
    save_file({"rectifier.markov_w1.weight": w1, "rectifier.markov_w2.weight": w2},
              str(directory / H.WEIGHTS_FILE))
    config = {"type": "vanilla", "rank": rank, "vocab_size": vocab}
    if num_candidates is not None:
        config["num_candidates"] = num_candidates
    (directory / H.CONFIG_FILE).write_text(json.dumps(config))
    return w1, w2


def load_release(directory, vocab=300):
    return H.load_causal_head(str(directory), vocab, torch.float32, torch.device("cpu"), mode="auto")


def load_measured(directory, vocab=300):
    return M.load_causal_head(str(directory), vocab, torch.float32, torch.device("cpu"), mode="auto")


def test_the_reference_is_the_recorded_6b05f93_blob():
    data = MEASURED_MODULE.read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == MEASURED_BLOB_SHA1
    assert M.DEFAULT_CANDIDATES == MEASURED_CANDIDATES
    assert not hasattr(M, "resolve_candidates")


def test_default_is_the_measured_256():
    assert H.DEFAULT_CANDIDATES == MEASURED_CANDIDATES
    assert H.resolve_candidates(None, None, 300, "unrecorded") == MEASURED_CANDIDATES
    assert H.resolve_candidates(None, None, 10, "tiny vocabulary") == 10


def test_unrecorded_export_serves_the_measured_head(tmp_path):
    export(tmp_path)
    release = load_release(tmp_path)
    measured = load_measured(tmp_path)  # 6b05f93's loader: constant 256 candidates
    assert release.num_candidates == measured.num_candidates == MEASURED_CANDIDATES
    assert torch.equal(release.w1, measured.w1) and torch.equal(release.w2, measured.w2)


def test_unrecorded_export_selects_identical_drafts(tmp_path):
    export(tmp_path)
    release = load_release(tmp_path)
    measured = load_measured(tmp_path)
    for k, n in ((2, 4), (5, 3), (8, 2)):
        logits = torch.randn(n * k, 300, generator=torch.Generator().manual_seed(100 + k))
        assert torch.equal(release.greedy(logits.clone(), k), measured.greedy(logits.clone(), k)), f"greedy k={k}"

        def sample_pair():
            g_release = torch.Generator().manual_seed(500 + k)
            g_measured = torch.Generator().manual_seed(500 + k)
            lr = logits.clone()
            lm = logits.clone()

            def row(generator):
                def take(j, row_logits):
                    return torch.multinomial(torch.softmax(row_logits.float(), -1), 1, generator=generator).squeeze(1)
                return take

            out_r = release.sample(lr, k, row(g_release))
            out_m = measured.sample(lm, k, row(g_measured))
            return out_r, out_m, lr, lm

        out_r, out_m, lr, lm = sample_pair()
        assert torch.equal(out_r, out_m), f"sampled chain k={k}"
        assert torch.equal(lr, lm), f"cached proposal rows k={k}"  # representable rows: the measured values exactly


def test_a_recorded_count_is_served_and_changes_the_chain(tmp_path):
    export(tmp_path, num_candidates=17)
    head = load_release(tmp_path)
    assert head.num_candidates == 17  # 9638519 serves the export's count, 6b05f93 would have served 256
    assert H.resolve_candidates(None, None, 300, "measured") == 256


def test_a_recorded_count_must_agree_with_the_explicit_one(tmp_path, monkeypatch):
    export(tmp_path, num_candidates=64)
    monkeypatch.setenv("UNO_HEAD_CANDIDATES", "64")
    assert load_release(tmp_path).num_candidates == 64
    monkeypatch.setenv("UNO_HEAD_CANDIDATES", "256")
    with pytest.raises(ValueError, match="conflicts"):
        load_release(tmp_path)


def test_an_unrecorded_export_still_refuses_an_explicit_count_over_the_vocabulary(tmp_path, monkeypatch):
    export(tmp_path)
    monkeypatch.setenv("UNO_HEAD_CANDIDATES", "301")
    with pytest.raises(ValueError, match="must be in"):
        load_release(tmp_path)


def test_zeroing_the_release_bias_fails_the_comparison(tmp_path):
    """The control the gate ran by hand: a zero-bias release must not match the measured module."""
    export(tmp_path, strong=True)
    release = load_release(tmp_path)
    measured = load_measured(tmp_path)
    logits = torch.full((2, 300), -20.0)
    logits[0, 5] = 3.0  # row 0 drafts 5
    logits[1, 2] = 2.0  # row 1 alone drafts 2
    logits[1, 9] = 1.0  # but the measured bias from 5 makes 9 win
    assert measured.greedy(logits.clone(), 2).tolist() == [5, 9]
    assert torch.equal(release.greedy(logits.clone(), 2), measured.greedy(logits.clone(), 2))
    release.w1.zero_()  # ONE mutation, in memory: the release head's bias is gone
    assert release.greedy(logits.clone(), 2).tolist() == [5, 2]
    assert not torch.equal(release.greedy(logits.clone(), 2), measured.greedy(logits.clone(), 2))
