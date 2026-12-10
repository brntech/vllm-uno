# SPDX-License-Identifier: Apache-2.0
"""Uno causal head: the draft chain against a brute-force reference, and the loader's refusals.

Runs on CPU with torch alone: python3 tests/test_uno_head.py (or inside the image, where the module is installed).
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
try:
    from vllm.v1.worker.gpu.spec_decode import uno_head as H
except ImportError:
    spec = importlib.util.spec_from_file_location("uno_head", ROOT / "patch" / "0006-head" / "uno_head.py")
    H = importlib.util.module_from_spec(spec)
    sys.modules["uno_head"] = H
    spec.loader.exec_module(H)


def make_head(vocab=64, rank=8, cand=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return H.UnoCausalHead(torch.randn(vocab, rank, generator=g), torch.randn(vocab, rank, generator=g), cand)


def reference_greedy(head, logits, k):
    """Row 0: argmax. Row j: argmax over row j's top-K base candidates of base + W1[prev] . W2[c]."""
    n = logits.shape[0] // k
    view = logits.view(n, k, -1)
    out = torch.empty(n, k, dtype=torch.int64)
    for i in range(n):
        out[i, 0] = int(view[i, 0].argmax())
        for j in range(1, k):
            vals, ids = view[i, j].topk(head.num_candidates)
            prev = int(out[i, j - 1])
            score = [float(v) + float(head.w1[prev] @ head.w2[c]) for v, c in zip(vals, ids)]
            out[i, j] = int(ids[max(range(len(score)), key=score.__getitem__)])
    return out.view(-1)


class HeadMathTests(unittest.TestCase):
    def test_bias_is_w1_prev_dot_w2_candidate(self):
        head = make_head()
        prev = torch.tensor([3, 60])
        cand = torch.tensor([[1, 2, 3], [0, 63, 7]])
        expected = torch.stack([head.w1[p] @ head.w2[c].T for p, c in zip(prev, cand)])
        torch.testing.assert_close(head.bias(prev, cand), expected)

    def test_out_of_vocab_previous_token_is_clamped(self):
        head = make_head(vocab=64)
        out = head.bias(torch.tensor([64 + 1000, -5]), torch.tensor([[1, 2], [3, 4]]))
        torch.testing.assert_close(out[0], head.bias(torch.tensor([63]), torch.tensor([[1, 2]]))[0])
        torch.testing.assert_close(out[1], head.bias(torch.tensor([0]), torch.tensor([[3, 4]]))[0])

    def test_greedy_chain_matches_reference(self):
        for k in (1, 2, 5, 8):
            head = make_head(cand=6, seed=k)
            logits = torch.randn(3 * k, 64, generator=torch.Generator().manual_seed(100 + k))
            got = head.greedy(logits.clone(), k)
            self.assertTrue(torch.equal(got, reference_greedy(head, logits, k)), f"k={k}")

    def test_greedy_row0_is_plain_argmax(self):
        head = make_head()
        logits = torch.randn(4 * 3, 64)
        got = head.greedy(logits.clone(), 3).view(4, 3)
        self.assertTrue(torch.equal(got[:, 0], logits.view(4, 3, 64)[:, 0].argmax(-1)))

    def test_head_changes_the_chain(self):
        # A head that strongly links token 5 -> 9 must pull a noise row to 9 after a 5.
        head = H.UnoCausalHead(torch.zeros(16, 2), torch.zeros(16, 2), 4)
        head.w1[5] = torch.tensor([10.0, 0.0])
        head.w2[9] = torch.tensor([10.0, 0.0])
        logits = torch.full((2, 16), -5.0)
        logits[0, 5] = 3.0  # row 0 drafts 5
        logits[1, 2] = 2.0  # row 1 alone would draft 2 ...
        logits[1, 9] = 1.0  # ... but 9 is a candidate and follows 5
        self.assertEqual(head.greedy(logits.clone(), 2).tolist(), [5, 9])
        self.assertEqual(make_head(vocab=16, rank=2, cand=4).greedy(torch.zeros(1, 16), 1).tolist(), [0])


class HeadSampleTests(unittest.TestCase):
    def run_sample(self, k, n=3, vocab=64, cand=6, seed=0):
        head = make_head(vocab=vocab, cand=cand, seed=seed)
        g = torch.Generator().manual_seed(seed + 7)
        logits = torch.randn(n * k, vocab, generator=g)
        original = logits.clone()
        seen = {}

        def sample_row(j, row):
            seen[j] = row.clone()  # what the sampler draws from is what it caches as q
            return torch.multinomial(torch.softmax(row.float(), -1), 1, generator=g).squeeze(1)

        out = head.sample(logits, k, sample_row).view(n, k)
        return head, original.view(n, k, vocab), seen, out

    def test_rows_are_sampled_left_to_right_once_each(self):
        _, _, seen, _ = self.run_sample(k=5)
        self.assertEqual(sorted(seen), [0, 1, 2, 3, 4])

    def test_row0_is_untouched(self):
        _, original, seen, _ = self.run_sample(k=4)
        self.assertTrue(torch.equal(seen[0], original[:, 0]))

    def test_noise_rows_are_truncated_and_biased_on_the_previous_draft(self):
        head, original, seen, out = self.run_sample(k=6)
        for j in range(1, 6):
            vals, ids = original[:, j].topk(head.num_candidates)
            expected = torch.full_like(original[:, j], float("-inf"))
            expected.scatter_(1, ids, vals + head.bias(out[:, j - 1], ids))
            torch.testing.assert_close(seen[j], expected)
            finite = torch.isfinite(seen[j])
            self.assertTrue(torch.equal(finite.sum(-1), torch.full((3,), head.num_candidates)))
            # Every sampled noise-row token is one of its row's candidates (q > 0 on it).
            self.assertTrue(bool(finite.gather(1, out[:, j : j + 1]).all()))

    def test_candidates_come_from_the_base_logits_not_the_rewritten_rows(self):
        head, original, seen, _ = self.run_sample(k=3, cand=1)
        for j in (1, 2):
            self.assertTrue(torch.equal(torch.isfinite(seen[j]).float().argmax(-1), original[:, j].argmax(-1)))

    def test_k1_samples_one_row(self):
        _, original, seen, _ = self.run_sample(k=1)
        self.assertEqual(list(seen), [0])
        self.assertTrue(torch.equal(seen[0], original[:, 0]))

    def test_vocab_mismatch_is_refused(self):
        with self.assertRaises(RuntimeError):
            make_head(vocab=64).greedy(torch.zeros(2, 65), 2)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.env = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(self.env)))

    def write(self, vocab=32, rank=4, config_vocab=None, kind="vanilla", prefix="rectifier.", names=None, **extra):
        from safetensors.torch import save_file

        tensors = {f"{prefix}markov_w1.weight": torch.randn(vocab, rank), f"{prefix}markov_w2.weight": torch.randn(vocab, rank)}
        if names is not None:
            tensors = {n: torch.randn(vocab, rank) for n in names}
        save_file(tensors, os.path.join(self.dir, H.WEIGHTS_FILE))
        config = {"type": kind, "rank": rank, "vocab_size": vocab if config_vocab is None else config_vocab, **extra}
        with open(os.path.join(self.dir, H.CONFIG_FILE), "w", encoding="utf-8") as fh:
            json.dump(config, fh)

    def load(self, vocab=32, mode=None):
        return H.load_causal_head(self.dir, vocab, torch.bfloat16, torch.device("cpu"), mode=mode)

    def test_auto_loads_a_shipped_head(self):
        self.write()
        head = self.load()
        self.assertEqual((head.vocab_size, head.rank, head.num_candidates), (32, 4, 32))
        self.assertEqual(head.w1.dtype, torch.bfloat16)

    def test_unprefixed_names_load(self):
        self.write(prefix="")
        self.assertIsNotNone(self.load())

    def test_off_and_absent(self):
        self.write()
        self.assertIsNone(self.load(mode="0"))
        os.remove(os.path.join(self.dir, H.CONFIG_FILE))
        self.assertIsNone(self.load(mode="auto"))
        with self.assertRaises(ValueError):
            self.load(mode="1")

    def test_refusals(self):
        for kwargs in ({"config_vocab": 31}, {"kind": "gated"}, {"names": ["markov_w1.weight"]}):
            self.write(**kwargs)
            with self.assertRaises(ValueError, msg=str(kwargs)):
                self.load()

    def test_env(self):
        os.environ["UNO_HEAD"] = "yes"
        with self.assertRaises(ValueError):
            H.head_mode_from_env()
        os.environ.pop("UNO_HEAD_CANDIDATES", None)
        self.assertIsNone(H.candidates_from_env())
        os.environ["UNO_HEAD_CANDIDATES"] = "0"
        with self.assertRaises(ValueError):
            H.candidates_from_env()
        os.environ["UNO_HEAD_CANDIDATES"] = "64"
        self.assertEqual(H.candidates_from_env(), 64)

    def test_recorded_count_is_served_and_never_overridden(self):
        os.environ.pop("UNO_HEAD_CANDIDATES", None)
        self.write(num_candidates=17)
        self.assertEqual(self.load().num_candidates, 17)
        os.environ["UNO_HEAD_CANDIDATES"] = "17"
        self.assertEqual(self.load().num_candidates, 17)
        os.environ["UNO_HEAD_CANDIDATES"] = "16"  # within the vocabulary: only the conflict check can refuse it
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.load()
        os.environ.pop("UNO_HEAD_CANDIDATES")
        for bad in (33, 0, "17", 17.0, True):
            self.write(num_candidates=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.load()

    def test_explicit_count_over_the_vocabulary_is_refused(self):
        self.write()
        os.environ["UNO_HEAD_CANDIDATES"] = "33"
        with self.assertRaises(ValueError):
            self.load()
        os.environ["UNO_HEAD_CANDIDATES"] = "32"
        self.assertEqual(self.load().num_candidates, 32)


if __name__ == "__main__":
    unittest.main()
