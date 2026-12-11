# SPDX-License-Identifier: Apache-2.0
"""Uno causal head: the draft chain against a brute-force reference, the loader's refusals, and the untrusted export.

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
            expected.scatter_(1, ids, vals + head.bias(out[:, j - 1], ids))  # representable: no shift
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

    def write(self, vocab=32, rank=4, config_vocab=None, kind="vanilla", prefix="rectifier.", names=None,
              dtypes=None, config_text=None, **extra):
        from safetensors.torch import save_file

        tensors = {f"{prefix}markov_w1.weight": torch.randn(vocab, rank),
                   f"{prefix}markov_w2.weight": torch.randn(vocab, rank)}
        if names is not None:
            tensors = {n: torch.randn(vocab, rank) for n in names}
        if dtypes is not None:
            tensors = {n: t.to(dtypes) for n, t in tensors.items()}
        save_file(tensors, os.path.join(self.dir, H.WEIGHTS_FILE))
        if config_text is not None:
            with open(os.path.join(self.dir, H.CONFIG_FILE), "w", encoding="utf-8") as fh:
                fh.write(config_text)
        else:
            config = {"type": kind, "rank": rank, "vocab_size": vocab if config_vocab is None else config_vocab,
                      **extra}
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
        for mode in ("0", "off", "false", "no"):
            self.assertIsNone(self.load(mode=mode))
        os.remove(os.path.join(self.dir, H.CONFIG_FILE))
        os.remove(os.path.join(self.dir, H.WEIGHTS_FILE))
        self.assertIsNone(self.load(mode="auto"))
        with self.assertRaises(ValueError):
            self.load(mode="1")

    def test_either_rectifier_file_alone_is_an_incomplete_export(self):
        # A config without weights and weights without a config are both incomplete in auto and on; off still returns.
        self.write()
        os.remove(os.path.join(self.dir, H.WEIGHTS_FILE))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.load(mode="auto")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.load(mode="1")
        self.assertIsNone(self.load(mode="off"))
        self.write()
        os.remove(os.path.join(self.dir, H.CONFIG_FILE))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.load(mode="auto")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.load(mode="1")
        self.assertIsNone(self.load(mode="0"))

    def test_on_requires_a_head_but_auto_loads_one(self):
        self.write()
        for mode in ("1", "on", "true", "yes"):
            self.assertIsNotNone(self.load(mode=mode))

    def test_refusals(self):
        for kwargs in ({"config_vocab": 31}, {"kind": "gated"}, {"names": ["markov_w1.weight"]}):
            self.write(**kwargs)
            with self.assertRaises(ValueError, msg=str(kwargs)):
                self.load()

    def test_env(self):
        for off in ("0", "off", "false", "no", " OFF "):
            os.environ["UNO_HEAD"] = off
            self.assertEqual(H.head_mode_from_env(), "0")  # off spellings disable the head
        for on in ("1", "on", "true", "yes"):
            os.environ["UNO_HEAD"] = on
            self.assertEqual(H.head_mode_from_env(), "1")
        for auto in ("", " auto "):
            os.environ["UNO_HEAD"] = auto
            self.assertEqual(H.head_mode_from_env(), "auto")
        os.environ["UNO_HEAD"] = "maybe"
        with self.assertRaises(ValueError):
            H.head_mode_from_env()
        os.environ.pop("UNO_HEAD", None)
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


class UntrustedExportTests(unittest.TestCase):
    """The adapter directory is untrusted: the config is bounded before parsing, the header is checked before loading."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.env = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(self.env)))
        os.environ.pop("UNO_HEAD_CANDIDATES", None)

    def config(self, **over):
        payload = {"type": "vanilla", "rank": 4, "vocab_size": 32, **over}
        with open(os.path.join(self.dir, H.CONFIG_FILE), "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    def weights(self, name="rectifier.", vocab=32, rank=4, dtype=torch.float32):
        from safetensors.torch import save_file

        save_file({f"{name}markov_w1.weight": torch.zeros(vocab, rank, dtype=dtype),
                   f"{name}markov_w2.weight": torch.zeros(vocab, rank, dtype=dtype)},
                  os.path.join(self.dir, H.WEIGHTS_FILE))

    def load(self):
        return H.load_causal_head(self.dir, 32, torch.float32, torch.device("cpu"), mode="auto")

    def test_config_over_the_size_cap_is_refused_before_parsing(self):
        with open(os.path.join(self.dir, H.CONFIG_FILE), "w", encoding="utf-8") as fh:
            fh.write("{" + " " * (H.MAX_CONFIG_BYTES + 1) + "}")
        self.weights()
        with self.assertRaisesRegex(ValueError, "limit"):
            self.load()

    def test_config_must_be_a_json_object(self):
        for text in ("[1, 2, 3]", "not json", '"vanilla"'):
            with open(os.path.join(self.dir, H.CONFIG_FILE), "w", encoding="utf-8") as fh:
                fh.write(text)
            self.weights()
            with self.assertRaises(ValueError, msg=text):
                self.load()

    def test_declared_vocab_must_be_an_integer(self):
        for bad in ("32", 32.0, True, None):
            self.config(vocab_size=bad)
            self.weights()
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.load()

    def test_bad_rank_is_refused(self):
        for bad in ("4", 4.0, 5):
            self.config(rank=bad)
            self.weights()
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.load()

    def test_header_is_checked_before_any_tensor_loads(self):
        from unittest.mock import patch

        from safetensors import safe_open as real_safe_open

        class HeaderOnly:
            """safe_open that refuses any tensor read: a header refusal must not need one."""

            def __init__(self, *a, **k):
                self._f = real_safe_open(*a, **k)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return self._f.__exit__(*a)

            def keys(self):
                return self._f.keys()

            def get_slice(self, name):
                return self._f.get_slice(name)

            def get_tensor(self, name):
                raise AssertionError(f"a tensor was loaded ({name}) before the header was accepted")

        self.config()
        self.weights(vocab=31)  # header says [31, 4]; the model's vocab is 32
        with patch("safetensors.safe_open", HeaderOnly):
            with self.assertRaisesRegex(ValueError, "must be"):
                self.load()

    def test_non_float_table_is_refused(self):
        self.config()
        self.weights(dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "floating-point"):
            self.load()

    def test_duplicate_table_is_refused(self):
        from safetensors.torch import save_file

        self.config()
        save_file({"markov_w1.weight": torch.zeros(32, 4), "markov_w2.weight": torch.zeros(32, 4),
                   "rectifier.markov_w1.weight": torch.zeros(32, 4)},
                  os.path.join(self.dir, H.WEIGHTS_FILE))
        with self.assertRaisesRegex(ValueError, "twice"):
            self.load()

    def test_malformed_safetensors_is_refused(self):
        self.config()
        with open(os.path.join(self.dir, H.WEIGHTS_FILE), "wb") as fh:
            fh.write(b"not a safetensors file")
        with self.assertRaisesRegex(ValueError, "safetensors"):
            self.load()

    def test_config_must_be_a_regular_file_on_the_opened_descriptor(self):
        self.config()
        self.weights()
        path = os.path.join(self.dir, H.CONFIG_FILE)
        os.remove(path)
        os.mkdir(path)
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.load()

    def test_over_cap_is_refused_before_decoding(self):
        with open(os.path.join(self.dir, H.CONFIG_FILE), "wb") as fh:
            fh.write(b"\xff" * (H.MAX_CONFIG_BYTES + 1))
        self.weights()
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.load()

    def test_explicit_null_fields_are_invalid_not_omitted(self):
        for field in ("num_candidates", "rank", "vocab_size"):
            self.config(**{field: None})
            self.weights()
            with self.assertRaisesRegex(ValueError, "null", msg=field):
                self.load()
        # Omitted num_candidates is still the measured default.
        self.config()
        self.weights()
        self.assertIsNotNone(self.load())

    def test_candidate_validation_precedes_tensor_load(self):
        # The count is bad while a weights file exists: opening the safetensors file must not happen first.
        from unittest.mock import patch

        def refuse_open(*a, **k):
            raise AssertionError("safetensors was opened before the candidate count was validated")

        self.config(num_candidates=999)
        self.weights()
        with patch("safetensors.safe_open", refuse_open):
            with self.assertRaisesRegex(ValueError, "num_candidates"):
                self.load()
        self.config(num_candidates=17)
        os.environ["UNO_HEAD_CANDIDATES"] = "16"
        with patch("safetensors.safe_open", refuse_open):
            with self.assertRaisesRegex(ValueError, "conflicts"):
                self.load()

    def test_rank_bound_is_refused_from_the_header(self):
        self.config(rank=H.MAX_RANK + 1)
        self.weights(rank=H.MAX_RANK + 1)
        with self.assertRaisesRegex(ValueError, "rank must be"):
            self.load()

    def test_tensor_byte_bound_is_refused_from_the_header(self):
        from unittest.mock import patch

        vocab = 1 << 20

        class FakeView:
            def __init__(self, shape):
                self._shape = shape

            def get_shape(self):
                return self._shape

            def get_dtype(self):
                return "F64"

        class FakeOpen:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return None

            def keys(self):
                return ["rectifier.markov_w1.weight", "rectifier.markov_w2.weight"]

            def get_slice(self, name):
                return FakeView((vocab, H.MAX_RANK))

            def get_tensor(self, name):
                raise AssertionError("a tensor was loaded before the byte bound was checked")

        self.config(vocab_size=vocab, rank=H.MAX_RANK)
        self.weights()
        with patch("safetensors.safe_open", FakeOpen):
            with self.assertRaisesRegex(ValueError, "per-table limit"):
                H.load_causal_head(self.dir, vocab, torch.float32, torch.device("cpu"), mode="auto")

    def test_nonfinite_weights_are_refused_after_conversion(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            self.config()
            from safetensors.torch import save_file

            save_file({"rectifier.markov_w1.weight": torch.full((32, 4), value),
                       "rectifier.markov_w2.weight": torch.full((32, 4), value)},
                      os.path.join(self.dir, H.WEIGHTS_FILE))
            with self.assertRaisesRegex(ValueError, "non-finite", msg=repr(value)):
                self.load()

    def test_weights_above_the_magnitude_bound_are_refused(self):
        self.config()
        from safetensors.torch import save_file

        save_file({"rectifier.markov_w1.weight": torch.full((32, 4), 1e20),
                   "rectifier.markov_w2.weight": torch.zeros(32, 4)},
                  os.path.join(self.dir, H.WEIGHTS_FILE))
        with self.assertRaisesRegex(ValueError, "above"):
            self.load()

    def test_rectified_rows_fall_back_to_finite_base_values(self):
        # A head constructed directly (not through the loader) with overflowing tables: sampling must still cache and
        # draw from finite rows, using the base candidate values where the bias would be non-finite.
        head = H.UnoCausalHead(torch.full((16, 2), 1e20), torch.full((16, 2), 1e20), 4)
        g = torch.Generator().manual_seed(3)
        logits = torch.randn(2 * 4, 16, generator=g)
        seen = {}

        def sample_row(j, row):
            seen[j] = row.clone()
            return torch.multinomial(torch.softmax(row.float(), -1), 1, generator=g).squeeze(1)

        out = head.sample(logits, 4, sample_row).view(2, 4)
        for j in range(1, 4):
            # Noise rows are -inf outside their candidates by design; the candidates themselves must stay finite.
            self.assertFalse(bool(torch.isnan(seen[j]).any()), j)
            self.assertFalse(bool(torch.isposinf(seen[j]).any()), j)
            self.assertTrue(bool((torch.isfinite(seen[j]).sum(-1) == head.num_candidates).all()), j)
            self.assertTrue(bool(torch.isfinite(seen[j]).gather(1, out[:, j : j + 1]).all()), j)


    def test_fp16_row_from_an_accepted_export_stays_finite(self):
        # Tables inside the loader's bounds (|w| <= 10,000) whose bias overflows FP16 (65,504): the row the sampler
        # draws from and caches must hold finite candidate values and a valid softmax.
        w1 = torch.zeros(16, 2)
        w1[:, 0] = 256.0
        w2 = w1.clone()
        w2[1::2, 0] = -256.0  # biases of +65,536 and -65,536: candidates spread wider than FP16's range
        head = H.UnoCausalHead(w1, w2, 4)
        logits = torch.zeros(2 * 3, 16, dtype=torch.float16)
        logits[:, :4] = torch.tensor([4.0, 3.0, 2.0, 1.0])  # candidates 0..3: two of each bias sign
        seen = {}

        def sample_row(j, row):
            seen[j] = row.clone()
            return row.float().softmax(-1).argmax(-1)

        head.sample(logits, 3, sample_row)
        for j in (1, 2):
            row = seen[j]
            self.assertEqual(row.dtype, torch.float16)
            self.assertFalse(bool(torch.isnan(row).any() or torch.isposinf(row).any()), j)
            self.assertTrue(bool((torch.isfinite(row).sum(-1) == 4).all()), j)
            self.assertFalse(bool(torch.isnan(row.float().softmax(-1)).any()), j)

    def test_masked_candidates_stay_masked(self):
        # More candidates than unmasked tokens (a reduced draft vocabulary): the -inf base candidates must stay -inf
        # in both chains, so neither greedy nor sampling can draft a token outside the served vocabulary.
        head = H.UnoCausalHead(torch.ones(16, 2), torch.ones(16, 2) * 50.0, 6)
        logits = torch.full((2 * 2, 16), float("-inf"))
        logits[:, :3] = torch.tensor([1.0, 2.0, 3.0])
        greedy = head.greedy(logits.clone(), 2).view(2, 2)
        self.assertTrue(bool((greedy < 3).all()))
        seen = {}

        def sample_row(j, row):
            seen[j] = row.clone()
            return torch.multinomial(row.float().softmax(-1), 1).squeeze(1)

        out = head.sample(logits.clone(), 2, sample_row).view(2, 2)
        self.assertTrue(bool((out < 3).all()))
        self.assertTrue(bool(torch.isneginf(seen[1][:, 3:]).all()))

    def test_nonfinite_scores_fall_back_to_the_base_value(self):
        # inf and NaN biases fall back to the candidate's base value (not to the dtype's limit); a masked base stays -inf.
        base = torch.tensor([[1.0, 2.0, float("-inf"), 3.0]])
        bias = torch.tensor([[float("inf"), float("nan"), 0.0, 0.5]])
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            got = H._rectified_scores(base, bias, dtype)
            self.assertEqual(got.dtype, dtype)
            want = torch.tensor([[1.0, 2.0, float("-inf"), 3.5]], dtype=dtype)
            self.assertTrue(torch.equal(got, want), (dtype, got))
    def test_representable_rows_are_narrowed_exactly_as_measured(self):
        # BF16 base logits of 16 with biases of about +-0.02: the measured build cast the fp32 sum to BF16 (all four
        # become 16). The release must write the same row, so its proposal is the measured one at every temperature.
        w1 = torch.ones(16, 1) * 0.15
        w2 = torch.tensor([[0.13], [-0.13], [0.13], [-0.13]] + [[0.0]] * 12)
        head = H.UnoCausalHead(w1, w2, 4)
        logits = torch.full((2, 16), -50.0, dtype=torch.bfloat16)
        logits[:, :4] = 16.0
        seen = {}

        def sample_row(j, row):
            seen[j] = row.clone()
            return torch.zeros(row.shape[0], dtype=torch.int64)

        head.sample(logits.clone(), 2, sample_row)
        vals, ids = logits[1:2].float().topk(4)
        measured = torch.full((1, 16), float("-inf"), dtype=torch.bfloat16)
        measured.scatter_(1, ids, (vals + head.bias(torch.zeros(1, dtype=torch.int64), ids)).to(torch.bfloat16))
        self.assertTrue(torch.equal(seen[1], measured), (seen[1][0, :4], measured[0, :4]))
        self.assertTrue(torch.equal(seen[1][0, :4], torch.full((4,), 16.0, dtype=torch.bfloat16)))

    def test_a_head_whose_bias_can_exceed_the_bound_is_refused(self):
        # Inside every per-weight bound, but rank 4 of |w| = 6 gives a possible bias of 4 * 6 * 6 = 144 > 128.
        from safetensors.torch import save_file

        self.config()
        for value, refused in ((6.0, True), (5.5, False)):  # 144 refused, 121 accepted
            save_file({"rectifier.markov_w1.weight": torch.full((32, 4), value),
                       "rectifier.markov_w2.weight": torch.full((32, 4), -value)},
                      os.path.join(self.dir, H.WEIGHTS_FILE))
            if refused:
                with self.assertRaisesRegex(ValueError, "bias of up to 144"):
                    self.load()
            else:
                self.assertIsNotNone(self.load())

    def test_sums_beyond_the_dtype_range_are_clamped_and_others_cast_as_measured(self):
        base = torch.tensor([[1000.0, 65504.0, 70000.0, float("-inf")]])
        bias = torch.tensor([[0.3, 1.0, 0.0, 5.0]])
        got = H._rectified_scores(base, bias, torch.float16)
        self.assertTrue(torch.equal(got[0, :2], (base[0, :2] + bias[0, :2]).to(torch.float16)))  # the measured cast
        self.assertEqual(float(got[0, 2]), 65504.0)  # beyond the range: clamped, never inf
        self.assertTrue(bool(torch.isneginf(got[0, 3])))

class GraphCaptureTests(unittest.TestCase):
    def test_draft_chains_never_read_a_device_scalar(self):
        # A host read (.item(), bool(tensor)) inside the draft chain breaks CUDA graph capture of the head-on path.
        from torch.utils._python_dispatch import TorchDispatchMode

        class NoHostRead(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func is torch.ops.aten._local_scalar_dense.default:
                    raise AssertionError("host read inside the draft chain")
                return func(*args, **(kwargs or {}))

        head = make_head(cand=6)
        logits = torch.randn(3 * 4, 64, generator=torch.Generator().manual_seed(2))
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            scratch = logits.to(dtype)
            with NoHostRead():
                head.sample(scratch.clone(), 4, lambda j, row: row.float().argmax(-1))
                head.greedy(scratch.clone(), 4)


class AdapterDirectoryTests(unittest.TestCase):
    def test_head_is_read_only_from_the_lora_directory(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            lora = root / "adapter"
            (lora / "adapter").mkdir(parents=True)
            (root / H.CONFIG_FILE).write_text("{}")  # a neighbour's head next to the LoRA directory
            (lora / "adapter" / H.WEIGHTS_FILE).write_bytes(b"")  # and an unrelated nested export
            self.assertEqual(H.resolve_adapter_dir(str(lora)), str(lora))
            for mode in ("auto", "off"):
                self.assertIsNone(H.load_causal_head(str(lora), 32, torch.float32, torch.device("cpu"), mode=mode))

if __name__ == "__main__":
    unittest.main()
