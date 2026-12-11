"""Release checks for v0.4.5 (CPU, no GPU): the causal head is off unless an adapter ships one, the launcher is the
v0.4.4 launcher, and an armed head drafts through the new chain.

v0.4.5 is v0.4.4 plus patch/0006-head: a previous-token ("causal") bias on Uno's noise rows, loaded from the adapter's
rectifier_config.json / rectifier_model.safetensors. The release invariant:
- unset UNO_HEAD (auto) with an adapter that ships no head, and UNO_HEAD=off, give the v0.4.4 launch and draft path;
- auto with a head ships it, and on requires one.
The launcher does not read UNO_HEAD (the engine does), so the launch is checked to be byte-identical across the modes.
"""

import ast
import json
import os
import pathlib
import subprocess
from types import SimpleNamespace

import pytest
import torch

import conftest  # noqa: F401  (Triton interpreter + driver shim before vLLM imports)
from vllm.v1.worker.gpu.spec_decode import uno as uno_mod
from vllm.v1.worker.gpu.spec_decode import uno_head as head_mod

VP = pathlib.Path("/usr/local/lib/python3.12/dist-packages/vllm")
SERVE = "/opt/uno-kit/release/serve.sh"
HEAD_SWITCHES = ("UNO_HEAD", "UNO_HEAD_CANDIDATES")
SWITCHES = ("UNO_RECOMMENDED", "UNO_K", "UNO_PLOOKUP_L", "UNO_PLOOKUP_MAX_CTX", "UNO_DRAFT_MOE_TOPK",
            "UNO_GEMMA_SPLITKV", "UNO_GEMMA_SPLITKV_MULTI", "UNO_PROFILE") + HEAD_SWITCHES
UNO = uno_mod.UnoSpeculator


def launch(**env):
    """Dry-run the shipped launcher with the gemma4 profile; returns (rc, stdout, stderr)."""
    e = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    e.update({"UNO_PROFILE": "gemma4", "UNO_DRY_RUN": "1"})
    e.update(env)
    p = subprocess.run(["bash", SERVE, "m", "/tmp"], env=e, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def write_export(directory, vocab=32, rank=4, num_candidates=None, kind="vanilla", names=None, text=None,
                 dtype=torch.float32):
    """A minimal adapter directory with a head, or a headless one (kind=None)."""
    if kind is None:
        (directory / "adapter_config.json").write_text("{}")
        return
    from safetensors.torch import save_file

    tensors = {f"rectifier.{n}": torch.randn(vocab, rank, dtype=dtype) for n in ("markov_w1.weight", "markov_w2.weight")}
    if names is not None:
        tensors = {n: torch.randn(vocab, rank, dtype=dtype) for n in names}
    save_file(tensors, str(directory / head_mod.WEIGHTS_FILE))
    if text is None:
        config = {"type": kind, "rank": rank, "vocab_size": vocab}
        if num_candidates is not None:
            config["num_candidates"] = num_candidates
        text = json.dumps(config)
    (directory / head_mod.CONFIG_FILE).write_text(text)


def stub(adapter, **over):
    """The attributes UnoSpeculator._arm_causal_head reads, and nothing else."""
    values = dict(speculative_config=SimpleNamespace(uno_lora_path=str(adapter)), vocab_size=32,
                  dtype=torch.float32, device=torch.device("cpu"), use_local_argmax_reduction=False,
                  draft_watermarker=None, causal_head=None, rank=16)
    values.update(over)
    return SimpleNamespace(**values)


def test_version_and_launcher_syntax():
    assert pathlib.Path("/opt/uno-kit/release/VERSION").read_text().strip() == "0.4.5"
    assert subprocess.run(["bash", "-n", SERVE]).returncode == 0


def test_the_launcher_does_not_read_the_head_switches():
    # The head is an engine switch: the launcher's command and settings line are the v0.4.4 ones for every UNO_HEAD.
    _, out, err = launch()
    baseline = (out, err)
    assert "UNO_HEAD" not in err
    for value in ("auto", "on", "off", "1", "0", "yes"):
        rc, o, e = launch(UNO_HEAD=value)
        assert rc == 0
        assert (o, e) == baseline, value
    rc, o, e = launch(UNO_HEAD="on", UNO_HEAD_CANDIDATES="256")
    assert rc == 0 and (o, e) == baseline
    # and with the recommended recipe, so the measured launch is the one tested
    _, base_out, _ = launch(UNO_RECOMMENDED="1")
    _, head_out, head_err = launch(UNO_RECOMMENDED="1", UNO_HEAD="auto")
    assert head_out == base_out and "UNO_HEAD" not in head_err


@pytest.mark.parametrize("value,expected", [
    (None, "auto"), ("", "auto"), (" auto ", "auto"),
    ("1", "1"), ("on", "1"), ("true", "1"), ("yes", "1"),
    ("0", "0"), ("off", "0"), ("false", "0"), ("no", "0"), (" OFF ", "0"),
])
def test_head_mode_from_env(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("UNO_HEAD", raising=False)
    else:
        monkeypatch.setenv("UNO_HEAD", value)
    assert head_mod.head_mode_from_env() == expected


def test_unknown_head_mode_is_refused(monkeypatch):
    monkeypatch.setenv("UNO_HEAD", "sometimes")
    with pytest.raises(ValueError, match="UNO_HEAD"):
        head_mod.head_mode_from_env()


def test_auto_without_a_head_is_the_v044_path(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    write_export(adapter, kind=None)  # a shipped adapter with no rectifier files (our Gemma K5)
    monkeypatch.delenv("UNO_HEAD", raising=False)
    s = stub(adapter)
    UNO._arm_causal_head(s)
    assert s.causal_head is None
    monkeypatch.setenv("UNO_HEAD", "auto")
    s = stub(adapter)
    UNO._arm_causal_head(s)
    assert s.causal_head is None


@pytest.mark.parametrize("mode", ["0", "off", "false", "no"])
def test_head_off_never_arms_even_when_the_adapter_ships_one(tmp_path, monkeypatch, mode):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    write_export(adapter)
    monkeypatch.setenv("UNO_HEAD", mode)
    s = stub(adapter)
    UNO._arm_causal_head(s)
    assert s.causal_head is None


@pytest.mark.parametrize("mode", [None, "auto", "1", "on", "yes"])
def test_auto_with_a_head_arms_it(tmp_path, monkeypatch, mode):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    write_export(adapter)
    if mode is None:
        monkeypatch.delenv("UNO_HEAD", raising=False)
    else:
        monkeypatch.setenv("UNO_HEAD", mode)
    s = stub(adapter)
    UNO._arm_causal_head(s)
    assert s.causal_head is not None
    assert (s.causal_head.vocab_size, s.causal_head.rank, s.causal_head.num_candidates) == (32, 4, 32)


def test_on_without_a_head_refuses(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    write_export(adapter, kind=None)
    monkeypatch.setenv("UNO_HEAD", "1")
    with pytest.raises(ValueError, match="has no"):
        UNO._arm_causal_head(stub(adapter))


@pytest.mark.parametrize("over,msg", [
    ({"use_local_argmax_reduction": True}, "local argmax"),
    ({"draft_watermarker": object()}, "watermarking"),
])
def test_arming_refuses_incompatible_draft_features(tmp_path, over, msg):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    write_export(adapter)
    with pytest.raises(ValueError, match=msg):
        UNO._arm_causal_head(stub(adapter, **over))


def test_head_off_dispatches_to_the_v044_sample_draft(monkeypatch):
    """With causal_head None, sample_draft calls its base implementation: the v0.4.4 draft path."""
    s = object.__new__(UNO)  # a real instance: sample_draft calls super()
    s.causal_head = None
    s._draft_vocab_weight = None
    sentinel = object()
    calls = {}

    def base_sample(self, *a, **k):
        calls["base"] = True
        return sentinel

    base = UNO.__mro__[1]
    monkeypatch.setattr(base, "sample_draft", base_sample, raising=False)
    assert UNO.sample_draft(s, None, None, None, None, None, None, None) is sentinel
    assert calls.get("base")


def test_armed_head_dispatches_to_the_head_chain(monkeypatch):
    s = object.__new__(UNO)  # a real instance, so the patched method is found on the class
    s.causal_head = object()
    sentinel = object()

    def head_sample(self, *a, **k):
        return sentinel

    monkeypatch.setattr(UNO, "_sample_draft_with_head", head_sample)
    assert UNO.sample_draft(s, None, None, None, None, None, None, None) is sentinel


def test_documented_head_switches_are_the_only_ones_read():
    tree = ast.parse((VP / "v1/worker/gpu/spec_decode/uno_head.py").read_text())
    names = []
    for node in ast.walk(tree):
        arg = None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
            f = node.func
            if f.attr == "getenv" or (f.attr == "get" and isinstance(f.value, ast.Attribute) and f.value.attr == "environ"):
                arg = node.args[0]
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "environ":
            arg = node.slice
        if arg is not None:
            names.append(arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else None)
    assert None not in names, "uno_head reads an environment variable by a computed name"
    assert set(names) <= set(HEAD_SWITCHES), sorted(set(names) - set(HEAD_SWITCHES))
    assert set(names) == set(HEAD_SWITCHES)


def test_head_switches_are_passed_to_the_engine_environment(monkeypatch):
    """A server started with -e UNO_HEAD keeps it in the engine's environment (the launcher passes env through)."""
    fake = pathlib.Path("/tmp/v045-fakepy")
    fake.write_text("#!/bin/bash\nif [[ ${1:-} == -m ]]; then echo ARGV:$@; env | grep '^UNO_HEAD'; exit 0; fi\nexec python3 \"$@\"\n")
    fake.chmod(0o755)
    ad = pathlib.Path("/tmp/ad")
    ad.mkdir(exist_ok=True)
    (ad / "adapter_config.json").write_text("{}")
    e = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root", "LANG": "C.UTF-8",
         "UNO_PROFILE": "gemma4", "PYTHON": str(fake), "UNO_HEAD": "off", "UNO_HEAD_CANDIDATES": "256"}
    p = subprocess.run(["bash", SERVE, "m", str(ad)], env=e, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "UNO_HEAD=off" in p.stdout and "UNO_HEAD_CANDIDATES=256" in p.stdout


def _hub_stub(tmp_path, head=True):
    """A clean-cache launcher run with a stubbed downloader and a clean-cache record."""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "huggingface_hub.py").write_text(
        "import json, os, pathlib\n"
        "def snapshot_download(repo, revision=None, allow_patterns=None):\n"
        "    pathlib.Path(os.environ['HF_STUB_RECORD']).write_text(json.dumps({\n"
        "        'repo': repo, 'revision': revision, 'allow_patterns': list(allow_patterns or [])}))\n"
        "    root = pathlib.Path(os.environ['HF_STUB_ROOT']); root.mkdir(parents=True, exist_ok=True)\n"
        "    (root / 'adapter_config.json').write_text('{}')\n"
        "    (root / 'adapter_model.safetensors').write_text('')\n"
        "    if os.environ.get('HF_STUB_HEAD') == '1':\n"
        "        (root / 'rectifier_config.json').write_text('{}')\n"
        "        (root / 'rectifier_model.safetensors').write_text('')\n"
        "    return str(root)\n")
    wrapper = tmp_path / "py"
    wrapper.write_text("#!/bin/bash\nif [[ ${1:-} == -m ]]; then echo ARGV:$@; exit 0; fi\nexec python3 \"$@\"\n")
    wrapper.chmod(0o755)
    cache = tmp_path / "hf-home"
    cache.mkdir()
    record = tmp_path / "record.json"
    root = tmp_path / "snapshot"
    env = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": str(tmp_path),
           "LANG": "C.UTF-8", "PYTHON": str(wrapper), "PYTHONPATH": str(stub), "HF_HOME": str(cache),
           "HF_HUB_CACHE": str(cache / "hub"), "HF_STUB_RECORD": str(record), "HF_STUB_ROOT": str(root),
           "HF_STUB_HEAD": "1" if head else "0", "UNO_PROFILE": "qwen3",
           "UNO_ADAPTER_REVISION": "0123456789abcdef0123456789abcdef01234567"}
    assert not list(cache.rglob("*")), "the test cache must start empty"
    p = subprocess.run(["bash", SERVE, "m", "IFM/K2-Horizon-7B-Uno-Plus"], env=env,
                       capture_output=True, text=True)
    return p, json.loads(record.read_text()), root


def test_hub_id_downloads_the_rectifier_pair_at_the_pinned_revision(tmp_path):
    p, record, root = _hub_stub(tmp_path, head=True)
    assert p.returncode == 0, p.stderr
    assert record["repo"] == "IFM/K2-Horizon-7B-Uno-Plus"
    assert record["revision"] == "0123456789abcdef0123456789abcdef01234567"
    assert "rectifier_config.json" in record["allow_patterns"]
    assert "rectifier_model.safetensors" in record["allow_patterns"]
    assert (root / "rectifier_config.json").is_file() and (root / "rectifier_model.safetensors").is_file()
    assert str(root) in p.stdout


def test_hub_id_headless_adapter_still_launches(tmp_path):
    p, record, _ = _hub_stub(tmp_path, head=False)
    assert p.returncode == 0, p.stderr
    assert "rectifier_config.json" in record["allow_patterns"]  # asked for, absent, and not fatal
    assert "ARGV:" in p.stdout
