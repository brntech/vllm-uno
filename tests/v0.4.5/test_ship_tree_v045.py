"""The release tree's own facts, without torch: the v0.4.5 kit applied to a checkout.

Run from the repository root (or set UNO_TREE): python3 -m unittest tests/v0.4.5/test_ship_tree_v045.py
This is the source-level half of the release test. It is the file the inverted run uses: the same command on a v0.4.4
tree fails at test_version_is_045 (and at the patch/0006-head tests), so the green run is not vacuous.
"""

import json
import os
from pathlib import Path
import unittest

ROOT = Path(os.environ.get("UNO_TREE", Path(__file__).resolve().parents[2]))


class ShipTreeTests(unittest.TestCase):
    def read(self, rel):
        return (ROOT / rel).read_text(encoding="utf-8")

    def test_version_is_045(self):
        self.assertEqual(self.read("release/VERSION").strip(), "0.4.5")

    def test_head_overlay_is_present_and_hooked(self):
        head = self.read("patch/0006-head/uno_head.py")
        self.assertIn("DEFAULT_CANDIDATES = 256", head)
        self.assertIn("def resolve_candidates(", head)
        self.assertIn("MAX_CONFIG_BYTES", head)
        self.assertIn('CONFIG_FILE = "rectifier_config.json"', head)
        diff = self.read("patch/0006-head/uno.py.diff")
        self.assertIn("_arm_causal_head", diff)
        self.assertIn("_sample_draft_with_head", diff)
        self.assertIn("self._arm_causal_head()", diff)

    def test_the_uno_py_diff_only_adds_lines(self):
        """With causal_head None the v0.4.4 body runs: the overlay deletes and rewrites no line of uno.py."""
        for line in self.read("patch/0006-head/uno.py.diff").splitlines():
            self.assertFalse(line.startswith("-") and not line.startswith("---"), f"deletion in uno.py.diff: {line}")

    def test_release_notes_and_assets(self):
        self.assertTrue((ROOT / "RELEASE-NOTES-0.4.5.md").is_file())
        assets = json.loads(self.read("release/assets.json"))
        self.assertIn("RELEASE-NOTES-0.4.5.md", assets)
        self.assertIn("RELEASE-NOTES-0.4.4.md", assets)

    def test_public_text_documents_the_head(self):
        readme = self.read("README.md")
        for needle in ("UNO_HEAD", "UNO_HEAD_CANDIDATES", "causal head", "Uno-Plus"):
            self.assertIn(needle, readme)
        config = self.read("docs/configuration.md")
        for needle in ("UNO_HEAD", "UNO_HEAD_CANDIDATES", "rectifier"):
            self.assertIn(needle, config)
        changelog = self.read("CHANGELOG.md")
        self.assertRegex(changelog, r"(?m)^## \[0\.4\.5\] - \d{4}-\d{2}-\d{2}$")

    def test_head_tests_are_shipped(self):
        self.assertTrue((ROOT / "tests/test_uno_head.py").is_file())
        self.assertTrue((ROOT / "tests/v0.4.5/test_release_v045.py").is_file())
        self.assertTrue((ROOT / "tests/v0.4.5/test_head_parity.py").is_file())
        self.assertTrue((ROOT / "tests/v0.4.5/measured_uno_head_6b05f93.py").is_file())

    def test_measured_reference_blob_is_recorded(self):
        import hashlib

        data = (ROOT / "tests/v0.4.5/measured_uno_head_6b05f93.py").read_bytes()
        self.assertEqual(hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
                         "a43d5b43ebf90e4edfeecb1d1a29a0bf4ad16395")

    def test_launcher_fetches_the_rectifier_pair(self):
        launcher = self.read("release/serve.sh")
        for needle in ("rectifier_config.json", "rectifier_model.safetensors", "adapter/rectifier_config.json"):
            self.assertIn(needle, launcher)
        self.assertIn("set -euo pipefail", launcher)

    def test_public_evidence_is_in_the_release_tree(self):
        for name in ("README.md", "TABLES.md", "cells.jsonl", "greedy-texts.jsonl", "session.json"):
            self.assertTrue((ROOT / "evidence/release-0.4.5" / name).is_file(), name)

    def test_patch_dockerfile_pins_the_published_044_digest(self):
        dockerfile = self.read("patch/0006-head/Dockerfile")
        self.assertRegex(dockerfile,
                         r"(?m)^FROM ghcr\.io/brntech/vllm-uno:0\.4\.4@sha256:[0-9a-f]{64}$")
        self.assertNotIn("ARG BASE_IMAGE", dockerfile)
        self.assertIn("python3 /tmp/head/test_uno_head.py", dockerfile)
        self.assertIn("set -euo pipefail", dockerfile)
        self.assertIn("COPY release/serve.sh /opt/uno-kit/release/serve.sh", dockerfile)


if __name__ == "__main__":
    unittest.main()
