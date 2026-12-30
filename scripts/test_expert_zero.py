"""Offline guards and optional full-precision checks against actual training outputs."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.test_expert_translation import excerpt
from weightlab_translation.artifacts import archive, identity
from weightlab_translation.evidence import read_json
from weightlab_translation.expert_zero import compare_final, options, requirements, run
from weightlab_translation.implant import read_implant
from weightlab_translation.quant import bf_decode
from weightlab_translation.selection import hub_bf16
from weightlab_translation.zero_training import output_metrics, resize, scale_reference

REPORTS = Path(__file__).resolve().parents[1]/"src/core/expert-zero"
RESULTS = os.getenv("WEIGHTLAB_TEST_ZERO")


class ExpertZero(unittest.TestCase):
    def test_all_coordinates_and_uneven_expansion(self):
        x = bf_decode(excerpt()).reshape(-1, 64)
        expanded = resize(x, 149)
        np.testing.assert_allclose(resize(expanded, 64), x, rtol=1e-6)
        # Every input coordinate has exactly one destination in a reduction.
        for i in range(64):
            omission = x.copy()
            omission[:, i] = 0
            self.assertEqual(np.any(resize(omission, 17) != resize(x, 17), axis=0).sum(), 1)

    def test_training_scale_excludes_holdout(self):
        a, b, c = np.split(bf_decode(excerpt()).reshape(-1, 64), 3)
        split = 48
        y = scale_reference(a, b, split)
        altered = np.vstack([b[:split], c[split:]])
        np.testing.assert_array_equal(y, scale_reference(a, altered, split))
        metrics = output_metrics(y, y)
        self.assertEqual(metrics["relativeL2"], 0)
        self.assertAlmostEqual(metrics["cosine"], 1, places=6)
        blocks = []
        compare_final(dict(original=metrics, expertZero=metrics), None, None, y, blocks)
        self.assertTrue(blocks)

    def test_guards_and_non_overwrite(self):
        r = read_json(REPORTS/"kimi.json")
        for field, value in (("encoding", "BF16"), ("container", "gguf")):
            with self.assertRaisesRegex(ValueError, "Format mismatch"):
                requirements({**r["source"], field: value}, r["target"])
        with self.assertRaisesRegex(ValueError, "commit"):
            hub_bf16("hf://allenai/OLMoE-1B-7B-0924@main", 0, 0)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "new output"):
                run(options(["--out", temp]))
            self.assertFalse(list(Path(temp).iterdir()))

    def test_recorded_evidence(self):
        for name in ("deepseek", "kimi", "slot0"):
            r = read_json(REPORTS/(name+".json"))
            self.assertIsNone(r["modelScore"])
            self.assertEqual(r["donorParameters"], 3*r["source"]["hidden"]*r["source"]["inner"])
            self.assertEqual(r["holdoutRows"], 2048)
            self.assertEqual(bool(r["blocks"]), name == "slot0")
            self.assertEqual(r["artifact"] is None, name == "slot0")
            c = r["comparison"]
            self.assertLess(c["expertZero"]["relativeL2"], c["original"]["relativeL2"])
            if not r["blocks"]:
                self.assertLess(c["stabilized"]["relativeL2"], c["original"]["relativeL2"])

    @unittest.skipUnless(RESULTS, "Supply the three recorded runs")
    def test_reuse_and_identity(self):
        for name in ("deepseek", "kimi", "slot0"):
            folder = Path(RESULTS)/name
            r = read_json(folder/"comparison.json")
            self.assertEqual(read_json(REPORTS/(name+".json")), r)
            desc, data = archive(folder/"expert-zero.moex")
            self.assertEqual(identity(desc, data), r["studentId"])
            candidate = folder/"candidate.moeimplant"
            if r["blocks"]:
                self.assertFalse(candidate.exists())
                continue
            check = run(options(["--source", str(folder/"source.moex"),
                                 "--baseline", str(candidate), "--check"]))
            self.assertEqual(check["source"], r["source"])
            self.assertEqual(check["target"], r["target"])
            m = read_implant(candidate)[3]
            for k in ("studentId", "implantId", "sourceId", "baselineId"):
                self.assertEqual(m[k], r[k])
