"""No network, GPU or inference dependencies for scoring checks."""
from pathlib import Path
import unittest

import numpy as np

from weightlab_translation.evidence import read_json
from weightlab_translation.factuality import calibrate, metrics, prepare, rank_channels, veto
from weightlab_translation.inkling import layout
from weightlab_translation.storage import coordinate

ROOT = Path(__file__).resolve().parents[1]/"src/core"


class Trials(unittest.TestCase):
    def test_recorded_trial(self):
        data = read_json(ROOT/"qwen-factuality.json")
        before, after = data["before"], data["after"]
        self.assertEqual(data["blocks"], veto(before, after))
        self.assertTrue(data["blocks"])
        self.assertEqual(before["correct"]+data["fixed"]-data["broken"], after["correct"])
        self.assertEqual(before["correct"], data["calibrated"]["correct"])
        self.assertEqual(len(data["channels"]), 24)
        self.assertEqual(data["intervention"]["column"], data["channels"][0]["column"])

    def test_calibration_preserves_predictions(self):
        data = read_json(ROOT/"qwen-factuality.json")
        # Recover signed (correct vs wrong) margins from the actual high-confidence errors.
        confidence = np.array([case["confidence"] for case in data["errors"]])
        labels = np.array([case["correct"] for case in data["errors"]])
        margins = np.log(confidence/(1-confidence))
        t = calibrate(margins, labels)
        before, after = metrics(margins, labels), metrics(margins, labels, t)
        self.assertEqual(before["correct"], after["correct"])
        self.assertLessEqual(after["brier"], before["brier"])
        with self.assertRaises(ValueError):
            metrics(margins, labels, 0)
        with self.assertRaises(ValueError):
            rank_channels(margins[:, None], confidence, labels)

    def test_small_or_missing_dataset(self):
        with self.assertRaises(ValueError):
            prepare([], 0)
        with self.assertRaises(ValueError):
            prepare([], 128)

    def test_inkling_expert_size(self):
        data = read_json(ROOT/"expert-zero/inkling.json")
        source = data["source"]
        coordinate(source["layer"], source["slot"])
        names, spec = layout(source["layer"])
        self.assertEqual(len(names), 8)
        self.assertEqual(spec["w13_weight"][1], [384, 4608, 2304])
        self.assertEqual(source["bytes"], 3*4608*2304*9//16 + 16)
        self.assertLess(data["comparison"]["expertZero"]["relativeL2"], data["comparison"]["refit"]["relativeL2"])
