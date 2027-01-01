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

REPORTS = Path(__file__).resolve().parents[1]/"src/data/expert-zero"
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

    def test_teacher_keeps_training_products_independent_of_holdout_length(self):
        from unittest.mock import patch
        from weightlab_translation import zero_training

        gate, up, down = np.split(bf_decode(excerpt()).reshape(-1, 64), 3)
        weights = dict(gate=gate, up=up, down=down.T)
        desc = dict(profile="split-swiglu", hidden=64)
        with patch.object(zero_training, "activate", wraps=zero_training.activate) as activate:
            channels, ref = zero_training.reference(desc, {}, weights, gate, up, 48, 16)
            self.assertEqual([len(c.args[0]) for c in activate.call_args_list], [48, 16])
        other, shorter = zero_training.reference(desc, {}, weights, gate[:-1], up[:-1], 48, 16)
        np.testing.assert_array_equal(channels, other)
        np.testing.assert_array_equal(ref[:48], shorter[:48])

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


class ChannelMix(unittest.TestCase):
    def test_bounded_output_path_on_real_router_activations(self):
        from weightlab_translation.channel_fusion import bounded_mix
        from weightlab_translation.fit import relative, rms
        path = Path(__file__).resolve().parents[1]/"tests/fixtures/qwen4-prefix.f32"
        rows = np.fromfile(path, dtype="<f4").reshape(-1, 64)
        receiver, teacher = rows[:64], rows[64:128]
        share, gain = bounded_mix(receiver, receiver, teacher, .8, .55)
        self.assertGreater(share, 0)
        result = gain*((1-share)*receiver+share*teacher)
        self.assertAlmostEqual(rms(result)/rms(receiver), .8, places=5)
        self.assertLessEqual(relative(result, receiver), .55001)
        # An RMS ratio of 0.5 is infeasible under a 10% relative drift budget.
        self.assertIsNone(bounded_mix(receiver, receiver, teacher, .5, .1))

    def test_insufficient_traffic_preserves_previous_search(self):
        from weightlab_translation.channel_fusion import channel_candidates
        path = Path(__file__).resolve().parents[1]/"tests/fixtures/qwen4-prefix.f32"
        rows = np.fromfile(path, dtype="<f4").reshape(-1, 64)[:128]
        self.assertEqual(list(channel_candidates({"inner": 64}, None, None, None, rows, None, None,
                                                np.arange(len(rows)) < 31, {})), [])

    def test_probe_out_of_bounds_before_network(self):
        from weightlab_translation.probe import probe
        m = {"target": {"profile": "qwen4", "layer": 0}}
        for start in (-1, 248320, True):
            with self.assertRaisesRegex(ValueError, "outside"):
                probe(m, None, 4096, start_token=start)

    def test_heldout_mix_cannot_trade_receiver_drift_for_donor_fit(self):
        from weightlab_translation.channel_fusion import channel_blocks
        c = read_json(REPORTS/"channel-mix.json")["channelComparison"]
        self.assertIn("channel mix increased held-out receiver drift", channel_blocks(c))
        c["candidate"]["drift"] = c["previous"]["drift"]
        self.assertEqual(channel_blocks(c), [])
        c["candidate"]["routedError"], c["previous"]["routedError"] = (
            c["previous"]["routedError"], c["candidate"]["routedError"])
        self.assertIn("channel mix increased held-out routed donor error", channel_blocks(c))
        self.assertTrue(channel_blocks(dict(c, hits=0)))

    def test_expansion_preserves_the_test_window(self):
        from weightlab_translation.probe import expanded_indices
        order = expanded_indices()
        np.testing.assert_array_equal(np.sort(order), np.arange(8192))
        np.testing.assert_array_equal(order[6144:], np.arange(4096, 6144))
        np.testing.assert_array_equal(order[:4096], np.arange(4096))

    def test_energy_seed_preserves_gate_up_pairing(self):
        from weightlab_translation.zero_training import seed_channels
        g, u, h = np.split(bf_decode(excerpt()).reshape(-1, 64), 3)
        down = np.vstack([u, g])
        selected = seed_channels(g, u, h, down, 16)
        ranked = sorted(range(64), key=lambda i: -np.linalg.norm(h[:, i])*np.linalg.norm(down[:, i]))
        np.testing.assert_array_equal(selected, np.hstack([g[:, ranked[:16]], u[:, ranked[:16]]]))

    def test_nvfp4_neighbor_search_on_real_qwen_blocks(self):
        from weightlab_translation.quant import E4M3, E2M1, LEVELS, nearest, nv_encode
        rows = bf_decode(excerpt()).reshape(-1, 16)
        center, q = nv_encode(rows, 1, search=False)
        expected = nearest(np.abs(rows)/np.where(center, E4M3[center], 1)[:, None], LEVELS)
        np.testing.assert_array_equal(q & 7, expected)
        scales, best = nv_encode(rows, 1)
        def error(scale, codes):
            return np.sum((rows-E2M1[codes]*E4M3[scale, None])**2, axis=1, dtype=np.float64)
        self.assertTrue((error(scales, best) <= error(center, q)).all())
        self.assertLess(error(scales, best).sum(), error(center, q).sum())

    def test_cached_front_reassembles_the_same_native_expert(self):
        from weightlab_translation.quant import bf_encode, decode, encode
        gate, up, down = np.split(bf_decode(excerpt()).reshape(-1, 64), 3)
        desc = dict(profile="split-swiglu", encoding="BF16", inner=len(up), hidden=64)
        weights = dict(gate=gate, up=up, down=down.T)
        original = {k+".weight": bf_encode(v) for k, v in weights.items()}
        weights = dict(gate=up, up=gate, down=gate.T)
        front = encode(desc, original, weights, roles=("gate", "up"))
        self.assertEqual(set(decode(desc, front, roles=("gate", "up"))), {"gate", "up"})
        self.assertEqual(encode(desc, front, weights, roles=("down",)), encode(desc, original, weights))
        self.assertEqual(front["down.weight"], original["down.weight"])

    def test_scattered_edit_rolls_back_after_interrupted_inference(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Install the facts extra for the native tensor check")
        from weightlab_translation.full_model import temporary_edit, slice_weights
        g, u, d = np.split(bf_decode(excerpt()).reshape(-1, 64), 3)
        tensors = {k: torch.tensor(v) for k, v in dict(gate=g, up=u, down=d.T).items()}
        original = {k: v.clone() for k, v in tensors.items()}
        indices = torch.tensor([3, 7, 19])
        edit = {k: v.numpy() for k, v in slice_weights(tensors, indices.flip(0)).items()}
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with temporary_edit(tensors, edit, indices):
                for k, v in slice_weights(tensors, indices).items():
                    np.testing.assert_array_equal(v.numpy(), edit[k])
                raise RuntimeError("interrupted")
        for k in tensors:
            self.assertTrue(torch.equal(tensors[k], original[k]))
        with self.assertRaisesRegex(ValueError, "Invalid channels"):
            with temporary_edit(tensors, edit, torch.tensor([3, 3, 7])):
                self.fail()
