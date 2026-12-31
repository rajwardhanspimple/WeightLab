"""Run offline. Set WEIGHTLAB_TEST_IMPLANT to exercise the actual trained joint artifact."""
import os
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from weightlab_translation.artifacts import identity, load, save
from weightlab_translation.benchmark import benchmark
from weightlab_translation.implant import combined_id, read_implant, stage_implant, write_implant
from weightlab_translation.probe import ROUTER_SIZE, gate_name
from weightlab_translation.simulation import expert_blocks, replay_score, route_blocks, routes
from weightlab_translation.storage import bind, canonical, header, layout, local, names

IMPLANT = os.getenv("WEIGHTLAB_TEST_IMPLANT")


class Safety(unittest.TestCase):
    def test_starvation_and_overload(self):
        self.assertIsNone(replay_score({}, None))
        self.assertTrue(expert_blocks(None))
        with self.assertRaises(ValueError):
            routes(np.empty((0, 255)))
        bad = dict(hits=0, rate=0., beforeRate=.5, churn=.5, meanTV=.3, retention=0.)
        self.assertIn("insufficient routed examples", route_blocks(bad))
        self.assertIn("original traffic lost", route_blocks(bad))
        self.assertTrue(expert_blocks(dict(rmsRatio=2., peakRatio=4., relativeDrift=1.)))

    def test_unsupported_model_score(self):
        with self.assertRaises(ValueError):
            benchmark({}, {"schema": "weightlab.model-trials/1", "realForwardPass": False})


def repack(directory, artifact):
    # Repack the actual checkpoint bytes included with the implant for a small
    # file-copy test. Production must still reject this differently laid out shard.
    t, old, new, report = read_implant(artifact)
    gate, after = old.pop("router"), new.pop("router")
    prefix = directory/"original.safetensors"
    fields = {gate_name(t["layer"]): dict(dtype="BF16", shape=list(ROUTER_SIZE), data_offsets=[0, len(gate)])}
    payload = bytearray(gate)
    for k, rec in sorted(t["records"].items(), key=lambda kv: kv[1]["offset"]):
        start = len(payload)
        payload.extend(old[k])
        fields[rec["name"]] = dict(dtype=rec["dtype"], shape=rec["shape"], data_offsets=[start, len(payload)])
    body = canonical(fields)
    body += b" "*(-len(body) % 8)
    prefix.write_bytes(struct.pack("<Q", len(body))+body+payload)
    fields, meta = header(lambda a, n: local(prefix, a, n))
    t["records"] = bind(fields, dict(shard=prefix.name, **meta), names("qwen4", t["layer"], t["slot"]),
                        layout(2048, 512, "NVFP4"))
    report.update(baselineId=identity(t, old), originalId=combined_id(t, old, gate), implantId=combined_id(t, new, after))
    joint = directory/"test.moeimplant"
    write_implant(joint, t, old, new, gate, after, report)
    return prefix, joint


@unittest.skipUnless(IMPLANT, "Supply a real WeightLab .moeimplant")
class JointCopy(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, artifact = repack(root, IMPLANT)
            data = original.read_bytes()
            dest, restored = root/"changed", root/"restored"
            with self.assertRaises(ValueError):
                stage_implant(IMPLANT, original, dest)
            stage_implant(artifact, original, dest)
            self.assertNotEqual(dest.read_bytes(), data)
            with self.assertRaises(ValueError):
                stage_implant(artifact, dest, restored)
            with self.assertRaises(FileExistsError):
                stage_implant(artifact, original, original)
            stage_implant(artifact, dest, restored, rollback=True)
            self.assertEqual(original.read_bytes(), data)
            self.assertEqual(restored.read_bytes(), data)

    def test_rejects_unrelated_row_with_recomputed_hashes(self):
        manifest, chunks = load(IMPLANT, "implant")
        slot = manifest["target"]["slot"]
        damaged = bytearray(chunks["new/router"])
        damaged[((slot+1) % 256)*4096] ^= 1
        chunks["new/router"] = bytes(damaged)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"other.moeimplant"
            save(path, "implant", dict(target=manifest["target"], report=manifest["report"]), chunks)
            with self.assertRaisesRegex(ValueError, "multi-row"):
                read_implant(path)


class ExpertIdentification(unittest.TestCase):
    """Actual layer-zero Qwen4 top-8 dispatches. Token IDs identify the measured rows."""

    def setUp(self):
        from weightlab_translation.evidence import read_json
        path = Path(__file__).resolve().parents[1]/"tests/fixtures/qwen4-routes.json"
        self.options = read_json(path)
        ids, labels, slots = zip(*self.options.pop("rows"))
        self.ids, self.labels = list(ids), list(labels)
        self.routes = np.eye(256)[np.asarray(slots)].sum(1)

    def test_holdout_cannot_choose_slots(self):
        from weightlab_translation.identification import identify
        def run(labels):
            return identify(self.routes, labels, self.ids, **self.options)
        def picks(report):
            return [(s["slot"], s["trainGap"]) for g in report["groups"] for s in g["slots"]]
        original = run(self.labels)
        self.assertEqual(run(self.labels), original)
        self.assertGreater(original["balancedAccuracy"], original["nullAccuracy"])
        self.assertTrue(any(s["supported"] for g in original["groups"] for s in g["slots"]))
        reversed_test = run(self.labels[:64]+self.labels[64:][::-1])
        self.assertEqual(picks(original), picks(reversed_test))
        self.assertFalse(any(s["supported"] for g in reversed_test["groups"] for s in g["slots"]))

    def test_invalid_inputs(self):
        from weightlab_translation.identification import identify, from_cases
        with self.assertRaisesRegex(ValueError, "distinct"):
            identify(self.routes, self.labels, self.ids[:127]+self.ids[:1], **self.options)
        with self.assertRaisesRegex(ValueError, "32 training"):
            labels = self.labels.copy()
            labels[31] = labels[32]
            identify(self.routes, labels, self.ids, **self.options)
        with self.assertRaisesRegex(ValueError, "repeated"):
            from_cases(dict(schema="weightlab.routing-cases/1", realForwardPass=True, width=256,
                            top=2, cases=[dict(routes=[[64, 64]])]*128))

    def test_attribution_and_masking_reproduce_training_profiles(self):
        from weightlab_translation.neural import Population
        from weightlab_translation.sensitivity import contributions, profile
        from weightlab_translation.evidence import read_json
        labels = np.unique(self.labels, return_inverse=True)[1]
        train, y = self.routes[:64], labels[:64]
        net = Population(train, y)
        scores = contributions(net, train, y)
        def margin(x):
            logs = np.log(net.predict(x))
            return logs[np.arange(len(y)), y]-logs.mean(1)
        np.testing.assert_allclose(scores.sum(1), margin(train)-margin(np.broadcast_to(net.mean, train.shape)),
                                   rtol=1e-7, atol=1e-7)
        result = profile(net, train, y, self.routes[64:], labels[64:])
        recorded = read_json(Path(__file__).resolve().parents[1]/"tests/fixtures/qwen4-sensitivity.json")
        np.testing.assert_allclose(result["signatures"], recorded["sensitivity"]["signatures"], atol=1e-6)
        reverse = profile(net, train, y, self.routes[64:], labels[64:][::-1])
        self.assertEqual(result["signatures"], reverse["signatures"])
        self.assertEqual(result["traffic"], reverse["traffic"])

    def test_error_probe_keeps_held_out_outcomes_out_of_fitting(self):
        from weightlab_translation.neural import risk_probe
        labels = np.unique(self.labels, return_inverse=True)[1].astype(bool)
        # Exercise the binary head on the measured token classes, without claiming answer scores.
        base = np.full(96, .5)
        test = np.full(32, .5)
        training = np.r_[0:24, 32:56, 64:88, 96:120]
        rest = np.setdiff1d(np.arange(128), training)
        def run(y):
            return risk_probe(self.routes[training], labels[training], self.routes[rest], y, base, test)
        self.assertEqual(run(labels[rest])["neuralWeight"], run(~labels[rest])["neuralWeight"])
