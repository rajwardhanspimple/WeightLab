"""Offline codec/guard tests, with optional integration against a real streamed patch."""
import importlib.util
import os
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from weightlab_translation.artifacts import identity, load, patch, save, stage
from weightlab_translation.evidence import discover, evaluate, read_traces
from weightlab_translation.fit import fit, relative
from weightlab_translation.quant import LEVELS, bf_decode, bf_encode, nearest, nv_decode, nv_encode, q4k_encode
from weightlab_translation.storage import bind, canonical, header, layout, local, names, parse, read_expert

EXCERPT = Path(__file__).resolve().parents[1]/"src/data/Qwen2.5-0.5B-excerpt.safetensors"
PATCH = os.environ.get("WEIGHTLAB_TEST_PATCH")


def excerpt():
    _, meta = header(lambda a, n: local(EXCERPT, a, n))
    return EXCERPT.read_bytes()[meta["headerBytes"]:]


class Guards(unittest.TestCase):
    def test_rejects_mismatched_formats_before_decoding(self):
        source = dict(container="safetensors", encoding="NVFP4")
        for key, value in (("container", "gguf"), ("encoding", "BF16")):
            with self.assertRaisesRegex(ValueError, "both match"):
                fit(source, {}, {**source, key: value}, {}, "auto")

    def test_missing_scales_and_invalid_coordinates(self):
        with self.assertRaises(ValueError):
            names("deepseek", 6, -1)
        with self.assertRaises(ValueError):
            layout(2049, 512, "NVFP4")
        with self.assertRaises(ValueError):
            nv_decode(excerpt()[:8], b"\xff", 1)
        self.assertEqual(len(names("kimi", 1, 0)), 15)
        self.assertEqual(len(layout(2048, 512, "NVFP4")), 12)

    def test_short_malformed_or_duplicate(self):
        with self.assertRaises(ValueError):
            load(EXCERPT, "patch")
        with self.assertRaises(ValueError):
            parse(b'{"gate":1,"gate":2}')
        with self.assertRaises(ValueError):
            header(lambda a, n: (EXCERPT.read_bytes()[a:a+n], EXCERPT.stat().st_size-1))

    def test_no_implicit_evidence(self):
        with self.assertRaises(ValueError):
            discover({"schema": "weightlab.routing/1", "realForwardPass": False})
        with self.assertRaises(ValueError):
            evaluate({}, {"schema": "weightlab.paired-results/1", "realForwardPass": False})

    def test_unbound_or_identical_ids_cannot_support_a_recommendation(self):
        for value in (None, "", "same"):
            report = dict(baselineId=value, candidateId=value, skill="reasoning")
            evidence = dict(**report, schema="weightlab.paired-results/1", realForwardPass=True,
                            matchedSettings=True, heldOut=True, cases=[])
            with self.assertRaisesRegex(ValueError, "exact candidate"):
                evaluate(report, evidence)

    def test_capture_ids_must_be_a_list_before_reading_activations(self):
        with tempfile.TemporaryDirectory() as folder:
            meta = dict(schema="weightlab.paired-forward/1", sourceId="source", baselineId="target",
                        realForwardPass=True, alignment="utf8-prefix", routedOnly=True, split=64,
                        sampleIds="".join(chr(i) for i in range(32, 128)))
            (Path(folder)/"capture.json").write_bytes(canonical(meta))
            with self.assertRaisesRegex(ValueError, "sample IDs"):
                read_traces(folder, {"profile": "deepseek", "hidden": 1}, {}, "source", "target")

    def test_real_qwen_bf16_and_nvfp4(self):
        data = excerpt()
        x = bf_decode(data)
        self.assertEqual(bf_encode(x), data)
        scales, codes = nv_encode(x, 1)
        packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).tobytes()
        actual = nv_decode(packed, scales.tobytes(), 1).ravel()
        self.assertLess(relative(actual, x), .16)
        edges = (LEVELS[1:]+LEVELS[:-1])/2
        np.testing.assert_array_equal(nearest(edges, LEVELS), [0, 2, 2, 4, 4, 6, 6])

    @unittest.skipUnless(importlib.util.find_spec("gguf"), "Install the gguf extra")
    def test_ggml_reference_decoder(self):
        import gguf
        x = bf_decode(excerpt())
        raw = q4k_encode(x)
        self.assertEqual(len(raw), x.size//256*144)
        restored = gguf.dequantize(np.frombuffer(raw, np.uint8), gguf.GGMLQuantizationType.Q4_K)
        self.assertLess(relative(restored, x), .12)
        s, q = nv_encode(x, 1)
        raw = np.hstack((s.reshape(-1, 4), (q[:, :8] | (q[:, 8:] << 4)).reshape(-1, 32)))
        ref = gguf.dequantize(raw, gguf.GGMLQuantizationType.NVFP4)
        expected = nv_decode((q[:, ::2] | (q[:, 1::2] << 4)).tobytes(), s.tobytes(), 1)
        np.testing.assert_array_equal(ref.ravel(), expected.ravel())


def repack(directory, artifact):
    """Repack only the actual Qwen4 slot to test writes without a multi-GB download."""
    m, old, new = patch(artifact)
    target = m["target"]
    records = target["records"]
    original = directory/records["gate.weight"]["shard"]
    raw = bytearray()
    fields = {}
    for k, rec in sorted(records.items(), key=lambda row: row[1]["offset"]):
        begin = len(raw)
        raw.extend(old[k])
        fields[rec["name"]] = dict(shape=rec["shape"], dtype=rec["dtype"], data_offsets=[begin, len(raw)])
    body = canonical(fields)
    body += b" "*(-len(body) % 8)
    original.write_bytes(struct.pack("<Q", len(body))+body+raw)
    fields, meta = header(lambda a, n: local(original, a, n))
    target["records"] = bind(fields, dict(shard=original.name, **meta),
                             names("qwen4", target["layer"], target["slot"]), layout(2048, 512, "NVFP4"))
    for key, data in (("candidateId", new), ("baselineId", old)):
        m[key] = m["report"][key] = identity(target, data)
    candidate = directory/"repacked.moepatch"
    save(candidate, "patch", {k: v for k, v in m.items() if k not in ("chunks", "schema")},
         {p+k: v for p, values in (("old/", old), ("new/", new)) for k, v in values.items()})
    return original, candidate


@unittest.skipUnless(PATCH, "Set WEIGHTLAB_TEST_PATCH to a streamed Qwen4 candidate")
class RealSlot(unittest.TestCase):
    def test_apply_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            original, candidate = repack(d, PATCH)
            baseline = original.read_bytes()
            changed, restored = d/"changed", d/"restored"
            m, old, new = patch(candidate)
            with self.assertRaises(FileExistsError):
                stage(candidate, original, original)
            with self.assertRaises(ValueError):
                stage(PATCH, original, changed)
            stage(candidate, original, changed)
            self.assertEqual(read_expert(m["target"], changed), new)
            for key in old:
                if key.endswith(("weight_scale_2", "input_scale")):
                    self.assertEqual(old[key], new[key])
            with self.assertRaises(ValueError):
                stage(candidate, changed, restored)
            stage(candidate, changed, restored, rollback=True)
            self.assertEqual(baseline, original.read_bytes())
            self.assertEqual(baseline, restored.read_bytes())
            damaged = bytearray(candidate.read_bytes())
            damaged[-1] ^= 1
            candidate.write_bytes(damaged)
            with self.assertRaises(ValueError):
                patch(candidate)


class CrossModel(unittest.TestCase):
    def test_granite_fused_slices_from_real_header(self):
        from weightlab_translation.layouts import describe
        blob = (EXCERPT.parents[2]/"tests/fixtures/granite-3.1.header").read_bytes()
        fields, info = header(lambda a,n:(blob[a:a+n], 2669283096))
        info.update(shard="model.safetensors")
        d = describe(fields, info, 0, 31)
        self.assertEqual((d["hidden"],d["inner"]), (1024,512))
        g, u, down = (d["records"][k+".weight"] for k in ("gate","up","down"))
        self.assertEqual(g["length"], 1024*1024)
        self.assertEqual(g["offset"]+g["length"], u["offset"])
        self.assertEqual(u["offset"]+u["length"], len(blob)+fields[u["name"]]["data_offsets"][1])
        self.assertEqual(down["offset"]+down["length"], len(blob)+fields[down["name"]]["data_offsets"][1])
        with self.assertRaises(ValueError):
            describe(fields, info, 0, 32)
        fields[u["name"]]["shape"][1] -= 1
        with self.assertRaises(ValueError):
            describe(fields, info, 0, 1)

    def test_uneven_widening_keeps_coupled_response(self):
        from weightlab_translation.fit import compress, features, reduce_width
        g,u,d = np.split(bf_decode(excerpt()).reshape(-1,64),3)
        width = len(g)+13
        gate,up,down = compress([g,u,d],width,np.linalg.norm(d,axis=1),False)
        def output(a,b,c):
            return features(g,dict(gate=a,up=b),"split-swiglu")@c
        np.testing.assert_allclose(output(gate,up,down), output(g,u,d), atol=1e-6,rtol=1e-5)
        np.testing.assert_allclose(reduce_width(reduce_width(g,103),64),g,rtol=1e-6)

    def test_float_roundtrip_and_packed_projection_names(self):
        from weightlab_translation.quant import decode,encode
        from weightlab_translation.layouts import slot_fields
        x = bf_decode(excerpt()).reshape(-1,64)
        for dtype, fmt in [("F16","<f2"),("F32","<f4")]:
            d = dict(profile="split-swiglu",hidden=64,inner=len(x),container="safetensors",encoding=dtype)
            raw = {"gate.weight":x.astype(fmt).tobytes()}
            self.assertEqual(raw,encode(d,raw,decode(d,raw,roles=("gate",)),roles=("gate",)))
        names = {f"model.layers.3.block_sparse_moe.experts.2.w{i}.weight" for i in (1,2,3)}
        self.assertEqual(slot_fields(names,3,2)[0],"split")
        with self.assertRaises(ValueError):
            slot_fields(names,3,0)


if __name__ == "__main__":
    unittest.main()
