"""Run with python -B scripts/test_weightlab_capture.py from the project root."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from weightlab_capture import capture_run, collect_edits, demo, stage_edits


class CaptureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "run"
        self.review = self.root / "review"

    def export(self, tensors, path):
        with safe_open(self.run / "state.safetensors", framework="pt") as archive:
            save_file(tensors, path, metadata=archive.metadata())

    def test_other_run_with_identical_weights_cannot_supply_edits(self):
        demo(self.run)
        other = self.root / "other"
        demo(other)
        with self.assertRaisesRegex(ValueError, "identify this captured state"):
            collect_edits(self.run, other / "state.safetensors", self.review)

    def test_rank_visual_edit_collect_replay_and_rerun(self):
        result = demo(self.run)
        self.assertEqual(result["candidates"][0], {
            "name": "weight", "index": [0, 1], "value": 0.5, "gradient": 1.0,
        })
        signals = load_file(self.run / "signals.safetensors")
        self.assertEqual(signals["output"].item(), 1.25)
        edited = load_file(self.run / "state.safetensors")
        edited["weight"][0, 1] = 0.375
        export = self.root / "export.safetensors"
        self.export(edited, export)
        receipt = collect_edits(self.run, export, self.review)
        self.assertEqual(len(receipt["edits"]), 1)
        self.assertEqual(receipt["edits"][0]["before"], 0.5)
        replay = self.root / "replay"
        plan = json.loads((self.review / "edits.json").read_text())
        stage_edits(self.run, replay, plan)
        model = torch.nn.Linear(2, 1, bias=False).eval()
        model.load_state_dict(load_file(replay / "edited.safetensors"))
        self.assertTrue(torch.equal(model(signals["input.x"]), signals["expected"]))
        self.assertEqual(load_file(self.run / "state.safetensors")["weight"][0, 1].item(), 0.5)

    def test_all_parameters_repeated_calls_and_no_gradient_accumulation(self):
        model = torch.nn.Module()
        model.layer = torch.nn.Linear(2, 2)
        model.layer.bias.requires_grad_(False)
        model.unused = torch.nn.Parameter(torch.ones(2))
        model.register_buffer("counter", torch.tensor(7))
        model.eval()
        with torch.no_grad():
            model.layer.weight.copy_(torch.eye(2))
            model.layer.bias.zero_()
        model.layer.weight.grad = torch.ones_like(model.layer.weight)
        x = torch.tensor([[1., 2.]])
        result = capture_run(model, lambda: model.layer(model.layer(x)), self.run,
                             expected=torch.zeros_like(x), loss_fn=torch.nn.functional.mse_loss,
                             top_k=1, watch=["layer"])
        self.assertEqual([c["module"] for c in result["calls"]], ["layer", "layer"])
        self.assertEqual(result["parameters"]["unused"]["gradient"], "unused")
        self.assertEqual(result["parameters"]["layer.bias"]["gradient"], "frozen")
        self.assertEqual(result["buffers"], ["counter"])
        self.assertEqual(len(result["candidates"]), 1)
        self.assertTrue(torch.equal(model.layer.weight.grad, torch.ones(2, 2)))
        self.assertTrue(torch.equal(load_file(self.run / "signals.safetensors")["activation.1"], x))
        self.assertEqual(load_file(self.run / "gradients.safetensors")["layer.weight"].numel(), 4)
        self.assertFalse(model.layer._forward_hooks)

    def test_generated_tokens_without_a_target_are_unranked(self):
        model = torch.nn.Linear(1, 1).eval()
        with torch.inference_mode():
            info = capture_run(model, lambda: torch.tensor([[4, 5, 6]]), self.run)
        self.assertEqual(info["candidates"], [])
        self.assertIsNone(info["loss"])
        self.assertFalse((self.run / "gradients.safetensors").exists())
        self.assertEqual(load_file(self.run / "signals.safetensors")["output"].tolist(), [[4, 5, 6]])
        with self.assertRaises(FileExistsError):
            demo(self.run)

    def test_hook_cleanup_on_error(self):
        model = torch.nn.Linear(1, 1).eval()

        def fail():
            model(torch.ones(1))
            raise RuntimeError("stopped")

        with self.assertRaisesRegex(RuntimeError, "stopped"):
            capture_run(model, fail, self.run)
        self.assertFalse(self.run.exists())
        self.assertFalse(model._forward_hooks)

    def test_invalid_plans_cannot_overwrite_source(self):
        result = demo(self.run)
        good = {"name": "weight", "index": [0, 1], "value": 0.375}
        source = result["sha256"]["state.safetensors"]
        for bad in [{"name": "missing"}, {"index": [0]}, {"index": [-1, 0]}, {"index": [0, True]},
                    {"index": [0, 2]}, {"value": float("inf")}, {"value": 0.5}, {"value": 1e100}]:
            with self.assertRaises(ValueError):
                stage_edits(self.run, self.review, {"stateSha256": source, "edits": [good | bad]})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            stage_edits(self.run, self.review, {"stateSha256": source, "edits": [good, good]})
        with self.assertRaisesRegex(ValueError, "different snapshot"):
            stage_edits(self.run, self.review, {"stateSha256": "stale", "edits": [good]})
        self.assertFalse(self.review.exists())
        with self.assertRaises(FileExistsError):
            stage_edits(self.run, self.run, {"stateSha256": source, "edits": [good]})
        with (self.run / "state.safetensors").open("ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "changed state"):
            stage_edits(self.run, self.review, {"stateSha256": source, "edits": [good]})

    def test_visually_edited_tensor_set_shape_dtype_or_buffer_refused(self):
        model = torch.nn.Linear(2, 1, bias=False).eval()
        model.register_buffer("count", torch.tensor(1))
        capture_run(model, lambda: model(torch.ones(2)), self.run)
        original = load_file(self.run / "state.safetensors")
        export = self.root / "export.safetensors"
        for changed in [{"count": torch.tensor(2)}, {"extra": torch.tensor(1)},
                        {"weight": torch.ones(2, 1)}, {"weight": original["weight"].half()}, {}]:
            self.export(original | changed, export)
            with self.assertRaises(ValueError):
                collect_edits(self.run, export, self.review)
        self.assertFalse(self.review.exists())

    def test_multidimensional_signed_zero_and_tied_weights(self):
        model = torch.nn.Module().eval()
        model.w = torch.nn.Parameter(torch.zeros(2, 3, 4, dtype=torch.bfloat16))
        model.tied = model.w
        # Match the Float32 loss target while keeping the tied parameters and gradients BF16.
        info = capture_run(model, lambda: model.w.sum().float(), self.run, expected=torch.tensor(1.),
                           loss_fn=torch.nn.functional.mse_loss, top_k=2)
        self.assertEqual([p["index"] for p in info["candidates"]], [[0, 0, 0], [0, 0, 1]])
        edited = load_file(self.run / "state.safetensors")
        edited["w"][1, 2, 3] = -0.
        export = self.root / "export.safetensors"
        self.export(edited, export)
        with self.assertRaisesRegex(ValueError, "tied"):
            collect_edits(self.run, export, self.review)
        edited["tied"][1, 2, 3] = -0.
        self.export(edited, export)
        receipt = collect_edits(self.run, export, self.review)
        self.assertEqual(receipt["edits"][0]["index"], [1, 2, 3])
        staged = load_file(self.review / "edited.safetensors")
        self.assertTrue(torch.signbit(staged["tied"][1, 2, 3]))
        self.assertFalse(torch.signbit(model.w).any())

    def test_zero_gradient_is_measured_but_not_a_candidate(self):
        model = torch.nn.Linear(2, 1).eval()
        info = capture_run(model, lambda: model(torch.ones(2)), self.run,
                           expected=torch.zeros(1), loss_fn=lambda y, target: (y * 0).sum())
        self.assertEqual(info["candidates"], [])
        self.assertEqual(info["parameters"]["weight"]["gradient"], "measured")
        self.assertEqual(load_file(self.run / "gradients.safetensors")["weight"].abs().sum(), 0)


if __name__ == "__main__":
    unittest.main()
