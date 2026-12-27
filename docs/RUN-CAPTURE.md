# Capture a model run and review individual weights

The optional [PyTorch helper](../scripts/weightlab_capture.py) records the model when your function returns. The browser opens the resulting local files. It can show the weights most sensitive to the error you measured. You choose the edits and rerun the model to test them.

## Try a two-weight example

Use Python 3.11+ with PyTorch and SafeTensors. The example uses a CPU and two synthetic weights. Run these commands from the repository root in a Python environment with those packages installed.

```sh
python -m pip install safetensors
python scripts/weightlab_capture.py demo proof/run-1
```

If you need PyTorch, choose the [official build for your platform](https://pytorch.org/get-started/locally/). The example calculates `0.25 × 1 + 0.5 × 2 = 1.25`. The expected output is `1`.

1. [Start the browser workbench](BROWSER-WORKBENCH.md#start-locally). Use **Open File(s)** for `proof/run-1/state.safetensors`.
2. Choose **Gradients → Attach .safetensors / .npy** and select `proof/run-1/gradients.safetensors`. Under **Weights to inspect**, open the first suggestion. The grid selects row 0, column 1.
3. Double-click that cell, enter `0.375` and press Enter. Use **Export & Verify → Build & Verify SHA-256**. Save the verified SafeTensors file under a new name, such as `proof/manual.safetensors`. Keep the capture metadata intact.
4. Record every changed coordinate and replay those changes against the original capture.

```sh
python scripts/weightlab_capture.py collect proof/run-1 proof/manual.safetensors proof/review
python scripts/weightlab_capture.py stage proof/run-1 proof/review/edits.json proof/replay
```

Check the result with a fresh instance of the same model. This example should print `1.25 1.0`.

```python
import torch
from safetensors.torch import load_file

signals = load_file("proof/run-1/signals.safetensors")
copy = torch.nn.Linear(2, 1, bias=False).eval()
copy.load_state_dict(load_file("proof/replay/edited.safetensors"), strict=True)
print(signals["output"].item(), copy(signals["input.x"]).item())
```

## Connect your own run

Wrap the call that produces the final tensor. For generation, return the completed token IDs. For a model that returns a structured result, select the tensor you need, such as `.sequences`. The helper calls the function once. It records completed module calls in return order, including repeated calls. Functional operations outside modules have no separate hook.

```python
from scripts.weightlab_capture import capture_run

model.eval()
capture_run(model, lambda: model.generate(**batch, max_new_tokens=32),
            "proof/generation")
```

A generated answer alone cannot identify which weights to change. To rank review points, run a separate differentiable pass against an expected result. For example, with next-token labels of shape `[batch_size]` and matching inputs, return the final position’s logits.

```python
import torch

report = capture_run(
    model, lambda: model(**batch).logits[:, -1, :], "proof/scored",
    expected=next_token_ids, loss_fn=torch.nn.functional.cross_entropy,
    top_k=20,
)
print(report["candidates"])
```

Choose a scalar loss appropriate to the task. Use evaluation mode with gradient-capable parameters and run outside inference mode for scoring. You can supply `inputs={"x": x}` to save specific input tensors and `watch=["encoder.layer1"]` to save every tensor returned by the named module. Use actual module names from `model.named_modules()`. Watching a module that returns a tuple or dictionary is unsupported.

## What automation can read

| File | Contents |
|---|---|
| `run.json` | Capture ID, file hashes, call order, parameter names, shapes, tied aliases, gradient availability, loss and up to `top_k` nonzero candidate coordinates across the model. |
| `state.safetensors` | End-of-run parameters and persistent buffers from the model state dictionary. |
| `signals.safetensors` | Final output and any requested inputs, expected tensor and watched activations. |
| `gradients.safetensors` | When scored, full derivatives for supported parameters that contributed to the loss. Zero derivatives are retained. Frozen, unused and unsupported parameters have separate status in the manifest. |
| `edits.json` and `edited.safetensors` | Original and resulting state hashes, every edited parameter name and zero-based multidimensional index, prior, requested and stored values, plus the new state. |

The browser displays up to five nonzero gradients per selected tensor, ranked by absolute value. Outer indexes flatten the leading dimensions in row-major order. Equal magnitudes keep row-major order within a tensor. A large derivative describes local sensitivity to this particular loss. Test changes on separate examples before drawing any quality conclusion. Neither capture nor navigation applies an update.

To specify a change in code, use `stage_edits(run_dir, new_dir, plan)`. The plan has a `stateSha256` copied from `report["sha256"]["state.safetensors"]` and an `edits` array of objects such as `{"name":"weight","index":[0,1],"value":0.375}`. A replay is bound to that exact snapshot. Every destination directory must be new. Review plans before using them. Capture tags catch accidental file mix-ups and cannot authenticate files from strangers.

## Scope and costs

- Use a local, idle, single-process model with ordinary dense tensors and a standard state dictionary. Manual edits support FP16, BF16 and FP32. Captures omit the optimizer, random generator state, runtime caches and Python model code. Keep your architecture and configuration for reload.
- Allow RAM and disk for the complete state, any requested signals and, when scoring, the computation graph and gradients. Attaching gradients in the browser reads the entire gradient file. Start small. No sharded, quantized or distributed model runtime is provided.
- `collect` compares tensor contents, including signed zero. The tensor names, shapes, dtypes and capture tags must match. It refuses buffer changes, inconsistent tied parameters, nonfinite replacements and more than 100,000 edits. The new copy contains state tensors only. Use the original capture for replay. Re-evaluate after editing to measure fresh gradients.
- Treat captures as private. Keep them in an ignored local directory such as `proof/`. Outputs, targets, inputs, activations, derivatives and model weights can all contain sensitive or restricted information. The helper does not upload them.
- Run `python -B scripts/test_weightlab_capture.py` for the Python tests. The browser tests run with `bun run test`.
