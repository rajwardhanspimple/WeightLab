"""Local PyTorch run capture and reviewed, coordinate-level SafeTensors edits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

EDITABLE = {torch.float16, torch.bfloat16, torch.float32}
MAX_EDITS = 100_000


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def _new_directory(path):
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        yield path
    except BaseException:
        shutil.rmtree(path)
        raise


def _write_json(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _copy(tensor):
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.is_quantized:
        raise ValueError("Capture requires ordinary dense tensors")
    return tensor.detach().to("cpu", copy=True).contiguous()


def _coordinates(flat, shape):
    result = []
    for size in reversed(shape):
        flat, index = divmod(flat, size)
        result.append(index)
    return result[::-1]


def _rank(gradients, state, limit):
    """Keep all gradients on disk. Only the human review list is bounded."""
    best = []
    for name, gradient in sorted(gradients.items()):
        for chunk_no, chunk in enumerate(gradient.view(-1).split(65536)):
            if not torch.isfinite(chunk).all():
                raise ValueError(f"Nonfinite gradient for {name}")
            scores = chunk.abs()
            if not scores.numel():
                continue
            # Stable ties use name, then row-major index.
            top = torch.argsort(scores, descending=True, stable=True)[:limit]
            for i, magnitude in zip(top.tolist(), scores[top].tolist()):
                if magnitude == 0:
                    break
                best.append((-magnitude, name, chunk_no * 65536 + i, chunk[i].item()))
            best = sorted(best)[:limit]
    return [
        {"name": name, "index": _coordinates(flat, state[name].shape),
         "value": state[name].view(-1)[flat].item(), "gradient": g}
        for _, name, flat, g in best
    ]


def capture_run(model, run, directory, *, expected=None, loss_fn=None, top_k=20,
                inputs=None, watch=()):
    """Call run() once. Its return is the stop marker. Never take an optimizer step.

    Return the manifest. With a target, provide a differentiable scalar loss_fn
    to minimize. Without one, generation/inference outputs are valid too.
    """
    if any(module.training for module in model.modules()):
        raise ValueError("Call model.eval() before capturing a run")
    if (expected is None) != (loss_fn is None):
        raise ValueError("Supply both expected and loss_fn, or neither")
    if type(top_k) is not int or not 1 <= top_k <= 1000:
        raise ValueError("top_k must be between 1 and 1000")
    modules = dict(model.named_modules())
    watch = set(watch)
    if not watch.issubset(modules):
        raise ValueError("Unknown watched module")
    calls, signals, handles = [], {}, []
    for name, value in (inputs or {}).items():
        signals["input." + name] = _copy(value)
    if expected is not None:
        signals["expected"] = _copy(expected)

    def hook(name):
        def on_return(module, args, result):
            entry = {"module": name}
            if isinstance(result, torch.Tensor):
                entry["shape"] = list(result.shape)
            if name in watch:
                key = f"activation.{len(calls)}"
                signals[key] = _copy(result)
                entry["signal"] = key
            calls.append(entry)
        return on_return

    with _new_directory(directory) as dest:
        try:
            for name, module in modules.items():
                handles.append(module.register_forward_hook(hook(name)))
            with torch.set_grad_enabled(expected is not None):
                output = run()
        finally:
            for handle in handles:
                handle.remove()

        # Freeze the end state before measuring the objective or accepting edits.
        signals["output"] = _copy(output)
        state = {name: _copy(tensor) for name, tensor in model.state_dict().items()}
        parameters = dict(model.named_parameters(remove_duplicate=False))
        canonical, points, tracked = {}, {}, {}
        storage_owners = {}
        for name, buffer in model.named_buffers():
            if buffer.numel() and buffer.device.type != "meta":
                storage_owners[(buffer.device, buffer.untyped_storage().data_ptr())] = None
        for name, param in parameters.items():
            if name not in state:
                raise ValueError(f"Missing parameter in state_dict: {name}")
            owner = canonical.setdefault(id(param), name)
            if param.numel():
                storage = (param.device, param.untyped_storage().data_ptr())
                if storage_owners.setdefault(storage, owner) != owner:
                    raise ValueError("Distinct parameter views share storage")
            if state[name].dtype != param.dtype or state[name].shape != param.shape:
                raise ValueError(f"Transformed state_dict entry: {name}")
            editable = param.dtype in EDITABLE
            reason = "not requested" if expected is None else "frozen"
            if not editable:
                reason = "unsupported dtype"
            elif expected is not None and param.requires_grad:
                tracked[owner] = param
                reason = "unused"
            points[name] = {"shape": list(param.shape), "dtype": str(param.dtype),
                            "canonical": owner, "editable": editable, "gradient": reason}

        gradients, objective = {}, None
        if expected is not None:
            if not tracked:
                raise ValueError("No supported parameters require gradients")
            with torch.enable_grad():
                loss = loss_fn(output, expected)
            if loss.ndim or not loss.requires_grad or not torch.isfinite(loss):
                raise ValueError("Expected a finite differentiable scalar loss")
            objective = {"value": loss.item(), "function": getattr(loss_fn, "__name__", "custom")}
            derivatives = torch.autograd.grad(loss, tuple(tracked.values()), allow_unused=True)
            for name, gradient in zip(tracked, derivatives):
                if gradient is not None:
                    gradients[name] = _copy(gradient)
            if not gradients:
                raise ValueError("No model parameter contributes to this loss")
            for point in points.values():
                if point["canonical"] in gradients:
                    point["gradient"] = "measured"
        candidates = _rank(gradients, state, top_k)
        files = {"state.safetensors": state, "signals.safetensors": signals}
        if gradients:
            files["gradients.safetensors"] = gradients
        run_id = uuid.uuid4().hex
        hashes = {}
        for filename, tensors in files.items():
            save_file(tensors, dest / filename, metadata={
                "weightlab.run": run_id, "weightlab.kind": Path(filename).stem,
            })
            hashes[filename] = _digest(dest / filename)
        manifest = {
            "schema": "weightlab.run/1", "id": run_id, "stop": "callable-return", "torch": str(torch.__version__),
            "model": type(model).__qualname__, "calls": calls, "sha256": hashes,
            "parameters": points, "loss": objective, "candidates": candidates,
            "ranking": "absolute loss gradient, nonzero only" if objective else None,
            "topK": top_k, "buffers": sorted(set(state) - set(parameters)),
        }
        _write_json(dest / "run.json", manifest)
        return manifest


def _load_run(directory):
    root = Path(directory)
    manifest = json.loads((root / "run.json").read_text(encoding="utf-8"))
    path = root / "state.safetensors"
    if manifest["schema"] != "weightlab.run/1" or _digest(path) != manifest["sha256"]["state.safetensors"]:
        raise ValueError("Mismatched run or changed state")
    with safe_open(path, framework="pt", device="cpu") as archive:
        if archive.metadata() != {"weightlab.run": manifest["id"], "weightlab.kind": "state"}:
            raise ValueError("Mismatched capture tags")
        state = {key: archive.get_tensor(key) for key in archive.keys()}
    if _digest(path) != manifest["sha256"]["state.safetensors"]:
        raise ValueError("State changed during load")
    return manifest, state


def _same_bytes(a, b):
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def stage_edits(directory, destination, plan):
    """Apply an explicitly supplied list to a fresh copy. Never edit the live module."""
    manifest, state = _load_run(directory)
    source_hash = manifest["sha256"]["state.safetensors"]
    if plan["stateSha256"] != source_hash:
        raise ValueError("Edit plan belongs to a different snapshot")
    if not isinstance(plan["edits"], list) or not 1 <= len(plan["edits"]) <= MAX_EDITS:
        raise ValueError("Expected 1 to 100000 manual edits")
    parameters = manifest["parameters"]
    seen, records = set(), []
    for name, info in parameters.items():
        tensor = state[name]
        original = state[info["canonical"]]
        if tensor.shape != original.shape or tensor.dtype != original.dtype or (
            name != info["canonical"] and not _same_bytes(tensor, original)
        ):
            raise ValueError("Inconsistent parameter alias")
    for edit in plan["edits"]:
        name, index, value = edit["name"], edit["index"], edit["value"]
        if name not in parameters or not parameters[name]["editable"] or state[name].dtype not in EDITABLE:
            raise ValueError(f"Not an editable parameter: {name}")
        owner = parameters[name]["canonical"]
        tensor = state[owner]
        if not isinstance(index, list) or len(index) != tensor.ndim or any(
            type(i) is not int or not 0 <= i < d for i, d in zip(index, tensor.shape)
        ):
            raise ValueError(f"Invalid coordinate for {name}")
        key = (owner, tuple(index))
        if key in seen:
            raise ValueError("Duplicate coordinate, including tied aliases")
        seen.add(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Expected a finite numeric replacement")
        old = tensor[key[1]]
        new = torch.tensor(float(value), dtype=tensor.dtype)
        if not torch.isfinite(new) or not torch.isfinite(old) or _same_bytes(old, new):
            raise ValueError("Nonfinite or unchanged stored value")
        records.append({"name": owner, "index": index, "before": old.item(),
                        "requested": value, "value": new.item()})
        tensor[key[1]] = new

    for name, info in parameters.items():
        owner = info["canonical"]
        if name != owner:
            state[name].copy_(state[owner])
    with _new_directory(destination) as dest:
        path = dest / "edited.safetensors"
        save_file(state, path)
        check = load_file(path)
        if check.keys() != state.keys() or any(not _same_bytes(check[k], v) for k, v in state.items()):
            raise ValueError("Saved state failed readback")
        receipt = {"schema": "weightlab.edits/1", "stateSha256": source_hash,
                   "editedSha256": _digest(path), "edits": records}
        _write_json(dest / "edits.json", receipt)
        return receipt


def collect_edits(directory, exported, destination):
    """Record a complete same-layout visual edit as a plan and a checked new copy."""
    manifest, state = _load_run(directory)
    with safe_open(exported, framework="pt", device="cpu") as archive:
        tags = archive.metadata() or {}
        if tags.get("weightlab.run") != manifest["id"] or tags.get("weightlab.kind") != "state":
            raise ValueError("Export does not identify this captured state")
        edited = {key: archive.get_tensor(key) for key in archive.keys()}
    if state.keys() != edited.keys():
        raise ValueError("Tensor set changed")
    changes = []
    for name, old in state.items():
        new = edited[name]
        if new.dtype != old.dtype or new.shape != old.shape:
            raise ValueError(f"Shape or dtype changed: {name}")
        point = manifest["parameters"].get(name)
        if not point or not point["editable"]:
            if not _same_bytes(old, new):
                raise ValueError(f"Buffer or unsupported parameter changed: {name}")
            continue
        if point["canonical"] != name:
            if not _same_bytes(edited[point["canonical"]], new):
                raise ValueError("Inconsistent tied weights in edited file")
            continue
        # Compare stored words, including the sign of zero, in bounded chunks.
        dtype = torch.int16 if old.element_size() == 2 else torch.int32
        a, b = old.view(-1).view(dtype), new.view(-1).view(dtype)
        for start in range(0, a.numel(), 65536):
            end = start + 65536
            for offset in torch.nonzero(a[start:end] != b[start:end]).flatten().tolist():
                if len(changes) >= MAX_EDITS:
                    raise ValueError("Too many edits, refusing a partial record")
                index = _coordinates(start + offset, old.shape)
                changes.append({"name": name, "index": index, "value": new[tuple(index)].item()})
    del state, edited
    return stage_edits(directory, destination, {
        "stateSha256": manifest["sha256"]["state.safetensors"], "edits": changes,
    })


def demo(destination):
    """One synthetic example with a known answer, for testing the complete path."""
    model = torch.nn.Linear(2, 1, bias=False).eval()
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.25, 0.5]]))
    x = torch.tensor([[1., 2.]])
    return capture_run(model, lambda: model(x), destination, inputs={"x": x},
                       expected=torch.tensor([[1.]]), loss_fn=torch.nn.functional.mse_loss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("demo").add_argument("destination", type=Path)
    for command, source in [("collect", "exported"), ("stage", "plan")]:
        sub = actions.add_parser(command)
        sub.add_argument("run", type=Path)
        sub.add_argument(source, type=Path)
        sub.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.action == "demo":
        report = demo(args.destination)
        print(json.dumps(report["candidates"], indent=2))
    elif args.action == "collect":
        collect_edits(args.run, args.exported, args.destination)
    else:
        stage_edits(args.run, args.destination, json.loads(args.plan.read_text(encoding="utf-8")))
    print(f"Wrote {args.destination}")


if __name__ == "__main__":
    main()
