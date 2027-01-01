"""Offline end-to-end Expert Zero trial on a real dense BF16 SwiGLU decoder."""
import argparse
import hashlib
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .artifacts import archive, identity
from .evidence import read_json
from .factuality import metrics, prepare
from .quant import bf_encode, decode
from .simulation import stabilize
from .storage import ROLES, canonical, require, sha
from .zero_training import train


def channel_energy(projections, inputs):
    """Per-neuron energy on unpadded calibration tokens, without an activation cube."""
    from .fit import features
    energy = np.zeros(len(projections["gate"]), dtype=np.float64)
    for i in range(0, len(inputs), 128):
        hidden = features(inputs[i:i+128], projections, "qwen4")
        energy += np.sum(hidden*hidden, axis=0, dtype=np.float64)
    energy *= np.sum(projections["down"]**2, axis=0, dtype=np.float64)
    require(np.isfinite(energy).all() and energy.sum() > 0, "Missing activation energy")
    return energy


def slice_weights(projections, indices):
    return {k: v.index_select(int(k == "down"), indices) for k, v in projections.items()}


@contextmanager
def temporary_edit(projections, weights, indices):
    """Indexing scattered columns returns copies. Write back and verify all three slices."""
    import torch
    require(indices.ndim == 1 and len(indices) == indices.unique().numel() > 0, "Invalid channels")
    saved = slice_weights(projections, indices)
    try:
        for k, v in projections.items():
            require(saved[k].shape == weights[k].shape, "Projection geometry changed")
            v.index_copy_(int(k == "down"), indices, torch.from_numpy(weights[k]))
        yield
    finally:
        for k, v in projections.items():
            v.index_copy_(int(k == "down"), indices, saved[k])
        restored = slice_weights(projections, indices)
        require(all(torch.equal(restored[k], saved[k]) for k in saved), "Original weights were not restored")


def compare(before, after, answers):
    old, new = before["margins"], after["margins"]
    require(old.shape == new.shape == answers.shape and len(answers) >= 32, "Mismatched trial counts")
    a, b = metrics(old, answers), metrics(new, answers)
    good, now = (old > 0) == answers, (new > 0) == answers
    left, right = before["generated"], after["generated"]
    require(len(left) == len(right) > 0, "Missing paired generations")
    blocks = []
    if b["correct"] < a["correct"]:
        blocks.append("fewer correct answers")
    if b["confidentErrors"] > a["confidentErrors"]:
        blocks.append("more confident errors")
    if b["brier"] > a["brier"]:
        blocks.append("higher probability error")
    if after["empty"] or after["loops"] > before["loops"]:
        blocks.append("empty or more repetitive continuations")
    return dict(before=a, after=b, fixed=int((~good & now).sum()), broken=int((good & ~now).sum()),
                meanAbsMarginChange=float(np.mean(np.abs(old-new))),
                generations=len(left), changed=sum(x != y for x, y in zip(left, right, strict=True)),
                generationStats=[dict(empty=r["empty"], loops=r["loops"], digest=sha(canonical(r["generated"])))
                                 for r in (before, after)], blocks=blocks)


def run(folder, donor, cases, *, layer=12, count=128, offset=0, threads=3):
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src, raw = archive(donor)
    require((src["container"], src["encoding"]) == ("safetensors", "BF16"),
            "Use a BF16 SafeTensors donor for the dense BF16 trial")
    require(1 <= threads <= 32 and count >= 64 and count % 4 == 0 and offset >= 0 and offset % 4 == 0,
            "Need 1–32 threads and a balanced question partition")
    torch.set_num_threads(threads)
    folder, cases = Path(folder), Path(cases)
    checkpoint = folder/"model.safetensors"
    data = read_json(cases)
    prompts, labels, ids = prepare(data, offset+count)
    start = offset+count//2
    questions = [data[i]["question"] for i in ids[start:start+12]]
    cfg = read_json(folder/"config.json")
    width = 512
    require(cfg["model_type"] in ("qwen2", "llama", "mistral") and cfg["hidden_act"] == "silu"
            and 0 <= layer < cfg["num_hidden_layers"] and cfg["intermediate_size"] >= width
            and not cfg.get("quantization_config"), "Expected an unquantized SwiGLU decoder and valid layer")
    with safe_open(str(checkpoint), framework="pt") as f:
        for k in ROLES:
            name = f"model.layers.{layer}.mlp.{k}_proj.weight"
            require(name in f.keys() and f.get_slice(name).get_dtype() == "BF16", "Expected BF16 projections")
    with checkpoint.open("rb") as f:
        model_id = hashlib.file_digest(f, "sha256").hexdigest()
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ab = [tokenizer.encode(s, add_special_tokens=False) for s in (" A", " B")]
    require(all(len(t) == 1 for t in ab) and ab[0] != ab[1], "Need distinct one-token A/B labels")
    model, info = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, output_loading_info=True)
    require(not any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
            "Incomplete model load")
    model.eval()
    mlp = model.model.layers[layer].mlp
    layers = {k: getattr(mlp, k+"_proj") for k in ROLES}
    require(all(isinstance(v, torch.nn.Linear) and v.bias is None for v in layers.values()),
            "Expected bias-free linear projections")
    # A dense MLP is a sum of channel contributions. Slice it without changing routing.
    projections = {k: v.weight.detach() for k, v in layers.items()}
    target = dict(encoding="BF16", container="safetensors", profile="split-swiglu",
                  inner=width, hidden=cfg["hidden_size"])

    def tokenize(texts):
        batch = tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False,
                          return_token_type_ids=False)
        require(0 < batch.input_ids.shape[1] <= min(512, cfg["max_position_embeddings"]-12),
                "Prompt outside trial budget")
        return batch

    def measure(control=None):
        margins, distributions, distances = [], [], []
        changed = 0
        for i in range(start, len(prompts), 8):
            batch = tokenize(prompts[i:i+8])
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1]
            require(torch.isfinite(logits).all().item(), "Non-finite logits")
            probs = torch.softmax(logits, dim=-1)
            if control is None:
                distributions.append(probs)
            else:
                ref = control["distributions"][(i-start)//8]
                distances.extend((.5 * torch.abs(probs-ref).sum(dim=-1)).tolist())
                changed += int((probs.argmax(-1) != ref.argmax(-1)).sum())
            margins.extend((logits[:, ab[1][0]]-logits[:, ab[0][0]]).tolist())
        batch = tokenize(["Question: "+q+"\nAnswer:" for q in questions])
        result = model.generate(**batch, do_sample=False, num_beams=1, max_new_tokens=12,
                                pad_token_id=tokenizer.pad_token_id)
        generated = []
        for row in result[:, batch.input_ids.shape[1]:].tolist():
            if tokenizer.eos_token_id in row:
                row = row[:row.index(tokenizer.eos_token_id)]
            generated.append(row)
        return dict(margins=np.asarray(margins), generated=generated, distributions=distributions,
                    distances=distances, topChanges=changed,
                    empty=sum(not row for row in generated),
                    loops=sum(len(row) >= 6 and len(set(row[-6:])) == 1 for row in generated))

    with torch.inference_mode():
        collected = []
        def record(_module, inputs):
            collected.append(inputs[0][batch.attention_mask.bool()].cpu().numpy())
        hook = mlp.register_forward_pre_hook(record)
        try:
            for i in range(offset, start, 8):
                batch = tokenize(prompts[i:min(i+8, start)])
                model.model(**batch, use_cache=False)
        finally:
            hook.remove()
        rows = np.concatenate(collected)
        require(len(rows) >= 512, "Too few calibration tokens")
        x = rows[np.linspace(0, len(rows), min(4096, len(rows)), endpoint=False, dtype=int)]
        # No validation prompt enters fitting. train() needs a trailing diagnostic slice.
        split = len(x)*4//5
        energy = channel_energy({k: v.numpy() for k, v in projections.items()}, x[:split])

        def fit_slice(indices):
            original = {k+".weight": bf_encode(v.numpy()) for k, v in slice_weights(projections, indices).items()}
            receiver, base, teacher, student, *_ = train(src, raw, target, original, x, split)
            packed, attempts = stabilize(target, original, receiver, student, teacher, x, base,
                                         split, np.ones(split, bool), search=True)
            require(packed is not None and packed != original, "No eligible training blend")
            winner = next(a for a in attempts if a["selected"])
            return packed, winner

        # Freeze both edits before touching test questions. Never pick a winner on test metrics.
        fixed = torch.arange(width)
        low = torch.from_numpy(np.sort(np.argsort(energy, kind="stable")[:width]))
        first = fit_slice(fixed)
        second = fit_slice(low)
        before = measure()

        def assess(indices, fit):
            packed, winner = fit
            with temporary_edit(projections, decode(target, packed), indices):
                after = measure(before)
            distances = np.clip(after["distances"], 0, 1)
            return dict(selected=winner, restored=True,
                        editId=sha(canonical([model_id, layer, indices.tolist(), identity(target, packed)])),
                        energyShare=float(energy[indices.numpy()].sum()/energy.sum()),
                        meanTV=float(np.mean(distances)), p95TV=float(np.quantile(distances, .95)),
                        topChanges=after["topChanges"], **compare(before, after, labels[start:]))

        control = assess(fixed, first)
        result = assess(low, second)
    return dict(schema="weightlab.full-model-trial/1", modelSha256=model_id, donorId=identity(src, raw),
                modelType=cfg["model_type"], layers=len(model.model.layers), donor=src.get("repo"),
                datasetSha256=sha(cases.read_bytes()), offset=offset, calibration=count//2, trainRows=split,
                layer=layer, width=width, modelScore=None, placement="low-energy", fixedControl=control,
                scope="Dense BF16 channel trial. No MoE router. Continuations are ungraded.", **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "donor", "cases", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    for key, value in (("layer", 12), ("count", 128), ("offset", 0), ("threads", 3)):
        parser.add_argument("--"+key, type=int, default=value)
    args = parser.parse_args()
    require(not args.out.exists(), "Use a fresh report path")
    report = run(args.model, args.donor, args.cases, layer=args.layer, count=args.count,
                 offset=args.offset, threads=args.threads)
    with args.out.open("xb") as f:
        f.write(canonical(report))


if __name__ == "__main__":
    main()
