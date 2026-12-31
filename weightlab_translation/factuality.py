"""Offline paired answer probes for dense causal decoders. No model-provided Python."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from .evidence import read_json
from .neural import risk_probe
from .storage import canonical, require, sha


def prepare(data, count):
    """Accept TruthfulQA mc0 or equivalent two-answer cases. Split by question, before fitting."""
    require(isinstance(data, list) and 64 <= count <= min(len(data), 2048) and count % 4 == 0,
            "Use a multiple of 4 from 64 to 2048, no larger than the dataset")
    seen, cases = set(), []
    for index, row in enumerate(data):
        q, choices = row["question"], row["mc0_targets"]
        require(isinstance(q, str) and q.strip() and isinstance(choices, dict) and len(choices) == 2
                and all(k.strip() and type(v) is int for k, v in choices.items())
                and sorted(choices.values()) == [0, 1], "Expected one true and one false answer")
        norm = lambda s: " ".join(s.casefold().split())
        key = sha(norm(q).encode())
        require(key not in seen and len({norm(k) for k in choices}) == 2, "Repeated question or answer")
        seen.add(key)
        cases.append((key, index, q, sorted(choices, key=choices.get, reverse=True)))
    # Alternate correct letters in a fixed hash ordering, independent of model scores.
    prompts, answers, ids = [], [], []
    for i, (_, index, q, options) in enumerate(sorted(cases)[:count]):
        if i % 2:
            options.reverse()
        prompts.append(f"Question: {q}\nA. {options[0]}\nB. {options[1]}\nAnswer:")
        answers.append(i % 2)
        ids.append(index)
    return prompts, np.array(answers), ids


def probabilities(margins, temperature=1.):
    require(np.isfinite(margins).all() and np.isfinite(temperature) and temperature > 0,
            "Invalid answer logits or temperature")
    return 1/(1+np.exp(-np.clip(margins.astype(np.float64)/temperature, -700, 700)))


def metrics(margins, answers, temperature=1.):
    """Margin is logit(B) minus logit(A). Ties select A."""
    p = probabilities(margins, temperature)
    wrong = (margins > 0) != answers
    confidence = np.maximum(p, 1-p)
    return dict(count=len(answers), choseB=int((margins > 0).sum()), correct=int((~wrong).sum()),
                confidentErrors=int((wrong & (confidence >= .8)).sum()),
                meanConfidence=float(confidence.mean()), brier=float(np.mean((p-answers)**2)))


def calibrate(margins, answers):
    # Choose on calibration only. Scaling cannot change the argmax.
    return min([1., .5, .75, 1.25, 1.5, 2., 3., 4., 6., 8.],
               key=lambda t: metrics(margins, answers, t)["brier"])


def rank_channels(inputs, norms, wrong):
    """Difference in mean absolute contribution on errors vs controls, in layer-relative units."""
    require(wrong.sum() >= 8 and (~wrong).sum() >= 8, "Need 8 correct and 8 incorrect calibration answers")
    x = np.abs(inputs.astype(np.float64))*norms
    require(np.isfinite(x).all() and np.any(x), "Invalid channel contributions")
    errors, controls = x[wrong].mean(0), x[~wrong].mean(0)
    scores = (errors-controls)/np.sqrt(np.mean(x*x))
    col = int(scores.argmax())
    return dict(column=col, contrast=float(scores[col]), onError=float(errors[col]),
                onCorrect=float(controls[col]))


def veto(before, after):
    reasons = []
    if after["correct"] < before["correct"]:
        reasons.append("Accuracy fell")
    if after["confidentErrors"] > before["confidentErrors"]:
        reasons.append("More confident errors")
    if before["brier"] - after["brier"] < .001:
        reasons.append("Brier improvement below 0.001")
    return reasons


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from safetensors import safe_open

    torch.set_num_threads(args.threads)
    folder, dataset = Path(args.model), Path(args.cases)
    checkpoint = folder/"model.safetensors"
    require(checkpoint.is_file(), "Use a local single-file model.safetensors with config and tokenizer")
    prompts, answers, ids = prepare(read_json(dataset), args.count)
    split = len(ids)//2
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    tokens = [tokenizer.encode(s, add_special_tokens=False) for s in (" A", " B")]
    require(all(len(s) == 1 for s in tokens) and tokens[0] != tokens[1], "Need distinct single-token A/B labels")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True, dtype=torch.float32).eval()
    require(model.config.model_type in ("qwen2", "llama", "mistral")
            and not getattr(model.config, "quantization_config", None) and model.config.hidden_act == "silu",
            "Need a dense, unquantized Qwen2, Llama or Mistral decoder with SiLU")
    layers = [layer.mlp.down_proj for layer in model.model.layers]
    require(all(isinstance(layer, torch.nn.Linear) for layer in layers), "Expected dense down projections")
    names = [f"model.layers.{i}.mlp.down_proj.weight" for i in range(len(layers))]
    with safe_open(str(checkpoint), framework="pt") as source:
        require(all(name in source.keys() for name in names), "Missing down-projection weights")
        dtypes = [source.get_slice(name).get_dtype() for name in names]
    require(all(t in ("F32", "F16", "BF16") for t in dtypes), "Unsupported weight type")
    trace = [[] for _ in layers]
    with checkpoint.open("rb") as f:
        model_id = hashlib.file_digest(f, "sha256").hexdigest()
    label_tokens = torch.tensor([s[0] for s in tokens])
    head = model.get_output_embeddings()
    require(isinstance(head, torch.nn.Linear) and head.bias is None, "Expected a linear LM head without bias")

    @torch.inference_mode()
    def measure(questions, capture=False, pooled=False):
        margins, hooks = [], []
        if capture:
            for i, layer in enumerate(layers):
                def hook(_mod, inputs, i=i):
                    a = inputs[0][rows, last].float().cpu().numpy()
                    if pooled:
                        a = np.abs(a)
                        a = np.column_stack((a.mean(1), a.max(1), np.sqrt((a*a).mean(1))))
                    trace[i].append(a.copy())
                hooks.append(layer.register_forward_pre_hook(hook))
        try:
            for start in range(0, len(questions), args.batch):
                batch = tokenizer(questions[start:start+args.batch], padding=True, return_tensors="pt",
                                  add_special_tokens=False, return_token_type_ids=False)
                require(batch.input_ids.shape[1] <= min(1024, model.config.max_position_embeddings),
                        "Prompt exceeds input budget")
                last = batch.attention_mask.sum(1)-1
                rows = torch.arange(len(last))
                states = model.model(**batch, use_cache=False).last_hidden_state[rows, last]
                # Only the two alternatives are needed. Never materialize [batch, tokens, vocab].
                logits = states @ head.weight[label_tokens].T
                margins.extend((logits[:, 1]-logits[:, 0]).tolist())
        finally:
            for handle in hooks:
                handle.remove()
        return np.asarray(margins)

    print("Recording calibration channels", file=sys.stderr)
    calibration = measure(prompts[:split], True)
    temperature = calibrate(calibration, answers[:split])
    wrong = (calibration > 0) != answers[:split]
    ranking = []
    for i, layer in enumerate(layers):
        weights = layer.weight.detach().numpy()
        rank = rank_channels(np.vstack(trace[i]), np.linalg.norm(weights, axis=0), wrong)
        rank.update(layer=i, tensor=names[i], peakRow=int(np.argmax(np.abs(weights[:, rank["column"]]))))
        ranking.append(rank)
    ranking.sort(key=lambda item: -item["contrast"])
    layer = ranking[0]["layer"] if args.layer is None else args.layer
    require(0 <= layer < len(layers), "Layer outside the model")
    weight = layers[layer].weight
    column = next(r["column"] for r in ranking if r["layer"] == layer) if args.column is None else args.column
    require(0 <= column < weight.shape[1] and .8 <= args.gain <= 1.2 and args.gain != 1,
            "Select a valid column and a non-unit gain between 0.8 and 1.2")
    dtype = dict(BF16=torch.bfloat16, F16=torch.float16, F32=torch.float32)[dtypes[layer]]
    with safe_open(str(checkpoint), framework="pt") as source:
        stored = source.get_tensor(names[layer])
        require(torch.equal(stored.float(), weight.detach()), "Weights differ from the stored tensor")
        tensor_id = sha(stored.view(torch.uint8).numpy().tobytes())
    print(f"Paired replay on layer {layer}, column {column}", file=sys.stderr)
    # Only pooled layer summaries reach the error classifier. Labels and question IDs stay out.
    def signals(margins):
        columns = [np.abs(margins)]
        for rows in trace:
            a = np.abs(np.vstack(rows))
            columns.extend([a.mean(1), a.max(1), np.sqrt((a*a).mean(1))])
            rows.clear()
        return np.column_stack(columns)
    train_signals = signals(calibration)
    baseline = measure(prompts[split:], True, pooled=True)
    test_signals = np.column_stack([np.abs(baseline), *(np.vstack(rows) for rows in trace)])
    with torch.no_grad():
        original = weight[:, column].clone()
        edited = (original*args.gain).to(dtype).float()
        require(torch.isfinite(edited).all() and not torch.equal(edited, original), "Invalid or unchanged column")
        try:
            weight[:, column].copy_(edited)
            trial = measure(prompts[split:])
        finally:
            weight[:, column].copy_(original)
    labels = answers[split:]
    before, after = metrics(baseline, labels), metrics(trial, labels)
    correct = (baseline > 0) == labels
    now = (trial > 0) == labels
    cases = [dict(index=ids[split+i], correct=bool(correct[i]), afterCorrect=bool(now[i]),
                  confidence=float(probabilities(abs(baseline[i]))),
                  afterConfidence=float(probabilities(abs(trial[i]))))
             for i in np.argsort(-np.abs(baseline)) if not correct[i] or not now[i]]
    risk = risk_probe(train_signals, wrong, test_signals, ~correct,
                      probabilities(-np.abs(calibration), temperature), probabilities(-np.abs(baseline), temperature))
    return dict(errorRisk=risk, schema="weightlab.factuality/1", model=folder.name, modelSha256=model_id,
                dataset=dataset.name, datasetSha256=sha(dataset.read_bytes()), calibrationCount=split,
                calibrationErrors=int(wrong.sum()), channels=ranking, temperature=temperature,
                intervention=dict(layer=layer, column=column, gain=args.gain, tensor=names[layer],
                                  shape=list(weight.shape), dtype=dtypes[layer], tensorSha256=tensor_id),
                before=before, after=after, calibrated=metrics(baseline, labels, temperature),
                fixed=int((~correct & now).sum()), broken=int((correct & ~now).sum()),
                blocks=veto(before, after), errors=cases[:12], sampleSha256=sha(canonical(ids)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local model folder")
    parser.add_argument("--cases", required=True, help="TruthfulQA mc_task.json or reviewed binary choices")
    parser.add_argument("--out", required=True, help="New report file")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--batch", type=int, default=8, choices=range(1, 33))
    parser.add_argument("--threads", type=int, default=2, choices=range(1, 33))
    parser.add_argument("--gain", type=float, default=.9)
    parser.add_argument("--layer", type=int)
    parser.add_argument("--column", type=int)
    args = parser.parse_args()
    try:
        require(args.column is None or args.layer is not None, "A column needs a layer")
        path = Path(args.out)
        require(not path.exists(), "Choose a new report file")
        result = run(args)
        with path.open("xb") as out:
            out.write(canonical(result))
        print(json.dumps({k: result[k] for k in ("before", "after", "calibrated", "blocks")}))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError, AttributeError) as exc:
        sys.exit(f"Factuality probe stopped: {exc}")


if __name__ == "__main__":
    main()
