"""Repeatable routing experiments. Download pinned data only, never publisher code."""
import base64
from pathlib import Path
import tempfile

import numpy as np

from .identification import identify
from .storage import MiB, PINS, bind, canonical, fetch, header, parse, pinned, read_expert, require, sha

OLMO = "allenai/OLMoE-1B-7B-0924"
REV = "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
MMLU = "c30699e8356da336a370243923dbaf21066bb9fe"
SUBJECTS = ("professional_law", "professional_medicine", "prehistory",
            "elementary_mathematics", "conceptual_physics")


def checked(url, digest):
    data = fetch(url, 12*MiB)[0]
    require(sha(data) == digest, "Unexpected input digest for "+url)
    return data


def lexical(meta, inputs, gate):
    """Classify observable token forms. No task labels are assumed for individual tokens."""
    from .quant import bf_decode
    from .simulation import routes, TOP
    from .probe import ROUTER_SIZE

    repo, rev = PINS['qwen4'][:2]
    data = checked(f"https://huggingface.co/{repo}/resolve/{rev}/tiktoken.model",
                   "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315")
    require(meta["kind"] == 'single-token' and meta['layer'] == 0 and
            meta['sampleIds'] == [f'token/{i}' for i in range(len(inputs))], "Expected consecutive prefix IDs")
    rows, labels = [], []
    for i, line in enumerate(data.splitlines()[:len(inputs)]):
        text, rank = line.split()
        require(int(rank) == i, "Unexpected tokenizer rank")
        token = base64.b64decode(text, validate=True)
        if not token.isascii():
            continue
        if not token.strip().isalpha():
            label = 'Symbols, digits or mixed'
        elif token.strip()[:1].isupper():
            label = 'Initial capital'
        elif token.startswith(b' '):
            label = 'Space then lowercase'
        else:
            label = 'Other lowercase'
        rows.append(i)
        labels.append(label)
    binary = routes(inputs[rows] @ bf_decode(gate).reshape(ROUTER_SIZE).T) > 0
    report = identify(binary, labels, [meta['sampleIds'][i] for i in rows], sum(i < 4096 for i in rows),
                      model=repo, revision=rev, layer=0, top=TOP, scope="single-token")
    report.update(tokenizerSha256=sha(data), gateSha256=sha(gate), prefixSha256=meta['prefixSha256'])
    return report


def qwen():
    from .probe import probe, read_capture
    target = pinned("qwen4", 0, 0)
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)/'prefix'
        manifest = dict(target=target, baselineId='router-only/'+target['revision'])
        probe(manifest, folder, 8192)
        return lexical(*read_capture(folder, manifest))


def questions(tokenizer):
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw = checked(f"https://huggingface.co/datasets/cais/mmlu/resolve/{MMLU}/all/test-00000-of-00001.parquet",
                  "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7")
    # Exclude answers, choices and subject headings. One statistical observation per whole question.
    table = pq.read_table(pa.BufferReader(raw), columns=['subject', 'question'])
    groups = {key: [] for key in SUBJECTS}
    seen = set()
    for row in table.to_pylist():
        name, question = row['subject'], row['question'].strip()
        if name not in groups:
            continue
        uid = sha(' '.join(question.casefold().split()).encode())
        if uid in seen:
            continue
        seen.add(uid)
        tokens = tokenizer.encode(question, add_special_tokens=False).ids
        if 8 <= len(tokens) <= 128:
            groups[name].append((uid, name, tokens))
    require(all(len(rows) >= 128 for rows in groups.values()), "Insufficient distinct questions")
    train, held = [], []
    for rows in groups.values():
        rows.sort()
        train.extend(rows[:80])
        held.extend(rows[80:128])
    return train+held, len(train)


def olmo():
    """Stream embedding, attention, norms and gate up to the first expert dispatch."""
    import torch
    from tokenizers import Tokenizer
    from transformers.models.olmoe.modeling_olmoe import (
        OlmoeAttention, OlmoeConfig, OlmoeRMSNorm, OlmoeRotaryEmbedding,
    )
    base = f"https://huggingface.co/{OLMO}/resolve/{REV}/"
    cfg = OlmoeConfig.from_dict(parse(checked(base+'config.json',
        '3643aa880d2f1c9b418156269ae791c73e5612d6b6b6fde0724d927cf89b6335')))
    tokenizer = Tokenizer.from_str(checked(base+'tokenizer.json',
        'a094266ac6c4982efba277bc251349a5a6d6ad37efb39a2a90f53d8be2a40a40').decode())
    rows, split = questions(tokenizer)
    shard = 'model-00001-of-00003.safetensors'
    fields, info = header(lambda a, n: fetch(base+shard, n, a))
    require(info['headerSha256'] == '57fe0d90723cc9dd8572f2d9f67cd34a82e7b9d3a8c8fbad97dc002481490246',
            "Changed OLMoE tensor table")
    # Meta tensors have no allocated values. Strict assignment requires every learned parameter.
    with torch.device('meta'):
        attn = OlmoeAttention(cfg, layer_idx=0)
        norm = OlmoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        post = OlmoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    dims = {f'self_attn.{k}': list(v.shape) for k, v in attn.state_dict().items()}
    dims.update({'input_layernorm.weight':[2048], 'post_attention_layernorm.weight':[2048],
                 'mlp.gate.weight':[64, 2048]})
    keys = {k:'model.layers.0.'+k for k in dims}
    keys['embed'] = 'model.embed_tokens.weight'
    dims['embed'] = [50304, 2048]
    records = bind(fields, dict(shard=shard, **info), keys, {k:('BF16', v) for k, v in dims.items()})
    raw = read_expert(dict(records=records), hub_base=base)
    def tensor(name):
        return torch.frombuffer(bytearray(raw[name]), dtype=torch.bfloat16).reshape(dims[name]).float()
    attn.load_state_dict({k:tensor('self_attn.'+k) for k in attn.state_dict()}, assign=True)
    attn.eval()
    norm.load_state_dict({'weight':tensor('input_layernorm.weight')}, assign=True)
    post.load_state_dict({'weight':tensor('post_attention_layernorm.weight')}, assign=True)
    rope = OlmoeRotaryEmbedding(config=cfg)
    embedding, gate = tensor('embed'), tensor('mlp.gate.weight')
    hashes = {k:sha(v) for k, v in raw.items()}
    del raw
    rates = np.empty((len(rows), cfg.num_experts))
    order = sorted(range(len(rows)), key=lambda i:len(rows[i][2]))
    with torch.inference_mode():
        for start in range(0, len(rows), 12):
            batch = order[start:start+12]
            tokens = [torch.tensor(rows[i][2]) for i in batch]
            # Right padding cannot influence earlier positions under the causal mask.
            hidden = embedding[torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True)]
            length = hidden.shape[1]
            mask = torch.full((1, 1, length, length), -torch.inf).triu(1)
            angles = rope(hidden, torch.arange(length)[None, :])
            attention = attn(norm(hidden), attention_mask=mask, position_embeddings=angles)[0]
            logits = post(hidden+attention) @ gate.T
            require(torch.isfinite(logits).all().item(), "Invalid OLMoE router output")
            slots = logits.softmax(-1).topk(cfg.num_experts_per_tok).indices
            for i, index in enumerate(batch):
                picks = slots[i, :len(tokens[i])].flatten()
                rates[index] = torch.bincount(picks, minlength=cfg.num_experts).numpy()/len(tokens[i])
    report = identify(rates, [r[1] for r in rows], [r[0] for r in rows], split, model=OLMO,
                      revision=REV, layer=0, top=cfg.num_experts_per_tok, scope='question')
    report.update(dataset='cais/mmlu', datasetRevision=MMLU, gateSha256=hashes['mlp.gate.weight'],
                  prefixSha256=sha(canonical(hashes)))
    return report


def extract_supported(report, destination):
    """Read back one full expert per supported label. Preserve the source encoding."""
    from .artifacts import archive, identity, save
    from .selection import hub_bf16

    repo, rev = report['model'], report['revision']
    require((repo, rev) in (PINS['qwen4'][:2], (OLMO, REV)) and report['layer'] == 0
            and report['scope'] in ('single-token', 'question'), "Extraction requires a fresh pinned experiment")
    folder = Path(destination)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    saved = {}
    for group in report['groups']:
        slot = next((s['slot'] for s in group['slots'] if s['supported']), None)
        if slot is None or slot in saved:
            continue
        if repo == OLMO:
            desc, hub = hub_bf16(f'hf://{repo}@{rev}', 0, slot)
            raw = read_expert(desc, hub_base=hub)
        else:
            desc = pinned("qwen4", 0, slot)
            raw = read_expert(desc)
        path = folder/f"layer-0-expert-{slot}.moex"
        save(path, 'moex', dict(source=desc), raw)
        digest = identity(desc, raw)
        require(identity(*archive(path)) == digest, "Expert export readback failed")
        saved[slot] = dict(slot=slot, encoding=desc['encoding'], sourceId=digest, file=path.name)
    return list(saved.values())
