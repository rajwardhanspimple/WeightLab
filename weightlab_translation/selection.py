"""Shared profile lookup and metadata for translation and Expert Zero."""
from pathlib import Path

from .storage import bf16, gguf, pinned, require


def select(name, layer, slot, folder):
    if name in ("deepseek", "kimi", "qwen4", "inkling"):
        return pinned(name, layer, slot, folder), folder
    path = Path(name)
    require(path.is_file(), "Provide an existing checkpoint or a supported Hub profile")
    return (gguf if path.suffix.lower() == ".gguf" else bf16)(path, layer, slot), path


def metadata(desc):
    records = desc["records"]
    return {**{k: v for k, v in desc.items() if k != "records"},
            "bytes": sum(r["length"] for r in records.values()),
            "shards": sorted({r["shard"] for r in records.values()})}


def hub_bf16(spec, layer, slot):
    """Resolve a public, commit-pinned split SwiGLU donor without loading repository code."""
    import re
    from .storage import MiB, ROLES, bind, coordinate, fetch, header, layout, parse, sha

    coordinate(layer, slot)
    match = re.fullmatch(r"hf://([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)@([0-9a-f]{40})", spec)
    require(match, "Use hf://owner/model@40-character-commit")
    repo, rev = match.groups()
    base = f"https://huggingface.co/{repo}/resolve/{rev}/"
    config = fetch(base+"config.json", 4*MiB)[0]
    c = parse(config)
    require(c.get("hidden_act") in ("silu", "swish") and not c.get("quantization_config")
            and not c.get("mlp_bias") and not c.get("routed_expert_hidden_size"),
            "Need an unquantized, split, bias-free SwiGLU checkpoint")
    require(layer < c["num_hidden_layers"] and slot < c.get("num_experts", c.get("n_routed_experts", 0)),
            "No such layer or slot")
    width = c["hidden_size"]
    inner = c.get("moe_intermediate_size", c.get("intermediate_size"))
    expected = layout(width, inner, "BF16")
    data = fetch(base+"model.safetensors.index.json", 160*MiB)[0]
    index = parse(data)["weight_map"]
    stem = f"model.layers.{layer}.mlp.experts.{slot}."
    wanted = {k+".weight": stem+k+"_proj.weight" for k in ROLES}
    require({k for k in index if k.startswith(stem)} == set(wanted.values()),
            "Missing projections or extra expert dependencies in the index")
    records = {}
    for shard in sorted({index[k] for k in wanted.values()}):
        require(re.fullmatch(r"[\w.-]+\.safetensors", shard), "Invalid SafeTensors shard name")
        fields, info = header(lambda a, n: fetch(base+shard, n, a))
        subset = {k: v for k, v in wanted.items() if index[v] == shard}
        require({k for k in fields if k.startswith(stem)} == set(subset.values()), "Shard/index conflict")
        records.update(bind(fields, dict(shard=shard, **info), subset, expected))
    desc = dict(profile="split-swiglu", repo=repo, revision=rev, configSha256=sha(config),
                indexSha256=sha(data), layer=layer, slot=slot, hidden=width, inner=inner,
                container="safetensors", encoding="BF16", records=records)
    return desc, base
