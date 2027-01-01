"""Shared profile lookup and metadata for translation and Expert Zero."""
from pathlib import Path

from .storage import bf16, gguf, pinned, require


def select(name, layer, slot, folder):
    if name in ("deepseek", "kimi", "qwen4", "inkling"):
        return pinned(name, layer, slot, folder), folder
    require(not folder, "For custom files use the path as the model name instead of a preset directory")
    if name in HUB_MODELS:
        name = HUB_MODELS[name]
    if name.startswith("hf://"):
        return hub_bf16(name, layer, slot)
    path = Path(name)
    if path.is_dir():
        return local_folder(path, layer, slot), path
    require(path.is_file(), "Provide an existing checkpoint or a supported Hub profile")
    return (gguf if path.suffix.lower() == ".gguf" else bf16)(path, layer, slot), path


def metadata(desc):
    records = desc["records"]
    return {**{k: v for k, v in desc.items() if k != "records"},
            "bytes": sum(r["length"] for r in records.values()),
            "shards": sorted({r["shard"] for r in records.values()})}


HUB_MODELS = {
    "granite": "hf://ibm-granite/granite-3.1-1b-a400m-instruct@0da7a48b0276d500ce5922fd2b33944091fc6c09",
    "olmoe": "hf://allenai/OLMoE-1B-7B-0924@6d84c48581ece794365f2b8e9cfb043c68ade9c5",
}


def indexed(index, read, layer, slot):
    import re
    from .layouts import describe, slot_fields
    from .storage import header
    _, _, names = slot_fields(index, layer, slot)
    shards = {index[n] for n in names}
    require(len(shards) == 1, "The selected expert must reside in one checkpoint shard")
    shard = shards.pop()
    require(re.fullmatch(r"[\w.-]+\.safetensors", shard), "Invalid SafeTensors shard name")
    fields, info = header(lambda a,n: read(shard,a,n))
    result = describe(fields, dict(shard=shard, **info), layer, slot)
    require({v["name"] for v in result["records"].values()} == names, "Shard/index conflict")
    return result


def local_folder(path, layer, slot):
    from .storage import local, parse, MiB
    idx = path/"model.safetensors.index.json"
    if not idx.exists():
        return bf16(path/"model.safetensors", layer, slot)
    require(idx.stat().st_size <= 160*MiB, "Oversized checkpoint index")
    return indexed(parse(idx.read_bytes())["weight_map"], lambda s,a,n:local(path/s,a,n), layer, slot)


def hub_bf16(spec, layer, slot):
    """Resolve a pinned public checkpoint using only metadata and byte ranges."""
    import re
    import urllib.error
    from .storage import MiB, coordinate, fetch, parse, sha
    coordinate(layer, slot)
    match = re.fullmatch(r"hf://([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)@([0-9a-f]{40})", spec)
    require(match, "Use hf://owner/model@40-character-commit")
    repo, rev = match.groups()
    base = f"https://huggingface.co/{repo}/resolve/{rev}/"
    config = fetch(base+"config.json", 4*MiB)[0]
    cfg = parse(config)
    c = cfg.get("text_config", cfg)
    require(c.get("hidden_act") in ("silu", "swish") and not c.get("mlp_bias")
            and not c.get("routed_expert_hidden_size"), "Need a bias-free SwiGLU checkpoint")
    count = c.get("num_experts", c.get("n_routed_experts", c.get("num_local_experts", 0)))
    require(layer < c["num_hidden_layers"] and slot < count, "No such layer or slot")
    try:
        data = fetch(base+"model.safetensors.index.json", 160*MiB)[0]
        index = parse(data)["weight_map"]
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        from .storage import header
        from .layouts import describe
        fields, meta = header(lambda a,n:fetch(base+"model.safetensors", n, a))
        result = describe(fields, dict(shard="model.safetensors", **meta), layer, slot)
    else:
        result = indexed(index, lambda s,a,n:fetch(base+s,n,a), layer, slot)
        result["indexSha256"] = sha(data)
    require((result["hidden"],result["inner"]) == (c["hidden_size"],c.get("moe_intermediate_size",c.get("intermediate_size"))),
            "Checkpoint dimensions disagree with the configuration")
    require(result["encoding"] == "NVFP4" or not (c.get("quantization_config") or cfg.get("quantization_config")),
            "Unexpected quantization configuration")
    result.update(repo=repo, revision=rev, configSha256=sha(config))
    return result, base
