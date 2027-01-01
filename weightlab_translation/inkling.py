"""Pinned Inkling-2-Small NVFP4 donor. Retain packed, interleaved weights and original scales."""
from .storage import MiB, PINS, bind, coordinate, fetch, header, local, parse, require, sha

QUANT_SHA = "2d2079af0ae7cb990b5467ab3383a6ee01c738e1bfd712de4fe109d63dd03802"


def layout(layer):
    prefix = f"model.llm.layers.{layer}.mlp.experts."
    fields = {}
    for key, width in (("w13", 4608), ("w2", 2304)):
        fields[key+"_weight"] = ("U8", [384, 4608, width//2])
        fields[key+"_weight_scale"] = ("F8_E4M3", [384, 4608, width//16])
        fields[key+"_weight_amax"] = ("F32", [384])
        fields[key+"_weight_outer_scale_denominator"] = ("F32", [1])
    return {k: prefix+k for k in fields}, fields


def select(base, folder, layer, slot, index):
    coordinate(layer, slot)
    require(layer < 40 and slot < 384, "Inkling-2-Small needs an NVFP4 layer 0–39 and expert 0–383")
    repo, revision, config, digest = PINS["inkling"]
    file = "hf_quant_config.json"
    data = (folder/file).read_bytes() if folder else fetch(base+file, 4*MiB)[0]
    require(sha(data) == QUANT_SHA, "Inkling quantization metadata changed")
    names, fields = layout(layer)
    group = next(g for g in parse(data)["model"]["parameter_groups"] if g["compute_dtype"] == "nvfp4")
    require(group["weight_scale_format"] == "amax_denominator" and group["weight_block_shape"] == [1, 16]
            and all(names[k] in group["tensors"] for k in ("w13_weight", "w2_weight")),
            "Incompatible Inkling expert encoding")
    shards = {index[n] for n in names.values()}
    require(len(shards) == 1, "Inkling projections must share a shard")
    shard = shards.pop()
    info, meta = header(lambda a, n: local(folder/shard, a, n) if folder else fetch(base+shard, n, a))
    records = bind_slot(info, dict(shard=shard, **meta), layer, slot)
    return dict(profile="inkling", repo=repo, revision=revision, configSha256=config, indexSha256=digest,
                quantSha256=QUANT_SHA, layer=layer, slot=slot, hidden=4608, inner=2304,
                container="safetensors", encoding="NVFP4", records=records)


def validate(desc):
    names, fields = layout(desc["layer"])
    require(desc["quantSha256"] == QUANT_SHA and names == {k: v["name"] for k, v in desc["records"].items()}
            and fields == {k: (v["dtype"], v["shape"]) for k, v in desc["records"].items()},
            "Invalid fused Inkling layout")


def decode(data):
    from .quant import f32, nv_decode

    def matrix(key, width):
        scale = f32(data[key+"_weight_amax"])/f32(data[key+"_weight_outer_scale_denominator"])
        return nv_decode(data[key+"_weight"], data[key+"_weight_scale"], scale).reshape(4608, width)

    fused = matrix("w13", 4608)
    return dict(gate=fused[::2], up=fused[1::2], down=matrix("w2", 2304))


def bind_slot(info, meta, layer, slot):
    names, fields = layout(layer)
    records = bind(info, meta, names, fields)
    for record in records.values():
        if record["shape"][0] == 384:
            record["length"] //= 384
            record["offset"] += slot*record["length"]
    return records


def encode(original, weights, roles, search):
    """Restore alternating gate/up lanes and keep every receiver calibration scalar."""
    import numpy as np
    from .quant import f32, nv_encode
    result = dict(original)
    for key, role in (("w13","gate"), ("w13","up"), ("w2","down")):
        if role not in roles:
            continue
        prefix = key+"_weight"
        scale = f32(original[prefix+"_amax"])/f32(original[prefix+"_outer_scale_denominator"])
        x = weights[role]
        require(np.isfinite(x).all(), "Non-finite Inkling projection")
        scales, q = nv_encode(x, scale, search=search)
        for suffix, values in (("", q[:, ::2] | (q[:, 1::2] << 4)), ("_scale", scales)):
            name = prefix+suffix
            lanes = np.frombuffer(result[name], np.uint8).reshape(4608,-1).copy()
            target = lanes if key == "w2" else lanes[int(role == "up")::2]
            target[:] = values.reshape(target.shape)
            result[name] = lanes.tobytes()
    return result
