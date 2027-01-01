"""Bind individual SwiGLU slots by projection names and byte geometry, independent of model brand."""
import math
import re

from .storage import MiB, ROLES, bind, coordinate, layout, require

FLOATS = {"BF16": 2, "F16": 2, "F32": 4}
BLOCK = re.compile(r"^(?:(?:model|language_model|transformer|llm)\.)*layers\.(\d+)\.(mlp|block_sparse_moe|ffn|feed_forward)\.")


def slot_fields(keys, layer, slot):
    """Find a unique routed block, without guessing from equal dimensions."""
    coordinate(layer, slot)
    stems = set()
    for key in keys:
        m = BLOCK.match(key)
        if m and int(m[1]) == layer and key[m.end():].startswith(("experts.", "input_linear.", "output_linear.")):
            stems.add(m[0])
    require(len(stems) == 1, "Missing or ambiguous routed expert block at the selected layer")
    stem = stems.pop()
    require(not any(k.startswith(stem+"routed_expert_") for k in keys),
            "Shared routed adapters need a model-specific profile")
    if stem.endswith(".block_sparse_moe.") and stem+"input_linear.weight" in keys:
        names = {stem+s+".weight" for s in ("input_linear", "output_linear")}
        require({k for k in keys if k.startswith((stem+"input_linear.", stem+"output_linear.", stem+"experts."))} == names,
                "Unexpected fused expert dependencies")
        return "granite", stem, names
    packed = stem+"experts."
    split = packed+str(slot)+"."
    if any(k.startswith(split) for k in keys):
        names = {k for k in keys if k.startswith(split)}
        require(all(k[len(packed):].split(".")[0].isdigit() for k in keys if k.startswith(packed)),
                "Unexpected shared expert dependency")
        return "split", split, names
    names = {k for k in keys if k.startswith(packed)}
    require(names and not any(k[len(packed):].split(".")[0].isdigit() for k in names), "No such expert slot")
    return "packed", packed, names


def describe(fields, meta, layer, slot):
    kind, stem, names = slot_fields(fields, layer, slot)
    if kind == "split":
        projections = ("gate_proj", "up_proj", "down_proj") if stem+"gate_proj.weight" in fields else ("w1", "w3", "w2")
        first = fields.get(stem+projections[0]+".weight")
        require(first and len(first["shape"]) == 2, "Expected gate/up/down or w1/w3/w2 projections")
        inner, hidden = first["shape"]
        dtype = first["dtype"]
        if dtype == "U8":
            dtype, hidden = "NVFP4", hidden*2
        expected = layout(hidden, inner, dtype)
        mapping = dict(zip(ROLES, projections))
        wanted = {k: stem+mapping[k.split(".")[0]]+"."+k.split(".")[1] for k in expected}
        require(names == set(wanted.values()), "Missing or extra split projection dependencies")
        records = bind(fields, meta, wanted, expected)
        profile = "split-swiglu"
    else:
        if kind == "granite":
            gate = up = stem+"input_linear.weight"
            down = stem+"output_linear.weight"
        else:
            suffix = ".weight" if stem+"down_proj.weight" in fields else ""
            down = stem+"down_proj"+suffix
            if stem+"gate_up_proj"+suffix in fields:
                gate = up = stem+"gate_up_proj"+suffix
            else:
                gate, up = (stem+k+"_proj"+suffix for k in ("gate","up"))
        require(names == {gate, up, down}, "Expected packed gate/up/down or fused gate_up and down")
        require(len(fields[down]["shape"]) == 3, "Expected stacked experts with leading slot axis")
        count, hidden, inner = fields[down]["shape"]
        require(type(count) is int and slot < count <= 65536, "No such stacked slot")
        dtype = fields[down]["dtype"]
        require(dtype in FLOATS, "Unsupported packed expert codec")
        unit = FLOATS[dtype]
        expected = layout(hidden, inner, dtype)
        records = {}
        for role, key in zip(ROLES, (gate,up,down)):
            name = role+".weight"
            shape = expected[name][1]
            fused = gate == up and role != "down"
            whole = [count, shape[0]*(2 if fused else 1), shape[1]]
            record = bind(fields, meta, {name:key}, {name:(dtype, whole)})[name]
            size = math.prod(shape)*unit
            start = slot*(2 if fused else 1) + int(fused and role == "up")
            record.update(offset=record["offset"]+start*size, length=size, shape=shape, storageShape=whole)
            records[name] = record
        profile = "stacked-swiglu"
    require(all(r["length"] <= 80*MiB for r in records.values()) and
            sum(r["length"] for r in records.values()) <= 192*MiB, "Expert exceeds the patch byte budget")
    return dict(profile=profile, layer=layer, slot=slot, hidden=hidden, inner=inner,
                container="safetensors", encoding=dtype, records=records)
