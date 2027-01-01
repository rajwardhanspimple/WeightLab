"""Frozen first-router inputs for two verified BF16 single-token decoder layouts."""
import numpy as np

from .quant import bf_decode
from .selection import HUB_MODELS
from .storage import bind, canonical, fetch, header, read_expert, require, sha

# Only these exact revisions have a checked attention equation and tensor table.
TABLES = {
    "granite": "89333ff7788534362bf2c05258c8d2f714d2e079c480281362c86cf042dd04fb",
    "olmoe": "57fe0d90723cc9dd8572f2d9f67cd34a82e7b9d3a8c8fbad97dc002481490246",
}


def prefix_inputs(name, target):
    spec = HUB_MODELS[name]
    repo, revision = spec[5:].split("@")
    require(target["repo"] == repo and target["revision"] == revision and target["layer"] == 0,
            "Automatic routing requires the pinned layer-zero receiver")
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    shard = next(iter(target["records"].values()))["shard"]
    fields, meta = header(lambda a,n: fetch(base+shard,n,a))
    require(meta["headerSha256"] == TABLES[name], "First-layer tensor table changed")
    granite = name == "granite"
    width, heads, groups, slots, vocab = (1024,16,8,32,49155) if granite else (2048,16,16,64,50304)
    router = "block_sparse_moe.router.layer" if granite else "mlp.gate"
    dims = {"input_layernorm":[width], "post_attention_layernorm":[width],
            "self_attn.v_proj":[width*groups//heads,width], "self_attn.o_proj":[width,width],
            router:[slots,width], "embed":[vocab,width]}
    wanted = {k:"model.layers.0."+k+".weight" for k in dims}
    wanted["embed"] = "model.embed_tokens.weight"
    records = bind(fields,dict(shard=shard,**meta),wanted,{k:("BF16",d) for k,d in dims.items()})
    count, boundary = 8192, 6144
    records["embed"]["length"] = count*width*2
    dims["embed"] = [count,width]
    raw = read_expert(dict(records=records), hub_base=base)
    weights = {k:bf_decode(v).reshape(dims[k]) for k,v in raw.items()}
    require(all(np.isfinite(v).all() for v in weights.values()), "Invalid receiver prefix")
    def norm(x, key):
        return x/np.sqrt((x*x).mean(axis=1,keepdims=True)+(1e-6 if granite else 1e-5))*weights[key]

    # With exactly one causal key and empty KV cache each attention head
    # returns its value. Repeat grouped values before the output projection.
    x = weights["embed"] * (12. if granite else 1.)
    value = norm(x,"input_layernorm") @ weights["self_attn.v_proj"].T
    if groups != heads:
        value = np.repeat(value.reshape(count,groups,-1),heads//groups,axis=1).reshape(count,width)
    x = norm(x+(value @ weights["self_attn.o_proj"].T)*(.22 if granite else 1.),"post_attention_layernorm")
    logits = x @ weights[router].T
    require(np.isfinite(logits).all(), "Invalid first-router logits")
    top = np.argsort(-logits,axis=1,kind="stable")[:,:8]
    return x, top, boundary, {k:sha(v) for k,v in raw.items()}


def routed_prefix(name, target):
    x, top, boundary, hashes = prefix_inputs(name, target)
    count = len(x)
    ids = np.flatnonzero((top == target["slot"]).any(axis=1))
    split = int((ids<boundary).sum())
    require(split >= 64 and len(ids)-split >= 32, "Too few routed inputs. Provide paired --traces for this slot.")
    digest = sha(canonical([TABLES[name],ids.tolist(),hashes]))
    return x[ids], split, dict(kind="routed-prefix",captureSha256=digest,
                               prefix=dict(tokens=count,trainTokens=boundary,top=8,slot=target["slot"]))
