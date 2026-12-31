"""Bounded Qwen4 layer-zero replay. Independent one-token prefixes, empty recurrent state."""
from pathlib import Path

import numpy as np

from .evidence import read_json
from .fit import silu
from .quant import bf_decode
from .storage import PINS, bind, canonical, fetch, header, read_expert, require, sha

PREFIX = "model.language_model.layers."
ROUTER = "mlp.gate.weight"
ROUTER_SIZE = (256, 2048)


def gate_name(layer):
    return f"{PREFIX}{layer}.{ROUTER}"


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def first_input(embedding, weights):
    """Compute only the prefix up to the first MoE, in FP32 with BF16 checkpoint weights."""
    n = len(embedding)

    def mix(streams, prefix):
        def get(key):
            return weights[prefix+"_hyper_connection."+key+".weight"]
        norm = streams / np.sqrt((streams**2).mean(-1, keepdims=True)+1e-6)
        norm = norm.reshape(n, 8192) * (1+get("hc_norm"))
        low = silu(norm @ get("input_mix_weight_down").T / 4)
        mask = sigmoid(low @ get("input_mix_weight_up").T)
        inject = 2*sigmoid(norm @ get("block_inject_weight").T/4)
        return (norm*mask).reshape(n, 4, 2048).mean(1), inject

    streams = np.broadcast_to(embedding[:, None, :], (n, 4, 2048))
    x, inject = mix(streams, "attn")

    def attn(key):
        return weights["linear_attn."+key+".weight"]

    # At position zero the causal convolution has just its final tap. The
    # delta rule reduces to beta * value * dot(normalized q, normalized k).
    qkv = silu((x @ attn("in_proj_qkv").T)*attn("conv1d")[:, 0, -1])
    q, k, v = np.split(qkv.reshape(n, 64, 128), [16, 32], axis=1)

    def unit(t):
        return t / np.sqrt(np.sum(t*t, axis=-1, keepdims=True)+1e-6)

    score = np.sum(unit(q)*unit(k), axis=-1).repeat(2, axis=1) / np.sqrt(np.float32(128))
    v = v*(score*sigmoid(x @ attn("in_proj_b").T))[:, :, None]
    v = v/np.sqrt((v*v).mean(-1, keepdims=True)+1e-6)*attn("norm")
    out = (v.reshape(n, -1)*silu(x @ attn("in_proj_z").T)) @ attn("out_proj").T
    return mix(streams+inject[:, :, None]*out[:, None, :], "mlp")[0]


def capture(path, manifest, inputs, gate, ids, split, *, kind, focus=None, digest=None):
    """Save receiver inputs for reuse across simulations, before the target router."""
    t = manifest["target"]
    require(t["profile"] == "qwen4" and kind in ("single-token", "forward"), "Expected Qwen4 capture")
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = np.asarray(inputs, dtype="<f4")
    np.save(path/"inputs.npy", data, allow_pickle=False)
    (path/"gate.bf16").write_bytes(gate)
    info = dict(schema="weightlab.router-inputs/1", baselineId=manifest["baselineId"], kind=kind,
                layer=t["layer"], split=split, sampleIds=ids, focus=focus, inputsSha256=sha(data.tobytes()),
                gateSha256=sha(gate), prefixSha256=digest)
    (path/"router.json").write_bytes(canonical(info))
    read_capture(path, manifest)
    return dict(samples=len(ids), gateSha256=sha(gate), inputsSha256=info["inputsSha256"], kind=kind)


def read_capture(path, manifest):
    path = Path(path)
    meta = read_json(path/"router.json")
    ids, split = meta["sampleIds"], meta["split"]
    n = len(ids)
    require(meta["schema"] == "weightlab.router-inputs/1" and meta["kind"] in ("forward", "single-token")
            and meta["baselineId"] == manifest["baselineId"] and meta["layer"] == manifest["target"]["layer"]
            and manifest["target"]["profile"] == "qwen4", "Wrong receiver, slot or capture profile")
    require(type(split) is int and 128 <= split <= n-128 and n <= 8192 and isinstance(ids, list)
            and all(isinstance(i, str) and i for i in ids) and n == len(set(ids)),
            "Need disjoint training and holdout inputs, 128 or more each")
    focus = meta["focus"]
    require(focus is None or (meta["kind"] == "forward" and isinstance(focus, list) and len(focus) == n
            and all(type(v) is bool for v in focus)), "Expected one task/control label per real prompt")
    require((path/"inputs.npy").stat().st_size <= n*8192+4096 and
            (path/"gate.bf16").stat().st_size == 256*4096, "Invalid capture size")
    x = np.load(path/"inputs.npy", mmap_mode="r", allow_pickle=False)
    gate = (path/"gate.bf16").read_bytes()
    require(x.shape == (n, 2048) and x.dtype == "<f4" and np.isfinite(x).all() and
            sha(x.tobytes()) == meta["inputsSha256"] and sha(gate) == meta["gateSha256"]
            and np.isfinite(bf_decode(gate)).all(), "Damaged router capture")
    return meta, x, gate


def expanded_indices():
    """Add 2,048 training tokens without moving any original test token into training."""
    return np.r_[0:4096, 6144:8192, 4096:6144]


def probe(manifest, path, count, *, start_token=0, expanded=False):
    t = manifest["target"]
    require(t["profile"] == "qwen4" and t["layer"] == 0 and type(count) is int and 512 <= count <= 8192,
            "Probe requires Qwen4 layer 0 and 512–8192 token IDs")
    require(type(start_token) is int and 0 <= start_token <= 248320-count, "Token range outside Qwen4 vocabulary")
    require(not expanded or (count == 8192 and start_token == 0), "Expanded probe needs token IDs 0–8191")
    record = t["records"]["gate.weight"]
    repo, rev, *_ = PINS["qwen4"]
    shard = record["shard"]
    require(shard == "model-00006-of-00011.safetensors", "Unexpected layer-zero shard")
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{shard}"
    fields, meta = header(lambda a, n: fetch(url, n, a))
    require(all(record[k] == v for k, v in meta.items()), "Receiver header changed")
    dims = {"linear_attn."+k+".weight": v for k, v in {
        "conv1d": [8192, 1, 4], "in_proj_qkv": [8192, 2048], "in_proj_b": [32, 2048],
        "in_proj_z": [4096, 2048], "norm": [128], "out_proj": [2048, 4096]}.items()}
    for block in ("mlp", "attn"):
        for k, v in {"hc_norm": [8192], "block_inject_weight": [4, 8192],
                     "input_mix_weight_down": [256, 8192], "input_mix_weight_up": [8192, 256]}.items():
            dims[block+"_hyper_connection."+k+".weight"] = v
    dims[ROUTER] = list(ROUTER_SIZE)
    wanted = {k: PREFIX+"0."+k for k in dims}
    wanted["embed"] = "model.language_model.embed_tokens.weight"
    dims["embed"] = [248320, 2048]
    records = bind(fields, dict(shard=shard, **meta), wanted, {k: ("BF16", v) for k, v in dims.items()})
    records["embed"]["offset"] += start_token*4096
    records["embed"]["length"] = count*4096
    raw = read_expert(dict(profile="qwen4", records=records))
    digest = sha(canonical({k: sha(v) for k, v in raw.items()}))
    embeddings = bf_decode(raw.pop("embed")).reshape(count, 2048)
    gate = raw.pop(ROUTER)
    weights = {k: bf_decode(v).reshape(dims[k]) for k, v in raw.items()}
    inputs = np.vstack([first_input(embeddings[i:i+256], weights) for i in range(0, count, 256)])
    order = expanded_indices() if expanded else np.arange(count)
    return capture(path, manifest, inputs[order], gate, [f"token/{start_token+i}" for i in order],
                   6144 if expanded else count*2//3, kind="single-token", digest=digest)
