"""Read only a selected expert, preserving the evidence needed to rebind a slot."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

MiB = 1024 * 1024
ROLES = ("gate", "up", "down")
# Immutable publisher metadata. Never use UI presets or sampled tensors as a layout witness.
PINS = {
    "inkling": ("thinkingmachines/Inkling-2-Small", "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
                "58211cb34baf5e71ef4cc12c2f17466775a0bfb2c23d5abae9ecc3bd44f770fb",
                "380049228e9932948bcb1e45b99834d2153fce4dc85df6d5eeeb74a92cbc0bb4"),
    "deepseek": ("nvidia/DeepSeek-V4.1-Flash-NVFP4", "c48dca0146b56d64c8116dbb6fcace8b7cc835f8",
                 "fbb1660e71f4d05dad68aa1849188791a1e80a8b1d2a031ce543ff24c65a448e",
                 "050c4552828f5a7160823fab529d0fa7a8c02651d1e8c9d85eed20017357faa0"),
    "kimi": ("nvidia/Kimi-K3.1-Pro-NVFP4", "3af0462972c9cc07e5ba6e0867b44f961ce95e9b",
             "6d7ff62e6a718f68b5f58e502fc1d895f9d17199a9dbfb610061b8adae28d269",
             "7683798df20edf332fe733d2c6cfea2ab81ce6962a54effc42609ed8e1c251ac"),
    "qwen4": ("RadixArk/Qwen4-35B-A3B-NVFP4", "b5e5f103d0413640b83981af5b9cb932fd0e6d53",
              "a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7",
              "d9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique(items):
    values = dict(items)
    require(len(values) == len(items), "Duplicate JSON key")
    return values


def parse(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def coordinate(layer, slot):
    require(all(type(x) is int and 0 <= x < 65536 for x in (layer, slot)), "Invalid layer or slot")


class HubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urllib.parse.urlsplit(newurl)
        require(url.scheme == "https" and not url.username and not url.password and not url.port and
                (url.hostname == "huggingface.co" or (url.hostname or "").endswith((".hf.co", ".huggingface.co"))),
                "Unexpected Hub redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, limit, start=None):
    headers = {"Accept-Encoding": "identity", "User-Agent": "WeightLab/ExpertTranslation"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{start+limit-1}"
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.build_opener(HubRedirect).open(request, timeout=60) as response:
                total = None
                if start is not None:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    require(response.status == 206 and match and int(match[1]) == start and
                            int(match[2])+1 == start+limit <= int(match[3]), "Expected exact HTTP 206 range")
                    total = int(match[3])
                data = response.read(limit+1)
                if start is not None and len(data) < limit:
                    raise OSError("Short Hub range")
                require(len(data) <= limit, "Incorrect response length")
                return data, total
        except OSError as exc:
            if attempt == 2 or (isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 502, 503, 504)):
                raise
            time.sleep(2**attempt)


def local(path, start, size):
    with Path(path).open("rb") as file:
        file.seek(start)
        data = file.read(size)
        require(len(data) == size, "Short checkpoint read")
        return data, Path(path).stat().st_size


def header(read):
    prefix, size = read(0, 8)
    n, = struct.unpack("<Q", prefix)
    require(2 <= n <= min(100*MiB, size-8), "Unsafe SafeTensors header length")
    body, size2 = read(8, n)
    require(size == size2 and body.startswith(b"{"), "Invalid SafeTensors header")
    fields = parse(body)
    ranges = []
    for key, item in fields.items():
        if key != "__metadata__":
            a, b = item["data_offsets"]
            require(type(a) is type(b) is int and 0 <= a <= b <= size-n-8, "Invalid tensor offsets")
            ranges.append((a, b))
    cursor = 0
    for a, b in sorted(ranges):
        require(a == cursor, "Overlapping or unclaimed SafeTensors bytes")
        cursor = b
    require(cursor == size-n-8, "Unclaimed trailing bytes")
    return fields, dict(size=size, headerBytes=n+8, headerSha256=sha(prefix+body))


def names(profile, layer, slot):
    coordinate(layer, slot)
    stem = {"deepseek": f"layers.{layer}.ffn.",
            "kimi": f"language_model.model.layers.{layer}.block_sparse_moe.",
            "qwen4": f"model.language_model.layers.{layer}.mlp."}[profile]
    roles = ("gate_proj", "up_proj", "down_proj") if profile == "qwen4" else ("w1", "w3", "w2")
    result = {role+"."+suffix: f"{stem}experts.{slot}.{name}.{suffix}"
              for role, name in zip(ROLES, roles)
              for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale")}
    if profile == "kimi":
        for role in ("down_proj", "up_proj", "norm"):
            result["adapter."+role] = stem+"routed_expert_"+role+".weight"
    return result


def layout(hidden, inner, encoding, kimi=False):
    require(all(type(x) is int and 0 < x <= 32768 for x in (hidden, inner)) and
            hidden*inner <= 32*MiB, "Unsupported expert dimensions")
    result = {}
    for role in ROLES:
        m, n = (hidden, inner) if role == "down" else (inner, hidden)
        if encoding == "NVFP4":
            require(n % 16 == 0, "An NVFP4 group crosses a row boundary")
            result[role+".weight"] = ("U8", [m, n//2])
            result[role+".weight_scale"] = ("F8_E4M3", [m, n//16])
            for suffix in ("input_scale", "weight_scale_2"):
                result[role+"."+suffix] = ("F32", [])
        else:
            require(encoding == "BF16", "Unsupported SafeTensors encoding")
            result[role+".weight"] = ("BF16", [m, n])
    if kimi:
        result.update({"adapter.down_proj": ("BF16", [3584, 7168]),
                       "adapter.up_proj": ("BF16", [7168, 3584]),
                       "adapter.norm": ("BF16", [3584])})
    return result


def bind(fields, meta, wanted, expected):
    records = {}
    for role, name in wanted.items():
        require(name in fields, f"Missing {name}")
        t = fields[name]
        dtype, shape = expected[role]
        a, b = t["data_offsets"]
        require(t["dtype"] == dtype and t["shape"] == shape and
                all(type(x) is int for x in t["shape"]) and
                b-a == math.prod(shape)*{"U8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2}[dtype],
                f"Incorrect physical layout for {name}")
        records[role] = dict(name=name, dtype=dtype, shape=shape, offset=meta["headerBytes"]+a,
                             length=b-a, **meta)
    return records


def pinned(profile, layer, slot, folder=None):
    repo, revision, config_hash, index_hash = PINS[profile]
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    folder = Path(folder) if folder else None

    def metadata(file, digest, limit):
        if folder:
            require((folder/file).stat().st_size <= limit, "Metadata too large")
        data = (folder/file).read_bytes() if folder else fetch(base+file, limit)[0]
        require(sha(data) == digest, f"{file} does not match {revision}")
        return parse(data)

    cfg = metadata("config.json", config_hash, 4*MiB)
    c = cfg.get("text_config", cfg)
    if profile == "inkling":
        from .inkling import select
        index = metadata("model.safetensors.index.json", index_hash, 4*MiB)["weight_map"]
        return select(base, folder, layer, slot, index)
    wanted = names(profile, layer, slot)
    require(c.get("first_k_dense_replace", 0) <= layer < c["num_hidden_layers"] and
            slot < c.get("num_experts", c.get("n_routed_experts")), "No such routed expert")
    hidden = c.get("routed_expert_hidden_size", c["hidden_size"])
    inner = c["moe_intermediate_size"]
    expected = layout(hidden, inner, "NVFP4", profile == "kimi")
    index = metadata("model.safetensors.index.json", index_hash, 160*MiB)["weight_map"]
    files = {}
    for role, name in wanted.items():
        shard = index.get(name, "")
        require(re.fullmatch(r"[\w.-]+\.safetensors", shard), f"Missing indexed dependency {name}")
        files.setdefault(shard, {})[role] = name
    del index
    records = {}
    for shard, subset in files.items():
        def read(a, n):
            return local(folder/shard, a, n) if folder else fetch(base+shard, n, a)
        fields, meta = header(read)
        records.update(bind(fields, dict(shard=shard, **meta), subset, expected))
    return dict(profile=profile, repo=repo, revision=revision, configSha256=config_hash,
                indexSha256=index_hash, layer=layer, slot=slot, hidden=hidden, inner=inner,
                container="safetensors", encoding="NVFP4", records=records)


def bf16(path, layer, slot):
    coordinate(layer, slot)
    fields, meta = header(lambda a, n: local(path, a, n))
    # Restrict generic local support to explicit, split SwiGLU matrices.
    stem = f"model.layers.{layer}.mlp.experts.{slot}."
    wanted = {r+".weight": stem+r+"_proj.weight" for r in ROLES}
    require(wanted["gate.weight"] in fields, "Expected split BF16 SwiGLU expert")
    inner, hidden = fields[wanted["gate.weight"]]["shape"]
    require({k for k in fields if k.startswith(stem)} == set(wanted.values()),
            "Extra slot dependencies require a dedicated profile")
    records = bind(fields, dict(shard=Path(path).name, **meta), wanted, layout(hidden, inner, "BF16"))
    return dict(profile="split-swiglu", layer=layer, slot=slot, hidden=hidden, inner=inner,
                container="safetensors", encoding="BF16", records=records)


def gguf(path, layer, slot):
    import gguf as gg
    coordinate(layer, slot)
    path = Path(path)
    reader = gg.GGUFReader(path)
    require(reader.byte_order == "I" and np.little_endian, "Only little-endian GGUF is supported")
    require(reader.data_offset <= 100*MiB, "GGUF header too large")
    prefix = f"blk.{layer}.ffn_"
    wanted = {r: prefix+r+"_exps.weight" for r in ROLES}
    selected = {t.name: t for t in reader.tensors if t.name in wanted.values()}
    require(len(selected) == 3, "Expected three stacked GGUF SwiGLU projections")
    require(not any(t.name.startswith(prefix) and "_exps." in t.name and t.name not in selected
                    for t in reader.tensors), "Additional GGUF expert dependencies are unsupported")
    size = path.stat().st_size
    end = reader.data_offset
    for t in sorted(reader.tensors, key=lambda t: t.data_offset):
        require(end <= t.data_offset <= t.data_offset+t.n_bytes <= size, "Overlapping GGUF tensors")
        end = t.data_offset+t.n_bytes
    digest = sha(local(path, 0, reader.data_offset)[0])
    gate = selected[wanted["gate"]]
    hidden, inner, count = map(int, gate.shape)
    layout(hidden, inner, "BF16")
    codec = gate.tensor_type.name
    require(codec in ("NVFP4", "Q4_K", "BF16") and slot < count, "Unsupported GGUF type or slot")
    block, width = gg.GGML_QUANT_SIZES[gate.tensor_type]
    length = hidden*inner//block*width
    records = {}
    for role, name in wanted.items():
        t = selected[name]
        shape = [inner, hidden, count] if role == "down" else [hidden, inner, count]
        require(shape == list(t.shape) and t.tensor_type == gate.tensor_type and shape[0] % block == 0
                and length*count == t.n_bytes, "Inconsistent GGUF slot geometry or block alignment")
        records[role+".weight"] = dict(name=name, shape=shape, dtype=codec, length=length,
                                        offset=t.data_offset+slot*length, shard=path.name, size=size,
                                        headerBytes=reader.data_offset, headerSha256=digest)
    return dict(profile="gguf-swiglu", layer=layer, slot=slot, hidden=hidden, inner=inner,
                container="gguf", encoding=codec, records=records)


def read_expert(desc, path=None, *, hub_base=None):
    """Coalesce only adjacent ranges belonging to this expert. No gap reads."""
    records = desc["records"]
    groups = []
    for role, rec in sorted(records.items(), key=lambda kv: (kv[1]["shard"], kv[1]["offset"])):
        a = rec["offset"]
        if not groups or groups[-1][0] != rec["shard"] or groups[-1][2] != a:
            groups.append([rec["shard"], a, a, []])
        groups[-1][2] += rec["length"]
        groups[-1][3].append(role)

    def read(group):
        shard, begin, end, roles = group
        data = bytearray()
        for a in range(begin, end, 8*MiB):
            size = min(end-a, 8*MiB)
            if hub_base:
                chunk, total = fetch(hub_base+shard, size, a)
            elif path:
                file = Path(path)
                chunk, total = local(file/shard if file.is_dir() else file, a, size)
            else:
                repo, rev = PINS[desc["profile"]][:2]
                chunk, total = fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{shard}", size, a)
            require(total == records[roles[0]]["size"], "Shard size changed")
            data.extend(chunk)
        result = {}
        for role in roles:
            pos = records[role]["offset"]-begin
            result[role] = bytes(data[pos:pos+records[role]["length"]])
        return result

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        return {k: v for group in pool.map(read, groups) for k, v in group.items()}
