"""Versioned expert archives and reversible, single-slot patches."""
import hashlib
import os
import struct
import tempfile
from pathlib import Path

from .quant import decode
from .storage import (MiB, PINS, ROLES, bf16, bind, canonical, coordinate, gguf, header, layout,
                      local, names, parse, read_expert, require, sha)

MAGIC = {"implant": b"WIMP\x01\0\0\0", "moex": b"MOEX\x07\0\0\0", "patch": b"MPAT\x01\0\0\0"}
PREFIX = struct.Struct("<8sI32s20x")


def save(path, kind, details, chunks):
    entries = {k: dict(length=len(b), sha256=sha(b)) for k, b in chunks.items()}
    manifest = canonical(dict(schema="weightlab."+kind+("/7" if kind == "moex" else "/1"),
                              chunks=entries, **details))
    require(len(manifest) <= MiB, "Manifest too large")
    with Path(path).open("xb") as file:
        file.write(PREFIX.pack(MAGIC[kind], len(manifest), hashlib.sha256(manifest).digest()))
        file.write(manifest)
        for k in sorted(chunks):
            file.write(chunks[k])


def load(path, kind):
    with Path(path).open("rb") as file:
        prefix = file.read(PREFIX.size)
        require(len(prefix) == PREFIX.size, "Truncated artifact header")
        magic, length, digest = PREFIX.unpack(prefix)
        require(magic == MAGIC[kind] and length <= MiB and not any(prefix[44:]), "Invalid artifact header")
        manifest = file.read(length)
        require(len(manifest) == length and hashlib.sha256(manifest).digest() == digest, "Manifest mismatch")
        m = parse(manifest)
        require(m["schema"] == "weightlab."+kind+("/7" if kind == "moex" else "/1")
                and canonical(m) == manifest, "Invalid artifact schema")
        data = {}
        total = 0
        for k, item in sorted(m["chunks"].items()):
            n = item["length"]
            require(type(n) is int and 0 < n <= 80*MiB, "Invalid chunk length")
            total += n
            require(total <= 384*MiB, "Artifact too large")
            blob = file.read(n)
            require(len(blob) == n and sha(blob) == item["sha256"], "Damaged chunk "+k)
            data[k] = blob
        require(not file.read(1), "Unclaimed artifact bytes")
    return m, data


def identity(desc, data):
    return sha(canonical([desc, {k: sha(v) for k, v in data.items()}]))


def validate(desc, data):
    coordinate(desc["layer"], desc["slot"])
    records = desc["records"]
    require(records.keys() == data.keys() and all(len(data[k]) == rec["length"] for k, rec in records.items()),
            "Dependency size or set mismatch")
    if desc["profile"] in PINS:
        repo, rev, config, index = PINS[desc["profile"]]
        require((repo, rev, config, index) == tuple(desc[k] for k in
                ("repo", "revision", "configSha256", "indexSha256")), "Unknown source revision")
        h, w, first, layers, slots = {"qwen4": (2048, 512, 0, 40, 256),
                                     "inkling": (4608, 2304, 0, 40, 384),
                                     "deepseek": (5120, 2304, 0, 40, 384),
                                     "kimi": (3584, 3072, 1, 93, 896)}[desc["profile"]]
        require((desc["hidden"], desc["inner"]) == (h, w) and first <= desc["layer"] < layers
                and desc["slot"] < slots, "Out of range expert or geometry")
        if desc["profile"] == "inkling":
            from .inkling import validate as validate_inkling
            require(desc["container"] == "safetensors" and desc["encoding"] == "NVFP4", "Inkling needs NVFP4")
            validate_inkling(desc)
            decode(desc, data)
            return
        keys = names(desc["profile"], desc["layer"], desc["slot"])
        require(desc["encoding"] == "NVFP4" and desc["container"] == "safetensors" and
                keys == {k: v["name"] for k, v in records.items()}, "Inconsistent expert profile")
    else:
        layout(desc["hidden"], desc["inner"], "BF16")
        require(desc["container"] != "safetensors" or desc["encoding"] in ("BF16","F16","F32","NVFP4"),
                "Invalid expert encoding")
        require((desc["profile"], desc["container"]) in (("gguf-swiglu", "gguf"),
                ("split-swiglu", "safetensors"), ("stacked-swiglu", "safetensors")), "Unsupported archive profile")
    if desc["container"] == "safetensors":
        expected = layout(desc["hidden"], desc["inner"], desc["encoding"], desc["profile"] == "kimi")
        require(expected == {k: (v["dtype"], v["shape"]) for k, v in records.items()},
                "Invalid role geometry")
    else:
        require(desc["encoding"] in ("BF16", "F16", "F32", "Q4_K", "NVFP4") and set(records) ==
                {r+".weight" for r in ROLES}, "Unsupported GGUF archive")
    decode(desc, data)


def archive(path):
    m, data = load(path, "moex")
    validate(m["source"], data)
    return m["source"], data


def patch(path):
    m, data = load(path, "patch")
    target = m["target"]
    require(len({v["shard"] for v in target["records"].values()}) == 1, "Patch spans multiple shards")
    require(set(data) == {p+k for p in ("old/", "new/") for k in target["records"]},
            "Missing or extra patch roles")
    old, new = ({k: data[p+k] for k in target["records"]} for p in ("old/", "new/"))
    for values in (old, new):
        validate(target, values)
    for k in old:
        if k.startswith("adapter.") or k.endswith((".weight_scale_2", ".input_scale", "_amax", "_denominator")):
            require(old[k] == new[k], "Patch changes a receiver calibration constant")
    require(m["source"]["encoding"] == target["encoding"] and
            m["source"]["container"] == target["container"], "Patch format mismatch")
    require(m["candidateId"] == identity(target, new) and m["baselineId"] == identity(target, old),
            "Patch identity mismatch")
    report = m["report"]
    require(report["source"] == m["source"] and all(report["target"][k] == v for k, v in target.items()
            if k != "records") and report["baselineId"] == m["baselineId"] != m["candidateId"]
            and report["candidateId"] == m["candidateId"], "Inconsistent patch report")
    return m, old, new


def rebind(path, desc):
    """Re-derive all write locations independently of the untrusted artifact."""
    layer, slot = desc["layer"], desc["slot"]
    profile = desc["profile"]
    if profile in PINS:
        fields, meta = header(lambda a, n: local(path, a, n))
        shard = next(iter(desc["records"].values()))["shard"]
        info = dict(shard=shard, **meta)
        if profile == "inkling":
            from .inkling import bind_slot
            records = bind_slot(fields, info, layer, slot)
        else:
            records = bind(fields, info, names(profile, layer, slot),
                           layout(desc["hidden"], desc["inner"], "NVFP4", profile == "kimi"))
        require(records == desc["records"], "Checkpoint header or slot mismatch")
    else:
        actual = (gguf if desc["container"] == "gguf" else bf16)(path, layer, slot)
        for k, record in actual["records"].items():
            record["shard"] = desc["records"][k]["shard"]
        # Hub provenance does not alter local tensor offsets. Compare all physical fields.
        require(all(desc[k] == v for k,v in actual.items()), "Checkpoint header or slot mismatch")


def stage(artifact, checkpoint, output, rollback=False):
    m, old, new = patch(artifact)
    return copy_slot(checkpoint, output, rollback, m["target"], old, new, rebind)


def copy_slot(checkpoint, output, rollback, target, old, new, verify):
    if rollback:
        old, new = new, old
    verify(checkpoint, target)
    require(read_expert(target, checkpoint) == old, "Wrong slot bytes or patch already applied")
    digest = hashlib.sha256()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new output file: {output}")
    # Never expose a partial checkpoint under the requested filename, even
    # if the process is killed mid-copy. Link only after readback, no replace.
    scratch = tempfile.NamedTemporaryFile(dir=output.parent, prefix=".weightlab-", suffix=".part", delete=False)
    pending = Path(scratch.name)
    try:
        with scratch as dest, Path(checkpoint).open("rb") as src:
            def write(data):
                dest.write(data)
                digest.update(data)

            def copy_to(end):
                require(src.tell() <= end, "Overlapping patch")
                while src.tell() < end:
                    chunk = src.read(min(8*MiB, end-src.tell()))
                    require(chunk, "Truncated source")
                    write(chunk)

            records = sorted(target["records"].items(), key=lambda item: item[1]["offset"])
            for k, rec in records:
                copy_to(rec["offset"])
                require(src.read(rec["length"]) == old[k], "Source changed during copy")
                write(new[k])
            copy_to(records[-1][1]["size"])
            require(not src.read(1), "Source size changed")
            dest.flush()
            os.fsync(dest.fileno())
        verify(pending, target)
        require(read_expert(target, pending) == new, "Staged expert failed readback")
        with pending.open("rb") as file:
            require(hashlib.file_digest(file, "sha256").digest() == digest.digest(), "Copy failed readback")
        os.link(pending, output)
        return {"output": str(output), "sha256": digest.hexdigest(), "restored": rollback}
    finally:
        pending.unlink(missing_ok=True)
