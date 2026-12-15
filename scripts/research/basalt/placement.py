"""Strict, offline-only validation and two-slot placement of the pinned A3B NVFP4 v6 pack."""

from __future__ import annotations

import hashlib
import math
import shutil
import struct
from pathlib import Path

from gate import GIB, MIB, M, S, digest, need, write_once

HEADER = struct.Struct("<8sIIQBB6s32s")
ENTRY = struct.Struct("<64sQQ32sB15s")
HEADLEN = 65536


def sections(data, derived=False):
    need(len(data) == HEADLEN, "truncated pack header")
    magic, version, count, total, part, extra, padding, pack_id = HEADER.unpack_from(data)
    need(
        (magic, version, count, total, part, extra) == (b"BASALTMF", 2, 20, M["bytes"], 0, 0),
        "not the pinned v2 single-file Basalt format",
    )
    need(not any(padding + pack_id), "unexpected v2 reserved fields")
    result = {}
    end = HEADLEN
    for idx in range(count):
        where = HEADER.size + idx * ENTRY.size
        raw, off, size, hashbytes, subpart, _ = ENTRY.unpack_from(data, where)
        name = raw.rstrip(b"\0").decode("ascii")
        need(
            name and name not in result and subpart == 0 and b"\0" not in raw.rstrip(b"\0"),
            "invalid/duplicate pack section",
        )
        need(
            off >= end and off % (2 * MIB) == 0 and size and off + size <= total,
            "overlapping/out-of-bounds section",
        )
        result[name] = (off, size, hashbytes.hex(), where + 80)
        end = off + size
    need(end == total and "experts" in result and "experts.layout" in result, "malformed section table")
    need(
        result["experts"][1] == M["expert_bytes"] and result["experts.layout"][2] == M["layout_sha256"],
        "expert layout does not match the selected pack",
    )
    if not derived:
        need(hashlib.sha256(data).hexdigest() == M["header_sha256"], "pack header checksum mismatch")
    return result


def validate_layout(layout):
    need(hashlib.sha256(layout).hexdigest() == M["layout_sha256"], "layout checksum mismatch")
    rows = layout.decode("ascii").splitlines()
    need(rows[0].startswith("# experts v6:") and len(rows) == M["layers"] + 1, "not NVFP4 layout v6")
    for i, row in enumerate(rows[1:]):
        need(
            list(map(int, row.split()))
            == [i, 40, 40, i * M["blob_bytes"] * M["experts"], M["blob_bytes"]],
            "incorrect expert encoding or stride",
        )
    need(
        M["blob_bytes"] == 3 * M["hidden"] * M["intermediate"] // 64 * 36 + 16, "invalid v6 dimensions"
    )


def _consume(f, n, *hashes):
    while n:
        data = f.read(min(8 * MIB, n))
        need(data, "short read")
        for h in hashes:
            h.update(data)
        n -= len(data)


def verify_pack(path, derived_hash=None):
    """Stream the entire file and each internal section, including the two draft models."""
    result = {}
    with Path(path).open("rb") as f:
        header = f.read(HEADLEN)
        table = sections(header, derived=bool(derived_hash))
        whole = hashlib.sha256(header)
        for name, (off, size, expected, _) in table.items():
            _consume(f, off - f.tell(), whole)
            part = hashlib.sha256()
            _consume(f, size, whole, part)
            need(part.hexdigest() == expected, f"section checksum mismatch: {name}")
            result[name] = expected
        need(f.tell() == M["bytes"] and not f.read(1), "wrong pack length")
        need(whole.hexdigest() == (derived_hash or M["sha256"]), "pack SHA-256 mismatch")
        off, size, *_ = table["experts.layout"]
        f.seek(off)
        validate_layout(f.read(size))
    return {"sha256": whole.hexdigest(), "byte_length": M["bytes"], "sections": result}


def pair(layer, a, b):
    need(
        all(type(i) is int for i in (layer, a, b))
        and 0 <= layer < M["layers"]
        and 0 <= a < M["experts"]
        and 0 <= b < M["experts"]
        and a != b,
        "select two distinct in-range expert IDs in one layer",
    )
    return {"layer": layer, "target": a, "donor": b}


def _blobs(f, where):
    layer, a, b = where["layer"], where["target"], where["donor"]
    pair(layer, a, b)
    f.seek(0)
    header = f.read(HEADLEN)
    off, _, _, digest_off = sections(header)["experts"]
    addresses = [off + (layer * M["experts"] + i) * M["blob_bytes"] for i in (a, b)]
    items = []
    for addr in addresses:
        f.seek(addr)
        raw = f.read(M["blob_bytes"])
        need(len(raw) == M["blob_bytes"], "short expert blob")
        items.append(raw)
    return addresses, items, digest_off, header


def _matrices(blob):
    """UE4M3 x FP32 scales times E2M1 blocks (no training, no re-quantization)."""
    import numpy as np

    need(len(blob) == M["blob_bytes"], "bad expert byte count")
    scales = struct.unpack_from("<4f", blob, len(blob) - 16)
    need(
        scales[3] == 0 and all(math.isfinite(s) and s > 0 for s in scales[:3]),
        "invalid expert global scales",
    )
    codes = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float64)
    table = np.array(
        [((1 + (x & 7) / 8) * 2 ** ((x >> 3) - 7) if x >= 8 else x / 512) for x in range(127)]
    )
    blocks = np.frombuffer(blob, dtype=np.uint8, count=len(blob) - 16).reshape(3, -1, 36)
    for i, block in enumerate(blocks):
        need((block[:, :4] < 127).all(), "invalid E4M3 scale")
        sc = table[block[:, :4]] * scales[i]
        p = block[:, 4:].reshape(-1, 4, 8)
        w = np.concatenate([codes[p & 15], codes[p >> 4]], axis=2) * sc[:, :, None]
        mat = (
            w.reshape(M["intermediate"], M["hidden"])
            if i != 2
            else w.reshape(M["hidden"], M["intermediate"]).T
        )
        yield mat, float(scales[i])


def check_scores(scores):
    """Reject unknown, nonfinite or out-of-bound empirical compatibility evidence."""

    def finite(x):
        return type(x) in (int, float) and math.isfinite(x)

    need(set(scores["matrices"]) == {"gate", "up", "down"}, "incomplete projection set")
    for name, x in scores["matrices"].items():
        need(
            all(finite(v) and v > 0 for v in x["norms"] + x["scales"])
            and len(x["norms"]) == len(x["scales"]) == 2,
            f"invalid {name} norms/scales",
        )
        need(
            max(x["norms"]) / min(x["norms"]) <= S["max_norm_ratio"],
            f"{name}: weight magnitude mismatch",
        )
        need(
            finite(x["overlap"]) and S["min_subspace_overlap"] <= x["overlap"] <= 1 + 1e-8,
            f"{name}: incompatible hidden subspace",
        )
    need(
        all(type(n) is int and n >= S["minimum_selected_prompts"] for n in scores["selected_prompts"])
        and len(scores["selected_prompts"]) == 2,
        "too few discovery prompts",
    )
    need(
        finite(scores["router_cosine"])
        and S["min_router_cosine"] <= scores["router_cosine"] <= 1 + 1e-8,
        "insufficient router similarity",
    )


def compatibility(path, where, profiles):
    """Only profiles from complete, pinned discovery captures, never held-out prompts."""
    import numpy as np

    scores = {
        "matrices": {},
        "same_layer": where,
        "pack_sha256": M["sha256"],
        "architecture": {
            k: M[k]
            for k in (
                "architecture",
                "layout_version",
                "quantization",
                "hidden",
                "intermediate",
                "activation",
                "blob_bytes",
            )
        },
        "encoding": "type 40, E2M1 x UE4M3/16 x global FP32; [gate|up|down|3 scales|pad]",
    }
    with open(path, "rb") as f:
        _, blobs, _, _ = _blobs(f, where)
    scores["slot_sha256"] = [hashlib.sha256(x).hexdigest() for x in blobs]
    need(len(set(scores["slot_sha256"])) == 2, "equal expert blobs are not a treatment")
    for name, (x, sx), (y, sy) in zip(("gate", "up", "down"), *map(_matrices, blobs), strict=True):
        q1, r1 = np.linalg.qr(x.T, mode="reduced")
        q2, r2 = np.linalg.qr(y.T, mode="reduced")
        need(all(np.min(np.abs(np.diag(r))) > 1e-10 for r in (r1, r2)), "rank-deficient expert")
        scores["matrices"][name] = {
            "norms": [float(np.linalg.norm(z)) for z in (x, y)],
            "scales": [sx, sy],
            "overlap": float(np.sum((q1.T @ q2) ** 2) / q1.shape[1]),
        }
    p = np.asarray(profiles, dtype=np.float64)
    need(
        p.shape == (S["discovery_per_task"] * 2, 2) and np.isfinite(p).all() and (p >= 0).all(),
        "missing discovery profiles",
    )
    norm = np.linalg.norm(p[:, 0]) * np.linalg.norm(p[:, 1])
    scores["router_cosine"] = float(p[:, 0] @ p[:, 1] / norm) if norm else None
    scores["selected_prompts"] = (p > 0).sum(axis=0).tolist()
    scores["profile_sha256"] = digest(profiles)
    check_scores(scores)
    return scores


def _rollback_hash(f, header, addresses, blobs):
    """Reconstruct the original byte stream without writing a third 34 GB file."""
    h = hashlib.sha256(header)
    f.seek(HEADLEN)
    for addr, blob in sorted(zip(addresses, blobs)):
        _consume(f, addr - f.tell(), h)
        h.update(blob)
        f.seek(len(blob), 1)
    _consume(f, M["bytes"] - f.tell(), h)
    return h.hexdigest()


def derive(source, destination, where, profiles, *, identity):
    """Only a new private, verified file. The input is always opened read-only."""
    dest = Path(destination)
    need(
        not dest.exists() and not dest.is_symlink() and not dest.with_suffix(".receipt.json").exists(),
        "refusing to overwrite a pack or receipt",
    )
    need(
        shutil.disk_usage(dest.parent).free >= M["bytes"] + 3 * GIB,
        "not enough disk for a separate derivative",
    )
    verify_pack(source)
    checks = compatibility(source, where, profiles)
    with open(source, "rb") as orig, dest.open("xb+") as out:
        addresses, blobs, digest_off, header = _blobs(orig, where)
        orig.seek(0)
        shutil.copyfileobj(orig, out, length=8 * MIB)
        for addr, data in zip(addresses, blobs if identity else blobs[::-1]):
            out.seek(addr)
            out.write(data)
        offset, size, *_ = sections(header)["experts"]
        out.seek(offset)
        hashed = hashlib.sha256()
        _consume(out, size, hashed)
        out.seek(digest_off)
        out.write(hashed.digest())
        out.flush()
        # Test a real inverse in a virtual stream: verify swapped bytes before restoring their order.
        readback = []
        for addr in addresses:
            out.seek(addr)
            readback.append(out.read(M["blob_bytes"]))
        need(readback == (blobs if identity else blobs[::-1]), "slot readback mismatch")
        rollback = _rollback_hash(out, header, addresses, readback if identity else readback[::-1])
        need(rollback == M["sha256"], "rollback did not reconstruct pinned original")
        out.seek(0)
        changed = hashlib.file_digest(out, "sha256").hexdigest()
    need((changed == M["sha256"]) == identity, "identity changed or placement did not change the pack")
    proof = verify_pack(dest, changed)
    receipt = {
        "schema": "weightlab.basalt.placement.v1",
        "identity": identity,
        "compatibility": checks,
        "derived": proof,
        "inverse_stream_sha256": rollback,
        "offsets": addresses,
    }
    write_once(dest.with_suffix(".receipt.json"), receipt)
    return receipt
