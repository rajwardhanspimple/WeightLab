"""Encode into the receiver's physical layout. A U8 tensor alone is never NVFP4."""
import struct

import numpy as np

from .storage import ROLES, require

LEVELS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
E2M1 = np.r_[LEVELS, -LEVELS]
E4M3 = np.array([x / 512 if x < 8 else (1 + (x & 7) / 8) * 2**((x >> 3) - 7)
                 for x in range(127)], np.float32)


def f32(data):
    x, = struct.unpack("<f", data)
    require(np.isfinite(x) and x > 0, "Missing or nonpositive NVFP4 scale")
    return x


def bf_decode(data):
    return (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4")


def bf_encode(x):
    words = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    return ((words + 0x7fff + ((words >> 16) & 1)) >> 16).astype("<u2").tobytes()


def nv_decode(packed, scales, global_scale):
    codes = np.frombuffer(scales, np.uint8)
    require(codes.max() < 127, "Negative or non-finite NVFP4 block scale")
    q = np.frombuffer(packed, np.uint8).reshape(-1, 8)
    require(len(codes) == len(q), "NVFP4 block count mismatch")
    values = np.empty((len(q), 16), np.float32)
    values[:, ::2] = E2M1[q & 15]
    values[:, 1::2] = E2M1[q >> 4]
    values *= (E4M3[codes] * global_scale)[:, None]
    return values


def nearest(values, table):
    # Nearest-even at the representable midpoints.
    edges = (table[1:] + table[:-1]) * .5
    edges[1::2] = np.nextafter(edges[1::2], -np.inf)
    return np.searchsorted(edges, values).astype(np.uint8)


def nv_encode(x, global_scale, *, search=True):
    """Test adjacent finite E4M3 scales against the decoded error of each E2M1 block."""
    require(np.isfinite(global_scale) and global_scale > 0, "Invalid NVFP4 scale")
    blocks = np.ascontiguousarray(x, np.float32).reshape(-1, 16)
    magnitudes = np.abs(blocks)
    maxima = magnitudes.max(axis=1)
    center = nearest(maxima / (6 * global_scale), E4M3)
    center = np.maximum(center, (maxima > 0).astype(np.uint8))

    def quantize(indices):
        scales = (E4M3[indices]*global_scale)[:, None]
        a = magnitudes / np.where(scales > 0, scales, 1)
        # Nearest-even on the three uniform intervals [0,2], [2,4] and [4,6].
        codes = (np.rint(2*np.minimum(a, 2)) + np.rint(np.clip(a, 2, 4))-2 + (a > 5)).astype(np.uint8)
        return scales, codes

    scales, codes = quantize(center)
    indices = center.copy()
    if search:
        def loss(step, q):
            return np.sum((magnitudes-LEVELS[q]*step)**2, axis=1, dtype=np.float64)
        best = loss(scales, codes)
        for offset in (-1, 1):
            candidate = np.clip(center.astype(np.int16)+offset, 1, 126).astype(np.uint8)
            step, q = quantize(candidate)
            error = loss(step, q)
            improve = error < best
            np.copyto(indices, candidate, where=improve)
            np.copyto(codes, q, where=improve[:, None])
            np.minimum(best, error, out=best)
    return indices, codes | ((blocks < 0).astype(np.uint8) << 3)


def q4k_encode(x):
    """One 144-byte GGML Q4_K superblock per 256 coefficients, eight affine groups."""
    groups = x.reshape(-1, 8, 32)
    low = np.maximum(0, -groups.min(axis=2))
    scales = (np.maximum(0, groups.max(axis=2)) + low) / 15

    def compress(v):
        step = (v.max(axis=1, keepdims=True)/63).astype("<f2")
        require(np.isfinite(step).all(), "Q4_K superblock scale overflow")
        codes = np.clip(np.rint(v / np.where(step > 0, step, 1)), 0, 63).astype(np.uint8)
        return step.view(np.uint8), codes, codes.astype(np.float32)*step

    d, s, scale = compress(scales)
    dmin, m, bias = compress(low)
    q = np.rint((groups+bias[:, :, None]) / np.where(scale > 0, scale, 1)[:, :, None])
    q = np.clip(q, 0, 15).astype(np.uint8)
    return np.hstack([d, dmin, s[:, :4] | ((s[:, 4:] >> 4) << 6),
                      m[:, :4] | ((m[:, 4:] >> 4) << 6),
                      (s[:, 4:] & 15) | (m[:, 4:] << 4),
                      (q[:, ::2] | (q[:, 1::2] << 4)).reshape(-1, 128)]).tobytes()


def decode(desc, data, *, roles=ROLES):
    if desc["profile"] == "inkling":
        from .inkling import decode as decode_inkling
        weights = decode_inkling(data)
        require(all(np.isfinite(v).all() for v in weights.values()), "Non-finite Inkling projection")
        return {role: weights[role] for role in roles}
    result = {}
    for role in roles:
        shape = (desc["inner"], desc["hidden"])
        if role == "down":
            shape = shape[::-1]
        raw = data[role+".weight"]
        if desc["encoding"] == "BF16":
            x = bf_decode(raw)
        elif desc["encoding"] in ("F16", "F32"):
            x = np.frombuffer(raw, "<f2" if desc["encoding"] == "F16" else "<f4").astype(np.float32)
        elif desc["container"] == "gguf":
            import gguf
            kind = gguf.GGMLQuantizationType[desc["encoding"]]
            x = gguf.dequantize(np.frombuffer(raw, np.uint8).reshape(1, -1), kind)
        else:
            f32(data[role+".input_scale"])
            x = nv_decode(raw, data[role+".weight_scale"], f32(data[role+".weight_scale_2"]))
        require(np.isfinite(x).all(), f"Non-finite {role} weights")
        result[role] = x.reshape(shape)
    return result


def encode(desc, original, weights, *, search=True, roles=ROLES):
    if desc.get("profile") == "inkling":
        from .inkling import encode as encode_inkling
        return encode_inkling(original, weights, roles, search)
    result = dict(original)
    for role in roles:
        x = np.asarray(weights[role], np.float32)
        require(np.isfinite(x).all(), "Non-finite fit")
        key = role+".weight"
        if desc["encoding"] == "BF16":
            result[key] = bf_encode(x)
        elif desc["encoding"] in ("F16", "F32"):
            y = x.astype("<f2" if desc["encoding"] == "F16" else "<f4")
            require(np.isfinite(y).all(), "Receiver precision overflow")
            result[key] = y.tobytes()
        elif desc["encoding"] == "Q4_K":
            result[key] = q4k_encode(x)
        elif desc["container"] == "gguf":
            scale, q = nv_encode(x, 1, search=search)
            # GGML stores paired lanes 0/8, 1/9, ... in four sub-blocks.
            result[key] = np.hstack([scale.reshape(-1, 4),
                                     (q[:, :8] | (q[:, 8:] << 4)).reshape(-1, 32)]).tobytes()
        else:
            # Keep the receiver's activation and global scales. These can be
            # shared by a fused gate/up kernel, even for physically split slots.
            scale, q = nv_encode(x, f32(original[role+".weight_scale_2"]), search=search)
            result[role+".weight_scale"] = scale.tobytes()
            result[key] = (q[:, ::2] | (q[:, 1::2] << 4)).tobytes()
    require(all(len(b) == len(original[k]) for k, b in result.items()), "Slot size changed")
    return result
