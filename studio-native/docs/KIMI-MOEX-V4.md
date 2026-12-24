# MOEX v4: lossless pinned latent expert source

This format milestone adds a distinct source-operator profile. It does not extend the v2 target binding, turn a Kimi expert into SwiGLU, or certify a compatible smaller checkpoint. Version 4 is an explicitly typed, extensible container contract; the implemented reader accepts **only** profile `kimi-k3.1-pinned-latent-mxfp4-situ/1`, the independently authenticated Kimi K3.1 L1/E0 range. Other models/profiles are refused, not guessed.

## Create, open, verify, probe

From Ctrl+K choose **Export pinned Kimi latent capsule** and select the exact local index, config, raw header or header-only prefix, six-plane range, and a new .moex filename. All original bytes and original identities are checked. The new file is staged privately and reread before an exclusive commit; an existing path, including a dangling symlink or a destination appearing after verification, is refused. Original files remain untouched.

    weightlab-studio --export-kimi-capsule INDEX CONFIG SHARD02_HEADER SLICE.bin NEW.moex
    weightlab-studio --inspect-kimi-capsule CAPSULE.moex
    weightlab-studio --verify-kimi-capsule CAPSULE.moex INDEX CONFIG SHARD02_HEADER SLICE.bin
    weightlab-studio --probe-kimi-capsule CAPSULE.moex [VECTORS.json]

Open the new file in the normal Studio file picker. The atlas contains six physical U8 storage planes (three packed, three scales), not a full model or six expert slots. Each preview records the actual encoded byte values and rechecks its plane hash. **File scope** exposes the saved source inspection, explicit replay against the local original files, and the mathematical latent probe. Standalone inspection verifies the known original range pin but has not reopened that source during this operation (`localOriginalReplay: false`); use the explicit replay to compare every byte against a freshly authenticated local capture. Probe computes the same [isolated SiTU equation](KIMI-LATENT-SITU.md) and gives the same mathematical receipt as the raw-source command, with no additional runtime assumptions.

## Wire contract

- Bytes 0–7: ASCII MOEX, byte version 4, three zero flags. Bytes 8–11: unsigned little-endian compact JSON length (1…65,536). Bytes 12–43: raw SHA-256 of exact manifest bytes. Bytes 44–63: reserved zero. Manifest immediately follows.
- Manifest is canonical compact UTF-8 JSON: sorted ASCII object keys, unique keys, no whitespace, canonical minimal numeric spelling, no unknown properties. The reader compares bytes with canonical expected serialization; contradictory duplicate keys, alternate encodings/whitespace and schema drift are refused even if the attacker recomputes the manifest SHA. This intentionally narrow canonical policy applies to v4; earlier readers are unchanged.
- Source fields identify publisher revision, original shard, exact pinned config/index/header SHA-256, original layer/slot, range [1268562960,1286110224), and aggregate source SHA-256. They explicitly do **not** assert whole-shard or checkpoint verification.
- Storage field explicitly declares E2M1, low-nibble-first, E8M0 group32, output-major matrix order and reserved exponent 255. Operator field identifies SiTU with gate β4, up β25, latent width 3584, intermediate width 3072 and original external residual width 7168; adapters and router are not included.
- Exactly six consecutive U8 payload chunks in original order: W1 packed/scale, W2 packed/scale, W3 packed/scale. Each includes stored/logical shapes, semantic role, payload-relative start/length, original absolute interval and SHA-256. No padding/trailing payload. The concatenated 17,547,264 bytes must also match the immutable original range SHA-256, not merely the archive's self-declared chunk hashes.
- `basisCorrespondence: "unknown"`, `canStage: false`, and `training: false` are enforced. This is not a v2 export binding or v3 projected SwiGLU operation. Old readers safely refuse v4. No supported transfer, bridge, editor or router action treats it as a target.

## Why it is not a conversion

The isolated gate/up/down operator is defined on original 3584-dimensional latent coordinates. The surrounding 7168-to-3584 and 3584-to-7168 projections and latent normalization are missing from this capture. The two bounded SiTU limbs differ mathematically from unbounded SwiGLU. Losslessly preserving source bytes and activation semantics is an interoperability prerequisite, not a proof that a different family learns or accepts a useful operator. No training and no guessed mapping.

The optional independent [original-range provenance](KIMI-MXFP4.md) and reproducible `tests/verify-kimi-capsule.mjs CAPSULE HEADER SLICE [RECEIPT]` check the entire private local source archive without distributing its weights. Native synthetic tests also deliberately build a self-consistent counterfeit payload and contradictory manifest: pinned-source and canonical guards must refuse.

[Verified local byte and control results](QA-KIMI-MOEX-V4.json) cover all 17,547,264 original bytes, two identical mathematical probe paths, strict malformed cases and genuine late-destination/cancel cleanup. No source weights or actual probe arrays are in the package.

[Actual separately authenticated shared adapter unit-mix residual calculation](KIMI-UNIT-RESIDUAL.md) does not change this original source file or add target authority.
