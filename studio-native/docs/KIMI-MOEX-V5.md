# Portable declared external Kimi wrapper (MOEX v5)

A v5 file makes the already tested full-width latent source operator portable behind a **declared smaller external coordinate interface**. It is not an ordinary SwiGLU expert, a universal format, a smaller internal expert, or a trained cross-model basis.

## Exact contract and proof boundaries

Use the verified v4 L1/E0 capsule and original local pinned index, configuration, shard-02 header and the exact 102,767,616-byte layer-1 shared BF16 down/norm/up source range documented in [unit-mix residual](KIMI-UNIT-RESIDUAL.md). Source is one authenticated original range from the pinned Kimi checkpoint, not the whole shard. See [v4 format](KIMI-MOEX-V4.md).

Choose H in 1..3584; map prefix j→j or uniform spread j→floor(j·7168/H). Explicit injection P uses zero for every omitted external axis; Q reads the same ordered coordinate subset. The wrapper is Q·S(Px) for the isolated unit-mix residual counterfactual S: original down → full 3584→3072 SiTU (β4 and β25) → original 3072→3584 latent output → RMSNorm with original 3584 denominator and epsilon 1e-5 → original shared up. The real model's norm acts on a mixture; no true additive expert contribution is claimed.

Every original packed/scale word is retained, as is the original BF16 gamma. Only external columns of the down projection and rows of the up projection are gathered in that fixed order. H=1024 stores exactly 32,234,496 payload bytes (17,547,264 expert bytes, 7,340,032 down bytes, 7,168 norm bytes, 7,340,032 up bytes). No latent or FFN channel crop. Different map does not prove common basis; [budget study](KIMI-RESIDUAL-BUDGET.md) separately demonstrates serious loss from smaller internal budgets.

Archive magic is MOEX version 5; a 64-byte prefix stores a little-endian manifest count and manifest SHA-256, then compact canonical Qt JSON with explicit single source contract, map, nine exact bounded chunks, dtypes, shapes, relative offsets, lengths and SHA-256. Canonical manifests must be byte-identical to the expected serialization; duplicate or extra keys and ambiguous contracts fail. All chunks must match, embedded original expert aggregate SHA and complete original v4 archive identity reconstructed, original BF16 gamma pin checked, BF16 finite words only. **A matching derived checksum alone does not prove the gathered adapter came from its declared original parent.** Standalone inspection and fresh mathematical probes explicitly mark that derivation as not replayed. Parent replay reconstructs all nine chunks, manifest and complete file from independently authenticated originals.

## Native workflow

Open the pinned v4 capsule. In File scope or Ctrl+K choose **Save declared Kimi external wrapper**, then explicit width/map, local original metadata+adapter range, and a **new** file. Refuses existing destinations or symlinks; staging is private and commits only after full readback. Reopen the v5 as a distinct non-target source. File scope offers **Inspect Kimi external wrapper**, **Replay Kimi external wrapper parents**, and **Probe Kimi external wrapper**. Copy complete JSON, including exact digest/map/shape. Fresh probes show exact selected coordinate over zero-anchored pixel bucket extrema, not one bar per coordinate, and preserve full values. An opened file does not retain a persisted provenance replay flag. No writing to source or target, training, receiver/router execution, runtime parity, semantic/quality claim or standard expert edit.

```text
weightlab-studio --export-kimi-wrapper CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin 1024 prefix NEW.moex
weightlab-studio --inspect-kimi-wrapper NEW.moex
weightlab-studio --verify-kimi-wrapper NEW.moex CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin
weightlab-studio --probe-kimi-wrapper NEW.moex VECTORS.json
```

Use `spread` instead of `prefix` for the second prespecified map. Vectors use the documented `weightlab.probes/1` input schema and exact selected external length. Plain math is binary64 on decoded stored coefficients; not original BF16/quantized-kernel behavior. The existing v2/v3/v4 bridge, probe and staging paths must refuse v5, never silently reinterpret it.

## Reproducible QA

Compile the optional `tests/kimi-wrapper-atomic-witness.cpp` against the native core and required non-entry-point translation units. It uses the exact local original source, deliberately cancels while staging a new file, then injects a distinct late destination and proves its bytes and absence of temporary residue. The supported native CI includes manufactured original-pin/canonical-manifest negatives and actual ninth-chunk receipt/copy containment, not pretrained bytes. `tests/verify-kimi-wrapper.mjs` verifies every local actual gathered byte and compares the full-width results against the previous independently validated source-only wrapper receipt.

[Exact original-byte, independent boundary, actual native and atomic QA](QA-KIMI-MOEX-V5.json).

A separate [literal receiver counterfactual](KIMI-WRAPPER-RECEIVER.md) replays both H1024 wrappers against authenticated originals and evaluates the hypothetical single-slot output only when the pinned Granite receiver's existing router selects it. This is not a new writable or general compatible target contract.
