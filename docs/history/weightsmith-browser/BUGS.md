> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../README.md), [integrated browser guide](../../BROWSER-WORKBENCH.md), [actual integration QA](../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../ARCHIVE-PROVENANCE.md#uploaded-source).

# Discovered Bugs & Fix Status

Only bugs discovered during the system audit are listed below, along with whether each bug was **Fixed** or **Not Fixed**.

## Summary

| ID | Status | Severity | Location | Summary |
| --- | --- | --- | --- | --- |
| BUG-001 | Fixed | Critical | `src/core/quantCodecs.ts` | `quantizeBlock` missing `Q5_1`, `Q5_K`, and `Q2_K` returned empty buffers, zero-wiping edited blocks |
| BUG-002 | Fixed | High | `src/core/quantCodecs.ts` | Missing `F8_E5M2`, `U16`, `U32`, `U64` encoders and unguarded `BigInt` throws on `NaN`/`Infinity` |
| BUG-003 | Fixed | Critical | `src/state/useWeightLabStore.ts` | In-memory checkpoint export silently dropped `expertSliceOverlays` and `layerBinaryOverrides` |
| BUG-004 | Fixed | Critical | `src/state/useWeightLabStore.ts` | Exporting a >24 MB windowed disk-backed tensor to `.npy` wrote truncated data with full `logicalShape` |
| BUG-005 | Fixed | High | `src/state/useWeightLabStore.ts` | `commitFloatEdit` decoded windowed tensor overlays using full `elementCount`, zero-padding past the window |
| BUG-006 | Fixed | High | `src/state/useWeightLabStore.ts` | `promoteTensorPrecision` allowed promoting windowed >24 MB disk-streamed tensors, corrupting tail dtype layout |
| BUG-007 | Fixed | High | `src/core/moeEngine.ts`, `src/state/useWeightLabStore.ts` | `captureFullLayerClipboard` ignored `layerBinaryOverrides`, dropping transplanted weights on re-copy |
| BUG-008 | Fixed | High | `src/core/moeEngine.ts` | `buildCompositeSegmentsWithExpertPatches` did not deduplicate/clamp overlapping offsets, inflating tensor byteLength |
| BUG-009 | Fixed | Medium | `src/core/moexCodec.ts` | `extractExpertsToMoex` looked up `modifiedExperts` with wrong key format, always emitting `modifiedFromBase: false` |
| BUG-010 | Fixed | Medium | `src/core/moexCodec.ts` | `extractExpertsToMoex` generated filename from requested `options.layerIndex` instead of resolved fallback layer |
| BUG-011 | Fixed | High | `src/core/moexCodec.ts` | `parseMoex`, `readExactRouterRowBytes`, and manifest validator lacked bounds, JSON error, count, and integer checks |
| BUG-012 | Fixed | Medium | `schemas/moex.schema.json` | Schema omitted `encoding`, `scaleTensorId`, and standardized sidecar/routing tensor roles |
| BUG-013 | Fixed | High | `src/core/ggufCodec.ts` | `BinaryWriter` crashed on `NaN`/`Infinity` in `u64`/`i64`; `buildGGUFHeaderBytes` serialized 7 numeric metadata types as `STRING` |
| BUG-014 | Fixed | Medium | `src/core/weightMath.ts`, `src/core/moeEngine.ts` | `prune_percent` with `0%` zeroed minimum-magnitude weights instead of pruning zero elements |
| BUG-015 | Fixed | Medium | `src/core/weightMath.ts` | `computePairwiseDiff` reported `cosineSimilarity = 1` when one vector was zero and the other non-zero |
| BUG-016 | Fixed | High | `src/core/wmapCodec.ts` | `parseWmap` did not validate `tile_lod_dims` or `tile_offset` bounds against payload length |
| BUG-017 | Fixed | Medium | `src/core/formatsCodec.ts` | ONNX parser omitted packed `int64_data` and unpacked `double_data`; `parseNpy` v2 threw `RangeError` on 10–11B inputs |
| BUG-018 | Fixed | Medium | `src/state/useWeightLabStore.ts` | `revertTensor` left orphaned `modifiedExperts`/`expertBinaryDiffs`; `.moex` splice hardcoded `projections` omitting `router` |
| BUG-019 | Fixed | Medium | `src/components/MetadataLedgerWorkspace.tsx` | Metadata validator accepted negative integers for `UINT*` keys and empty strings as `0` |
| BUG-020 | Fixed | High | `src/components/DiffMergeWorkspace.tsx` | Diff heatmap allocated raw `cols × rows` canvas with no downsampling cap, risking OOM on large tensors |
| BUG-021 | Fixed | Medium | `src/components/MoEXExtractorPanel.tsx`, `src/components/ExportVerifyModal.tsx` | Synchronous `URL.revokeObjectURL`, stale `selectedFamily` on model switch, and undisposed Three.js GLB export group |
| BUG-022 | Fixed | Medium | `src/core/quantCodecs.ts` | `inspectTensorBlock` / `patchQuantizedBlockField` now expose full individual field micro-editing for `Q5_0`, `Q5_1`, `Q8_1`, `Q2_K`, `Q3_K`, `Q5_K`, `Q6_K`, and `Q8_K` |
| BUG-023 | Fixed (≤1.5 GB) / Browser-Guarded | Low | `src/components/ExportVerifyModal.tsx` | Added chunked streaming Blob fallback (≤1.5 GB) when `showSaveFilePicker` is absent, with explicit browser RAM boundary guidance for >1.5 GB files |

> **Full Forensic Remediation:** All 34 follow-up functional bugs (`UB-001`–`UB-034`), 11 synthetic/deceptive fallback paths (`US-001`–`US-011`), residuals of `BUG-011`, `BUG-014`, `BUG-017`, `BUG-021`, `BUG-022`, and `BUG-023`, plus schema/doc/test drift are tracked and verified in [`UNSOLVED_BUGS.md`](./UNSOLVED_BUGS.md).

---

## Detailed Bug Log

### BUG-001 — Missing `Q5_1`, `Q5_K`, and `Q2_K` block quantizers
- **Status:** Fixed
- **Severity:** Critical
- **Location:** `src/core/quantCodecs.ts` (`quantizeBlock`)
- **Cause:** `dequantizeBlock` supported `Q5_1`, `Q5_K`, and `Q2_K`, but `quantizeBlock` fell through to `return new Uint8Array(0)`. Any single-cell or bulk edit on those dtypes wrote zero bytes into the output buffer, silently wiping the block to zeros.
- **Resolution:** Implemented bit-exact block quantizers for `Q5_1` (24B), `Q5_K` (176B), and `Q2_K` (84B) matching `dequantizeBlock`.

### BUG-002 — Incomplete scalar/tensor dtype encoders and `BigInt` crash on non-finite values
- **Status:** Fixed
- **Severity:** High
- **Location:** `src/core/quantCodecs.ts` (`f32ToF8E5M2`, `encodeScalarFloatBytes`, `encodeFloat32ToTensorBytes`)
- **Cause:** `F8_E5M2`, `U16`, `U32`, and `U64` (plus `I64` in `encodeScalarFloatBytes`) were absent and silently fell back to 4-byte `F32`, corrupting byte layouts. `I64` called `BigInt(Math.round(v))` without checking `Number.isFinite(v)`, throwing `RangeError` on `NaN` or `Infinity`.
- **Resolution:** Added `f32ToF8E5M2`, added `F8_E5M2`/`U16`/`U32`/`I64`/`U64` branches to both encoders, and guarded integer/`BigInt` conversions against non-finite values.

### BUG-003 — In-memory export silently discarded MoE expert edits and layer overrides
- **Status:** Fixed
- **Severity:** Critical
- **Location:** `src/state/useWeightLabStore.ts` (`buildVerifiedExport`)
- **Cause:** The standard in-memory export path checked `rawOverlays` and `getResolvedFloats` but never applied `expertSliceOverlays` or `layerBinaryOverrides`. Edits, pastes, and `.moex` injections on in-memory MoE checkpoints were silently omitted from exported files.
- **Resolution:** Materialized `buildCompositeSegmentsWithExpertPatches` during in-memory export, preserving exact raw bytes on native-format export and decoding patched bytes for cross-format conversion.

### BUG-004 — Windowed disk-backed `.npy` export produced truncated/corrupt files
- **Status:** Fixed
- **Severity:** Critical
- **Location:** `src/state/useWeightLabStore.ts` (`buildVerifiedExport`)
- **Cause:** On >24 MB disk-backed tensors (`windowedTensors`), `getResolvedFloats` returns only the hydrated head window while `serializeNpy` wrote the full `rec.logicalShape` header, creating a `.npy` payload shorter than its declared shape.
- **Resolution:** Blocked `.npy` export on windowed tensors with a descriptive error directing the user to select a smaller tensor or export in native streaming format.

### BUG-005 — `commitFloatEdit` over-decoded windowed tensors
- **Status:** Fixed
- **Severity:** High
- **Location:** `src/state/useWeightLabStore.ts` (`commitFloatEdit`)
- **Cause:** Passed `rec.elementCount` instead of `nextFloats.length` to `decodeTensorBytesToFloat32` when `windowedTensors.has(tensorName)`, allocating an oversized float buffer padded with trailing zeros.
- **Resolution:** Decoded with `windowedTensors.has(tensorName) ? nextFloats.length : rec.elementCount`.

### BUG-006 — Precision promotion corrupted >24 MB windowed disk-backed tensors
- **Status:** Fixed
- **Severity:** High
- **Location:** `src/state/useWeightLabStore.ts` (`promoteTensorPrecision`)
- **Cause:** Re-encoded only the hydrated head window into `F16`/`Q8_0`/`F32` while leaving the unhydrated disk tail in the original quantization dtype.
- **Resolution:** Guarded `promoteTensorPrecision` to block promotion on `windowedTensors` with a warning toast.

### BUG-007 — Full-layer clipboard dropped `layerBinaryOverrides` on copy/paste
- **Status:** Fixed
- **Severity:** High
- **Location:** `src/core/moeEngine.ts` (`captureFullLayerClipboard`), `src/state/useWeightLabStore.ts` (`pasteMoeClipboard`)
- **Cause:** `captureFullLayerClipboard` hashed `layerBinaryOverrides` for `fingerprintSha256` but populated `layerSources[proj]` from the unmodified base `t.source`/`t.rawBytes`. Re-copying a previously pasted layer silently reverted to base weights.
- **Resolution:** Added `compositeSegments` to `MoELayerBinarySourceRef`, captured `layerBinaryOverrides` into it, and honored `srcRef.compositeSegments` in `pasteMoeClipboard`.

### BUG-008 — Overlapping/duplicate expert slice overlays inflated tensor byteLength
- **Status:** Fixed
- **Severity:** High
- **Location:** `src/core/moeEngine.ts` (`buildCompositeSegmentsWithExpertPatches`)
- **Cause:** Multiple overlay keys mapping to the same or overlapping byte offset were appended sequentially without deduplication or cursor checks, growing emitted tensor bytes past `tensor.byteLength` and corrupting downstream offsets.
- **Resolution:** Deduplicated patches by start offset, validated `[start, start + len] <= tensor.byteLength`, and skipped overlapping patches with `p.start < cursor`.

### BUG-009 — `.moex` extractor always wrote `modifiedFromBase: false`
- **Status:** Fixed
- **Severity:** Medium
- **Location:** `src/core/moexCodec.ts` (`extractExpertsToMoex`)
- **Cause:** Looked up `modifiedExperts` using `${layer.layerIndex}:${expIdx}`, whereas the store indexes entries using `makeExpertIdKey` (`L${layerIndex}:E${expertIndex}`).
- **Resolution:** Checked canonical `L${layer.layerIndex}:E${expIdx}` first with fallback to `${layer.layerIndex}:${expIdx}`.

### BUG-010 — `.moex` filename used requested layer index after fallback
- **Status:** Fixed
- **Severity:** Medium
- **Location:** `src/core/moexCodec.ts` (`extractExpertsToMoex`)
- **Cause:** When `options.layerIndex` was absent and fell back to `arch.layers[0]`, the generated filename still interpolated `options.layerIndex`.
- **Resolution:** Used `extractedExperts[0].layerIndex` when building the output filename.

### BUG-011 — Hardening gaps in `.moex` parser, router row reader, and schema validator
- **Status:** Fixed
- **Severity:** High
- **Location:** `src/core/moexCodec.ts` (`parseMoex`, `readExactRouterRowBytes`, `validateMoexManifestAgainstExpxSchema`)
- **Cause:** `parseMoex` did not bounds-check `manifestLen`, wrap `JSON.parse` in `try/catch`, verify header `expertCount`/`tensorCount` against manifest, or verify `alignedPayloadBytes`; `readExactRouterRowBytes` lacked negative/out-of-bounds `expertIndex` guards; `validateMoexManifestAgainstExpxSchema` missed integer checks and required fields.
- **Resolution:** Added full bounds, error handling, header-vs-manifest count validation, `alignedPayloadBytes` check, router row bounds check, and complete required-field/integer schema validation. Follow-up (`UB-013`) enforced the full `role` enum, `routingMechanism` enum, `encoding: 'raw_quantized_exact'`, optional `scaleTensorId`, `additionalProperties: false`, and shape-vs-`byteLength` consistency checks.

### BUG-012 — `schemas/moex.schema.json` missing standardized tensor descriptor fields and roles
- **Status:** Fixed
- **Severity:** Medium
- **Location:** `schemas/moex.schema.json`
- **Cause:** `TensorBlobDescriptor` omitted `"encoding": { "const": "raw_quantized_exact" }`, optional `"scaleTensorId"`, and standardized roles `"quant_scale_sidecar"`, `"soft_slot_phi"`, and `"hierarchical_coarse_router"`.
- **Resolution:** Added the missing properties and role enum entries to `schemas/moex.schema.json`.

### BUG-013 — GGUF writer `BigInt` crash and silent metadata type downgrade
- **Status:** Fixed
- **Severity:** High
- **Location:** `src/core/ggufCodec.ts` (`BinaryWriter.u64`, `BinaryWriter.i64`, `buildGGUFHeaderBytes`)
- **Cause:** `BinaryWriter.u64`/`i64` threw `RangeError` when given `NaN`/`Infinity`. `buildGGUFHeaderBytes` only mapped `UINT32`, `INT32`, `FLOAT32`, `BOOL`, and `STRING` when `ggufTypeId` was absent, silently downgrading `UINT8`, `INT8`, `UINT16`, `INT16`, `UINT64`, `INT64`, and `FLOAT64` to `STRING`.
- **Resolution:** Guarded `u64`/`i64` against non-finite inputs and mapped all GGUF scalar metadata `valueType` strings to their proper `GGUFValueType` enum IDs.

### BUG-014 — `prune_percent` at `0%` zeroed minimum-magnitude weights
- **Status:** Fixed
- **Severity:** Medium
- **Location:** `src/core/weightMath.ts` (`applyBulkOp`), `src/core/moeEngine.ts` (`transformExpertBinarySlice`)
- **Cause:** When `percent === 0`, `cutIdx` evaluated to `0` (`sample[0]`), and the `<= cutoff` comparison zeroed all elements equal to the minimum magnitude.
- **Resolution:** Skipped pruning (or used negative threshold) whenever `pct <= 0`, and removed residual dead no-op arithmetic (`- (pct < 100 ? 0 : 0)`) in `src/core/weightMath.ts`.

### BUG-015 — `computePairwiseDiff` returned `cosineSimilarity = 1` for zero vs. non-zero tensors
- **Status:** Fixed
- **Severity:** Medium
- **Location:** `src/core/weightMath.ts` (`computePairwiseDiff`)
- **Cause:** Returned `1` whenever `Math.sqrt(normA * normB) < 1e-12`, conflating identical zero tensors with one zero and one non-zero tensor.
- **Resolution:** Returned `1` only when both `normA < 1e-12` and `normB < 1e-12`, and `0` when only one norm is zero.

### BUG-016 — Missing bounds validation in `.wmap` parser
- **Status:** Fixed
- **Severity:** High
- **Location:** `src/core/wmapCodec.ts` (`parseWmap`)
- **Cause:** Did not validate `tm.tile_lod_dims` positivity or `tm.tile_offset + chunkByteLen <= payloadBytes.byteLength`, allowing malformed `.wmap` files to throw uncaught `RangeError`s.
- **Resolution:** Added explicit dimension and byte-range validation throwing descriptive errors.

### BUG-017 — ONNX tensor decoding gaps and NPY v2 short-buffer crash
- **Status:** Fixed
- **Severity:** Medium
- **Location:** `src/core/formatsCodec.ts` (`decodeTensorProto`, `parseNpy`)
- **Cause:** ONNX `decodeTensorProto` did not decode packed `int64_data` (field 7, wireType 2) or unpacked `double_data` (field 10, wireType 1). `parseNpy` checked `bytes.byteLength < 10` but read 4 bytes at offset 8 for NPY v2+ headers, throwing `RangeError` on 10–11 byte inputs.
- **Resolution:** Added packed `int64_data` and unpacked `double_data` decoding to ONNX parser (upgraded in `UB-018` to preserve full 64-bit `BigInt64Array`/`Float64Array` precision directly into raw bytes without `Float32Array` truncation) and added `bytes.byteLength < 12` guard for NPY v2+.

### BUG-018 — Orphaned MoE state on `revertTensor` and inaccurate `.moex` splice provenance
- **Status:** Fixed
- **Severity:** Medium
- **Location:** `src/state/useWeightLabStore.ts` (`revertTensor`, `injectMoexExpertIntoActiveModel`)
- **Cause:** `revertTensor` cleared `layerBinaryOverrides` and `expertSliceOverlays` without removing orphaned `modifiedExperts`/`expertBinaryDiffs` entries or bumping `hydrationRevision`. `injectMoexExpertIntoActiveModel` hardcoded `projections: ['gate', 'up', 'down']` even when `router` was spliced.
- **Resolution:** Cleaned up orphaned `modifiedExperts`/`expertBinaryDiffs` and bumped `hydrationRevision` on revert; dynamically recorded spliced projections (including `'router'`).

### BUG-019 — Metadata ledger accepted invalid `UINT*` and empty numeric values
- **Status:** Fixed
- **Severity:** Medium
- **Location:** `src/components/MetadataLedgerWorkspace.tsx` (`validateAndCoerce`)
- **Cause:** Accepted negative integers for `UINT*` keys (wrapping around in unsigned serialization) and accepted empty/whitespace strings as `0` because `Number("") === 0`.
- **Resolution:** Rejected empty trimmed strings for numeric types and rejected `n < 0` for `UINT*` types.

### BUG-020 — Unbounded diff heatmap canvas allocation in `DiffMergeWorkspace`
- **Status:** Fixed
- **Severity:** High
- **Location:** `src/components/DiffMergeWorkspace.tsx`
- **Cause:** Set `canvas.width = cols; canvas.height = rows` directly, which can exceed browser canvas limits or exhaust RAM on large matrices (e.g., 151,936 × 2,048).
- **Resolution:** Capped diff heatmap canvas dimensions to 256 × 256 using stride sampling.

### BUG-021 — Premature download URL revocation, stale family state, and GLB Three.js memory leak
- **Status:** Fixed
- **Severity:** Medium
- **Location:** `src/components/MoEXExtractorPanel.tsx`, `src/components/ExportVerifyModal.tsx`
- **Cause:** Both components revoked Blob URLs synchronously right after `a.click()`, risking aborted downloads. `MoEXExtractorPanel` did not reset `selectedFamily` when switching models. `ExportVerifyModal` never disposed geometries/materials produced by `buildFullModel3DGroup` after `.glb` export.
- **Resolution:** Deferred `URL.revokeObjectURL` by 10 seconds across `MoEXExtractorPanel`, `ExportVerifyModal`, `GradientsWorkspace`, and `MoEHealthPanel` (`UB-027`), synced `selectedFamily` via `useEffect` on `model.id`, and disposed all meshes' geometries and materials in a `finally` block (including `.ply` full-model export in `UB-029`).

### BUG-022 — Block micro-editor support for `Q5_0`, `Q5_1`, `Q8_1`, `Q2_K`, `Q3_K`, `Q5_K`, `Q6_K`, and `Q8_K`
- **Status:** Fixed
- **Severity:** Medium
- **Location:** `src/core/quantCodecs.ts` (`inspectTensorBlock`, `patchQuantizedBlockField`)
- **Cause:** Individual block field inspection/patching previously only modeled `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q6_K`, `MXFP4`, and `NVFP4`, omitting `Q5_0`, `Q5_1`, `Q8_1`, `Q2_K`, `Q3_K`, `Q5_K`, and `Q8_K`.
- **Resolution:** Implemented full bit-accurate field inspection and surgical field patching (`d`, `dmin`, `s`, high-bit masks `qh`, packed sub-block scales, and exact per-element nibbles/quants with exact blast radius) for `Q5_0`, `Q5_1`, `Q8_1`, `Q2_K`, `Q3_K`, `Q5_K`, `Q6_K`, and `Q8_K` in `src/core/quantCodecs.ts`, verified by unit tests in `src/core/remediation.test.ts`.

### BUG-023 — Multi-GB composite-patched streaming save without File System Access API
- **Status:** Fixed (≤1.5 GB) / Browser-Guarded
- **Severity:** Low
- **Location:** `src/components/ExportVerifyModal.tsx` (`streamArtifactToDisk`)
- **Cause:** Previously, browsers lacking `window.showSaveFilePicker` (e.g., Firefox/Safari) failed immediately on any composite-patched streaming export.
- **Resolution:** Implemented a chunked `BlobPart[]` streaming assembly fallback for artifacts up to 1.5 GB (with deferred `URL.revokeObjectURL` cleanup), while retaining a clear, explicit browser-memory error with Chrome/Edge File System Access guidance for multi-GB (>1.5 GB) files that cannot fit in browser RAM without `showSaveFilePicker`.
