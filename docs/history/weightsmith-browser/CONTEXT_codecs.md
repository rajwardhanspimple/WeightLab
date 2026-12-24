> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../README.md), [integrated browser guide](../../BROWSER-WORKBENCH.md), [actual integration QA](../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../ARCHIVE-PROVENANCE.md#uploaded-source).

# Handoff Context — `@codecs` (`swarm-codecs-68d1324e`)

## Workspace & Environment
- **Branch:** `swarm-codecs-68d1324e` (based on `755615c`, Stage-1 foundation).
- **Dependencies:** `node_modules` directory junction created to `C:\Users\rajwa\Downloads\w8smith2-\node_modules` (gitignored; `git status` clean of untracked `node_modules`).
- **Strict File Ownership:** Only `src/core/quantCodecs.ts`, `ggufCodec.ts`, `formatsCodec.ts`, `wmapCodec.ts`, `weightMath.ts`, `colormaps.ts`, `meshExport.ts`, `codecs.test.ts`. Never touch `types.ts`, `moe*.ts`, `hf*.ts`, `demoModels.ts`, `useWeightLabStore.ts`, `components/*.tsx`, `BUGS.md`, `UNSOLVED_BUGS.md`, or `git push`.

## Partially Edited / Checkpointed Files (Implemented, Not Yet Test-Run)
The following 3 files were edited and checkpointed before the `#8` quota stop; **`npx tsx --test src/core/codecs.test.ts` was NOT re-run after these edits** (baseline before edits was 23/23 pass):

1. **`src/core/quantCodecs.ts`** (UB-001, BUG-022, UB-006 helper):
   - Removed silent `MAX_SAFE_DECODED_FLOATS` default cap in `decodeTensorBytesToFloat32(rawBytes, dtype, elementCount, maxElements?, littleEndian = true)` while preserving `MAX_SAFE_DECODED_FLOATS` export and explicit `maxElements` support.
   - Added optional `littleEndian = true` parameter to `dequantizeBlock`, `decodeTensorBytesToFloat32`, `inspectTensorBlock`, `patchQuantizedBlockField`, and `patchQuantizedElementCode`.
   - Implemented full field inspection & bit-isolated patching in `inspectTensorBlock` and `patchQuantizedBlockField` for `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`, plus element-level `ql_*`/`qh_*` fields on `Q6_K`, using shared bit helpers (`writeBitField`, `getQ3Scale`, `setQ3Scale`, `getQ2KPositions`, `getQ3KPositions`, `getQ5KPositions`, `getQ6KPositions`).
   - Added exported `patchQuantizedElementCode` (with overloads for `(inspection, newCode, littleEndian?)` and `(blockBytes, dtype, indexInBlock, newCode, littleEndian?)`) supporting `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `MXFP4`, `NVFP4`.
   - Added exported `blastRadius(inspection, fieldId?, colsOverride?)` (backed by `inspectionShapeMeta` WeakMap) returning exact sub-block/single-element blast radius coordinates; fixed `NVFP4` `blastRadiusCoords` in `inspectTensorBlock` to its active 16-element sub-block.

2. **`src/core/ggufCodec.ts`** (UB-001, UB-006):
   - `parseGGUFInternal`: when big-endian header detected (`!littleEndian`), now sets `isReadOnly: !littleEndian` (`true`), pushes explicit warning (`"Big-endian GGUF header detected: multi-byte scalars/blocks normalized for safe inspection; model opened read-only (editing and export disabled)."`), sets `isRawOnly: isRawOnly || (!littleEndian && isDiskBacked)`, and runs `normalizeBigEndianTensorBytes(rawSlice, spec.name)` on in-memory BE payloads.
   - `buildGGUFHeaderBytes`: throws on unsupported dtypes instead of defaulting to `GGMLType.F32`, rejects `removed` GGML types, and validates `t.byteLength === Math.ceil(elemCount / spec.blockElements) * spec.bytesPerBlock` against `logicalShape`.

3. **`src/core/formatsCodec.ts`** (UB-007, UB-018, UB-019, UB-020, UB-022):
   - SafeTensors: added `SAFETENSORS_DTYPE_BYTES` & `expectedSafetensorsByteLength`, validated `byteLength === expectedBytes` in `parseSafetensorsHeaderInternal`, `serializeSafetensors`, and `serializeSafetensorsStreamingParts`; called `linkPackedFp4(tensors)` from `./tensorIO` in both `parseSafetensorsHeaderInternal` and `parseShardedSafetensorsStreaming`; removed silent `'F32'` fallback in serialization so unencodable dtypes throw cleanly.
   - ONNX: updated `decodeTensorProto` + `parseONNX` to preserve true 64-bit precision for `int64_data` (`BigInt.asIntN(64, ...)` + `BigInt64Array`/`DataView.setBigInt64`), `uint64_data` (tag 11), `double_data` (`Float64Array`/`DataView.setFloat64`), and `int32_data` (direct `DataView` writes without `Float32Array.from`), and compute real blob `byteOffset` (`rawDataOffset ?? inlineBlobOffset ?? wrapperOffset`) rather than `TensorProto` wrapper offset.
   - NPY: added `resolveNpyDescr` and `transposeFortranToCOrder`; added support for `<u2`/`<u4`/`<u8`/`|b1` and big-endian `'>'`, strict `unknown descr` rejection, exact payload `byteLength` vs `shape * bpe` validation, Fortran-to-C transposition, and auto-upgrade to NPY v2 when header > 65535B in `serializeNpy`.

## Current `npm run lint` (`tsc --noEmit`) Status
- **Exit code 1** — **single type error** in `src/core/formatsCodec.ts(1227,5)`:
  - `Type 'Uint8Array<ArrayBufferLike>' is not assignable to type 'Uint8Array<ArrayBuffer>'` on `rawSlice = transposeFortranToCOrder(...)` in `parseNpy`.
  - **1-line fix for next agent:** change `let rawSlice = bytes.slice(...)` to `let rawSlice: Uint8Array = bytes.slice(...)` (or type `transposeFortranToCOrder` return as `Uint8Array<ArrayBuffer>`). No other TypeScript errors exist in the repo.

## Remaining Unstarted Bugs & Exact Next Steps
1. Fix the 1-line TS2322 annotation at `src/core/formatsCodec.ts:1227`.
2. **UB-004 & UB-005 (`src/core/weightMath.ts:739-1037`):**
   - `verifyExportIntegrity`: remove `!sameFormat ||` bypass (`:838`), enforce tensor table parity across formats (handling single-tensor `.npy` exports cleanly alongside multi-tensor `gguf`/`safetensors`/`onnx`), check modified/promoted tensor byteLengths and non-finite values, and emit full 64-hex SHA-256 (remove `.slice(0, 16)`).
   - `verifyStreamingExportIntegrity`: rewrite using incremental `Sha256` + `toHex` from `./sha256` to hash FULL streamed tensor byte ranges in chunks (no 64 KB head-only slice, no `.slice(0, 16)` truncation); set `verifiedUntouchedCount`, `sampledUntouchedCount`, and `untouchedSkippedCount` honestly (`verifiedUntouchedCount` = actual full-hashed matched count, `untouchedSkippedCount` = `untouchedTensorCount - sampled.length`; hash 100% when small e.g. <= 32 MB total untouched bytes).
3. **US-001, US-002, US-003 (`src/core/wmapCodec.ts`):**
   - `recordWmap`: throw explicitly when unhydrated disk tensors (`elementCount > 0 && vals.length === 0`) have no `rawBytes` or decodable `source` (or hydrate via `./tensorIO` when `source` exists & `!isRawOnly`) instead of writing zero tiles/stats.
   - `parseWmap`: set `wmap.runnable_weights` to `false` always (fixing `:368-373` vs `isRawOnly: true` contradiction) and verify `binaryPatches` offsets + full 64-hex `sha256` via `./sha256`.
   - `validateMoECrossModelPatches`: decode & finite-check 100% of patch elements/blocks (remove `Math.min(4096, ...)` cap), recompute full 64-hex SHA-256 via `./sha256`, and require `/^[0-9a-f]{64}$/i` on `tr.sha256` (remove `tr.sha256.length < 16` check). Note `moeEngine.ts:2436-2439` sets `combinedSha256` from 64 KB heads of projections — keep `moeEngine.test.ts:368-392` passing!
   - `recordMoEWmap`: remove `r=4,c=4` fake tiles, `previewRms ?? 0.14`, and uniform `new Array(16).fill(1)` `histBins`; compute real `computeTensorStats` + `computeLodChannels` (up to `8x8`) from resolved floats / `rawBytes` / sampled real blocks from `t.source`, or throw cleanly on unhydrated tensors lacking any source.
4. **UB-021 / UB-029 helper (`src/core/meshExport.ts:50-152`):**
   - Export `exportGroupToPLY(group: THREE.Object3D): Uint8Array` merging transformed mesh vertices/colors/indices in world space.
   - Update `buildFullModel3DGroup` and add `export async function buildFullModel3DGroupAsync(...)` to track/flag unhydrated tensors (`group.userData.unhydratedTensors`, `unhydratedCount`, `hydratedCount`, `hasUnhydratedTensors`, `mesh.userData.unhydrated`, optional `skipUnhydrated`/`strict`/`hydrateFromSource`) instead of silently treating empty floats as flat 0 geometry.
5. **UB-034 & BUG-014 (`src/core/colormaps.ts:80`, `src/core/weightMath.ts:346`):**
   - `colormaps.ts:80`: `if (v === 0) return (0).toFixed(digits);`.
   - `weightMath.ts:346`: remove dead `- (pct < 100 ? 0 : 0)`.
6. **`src/core/codecs.test.ts`:**
   - Remove `4_194_304` truncation lock-in (`:932` & verify full `26_214_400` / `8_388_608` decodes on 26B/35B tensors) and weak `>= 10` streaming assert (`:674`).
   - Add regression tests for `Q5_0`/`Q5_1`/`Q2_K`/`Q3_K`/`Q5_K` inspection/patching/blastRadius, `F8_E4M3` encode/decode, cross-format `verifyExportIntegrity` mismatch detection, full-stream tail-corruption detection & honest counts in `verifyStreamingExportIntegrity`, BE GGUF read-only + decode, NPY BE/Fortran/v2/`<u2`/`<u4`/`<u8`/`|b1`, ONNX `I64`/`F64` precision + real blob offsets, SafeTensors mismatch/quantized-dtype rejection & `packedFp4` linking, `.wmap` v2 full validation + `runnable_weights === false`, `meshExport` `exportGroupToPLY` + unhydrated tracking, and `formatNumber(0, 3)`.
7. Run `npm run lint`, `npx tsx --test src/core/codecs.test.ts`, and `npx tsx --test src/core/moex.test.ts` (and non-HF tests in `moeEngine.test.ts`) until 100% pass, then commit cleanly.
