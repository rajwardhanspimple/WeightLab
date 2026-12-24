> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../README.md), [integrated browser guide](../../BROWSER-WORKBENCH.md), [actual integration QA](../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../ARCHIVE-PROVENANCE.md#uploaded-source).

# Handoff Context — `moe` Agent (`swarm-moe-3ba56ee7`)

## 1. Current Workspace & Verification Status
- **Branch / Base Commit:** `swarm-moe-3ba56ee7` at `755615c` (`feat: add streaming ByteSliceSource, Sha256, TensorIO, and packedFp4 types`).
- **`node_modules` Junction:** Created (`cmd /c mklink /J node_modules C:\Users\rajwa\Downloads\w8smith2-\node_modules`), gitignored.
- **Files Modified So Far:** None (stopped during reconnaissance per coordinator directive #8; only `CONTEXT_moe.md` added).
- **`tsc --noEmit` (`npm run lint`):** Passes cleanly (exit code 0) on baseline `755615c`.
- **Offline Tests Verified on Baseline:** `npx tsx --test src/core/moeHealthEngine.test.ts src/core/expertEvaluator.test.ts src/core/expertProfile.test.ts src/core/expertStrategy.test.ts src/core/moex.test.ts src/core/moexCodec.test.ts` — 35/35 passed. (`src/core/moeEngine.test.ts` was NOT run because lines 422-425 make live `huggingface.co` requests.)

## 2. Completed & Verified Bugs/Files
- None yet (reconnaissance completed; implementation unstarted).

## 3. Partially Edited / Unfinished Files
- None (no source/test files edited yet).

## 4. Remaining Unstarted Bugs & Exact Next Steps
Strict file ownership: ONLY edit `src/core/moeEngine.ts`, `moeHealthEngine.ts`, `expertEvaluator.ts`, `expertProfile.ts`, `expertStrategy.ts`, `moex.ts`, `moexCodec.ts`, `schemas/moex.schema.json`, and their 7 `*.test.ts` files. Keep extensionless relative imports (`./tensorIO`, `./sha256`, etc.) and backwards-compatible signatures for `src/state/useWeightLabStore.ts` and `src/components/*.tsx`.

### Key Caller & Schema Constraints Discovered During Recon
- **`useWeightLabStore.ts` & UI Callers:**
  - `useWeightLabStore.ts:1560` calls `transformExpertBinarySlice(readRes.rawBytes, readRes.tensor.dtype, readRes.sliceShape, op)` (4 args). Use a 5th optional `packedFp4?: boolean` param AND track `readExpertProjectionBytes` buffers from `tensor.packedFp4` via a `WeakSet<Uint8Array>` (or shape check) so `useWeightLabStore.ts` automatically triggers the `packedFp4` float-domain transform guard without editing the store.
  - `wmapCodec.ts:417` calls `getExpertSliceByteRange(tensor, parsed.expertIndex)` without `expertCountOverride` and checks `patchBytes.byteLength === expected.byteLength`; `MoEWorkspace.tsx:361` calls `getExpertSliceByteRange` for 64B hex preview; `moexCodec.ts:1200` writes `logicalShape` that must satisfy `product(logicalShape) * bytesPerBlock / blockElements === byteLength`. Keep `sliceShape` matching raw byte layout for `U8` (`[rows, cols/2]`) and track unpacked dimensions via `tensor.packedFp4` (`rows`, `cols`) / optional fields.
  - `MoEHealthPanel.tsx:908-909` renders `m.reapScore`, `m.hopeUniqueness`, `m.swigluBalance`, `m.kurtosisRisk` (`toFixed`), and `wmapCodec.ts:690-700` reads `topBestExperts`/`topWorstExperts`. Keep all numeric fields on `MoEExpertHealthMetric` finite while removing `mulberry32` PRNG inside `analyzeMoEExpertHealth` (`moeEngine.ts:1797-1874`).
  - `MoEXExtractorPanel.tsx:172-180` passes `slotsPerExpert`, `depthCapacityRatio`, `modalityTag` in `familyConfigOverrides`; `schemas/moex.schema.json:151` intentionally sets `additionalProperties: true` on `MoEFamilyRoutingConfig` (keep it `true`, while `additionalProperties: false` applies on root, `SourceModelHeader`, `ExtractedExpertRecord`, `TensorBlobDescriptor`, `VerificationChecksumHeader`, `ResearchCitation`).
- **Stage-1 Foundation (`src/core/tensorIO.ts`):**
  - Already exports `TensorIO`, `makeStaticTensorIO`, `linkPackedFp4`, `decodePackedFp4Range`, `decodeTensorRange`, `decodeWholeTensor`, `streamSliceRows`.
  - Benchmarked `streamSliceRows` on `qwen4_35b_a3b_nvfp4`: `32 x 64 x 2048` takes 14.1 ms and `32 x 896 x 2048` takes 92.1 ms.

### Exact Implementation Plan for Next Agent
1. **`src/core/moeEngine.ts` (`UB-002`, `UB-012`, `US-004`, `US-005`, `US-006`):**
   - `getExpertSliceByteRange` (`:283-299`) & `readExpertProjectionBytes` (`:690`): for transposed `[H, E]` 2D routers (`shape[1] === numExperts && shape[0] !== numExperts`, or `gate_kernel` heuristic when `expertCountOverride` is omitted), return strided column metadata (`isStridedColumn`, `columnIndex`, `rowStrideBytes`, `elemBytes`), stride column `e` across all `H` rows in `readExpertProjectionBytes`, and handle transposed column patches in `buildCompositeSegmentsWithExpertPatches`. Also guard shared-expert `ffn_gate_inp_shexp` from shadowing `routerTensor` (`:374-382`).
   - Store a `WeakMap<MoELayerRecord, UnifiedModel>` in `extractMoEArchitecture` and expose an overlay-aware `makeMoETensorIO` so callers (`computeExpertBinaryDiff`, `moeHealthEngine`, `expertEvaluator`, `expertProfile`, `expertStrategy`) can use `decodePackedFp4Range` / `streamSliceRows` with overlays and real `*_scale`/`*_scale_2` tensors without breaking store signatures.
   - `transformExpertBinarySlice` & `adaptOrSpliceExpertBytes`: block float-domain ops (`scale`, `clamp`, `prune_threshold`, `prune_percent`, `gaussian_noise`) and float-domain blending/requantizing on `packedFp4` slices with explicit error messages while allowing `ablate`, `patch_byte`, and `exact_binary` splice.
   - `extractMoEArchitecture` (`:476-554`): delete `nearestMeasuredRealLayer` rotated-copy fallback (`((layerIndex * 131) % expertsPerLayer)`); mark unmeasured HF layers honestly (`metricsMeasured: false`, `metricsBasis: 'unmeasured'`, zero scores, empty `topKIndices`).
   - `analyzeMoEExpertHealth` (`:1778-1899`): delete `mulberry32` PRNG `hopeUniqueness` and `kurtosisRisk`, remove false FFN `"normalized output energy ||W||_2"` / router-bias RMS labels, and score deterministically from router saliency, `modifiedExperts`, `expertBinaryDiffs`, and optional real `deepScans`.
   - `readTensorRowWindowFloats` & `transplantCrossArchExpert` (`:2004-2455`): throw explicit error when no `rawBytes`/`source` exists (remove zero fallback at `:2031`), support `packedFp4` via `decodePackedFp4Range` + `streamSliceRows` for dense `down` columns instead of modulo wraparound `:2230-2240`.
2. **`src/core/moeHealthEngine.ts` (`US-006`, `US-008`):**
   - Handle `layer.metricsMeasured === false` in `computeLayerRouterHealth` (avoid false `over_dispersed` MESA warning on zero scores).
   - Remove hardcoded `0.05` scale in `decodePackedFp4E2M1Bytes` (`:617`); use `decodePackedFp4Range` / `streamSliceRows` via `TensorIO` when `packedFp4` is set.
   - Replace `16x64` toy submatrix in `computeSpectralMetricsFromMatrix` (`:500-518`) and `8192`-elem `decodeProjectionSample` (`:640-658`) with full-width row-aligned `streamSliceRows` (up to 64 sampled full rows for Gram `r x r` Jacobi spectra), real full-matrix excess kurtosis + `>4σ` outliers + 16-elem block-range risk, full-row dead-neuron detection across all `ffnDim` neurons (`gate`/`up` row norms + `down` col norms), `down_proj` crest & column-norm dominance, and 4,096-elem decoded sibling-twin cosine scans (`decodePackedFp4Range` for `packedFp4`).
3. **`src/core/expertEvaluator.ts`, `expertProfile.ts`, `expertStrategy.ts` (`UB-003`, `US-008`):**
   - Replace `16x32` (`512` weights) in `expertEvaluator.ts` and `64x48` (`3072` weights) in `expertProfile.ts` with row-aligned `streamSliceRows` over real `cols = hiddenDim` / `ffnDim` and `decodePackedFp4Range` when `packedFp4` is set.
   - Remove `archGain * 3.2` (`expertProfile.ts:296-297`) and all silent zero `Float32Array` fallbacks when byte sources are missing (`expertEvaluator.ts:323`, `expertProfile.ts:240`, `expertStrategy.ts:737` — throw explicit errors).
   - Update `expertStrategy.ts` alignment (`evaluateAlignedLayerExperts`) and `expertEvaluator.ts` (`generateSwapConfidenceReport`) to use row-aligned full-width weight probes rather than 64-weight gate-only slices or PRNG health.
4. **`src/core/moexCodec.ts` & `schemas/moex.schema.json` (`UB-011`, `UB-012`, `UB-013`, `BUG-011`):**
   - Fix `readExactRouterRowBytes` (`:1033-1069`) for transposed `[H, E]` router column extraction.
   - Fix `readClusterSlice` (`:1321-1391`) so dense virtual clusters slice full `[clusterRows, hiddenDim]` rows for `gate`/`up` and column-aligned `[hiddenDim, clusterWidth]` weights for `ffn_down` without flipped shapes (accounting for `packedFp4` U8 `cols * 2`).
   - Align `MOEX_EXPX_JSON_SCHEMA` (`:157-249`) completely with `schemas/moex.schema.json` (including `$defs`, `properties` inside `experts.items`, `TensorBlobDescriptor`, `additionalProperties`), and replace partial checks in `validateMoexManifestAgainstExpxSchema` (`:759-864`) with a full recursive Draft 2020-12 JSON Schema validator checking `role` enum, `additionalProperties: false`, `encoding === 'raw_quantized_exact'`, `scaleTensorId`, `routingMechanism` enum, `$ref`, and `Math.ceil(product(logicalShape) / blockElements) * bytesPerBlock === byteLength` (or exact block byte length invariant). Check `schemas/moex.schema.json` `byteLength` vs `logicalShape` / `blockElements` / `bytesPerBlock` alignment too.
5. **Tests (all 7 `*.test.ts` files):**
   - Remove live `huggingface.co` calls in `moeEngine.test.ts:402-464`; test split-expert + transposed ERGO `[H, E]` routers with mocked `ByteSliceSource`, packedFp4 guard/decoding, layers `0..N-1` unmeasured honest behavior, and dynamic layer counts (`3, 5, 64`).
   - Remove fixed `0.05` test in `moeHealthEngine.test.ts:128-137` and verify real `F8_E4M3` packed NVFP4 scales (`decodePackedFp4Range`).
   - Add negative `.moex` schema tests (invalid `role`, `additionalProperties`, invalid `encoding`, `routingMechanism`, shape/`byteLength` mismatch) and full-row math tests across `expertEvaluator.test.ts`, `expertProfile.test.ts`, `expertStrategy.test.ts`, `moex.test.ts`, `moexCodec.test.ts`.
   - Run `npm run lint` and `npx tsx --test src/core/moeEngine.test.ts src/core/moeHealthEngine.test.ts src/core/expertEvaluator.test.ts src/core/expertProfile.test.ts src/core/expertStrategy.test.ts src/core/moex.test.ts src/core/moexCodec.test.ts`.
