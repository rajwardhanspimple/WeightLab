> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../README.md), [integrated browser guide](../../BROWSER-WORKBENCH.md), [actual integration QA](../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../ARCHIVE-PROVENANCE.md#uploaded-source).

# Context Handoff: `hfstore`

**Branch:** `swarm-hfstore-acd77ff0`  
**Workspace:** `C:\Users\rajwa\.gemini\antigravity\worktrees\c92e3b87-37f3-4f7b-9a29-58a0c8f059f0\swarm-hfstore-acd77ff0`  
**`node_modules` junction:** Created (`node_modules -> C:\Users\rajwa\Downloads\w8smith2-\node_modules`, gitignored).  
**Foundation commit on `main`:** `755615c` (`src/core/byteSource.ts`, `src/core/sha256.ts`, `src/core/tensorIO.ts`, `src/core/types.ts`).

---

## 1. Completed & Checked Files

1. **`server.ts`** (edited, `tsc --noEmit` verified)
   - Updated error status mapping in `/api/hf/model` and `/api/hf/tensor-slice` to return HTTP `403` on gated/access-denied errors (`denied access|401|403`) and `404` on not-found errors instead of `502`.
   - Updated `/api/hf/tensor-slice` response send to `Buffer.from(result.bytes.buffer, result.bytes.byteOffset, result.bytes.byteLength)`.
2. **`README.md`** (updated)
   - Replaced misleading `GEMINI_API_KEY` / `.env.local` instructions with accurate `HF_TOKEN` setup (matching `.env.example` and `src/core/hfProxyCore.ts:249`), Express `/api/health` and `/api/hf/*` endpoints, and verification commands.
3. **`metadata.json`** (updated)
   - Removed `"MAJOR_CAPABILITY_SERVER_SIDE_GEMINI_API"` from `majorCapabilities` (`[]`) and updated `description` accurately for Live HF SafeTensors streaming & `.moex`/`.wmap` capabilities.

---

## 2. Partially Edited Files

- None. All remaining target files are untouched from base commit.

---

## 3. Unstarted Bugs & Exact Next Steps

### A. `src/core/hfLiveLoader.ts` (UB-008 + `linkPackedFp4` + US-011 preset strings)
1. **UB-008 (`createHfTensorByteSource`, lines 194–209):**
   - Remove `const maxSpan = Math.min(lastExp, firstExp + 3);` so `readSlice` iterates all experts `e = firstExp .. lastExp` (bounded concurrency e.g. 4 workers).
   - Write each expert chunk directly to `outOffset = expGlobalStart + localStart - clampedStart` (instead of incremental `cursor`), chunking per-request reads larger than `MAX_HF_SLICE_BYTES`, and throw on short reads instead of caching zero-filled tail bytes.
2. **Paired FP4 linking (`buildUnifiedModelFromHfManifest`, lines 295–336):**
   - Import `linkPackedFp4` from `./tensorIO` and call `linkPackedFp4(tensors)` after constructing `tensors`.
3. **Live HF preset strings (US-011, lines 37–88):**
   - Remove hardcoded storage/shard/hidden/layer/top-k spec strings (`510.3 GB across 48 shards`, `40L CED 384E+Shared · h=5120`, etc.) from `summary`, `moeSummaryBadge`, and `moeArchTag` in `HF_LIVE_PRESETS`; note that `src/core/moeEngine.test.ts:411-418` asserts `HF_LIVE_PRESETS.length === 5` and `fixture.moeExpertCount === spec.experts`, so keep `moeExpertCount` on presets while ensuring `buildUnifiedModelFromHfManifest` derives all model metadata strictly from the live fetched `manifest`.

### B. `src/core/hfProxyCore.ts` (US-007 & US-009)
1. **Inspect ALL SafeTensors shard JSON headers (lines 581–797):**
   - Replace the `shardsToInspect` representative subset (`maxSampleShards = 8 / 14`) with a bounded worker pool (e.g. 4 workers) fetching ALL shards listed in `model.safetensors.index.json`.
   - Eliminate `templateEntryByNormName` and the synthetic `dtype ?? 'BF16'`, `shape ?? [hiddenSize || 1]`, `byteLength: 0` fallback (`lines 755–758`); throw explicitly if a mapped tensor is missing from its shard header.
   - Keep `weight_scale_2` in `filteredNonExperts` (`line 749`) so `linkPackedFp4` can pair `*_scale_2` on large models.
   - Add HTML gateway checks (`content-type: text/html` and `<` prefix) and bounded reads in `fetchShardHeader`, `loadHfRepoIndexInternal`, and `fetchHfTensorSliceInternal` (only accept HTTP `200` when `absStart === 0`, otherwise require `206`, and reject short reads).
2. **Remove fake byte/NVFP4 RMS fallbacks (lines 1094, 1137–1186, 880–900):**
   - Import `decodeTensorBytesToFloat32` and `f8E4M3ToF32` from `./quantCodecs`.
   - Remove `E2M1_MAGNITUDE_LUT * 0.06` in `computeSampledByteRms` and `(bytes[i] - 128) / 128` in `decodeSliceByDtype`; throw on unsupported dtypes.
   - For `U8` `*.weight` preview sampling, fetch paired `${realTensorName}_scale` (`F8_E4M3`) and optional `${realTensorName}_scale_2` bytes and decode exact `E2M1 * f8E4M3ToF32(scale) * scale2`.
3. **Honest router metrics (lines 956, 1044–1055, 1193–1282):**
   - Remove `layerRmsMap.get(lIdx) ?? 0.14` and the linear `expertRms` fabrication (`base * (0.76 + 0.48 * norm)`) in `computeRealRouterMetricsFromSlice` Case A (1D router bias).
   - Expose honest `routerMetrics` on `HfModelManifestResponse` (without claiming router bias or router L2 norms are expert FFN weights) while keeping `moeMetrics` compatible with `src/core/types.ts` `RealMoELayerMetrics` (e.g. `expertRms` filled with `0`s for 1D bias).

### C. `src/core/demoModels.ts` (US-007 + Live HF presets)
1. **`populateFastInklingPreviews` (lines 961–976):**
   - Remove `t.previewRms = baseRms * (0.88 + ((idx * 17) % 25) * 0.01)` and hardcoded block sizes; use `getDtypeSpecForName(t.dtype)` and `decodeTensorBytesToFloat32(t.previewBytes, t.dtype, sampleElems, sampleElems)` to compute real RMS from decoded preview bytes.
   - Remove unused `q4kRms`/`q6kRms`/`nvfp4Rms`/`f32Rms` fields from `CachedInklingBanks`.

### D. `src/state/useWeightLabStore.ts` (UB-001, UB-009, UB-010, UB-023, UB-024, UB-025, UB-031, US-011)
> **Important discovery:** External files (`src/core/moeEngine.ts:720`, `src/core/expertEvaluator.ts:306`, `src/core/moexCodec.ts:1050`) look up `rawOverlays.get(tensor.name)` directly! Keep `rawOverlays` keyed by `tensorName` for backwards compatibility and store `@@window` slices in a separate `windowRawOverlaysRef` (`Map<string, Uint8Array>` keyed by `${tensorName}@@${windowIdx}`) that syncs with `rawOverlays` and feeds `buildTensorSegments`. Also keep ALL existing return keys/types on `useWeightLabStore()` backwards-compatible with `src/App.tsx` and `src/components/*.tsx`.

1. **UB-001 + `getTensorIO()` + `export function buildTensorSegments(...)`:**
   - Pass explicit `maxElements = decodeCount` (`decodeTensorBytesToFloat32(..., decodeCount, decodeCount)`) in `getBaseFloats`, `commitFloatEdit`, `promoteTensorPrecision`, and cross-format export (`line 3351`), and expose `getTensorIO(): TensorIO` using `buildTensorSegments` + `CompositeByteSliceSource` (from `./byteSource`) + `decodeTensorRange`/`decodeWholeTensor` (from `./tensorIO`).
   - Guard `commitFloatEdit` / `promoteTensorPrecision` against unhydrated/partial tensors (`floatBefore.length < rec.elementCount` when not windowed).
2. **UB-009 & UB-031 (`activateModel`, lines 305–353):**
   - Clear `windowRawOverlaysRef.current.clear()`, `gradModel`, `gradOverlays`, `gradFloatCacheRef`, `compareModel`, `compareFloatCacheRef`, `moeTransfers`, and `moexSessionVault` inside `activateModel`.
   - In `loadLocalFiles` for `fmt === 'moex'`, call `activateModel(parsed, 'custom')` *before* `setMoexSessionVault(...)` so directly opened `.moex` archives aren't wiped by `activateModel`.
   - In `commitOfflineGradientStep`, check `gRec.elementCount === rec.elementCount` so mismatched gradient files cannot silently overwrite head slices.
3. **UB-010 & UB-024 (`undo`, `redo`, `injectMoexExpertIntoActiveModel`, `revertTensor`):**
   - Unify `undo` and `redo` via a symmetric snapshot applier (no `editMode` branching that drops fields) covering `metadataState`, `floatOverlays` (with exact `undefined` deletion tracking so undoing back to clean removes dirty state), `rawOverlays`, `windowRawOverlays`, `promotedDtypes` (`beforePromotedDtypes`/`afterPromotedDtypes`), `expertSliceOverlays`, `layerBinaryOverrides`, `modifiedExperts`, `expertBinaryDiffs` (`beforeExpertBinaryDiffs`/`afterExpertBinaryDiffs`), and `moeTransfers` (`beforeMoeTransfers`/`afterMoeTransfers`).
   - Update `injectMoexExpertIntoActiveModel` (and `editMoeExpert`, `pasteMoeClipboard`, `mixCrossArchExpert`, `executeMoeExpertStrategy`, `revertMoeExpert`) to snapshot `beforeExpertBinaryDiffs`/`afterExpertBinaryDiffs` and `beforeMoeTransfers`/`afterMoeTransfers` via `pushJournal`.
   - Update `revertTensor` to push a full symmetric `JournalEntry` via `pushJournal` (clearing `redoStack`) and prune/snapshot any orphaned `moeTransfers`.
4. **UB-023 (disk-backed `.npy` export race, lines 3081–3113):**
   - Check tensor size explicitly against a safe in-memory `.npy` RAM limit (`effectiveElems * 4 > 256 * 1024 * 1024` or `rec.byteLength > 64 * 1024 * 1024`), and decode asynchronously via `decodeWholeTensor(getTensorIO(), ...)` instead of reading synchronous `getResolvedFloats` before `windowedTensors` settles.
5. **UB-025 (streaming export segment stitching, lines 3170–3193, 3244–3260):**
   - Implement and export `buildTensorSegments(...)` as a priority-ordered non-overlapping cut-point stitcher (`expertSliceOverlays` > windowed/full `rawOverlays` & `@@window` > `layerBinaryOverrides` > base `rawBytes`/`source`/`zeros`), and use it in both GGUF/SafeTensors streaming export and in-memory export; include `windowRawOverlaysRef.current.size === 0` in the `serialize*StreamingParts` Blob fast-path guard.
6. **US-011 store helpers + `learningRate`:**
   - Expose `learningRate` / `setLearningRate` (default `0.05`, synced on `commitOfflineGradientStep` and reset in `activateModel`).
   - Add `loadLocalCompareFiles`, `clearCompareModel`, `customDonorModels`, `loadLocalDonorFiles`, and widen donor/baseline ID params (`DemoModelId | 'compare_model' | 'active_model' | (string & {})` + optional override param) on all MoE evaluator/profile/alignment/strategy/mixer callbacks while staying 100% assignable to existing UI component prop types.

### E. `src/core/hfProxyCore.test.ts`
- Replace live `huggingface.co` HTTP tests (`lines 171–245`) with mocked `globalThis.fetch` / `sliceFetcher` unit tests covering >4 split-expert `readSlice`, full-shard header discovery, HTML gateway error handling, `linkPackedFp4` + paired `F8_E4M3` NVFP4 decoding, and honest router metrics.
- Run `npm run lint` and `npx tsx --test src/core/hfProxyCore.test.ts` until 100% pass.
