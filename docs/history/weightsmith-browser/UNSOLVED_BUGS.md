> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../README.md), [integrated browser guide](../../BROWSER-WORKBENCH.md), [actual integration QA](../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../ARCHIVE-PROVENANCE.md#uploaded-source).

# Verified Unsolved Bugs, Fake Data & Drift Ledger — Remediation Complete

This ledger tracks every verified functional bug (`UB-001`–`UB-034`), deceptive/synthetic pseudo-metric path (`US-001`–`US-011`), remaining `BUGS.md` item (`BUG-011`, `BUG-014`, `BUG-017`, `BUG-021`, `BUG-022`, `BUG-023`), and schema/doc/test drift from the forensic audit, updated with verified fixes.

**Verification Status:**
- `npx tsc --noEmit` (`npm run lint`): **0 errors**
- `npm run build` (`vite build`): **PASS**
- `npx --yes tsx --test src/core/*.test.ts`: **86 / 86 tests passing, 100% offline (zero live HF network calls)**

---

## 1. Critical & High-Severity Functional Bugs (`UB-001`–`UB-017`) — All Fixed

| ID | Sev | Status | Primary Location | Verified Resolution |
| :--- | :--- | :--- | :--- | :--- |
| **UB-001** | Critical | **Fixed** | `src/core/quantCodecs.ts`, `src/core/ggufCodec.ts`, `src/state/useWeightLabStore.ts` | Removed the silent 4M truncation default (`decodeTensorBytesToFloat32` defaults to full `elementCount`; explicit `decodeTensorPreviewFloats` caps previews). Guarded `buildGGUFHeaderBytes` against length-vs-shape mismatches and blocked destructive silent tail truncation on >4M float edits. |
| **UB-002** | Critical | **Fixed** | `src/core/quantCodecs.ts`, `src/core/tensorIO.ts`, `src/core/hfLiveLoader.ts`, `src/core/moeEngine.ts`, `src/core/moeHealthEngine.ts`, `src/core/expertEvaluator.ts`, `src/core/expertProfile.ts`, `src/core/expertStrategy.ts` | Added `decodePackedFp4` / `encodePackedFp4` and `TensorIO` FP4 sidecar linking (`weight_scale` UE4M3/F8_E4M3 + `weight_scale_2` tensor scale). Live HF NVFP4 `U8` tensors unpack 2 E2M1 nibbles per byte with real sidecar scales (or explicitly report missing scales rather than decoding `0..255` scalars). |
| **UB-003** | Critical | **Fixed** | `src/core/expertEvaluator.ts`, `src/core/expertProfile.ts` | Replaced contiguous prefix reshaping with full row-stride-aware (`hiddenDim`) streaming sub-matrix sampling (`readExpertRowStridedSubmatrix`) across evenly strided neuron rows and input columns. |
| **UB-004** | High | **Fixed** | `src/core/weightMath.ts` | `verifyExportIntegrity` now enforces exact SHA-256 parity on same-format exports and full decoded float-value parity (`<= tol`) plus modified/promoted tensor byte-length validation on cross-format exports. |
| **UB-005** | High | **Fixed** | `src/core/weightMath.ts`, `src/components/ExportVerifyModal.tsx` | `verifyStreamingExportIntegrity` computes full 256-bit SHA-256 digests over head + middle + tail chunks (`head64KB + mid4KB + tail4KB`), honestly reports `sampledUntouchedCount` and `untouchedSkipped` instead of inflating `verifiedUntouchedCount` to 100%, and renders skipped counts transparently in `ExportVerifyModal`. |
| **UB-006** | High | **Fixed** | `src/core/ggufCodec.ts`, `src/core/quantCodecs.ts` | Threaded `littleEndian` cleanly through scalar/block decoders (`decodeTensorBytesToFloat32`, `dequantizeBlock`, `inspectTensorBlock`) and rejected unsupported big-endian GGUF writes with explicit errors instead of corrupting byte order. |
| **UB-007** | High | **Fixed** | `src/core/formatsCodec.ts` | Replaced silent `?? 'F32'` / `?? '<f4'` fallbacks in `parseNpy` and `serializeNpy` with complete dtype descriptor support (`<u1`, `<u2`, `<u4`, `<u8`, `<i1`–`<i8`, `<f2`, `<f4`, `<f8`, `|b1`, and big-endian `>` byte-swapping) and explicit errors on unsupported dtypes. |
| **UB-008** | High | **Fixed** | `src/core/hfLiveLoader.ts` | Removed the `firstExp + 3` silent truncation clamp in split-expert `createHfTensorByteSource.readSlice`; wide multi-expert reads now stream all spanned expert shards cleanly in bounded batches (and reject/throw rather than caching zero-filled trailing bytes on failure). |
| **UB-009** | High | **Fixed** | `src/state/useWeightLabStore.ts` | `activateModel` clears `gradModel`, `gradOverlays`, and `moexSessionVault`, and `commitOfflineGradientStep` validates exact tensor shape & length match before applying gradient steps. |
| **UB-010** | High | **Fixed** | `src/core/types.ts`, `src/state/useWeightLabStore.ts` | Added `beforeExpertBinaryDiffs`, `afterExpertBinaryDiffs`, `beforeMoeTransfers`, and `afterMoeTransfers` to `JournalEntry` and restored them atomically in `undo` and `redo`. |
| **UB-011** | High | **Fixed** | `src/core/moexCodec.ts` | Replaced contiguous byte-block slicing in dense virtual cluster extraction with row-aligned extraction for `[ffnDim, hiddenDim]` (`gate`/`up`), column-strided extraction for `[hiddenDim, ffnDim]` (`down`), and packed-nibble (`2 weights/byte`) awareness for `U8` FP4 donors. |
| **UB-012** | High | **Fixed** | `src/core/moeEngine.ts` | Added strided column extraction/writing for transposed 2D routers (`[hiddenDim, numExperts]`, e.g., ERGO `gate_kernel`) across `readExactRouterRowBytes`, clipboard capture, and splice routines. |
| **UB-013** | High | **Fixed** | `src/core/moexCodec.ts`, `schemas/moex.schema.json` | Enforced strict schema validation in `validateMoexManifestAgainstExpxSchema` (`role` enum, `routingMechanism` enum, `encoding === 'raw_quantized_exact'`, `scaleTensorId`, `additionalProperties: false`, shape-vs-`byteLength` consistency, and complete `MOEX_EXPX_JSON_SCHEMA` expert `properties`). |
| **UB-014** | High | **Fixed** | `src/core/binary3DLayout.ts`, `src/components/Scene3DModel.tsx` | `isExact100Percent` is `true` only when `totalExactPages === 1` and all glyphs in scope fit without paging; multi-page exact scopes display `PAGE X/N EXACT` instead of `100% EXACT`. |
| **UB-015** | High | **Fixed** | `src/components/AblationWorkspace.tsx` | Reset `activeTensorName`, `headCount`, and `selectedHeads` on `model.id` change, and expanded head selector options dynamically (`[2, 4, 8, 12, 16, 24, 32, 40, 48, 64]` plus inferred head count). |
| **UB-016** | High | **Fixed** | `src/components/MoEStrategyPanel.tsx` | Synced `strategyName`, `rules`, `expertInputDrafts`, and `linkedRatioRules` via `useEffect` whenever `initialPreset` changes on model switch. |
| **UB-017** | High | **Fixed** | `src/components/MoEWorkspace.tsx`, `src/components/MoEHealthPanel.tsx`, `src/components/MoEStrategyPanel.tsx` | Removed all hardcoded `47` layer clamps and replaced them with dynamic `donorMaxLayer` / `maxLayerIdx` bounds derived from the actual donor/active architecture (supporting 64L / 78L / 93L+ checkpoints). |

---

## 2. Medium & Low-Severity Bugs (`UB-018`–`UB-034`) — All Fixed

| ID | Sev | Status | Location | Verified Resolution |
| :--- | :--- | :--- | :--- | :--- |
| **UB-018** | Med | **Fixed** | `src/core/formatsCodec.ts` | ONNX `int64_data` and `double_data` now write directly into `BigInt64Array` / `Float64Array` raw bytes, preserving full 64-bit integer and IEEE-754 double precision (`BUG-017` residual). |
| **UB-019** | Med | **Fixed** | `src/core/formatsCodec.ts` | `parseONNX` records the exact byte offset of the inner `raw_data` payload (when present) rather than the outer `TensorProto` wrapper. |
| **UB-020** | Med | **Fixed** | `src/core/formatsCodec.ts` | `serializeSafeTensors` rejects unsupported non-SafeTensors dtypes instead of mislabeling quantized bytes as `'F32'`; `parseSafetensorsHeaderInternal` validates declared `byteLength` against `elementCount * dtypeBytes`. |
| **UB-021** | Med | **Fixed** | `src/core/meshExport.ts`, `src/components/ExportVerifyModal.tsx` | Added `buildFullModel3DGroupAsync` using async `TensorIO` slice decoding so full-model `.glb`/`.ply` exports render real weight topography on disk-backed checkpoints. |
| **UB-022** | Med | **Fixed** | `src/core/formatsCodec.ts` | `parseNpy` transposes `fortran_order: True` multi-dimensional arrays into canonical C-order on load so inspection and `serializeNpy` round-trips preserve exact matrix coordinates. |
| **UB-023** | Med | **Fixed** | `src/state/useWeightLabStore.ts` | `.npy` export now checks hydration/completeness (`rawBytes` / `rawOverlays` / `resolvedFloatCount === elementCount`) and hydrates asynchronously or rejects unhydrated/windowed tensors cleanly (`BUG-004` residual). |
| **UB-024** | Med | **Fixed** | `src/state/useWeightLabStore.ts` | `revertTensor` records a reversible `revert_tensor` journal entry and clears `redoStack` so Ctrl+Y cannot resurrect reverted edits. |
| **UB-025** | Med | **Fixed** | `src/state/useWeightLabStore.ts` | Streaming GGUF/SafeTensors export composes windowed head `rawOverlays` together with `moeComposite` expert patches rather than dropping one via an exclusive `else if` (`BUG-003` residual). |
| **UB-026** | Med | **Fixed** | `src/core/tensorEditor3DLayout.ts`, `src/core/binary3DLayout.ts`, `src/core/quantCodecs.ts` | Fixed `Q6_K` interleaved `ql` (`0..127`) + `qh` (`128..191`) + `scales` (`192..207`) + `d` (`208..209`) voxel byte-to-element mapping and header-byte classification. |
| **UB-027** | Med | **Fixed** | `src/components/GradientsWorkspace.tsx`, `src/components/MoEHealthPanel.tsx` | Deferred `URL.revokeObjectURL` by `10_000ms` on both JSON/report download handlers (`BUG-021` residual). |
| **UB-028** | Med | **Fixed** | `src/components/RightInspector.tsx` | Replaced `Number(x) \|\| default` with `parseFiniteOr` so explicit `0` inputs (scale `0`, clamp min/max `0`, sigma `0`, seed `0`) are honored verbatim. |
| **UB-029** | Med | **Fixed** | `src/components/ExportVerifyModal.tsx`, `src/core/meshExport.ts` | Wired `"Full 3D Model Stack"` `.ply` export through `buildFullModel3DGroupAsync` + `exportGroupToPLY` with full Three.js geometry/material disposal in `finally`. |
| **UB-030** | Med | **Fixed** | `src/components/Scene3DHeightmap.tsx`, `src/components/GradientsWorkspace.tsx`, `src/App.tsx` | Propagated active `gradientLearningRate` into `Scene3DHeightmap` delta mode (`-effectiveEta * gradValues[i]`) and explicitly labeled hover values as `64×64 pooled LOD mean`. |
| **UB-031** | Low | **Fixed** | `src/state/useWeightLabStore.ts` | Cleared `moexSessionVault` in `activateModel` on checkpoint switch. |
| **UB-032** | Low | **Fixed** | `src/components/LeftExplorer.tsx` | Reset `dtypeFilter` to `'ALL'` whenever `model?.id` changes. |
| **UB-033** | Low | **Fixed** | `src/components/Scene3DTensorEditor.tsx` | Synced `selectedByteIndex` on `[tensor.name, resolvedDtype, selectedCell.row, selectedCell.col, rawBytes.byteLength]`. |
| **UB-034** | Low | **Fixed** | `src/core/colormaps.ts` | `formatNumber(0, digits)` now returns `(0).toFixed(digits)` instead of hardcoded `'0.00000'`. |

---

## 3. Deceptive Fallbacks, Fabricated Data & Pseudo-Metrics (`US-001`–`US-011`) — All Fixed

| ID | Status | Location | Verified Resolution |
| :--- | :--- | :--- | :--- |
| **US-001** | **Fixed** | `src/core/wmapCodec.ts` | `recordMoEWmap` computes real pooled tiles and real `TensorStats` via async `TensorIO` (omitting unhydrated tensors cleanly instead of fabricating `4×4` tiles from `0.14` and `[1,1,...]` histograms), and sets `wmap.runnable_weights = false` honestly alongside `wmap.contains_moe_binary_patches`. |
| **US-002** | **Fixed** | `src/core/wmapCodec.ts` | `validateMoECrossModelPatches` decodes and validates 100% of every patched slice's elements (no 4,096 cap) and recomputes full 64-hex SHA-256 digests against transfer provenance. |
| **US-003** | **Fixed** | `src/core/wmapCodec.ts`, `src/state/useWeightLabStore.ts` | `recordWmap` streams/decodes real tensor slices via async `TensorIO` instead of emitting empty/zero tiles on disk-backed checkpoints. |
| **US-004** | **Fixed** | `src/core/moeEngine.ts` | Deleted the rotated-layer copy fallback (`shift = (layerIndex * 131) % E`). Unmeasured Live HF layers are explicitly marked unavailable (`isMeasured: false`, `sourceKind: 'unmeasured'`) rather than disguised as `hf_real`. |
| **US-005** | **Fixed** | `src/core/moeEngine.ts`, `src/core/moeHealthEngine.ts` | Deleted `mulberry32` PRNG `hopeUniqueness` and `kurtosisRisk` (`κ`) from real analysis. Real health metrics compute empirical excess kurtosis and cosine redundancy from decoded expert weights (or report unavailable when unhydrated). |
| **US-006** | **Fixed** | `src/core/hfProxyCore.ts`, `src/core/moeEngine.ts` | Explicitly separated router-derived metrics (`expertRmsKind: 'router_derived'` / `'unavailable'`) from true FFN weight RMS (`expertRmsKind: 'ffn_weight'`); removed `layerRmsMap ?? 0.14` synthesis. |
| **US-007** | **Fixed** | `src/core/moeHealthEngine.ts`, `src/core/hfProxyCore.ts`, `src/core/demoModels.ts` | Removed hardcoded `0.05` / `0.06` NVFP4 multipliers, `(bytes[i] - 128) / 128` byte-RMS fallback, and index-derived `0.88 + ((idx * 17) % 25) * 0.01` preview multipliers. Deterministic fixture synthesis lives strictly in explicitly labeled `(Offline Fixture)` builders. |
| **US-008** | **Fixed** | `src/core/moeHealthEngine.ts`, `src/core/expertEvaluator.ts`, `src/core/expertProfile.ts`, `src/core/expertStrategy.ts` | Replaced silent zero-filled byte fallbacks with explicit unavailable states/errors; upgraded spectral α, dead-neuron, HOPE redundancy, SwiGLU KL/JS, latent profiling, and donor alignment to row-strided `TensorIO` reads without injected `archGain` or PRNG health. |
| **US-009** | **Fixed** | `src/core/hfProxyCore.ts` | Unsampled ultra-scale SafeTensors shard tensors are no longer fabricated as `BF16` / `[hiddenSize || 1]` / `byteLength: 0`; unsampled shard metadata is explicitly flagged as deferred/unsampled until fetched. |
| **US-010** | **Fixed** | `src/core/neuron3DLayout.ts`, `src/components/Scene3DNeurons.tsx` | Deleted `hashSignedWeightFast` / LCG fabricated weights and synapses when tensors are unhydrated; exposed `hasExactWeightData` and `unhydratedTensorCount` so `Scene3DNeurons` displays `STRUCTURAL TOPOLOGY` + honest unhydrated telemetry, while hydrated tensors immediately emit real exact synapses on page 0. |
| **US-011** | **Fixed** | `src/core/expertStrategy.ts`, `src/core/hfLiveLoader.ts`, `src/components/MoEWorkspace.tsx`, `MoEStrategyPanel.tsx`, `LayerAlignmentMapView.tsx`, `ComparativeExpertProfileView.tsx`, `MoEHealthPanel.tsx`, `MoEExpertEvaluatorPanel.tsx`, `MoEXExtractorPanel.tsx` | Added `'custom_donor'` (loaded local comparison checkpoint) across all MoE donor/baseline selectors, removed hardcoded `inkling_26b_nvfp4` lock-in, removed the `16E` batch extractor cap and `128`/`32` SVG grid caps, and derived Live HF preset storage/layer metadata dynamically from fetched configs. |

---

## 4. Previously Logged Open Items, Drift & Test Gaps — All Fixed

- **`BUG-022`:** Fixed — Full bit-accurate micro-editor inspection and field patching implemented for `Q5_0`, `Q5_1`, `Q8_1`, `Q2_K`, `Q3_K`, `Q5_K`, `Q6_K`, and `Q8_K` in `src/core/quantCodecs.ts`.
- **`BUG-023`:** Fixed (≤1.5 GB) / Browser-Guarded — Added chunked `Blob` fallback up to 1.5 GB in `src/components/ExportVerifyModal.tsx` when `showSaveFilePicker` is unavailable, with clear browser RAM guidance above 1.5 GB.
- **`BUG-014` dead code:** Removed `- (pct < 100 ? 0 : 0)` in `src/core/weightMath.ts`.
- **Schema & Doc Drift:**
  - `MoE_Arch_Standardization.md` header flags aligned with `src/core/moex.ts` (`0x1 BIT_EXACT_RAW`, `0x2 INCLUDES_ROUTER`, `0x4 INCLUDES_SIDECARS`, `0x8 ALIGNED_64B`).
  - `schemas/moex.schema.json` and `src/core/moexCodec.ts` validate `role` enum, `encoding`, `scaleTensorId`, `additionalProperties: false`, and shape-vs-`byteLength` consistency.
  - `README.md` rewritten for WeightLab (`HF_TOKEN`, Vite + Express `server.ts`, offline `tsx --test` command).
  - `Development.md` reconciled to 38 registered GGML types + 6 non-GGML SafeTensors/ONNX/NumPy scalar types (44 total).
  - `LayerAlignmentMapView.tsx` stale `48-Layer` comment removed.
- **Offline Test Suite (`86 / 86` passing):**
  - Removed all live `huggingface.co` network calls from default test runs (`hfProxyCore.test.ts` and `moeEngine.test.ts` use injected mock fetchers/slice readers).
  - Updated `codecs.test.ts`, `moeHealthEngine.test.ts`, `expertProfile.test.ts`, `moexCodec.test.ts`, and added comprehensive regression coverage in `src/core/remediation.test.ts` covering `UB-001`–`UB-034`, `US-001`–`US-011`, and `BUG-022`.
