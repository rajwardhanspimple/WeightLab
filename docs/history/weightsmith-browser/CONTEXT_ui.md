> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../README.md), [integrated browser guide](../../BROWSER-WORKBENCH.md), [actual integration QA](../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../ARCHIVE-PROVENANCE.md#uploaded-source).

# CONTEXT_ui.md — Handoff for `@ui` Workspace

- **Branch:** `swarm-ui-9fe57bd4`
- **Node modules:** Directory junction created at `node_modules` -> `C:\Users\rajwa\Downloads\w8smith2-\node_modules` (git-ignored; keep in place or re-create if cleaned).
- **Typecheck status:** `npm run lint` (`tsc --noEmit`) currently **PASSES** (`exit code 0`) after the edits below. `npm run build` (`vite build`) has not been run yet due to stop-work directive.

---

## 1. Finished & Typecheck-Verified Fixes

1. **UB-014 — Exactness Flag & Partial Page Labels**
   - `src/core/binary3DLayout.ts` (`buildBinary3DSceneData`):
     - Changed `isExact100Percent` to `totalExactPages <= 1 && totalModelWeights <= MAX_EXACT_3D_WEIGHTS` so paged exact views (`totalExactPages > 1`) no longer set `isExact100Percent = true`.
     - Hardened `'tensor-cube'` `isExact100Percent` checks (`bits` and `hex`/`float` branches) so `0`-byte / `0`-float unhydrated tensors (`target.byteLength > 0` / `target.elementCount`) never evaluate `0 === 0` as `100% EXACT`.
   - `src/components/Scene3DModel.tsx` (`pctLabel`):
     - Updated `totalExactPages > 1` branch to render `PARTIAL PAGE ${sceneData.exactPage + 1}/${sceneData.totalExactPages} (${rawPct < 0.1 ? '<0.1' : rawPct.toFixed(1)}%)`.

2. **UB-026 — `Q6_K` Header Byte Offset & Interleaved Payload Layout**
   - `src/core/binary3DLayout.ts`:
     - Updated `getHeaderBytesForDtype` to return `headerOffset` (`Q6_K`: `{ blockBytes: 210, headerBytes: 18, headerOffset: 192, blockElems: 256 }`, `Q3_K`: `{ blockBytes: 110, headerBytes: 14, headerOffset: 96, blockElems: 256 }`, `0` otherwise) and updated `isBlockHdr` check to highlight bytes `192..209` (`scales[16]` + `d`) instead of `0..17`.
     - Updated `dtCode === 5` (`Q6_K`) element-to-byte mapping to use interleaved `ql` halves/quads (`blk * 210 + half * 64 + ((quad & 1) << 5) + l`, `bitOffset = quad >= 2 ? 4 : 0`).
   - `src/core/tensorEditor3DLayout.ts` (`describeTensorByte`):
     - Replaced linear `Q6_K` payload indexing (`blockIndex * 256 + offsetInBlock`) with exact `ql[0..127]` (`elLo` / `elHi`, `blastRadiusCount = 2`) and `qh[128..191]` (`qhIdx` -> 4 elements `el0 / el0+32 / el0+64 / el0+96`, `blastRadiusCount = 4`) matching `src/core/quantCodecs.ts`.

3. **UB-033 — 3D Tensor Editor Byte Selection Sync**
   - `src/components/Scene3DTensorEditor.tsx`:
     - Added `selfCellSyncRef` (populated in `onPointerUp` before `onSelectCellRef.current`) and expanded the sync `useEffect` dependencies to `[tensor.name, resolvedDtype, selectedCell.row, selectedCell.col, rawBytes.byteLength]`. Changing cell or promoted `resolvedDtype` now re-syncs `selectedByteIndex` cleanly without snapping intra-block 3D byte clicks back to offset 0.

---

## 2. Partially Edited / Unfinished Files

- **None.** Every edited file compiles cleanly (`tsc --noEmit` exit 0).

---

## 3. Remaining Unstarted Bugs & Exact Next Steps

Respect `@ui` strict file ownership: **ONLY** edit `src/App.tsx`, `src/core/binary3DLayout.ts`, `src/core/neuron3DLayout.ts`, `src/core/tensorEditor3DLayout.ts`, `src/components/*.tsx`, `MoE_Arch_Standardization.md`, `Development.md`, `Progress.md`. Keep compatibility with existing `useWeightLabStore()` on `main` (check store properties directly rather than assuming unmerged methods from other branches).

1. **US-010 (`src/core/neuron3DLayout.ts`, `src/components/Scene3DNeurons.tsx`, `src/App.tsx`)**
   - Delete `hashSignedWeightFast`, its call in `readExactMatrixWeight`, and the LCG/preview PRNG fallback in `populateBankAttributes` (`src/core/neuron3DLayout.ts`).
   - Wire `getResolvedRawBytes` from `src/App.tsx` into `Scene3DNeurons.tsx`; construct an overlay-aware `TensorIO` (wrapping `getResolvedRawBytes` + `makeStaticTensorIO(model)` from `src/core/tensorIO.ts`) and async-decode visible `[R, C]` slices via `decodeTensorRange`.
   - Pass decoded slices (or explicit unhydrated markers) into `buildNeuron3DSceneData`; avoid fake weights, show explicit loading/unhydrated HUD state, and gate `"100% EXACT NEURONS"` / `"exact synapses"` strictly on hydrated, non-truncated state.

2. **UB-015 (`src/components/AblationWorkspace.tsx`)**
   - Add `useEffect` on `[model.id]` to reset `headCount` to `inferredHeads`, `selectedHeads` to `[0]`, and `activeTensorName` to default 2D tensor (`attn_q` ?? first 2D tensor).
   - Build `<select>` options dynamically from `[2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64]` union valid `axisDim` divisors (`2..64`) union `[inferredHeads]`.

3. **UB-016 & UB-017 (`MoEStrategyPanel.tsx`, `MoEHealthPanel.tsx`, `MoEWorkspace.tsx`, `ComparativeExpertProfileView.tsx`, `LayerAlignmentMapView.tsx`)**
   - `MoEStrategyPanel.tsx`: reset `strategyName`, `rules`, `expertInputDrafts`, and `linkedRatioRules` on `[moeArchitecture.modelId]`. Remove `max={47}`, `Math.min(47, ...)`, and `?? 47` fallback.
   - Remove hardcoded `47` / `48` clamps/fallbacks in `MoEHealthPanel.tsx` (`Math.min(47, selectedLayer)`), `MoEWorkspace.tsx` (`Math.min(47, layerIdx)`), `ComparativeExpertProfileView.tsx` (Donor Blk `max` currently uses active `maxLayer` / `47` instead of donor layer count), and `LayerAlignmentMapView.tsx` (`?? 47` / `?? 48` and stale `{/* 48-Layer Depth Alignment Strip */}` comment).

4. **US-011 (`MoEWorkspace.tsx`, `MoEExpertEvaluatorPanel.tsx`, `MoEStrategyPanel.tsx`, `MoEXExtractorPanel.tsx`, `LayerAlignmentMapView.tsx`, `ComparativeExpertProfileView.tsx`)**
   - Custom donor support (compatible with `main` store): expose `store.compareModel` plus a local multi-file checkpoint picker in `MoEWorkspace.tsx` (using `formatsCodec`/`ggufCodec` parsers & `store.loadLocalCompareFile` / `mixCrossArchExpert({ donorModelOverride })`) so custom checkpoints can serve as donors/KL baselines instead of locking to 9 `DemoModelId`s or `inkling_26b_nvfp4`. Dispatch custom donor evaluations via `expertEvaluator.ts`, `expertProfile.ts`, and `expertStrategy.ts` core functions directly.
   - `MoEXExtractorPanel.tsx`: remove `Math.min(maxExperts, 16)` in `scope === 'layer'` (`'Batch (16E)'` -> `` `Full Layer (${maxExperts}E)` ``) and replace `parseExpertIndexList` (which caps at 64 in `expertStrategy.ts`) with a local unbounded index parser.
   - `LayerAlignmentMapView.tsx`: paginate active (`ACTIVE_PAGE_SIZE = 128`) and donor (`DONOR_PAGE_SIZE = 64`) FFN SVG grids across 100% of slots instead of silently capping at `128` active / `32` donor cells.

5. **BUG-023 + UB-021 + UB-029 + Honest SHA (`src/components/ExportVerifyModal.tsx`)**
   - `streamArtifactToDisk`: when `window.showSaveFilePicker` is unavailable, stream chunks from `artifact.streamSource` into a downloadable `Blob` (deferred `10_000`ms `URL.revokeObjectURL`) up to safe browser RAM limit (`1.5 * 1024 ** 3`), throwing clearly only above 1.5 GB.
   - 3D mesh export: resolve `.wmapTile`, `getResolvedFloats`, or bounded `decodeTensorRange`; skip unhydrated tensors and report/error cleanly instead of generating silent flat-zero meshes. Implement multi-tensor stack ASCII `.ply` assembly directly in `ExportVerifyModal.tsx` when `"Full 3D Model Stack"` + `.ply` is selected (`meshExport.ts` only has `exportGeometryToPLY`).
   - Render `sampledUntouchedCount` / `untouchedSkippedCount` / `isStreamingExport` honestly in the verification SHA-256 readout.

6. **UB-027, UB-028, UB-030, UB-032 (`GradientsWorkspace.tsx`, `MoEHealthPanel.tsx`, `RightInspector.tsx`, `Scene3DHeightmap.tsx`, `LeftExplorer.tsx`, `App.tsx`)**
   - Defer `URL.revokeObjectURL` via `window.setTimeout(..., 10_000)` in `GradientsWorkspace.tsx` and `MoEHealthPanel.tsx`.
   - `RightInspector.tsx` (`handleBulkApply`): replace `Number(x) || fallback` with `Number.isFinite` helper so `0` works for every numeric field.
   - Wire active `learningRate` state via `App.tsx` (`GradientsWorkspace.tsx` -> `Scene3DHeightmap.tsx` optional `learningRate?: number` prop instead of hardcoded `-0.05`), and label `pickCell` readout as pooled LOD bin mean when pooled.
   - `LeftExplorer.tsx`: reset `dtypeFilter` to `'ALL'` on `[model?.id]`.

7. **Docs & Verification (`MoE_Arch_Standardization.md`, `Development.md`, `Progress.md`)**
   - Update `MoE_Arch_Standardization.md` bitmask flags (`0x1 BIT_EXACT_RAW`, `0x2 INCLUDES_ROUTER`, `0x4 INCLUDES_SIDECARS`, `0x8 ALIGNED_64B` — verify exact constants in `src/core/moex.ts`).
   - Reconcile `Development.md` (and `Progress.md` if conflicting) `thirty-eight` registered specs vs 44 `ggml_type` enum slots note and dynamic layer-count phrasing.
   - Run `npm run lint` (`tsc --noEmit`) and `npm run build` (`vite build`) until `exit code 0`.
