> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../../README.md), [integrated browser guide](../../../BROWSER-WORKBENCH.md), [actual integration QA](../../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../../ARCHIVE-PROVENANCE.md#uploaded-source).

# Section A — Architecture (deep, file-by-file)

> Scope: `src/core/*` (28 non-test `.ts`), `src/components/*` (26 `.tsx` — see §7 discrepancy vs `CONTEXT.md`'s "25"), `src/state/useWeightLabStore.ts` (3,978 lines), `server.ts`, `vite.config.ts`.
> Method (graph-first, then source-verified): Graphify CLI at `& "$env:USERPROFILE\.local\bin\graphify.exe"` (`query "useWeightLabStore load demo model prehydrate heatmap"`, `query "MoE expert edit overlay diff moex extract inject"`, `def useWeightLabStore` → `src/state/useWeightLabStore.ts:181`, `callers loadDemoModel`, `callers loadHuggingFaceLiveModel`, `outline src/core/types.ts`) and GitNexus CLI (`gitnexus context useWeightLabStore`, `gitnexus impact useWeightLabStore --direction upstream`, `gitnexus context HeatmapCanvas`, `gitnexus impact buildVerifiedExport`, `gitnexus query "load demo model activate tensor"`, `gitnexus status`). Every file:line below was then confirmed by reading the source. GitNexus ran degraded: FTS extension unavailable (load-only policy, keyword search empty) and `gitnexus status` → "Not a git repository" (this workspace root is not a git repo, despite `.gitnexus/` index existing, indexed 2026-12-09).
> Reading convention: `file:line` = definition site. "Exports" lists are selective (load-bearing symbols), not exhaustive re-exports.

---

## 1. Module dependency direction & god nodes

### 1.1 God nodes (`graphify-out/GRAPH_REPORT.md:132-142`, most-connected)
1. `useWeightLabStore()` — 88 edges (`src/state/useWeightLabStore.ts:181`).
2. `TensorRecord` — 47 edges (`src/core/types.ts:413`).
3. `getDtypeSpecForName()` — 47 edges (`src/core/quantCodecs.ts:1965`).
4. `decodeTensorBytesToFloat32()` — 47 edges (`src/core/quantCodecs.ts:1537`).
5. `UnifiedModel` — 43 edges (`src/core/types.ts:472`).
6. `GGMLType` — 41 edges (`src/core/types.ts:3`).
7. `loadDemoModel()` — 40 edges (`src/core/demoModels.ts:990`); Graphify `callers` also shows 75 rg-confirmed call sites the graph has no edge for, almost all tests (`src/core/codecs.test.ts`, `moeEngine.test.ts`, `expertEvaluator.test.ts`, …) — do not trust graph absence here.
8. `extractMoEArchitecture()` — 38 edges (`src/core/moeEngine.ts:315`).
9. `getMatrixDims()` — 36 edges (`src/core/types.ts:155`).
10. `readExpertProjectionBytes()` — 31 edges (`src/core/moeEngine.ts:700`).

### 1.2 GitNexus corroboration
- `gitnexus context useWeightLabStore`: symbol `Function:src/state/useWeightLabStore.ts:useWeightLabStore`, lines 181–3976 (GitNexus end line lags the real 3,978-line file incl. return-type line); sole incoming caller `App` (`src/App.tsx:46`); outgoing includes loading/hydration/edit/MoE/export callbacks as nested `useWeightLabStore.<name>` uses.
- `gitnexus impact useWeightLabStore --direction upstream`: `risk: LOW`, 1 direct caller (`App`), 8 affected processes (`App → LoadHuggingFaceLiveModel`, `→ CreateHfTensorByteSource`, `→ InferTensorLayerAndRole`, …). This LOW is an artifact of the hook boundary: components receive the *returned object* as props, so blast radius is invisible to the call graph — treat as UNKNOWN in practice (any store return-shape change breaks `App.tsx`, `LeftExplorer`, `MoEWorkspace`).
- `gitnexus impact buildVerifiedExport`: ambiguous (function at `useWeightLabStore.ts:3447` vs property at `:3971`), `risk: UNKNOWN`, max 2 impacted — disambiguate by uid before relying on it.
- `gitnexus context HeatmapCanvas`: `src/components/HeatmapCanvas.tsx:18-391`, called only from `App`, calls `formatNumber` (`colormaps.ts:76`), `getMatrixDims` (`types.ts:155`), internal `render`/`getDrawRect`/`coordsFromEvent`.
- Graphify: "Import Cycles: None detected" (`GRAPH_REPORT.md:156-157`), yet layering is strictly acyclic by construction (below), not by enforcement.

### 1.3 Dependency direction (who imports whom)
- **Leaves (import nothing from `src/`):** `types.ts` (only leaf everything depends on), `colormaps.ts`, `shape3D.ts`. `sha256.ts` imports only the `ByteSliceSource` *type* from `types.ts:289`.
- **Layer 1 (types + one leaf):** `byteSource.ts → types`; `quantCodecs.ts → types` (IEEE/block types); `patchAlgebra.ts → sha256`.
- **Layer 2:** `tensorIO.ts → byteSource, quantCodecs, types`; `ggufCodec.ts → types, quantCodecs`; `layoutFingerprint.ts → quantCodecs, sha256, types`; `tensorEditor3DLayout.ts → quantCodecs, types`.
- **Layer 3:** `formatsCodec.ts → quantCodecs, ggufCodec (re-exported :1238), types`; `weightMath.ts → formatsCodec, ggufCodec, quantCodecs, sha256, types` (the only core→core "kitchen sink" below the store).
- **Layer 4 (engines):** `moeEngine.ts → quantCodecs, tensorIO, types, weightMath (mulberry32, sha256Hex)`; `moeHealthEngine.ts → quantCodecs, tensorIO, types`; `expertEvaluator.ts → moeEngine-types, quantCodecs, tensorIO, weightMath`; `expertProfile.ts → quantCodecs, tensorIO, types`; `expertStrategy.ts → demoModels (DemoModelId type only), expertEvaluator-types, quantCodecs, tensorIO, types`; `structureVerifier.ts → moeEngine (extractMoEArchitecture), quantCodecs, types`.
- **Layer 5 (loaders/fixtures):** `hfLiveLoader.ts → ggufCodec (buildInferredArchitectureGraph), types` + browser `fetch('/api/hf/…')` (does **not** import `hfProxyCore`); `demoModels.ts → formatsCodec, ggufCodec, hfLiveLoader, quantCodecs, types, weightMath`; `wmapCodec.ts → ggufCodec, quantCodecs, tensorIO, weightMath`; `moexCodec.ts → moeEngine, layoutFingerprint, quantCodecs, weightMath, types`; `moex.ts → quantCodecs, weightMath` (parallel duplicate, test-only — §2.21).
- **Server-only:** `hfProxyCore.ts` imports **nothing** from `src/` (self-contained: own BF16/F16 decoders at `:1189/:1201`, own SHA via fetch injection seam `setHfProxyFetcherForTests:223`); imported only by `server.ts:5-9` and `hfProxyCore.test.ts`. Browser code never imports it.
- **3D layouts:** `binary3DLayout.ts → colormaps, quantCodecs, shape3D, types`; `neuron3DLayout.ts → colormaps, shape3D, types`; `meshExport.ts → three, colormaps, types, weightMath (computeLodChannels)`.
- **Store (`useWeightLabStore.ts:1-160`)** imports ~20 core modules (every codec, every engine, `patchAlgebra`, `structureVerifier`) — it is the sole composition root between core and UI.
- **Components** import core directly for pure helpers (`colormaps`, `types`, `weightMath`, engines) and import the store **type only**: `LeftExplorer.tsx` (`WeightLabStore` whole-object prop), `MoEWorkspace.tsx` (same), `TopBar.tsx` (`WorkspaceTab` type), `ExportVerifyModal.tsx` (`ExportArtifactResult` type, `three`). No component calls `useWeightLabStore()` itself; `App.tsx:46` is the only call site (confirmed by both Graphify `def`/`callers` and GitNexus `context`).
- **Direction rule that holds everywhere:** `components → (core | store-types) → core engines → codecs → types`; `server.ts → hfProxyCore (+vite)`; core never imports React, components, or the store.

---

## 2. `src/core/` — every file (28)

### 2.1 `types.ts` (669 lines) — the schema leaf everything hinges on
- Purpose: format/type registries + the two god interfaces. No imports.
- Key exports: `ModelFormat:1` (`gguf|safetensors|onnx|npy|wmap|moex`); `GGMLType:3` (enum IDs 0..~38 incl. `MXFP4:36`, `NVFP4:37`, `F8_E4M3:40`); `GGUFValueType:43`; `GGMLTypeSpec:59` + `GGML_TYPE_SPECS:71` + `getGGMLTypeSpec:112` + `dtypeNameToGGMLType:128`; shape helpers `ggufNeToLogicalShape:140` (reverse), `logicalShapeToGgufNe:145`, `computeElementCount:150`, `getMatrixDims:155` (rows/cols/outerDims from logical shape), `inferTensorLayerAndRole:164` (name→layer/role/group, used by every parser/engine).
- Data model: `MetadataEntry:227`, `ByteMapSegment:239`, `WmapTileData:249`, `TensorStats:259`, `ByteSliceSource:289` (interface: `readSlice`, optional `readScaleSlice`, optional `sliceBlob`), factories `createFileByteSource:297`, `createMemoryByteSource:315`, `createBlobByteSource:333`, `CompositeByteSegment:351`, `createCompositeByteSource:360`.
- `TensorRecord:413` fields: `name, dtype, ggmlTypeId?, physicalShape[]` (GGUF `ne[]` innermost-first), `logicalShape[]` (row-major `[...,rows,cols]`), `elementCount, byteOffset` (absolute file offset), `relativeOffset`, `byteLength, layerIndex, role, group, isRawOnly, rawBytes?, source?, sourceShardName?, isDiskBacked?, previewBytes?, previewRms?, wmapTile?, wmapStats?`. There is **no `ggufNe` field** on the record (the name exists only as the helper functions above) — `CONTEXT.md:110` is stale on this point.
- `UnifiedModel:472`: `id, fileName, format, formatVersion` (incl. sentinel `'SafeTensors · Live HF'` checked in store), `byteSize, arch, alignment, endianness, isReadOnly, warnings[], layoutFlags[], metadata[], tensors[], byteMapSegments[], graph{nodes:437,edges:449}, totalParams, isDiskBacked?, realMoEMetrics?:455-470, sourceFiles?:494, dataSectionOffset?, rawSource?` (ONNX unknown-field preservation `:496-509`). No top-level `source` field (per-tensor `source` instead; `CONTEXT.md:109` stale).
- Editing types: `SliceRegion:512`, `EditModeKind:520` (`binary_bit|binary_bytes|float_op|ablation|gradient_step|promote_dtype|merge|meta_kv|moe_edit|moe_paste|revert_tensor`), `JournalEntry:533` (§4.4), `IEEE754BitBreakdown:563`, `BlockField:577`/`BlockInspectionResult:591`, `DiffTensorSummary:609`, `VerificationReport:624`, `EvidenceLabel:651` (`exact|approximate|synthetic|calibration-required`) + `EvidenceTagged:653` + `evidenceLabelDescription:658`.

### 2.2 `quantCodecs.ts` (2,463 lines) — block codecs + dtype geometry (god-adjacent)
- Imports: `types` only. Exports: scalar converters `f16ToF32:25`, `f32ToF16:40`, `bf16ToF32:66`, `f32ToBf16:71`, `f8E4M3ToF32:81`, `f32ToF8E4M3:92`, `f8E5M2ToF32:110`, `f32ToF8E5M2:119`; `bytesToHex:177`; IEEE-754 `decodeIEEE754Bits:185`, `toggleIEEE754Bit:299`, `encodeScalarFloatBytes:312`; K-quant scale helpers `getScaleMinK4:389`/`setScaleMinK4:402`; block engine `dequantizeBlock:415`, `quantizeBlock:789`, `BlockQuantCertificate:1351`, `quantizeBlockWithCertificate:1528` (Phase-1 exactness: per-block cert), `MAX_SAFE_DECODED_FLOATS:1535`, `decodeTensorBytesToFloat32:1537`, `encodeFloat32ToTensorBytes:1787`, `…WithCertificates:1939`, `getDtypeSpecForName:1965` (god node #3: `{blockElements, bytesPerBlock}` per dtype name), `inspectTensorBlock:1985`, `patchQuantizedBlockField:2303`, `patchQuantBlockSingleCellFloat:2403`.
- **Decode-cap gotcha (load-bearing):** `MAX_SAFE_DECODED_FLOATS = 4_194_304` (`:1535`) is a *named constant only* — `decodeTensorBytesToFloat32(raw, dtype, elementCount, maxElements = elementCount)` (`:1537-1542`) defaults `maxElements` to the **full** `elementCount`, then clamps to `min(elementCount, maxElements, floor(byteLength/bytesPerBlock)*blockElements)` (`:1552`). The 4,194,304 cap only bites callers that pass it explicitly as arg 4 (several preview/probe paths do). `CONTEXT.md:123` ("defaults to 4,194,304") is therefore wrong for the bare 3-arg call — this exact truncation class is the audit finding in `GRAPH_REPORT.md:376` ("decodeTensorBytesToFloat32 capped at 4,194,304 elements truncates large tensor edits/exports" describes the *explicit-cap callers*, chiefly 3D/probe previews).
- Flow: `dequantizeBlock` dispatches on uppercase dtype → per-block decode (legacy Q4_0/Q4_1/Q5_*, Q8_*, K-quants Q2_K–Q6_K, IQ-quants, MXFP4 = 32 weights/17 B E8M0+E2M1, NVFP4 = 64 weights/36 B UE4M3 microscales+E2M1; NVFP4/MXFP4 encode uses MSE scale search since Phase 0). `quantizeBlock` is the asymmetric inverse; certificates (`quantizeBlockWithCertificate`) record max/mean error so export verification can claim exactness honestly.
- Gotcha: `getDtypeSpecForName` is the *only* sanctioned way to get block geometry — hardcoding `bytesPerBlock` elsewhere (3D glyphs, fitted-stride hacks in §2.24/2.25) is where Q6_K-scale-offset bugs came from (`GRAPH_REPORT.md:151`: real Q6_K scales at bytes 192–209, not 0–17).

### 2.3 `ggufCodec.ts` (915 lines) — GGUF v2/v3 parse + serialize
- Imports: `types` (+quant helpers via `types`/specs). Exports: `GGUF_VALUE_TYPE_NAMES:22`, `isPowerOfTwo:38`, `buildInferredArchitectureGraph:206` (name-heuristic DAG used by GGUF/SafeTensors/HF loaders), `parseGGUF:540` (in-memory `ArrayBuffer`), `parseGGUFStreaming:550` (`ByteSliceSource`), `SerializableTensor:723`, `StreamingSerializableTensor:731` (adds `source/sourceByteOffset`, no `rawBytes` required), `buildGGUFHeaderBytes:742`, `serializeGGUFStreamingParts:848`, `serializeGGUF:892`.
- Flow (streaming): `BinaryReader` reads magic/version (`HeaderEOFError` on truncation), KV metadata via `readGGUFValue` (all 12 value types), tensor infos (`ne[]` stored innermost-first → `logicalShape = reverse(ne)` via `ggufNeToLogicalShape`), alignment + data-section offset; tensors recorded with `source` + absolute `byteOffset`, `rawBytes` left undefined (disk-backed). `populateFastInklingPreviews` (store/demo side) fills `previewBytes/previewRms` so 3D entropy is real at load.
- Gotchas: big-endian GGUF header is parsed but payloads decode little-endian → flagged read-only (UB-006); `buildGGUFHeaderBytes` must reproduce alignment padding exactly or streaming export offsets drift — store's streaming builder (`useWeightLabStore.ts:3604`) consumes its `tensorRelOffsets/dataSectionOffset` directly.

### 2.4 `formatsCodec.ts` (1,238 lines) — SafeTensors / ONNX / NPY + format detection
- Imports: `quantCodecs (encodeFloat32ToTensorBytes)`, `ggufCodec` (re-export `parseGGUF/parseGGUFStreaming:1238`), `types`. Exports: `validateShardPaths:42` (rejects `../`/absolute shard names in `index.json`), `parseSafetensors:203`, `parseSafetensorsStreaming:234`, `parseShardedSafetensorsStreaming:259`, `serializeSafetensorsStreamingParts:359`, `serializeSafetensors:420`, ONNX protobuf `encodeTensorProto:716`/`encodeNodeProto:728`/`parseONNX:737`/`serializeONNX:909`, NPY `parseNpy:1051`/`serializeNpy:1168`, `detectModelFormat:1197` (magic+extension), `detectModelFormatFromFile:1223` (reads head slice only), `parseShardedSafetensorsFiles:1228` (multi-`File` + `index.json`).
- Flows: SafeTensors streaming reads the 8-byte LE header length, parses JSON header, records tensors as `source` slices (zero-RAM); sharded variant validates `weight_map` paths then unions shard sources into `UnifiedModel.sourceFiles`. ONNX: hand-rolled protobuf wire decode (`decodeProtoFields` etc.), unknown fields preserved into `model.rawSource` for round-trip. NPY: v1–v3 headers, Fortran-order transposed to C (`transposeFortranToCOrder`), big-endian descr handled.
- Gotcha: SafeTensors export of a blocked dtype (`blockElements>1`) to a *cross-format* target silently falls back to F16 in the store (§4.6), not here — `serializeSafetensors` writes whatever dtype string it is given.

### 2.5 `byteSource.ts` (259 lines) — slice sources + priority patch merging
- Imports: `types` types only. Exports: `FileByteSliceSource:3` (`File.slice().arrayBuffer()`), `MemoryByteSliceSource:29`, `CompositeByteSliceSource:54` (segments: `bytes|slice|zeros`), `streamByteSource:125` (async generator over segments), `sliceCompositeSegments:141`, `PriorityBytePatch:179`, `buildPriorityTensorSegments:190`.
- `buildPriorityTensorSegments` (UB-025 fix): collects all patch boundaries, walks elementary intervals, winner = highest `priority`, ties → later patch (`:232-242`); uncovered intervals fall back to sliced base segments with zero-fill (`:248-255`). This is how a windowed-head float edit (priority 10 in store) and MoE expert slices (priority 20) compose on the same tensor without dropping either (§4.6, `useWeightLabStore.ts:3538-3577`).
- Gotcha: `sliceBlob()` is optional on the interface — composite sources built from byte patches cannot produce a zero-copy `Blob` part, forcing the store's `createCompositeByteSource` + download-stream path instead of `new Blob(parts)` (§4.6 guards at `:3627-3635`, `:3666-3674`).

### 2.6 `tensorIO.ts` (490 lines) — ranged reads + packed-FP4 sidecar linking
- Imports: `byteSource (CompositeByteSliceSource, streamByteSource)`, `quantCodecs (decodeTensorBytesToFloat32, f8E4M3ToF32)`, `types`. Exports: `FP4_E2M1_TABLE:11`, `TensorDataUnavailableError:16` (thrown instead of zero-fill — the Phase-0 honesty fix), `PackedFp4Link:28`, `isPackedFp4Tensor:36`, `linkPackedFp4Record:62` (alias `linkPackedFp4:154`), `decodePackedFp4:161`, `getDtypeBlockGeometry:207`, `TensorIOOptions:241`, `TensorIO:248` (`readBytes/readFloats/readFloatsRange/readRowSlice/readPackedFp4Range`), `createTensorIO:478`, `decodeTensorRange:482`.
- Sidecar rule: ModelOpt NVFP4-in-U8 tensors are **unreadable alone** — `linkPackedFp4Record` binds the sibling `<name>_scale` (F8_E4M3, UE4M3 microscales, 1 per 16 weights) and `<name>_scale_2` (F32 global) by naming convention; `decodePackedFp4(bytes, scaleBytes, scale2, maxElements)` returns zeros/labels unavailable when the link is absent. Every engine (evaluator/profile/strategy/health) must call this or `TensorDataUnavailableError` — never decode U8 nibbles raw (the old fixed-0.05/0.06 scale fakes, `GRAPH_REPORT.md:435`).
- `TensorIO` resolves overlay precedence itself (`rawOverlays`, `layerOverrides`, expert patches via `buildPriorityTensorSegments`) so ranged reads during export/probe see the same bytes the UI shows.

### 2.7 `sha256.ts` (189 lines) — pure-TS streaming SHA-256
- Imports: `types` (`ByteSliceSource` type). Exports: `Sha256:15` (incremental `update`/`digest`, block buffer), `sha256BytesHex:169`, `sha256ByteSourceRange:173` (hashes a source range without materializing — used by streaming verification).
- Why it exists: `crypto.subtle.digest` is async-only and unavailable in some test/worker contexts; patch ledger + `.moex`/`.wmap` integrity need sync hashing (`patchAlgebra.ts:127-128`, `layoutFingerprint.ts` digests).

### 2.8 `weightMath.ts` (1,109 lines) — stats, ops, merges, verification
- Imports: `formatsCodec`, `ggufCodec`, `quantCodecs`, `sha256`, `types`. Exports: `BulkOpSpec:17`, `GradientOpSpec:26`, `MergeMethod:32` (`lerp|slerp|task|task_arithmetic|ties`), `mulberry32:35` (seeded PRNG — *only* sanctioned randomness; demo/probe synthesis must disclose it), `computeTensorStats:46`, `computeLodChannels:254` (multi-res stats for `.wmap`/3D), `applyBulkOp:321`, `applyHeadAblation:409` (exact-rank since Phase 0), `applyGradientOp:481`, `applyOfflineGradientStep:513`, `computePairwiseDiff:557`, `computeModelDiffSummary:608`, `mergeTensorArrays:642`, `sha256Bytes:725`/`sha256Hex:732` (async wrappers), `verifyExportIntegrity:743` (in-memory), `verifyStreamingExportIntegrity:920` (range-hashed streaming).
- Gotcha: verification *samples* — finite-value checks cap work (see `GRAPH_REPORT.md:378` audit notes) — a "verified" report (`VerificationReport`, `types.ts:624`) is only as strong as the path taken; streaming path hashes ranges via `sha256ByteSourceRange`, in-memory path hashes `Uint8Array`s. Cross-format untouched tensors must not be marked byte-identical without hash comparison (the `w1.txt` finding, `GRAPH_REPORT.md:148`).

### 2.9 `colormaps.ts` (100 lines) — colormaps + formatting (leaf)
- Exports: `ColormapName:1` (`coolwarm|viridis|cyan_amber`), `RGB:3`, stop tables, `sampleColormap:60`, `valueToNormalized:66` (diverging midpoint), `formatNumber:76` (digits=0 respects digits since UB-034 fix — old bug ignored the arg), `formatBytes:88`, `formatParams:95`. Used by every view; `cyan_amber` is the store default (`useWeightLabStore.ts:196`).

### 2.10 `shape3D.ts` (110 lines) — whole-model shape manifolds (leaf)
- Exports: `Model3DShape:1` (`stack|sphere|helix|torus|cylinder|pyramid`), `ShapeOption:3`, `MODEL_3D_SHAPES:9`, `ShapeProjectionBounds:18`, `projectPointToShape:31` (maps normalized 3D grid coords onto the manifold). Pure math; consumed by `binary3DLayout`, `neuron3DLayout`, `Scene3DModel`, `Scene3DNeurons`.

### 2.11 `demoModels.ts` (1,061 lines) — offline fixtures + virtual multi-GB sources
- Imports: `formatsCodec`, `ggufCodec`, `hfLiveLoader`, `quantCodecs`, `types`, `weightMath`. Exports: `DemoModelId:9`, `DemoFixtureInfo:26`, `DEMO_FIXTURES:54` (10 fixtures: `inkling_26b_nvfp4:56`, `qwen4_35b_a3b_nvfp4:63`, `bigllm_26b_stream:74`, `bigllm_2b_stream:81`, `qwen4_35b_a3b_coder_nvfp4:89`, `microllama_gguf:100`, `visionpatch_safetensors:107`, `nanoclassifier_onnx:114`, `grad_dump_npy:121`, `microllama_wmap:128`), builders `buildMicroLlamaGGUFBytes:156`, `…GradientsSafetensorsBytes:232`, `buildVisionPatchSafetensorsBytes:268`, `buildNanoClassifierONNXBytes:298` (hand-encoded protobuf), `buildStandaloneGradNpyBytes:368`; virtual sources `createVirtualBigLLMByteSource:662`, `createVirtualInkling26BByteSource:682`, `…26BNVFP4:702`, `createVirtualQwen4MoENVFP4ByteSource:723`, `VirtualMoENVFP4Config:822`, `createVirtualMoENVFP4ByteSource:849`; entry points `loadDemoModel:990`, `loadDemoVariantB:1055`, `loadDemoGradientModel:1059`.
- Flow: small fixtures serialize real bytes then run the *production parsers* (`parseGGUF/parseSafetensors/parseONNX/parseNpy`) so tests exercise codecs, not shortcuts. Large fixtures synthesize a procedural `ByteSliceSource` (`buildVirtualGGUFByteSourceFromDescs:439` → header from `buildGGUFHeaderBytes`, tensor bytes filled on-read via `readSlice:551`) — a 26B-param model with ~zero RAM. `populateFastInklingPreviews:961` pre-fills `previewBytes/previewRms` synchronously.
- Gotcha: `loadDemoModel` is async and signal-aware (`{signal, forceRetry, onProgress}`); fixtures with `hfRepoId` delegate to `loadHuggingFaceLiveModel` (`hfLiveLoader.ts:498`) — the "demo" dropdown can silently hit the network/server (§6d).

### 2.12 `hfLiveLoader.ts` (537 lines) — browser-side live HF client
- Imports: `ggufCodec (buildInferredArchitectureGraph)`, `types`. Exports: `HfLivePreset:18`, `HF_LIVE_PRESETS:37` (DeepSeek/Kimi/GLM/Qwen NVFP4 MoE presets), `HfSliceFetcher:100`, `createHfTensorByteSource:143`, `buildUnifiedModelFromHfManifest:278`, `HfLiveLoadOptions:426`, `parseApiJsonOrThrow:436`, `loadHuggingFaceLiveModel:498`.
- Flow: poll `/api/hf/model-status` (`startOrPollHfRepoManifest` server-side) until manifest ready → `GET /api/hf/model` → `buildUnifiedModelFromHfManifest` records tensors whose `source.readSlice` calls `fetchLiveTensorRange:107` → `/api/hf/tensor-slice?repo&tensor&start&end` (Range semantics server-side). Split-expert sources override `readScaleSlice` to fetch FP8/NVFP4 scale sidecars separately (`:267` — gracefully `null` offline). `decodeBase64Bytes:90` for non-streaming mock fixtures; `sleepAbortable:476` + `AbortSignal` threading for cancellation.
- Gotchas: `formatVersion === 'SafeTensors · Live HF'` is the sentinel the store uses to shrink hydration windows (§4.2); preset specs were historically hardcoded (audit `GRAPH_REPORT.md:115`) — always prefer the server manifest over `HF_LIVE_PRESETS` dims.

### 2.13 `hfProxyCore.ts` (1,545 lines) — server-side HF engine (zero `src/` imports)
- Exports: `HF_UPSTREAM_ORIGIN:58` (`https://huggingface.co`, pinned), `MAX_HF_SLICE_BYTES:59` (16 MiB/slice), validators `validateHfRepoId:68`/`validateHfFileName:77`/`validateHfTensorName:86`/`validateByteRange:95`, types `SafeTensorHeaderEntry:111`, `ParsedShardHeader:117`, `HfManifestTensor:123`, `HfRealMoELayerMetrics:144`, `HfModelManifestResponse:160`, `HfRepoLoadProgress:184`, `HfModelStatusResponse:194`, test seams `setHfProxyFetcherForTests:223`/`clearHfProxyCachesForTests:229`, `parseJsonTextSafely:267`, `fetchShardHeader:371`, `startOrPollHfRepoManifest:460` (non-blocking, in-memory job map), `getOrLoadHfRepoIndex:509` (config+index+all shard headers, cached), `extractLanguageLayerIndex:1179`, `decodeBf16ToFloat32:1189`/`decodeF16ToFloat32:1201`, `computeSampledByteRms:1271`, `computeRealRouterMetricsFromSlice:1317`, `fetchHfTensorSlice:1534`.
- Security posture: origin pinned (no SSRF to arbitrary hosts), repo/file/tensor allowlist regexes, range clamped to `MAX_HF_SLICE_BYTES`, shard paths validated. Server binds `0.0.0.0` regardless (§5) — the proxy is LAN-exposed by design in `server.ts:102`.
- Honesty rule: `computeRealRouterMetricsFromSlice` labels metrics `hf_router_bias` vs `hf_router_weight_l2` vs `measured_routing_sidecar` (`types.ts:457`); NVFP4 RMS refuses to invent scales (US-007 — returns unavailable without real sidecar bytes `:1280-1284`). Unmeasured layers must not inherit shifted copies (audit `GRAPH_REPORT.md:411`).

### 2.14 `moeEngine.ts` (2,845 lines) — MoE architecture, expert byte surgery, clipboard, transplant
- Imports: `quantCodecs`, `tensorIO`, `types`, `weightMath (mulberry32, sha256Hex)`. Exports (types `:16-228`): `MoEProjectionKey:16`, `MoEExpertStatus:17`, `MoELayoutMode:18`, `MoEColorMode:19`, `MoEExpertHealthGrade:20`, `CrossArchAlignmentMethod:21`, `MoEExpertBinaryDiff:26`, `MoETransferProvenance:42`, `MoEExpertHealthMetric:61`, `MoELayerRecord:111`, `MoEArchitectureInfo:139`, `MoEExpertBinarySlice:154`, `MoEClipboardPayload:175`, `MoEExpertEditOp:191`, `MoE3DSceneData:200`; functions `makeExpertSliceKey:234`/`parseExpertSliceKey:238`/`makeExpertIdKey:247`, `getExpertSliceByteRange:266`, `extractMoEArchitecture:315` (god #8), `resolveMoEProjectionTensor:700`→ actually `resolveMoEProjectionTensor:636`, `readExpertProjectionBytes:700` (god #10), `captureSingleExpertClipboard:846`, `captureFullLayerClipboard:913`, `evaluateClipboardCompatibility:1002`, `transformExpertBinarySlice:1094`, `adaptOrSpliceExpertBytes:1274`, `buildCompositeSegmentsWithExpertPatches:1368`, `buildMoE3DSceneData:1483`, `computeExpertBinaryDiff:1838`, `analyzeMoEExpertHealth:1964`, `inspectCrossArchDonorModel:2249`, `CrossArchProjectionAlphas:2507`, `transplantCrossArchExpert:2513`.
- Flow: `extractMoEArchitecture(model)` groups tensors by layer (`inferTensorLayerAndRole`), separates packed/split/fused expert layouts, skips quant scale sidecars (`:354` — they must never shadow weight matrices), attaches real HF metrics when present (`hasMeasuredRoutingSidecar:493`). `getExpertSliceByteRange` computes `[relativeByteOffset, length)` for expert *i* of *N* (handles fused 3D tensors `[E,out,in]`, split `ffn_gate_exps/up_exps/down_exps`, GGUF `ne`-reversed shapes).
- Edit flow: `transformExpertBinarySlice` applies scale/clamp/prune/noise/ablate/`patch_byte` in the *byte* domain and **refuses float-domain transforms on packed FP4/U8 without sidecar co-update** (`:1160-1178`, UB-002); `adaptOrSpliceExpertBytes` re-encodes a donor slice into the target dtype/block geometry for paste/transplant; `computeExpertBinaryDiff` produces byte-diff % + SHA for the UI/journal (§6c).
- Clipboard: capture reads *through* overlays (`expertSliceOverlays`, `layerBinaryOverrides`, `rawOverlays` params) — BUG-003/007 were exactly this being ignored on in-memory export.

### 2.15 `moeHealthEngine.ts` (1,752 lines) — router/spectral/quant health (REAP/HOPE lineage)
- Imports: `quantCodecs`, `tensorIO`, `types`. Exports: `RouterHealthRegime:14`, `SpectralHealthZone:16`, `ExpertActionRecommendation:23`, `QuantRiskTier:31`, `MoELayerRouterHealth:33`, `MoEModelHealthOverview:53`, `ExpertSpectralScan:67`, `LayerDeepScanReport:137`, `MOE_HEALTH_RESEARCH_PAPERS:161`, `normalizeRouterDistribution:224`, `computeGiniCoefficient:263`, `computeLayerRouterHealth:282`, `buildModelHealthOverview:417`, `computeSymmetricEigenvaluesDesc:528` (Jacobi eigensolver), `computeSpectralMetricsFromMatrix:584`, `decodePackedFp4E2M1Bytes:714`, `analyzeSuperWeightAndQuantRisk:945`, `inspectExpertDeepHealth:1048`, `scanLayerExpertsDeepHealth:1451`, `filterHealthMetrics:1668`, `buildHealthAuditJsonReport:1699`.
- Honesty rules (Phase 0): entropy/Gini/N_eff only with a *measured* routing sidecar, else `null`/`n-a` (`RouterHealthRegime` includes `'n-a'`); spectral α is a labeled heuristic; `computeDistStats` uses real excess kurtosis. The old fabrications (PRNG-seeded HOPE, filename-length seeds, router-RMS-as-saliency) are documented in `GRAPH_REPORT.md:409-411,429-431` — do not regress.

### 2.16 `expertEvaluator.ts` (2,428 lines) — KL/JS evaluator + structural compatibility + swap confidence
- Imports: `moeEngine` types, `quantCodecs`, `tensorIO (decodePackedFp4, TensorDataUnavailableError)`, `weightMath (mulberry32)`. Exports: `ExpertKLGrade:29`, `KLMetrics:31`, `ExpertKLEvalMetric:37`, `SubmatrixProbeConfig:58`, `LayerKLEvaluationReport:69`, `computeKLAndJSDivergence:102` (correct KL+JS math, histogram-based), `evaluateLayerExpertsKL:598`, `CompatibilityVerdict:945`, `LayerStructuralSpec:951`, `ModelStructuralSummary:967`, `ModelStructuralCompatibilityReport:1010`, `extractModelStructuralSummary:1055`, `evaluateLayerPairCompatibility:1223`, `evaluateModelStructuralCompatibility:1441`, `DepthZone:1578`, `CrossLayerKLTrendReport:1608`, `evaluateCrossLayerKLTrend:1639`, `SwapConfidenceReport:1994`, `generateSwapConfidenceReport:2086`.
- **Fitted `rowByteStride` hack (`:330-336`):** when reading a packed-U8 or sliced projection, if `totalRows * rowByteStride > sliceByteLength`, it *fits* stride down: `rowByteStride = max(blockBytes, floor(fitted/blockBytes)*blockBytes)` where `fitted = floor(sliceByteLength/totalRows)`. This exists because split-expert slices and fused-tensor row spans don't always divide evenly by the nominal row length (GGUF `ne` reversal + block padding); the fit assumes the slice is a whole number of block-aligned rows. It is a heuristic — if the true layout has trailing padding rather than shorter rows, probes read shifted data. Same pattern duplicated in `expertProfile.ts:253-260` (§2.25). Any layout fix must touch both.
- Probes are synthetic (seeded PRNG + sine stimulus, linspace-strided submatrix sampling since Phase 0 — was top-left-corner only); reports must carry that caveat (`GRAPH_REPORT.md:381-383`).

### 2.17 `expertProfile.ts` (955 lines) — comparative A/B expert profiling
- Imports: `quantCodecs`, `tensorIO`, `types` (+ evaluator helpers). Exports: `ActivationOverlayChannel:14` (`swiglu|gate|up`), `ComparativeProfileVerdict:15`, `LatentProbePoint:21`, `LatentGapRegion:37`, `ThresholdCurvePoint:48`, `ChannelActivationEntry:55`, `ThresholdMismatchDiagnostic:63`, `ComparativeExpertProfileReport:78`, `computeComparativeExpertProfile:568`, `findBestMatchingDonorSlot:911`; loaders `loadActiveExpertMatrices:462`, `loadDonorSlotMatrices:498` (via `readExpertProjectionBytes`).
- Fitted-stride twin of §2.16 at `:253-260` (`effectiveSliceLen` variant) feeding `rowSpanStart` closures (`:322,:345`) — identical caveat.
- Method: 48 probes × 6 regimes over gate/up→SwiGLU channels, latent-gap + threshold/sparsity curves, 64-channel blind-spot map. Synthetic stimulus bank (`getCanonicalStimulusBank`) — methodology limits are part of the report, not footnotes.

### 2.18 `expertStrategy.ts` (956 lines) — strategy compiler + layer alignment
- Imports: `demoModels (DemoModelId type)`, `expertEvaluator` types, `quantCodecs`, `tensorIO`, `types`. Exports: `StrategyDonorId:27`, `DonorLayerMappingMode:28`, `DonorSlotMappingMode:29`, `ExpertStrategyRule:31`, `ResolvedStrategyOperation:52`, `CompiledExpertStrategyPlan:70`, `parseExpertIndexList:100`/`formatExpertIndexList:131`, `compileExpertStrategyPlan:154`, `createPresetStrategyRules:310`, topology types `AttentionHeadTopology:405`/`FfnBlockTopology:426`, `ModelLayerAlignmentMap:450`, `ExpertSwapSuitability:470`, `AlignedExpertCandidate:472`, `buildLayerAlignmentMap:571`, `evaluateAlignedLayerExperts:784`.
- Flow: rules (per-projection gate/up/down ratios, donor/layer/slot mapping modes) → `compileExpertStrategyPlan` resolves donor tensors, validates shapes/dtypes, emits ordered ops the store executes via `transplantCrossArchExpert`/`adaptOrSpliceExpertBytes`. Alignment map pairs active↔donor layers by depth proportion and scores experts for suitability (`prime_swap|compatible|caution|protected`).

### 2.19 `layoutFingerprint.ts` (290 lines) — Phase-1 tensor layout fingerprints
- Imports: `quantCodecs (getDtypeSpecForName)`, `sha256`, `types (getGGMLTypeSpec)`. Exports: `TensorStorageOrder:17`, `TensorTransposeState:19`, `ScaleLayout:26`, `TensorBlockShape:28`, `LogicalTensorFingerprint:33`, `PhysicalTensorFingerprint:46`, `LayoutFingerprintInput:58`, `describeScaleLayout:89` (dtype→scale layout string, e.g. NVFP4 UE4M3 microscales), `computeLogicalFingerprint:169`, `computePhysicalFingerprint:226`, `canonicalStringify:235`, `fingerprintDigest:255`, `layoutDigest:264`, `computeLayoutDigest:271`, `verifyPhysicalFingerprint:282`.
- Purpose: validator-recomputable digests from manifest fields (shape/order/transpose/scale layout) so `.moex` manifests can be *verified* rather than trusted; used by `moexCodec` manifest validation (§2.22) and `phase1-fingerprint.test.ts`.

### 2.20 `patchAlgebra.ts` (231 lines) — Phase-1 patch-set algebra (ledger core)
- Imports: `sha256` only. Exports: `PatchRecord:45` (`id, tensorName, byteStart, byteEnd` exclusive, `beforeSha256, afterSha256, afterBytes` copied, `semanticDeps?`), `MergePatchSetsResult:57`, `SemanticConflict:65`, `OrderHazard:71`, `comparePatchRecords:77` (deterministic `(tensorName, byteStart, id)`), `makePatchRecord:111`, `patchesConflict:140`, `mergePatchSets:154`, `findSemanticConflicts:186`, `detectOrderHazards:212`.
- Semantics (doc comment `:3-43`): conflict = same tensor + overlapping range + different `afterSha256` (identical after-bytes = idempotent, empty ranges never conflict); merge is conservative for partial overlaps (whole-range hashes compared — deliberately advisory); semantic conflicts = non-overlapping patches sharing a `semanticDeps` tag; order hazards = hash-chain breaks vs predecessor. Store integration: §4.5.

### 2.21 `moex.ts` (1,129 lines) — duplicate canonical `.moex` serializer (test-only)
- Imports: `quantCodecs`, `weightMath (sha256Hex)`. Exports: `MOEX_MAGIC_TEXT:30`/`MOEX_MAGIC_BYTES:31`, `MOEX_VERSION_MAJOR:32`, `MOEX_SPEC_VERSION:34`, `MOEX_SCHEMA_PROFILE:35` (`expx-1.0-to-moex-v1`), `MOEX_HEADER_BYTE_LENGTH:38` (64), `MOEX_FLAGS:42`, `MoexFamilyId:57`, `MoexTensorRole:90` (incl. `quant_scale_sidecar:107`), header/manifest interfaces `:118-404`, `alignUp64:404`, `computeMoexSha256Hex:432`, `serializeToMoex:554`, `parseMoexBinaryHeader:927`, `deserializeMoex:953`, `verifyMoexChecksums:1099`, download helpers `:1105/:1117`.
- Status: **production does not import this file** — the store/panels use `moexCodec.ts`. `moex.ts` survives as the interop reference exercised by `moex.test.ts` (`CONTEXT.md:89` agrees; cleanup pending). Binary layout: `[0..64)` header (magic, version 1.0, flags, manifest length, aligned payload length, counts, payload SHA-256 at 32..63), then EXPX JSON manifest, then 64 B-aligned raw tensor payloads.
- Gotcha: two serializers drifting is the risk — any `.moex` format change must be made (or at least mirrored) in both, or interop tests are the only thing keeping them honest.

### 2.22 `moexCodec.ts` (2,305 lines) — production `.moex` extract/parse/inject
- Imports: `moeEngine`, `layoutFingerprint`, `quantCodecs`, `weightMath (sha256Bytes/sha256Hex)`, `types`. Exports: `MOEX_MAGIC:33` (8-byte incl. version), `MOEX_HEADER_BYTES:34`, `MOEX_ALIGNMENT:35`, flags `:38-41`, `MoEFamilyId:47`, `MoEXRoutingMechanism:57`, `MOEX_EXPX_SCHEMA_ID:69`, `MOEX_EXPX_SCHEMA_PROFILE:70`, `CanonicalMoELayoutStandard:81` + `CANONICAL_MOE_LAYOUT_STANDARDS:93`, embedded `MOEX_EXPX_JSON_SCHEMA:162`, `MoEXTensorRole:256`, `MoEFamilySpec:281` + `MOE_FAMILY_TAXONOMY:293` (8 families), `getMoEFamilySpec:488`, manifest types `MoEXTensorEntry:520`, `MoEXExtractedExpertRecord:541`, `MoEXManifest:554`, `ParsedMoEXArchive:635`, `MoEXInjectionCompatibility:646`, `detectSourceTensorLayoutStandard:678`, `validateMoexManifestAgainstExpxSchema:868` (strict allowlisted keys: `ROOT/TENSOR/EXPERT/LAYOUT_FINGERPRINT/…_ALLOWED_KEYS :777-859`), `detectModelMoEFamily:1188`, `extractExpertsToMoex:1420`, `parseMoex:1937`, `checkMoexInjectionCompatibility:2092`, `moexArchiveToUnifiedModel:2195`.
- Extraction flow: copies *raw* expert bytes through `readExpertProjectionBytes` (overlay-aware), exact router rows via `readExactRouterRowBytes:1342`, optional shared-expert sidecars (`includeSharedSidecar:1449`), `pushRawTensor` per slice with layout fingerprint + SHA-256, flags set for router/sidecars/alignment (`:1893`). Injection compatibility (`checkMoexInjectionCompatibility`) gates shape/dtype/family before the store splices bytes (§6c).

### 2.23 `structureVerifier.ts` (633 lines) — Phase-1 structural consistency (never throws)
- Imports: `moeEngine (extractMoEArchitecture)`, `quantCodecs`, `types`. Exports: `StructureCheck:5`, `StructureReport:13`, `verifyModelStructure:186`, `summarizeStructureFailures:628`.
- 8 checks: router dims, top-k, projection triples (gate/up/down completeness), packed/split consistency, shared sidecars, router bias presence, scale sidecars, dtype rules. Called on every `activateModel` (store `:428` — failures surface as a toast) and by `ExportVerifyModal` (error-severity failures block export, Phase 1).

### 2.24 `binary3DLayout.ts` (1,505 lines) — exact whole-model 3D binary layout
- Imports: `colormaps`, `quantCodecs (decodeTensorBytesToFloat32, getDtypeSpecForName)`, `shape3D`, `types`. Exports: `BinaryGlyphMode:6`/`BinaryLayoutMode:7`/`BinaryColorMode:8`/`BinaryLodScope:9`, `GLYPH_ATLAS_CHARS:12`/`GLYPH_ATLAS_COUNT:13`, `MAX_EXACT_3D_WEIGHTS:16` (1,000,000), `EXACT_PAGE_SIZE:17` (262,144), `charToGlyphIndex:24`, `TensorVolumeBox:29`, `Binary3DSceneData:59`, `factorizeWeightsTo3DGrid:241`, `buildBinary3DSceneData:308`.
- Flow: per-tensor volume boxes placed by `projectPointToShape`; glyph-per-weight only under exact caps (paging beyond), else sampled proxy + `previewRms` entropy. Consumed by `Scene3DModel` (§3.24).

### 2.25 `neuron3DLayout.ts` (1,701 lines) — neuron/synapse scene data
- Imports: `colormaps`, `shape3D`, `types`. Exports: `NeuronLayoutMode:5`, `NeuronConnectionFilter:6`, `NeuronSynapseScope:7`, `NeuronBankKind:8`, `MAX_ALL_EXACT_SYNAPSES:12` (350,000), `EXACT_SYNAPSE_PAGE_SIZE:14` (200,000), edge-kind consts `:16-18`, `NeuronNode:20`, `Neuron3DSceneData:86`, `NeuronPathTrace:140`, `getNeuronMeta:182`, `buildNeuron3DSceneData:474`, `computeConnectedPath:1602`.
- Honesty rule: exact synapses only from hydrated floats (US-010 — no fabricated weights for unhydrated tensors; unhydrated → preview/sampled display explicitly). Consumed by `Scene3DNeurons` (§3.25).

### 2.26 `tensorEditor3DLayout.ts` (646 lines) — 3D voxel tensor editor layout
- Imports: `quantCodecs (getDtypeSpecForName)`, `types`. Exports: `TensorEditorViewMode:4` (`all-binary-hex|binary-only|hex-code`), `TensorByteDescriptor:6`, `TensorEditorPickHitbox:26`, `TensorEditor3DSceneData:53`, `describeTensorByte:82`, `formatTensorBytecodeLine:246`, `computeByteBlastRadiusCoords:263`, `buildTensorEditor3DData:286`.
- Flow: one glyph per *byte* (not element) with block-field descriptors (scale/min/nibble ownership via `inspectTensorBlock` geometry), pick hitboxes per byte/slice for raycasting, blast-radius coords for bit-flip preview. Consumed by `Scene3DTensorEditor` (§3.26).

### 2.27 `meshExport.ts` (280 lines) — GLB/PLY export from scene geometry
- Imports: `three`, `GLTFExporter`, `colormaps`, `types`, `weightMath (computeLodChannels)`. Exports: `buildTensorTerrainGeometry:7`, `buildFullModel3DGroup:50`, `buildFullModel3DGroupAsync:94` (disk-backed: streams per-tensor slices), `exportSceneToGLB:160`, `exportGeometryToPLY:179`, `exportGroupToPLY:224`.
- Gotcha (audit `GRAPH_REPORT.md:379`): PLY export historically covered one tensor only — full-model path is `buildFullModel3DGroupAsync`; verify tensor coverage when touching.

### 2.28 `wmapCodec.ts` (805 lines) — `.wmap` pattern snapshots + MoE patch bundles
- Imports: `ggufCodec (buildInferredArchitectureGraph)`, `quantCodecs`, `tensorIO`, `weightMath`, `types`. Exports: `MoEWmapValidationReport:37`, `WmapMoEPatchDescriptor:49`, `WmapMoEBundleManifest:59`, `recordWmap:111`, `parseWmap:225`, `validateMoECrossModelPatches:401`, `recordMoEWmap:576`, `resolveBaseTensorFloats:799`.
- Format: v1 = LOD tiles (`WmapTileData`) + stats per tensor, **zero runnable weights** (store refuses checkpoint export from `.wmap`, §4.6); v2 = MoE patch bundle with per-slice SHA-256 (cross-model paste validation). `recordWmap` on unhydrated tensors must not fabricate zero tiles as a "pattern snapshot" (audit `GRAPH_REPORT.md:378`).

> Test files in `src/core/` (not production, 18): `codecs.test.ts` (1,224 lines), `moeEngine.test.ts`, `moeHealthEngine.test.ts`, `expertEvaluator.test.ts`, `expertProfile.test.ts`, `expertStrategy.test.ts`, `hfProxyCore.test.ts`, `moex.test.ts`, `moexCodec.test.ts`, `remediation.test.ts`, `phase0-{evaluator,health,moeEngine,profile,quant}.test.ts`, `phase1-{certificates,evidence,fingerprint,patchAlgebra,structure}.test.ts`. Run: `npx tsx --test src/core/*.test.ts` (no `test` script in `package.json`).

---

## 3. `src/components/` — every file (26)

> Store-hook pattern (applies to all below unless noted): **no component calls `useWeightLabStore()`**. `App.tsx:46` calls it once and drills ~60 fields/callbacks as props; `LeftExplorer` and `MoEWorkspace` receive the whole `store: WeightLabStore` object; `TopBar`/`ExportVerifyModal` import only store *types*. "Store hooks used" therefore reads "props from store" — signature changes ripple through `App.tsx` prop wiring, invisible to GitNexus impact (§1.2).

### 3.1 `TopBar.tsx` (80 lines)
- Props (`TopBarProps:4`): `activeTab: WorkspaceTab`, `onSelectTab`, `onOpenExport`, `editCount`. Pure presentational; 6 workspace tabs (`studio|moe|gradients|ablation|diff|metadata`, `useWeightLabStore.ts:178`) + export button with journal-edit badge.

### 3.2 `LeftExplorer.tsx` (524 lines)
- Props (`LeftExplorerProps:8`): `{ store: WeightLabStore }` — the only whole-store consumer besides `MoEWorkspace`. Renders demo/HF/local pickers (`DEMO_FIXTURES`, `loadLocalFiles`, `loadHuggingFaceRepo`), ByteMap segments, tensor tree grouped by `inferTensorLayerAndRole`,.dtype filter (audit: filter not cleared on model switch, `GRAPH_REPORT.md:124`).
- Interactions: file inputs (single + multi-shard), HF repo text submit, tensor select → `store.selectTensor`, search. No local model state beyond UI filters.

### 3.3 `RightInspector.tsx` (875 lines)
- Props (`RightInspectorProps:22`, 19 fields): `tensor, resolvedDtype, isPromoted, isModified, isReadOnly, values, baseValues, stats, blockInspection, selectedCell, selectedRegion, blastRadiusCoords` + callbacks `onSelectCell/onSelectRegion/onSetBlastRadius/onFlipScalarBit/onEditBlockField/onEditSingleCellFloat/onRunBulkTransform/onPromotePrecision/onRevertTensor`.
- Three inspector modes (Bit/Block via `decodeIEEE754Bits`/`inspectTensorBlock`, Float/Bulk via `BulkOpSpec`, Precision promotion F16/Q8_0/F32). All edits delegate to store callbacks → journal (§4.4); read-only tensors (`isReadOnly`, `.wmap`) disable mutation controls.

### 3.4 `HeatmapCanvas.tsx` (391 lines) — Studio "heatmap" lens
- Props (`HeatmapCanvasProps:6`): `tensor, values, baseValues, colormap, selectedCell, selectedRegion, blastRadiusCoords, onSelectCell, onSelectRegion`. Canvas 2D imperative render (`render:116`, `getDrawRect:94`, `coordsFromEvent:200`); mouse down/move/up (`:239/:214/:256`) for cell click + drag-region select; zoom/pan state local. GitNexus: called only from `App`.
- Gotcha: values are the *windowed/head* floats for oversized tensors — heatmap coordinates map through `getMatrixDims` rows/cols of the hydrated window, not the full tensor, when `windowedTensors` contains the name.

### 3.5 `NumericGrid.tsx` (235 lines) — Studio "grid" lens
- Props (`NumericGridProps:5`): `tensor, values, baseValues, outerIndex, selectedCell, blastRadiusCoords, isReadOnly, onSelectCell, onCommitCellEdit`. DOM grid of formatted numbers (`formatNumber`), click-to-select, inline commit → `editSingleCellFloat`. Capped render (outer-index slices only) to avoid DOM blowup on large matrices.

### 3.6 `DistributionView.tsx` (307 lines) — Studio "distribution" lens
- Props (`DistributionViewProps:6`): `tensor, stats: TensorStats, onJumpToCell`. Histogram/percentile/quadrant render from precomputed `TensorStats` (store `activeStats`), finite/range badges; click bucket → `onJumpToCell(row,col)` → select cell in other lenses.

### 3.7 `ArchitectureGraph.tsx` (262 lines) — Studio "dag" lens
- Props (`ArchitectureGraphProps:6`): `model, selectedTensorName, modifiedTensorNames, onSelectTensor`. SVG/DOM layout of `model.graph.nodes/edges` (`buildInferredArchitectureGraph`), pan/zoom local state (`useRef` transform), node click → `selectTensor`; modified tensors badged.

### 3.8 `Scene3DHeightmap.tsx` (595 lines) — Studio "3d-heightmap" lens (Three.js)
- Props (`Scene3DHeightmapProps:10`): `tensor, values, gradValues, heightSource ('weights'|'gradients'|'delta'), learningRate?, onChangeHeightSource, colormap, selectedCell, blastRadiusCoords, onSelectCell`.
- Three specifics: renderer mounted once in `useEffect` (`:114`), `PMREMGenerator` + `RoomEnvironment:130-131`, `OrbitControls:147`, on-demand RAF (`pendingRaf:221`, `disposed` flag `:158`), terrain `Mesh` displaced by selected source (delta = grad×lr preview, eta hardcoded audit `GRAPH_REPORT.md:126`), `Raycaster:236` on pointerdown → cell select. Disposal (`:329-363`): cancel RAF, `controls.dispose()`, `envTex/pmrem/renderer.dispose()`, terrain+marker geometry/material dispose on rebuild. No store hook — floats arrive as props from `App` (`getResolvedFloats`/`getGradientFloats`).

### 3.9 `Scene3DModel.tsx` (1,231 lines) — Studio "3d-model" lens (default landing view)
- Props (`Scene3DModelProps:19`): `model, selectedTensorName, modifiedTensorNames, colormap, selectedCell, blastRadiusCoords, editRevision, getResolvedRawBytes, getResolvedFloats, onSelectTensor, onOpenTensor3DEditor, onDrillToHeightmap`.
- Three specifics: mount-once renderer (`:424`) + `OrbitControls:462`; glyph atlas texture (`createGlyphAtlasTexture:51`, chars from `binary3DLayout`), `THREE.Points` (1-vertex sprites, `frustumCulled=false:792`) for >350K-weight models vs `InstancedMesh` proxies (`:837`, invisible pick proxies carry raycast `instanceId`→tensor), `LineSegments` wire highlights/corner ticks/conduits; `detectSoftwareWebGL:34` banner path. Picking: `Raycaster:572` against proxies first (cheap), points only when sparse. Disposal: full teardown incl. atlas texture, glyph/proxy/wire geometry+materials, group children popped+disposed (`:680-747`); rebuild keyed by `editRevision`/mode via imperative `api` ref (`:375-382`) — renderer never recreated. Camera presets via `getCameraForMode:125` per `BinaryLayoutMode`.

### 3.10 `Scene3DNeurons.tsx` (1,674 lines) — Studio "3d-neurons" lens (Three.js)
- Props (`Scene3DNeuronsProps:34`): `model, selectedTensorName, modifiedTensorNames, colormap, editRevision, getResolvedFloats, onSelectTensor, onSelectCell, onOpenTensor3DEditor`.
- Three specifics: mount-once (`:378`), `PMREM`+`RoomEnvironment:403-408` (env disposed immediately after baking `:407`), dual representation — `InstancedMesh` PBR spheres ≤8,000 exact neurons (`:754`) else `THREE.Points` (`:860`, 425K+ neurons), signal-pulse `InstancedMesh` (`:1147`) animated via own RAF loop (`:1209`). Picking (`:514-601`): `Raycaster` for instanced path; *exact ray-to-point* distance scan for Points path (`pickPeakNeuron`, `allowMassiveScan` gate `:537`) — O(n) per click, hence gated. Disposal (`:654-714`): RAF cancel, controls, ring/env/renderer, per-mesh geometry/material/map disposal. Data from `buildNeuron3DSceneData` (exact-only honesty, §2.25).

### 3.11 `Scene3DTensorEditor.tsx` (1,053 lines) — per-tensor byte editor (Three.js)
- Props (`Scene3DTensorEditorProps:26`): `tensor, resolvedDtype, rawBytes, baseRawBytes?, floats, selectedCell, isReadOnly, editRevision, onSelectCell, onFlipRawBit, onPatchRawByte, onEditSingleCellFloat, onBackToFullModel`.
- Three specifics: mount-once (`:308`), glyph atlas (shared `GLYPH_ATLAS_CHARS` from `binary3DLayout`), invisible `InstancedMesh` pick proxies per byte (`:723`) + slice proxies (`:744`), `LineSegments` slice frames/cursors; raycast (`:437`) → byteIndex/bitIndex → store `flipRawTensorBit`/`patchRawTensorByte`; keyboard cell nav. Disposal (`:570-626`) mirrors `Scene3DModel` (atlas, proxies, frame/cursor groups). No `RoomEnvironment` (flat glyph shading by design).

### 3.12 `Scene3DMoE.tsx` (957 lines) — MoE arena (Three.js)
- Props (`Scene3DMoEProps:27`): `architecture: MoEArchitectureInfo, selectedLayer, selectedExpert, modifiedExperts, expertBinaryDiffs, healthReport, colorMode: MoEColorMode, onColorModeChange, editRevision, onSelectExpert`.
- Three specifics: mount-once (`:168`), `PMREM`+`RoomEnvironment:191-192`, three `InstancedMesh` sets — experts (`:468`), router hubs (`:519`), health beacons (`:553`) — + `LineSegments` router links (`:588`) and selection frame (`:603`). Raycast (`:304`) → `instanceId` → `(layer,expert)` via `MoE3DSceneData` mapping; color modes (`router|health|edits|rms`) recolor instance colors without rebuilding geometry. Disposal (`:412-454`): RAF, controls, traversed geometry/material dispose, env/pmrem/renderer. Data: `buildMoE3DSceneData` (`moeEngine.ts:1483`).

### 3.13 `MoEWorkspace.tsx` (2,372 lines) — MoE studio shell (largest component)
- Props (`MoEWorkspaceProps:57`): `{ store: WeightLabStore, onOpenExport, onOpenTensorInStudio }`. Owns `MoEPanelTab` sidebar (Edit/Mix/Strategy/Profile/Eval/Health/All), selected layer/expert, donor/clipboard state mirroring, and wires every store MoE callback (`editMoeExpert`, `pasteMoeClipboard`, `mixCrossArchExpert`, strategy/eval/profile/health executors, `.moex` extract/inject, `.wmap` export) into panels + `Scene3DMoE`. Helpers: `triggerBinaryDownload:138`, `runAsyncAction`. Audit history: donor dropdowns not reset on model switch (`GRAPH_REPORT.md:125`), strategy rules stale across switches (`:129`) — check `activateModel` resets when touching.

### 3.14 `MoEHealthPanel.tsx` (1,010 lines)
- Props (`MoEHealthPanelProps:39`): `moeArchitecture, moeHealthReport, selectedLayer/Expert, modifiedExperts, editRevision, busyLabel, isReadOnly` + `onSelectExpert/onInspectDeepHealth/onScanLayerDeepHealth/onCopyExpert/onAblateExpert/onRevertExpert/onRepairWithDonor/onSendRemediationToStrategy/onJumpToMixer`.
- Renders router-health regimes, spectral zones, Gini/N_eff (only where measured — `n-a` chips otherwise), deep-scan progress, audit-JSON export (`handleExportAuditJson`), remediation queue → strategy rules. Phase-1: evidence chips on findings. No direct store hook; all effects via props.

### 3.15 `MoEExpertEvaluatorPanel.tsx` (1,567 lines)
- Props (`MoEExpertEvaluatorPanelProps:40`): `activeDemoId, moeArchitecture, selectedLayer/Expert, editRevision, isReadOnly` + `evaluateMoeLayerKL/evaluateMoeCrossLayerKLTrend/checkMoeStructuralCompatibility/generateMoeSwapConfidence/onQuickAblateExpert/onQuickRevertExpert/onJumpToMixer`.
- Subtabs: layer KL/JS ranking, cross-layer trend (embeds `KLLayerTrendChart`), structural compatibility, swap confidence. Baseline/donor selects (`self_base` vs `StrategyDonorId`). Heavy compute runs in store callbacks → core engines; panel holds only selection/filter state.

### 3.16 `MoEStrategyPanel.tsx` (770 lines)
- Props (`MoEStrategyPanelProps:38`): `moeArchitecture, moeHealthReport|null, selectedLayer/Expert, editRevision, isReadOnly, busyLabel, hasCustomDonor?, customDonorLabel?, onSelectExpert, buildMoeLayerAlignmentMap, evaluateMoeAlignedLayerExperts, onExecuteStrategy, queuedExternalRule?, onConsumeQueuedRule?`.
- Rule editor (per-projection ratios, mapping modes, presets via `createPresetStrategyRules`), embeds `LayerAlignmentMapView`, compiles plan → `onExecuteStrategy(plan)` (store `executeMoeExpertStrategy`). External rules arrive from Health/Profile panels via `queuedExternalRule`.

### 3.17 `ComparativeExpertProfileView.tsx` (1,173 lines)
- Props (`ComparativeExpertProfileViewProps:22`): `moeArchitecture, selectedLayer/Expert, donorDemoId, onDonorDemoIdChange, hasCustomDonor?, customDonorLabel?, editRevision, isReadOnly, compareMoeExpertProfiles, findBestProfileDonorSlot, onSendToStrategy, onJumpToMixer`.
- Renders `ComparativeExpertProfileReport`: per-channel (gate/up/SwiGLU) activation overlays, latent-gap regions, threshold curves, verdict badges (`verdictMeta`). Send-to-strategy bridges to `MoEStrategyPanel` rules.

### 3.18 `LayerAlignmentMapView.tsx` (895 lines)
- Props (`LayerAlignmentMapViewProps:22`): `moeArchitecture, selectedLayer/Expert, editRevision, donorDemoId, onDonorDemoIdChange, hasCustomDonor?, customDonorLabel?, queuedLayers, buildMoeLayerAlignmentMap, evaluateMoeAlignedLayerExperts, onSelectExpert, onAddSelectionToStrategy`.
- 48-layer strip × expert grid of `AlignedExpertCandidate` suitability (`prime_swap|compatible|caution|protected`), donor/layer bridge selects, suitability filter; row click adds `ExpertStrategyRule` to strategy queue.

### 3.19 `KLLayerTrendChart.tsx` (283 lines)
- Props (`KLLayerTrendChartProps:4`): `report: CrossLayerKLTrendReport, selectedLayer, onSelectLayer`. Pure SVG/canvas line chart (depth zones early/middle/deep), click → layer select. No store, no Three.

### 3.20 `MoEXExtractorPanel.tsx` (896 lines)
- Props (`MoEXExtractorPanelProps:45`): `model, moeArchitecture|null, selectedLayer/Expert, vaultEntries: MoEXVaultEntry[], onExtractMoex, onImportMoexFile, onInjectMoexExpert, onOpenArchiveInStudio`. Exports `MoEXVaultEntry:38`.
- UI for `extractExpertsToMoex` (layer/expert/batch selection via `parseExpertIndexList`, shared-sidecar toggle), session vault list (persisted only in store state — audit: vault not cleared on model switch was UB-031, fixed in `activateModel`), parse summary (`ParsedMoEXArchive`), injection target pickers gated by `checkMoexInjectionCompatibility` verdicts, binary download via `triggerBinaryDownload`.

### 3.21 `GradientsWorkspace.tsx` (475 lines)
- Props (`GradientsWorkspaceProps:7`): `model, gradModel, gradOverlays, getResolvedFloats, getGradientFloats, onAttachDemoGradients, onAttachLocalGradientFile, onEditGradientTensor, onCommitOfflineStep, onExportPatchedGradients, onInspectIn3D`.
- Attach demo/local gradient model, per-tensor grad ops (`GradientOpSpec`), offline step commit (grad→weight apply with lr), patched-gradients export, jump into heightmap delta view. Gradient overlays are float-only (`gradOverlays`), journaled as `gradient_step`/`float_op`.

### 3.22 `AblationWorkspace.tsx` (411 lines)
- Props (`AblationWorkspaceProps:6`): `model, modifiedTensorNames, getResolvedFloats, onRunAblation(tensorName, headCount, headIndices, retentionFactor, axis), onRevertTensor`.
- Attention-head ablation UI (head count/indices/retention/axis) over the *selected* tensor's resolved floats; audit note: workspace kept stale tensor head state across selections (`GRAPH_REPORT.md:122`) — head selection state is local and must re-derive on tensor change.

### 3.23 `DiffMergeWorkspace.tsx` (376 lines)
- Props (`DiffMergeWorkspaceProps:7`): `modelA, modelB|null, colormap, getFloatsA, getFloatsB, onLoadDemoB, onLoadLocalB, onApplyMerge(tensorNames, method, alpha)`.
- Pairwise diff heat-strip (canvas, `computePairwiseDiff`/`computeModelDiffSummary`) + merge (lerp/slerp/task/ties alpha) into model A via store `applyModelMerge` → journal `merge`. B-model loading reuses demo/local loaders with separate float cache (`compareFloatCacheRef`).

### 3.24 `MetadataLedgerWorkspace.tsx` (501 lines)
- Props (`MetadataLedgerWorkspaceProps:6`): `model, metadataState, journal, redoStack, modifiedTensorNames, onUpdateMetadata, onDeleteMetadata, onUndo, onRedo, onRevertTensor`.
- KV ledger table (add/edit/delete with type coercion `validateAndCoerce`), undo/redo + per-tensor revert, journal history list. Embeds `ProjectDocsViewer` (docs tab). Metadata edits journal as `meta_kv` with before/after snapshots.

### 3.25 `ProjectDocsViewer.tsx` (294 lines)
- Props (`ProjectDocsViewerProps:6`): `docKind: 'progress'|'development'`. Imports `Progress.md?raw` + `Development.md?raw` at build time (Vite `?raw`), tiny markdown→block renderer (`parseMarkdownToBlocks`, `DocBlock`). No store. Note: docs are bundled into the JS chunk — editing them changes the build, not runtime config.

### 3.26 `ExportVerifyModal.tsx` (688 lines)
- Props (`ExportVerifyModalProps:25`): `isOpen, onClose, model, activeTensor, colormap, modifiedCount, promotedCount, hasAnyNonFinite, getResolvedFloats, onBuildVerifiedExport(targetFormat, allowNonFinite), onGenerateWmap(resolution, includeGradients), onLoadWmapStandalone`.
- Tabs: checkpoint export (gguf/safetensors/onnx/npy via store `buildVerifiedExport` → `ExportArtifactResult`, download honors streaming `Blob` vs composite source + `showSaveFilePicker` when available), `.wmap` snapshot, 3D mesh export (`meshExport` GLB/PLY from live scene), verification report + Phase-1 structural banner (`verifyModelStructure`/`summarizeStructureFailures` — error severity blocks). Non-finite guard toggle feeds `allowNonFinite`.

---

## 4. `src/state/useWeightLabStore.ts` anatomy (3,978 lines; hook at `:181`, type at `:3978`)

### 4.1 Module constants (`:162-167`)
- `STREAMING_THRESHOLD_BYTES = 16 MiB` — files above parse via streaming (`parseGGUFStreaming`/`parseSafetensorsStreaming`), below via `arrayBuffer()` + in-memory parsers.
- `MAX_HYDRATED_TENSOR_BYTES = 32 MiB` — full-hydration ceiling per tensor.
- `MAX_HYDRATED_TENSOR_ELEMENTS = 32M` floats (=128 MiB Float32) — element ceiling (low-bit tensors: bytes fit, elements don't).
- `WINDOWED_HYDRATE_BYTES = 4 MiB` — window size for oversized tensors (block-aligned down).
- `MAX_RAW_LRU_BYTES = 192 MiB`, `MAX_FLOAT_LRU_BYTES = 256 MiB` — LRU caps (**note:** `CONTEXT.md:98` says ~256/~512 MiB — stale, see §7).
- `ExportArtifactResult:169` (`bytes?|blob?+streamSource+fileName+report+isStreamingExport`), `WorkspaceTab:178`, `StudioLens:179`.

### 4.2 State fields by group (`:182-247`)
- **Loading:** `model:182`, `activeDemoId:183` (default `'inkling_26b_nvfp4'`), `loadingMessage:184` (boot string), `loadingPercent:185`, `errorMessage:186`, `lastFailedLoad:187` (`{kind:'demo',id}|{kind:'hf',repoId}`), `toast:192`, `loadSeqRef:190` + `loadAbortRef:191` (sequence+`AbortController` race guards).
- **Navigation/selection:** `workspaceTab:194`, `studioLens:195` (default `'3d-model'`), `colormap:196` (`'cyan_amber'`), `selectedTensorName:197`, `selectedCell:198`, `selectedRegion:199`, `blastRadiusCoords:206`, `heightSource:207` (`weights|gradients|delta`).
- **Overlays (copy-on-write edit state):** `floatOverlays:210` `Map<name,Float32Array>`, `rawOverlays:211` `Map<name,Uint8Array>`, `promotedDtypes:212` `Map<name,string>`, `metadataState:213` `MetadataEntry[]` (working copy), `expertSliceOverlays:216` `Map<sliceKey,Uint8Array>`, `layerBinaryOverrides:217` `Map<name,CompositeByteSegment[]>`, `modifiedExperts:218` `Map<expertIdKey,MoEExpertStatus>`, `expertBinaryDiffs:219`, `moeTransfers:220` `MoETransferProvenance[]`, `lastMoeWmapValidation:221`, `moeClipboard:222`, `moexSessionVault:223` `MoEXVaultEntry[]`.
- **Journal:** `journal:229`, `redoStack:230`, `seqRef:231` (monotonic entry seq, reset to 1 in `activateModel`).
- **Gradients/compare:** `gradModel:234`, `gradOverlays:235`, `compareModel:236`.
- **Hydration:** `hydrationRevision:245` (bump triggers 3D re-reads), `hydratingTensorName:246`, `windowedTensors:247` `Set<string>` (tensors holding only a head window).

### 4.3 Refs/caches with sizes (`:226-259`, helpers `:284-340`)
- `donorModelCacheRef:226` `Map<id,UnifiedModel>` — unbounded by design (demo donors are virtual/cheap; custom donor held here too).
- `baseFloatCacheRef:239` + `baseFloatLruBytesRef:240` — Float32 LRU, cap `MAX_FLOAT_LRU_BYTES` (256 MiB), eviction in `putBaseFloatLru:315` (protects active tensor).
- `rawLruCacheRef:241` + `rawLruBytesRef:242` — raw-bytes LRU, cap 192 MiB, `putRawLru:284`; evicting raw also evicts the paired float entry (`:304-307`).
- `gradFloatCacheRef:243`, `compareFloatCacheRef:244` — plain Maps, cleared on activation/attach (no byte cap; bounded by attached model size in practice).
- `patchLedgerRef:259` `PatchRecord[]` — Phase-1 ledger (§4.5), *not* cleared by `activateModel`'s visible resets (check when adding model-switch paths).
- Toast auto-dismiss `useEffect:278` (4,200 ms).

### 4.4 Journal entry shape (`types.ts:533-561`, pushed via `pushJournal:955`)
- Identity: `id, seq` (from `seqRef`), `timestamp`. Subject: `tensorName, editMode: EditModeKind, summary, affectedCount, maxAbsDelta, hasNonFinite`.
- Before/after snapshot pairs (all optional, filled per edit kind): `beforeFloat/afterFloat`, `beforeRaw/afterRaw`, `beforePromotedDtype/afterPromotedDtype`, `beforeMetadata/afterMetadata`, `beforeExpertSlices/afterExpertSlices` (`Map<sliceKey,Uint8Array|undefined>`), `beforeLayerOverrides/afterLayerOverrides`, `beforeModifiedExperts/afterModifiedExperts`, `beforeExpertBinaryDiffs/afterExpertBinaryDiffs`, `beforeMoeTransfers/afterMoeTransfers`.
- Undo/redo (`undo:3067`, `redo:3168`) replay these snapshots symmetrically; `revertTensor:3254` rolls one tensor back to base (audit history: revert was not journaled — `GRAPH_REPORT.md:119`; current code journals via the same snapshot mechanism).

### 4.5 Patch ledger — Phase 1 (`patchLedgerRef:259`, `registerPatches:260-276`)
- `registerPatches(records)` runs `mergePatchSets(ledger, records)` (`patchAlgebra.ts:154`); on any conflict it toasts (`Patch conflict aborted: <id> overlaps ledger patch … [byteStart,byteEnd)`) and returns `false` — callers must abort the edit. On success the merged array replaces the ledger. Records built via `makePatchRecord` (SHA-256 before/after over the patch range, `patchAlgebra.ts:111`).
- Scope limit: conflicts are *byte-range* conflicts on the same tensor; `findSemanticConflicts`/`detectOrderHazards` exist in core but the store gate is the byte-conflict check only.

### 4.6 Callback families (line = definition in `useWeightLabStore.ts`)
- **Toast/LRU/pick/prehydrate/activate:** `showToast:249`, `putRawLru:284`, `putBaseFloatLru:315`, `pickPreferredTensor:342` (priority: `blk.0.attn_q.weight` → router 2D ≥64 elems → attn_q → any 2D ≤16 MiB → any ≥2D → first), `prehydratePreferredTensor:353` (disk-backed only; Live-HF window `min(4 MiB,256 KiB)` vs local `4 MiB`, full read ≤32 MiB/32M elems; block-aligned-down read length), `activateModel:377` (clears float/raw/grad caches, all overlay Maps, journal/redo, `seqRef=1`; clears gradModel+gradOverlays UB-009 and MoEX vault UB-031 unless `preserveMoexVault`; seeds raw LRU from preloaded bytes, `windowedTensors` from `preloadedRaw.isWindowed`; copies metadata; runs `verifyModelStructure` → warn toast on failure `:428-438`; selects preferred tensor + full-region `SliceRegion`), `cancelActiveLoad:474` (seq bump + abort).
- **Boot:** `useEffect:454-472` — `loadDemoModel('inkling_26b_nvfp4')` → prehydrate → activate; `alive` flag guards unmount.
- **Loading:** `switchDemo:485` (seq/abort guards, `onProgress` gated by seq, AbortError swallowed, `lastFailedLoad={kind:'demo'}` on error), `loadHuggingFaceRepo:542` (same pattern via `loadHuggingFaceLiveModel`; preset id matched case-insensitively for `activateModel` tag), `retryLastFailedLoad:589`, lazy hydration `useEffect:599-650` (on selection change for disk-backed tensors: same window math but Live-HF cap 512 KiB here vs 256 KiB in prehydrate — note the divergence), 3D preview prefetcher `useEffect:653-711` (batches of 28, ≤1 KiB/tensor head reads, real sampled RMS via `decodePackedFp4`/`decodeTensorBytesToFloat32` — never for Live HF), `loadLocalFiles:713` (multi-shard SafeTensors branch → streaming headers zero-RAM; single file: `detectModelFormatFromFile`, >16 MiB GGUF/SafeTensors streaming, >512 MiB ONNX/NPY rejected with convert-first error, else `arrayBuffer()`+in-memory parse; `.moex` → `parseMoex`+`moexArchiveToUnifiedModel`+vault append with `preserveMoexVault`), `loadLocalFile:790`, `loadWmapBytesStandalone:797`.
- **Resolution (read path):** `getBaseFloats:808`, `getResolvedFloats:825` (overlay∂float cache∂decode — windowed tensors decode only the hydrated head), `getBaseRawBytes:834`, `getResolvedRawBytes:843`, `getResolvedDtype:855` (promoted dtype wins), memos `activeTensor/activeFloats/activeBaseFloats/activeStats:863-878`, `modifiedTensorNames:919`, `hasAnyNonFinite:932`, `selectTensor:941`.
- **Editing:** `pushJournal:955`, `flipScalarBit:968` (IEEE bit via `decodeIEEE754Bits`/`toggleIEEE754Bit` → re-encode → raw overlay), `editBlockField:1016` (`patchQuantizedBlockField`), `patchRawTensorByte:1062`, `flipRawTensorBit:1144`, `commitFloatEdit:1164` (shared float-edit funnel; windowed tensors restrict `targetDecodeCount` to hydrated length `:1183`), `editSingleCellFloat:1215`, `runBulkTransform:1291` (`applyBulkOp` over slice/tensor), `promoteTensorPrecision:1331` (F16/Q8_0/F32; **blocked on windowed tensors** `:1336-1339` — message still says ">24 MB" although thresholds are 32 MiB/4 MiB, a stale string), `runAblation:1373` (`applyHeadAblation`).
- **Gradients:** `attachDemoGradients:1406`, `attachLocalGradientFile:1414`, `getGradientFloats:1436`, `editGradientTensor:1452`, `commitOfflineGradientStep:1463` (`applyOfflineGradientStep`: weights −= lr·grad into float overlays).
- **Compare/merge:** `loadDemoCompareModel:1494`, `loadLocalCompareFile:1501` (same >16 MiB streaming branch), `getCompareFloats:1529`, `applyModelMerge:1543` (`mergeTensorArrays` per named tensor → float overlays, journal `merge`).
- **Metadata:** `updateMetadataEntry:1578`, `deleteMetadataEntry:1610` (journal `meta_kv`, before/after metadata snapshots).
- **MoE ops:** `readMoeExpertBytes:1631`, `editMoeExpert:1648` (read-through overlays → `transformExpertBinarySlice` per projection → `computeExpertBinaryDiff` → set slices/status/diff maps → journal `moe_edit`), `copyMoeExpertBinary:1744`/`copyMoeLayerBinary:1765` (SHA-fingerprinted clipboard), `pasteMoeClipboard:1785` (compat eval → `adaptOrSpliceExpertBytes` → expert-slice or layer overrides, journal `moe_paste`), `getOrLoadDonorModel:2116`, `loadCrossArchDonorSummary:2131`, `mixCrossArchExpert:2139` (`transplantCrossArchExpert`, status `cross_arch_mixed`, provenance appended), evaluators `evaluateMoeLayerKL:2280`, `checkMoeStructuralCompatibility:2316`, `evaluateMoeCrossLayerKLTrend:2327`, `generateMoeSwapConfidence:2362`, health `inspectMoeExpertDeepHealth:2384`, `scanMoeLayerDeepHealth:2400`, alignment `buildMoeLayerAlignmentMap:2430`, `evaluateMoeAlignedLayerExperts:2439`, profile `compareMoeExpertProfiles:2460`, `findBestProfileDonorSlot:2497`, strategy `executeMoeExpertStrategy:2530` (compiled plan → per-op transplant/splice, single journal entry per plan op), `validateMoePatches:2697`, `exportMoeWmap:2710` (`recordMoEWmap`), `revertMoeExpert:2742`, `clearMoeClipboard:2777`.
- **MoEX:** `extractMoeExpertsToMoex:2783` (`extractExpertsToMoex` → result+archive, vault append), `importLocalMoexFile:2820` (`parseMoex` File→bytes→archive, vault append), `openMoexArchiveInStudio:2850` (`moexArchiveToUnifiedModel` + activate `preserveMoexVault`), `injectMoexExpertIntoActiveModel:2863` (`checkMoexInjectionCompatibility` gate → splice raw slices into `expertSliceOverlays`/`layerBinaryOverrides` → diff+provenance → journal).
- **Undo/redo/revert:** `undo:3067`, `redo:3168`, `revertTensor:3254` (restores base floats/raw/dtype, drops overlays for the tensor; MoE maps restored from journal snapshots when present).
- **Export builders:** `buildVerifiedExport:3447` (below), `generateWmapSnapshot:3835` (`recordWmap`), `exportPatchedGradients:3843` (grad model → F32 SafeTensors-shaped bytes, in-memory only).
- **Return object (`:3880-3975`):** ~90 fields — every state field above plus all callbacks; `WeightLabStore = ReturnType<typeof useWeightLabStore>` (`:3978`) is the prop type for `LeftExplorer`/`MoEWorkspace`.

### 4.7 `buildVerifiedExport` guards & the two paths (`:3447-3833`)
- **Universal guards:** no model → throw; `model.format==='wmap'` → throw (zero runnable weights); output name `<base>.patched.<fmt>`.
- **Streaming path (disk-backed only, `:3461-3698`):**
  - `.npy` target: single selected tensor; **throws if windowed or >32 MiB** (`:3464`) instead of truncating; otherwise streams via `createTensorIO` when float cache is empty (UB-023), encodes F32, verifies in-memory.
  - Cross-format (target ≠ native) or non-GGUF/SafeTensors target → **throws** (`:3506-3510`): multi-GB models export native-format only.
  - Per-tensor segment building (`buildMergedStreamingTensorSegments:3539`): modified non-windowed tensors with raw overlays export overlay bytes directly; otherwise base = layer override ?? `rawBytes` ?? source slice; patches = expert slices (priority 20) + windowed raw overlay (priority 10) merged by `buildPriorityTensorSegments` (UB-025).
  - GGUF: `buildGGUFHeaderBytes` header + zero-pad gaps (`kind:'zeros'`) + segments; zero-copy `Blob` fast path via `serializeGGUFStreamingParts` **only if** every tensor supports `sliceBlob` and no expert/layer/windowed overlays exist (`:3627-3635`) — else `createCompositeByteSource` download stream. SafeTensors mirrors this (`:3636-3675`, header JSON built inline).
  - Verification: `verifyStreamingExportIntegrity:3681` over the *source* (range hashing, no materialization); returns `{blob?, streamSource, isStreamingExport:true}`.
- **In-memory path (compact models, `:3700-3817`):** per-tensor `SerializableTensor[]`: MoE-composite tensors materialized via `buildCompositeSegmentsWithExpertPatches`+`materializeSegments:3701` (native format keeps dtype+patched raw; cross-format decodes and re-encodes, SafeTensors blocked dtypes fall back to F16 `:3740-3751`); unmodified native → original `rawBytes`; raw-overlay native → overlay bytes; else `encodeFloat32ToTensorBytes(getResolvedFloats)`. Serialize by target (`serializeGGUF/serializeSafetensors/serializeONNX/serializeNpy`), then `verifyExportIntegrity:3798`, return copied bytes + `Blob` + memory source, `isStreamingExport:false`.
- **Non-finite gate:** `hasAnyNonFinite` (memo over resolved floats of modified tensors) + `allowNonFinite` flag thread into both verifiers; modal toggle is the only override.

---

## 5. `server.ts` (110 lines) + `vite.config.ts` (44 lines)

### 5.1 `server.ts` — endpoints endpoint-by-endpoint
- Boot (`:11-16`): `dotenv/config`, `express`, `PORT||3000`, `IS_PROD=NODE_ENV==='production'`, `app.disable('x-powered-by')`; imports `fetchHfTensorSlice/getOrLoadHfRepoIndex/startOrPollHfRepoManifest` from `hfProxyCore.ts:5-9` (tsx type-stripping allows `.ts` import).
- `GET /api/health:19` → `{ok:true}` (no headers set).
- `GET /api/hf/model-status:28` — `?repo=&retry=1`; calls `startOrPollHfRepoManifest` (synchronous, <10 ms by design so proxies don't time out on 100 MB+ indexes); headers `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`; errors → `400 {status:'error',error}`.
- `GET /api/hf/model:46` — `?repo=`; `await getOrLoadHfRepoIndex(repo)` → manifest JSON; `Cache-Control: public, max-age=300`; error mapping: message matching `/Invalid|Missing/i` → 400 else 502 `{error}`.
- `GET /api/hf/tensor-slice:63` — `?repo&tensor&start&end`; `fetchHfTensorSlice` → `application/octet-stream` body with `X-Tensor-Dtype/Shape(JSON)/Bytes/Shard` headers, `Cache-Control: public, max-age=3600`; errors: `/Invalid|Missing|exceeds/i`→400, `/not found/i`→404, else 502. Slice cap enforced in core (16 MiB).
- Catch-all `app.use('/api',…):83` → `404 {error:'API endpoint not found'}` (prevents SPA fallthrough swallowing API typos).
- Prod (`IS_PROD:87-92`): `express.static(dist)` + `GET *` → `dist/index.html`. Dev (`:93-100`): dynamic `import('vite')`, `createServer({server:{middlewareMode:true}, appType:'spa'})`, `app.use(vite.middlewares)`. Listen `0.0.0.0:PORT:102` (LAN-exposed HF proxy — accepted deployment posture, not hardened).

### 5.2 `vite.config.ts` quirks
- Plugins: `react()`, `tailwindcss()` (Tailwind v4 Vite plugin), custom `copy-unbundled-src-assets:15-29` (`apply:'build'`, `closeBundle` copies `src/assets → dist/src/assets` recursively so root-relative `/src/assets/images/…` URLs from generated assets resolve in prod — "Do not remove").
- Alias `'@' → repo root:31-35` (not `src/` — `@/src/…` style paths).
- Server (`:36-42`): `hmr: DISABLE_HMR!=='true'`, `watch: DISABLE_HMR==='true' ? null : {}` — AI-Studio/agent-edit flicker guard; do not "fix" without replacing the mechanism.
- Known wart (`CONTEXT.md:55`): config uses `__dirname` (`:22-24,33`) — Vite 8 native-ESM loader warns; sanctioned fix is `import.meta.dirname` + `.mts` rename (pending, not done).

---

## 6. Data-flow traces

### (a) Load demo model → activate → prehydrate → render heatmap
1. Boot `useEffect:454` (or `switchDemo:485` later): `loadDemoModel('inkling_26b_nvfp4', {signal,onProgress})` (`demoModels.ts:990`) → virtual GGUF source (`createVirtualInkling26BNVFP4ByteSource:702`) → `parseGGUFStreaming` (`ggufCodec.ts:550`) records 435 disk-backed tensors (header + previews only).
2. `prehydratePreferredTensor:353` picks `blk.0.attn_q.weight` (`pickPreferredTensor:342`), reads its full bytes (≤32 MiB) or a 4 MiB block-aligned window via `source.readSlice`, seeds raw LRU + `windowedTensors`.
3. `activateModel:377` clears caches/overlays/journal, copies metadata, `verifyModelStructure` toast check, sets selection to preferred tensor (full `SliceRegion`).
4. Lazy hydration `useEffect:599` fills any newly selected disk-backed tensor on demand; preview prefetcher (`:653`) fills `previewBytes/previewRms` for 3D.
5. Render: `App` passes `activeFloats` (memo `:869`, overlay/cache/decode) to `HeatmapCanvas` (`HeatmapCanvas.tsx:18`) — `getDrawRect`/`render` draws cells, `coordsFromEvent` maps clicks → `onSelectCell` → store `selectedCell`; region drag → `onSelectRegion`. Windowed tensors show head-window coordinates only.

### (b) Open local GGUF → parse → select tensor → edit cell → journal → export
1. `LeftExplorer` file input → `loadLocalFiles:713`: `detectModelFormatFromFile` (`formatsCodec.ts:1223`, head-slice magic) → >16 MiB → `parseGGUFStreaming(createFileByteSource(file))` else `file.arrayBuffer()` → `parseGGUF:540`.
2. `activateModel(parsed,'custom')` (no prehydrate for local files — lazy effect hydrates selection).
3. Select: `selectTensor:941` sets name/cell/region; hydration effect reads raw slice into LRU; `getResolvedFloats:825` decodes (`decodeTensorBytesToFloat32` with explicit `elementCount` — see cap caveat §2.2) into base-float LRU.
4. Edit cell: `NumericGrid.onCommitCellEdit` / `RightInspector` → `editSingleCellFloat:1215` → `commitFloatEdit:1164`: clone resolved floats, patch cell (quantized dtypes go through `patchQuantBlockSingleCellFloat`), snapshot before/after, `pushJournal({editMode:'float_op',…})` (`types.ts:533`), bump `hydrationRevision`. Bit edits (`flipScalarBit:968`/`flipRawTensorBit:1144`) instead write `rawOverlays` (journal `binary_bit`/`binary_bytes` with raw snapshots). Patch-ledger gate (`registerPatches:260`) can abort byte-range edits on conflict.
5. Export: `ExportVerifyModal` → `buildVerifiedExport('gguf', allowNonFinite):3447` — disk-backed → streaming path (§4.7): overlay bytes/expert patches merged per tensor, header rebuilt, composite/Blob source verified by range hashing, download. Undo anytime via `undo:3067` (snapshot replay).

### (c) MoE expert edit → overlay → diff → `.moex` extract → inject
1. `MoEWorkspace`/`Scene3DMoE` select `(layer,expert)`; `extractMoEArchitecture` (`moeEngine.ts:315`, memoized in store) provides `MoELayerRecord`s.
2. Edit: `editMoeExpert:1648` per projection: `readExpertProjectionBytes:700` (overlay-aware) → `transformExpertBinarySlice:1094` (byte-domain; packed-FP4 float ops refused) → writes `expertSliceOverlays` keyed `tensorName#expertIndex` (`makeExpertSliceKey:234`), status `edited|ablated` in `modifiedExperts`, `computeExpertBinaryDiff:1838` (byte-diff %, SHA) into `expertBinaryDiffs`, journal `moe_edit` with slice/status/diff snapshots.
3. Extract: `MoEXExtractorPanel` → `extractMoeExpertsToMoex:2783` → `extractExpertsToMoex` (`moexCodec.ts:1420`): raw topology reads (through overlays), router rows, fingerprints, SHA-256s → `.moex` bytes + `ParsedMoEXArchive` + vault entry; download via panel.
4. Inject (same or other model): `importLocalMoexFile:2820` → `parseMoex:1937` (header+manifest validation vs EXPX allowlists) → pick expert → `injectMoexExpertIntoActiveModel:2863`: `checkMoexInjectionCompatibility:2092` (family/shape/dtype) → `adaptOrSpliceExpertBytes:1274` if re-encode needed → spliced into overlays, provenance appended to `moeTransfers`, diff recomputed, journal entry. Cross-arch variant: `mixCrossArchExpert:2139` → `transplantCrossArchExpert:2513` with per-projection alphas.

### (d) Live HF repo load → manifest → slice reads → 3D
1. `LeftExplorer`/`switchDemo` HF fixture → `loadHuggingFaceRepo:542` → `loadHuggingFaceLiveModel` (`hfLiveLoader.ts:498`): polls `GET /api/hf/model-status?repo=` (`server.ts:28`, non-blocking job) with abortable sleep + progress %, then `GET /api/hf/model` (`server.ts:46` → `getOrLoadHfRepoIndex`, `hfProxyCore.ts:509`: config + `index.json` + every shard header fetched server-side).
2. `buildUnifiedModelFromHfManifest:278` creates disk-backed `TensorRecord`s whose `source` is `createHfTensorByteSource:143`; each `readSlice` → `GET /api/hf/tensor-slice` (`server.ts:63` → `fetchHfTensorSlice:1534`, Range-clamped 16 MiB, dtype/shape returned in headers). Scale sidecars fetched via `readScaleSlice` override.
3. Store: `prehydratePreferredTensor` with Live-HF caps (256 KiB window), `activateModel` tag `'SafeTensors · Live HF'` in `formatVersion`; lazy hydration effect uses 512 KiB Live-HF window; preview prefetcher **skipped** for Live HF (`:656` — server supplies sampled metrics in manifest instead).
4. 3D: `Scene3DModel`/`Scene3DNeurons` consume `previewRms`/sampled floats for unhydrated tensors and exact floats only post-hydration (§2.24/2.25 caps) — no per-tensor HTTP fan-out at render time. Real router metrics (when sampled server-side) ride along as `model.realMoEMetrics` into `extractMoEArchitecture`/health (§2.13 honesty labels).

---

## 7. Discrepancies vs `CONTEXT.md` (observed while grounding this section)

1. **Component count:** `CONTEXT.md:45,101` says 25 files in `src/components/`; actual is **26** `.tsx` files (incl. `TopBar.tsx`). Core count 28 non-test files is correct.
2. **LRU sizes:** `CONTEXT.md:98` ("raw LRU ~256MB, base-float LRU ~512MB") vs code `MAX_RAW_LRU_BYTES = 192 MiB` / `MAX_FLOAT_LRU_BYTES = 256 MiB` (`useWeightLabStore.ts:166-167`).
3. **Decode-cap default:** `CONTEXT.md:123` says `decodeTensorBytesToFloat32` "defaults to 4,194,304 elements"; code default is `maxElements = elementCount` (`quantCodecs.ts:1541`) — the 4,194,304 constant (`:1535`) only caps callers that pass it explicitly. Any 3-arg caller decodes the full tensor subject to byte-length clamping.
4. **Store size:** `CONTEXT.md:43,97` "~3,900 lines" vs actual 3,978 lines.
5. **`TensorRecord.ggufNe`:** `CONTEXT.md:110` lists a `ggufNe` field; the record field is `physicalShape` (`types.ts:417`) — `ggufNe` exists only in helper names (`ggufNeToLogicalShape:140`).
6. **`UnifiedModel.source`:** `CONTEXT.md:109` lists top-level `source?: ByteSliceSource`; actual model has per-tensor `source` + `sourceFiles[]` (`types.ts:428,494`), no top-level `source`.
7. **Windowed promotion message:** store toast at `:1339` says "windowed >24 MB" while thresholds are 32 MiB full / 4 MiB window (`:163-165`) — stale user-facing string (code-internal discrepancy, echoed by older docs).
8. **Graphify/GitNexus trust caveats (not in `CONTEXT.md`):** Graphify `callers loadDemoModel` misses 75 test call sites (rg cross-check required); GitNexus impact for the store reports LOW/1-caller because components consume the returned object via props (invisible to call graph), and `gitnexus query` returns empty (FTS extension unavailable) — text search + source reading remain mandatory for blast-radius claims.

## 8. Annex — internal flows & gotchas per core file (line-level)

### 8.1 `types.ts` internal flows
- `inferTensorLayerAndRole:164` is a pure regex/heuristic ladder over tensor names (`blk.<i>.`, `ffn_gate_exps`, `attn_q`, router/bias patterns) returning `{layerIndex, role, group}`; every parser calls it per tensor so downstream engines never re-parse names.
- `getMatrixDims:155` treats the last two logical dims as `[rows, cols]` and everything before as outer dims; 1-D tensors yield `rows=1` semantics for editors that assume 2-D.
- `createFileByteSource:297` wraps `File.slice`; `readSlice` is the *only* file-read primitive in the app (plus `arrayBuffer()` for small files).
- Byte-source factories are thin adapters — the interface (`:289`) is the contract; `sliceBlob`/`readScaleSlice` optionality is load-bearing (§2.5, §2.12).

### 8.2 `quantCodecs.ts` internal flows
- `dequantizeBlock:415` switches on dtype once, then loops blocks; K-quant paths read scales/mins via `getScaleMinK4` offsets that differ per dtype (Q4_K vs Q6_K scale regions) — the class of bug in `GRAPH_REPORT.md:151`.
- `quantizeBlock:789` symmetric counterpart; certificate variant (`:1528`) additionally computes extrema/error so Phase-1 verification can compare claimed vs actual bytes.
- `decodeTensorBytesToFloat32:1548-1552` three-way clamp (requested, caller cap, bytes-implied) — callers wanting a preview window must pass arg 4 explicitly.
- `inspectTensorBlock:1985` returns `BlockField[]` consumed by `RightInspector` bit/block mode and by `patchQuantizedBlockField:2303` (field-level edits without full re-quantization).
- `patchQuantBlockSingleCellFloat:2403` dequantizes only the containing block, patches one element, re-quantizes that block — the reason single-cell edits on quantized tensors don't drift neighbors.

### 8.3 `ggufCodec.ts` internal flows
- Streaming parse (`:550`) reads header+metadata+infos, then stops — tensor payloads stay behind `source` slices; `dataSectionOffset` is exposed for export reuse.
- `buildInferredArchitectureGraph:206` infers nodes/edges purely from names/roles (no execution); used for GGUF, SafeTensors, NPY and HF manifests alike, so DAG lens fidelity = naming-convention fidelity.
- Metadata values round-trip through `GGUFValueType` table (`:22`); unknown/string-array handling is where metadata-ledger edits must stay type-faithful.
- Alignment: tensor offsets are aligned up in the data section; header builder (`:742`) is the single source of truth for both parse-time layout and export-time layout.

### 8.4 `formatsCodec.ts` internal flows
- Sharded SafeTensors (`:259/:1228`): validate shard paths first (`:42`), then union sources — a malicious `../` shard name is rejected before any read.
- ONNX tensor decode assigns graph payloads conservatively (audit: every tensor got a graph payload, `GRAPH_REPORT.md:107`); `rawSource` unknown-field preservation (`types.ts:496`) is what makes ONNX round-trip non-lossy.
- NPY descr parsing handles `<`/`>` endianness and Fortran order; store refuses >512 MiB ONNX/NPY at load (`useWeightLabStore.ts:746`) because these codecs are in-memory by design.
- `detectModelFormat:1197` prefers magic bytes over extension; `detectModelFormatFromFile:1223` reads only a head slice (no full-file read for routing).

### 8.5 `byteSource.ts` internal flows
- `CompositeByteSliceSource.readSlice` (`:54`) walks segments, slicing straddling reads across `bytes|slice|zeros` kinds; `streamByteSource:125` yields the same segmentation for downloads.
- `sliceCompositeSegments:141` is the primitive `buildPriorityTensorSegments` builds on — boundary-walk + winner-take-all per elementary interval (§2.5).
- Equal-priority patches resolve to the later patch (`order` tie-break `:237`) — patch *array order* is therefore semantic in the store's segment builders.

### 8.6 `tensorIO.ts` internal flows
- `TensorIO.readFloatsRange` resolves overlays first (priority segments), then reads ranged bytes, then decodes — probe/evaluator reads see edited bytes, not base bytes.
- `isPackedFp4Tensor:36` recognizes ModelOpt U8 NVFP4 by dtype+sibling-scale naming; `linkPackedFp4Record:62` binds `weight_scale` (F8_E4M3) + `weight_scale_2` (F32).
- `decodePackedFp4:161` applies E2M1 table × microscale × global scale; missing sidecar → `TensorDataUnavailableError:16` path in callers, never zeros.
- `getDtypeBlockGeometry:207` re-exports codec geometry for ranged-read math (block-aligned window sizes in the store).

### 8.7 `sha256.ts` internal flows
- Incremental `Sha256` buffers partial 64-byte blocks; `sha256ByteSourceRange:173` streams a source range in chunks so streaming verification (`weightMath.ts:920`) never holds a whole tensor.
- Sync-only by design: patch ledger and fingerprints hash on the edit path without `await` (store `registerPatches` is synchronous).

### 8.8 `weightMath.ts` internal flows
- `computeTensorStats:46` single pass (min/max/mean/rms/nonfinite) over resolved floats; `computeLodChannels:254` derives level-of-detail summaries for `.wmap` tiles and 3D previews (`meshExport` consumes it).
- `applyBulkOp:321` ops: scale/clamp/prune/noise/zero etc. over a `SliceRegion` or whole tensor; prune is exact-rank since Phase 0 (no approximate SVD shortcuts in the op path).
- Merges (`mergeTensorArrays:642`): lerp (alpha), slerp (spherical, on normalized pairs), task/task_arithmetic (delta scaling), ties (sign-consensus trim) — equal-shape requirement only, dtype handled by float-domain encode at journal commit.
- Verification split: `verifyExportIntegrity:743` hashes materialized bytes; `verifyStreamingExportIntegrity:920` hashes via source ranges sampled per tensor — reports state which path ran (`VerificationReport:624`).

### 8.9 `colormaps.ts` / `shape3D.ts` / `sha256.ts` (leaves, flows)
- Colormap sampling is stop-table lerp (`sampleColormap:60`); divergence midpoint handled in `valueToNormalized:66` (0.5 = range midpoint when diverging).
- `projectPointToShape:31` maps unit-cube coords to stack/sphere/helix/torus/cylinder/pyramid with bounds bookkeeping (`ShapeProjectionBounds:18`) reused for label anchors.
- Leaves have no failure modes beyond input validation — which is why they're safe import targets from both browser and (for `types`) server code.

### 8.10 `demoModels.ts` internal flows
- Builders serialize with production writers (`serializeGGUF`, `serializeSafetensors`, `serializeNpy`, hand-rolled ONNX protobuf `:298`) then re-parse — fixtures can't drift from codecs silently.
- Virtual sources (`:439` builder, `readSlice:551`) generate tensor bytes procedurally per read (seeded fills), so memory stays O(read size) even for 26B-param fixtures.
- `loadDemoModel:990` dispatches on fixture kind: real-bytes builders, virtual sources, or live-HF delegation (`hfRepoId` → `loadHuggingFaceLiveModel`); `onProgress` strings surface in the store loading banner.
- `loadDemoVariantB:1055` (instruct variant for diff/merge demos) and `loadDemoGradientModel:1059` (standalone grad NPY model for Gradients workspace) are synchronous small fixtures.

### 8.11 `hfLiveLoader.ts` internal flows
- Poll loop: `model-status` until `ready` (or error), honoring `AbortSignal` via `sleepAbortable:476`; progress messages formatted by `formatProgressMessage:462`.
- `createHfTensorByteSource:143` implements `readSlice` via `fetchLiveTensorRange:107` (base64 fallback `decodeBase64Bytes:90` for mock/offline fixtures) and `readScaleSlice` for sidecars when the manifest advertises them.
- `buildUnifiedModelFromHfManifest:278` maps manifest tensors → `TensorRecord`s with `sourceShardName`, attaches `realMoEMetrics` when the server sampled them, builds graph via `buildInferredArchitectureGraph`.
- Presets (`HF_LIVE_PRESETS:37`) are *hints* (repo id + expected layout) — manifest data always wins (§2.12).

### 8.12 `hfProxyCore.ts` internal flows
- `startOrPollHfRepoManifest:460` keeps an in-memory job map keyed by repo: first call kicks off `getOrLoadHfRepoIndex` async work, polls return progress; `retry=1` forces restart of a failed job.
- `getOrLoadHfRepoIndex:509` fetches `config.json`, `model.safetensors.index.json` (or single-file header), then every shard header (bounded concurrency), computing sampled router/RMS metrics per layer where slices are fetched.
- `fetchShardHeader:371` parses the 8-byte length + JSON header, validates entries (`dtype/shape/offsets`), caches by `(repo,shard)`.
- `fetchHfTensorSlice:1534` validates repo/tensor/range, resolves shard+offset, issues an upstream `Range` request to the pinned origin, returns bytes + dtype/shape/total/shard metadata for response headers.
- Test seam: `setHfProxyFetcherForTests:223` swaps the upstream fetcher so `hfProxyCore.test.ts` runs fully offline; caches cleared via `:229`.

### 8.13 `moeEngine.ts` internal flows
- Architecture extraction (`:315-635`): group by layer → classify layout (fused 3-D `[E,…]`, split exps tensors, GGUF packed) → resolve router tensor + bias → attach measured metrics if present → skip scale sidecars.
- `readExpertProjectionBytes:700` precedence: expert-slice overlay → layer-binary override segments → raw overlay → base source slice; returns `{tensor, rawBytes, sliceShape}`.
- `transformExpertBinarySlice:1094` decodes block-wise, applies op, re-encodes; float-domain ops on packed FP4 throw (UB-002 guard `:1160`).
- `buildCompositeSegmentsWithExpertPatches:1368` (in-memory export path) mirrors the streaming priority-merge at segment level; `buildMoE3DSceneData:1483` is pure data (no Three) — instancing/picking live in `Scene3DMoE`.
- Clipboard capture (`:846/:913`) fingerprints with SHA-256 over concatenated slice bytes (`fingerprintSha256` in payload) so paste provenance survives in `moeTransfers`.

### 8.14 `moeHealthEngine.ts` internal flows
- Router health (`:282`): normalize scores → entropy/Gini/N_eff/regime — *only* when a measured sidecar/metricKind is present, else `n-a` with nulls.
- Spectral path (`:528/:584`): build per-expert Gram/covariance sample, symmetric-Jacobi eigenvalues descending, zone classification; α (spectral decay) is labeled heuristic in reports.
- Deep health (`:1048/:1451`): per-projection distribution stats (`ProjectionDistStats:840`), super-weight/quant-risk (`:945`), layer scan aggregates rows with progress callbacks wired to the panel's busy bar.
- `decodePackedFp4E2M1Bytes:714` local FP4 decoder (duplicates `tensorIO` logic for server-style sampled reads) — keep scale handling in sync with §2.6.

### 8.15 `expertEvaluator.ts` internal flows
- `evaluateLayerExpertsKL:598` builds deterministic probes (`buildDeterministicProbeInputs`), forwards through gate/up/SwiGLU per expert, histograms activations, KL/JS per expert vs baseline.
- Fitted-stride read (`:330-336`, §2.16) sits in the submatrix probe loader (`decodeRowSpan`/`decodeProbeRowSlice` helpers) — sampling is linspace-strided over rows/cols since Phase 0.
- Structural compatibility (`:1055/:1223/:1441`): extract per-layer structural summary (dims, heads, FFN sizes), pair-compare, verdict ladder (`optimal…degrading`) with component guides.
- Swap confidence (`:2086`): combines KL trend + structural report + latent probe metrics into per-layer entries; thresholds are heuristic and labeled as such in the panel.

### 8.16 `expertProfile.ts` internal flows
- `computeComparativeExpertProfile:568`: load active+donor matrices (overlay-aware, §2.17), run 48-probe stimulus bank through both, per-channel activations, latent-gap detection, threshold curves, verdict.
- Fitted stride `:253-260` + `rowSpanStart` closures (`:322/:345`) — twin of §8.15; fix layouts in both files together.
- `findBestMatchingDonorSlot:911` brute-forces donor slots by profile cosine (bounded candidate set from alignment map) — cost grows with donor expert count; panel drives it as a background async op.

### 8.17 `expertStrategy.ts` internal flows
- `compileExpertStrategyPlan:154` resolves each `ExpertStrategyRule` (donor model/layer mapping × slot mapping × per-projection ratios × alignment method) into `ResolvedStrategyOperation`s, validating tensor resolution up front.
- `buildLayerAlignmentMap:571`: depth-proportional layer pairing, attention-head topology match, FFN block comparison → `AlignedExpertCandidate[]` with suitability grades.
- `evaluateAlignedLayerExperts:784` scores candidates (shape/dtype/KL-lite) for the alignment panel; execution itself is store-side (`executeMoeExpertStrategy:2530`).

### 8.18 `layoutFingerprint.ts` internal flows
- Logical fingerprint (`:169`): shape/order/transpose/dtype/block geometry only (layout truth, no bytes); physical (`:226`) adds scale-layout + byte-length derivation.
- `canonicalStringify:235` stable-JSON (sorted keys) so digests are reproducible across producer/validator; `verifyPhysicalFingerprint:282` recomputes and compares.
- `describeScaleLayout:89` is the dtype→scale-layout table `.moex` manifests embed — NVFP4/MXFP4/K-quant layouts must be added here first.

### 8.19 `patchAlgebra.ts` internal flows
- Merge (`:154`): sort incoming deterministically, check each against base *and* earlier accepted incoming (intra-batch conflicts caught), partition into merged/conflicts/idempotent.
- `makePatchRecord:111` copies `afterBytes` (history immutability) and hashes synchronously via `sha256BytesHex`.
- Semantic/order analyses (`:186/:212`) are not wired into the store gate today (§4.5) — available for Phase-2 tooling without changing the ledger format.

### 8.20 `moex.ts` vs `moexCodec.ts` internal flows (duplicate serializers)
- `moex.ts:554` `serializeToMoex` writes `[64B header][manifest JSON][aligned payloads]` with payload SHA in header bytes 32..63; `deserializeMoex:953` validates header, parses manifest, verifies checksums (`verifyMoexChecksums:1099`).
- `moexCodec.ts:1420` extraction is *model-aware* (reads through `moeEngine` overlays, detects family/layout, embeds fingerprints + EXPX schema validation) — the production differences that matter; binary *container* format is shared/tested for interop (`moex.test.ts`).
- `parseMoex:1937` (codec) vs `deserializeMoex:953` (moex.ts): store/panels use the codec pair; tests cross-check both.

### 8.21 `structureVerifier.ts` internal flows
- `verifyModelStructure:186` runs 8 independent checks, each appending `StructureCheck{severity,…}`; never throws (store wraps defensively anyway, `:436-438`).
- Consumes `extractMoEArchitecture` output when MoE tensors exist; dense models get dtype/sidecar checks only.
- `summarizeStructureFailures:628` flattens error-severity checks to strings for toast/banner display.

### 8.22 `binary3DLayout.ts` internal flows
- `buildBinary3DSceneData:308`: per-tensor volume boxes → shape projection → glyph/point data under caps (`MAX_EXACT_3D_WEIGHTS` 1M, page 262,144); beyond caps, pages/samples with explicit LOD scope (`BinaryLodScope`).
- `factorizeWeightsTo3DGrid:241` chooses grid dims near-cubic for a weight count; glyph char per value depends on `BinaryGlyphMode` (bits/hex/float stringification).
- Color modes (`role|magnitude|dtype`) computed here as per-instance colors — `Scene3DModel` only uploads buffers.

### 8.23 `neuron3DLayout.ts` internal flows
- `buildNeuron3DSceneData:474`: bank classification by role (embedding/residual/attention/ffn/hidden/output), neuron nodes from hydrated floats, synapse edges capped/paged (`MAX_ALL_EXACT_SYNAPSES` 350K).
- `computeConnectedPath:1602` traces strongest-path between banks for the path-trace UI; `getNeuronMeta:182` is the picking lookup (`Scene3DNeurons` raycast → neuronId → meta → `onSelectCell`).
- Unhydrated tensors contribute structure (banks/decks) without fabricated synapse weights (§2.25).

### 8.24 `tensorEditor3DLayout.ts` internal flows
- `describeTensorByte:82` maps byte→block-field ownership (scale/min/data/nibble) using `getDtypeSpecForName` geometry — Q6_K scale-region correctness lives here (§2.2 gotcha).
- `buildTensorEditor3DData:286` emits glyph positions + pick hitboxes + slice frames; `computeByteBlastRadiusCoords:263` expands a bit flip to affected element coords for preview/commit.

### 8.25 `meshExport.ts` internal flows
- Terrain geometry (`:7`) builds heightfield from per-tensor LOD channels; full-model group (`:50/:94`) lays tensor terrains into one `THREE.Group`.
- GLB via `GLTFExporter` (`:160`); PLY writers are hand-rolled binary/text (`:179/:224`) — vertex colors carry colormap values.
- Async builder (`:94`) streams disk-backed tensors slice-by-slice; sync builder assumes hydrated floats (use only for compact models).

### 8.26 `wmapCodec.ts` internal flows
- `recordWmap:111` snapshots per-tensor LOD tiles+stats at chosen resolution (32/64/128) via `computeLodChannels`; gradient inclusion adds grad tiles when a grad model is attached.
- `parseWmap:225` rebuilds a `UnifiedModel` of preview data (`previewBytes`, `wmapTile/wmapStats` on records) — explicitly non-runnable (store export guard §4.7).
- `recordMoEWmap:576` bundles MoE patches with per-slice SHA-256 + manifest; `validateMoECrossModelPatches:401` re-hashes and shape-checks before paste; `resolveBaseTensorFloats:799` is the shared base-float resolver for recording.

## 9. Annex — per-component interaction & 3D specifics (expanded)

### 9.1 Shell components
- `TopBar:20` — keyboard-accessible tab buttons; `editCount` badge = `journal.length` from store via `App`.
- `LeftExplorer:65` — three acquisition cards (Demo dropdown from `DEMO_FIXTURES`, HF repo input, file inputs); tensor tree virtualizes by layer groups; ByteMap renders `model.byteMapSegments` proportionally; dtype filter + search are local state (reset caveats §3.2).
- `App.tsx` (shell, 618 lines, not in `src/components/`): `LENSES:35` maps `StudioLens`→icon/label; destructures store once (`:46-…`) and wires every lens/workspace; `tensorEditorOpen` state swaps `Scene3DModel`↔`Scene3DTensorEditor`; auto-selects heightmap on drill-down actions (`:385,:532`).

### 9.2 Studio lens components
- `HeatmapCanvas:18` — device-pixel-ratio-aware canvas sizing in `render`; selection rectangle drawn from `selectedRegion`; blast-radius coords overlaid; zoom buttons adjust a local scale state (not store).
- `NumericGrid:21` — `outerIndex` slices ≥3-D tensors; commit on blur/Enter; invalid input rejected locally before calling `onCommitCellEdit`.
- `DistributionView:12` — pure derivation from `TensorStats` (no recompute); percentile click → `onJumpToCell` uses stats' stored index mapping.
- `ArchitectureGraph:21` — `useMemo` layout from graph nodes; pan/zoom via pointer events on the SVG viewport; modified badge from `modifiedTensorNames`.

### 9.3 Three.js scenes — shared pattern (all five)
- Mount-once `useEffect([])`: create renderer/camera/controls, store imperative API in a ref, return cleanup that sets `disposed=true`, cancels RAF, disposes controls/textures/geometries/materials/renderer, removes canvas.
- Rebuild-on-change: separate `useEffect` on data props (`editRevision`, ids) that disposes *scene content* (not the renderer) and rebuilds meshes/buffers into the API ref.
- Render-on-demand: mutations set `needsRender`/call `requestRender()`; RAF loop draws only when flagged (except Neurons pulse animation, which loops while enabled).
- Picking: pointerdown raycast throttled to pick proxies/instanced meshes; click (not drag) commits selection so orbit drags don't fire edits; cursor styles signal pickable surfaces.
- Software-WebGL fallback: `detectSoftwareWebGL` (Model `:34`, MoE `:40`, Neurons `:98`, TensorEditor `:42`) shows a banner/2D fallback instead of a black canvas.

### 9.4 MoE components
- `MoEWorkspace:152` — `busyLabel` state wraps async store ops (`runAsyncAction`); tab state (`MoEPanelTab`) decides which panel mounts (unmount = local state loss by design).
- `MoEHealthPanel:91` — deep-scan progress from store callback `(completed,total)`; audit JSON download builds a Blob from `buildHealthAuditJsonReport`.
- `MoEExpertEvaluatorPanel:287` — baseline select includes `self_base`; KL runs are cancellable only by starting another (no AbortSignal threading into engines — known UX limit).
- `MoEStrategyPanel:79` — rule list state local; compile errors surface from `compileExpertStrategyPlan` validation before execute.
- `ComparativeExpertProfileView:159` / `LayerAlignmentMapView:64` — recompute triggers keyed by `editRevision`+donor id in `useEffect`; stale-result guards via request ids in local refs.
- `MoEXExtractorPanel:85` — vault entries from store (`moexSessionVault`); extract options state mirrors `MoEXExtractionOptions` (`moexCodec.ts:597`); injection requires a compatible verdict per expert record.

### 9.5 Workspace components
- `GradientsWorkspace:34` — grad heatmap canvas reuses colormap sampling; offline-step commit confirms lr then calls store (journal `gradient_step`).
- `AblationWorkspace:20` — head-index parsing local; retention slider 0..1; result preview uses `getResolvedFloats` pre-op (no live preview mutation).
- `DiffMergeWorkspace:18` — diff canvas capped rows (audit BUG-020 unbounded canvas) with tensor search; merge applies per-tensor checked list.
- `MetadataLedgerWorkspace:19` — `handleAddKey/handleSaveEdit/validateAndCoerce` local; undo/redo buttons disabled by stack emptiness from props.
- `ProjectDocsViewer:155` — `useMemo` block parse of the `?raw` module strings; no fetch at runtime.
- `ExportVerifyModal:137` — `handleDownloadArtifact` prefers `showSaveFilePicker` (streaming save, BUG-023 fix) with Blob fallback; mesh tab builds GLB/PLY from `buildFullModel3DGroupAsync` in a Web-Worker-less main-thread pass (large models = visible busy state).

## 10. Annex — store internal flows (expanded traces)

### 10.1 Hydration decision table (used in three places — keep in sync)
- Full read iff `byteLength ≤ 32 MiB` **and** `elementCount ≤ 32M` (local) — §4.6 `prehydratePreferredTensor:362-364`.
- Live HF: full iff `byteLength ≤ 256 KiB` (prehydrate) / `512 KiB` (lazy effect) or element cap exceeded → windowed. The 256K vs 512K divergence (`:361` vs `:612`) is intentional-but-undocumented; unify consciously if touched.
- Window length = `floor(windowBytes/blockBytes)*blockBytes` (never split a quant block).
- `windowedTensors` membership blocks: precision promotion (§4.6), single-`.npy` export (§4.7), and full-decode cell edits (head-only patching via `targetDecodeCount:1183`).

### 10.2 Edit funnel (all float edits converge)
- `commitFloatEdit:1164` is the single funnel for cell/bulk/ablation/merge results: resolve dtype → encode (`encodeFloat32ToTensorBytes` or block-patch fast path) → write `rawOverlays` (quantized) or `floatOverlays` (float-native) → snapshot journal with delta stats (`computePairwiseDiff`) → `hydrationRevision++`.
- Raw-domain edits (`flipRawTensorBit:1144`, `patchRawTensorByte:1062`, `editBlockField:1016`) write `rawOverlays` directly and invalidate the float cache entry for that tensor.
- Journal snapshots capture *both* domains so undo restores whichever the edit kind used (§4.4).

### 10.3 MoE paste/execute ordering
- Paste paths evaluate compatibility *before* mutating overlays (`evaluateClipboardCompatibility`, `adaptOrSpliceExpertBytes` shape checks) and only then commit slices + status + provenance + journal in one batch.
- Strategy execution (`:2530`) compiles the whole plan first (all-or-nothing validation), then applies ops sequentially, journaling per op so partial execution remains undoable per op.
- Cross-arch mix (`:2139`) appends `MoETransferProvenance` (donor file, layer/slot, alpha, alignment method, SHA) — provenance is the audit trail `.wmap` v2 bundles reuse.

### 10.4 Export download handoff
- `ExportArtifactResult.streamSource` is always present (Blob source when zero-copy was possible, composite otherwise, memory source for in-memory path) — `ExportVerifyModal` streams from it via `streamByteSource` when `showSaveFilePicker` accepts a writable stream, else materializes a Blob.
- `isStreamingExport` distinguishes "never held the file in RAM" (disk-backed native) from in-memory bytes — UI copy must not claim zero-RAM for the latter.

## 11. Invariants this architecture depends on (do not break)
- Single composition root: only `App.tsx` calls `useWeightLabStore()`; core stays React-free, components stay hook-free.
- Copy-on-write everywhere: base bytes/floats are never mutated; edits land in `floatOverlays`/`rawOverlays`/`expertSliceOverlays`/`layerBinaryOverrides` + journal snapshots.
- Disk-backed means *source slices*, not bytes: any new read path must go through `TensorRecord.source`/`TensorIO` and respect `windowedTensors` (never decode a windowed tensor as if complete).
- Packed FP4 (U8) is unreadable without its scale sidecars (`tensorIO.ts` link or `TensorDataUnavailableError`) — no raw-nibble fallbacks.
- Every mutation journals before/after snapshots (`JournalEntry`) and, for byte ranges, passes the Phase-1 patch ledger (`registerPatches`).
- Streaming export never materializes multi-GB models; cross-format export on disk-backed models throws by design.
- Honesty labels travel with data: `EvidenceLabel`, `realMoEMetrics.metricKind`, preview-vs-exact 3D geometry — synthetic/sampled values must say so in the report/UI.
