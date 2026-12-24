> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../README.md), [integrated browser guide](../../BROWSER-WORKBENCH.md), [actual integration QA](../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../ARCHIVE-PROVENANCE.md#uploaded-source).

# WeightLab — Complete Context File

> **Read this first.** This single file contains everything a new AI model/session needs to
> continue work on WeightLab without re-deriving it. If you change models mid-project, the
> new model reads this + `AGENTS.md` and is fully briefed.
> **Update this file after every phase** (append outcomes, fix counts/paths). Created at end of Phase 1.

---

## 1. What this project is

**WeightLab** — a local-first, browser-based neural-network weight & Mixture-of-Experts (MoE)
inspector, surgical binary editor, and lossless `.moex` expert extractor. It streams
multi-GB checkpoints (GGUF / SafeTensors / ONNX / NumPy / `.wmap` / `.moex`) with
zero-RAM byte-range reads, visualizes them in 2D/3D, edits weights bit-level and
quantization-block-level via copy-on-write overlays, and exports SHA-256-verified files.

Philosophy (non-negotiable):
1. **Zero-RAM hydration** — parse headers only; wrap payloads in `ByteSliceSource`; read exact byte ranges on demand.
2. **Non-destructive copy-on-write** — base bytes immutable; every edit is an overlay + journal entry; undo/redo/revert always possible.
3. **Native quantization fidelity** — never silently flatten quantized blocks; re-encode into the native block format; enforce C-reader invariants (power-of-two GGUF alignment etc.).
4. **No fake metrics** — a long audit history (see §11) removed fabricated/pseudo metrics. Everything must be exact, labeled approximate, synthetic, or calibration-required (evidence labels, §13.5). **Never reintroduce silent fallbacks, PRNG "health", zero-filled tails, or stretched fake priors.**
5. **No GPU required anywhere** — all MoE math is CPU/WASM TypeScript. (GPU is used only by WebGL for 3D *display*.)

## 2. Run / verify commands

```bash
npm install            # or: bun install (bun.lock present; node_modules already installed)
npm run dev            # tsx server.ts -> Express API + Vite SPA on port 3000
npm run lint           # tsc --noEmit (NOTE: bare `npx tsc` resolves a stub package in this env due to bun-style .bin; use npm run lint or node node_modules/typescript/bin/tsc --noEmit)
npx tsx --test src/core/*.test.ts     # full offline test suite (149 tests at Phase 1 end)
npm run build          # vite build -> dist/ (single ~1.9MB JS chunk, gzip ~535kB)
node node_modules/typescript/bin/tsc --noEmit --strict   # strict check (passes; repo tsconfig does NOT enable strict — see §18)
```

Prereqs: Node 22+ recommended (README says 20+, but `npm start` = `node server.ts` needs modern type-stripping). Optional `HF_TOKEN` in `.env` for authenticated Hugging Face streaming (`.env.example`).

Verified state at Phase 1 end: **149/149 tests pass, tsc clean, `--strict` clean, build passes.** Core coverage measured earlier: 88.2% lines / 73.9% branches (`src/core`, via `npx tsx --experimental-test-coverage --test src/core/*.test.ts`).

## 3. Architecture (4 tiers)

- **Tier 1 — Shell**: `index.html` → `src/main.tsx` → `src/App.tsx`; `src/index.css` (Tailwind 4, obsidian/cyan tokens, JetBrains Mono/IBM Plex/Plus Jakarta).
- **Tier 2 — State**: one giant hook `src/state/useWeightLabStore.ts` (~3,978 lines) — see §9.
- **Tier 3 — Pure core engines** (`src/core/`, no React): codecs, quantization, MoE science, 3D layouts, HF proxy/loader, tensor IO. **All correctness work lives here.**
- **Tier 4 — UI**: `src/components/` (26 files): workspaces + Three.js scenes + panels.

Server: `server.ts` (Express, port `PORT||3000`, binds `0.0.0.0` — launching note: LAN-exposed HF proxy; hardening is *not* current priority per user). Vite middleware in dev, static `dist/` in prod.

## 4. File map (every production file, what it does)

### Root
| File | Purpose |
|---|---|
| `server.ts` | Express + Vite; HF proxy endpoints (see §8) |
| `vite.config.ts` | React+Tailwind plugins, `@` alias -> repo root, `DISABLE_HMR` handling. ⚠ uses `__dirname` (Vite 8 native-loader warning; fix = `import.meta.dirname` + rename `.mts`) |
| `package.json` | scripts: `dev=tsx server.ts`, `start=node server.ts`, `build=vite build`, `lint=tsc --noEmit`. **No `test` script** (use tsx directly). Deps: react 19, three, express, lucide-react, motion (unused!), @google/genai (unused!), tailwind 4, vite 8 |
| `schemas/moex.schema.json` | Draft 2020-12 JSON Schema for `.moex` manifest (EXPX profile) |
| `AGENTS.md` | Auto-appended Graphify + GitNexus rule sections (read it; §15) |
| `CONTEXT.md` | **This file** |
| `BUGS.md` / `UNSOLVED_BUGS.md` | Bug ledgers BUG-001…023, UB-001…034, US-001…011 — all marked Fixed; `w1.txt`–`w4.txt` are the original forensic audits behind them |
| `Development.md` / `Progress.md` | Architecture/history encyclopedias (claims corrected in Phase 0 — trust code over these for algorithm details) |
| `MoE_Arch_Standardization.md` | GGUF/SafeTensors MoE layout standard + `.expx`→`.moex` spec |
| `public/assets/aistudio/weightlab_master_plan_6569df18.md` | Original master plan (historical; FastAPI/libggml design was NOT implemented — TS implementation superseded it) |

### `src/core/` (the engine room)
| File | Key contents |
|---|---|
| `types.ts` | `UnifiedModel`, `TensorRecord`, `MetadataEntry`, journal types, `GGMLType` (38 GGML + 6 non-GGML scalar = 44 formats), `GGUFValueType`, `getGGMLTypeSpec`, `ggufNeToLogicalShape`/`logicalShapeToGgufNe`, `inferTensorLayerAndRole`, `EvidenceLabel` + `EvidenceTagged` + `evidenceLabelDescription()` (Phase 1) |
| `quantCodecs.ts` | Float conversions (F64/F32/F16/BF16/F8_E4M3/F8_E5M2), `dequantizeBlock`/`quantizeBlock` (all legacy + K-quants + MXFP4 + NVFP4; NVFP4/MXFP4 use **MSE scale search** since Phase 0), `decodeTensorBytesToFloat32` (⚠ default cap `MAX_SAFE_DECODED_FLOATS = 4_194_304` — callers must pass explicit counts for full tensors; see `decodeTensorPreviewFloats` pattern), `encodeFloat32ToTensorBytes`, `encodeFloat32ToTensorBytesWithCertificates` + `BlockQuantCertificate` (Phase 1), `inspectTensorBlock`/`patchQuantizedBlockField` (full field micro-editing incl. Q5_0/Q5_1/Q8_1/Q2_K/Q3_K/Q5_K/Q6_K/Q8_K), IEEE-754 bit breakdown/toggle |
| `ggufCodec.ts` | GGUF v2/v3 parse (in-memory + streaming), `buildGGUFHeaderBytes`, `serializeGGUF[StreamingParts]`, inferred arch graph. Big-endian GGUF is flagged read-only (UB-006) |
| `formatsCodec.ts` | SafeTensors (single/sharded/streaming), ONNX protobuf (raw wire decode), NumPy (v1–3, Fortran transpose, all dtypes incl. big-endian/unsigned), `detectModelFormat` |
| `byteSource.ts` | `File/Memory/CompositeByteSliceSource`, `streamByteSource`, `sliceCompositeSegments`, `buildPriorityTensorSegments` (priority patch merging, UB-025) |
| `tensorIO.ts` | `TensorIO` class (`readFloatsRange`, `readRowSlice`, `readPackedFp4Range`), packed-FP4 sidecar linking (`linkPackedFp4Record`: ModelOpt U8 weights + F8_E4M3 `weight_scale` + F32 `weight_scale_2`; NVFP4-in-UE4M3-block = 16 weights/scale), `TensorDataUnavailableError` (throw, never zero-fill) |
| `sha256.ts` | Pure-TS streaming SHA-256 (`Sha256`, `sha256BytesHex`, `sha256ByteSourceRange`) |
| `weightMath.ts` | `computeTensorStats`, `computeLodChannels`, `applyBulkOp` (exact-rank prune since Phase 0), `applyHeadAblation`, offline gradient step, `computePairwiseDiff`, merges (lerp/slerp/ties), `mulberry32` (ONLY for explicitly-seeded ops/demo synthesis — never for analysis metrics), export integrity verifiers |
| `colormaps.ts` | coolwarm/viridis/cyan_amber, `formatNumber` (0 respects digits since UB-034), `formatBytes/Params` |
| `wmapCodec.ts` | `.wmap` v1 (LOD tiles+stats, zero runnable weights) and v2 (MoE patch bundles, SHA-256 per slice), `validateMoECrossModelPatches` |
| `demoModels.ts` | 10 offline fixtures (`DEMO_FIXTURES`) + virtual multi-GB GGUF byte synthesizers (Inkling-2-Mini 26B/2B NVFP4+Q4_K_M, Qwen4-35B-A3B MoE + Coder variant, MicroLlama-4L, VisionPatch-Tiny, NanoClassifier-MLP ONNX, gradient NPY, WMAp pattern). Synthetic fixtures are **labeled** `(Offline Fixture)` / `metricsSource:'synthetic_demo'`, `isMeasured:false` — keep it that way |
| `shape3D.ts` | `projectPointToShape`: stack/sphere/helix/torus/cylinder/pyramid manifolds |
| `binary3DLayout.ts` | Exact 3D binary/text model layout (bits/hex/float glyphs, paging: `MAX_EXACT_3D_WEIGHTS=1_000_000`, `EXACT_PAGE_SIZE=262_144`) |
| `neuron3DLayout.ts` | Neuron/synapse 3D scene data (exact synapses only when hydrated — no fabricated weights, US-010) |
| `tensorEditor3DLayout.ts` | 3D voxel tensor editor layout, byte descriptors, blast-radius coords |
| `meshExport.ts` | Terrain/full-model geometry, GLB (`exportSceneToGLB`) + PLY export; `buildFullModel3DGroupAsync` for disk-backed models |
| `moeEngine.ts` | **The MoE core** (~2,800 lines): `extractMoEArchitecture`, `getExpertSliceByteRange`, `readExpertProjectionBytes`, clipboard capture/paste compat, `transformExpertBinarySlice` (scale/clamp/prune/noise/ablate/patch_byte; refuses float transforms on packed U8 FP4), `adaptOrSpliceExpertBytes` (exact splice or crop/zero-pad adapt **since Phase 0 — never tile**), `buildCompositeSegmentsWithExpertPatches` (incl. **transposed-router scatter**, Phase 0), `buildMoE3DSceneData`, `analyzeMoEExpertHealth` (static-prior heuristic — see §12 honesty rules), `computeExpertBinaryDiff`, `inspectCrossArchDonorModel` (dense virtual clusters), `transplantCrossArchExpert` (see §12) |
| `moeHealthEngine.ts` | Router health (entropy/Gini/N_eff **only** with measured routing sidecar — otherwise honest `null`/`n-a`), Gini, symmetric-Jacobi eigensolver, spectral metrics (α heuristic — see Phase 2 plans), `computeDistStats` (real excess kurtosis), super-weight/quant-risk, `inspectExpertDeepHealth` + `scanLayerExpertsDeepHealth` (real decoded-weight audits; HOPE twin cosine aligned **Phase 0+1**), research-paper citations list |
| `expertEvaluator.ts` | KL/JS divergence (`computeKLAndJSDivergence` — correct math), SwiGLU probe forward, **linspace-strided submatrix sampling** (Phase 0), structural compatibility + swap-confidence reports. Probes are synthetic PRNG+sine — methodologyNote discloses + evidence label `synthetic` |
| `expertProfile.ts` | Comparative A/B expert profiling: 48 harmonic probes × 6 regimes, latent-gap detection, threshold/sparsity curves, 64-channel blind-spot map, `findBestMatchingDonorSlot`. **Linspace sampling since Phase 0** (was top-left corner). Probe norms are **RMS**, not L2 (labels fixed) |
| `expertStrategy.ts` | Strategy builder compiler (per-projection gate/up/down ratios), layer alignment map, aligned-expert scoring |
| `moex.ts` | ⚠ **Duplicate** canonical `.moex` serializer (~1,100 lines) used **only by tests** (interop-proven). Production uses `moexCodec.ts`. Deleting `moex.ts` + folding its interop tests is pending cleanup — do not extend it |
| `moexCodec.ts` | Production `.moex` codec: 8-family taxonomy (`MOE_FAMILY_TAXONOMY`), layout-standard detection (GGUF packed/fused, SafeTensors Mixtral/DeepSeek/Qwen/fused, dense virtual), `extractExpertsToMoex`, `parseMoex`, `validateMoexManifestAgainstExpxSchema`, `checkMoexInjectionCompatibility`, `moexArchiveToUnifiedModel`. **Phase 1: every tensor entry carries `fingerprint` + `layoutFingerprint`** |
| `layoutFingerprint.ts` | **Phase 1.** `computeLogicalFingerprint` / `computePhysicalFingerprint` / `layoutDigest` (validator-recomputable from manifest fields) / `fingerprintDigest` / `verifyPhysicalFingerprint` / `describeScaleLayout` |
| `patchAlgebra.ts` | **Phase 1.** `PatchRecord`, `makePatchRecord`, `patchesConflict`, `mergePatchSets`, `findSemanticConflicts`, `detectOrderHazards` |
| `structureVerifier.ts` | **Phase 1.** `verifyModelStructure(model, arch?)` — 8 checks (router dims, top-k, projection triples, packed/split, shared sidecars, router bias, scale sidecars, dtype rules); never throws; `summarizeStructureFailures()` |
| `hfProxyCore.ts` | Server-side HF engine: repo/file/tensor validators (SSRF-safe, origin pinned to `https://huggingface.co`), manifest fetch/cache/poll, shard header parsing, `MAX_HF_SLICE_BYTES=16MiB`, real router metrics from slices (`computeRealRouterMetricsFromSlice`: 1D bias→sigmoid prior, 2D row/col L2 ratios; degenerate equal-RMS → `null` since Phase 0). `HF_TOKEN` is read server-side only |
| `hfLiveLoader.ts` | `HF_LIVE_PRESETS` (DeepSeek/Kimi/GLM/Qwen/ERGO-style NVFP4 MoE repos), `loadHuggingFaceLiveModel`, split-expert byte sources with `readScaleSlice` for packed FP4 sidecars |

### `src/state/useWeightLabStore.ts` (~3,978 lines — the god hook)
Single source of truth. Key state: `model`, `compareModel`, `gradModel`, overlays (`floatOverlays`, `rawOverlays`, `expertSliceOverlays`, `layerBinaryOverrides`, `promotedDtypes`, `gradOverlays`), caches (raw LRU 192 MiB, base-float LRU 256 MiB (useWeightLabStore.ts:166-167)), `windowedTensors` (>32 MiB tensors hydrate only a head window, window=4 MiB; user toast still says ">24 MB" — many guards exist around this; respect them), journal + redo stack, `moeArchitecture`, `modifiedExperts`, `expertBinaryDiffs`, `moeTransfers`, **Phase 1:** `patchLedgerRef` + `registerPatches()` (conflict-abort in paste/inject; advisory only), structural check toast on `activateModel`.
Key flows: `activateModel` (clears grads/vault/overlays — UB-009/031), `switchDemo`, `loadHuggingFaceRepo`, `loadLocalFile(s)` (extension+magic routing to codecs, sharded SafeTensors, `.moex` via `parseMoex`), `commitFloatEdit`/`editSingleCellFloat`/`flipScalarBit`/`editBlockField`/`patchRawTensorByte` (all journaled), `runBulkTransform`, `promoteTensorPrecision`, `runAblation`, gradient attach/step, `pasteMoeClipboard`, `injectMoexExpertIntoActiveModel`, mixture/strategy/profile/evaluator/health async coordinators, `buildVerifiedExport` (in-memory + streaming paths; `.npy` blocked on windowed tensors).

### `src/components/` (26 files)
Shell: `TopBar` (6 workspace tabs), `LeftExplorer` (model picker, ByteMap, tensor tree), `RightInspector` (Bit/Block | Float/Bulk | Precision inspector), `ExportVerifyModal` (checkpoint/WMAp/mesh export + SHA verify; **Phase 1: structural banner + export blocked on structure errors**).
Studio lenses: `Scene3DModel`, `Scene3DNeurons`, `Scene3DHeightmap`, `Scene3DTensorEditor`, `HeatmapCanvas`, `DistributionView`, `NumericGrid`, `ArchitectureGraph`.
MoE: `MoEWorkspace` (3D arena + 7-tab sidebar: Edit/Mix/Strategy/Profile/Eval/Health/All), `Scene3DMoE`, `MoEHealthPanel` (**Phase 1: evidence chips on findings**), `MoEStrategyPanel`, `MoEExpertEvaluatorPanel`, `ComparativeExpertProfileView`, `LayerAlignmentMapView`, `KLLayerTrendChart`, `MoEXExtractorPanel`.
Workspaces: `GradientsWorkspace`, `AblationWorkspace`, `DiffMergeWorkspace`, `MetadataLedgerWorkspace` (+ `ProjectDocsViewer` rendering `Progress.md`/`Development.md` via `?raw` imports).

## 5. Core data model

- `UnifiedModel`: id, fileName, arch, format (`gguf|safetensors|onnx|npy|wmap|moex`), formatVersion, metadata[], tensors[], byteMapSegments[], graph nodes/edges, totals/layers, `realMoEMetrics?`, per-tensor `source` + `sourceFiles` (NO top-level UnifiedModel.source), endianness, `isDiskBacked`, `isReadOnly`.
- `TensorRecord`: name, dtype, logicalShape (row-major PyTorch order), physicalShape (on-disk dims when present, e.g. GGUF ne innermost-first ? there is NO ggufNe field on TensorRecord), layerIndex, role (inferred), byteOffset/byteLength (relative for GGUF), elementCount, optional `rawBytes` (hydrated), `source` (streaming), preview bytes/RMS, `wmapTile/wmapStats`.
- **GGUF dimension rule:** GGUF `ne[]` is innermost-first; logicalShape = reversed ne. Packed MoE `ffn_gate_exps` ne=[embd, ffn, experts] → logical [experts, ffn, embd]; expert *e* is a contiguous plane.
- `ByteSliceSource`: `{name, size, readSlice(start,end), sliceBlob?, readScaleSlice?}`. Implementations: File (browser `File.slice`), Memory, Composite (segments: bytes | slice | zeros), HF HTTP-range sources, virtual demo synthesizers.
- Overlays (copy-on-write, checked in order): sparse `expertSliceOverlays` → `layerBinaryOverrides` (composite segments) → `rawOverlays` → base bytes/source. `TensorIO` encapsulates this for most readers; some engines (evaluator/profile) use their own segment readers — check before assuming.
- Journal: every mutation pushes `JournalEntry` (seq, tensor, mode, summary, affected, maxDelta, before/after slices + diffs + modified-experts + transfers). Undo/redo restore atomically. `revertTensor` is itself journaled (UB-024).

## 6. Formats & quantization reference

44 dtypes: 38 GGML (F64/F32/F16/BF16, I8–I64, F8_E4M3, legacy Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, K-quants Q2_K…Q8_K, I-quants IQ1_S…IQ4_XS, TQ1_0/TQ2_0, Q1_0/Q2_0, MXFP4, NVFP4) + 6 non-GGML (F8_E5M2, U8, U16, U32, U64, BOOL).
- **NVFP4** (GGUF in this app): 64 weights / 36 bytes = 4× UE4M3 scales (16 weights each) + 32B E2M1 nibbles (levels 0,.5,1,1.5,2,3,4,6). HF ModelOpt NVFP4 is different: U8 packed nibbles + F8_E4M3 `weight_scale` per 16 + F32 `weight_scale_2` global — handled by `tensorIO.decodePackedFp4`, **never** decode U8 as scalar 0–255.
- **MXFP4**: 32 weights / 17 bytes (E8M0 scale byte + 16B nibbles).
- **Quantize (Phase 0+)**: NVFP4/MXFP4 use MSE scale search — candidates = amax/6 code (baseline), amax/4 (four-over-six), ±1..±4 neighboring codes; pick min SSE. Measured vs amax/6: **NVFP4 −26.6% MSE Gaussian**, MXFP4 −7.3% (Qwen external: −27% / −36% heavy-tail). Certificates (Phase 1): `quantizeBlockWithCertificate` / `encodeFloat32ToTensorBytesWithCertificates` in `quantCodecs.ts` — byte-identical to legacy encoders; decomposition `round+clip+scale = total SSE` (definitions in JSDoc).
- **Edit safety**: nibble edits affect 1 weight; scale edits affect their 16-weight group ("blast radius" — highlighted in UI). Float-domain transforms on packed U8 FP4 are **refused** (need sidecar co-update) except zero-ablate/patch_byte.
- **Decode cap trap**: `decodeTensorBytesToFloat32` defaults to the FULL elementCount (UB-001 removed the old silent 4M cap); `MAX_SAFE_DECODED_FLOATS = 4,194,304` remains only as an explicit preview cap for callers that pass it. Windowed tensors block promotion and `.npy` export (store guards).

## 7. `.moex` container (MOEX v1) — the flagship format

```
[0..64)    header: "MOEX"+01 00 00 00 | flags u32 (0x1 BIT_EXACT_RAW, 0x2 INCLUDES_ROUTER,
           0x4 INCLUDES_SIDECARS, 0x8 ALIGNED_64B) | manifestLen u32 | payloadLen u64 |
           expertCount u32 | tensorCount u32 | payload SHA-256 (32B)
[64..P)    UTF-8 JSON manifest (EXPX schema, schemas/moex.schema.json), zero-pad to 64B
[P..EOF)   64B-aligned RAW untouched quantized blobs (0 dequantize/re-quantize, ever)
```
Manifest binds: source model, one of **8 MoE families** (dense_classical, topk_token_choice, expert_choice, soft_differentiable, fine_grained_shared, mixture_of_depths, hierarchical_multilevel, multimodal_structured), per-tensor descriptors (role enum, logicalShape + ggufNe, block geometry, payloadOffset %64==0, sourceByteOffset, per-tensor SHA-256, **Phase 1: `fingerprint` layoutDigest + `layoutFingerprint` object**), integrity header (payload SHA-256 duplicated in header bytes 32..64).
`.moex` is the ONLY emitted extension (`.expx` is just the manifest schema profile). Two implementations exist: `moexCodec.ts` (production) and `moex.ts` (test-only duplicate, interop-proven — delete pending). Extraction is bit-exact raw slicing honoring overlays; injection splices verbatim when dtype/shape/bytes match, else refuses (`checkMoexInjectionCompatibility`) or re-encodes via transplant paths. **Transposed [H,E] routers:** extraction gathers the column; Phase 0 fixed export to *scatter* it back strided.

## 8. Hugging Face live subsystem

`server.ts` endpoints: `GET /api/health`, `/api/hf/model-status` (non-blocking manifest poll, <10ms), `/api/hf/model` (config + index + headers), `/api/hf/tensor-slice` (exact Range slice; headers `X-Tensor-Dtype/Shape/Bytes/Shard`). Unknown `/api/*` → JSON 404.
`hfProxyCore.ts` (server-side, also importable in tests with injected fetchers): strict validators (repo `owner/name`, file/tensor name rules, byte-range caps), origin pinned to `https://huggingface.co`, manifest caching, real router metrics from slices (bias sigmoid prior / router-weight L2 ratios — **unstretched, never fabricated RMS**), shard grouping for split-expert layouts.
`hfLiveLoader.ts`: presets (DeepSeek-V4.1-Flash, Kimi-K3.1-Pro, GLM-5.3, Qwen4-class, ERGO-style), `buildUnifiedModelFromHfManifest`, streaming byte sources incl. `readScaleSlice` for packed FP4 sidecars. Unsampled shard tensors are flagged deferred — **never fabricate dtype/shape** (US-009).

## 9. MoE science — honesty rules (read before touching)

- `analyzeMoEExpertHealth` (moeEngine): the "REAP/HOPE/kurtosis" scores are **token-free static-prior heuristics** (router z-scores/percentiles × static RMS), NOT canonical REAP (needs routed-token activations: `S_j = mean_t∈routed(j) g_j(t)·‖f_j(t)‖₂`) and NOT canonical HOPE (needs calibration interaction matrix). Reasons in UI say "static prior" — keep it that way. Real weight-derived kurtosis lives in `moeHealthEngine.computeDistStats`.
- Deep health (`inspectExpertDeepHealth`): real decoded-weight spectral/distribution stats = evidence `exact`; sine-probe dead-neuron = `synthetic`; HOPE twin cosine from sampled coordinates = `approximate`. Sampler coordinates **must align** between primary and siblings (Phase 0+1 fixed twice — capped-prefix alignment).
- Evaluator/Profile sampling is **linspace over the full matrix** (Phase 0). Corner sampling caused blind spots; don't regress.
- Router entropy/Gini/N_eff are `null` unless a measured routing sidecar exists. Static priors never get entropy dressed up as routing measurement.
- Synthetic demo router scores use seeded PRNG (`mulberry32`) and are labeled `synthetic_demo` / `isMeasured:false` — never market as measured.

## 10. Cross-architecture transplant — reality vs labels

Method IDs (kept for saved strategies): `coupled_svd_procrustes`, `ties_sign_consensus`, `salience_subspace_fold`.
**Implemented reality (Phase 0-corrected):**
- `coupled_svd_procrustes`: deterministic 4-tap stride fold (shared linear map per row) + **coupled** sign alignment (one sign per neuron from combined gate+up dot vs target, applied to gate+up+down together) + RMS energy matching. **Not** an SVD/Procrustes/CCA solve.
- `salience_subspace_fold`: disjoint block folding across hidden channels.
- `ties_sign_consensus`: single-donor TIES-style trim — keeps top-k% donor-delta magnitudes (exact rank), `out = target + α·trimmedDelta`. No 0.72 fudge factor (removed Phase 0).
- Dense donor down-projection: true column reads for all hidden rows (Phase 0; was modulo wrap).
- True activation-space Procrustes/Re-Basin/Theseus alignment needs paired activations = **Phase 3 roadmap**, gated behind BYOT telemetry, labeled unverified otherwise.
- `combinedSha256` provenance now hashes **full** projection bytes (was first 64 KiB).

## 11. Bug history (why the guardrails exist)

Three forensic audits (`w1.txt`–`w4.txt`, read-only reports) found: silent 4M-element decode truncation corrupting exports; fabricated `.wmap` tiles/stats; PRNG health metrics; rotated-layer copy fallbacks; hash-prefix-only "verification"; `.moex` splice corruption; stale-state bugs across model switches. All tracked in `BUGS.md` (BUG-001…023) and `UNSOLVED_BUGS.md` (UB-001…034, US-001…011), all Fixed and regression-tested (`src/core/codecs.test.ts`, `remediation.test.ts`, `moex.test.ts`, …). **Phase 0** (this session) fixed a second wave: corner-sampling blindness, transposed-router export corruption, toroidal shape tiling, dense-down wrap fabrication, independent sign flips, threshold-tie over-pruning, prefix-only provenance hashes, HOPE coordinate mismatch, non-canonical TIES, amax-only FP4 scaling. Phase 1 agents caught two more (zero-scale byte; HOPE overlay cap mismatch). Every fix has a regression test in `src/core/phase0-*.test.ts` / `phase1-*.test.ts` — **run them; don't break them.**

## 12. Research consensus (4 AI verifications, Dec 2026)

DeepSeek, Qwen4-Max, ChatGPT, and Gemini each web-verified the roadmap. **0 claims WRONG anywhere.** Tallies: DeepSeek bugs 9 CORRECT/1 PARTLY (my Claim-4 example arithmetic was wrong — offset 96B in [8,16] F32 is row1·col8, not row3); roadmap Qwen 7C/6P, ChatGPT 5C/8P, Gemini 4C/9P. Conversations live in the user's Chrome history (DeepSeek "MoE bug claims verification", Qwen/ChatGPT/Gemini equivalents).

Key corrections from verifiers:
- HOPE does **not** algebraically subsume REAP: `F_kk = E[a²]` vs `S_REAP² = (E[a])²` differ by Var(a) (Qwen counterexample). Empirical only.
- NVFP4 standard includes a per-tensor FP32 global scale (`amax/(448·6)`) in HF/ModelOpt layouts; our GGUF block format has none — shorthand `roundUE4M3(amax/6)` is correct *for GGUF blocks*, incomplete generally.
- Rectangular Procrustes: constraint is semi-orthogonal (`TTᵀ=I` when projecting wider→narrower), transports **task updates** (Theseus), needs paired activations.
- Hungarian n=896: ~720M ops; ~2s JS benchmark cited; feasible in Worker, not main thread. Expert-level (E≤256) is <5ms.
- WeightWatcher α needs ≥50 tail eigenvalues (Hill n=16: sd 0.57, CI [2.40,4.19] at true α=3).
- AdaRound/GPTQ under white-noise probes degenerate to RTN (executed demos); wrong covariance can be worse than RTN.
- MoNe (arXiv:2507.00390) and MESA (arXiv:2609.04453) **exist** (ChatGPT initially couldn't verify; Gemini+Qwen found papers). Both need calibration data.
- Consensus flagship order (all four converged): **(1) patch algebra + layout fingerprint → (2) data-free MSE certificates (drop "Hessian") → (3) AIMER default + HOPE as imported solver → (4) weight-only Re-Basin/Hungarian (Procrustes activation-gated) → (5) covariance probes last, labeled synthetic, never as calibration.**

New ideas from verifiers to incorporate: **ACTMat** covariance `C≈ΔᵀΔ` from fine-tune deltas (Qwen); **FWHT QuaRot/QuIP# rotations** calibration-free O(d·log d) (Gemini); **BYOT telemetry ingestion** — import imatrix/F-matrix/REAP/H_b files instead of faking activations (Gemini+ChatGPT); **ConMoE** parameter-distance slot remapping (Gemini); **Schur Replay/SoScale** scale-search corrections (Qwen); **BitX XOR-delta** patch export (Qwen, from ZipLLM); **error decomposition** `E_round+E_clip+E_scale+E_format` (ChatGPT); **structural consistency analyzer** (ChatGPT, shipped Phase 1 #4); **evidence labels** (ChatGPT, shipped Phase 1 #5); **RegMean** closed-form merging from imported Grams (Qwen).

## 13. Phase status & roadmap

### Phase 0 — Correctness fixes + regression tests: ✅ 100%
Quant scale search, exact prune (weightMath + moeEngine), canonical TIES trim, crop/zero-pad adaptation, transposed-router scatter, dense-down column reads, coupled sign, full-byte provenance hash, HOPE sampler alignment, hf degenerate-RMS null, linspace sampling (evaluator + profile), honest docs/UI labels. 21 new tests (`phase0-*.test.ts`). Suite: 92→113.

### Phase 1 — Exactness moat: ✅ 100%
- `layoutFingerprint.ts` + moexCodec integration + schema (logical/physical digests, tamper tests)
- Quantization certificates API + error decomposition; surfaced in `transformExpertBinarySlice` summaries (`cert MSE … clip N`)
- `patchAlgebra.ts` + store ledger (conflict-abort on paste/inject; full-layer paste + commitFloatEdit intentionally unwired — documented in code)
- `structureVerifier.ts` wired: toast on load (errors only), Export modal banner + **export blocked on structural errors**
- Evidence labels threaded: types + deep-health findings (per-finding) + router health + evaluator methodology + health-panel chips
Suite: 113→149. Known limitations: patch ledger advisory (stale across undo/redo; journal authoritative); certificates in summaries, not yet structured journal fields.

### Phase 2 — Weight-only science: ✅ 100% (completed)
Delivered: **Lane A live verification** — all 5 preset shapes (packed-3D Qwen/DeepSeek, grouped-split Kimi, direct-split GLM, transposed-router ERGO) extract bit-exact to `.moex` with fingerprints + injection compat; **critical bug found+fixed**: live/local U8 tensors carried `ggmlTypeId=-1` (spec.id for non-GGML dtypes) which the EXPX validator rejects — live extraction threw on *every* U8 expert. Fixed `hfLiveLoader.ts` (tag NVFP4=40 / dtypeNameToGGMLType) + global guard in `moexCodec.pushRawTensor` (omit ggmlTypeId when spec.id<0). U8 fingerprint byteLength proven correct (packed-byte shape convention + payload pin). **Lane B AIMER** (`aimerScorer.ts`, direction verified highest-pruned from llm-compressor docs; exact/approximate modes). **Lane C spectral honesty** (`computeStableRank`, α gated ≥50 with CI, `estimateSpectralAlphaLarge` sketch path; scan gains stableRank/alphaReliable/alphaTailCount). **Lane D router geometry** (`routerGeometry.ts`). UI: AIMER + router-geometry panels and α/stable-rank display in `MoEHealthPanel` (base-bytes AIMER labeled approximate). Suite 149→171 tests, all green.
> **PRIORITY (user directive): online streamed (Live HF) models are first-class extraction targets — do not neglect them.** Before/during Phase 2, verify the full live path end-to-end for all `HF_LIVE_PRESETS` (DeepSeek-V4.1-Flash, Kimi-K3.1-Pro, GLM-5.3, Qwen4-class, ERGO-style): manifest build (`buildUnifiedModelFromHfManifest`) → packed-3D + split-expert layouts → U8 packed-FP4 sidecar linking (`readScaleSlice`) → transposed-router gather/scatter → `.moex` extraction with Phase 1 fingerprints (byteLength derivation for U8 packed shapes is a known risk point — logicalShape cols are packed bytes, elements = 2×) → injection back. AIMER/spectral/router-geometry must consume streamed slices via TensorIO/`readExpertProjectionBytes`, never require full hydration. Live-path regression tests use mocked manifests/fetchers (offline, existing `hfProxyCore.test.ts` patterns) — no live network in tests.
1. **AIMER scorer** (new `src/core/aimerScorer.ts`): `Σ|w|/√(N·Σw²)` per expert over gate+up+down, streaming via TensorIO chunks, Float64 accumulators, O(1) RAM. Full scan = `exact`, capped = `approximate`+coverage%. **First verify pruning direction from llm-compressor source** (Qwen: highest pruned). UI column in MoEHealthPanel.
2. **Randomized spectral health** (`moeHealthEngine.ts`): stable rank `‖W‖²F/σ₁²` via seeded power iteration on sampled matrices; gate α at ≥50 tail eigenvalues showing n/xmin/KS/CI, else "insufficient tail".
3. **Router geometry** (new `src/core/routerGeometry.ts`): row/col norms (both orientations), cosine clustering (flag |cos|>0.9 pairs), z-loss proxy labeled `synthetic`.
Then: UI wiring by lead, full gate. Subagent lanes: aimer.ts / moeHealthEngine.ts / routerGeometry.ts (disjoint).

### Phase 3 — Matching & transplant done right: ✅ 100% (completed)
Delivered: **BYOT telemetry** (`byotTelemetry.ts`: flat singular v1 schema — hopeF/reapSaliency/imatrices/localHessianBlocks/pairedActivations, strict validation, merge-replace semantics; note: multi-layer = multiple files, by design); **HOPE QP solver** (`hopeSolver.ts`: PGD capped-simplex + rounding + 1-swap/2-3-exchange refinement, brute-verified, E=256 in ~61ms, objective 12.94 vs greedy 57.83 on test fixture); **Hungarian matching** (`expertMatching.ts`: O(n³) potentials Hungarian, rectangular dummy-rows-only padding, greedy fallback >512, signatures + shared-permutation apply; n=512 in 14.7ms); **rectangular Procrustes + ACTMat** (`procrustesTransport.ts`: Jacobi eigh-with-vectors, Gram SVD, semi-orthogonal transport `tauB=Toutᵀ·tauA·Tin` test-pinned, covariance-from-deltas + sqrt; tall-case LS-optimality caveat documented — polar factor not LS-optimal for anisotropic activations); **store+panel wiring** (BYOT state cleared on model switch, panel-local import/solve UI with calibration-required chip; panel deliberately does not consume store state — MoEWorkspace prop-drilling is a 1-line follow-up). **Deferred (documented):** wiring `matchExpertsBySignature` into `findBestMatchingDonorSlot` (would change its candidate set/determinism contract; core module tested standalone), Theseus activation-mode transplant entry point (core math ready; activation feeding is BYOT pairedActivations). Suite 171→218 tests, all green.
Weight-only Re-Basin/Hungarian expert matching (E≤256 cheap; neuron-level in Worker); **BYOT telemetry schema** (import imatrix Σx², HOPE F, REAP S_j, local-Hessian H_b from offline/GPU sidecar <5MB → true HOPE QP solver via projected gradient, REAP/RAZOR reporting, local-Hessian scales); ACTMat covariance; rectangular Procrustes only with supplied activations, badged unverified otherwise; PLeaS-Weight (data-free permutations).

### Phase 4 — Quantization perfection: ✅ 100% (completed)
Delivered: **Exhaustive ScaleSearch tier** (`scaleSearch:'exhaustive'` option threaded quantizeBlock/certificates/encode + moeEngine transform/adapt/transplant plumbing, default fast byte-identical; NVFP4 exhaustive −1.17% MSE over fast search, MXFP4 exhaustive found 0 strict wins in 7,900 blocks — powers-of-two scales, honestly logged); **AdaRound-lite** (`adaroundBlock` in quantCodecs.ts: greedy level flips under supplied covariance, identity-covariance = 0 flips guard, spiked-covariance gains up to ~53% weighted-error reduction, RTN safety revert); **Local-Hessian scales** (`localHessianQuant.ts`: per-micro-block ΔᵀHΔ minimization over candidate scales, identity-H ≡ MSE-search byte-equivalence pinned, spiked-H strict wins 20/20 up to 66.9%, BYOT adapter, symmetrized copies, evidence origin `calibration-required`); **FWHT rotation experiment** (`fwhtRotation.ts`: normalized Hadamard involution, blockwise pow2 fallback, fused gate/up/down functional identity proven, kurtosis 92→−0.57 on fixture but NVFP4 benefit is fixture-dependent — single extreme channel ×50/×100 LOSES to plain (micro-scales already localize), 4-channel outliers win robustly; experiment module only, NOT wired into transplant). Exported FP4 helpers: `nearestE2M1Code`, `ue4m3Value`, `e8m0Value`. Suite 218→242 tests, all green.
Exhaustive 126-scale ScaleSearch as quality tier (current ±4 search = fast mode); local-Hessian with BYOT covariance; AdaRound-lite greedy rounding flips per *edited* block with covariance-quality badge; FWHT rotation experiment validated by KL before/after.

### Phase 5 — Proof & polish: ✅ 100% (completed)
Delivered: **WP 5.4d Strict TypeScript** (`"strict": true`, `"noUnusedLocals": true`, `"noUnusedParameters": true` enabled in `tsconfig.json`; all 8 unused hits resolved); **WP 5.1 Structured Journal Certificates** (`BlockQuantCertificate`, `QuantCertificateSummary`, `PatchRecord` in `types.ts`, `summarizeQuantCertificates` in `quantCodecs.ts`, returned by `transformExpertBinarySlice` & `adaptOrSpliceExpertBytes`, wired across store journaling sites including `commitFloatEdit`/`editMoeExpert`/`pasteMoeClipboard`/`injectMoexExpertIntoActiveModel`, rendered as `data-testid="journal-cert-chip"` in `MetadataLedgerWorkspace` + exported JSON); **WP 5.2 Derived Patch Ledger & Full-Layer Composite Gating** (`rebuildPatchLedger` replaying journal in `seq` order on `undo`/`redo`/`revertTensor`/`activateModel`, hash-only `makeHashOnlyPatchRecord`, streaming segmentation-invariant `computeCompositeSegmentsDigest` via `Sha256`, full-layer paste + `editMoeExpert` + `commitFloatEdit` gating); **WP 5.3 Duplicate Cleanup** (migrated `moex.test.ts` onto canonical `moexCodec.ts`, exported `alignUp64`, deleted duplicate `src/core/moex.ts`); **WP 5.4/5.5 Tooling & Code Splitting** (`React.lazy` + `<Suspense>` across 11 non-core workspaces/lenses/modal in `App.tsx`, Vite 8 `build.rolldownOptions.output.codeSplitting.groups` + `import.meta.dirname` in `vite.config.ts`, `scripts/check-bundle.mjs` budget gate, `.prettierrc`, `.node-version`, `.github/workflows/ci.yml`, `package.json` renamed to `weightlab`, removed unused `@google/genai` & `motion`, added `typecheck`/`test`/`check-bundle` scripts); **WP 5.6 Test Selectors & Browser E2E Verification** (`data-testid` selectors on `TopBar`, `LeftExplorer`, `MetadataLedgerWorkspace`, `App` Suspense fallbacks; verified in headless Chromium). Suite 242→250 tests, all green.

## 14. Tooling installed in this repo (use them — AGENTS.md mandates)

### Graphify (knowledge graph: code+docs)
- Install: `uv tool install graphifyy` (v0.9.129; package is **double-y**, command is `graphify`)
- Project skill: `.opencode/skills/graphify/` + `AGENTS.md` graphify section + hook plugin
- Graph: `graphify-out/` (`graph.json`, `graph.html`, `GRAPH_REPORT.md`, 120→119 labeled communities). Refresh: `graphify update .` (AST-only). Full rebuild via `/graphify` skill.
- **Before grep/read for codebase questions:** `& "$env:USERPROFILE\.local\bin\graphify.exe" def <NAME>` · `callers <NAME>` · `callees <NAME>` · `query "<question>"` · `path "<A>" "<B>"` · `explain "<concept>"` · `outline <FILE>` · `section "<heading>"`. (Shell PATH may lack graphify — use full path.)
- CLI-built graph: 1,452 nodes / 3,888 edges / 119 communities (post-Phase-1 update).

### GitNexus (call graph / impact analysis)
- Install: `npm install -g gitnexus` (v1.6.12; OpenCode MCP configured via `gitnexus setup -c opencode`, 12 skills, plugin)
- Index: `.gitnexus/` (LadybugDB `lbug` binary + meta.json + parse caches). **This folder is NOT a git repo → always `gitnexus analyze --skip-git`.** Refresh likewise.
- Rules (AGENTS.md): MUST `impact` before editing symbols; MCP/CLI `detect_changes` before committing; `risk: UNKNOWN` ≠ safe (confirm by text search); never rename by find-replace.
- CLI: `gitnexus impact <symbol> --direction upstream` · `gitnexus query "<concept>"` · `gitnexus context <symbol>` · `gitnexus status` (needs git; use analyze output instead) · `gitnexus list`
- Web UI: `gitnexus serve --port 4747` → http://localhost:4747 (binds IPv6 ::1 — use `localhost`, not `127.0.0.1`)
- Code Mode MCP: tools under `tools["gitnexus"]` in this harness (17 tools; search catalog first).
- ⚠ FTS/BM25 disabled: LadybugDB FTS extension download 404'd. Fix someday: `GITNEXUS_LBUG_EXTENSION_INSTALL=auto` + `gitnexus analyze --repair-fts`. Structural tools unaffected.
- Post-Phase-1 index: 7,452 nodes / 17,150 edges / 115 clusters / 548 flows.

### Subagent swarm pattern (how Phases 0–1 were executed)
Spawn parallel `general` subagents with **disjoint file ownership** (one owner per file, new test files per agent: `phaseN-<area>.test.ts`), big self-contained prompts, mandatory graph-first instructions, existing-tests-must-pass constraint. Lead integrates (store/UI wiring), runs full gate, refreshes both graphs. Endpoint outages happen (`Upstream request failed`) — retry in-session; if repeated, lead implements directly.

## 15. OpenCode config note

User's global config `C:\Users\rajwa\.config\opencode\opencode.json` sets `providers.opencode.models."muse-ember-1.1-free".limit.context = 2000000` (added on user request to delay auto-compaction; `compaction.auto=true` already set). **Restart OpenCode for it to apply.** If the backend's real limit is lower, API errors will appear at scale — lower the number then. Config also defines many custom providers (kaggle-llama, gwarden, tokenjuice, routixai, zro, tokenharbor, 9router, freebuff) and agent/command presets — don't clobber them.

## 16. Invariants — do not break

1. Byte-parity: certificate APIs, scale search, TIES trim must never change legacy encoder bytes (tested).
2. Prune-percent is EXACT rank-based (floor(pct·n), index tie-break) — in both `weightMath.applyBulkOp` and `moeEngine.transformExpertBinarySlice`.
3. Shape adaptation = crop/zero-pad. **Never** modulo-tile (tested).
4. Transposed [H,E] router overlays are gathered columns; export **scatters** strided (tested).
5. Dense-donor down = true column reads. **Never** wrap hidden rows (tested, hidden=4096 fixture).
6. Coupled sign flips move gate+up+down together (tested).
7. HOPE/deep-health fingerprints: primary and sibling samples must use identical sampler coordinates (capped-prefix alignment; tested twin cos>0.99).
8. Sampling in evaluator/profile = linspace over full matrix (tested via last-row edits).
9. Degenerate equal-RMS router slices → `null`, never all-1.0 scores.
10. `.moex` extraction = raw bytes verbatim; fingerprints optional-but-validated; old manifests without fingerprints must still validate.
11. Structural verifier errors block export (modal gate) — demo models pass with router-bias *warning* only (ok=true). Don't make warnings block.
12. Evidence labels: sampled→approximate, sine-probe→synthetic, no-sidecar router→calibration-required. Never upgrade a label without changing the computation.
13. Synthetic demo fixtures stay labeled synthetic; live-HF metrics stay unstretched priors.
14. Store journal is authoritative; the patch ledger (`patchLedgerRef`) is derived deterministically from the journal via `rebuildPatchLedger()` on undo/redo/revert/model-switch (Phase 5 WP 5.2).

## 17. Environment quirks (Windows / this machine)

- Shell is PowerShell; `npx tsc` resolves a stub package (bun-installed `.bin` has `tsc.exe`, no `.cmd`) — use `npm run lint` or `node node_modules/typescript/bin/tsc`.
- `graphify` CLI not on PATH in fresh shells: use `& "$env:USERPROFILE\.local\bin\graphify.exe"`.
- `gitnexus` CLI works via npm-global shim in PowerShell (stderr warnings show as NativeCommandError noise — ignore if output present).
- Python for graphify: uv tool env at `%APPDATA%\uv\tools\graphifyy\Scripts\python.exe` (recorded in `graphify-out/.graphify_python`).
- Suite duration ~15–17s (transplant/column-read paths dominate). Build ~0.4s, bundle 1.9MB single chunk (code-splitting is Phase 5).
- This folder is **not** a git repo (`gitnexus analyze` needs `--skip-git`; no git operations have been run on it).

## 18. Key numbers snapshot (Phase 5 end)

- Tests: **250 pass / 0 fail** (Phases 0–5 complete; strict `tsc --noEmit` clean)
- Duplicate `src/core/moex.ts` (~1,100 lines) removed; canonical `moexCodec.ts` sole implementation
- Server: port 3000 (dev)
- Bundle: 19 code-split JS chunks (`vendor-three` 157 kB, `index` 147 kB, `vendor-react` 125 kB, lazy `MoEWorkspace` 67 kB, `MetadataLedgerWorkspace` 39 kB, `ExportVerifyModal` 7 kB gzip); first-load 443.5 kB / 700 kB gzip budget, total 614.1 kB / 620 kB gzip budget (`npm run check-bundle` green).

---
*End of context. Phases 0–5 roadmap complete.*

---

# Appendices ? expanded detail (generated by subagent swarm, Phase 1.5)

> The five appendices below were written by parallel subagents, each grounded graph-first (Graphify + GitNexus) in the actual code/tests/sources, then merged verbatim. Where an appendix and the main body disagree, the appendix's file:line evidence wins ? flag it and fix the body.


---

# Appendix A ? section-A-architecture.md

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


---

# Appendix B ? section-B-changelog.md

# Section B — Changelog: forensic audits, bug ledgers, Phase 0 & Phase 1

> **Scope.** What was wrong, what was fixed, and what is still open, in order.
> §B.1 summarizes the four forensic audits (`w1.txt`–`w4.txt`). §B.2 is `BUGS.md`
> (`BUG-001`…`BUG-023`). §B.3 is `UNSOLVED_BUGS.md` (`UB-001`…`UB-034`,
> `US-001`…`US-011`). §B.4 is the Phase 0 correctness wave; §B.5 the Phase 1
> "exactness moat"; §B.6 the test inventory; §B.7 what remains open.
>
> **Verification.** Graph-first per `AGENTS.md` (Graphify
> `& "$env:USERPROFILE\.local\bin\graphify.exe" query/outline`, GitNexus
> `node .gitnexus/run.cjs query/context`), then ledgers/tests read directly.
> Line numbers are current-code (Phase 0/1 era), not the historical refs inside
> `w1.txt`–`w4.txt`. Suite run for §B.6: `npx tsx --test src/core/*.test.ts` →
> **149 tests, 149 pass, 0 fail** (~17.4 s), fully offline.
>
> **Numbering warning.** `w1/w3/w4.txt` each reuse `W1-BUG-…` internally;
> `w2.txt` uses `W2-BUG-…`. Always cited below as `wN §…`. `BUG-…` (§B.2) and
> `UB-…`/`US-…` (§B.3) are the canonical ledger IDs.

---

## B.1 Original forensic audits (`w1.txt`–`w4.txt`)

Four read-only workers audited disjoint file sets; none modified code. Two ran no
tests (deps absent / network suites). All confirmed findings later folded into
`BUGS.md` (§B.2) / `UNSOLVED_BUGS.md` (§B.3). Four recurring bug classes:

1. **Silent truncation** — caps/windows drop data while reports claim completeness
   (4M decode cap, `firstExp+3` clamp, 64 KB head hashing as "verified", 16E cap).
2. **Fabricated metrics** — PRNG/hash/constant "health" sold as measurement
   (HOPE/kurtosis PRNG, `0.05`/`0.06` scales, `0.14` priors, rotated router copies,
   fabricated `.wmap` tiles/stats).
3. **Zero-fill fallbacks** — missing bytes become zeros grading as dead experts
   or flat 3D terrain instead of "unavailable".
4. **Stale state** — gradients/rules/filters/vault surviving `activateModel`
   into a different checkpoint.

### B.1.1 `w1.txt` — codecs & quantization core

Owned in full: `BUGS.md`, `types.ts`, `colormaps.ts`, `weightMath.ts`,
`quantCodecs.ts`, `ggufCodec.ts`, `formatsCodec.ts`, `wmapCodec.ts`, `shape3D.ts`,
`meshExport.ts`, `codecs.test.ts` (+ call-site excerpts elsewhere). Its test/lint
commands failed (`ERR_MODULE_NOT_FOUND`, `'tsc' is not recognized`; no `node_modules`).

Confirmed (§1, 11 findings):

- **Critical — 4,194,304-element decode truncation** (`quantCodecs.ts`
  `MAX_SAFE_DECODED_FLOATS`/`decodeTensorBytesToFloat32`): >4M tensors decoded a
  prefix only; `commitFloatEdit` re-encoded the prefix as the raw overlay (~16% of
  a 26,214,400-element tensor survived) with full-count journaling. GGUF export
  wrote full `logicalShape` over truncated `byteLength` offsets; the verifier never
  length-checked modified tensors. `codecs.test.ts` even *asserted*
  `count === 4_194_304` for a 26M tensor. → `UB-001`.
- **High — cross-format verification vacuous** (`weightMath.ts:verifyExportIntegrity`):
  `matched = !sameFormat || beforeHash===afterHash` passed everything cross-format;
  modified tensors unchecked. → `UB-004`.
- **High — streaming verifier overclaims** (`weightMath.ts:verifyStreamingExportIntegrity`):
  ≤16 samples, head-64 KB only (no tail read), 16 hex chars compared, yet reports
  `verifiedUntouchedCount = untouchedTensorCount` ("219/219"). → `UB-005`.
- **High — big-endian GGUF accepted, decoded little-endian** (`ggufCodec.ts:parseGGUF`
  recorded `'be'`; decoders hard-coded LE). → `UB-006`.
- **High — NPY unknown descr → `F32`** (`formatsCodec.ts:NPY_DESCR_TO_DTYPE` lacked
  `>f4`, `<u2/<u4/<u8`; `serializeNpy` mirrored `?? '<f4'`). → `UB-007`.
- **Medium — ONNX `int64_data`/`double_data` via `Float32Array`** (precision
  destroyed pre-re-encode as I64/F64). → `UB-018`.
- **Medium — every ONNX tensor got the graph-payload offset** (envelope, not blob). → `UB-019`.
- **Medium — SafeTensors export relabeled quantized dtypes `F32`**; parser skipped
  shape×dtype length check. → `UB-020`.
- **Medium — full-model GLB flat zero terrain for unhydrated tensors** → `UB-021`.
- **Medium — NPY Fortran order warned-only, re-exported C-order** → `UB-022`.
- **Low — `formatNumber(0,digits)` always `'0.00000'`** → `UB-034`.

Fake (§2): `recordMoEWmap` fabricated 4×4 tiles (comment said 8×8) + full stats from
`previewRms ?? 0.14` → `US-001`; `validateMoECrossModelPatches` sampled ≤4,096 elts
yet claimed "100% finite", accepted any ≥16-char string as SHA-256 → `US-002`;
`runnable_weights=true` while parser stored zero runnable tensors → `US-001`;
`recordWmap` zero tiles on unhydrated tensors → `US-003`. Demo fixtures honestly
labeled `(Offline Fixture)` — not deceptive.

Cross-checks (§3): `BUG-022` open + false `Q5_0` claim; `BUG-023` open; `BUG-016`
fixed; `BUG-014` guard present but dead `- (pct<100?0:0)` remained; `BUG-017`
partial (precision). Gaps: no `Q5_1/Q5_K/Q2_K` or `F8_E5M2/U16/U32/U64/I64` tests,
no cross-format integrity test, no `.wmap` v2 test, no NaN/Inf writer test.

### B.1.2 `w2.txt` — MoE engine & expert science

Owned in full: `moeEngine.ts`, `moeHealthEngine.ts`, `moex.ts`, `moexCodec.ts`,
`expertEvaluator.ts`, `expertProfile.ts`, `expertStrategy.ts`,
`schemas/moex.schema.json`, `MoE_Arch_Standardization.md`, `BUGS.md`, 7 test files.

Confirmed (§1, `W2-BUG-01`…`06`):

- **`01` Critical — Live HF NVFP4 `U8` read as 0..255 scalars**
  (`hfLiveLoader.ts` doubled params; evaluator/profile/strategy decoded via
  `decodeTensorBytesToFloat32(…,'U8',…)`): probes/KL/profiles ran on raw bytes. → `UB-002`.
- **`02` Critical — probe matrices ignore row width** (512/3,072 contiguous weights
  reshaped 16×32 / 64×48; real width is `hiddenDim`). → `UB-003`, Phase 0 linspace (§B.4.11).
- **`03` High — dense virtual clusters sliced by equal byte blocks**, mid-row cuts,
  `down` rows flipped instead of column slices, `U8` element miscount. → `UB-011`.
- **`04` High — transposed router contiguous-read** (`expert × sliceBytes` spans
  32 experts on ERGO `[8192,256]`); test asserted count only. → `UB-012` + Phase 0 scatter.
- **`05` High — `.moex` validator unenforced**: non-empty `role` only; no enum,
  `additionalProperties:false`, `encoding` const, `scaleTensorId`, shape-vs-length.
  Contradicts docs + `BUG-011/012` "Fixed". In-code schema lacked tensor properties. → `UB-013`.
- **`06` High — `U8` packed edits corrupt nibbles** (scale/clamp/prune/noise/blend
  operated per packed byte). → `UB-002` family; fixed by refusing float transforms on `U8`.

Fake (§2): rotated-layer router copies (`shift=(layer*131)%E`) under `hf_real` →
`US-004`; REAP from router RMS → `US-006`; HOPE/kurtosis from `mulberry32` seeded by
filename length (`κ=3+PRNG*9`) → `US-005`; WeightWatcher α on ≤16×64 prefix +
fixed `0.05` NVFP4 scale → `US-007/008`; 512-weight toy SwiGLU probes; 48-probe
profile with `archGain*3.2` + index-band regimes; 64-weight gate-only "Procrustes";
top-4 toy-head Swap Confidence; ≤32×64 dead-neuron/HOPE head slices; missing bytes
→ zeros indistinguishable from zero weights (all → `US-008`, later `synthetic`
evidence §B.5.5). Fixtures honestly labeled.

Cross-checks (§3): `BUG-011/012` "Fixed" inaccurate (validator half); ledger missing
transposed-router/dense-slice/`U8`/PRNG-HOPE/`hf_real` entries; schema test checked
only extension+alignment; `moeEngine.test.ts` Live HF test hit real network; "no
PRNG fallback" test asserted layer 0 only; profile `thresholdRatio>1.1` tested
injected `archGain`; self-tests tautological; health test enshrined `0.05`. Doc
drift: flag bits (`0x2`=router, not "schema"); shape-vs-`byteLength` unchecked.

### B.1.3 `w3.txt` — store, HF proxy/loader, demos, config

Owned in full: `package.json`, `vite.config.ts`, `tsconfig.json`, `server.ts`,
`metadata.json`, `README.md`, `.env.example`, `index.html`, `hfProxyCore.ts`,
`hfLiveLoader.ts`, `demoModels.ts`, `useWeightLabStore.ts` (3,585 lines then),
`hfProxyCore.test.ts` (+ partial checks; read-only HF API lookups).

Confirmed (§1, labeled `W1-BUG-01`…`07` in-file):

- **`01` High — split reads >4 experts zero-fill tails** (`hfLiveLoader.ts:readSlice`
  sized full span, fetched ≤`firstExp+3`, cached zeros). → `UB-008`.
- **`02` High — gradients survive switch** (`activateModel` never cleared
  `gradModel/gradOverlays`; name-only match; `Math.min` truncate-apply). → `UB-009`.
- **`03` High — undo/redo lose diffs/transfers** (`JournalEntry` lacked
  `expertBinaryDiffs`/`moeTransfers` fields). → `UB-010`.
- **`04` Medium — `.npy` truncation race** (window guard vs async hydration;
  payload length never validated). `BUG-004` residual. → `UB-023`.
- **`05` Medium — `revertTensor` unjournaled; Ctrl+Y resurrects** → `UB-024`.
- **`06` Medium — streaming `else if` drops windowed float edits beside expert
  patches**. `BUG-003` residual. → `UB-025`.
- **`07` Low — `.moex` vault never cleared on switch** → `UB-031`.

Fake (§2): router `expertRms = base×(0.76+0.48·norm)`, `base` unrelated or `0.14`,
sold as "100% real" → `US-006`; NVFP4 RMS ×hardcoded `0.06`, `(byte−128)/128` →
`US-007`; unsampled shards fabricated `BF16`/`[hidden||1]`/`0` → `US-009`; Inkling
`previewRms` from index function (disclosed synthetic) → `US-007`. Preset strings
externally verified (5 repos real; DeepSeek GB figure = different metric).

Cross-checks (§3): `BUG-003` streaming residual; `BUG-004` race; `BUG-005/006/018`
confirmed; `hfProxyCore.test.ts` live-network asserts fragile offline; `README`
demanded unused `GEMINI_API_KEY`, omitted needed `HF_TOKEN`; `metadata.json`
claimed unimplemented Gemini capability; `react-example` vs `WeightLab` names.

### B.1.4 `w4.txt` — UI, 3D layouts, workspaces

Owned in full: `main.tsx`, `index.css`, `App.tsx`, `binary3DLayout.ts`,
`neuron3DLayout.ts`, `tensorEditor3DLayout.ts`, all 25 components,
`Progress.md`, `Development.md`, `BUGS.md`, AI-Studio master plan.

Confirmed (§1, labeled `W1-BUG-01`…`12` in-file):

- **`01` High — "100% EXACT" false when paged** (`isExact100Percent` true for exact
  scopes even with `totalExactPages>1`, one 262,144 page shown). → `UB-014`.
- **`02` Medium — Q6_K voxel map/header wrong** (1:1 offset mapping; bytes 0–17
  flagged header, real scales at 192–209). → `UB-026`.
- **`03` High — ablation stale + 40-head blindness** (no `model.id` reset; select
  `[2,4,8,12,16]` vs inferred ≤64). → `UB-015`.
- **`04`/`05` Medium — sync `revokeObjectURL`** (Gradients + Health JSON; `BUG-021`
  unfixed there). → `UB-027`.
- **`06` High — strategy rules survive switch** (mount-only `useState`). → `UB-016`.
- **`07` High — hardcoded `47` donor cap** breaks 93L/78L/64L advertised models. → `UB-017`.
- **`08` Medium — `Number(x)||default` eats `0`** (scale/clamp/sigma/seed). → `UB-028`.
- **`09` Medium — stack `.ply` exports one tensor** (GLB-only branch). → `UB-021/029`.
- **`10` Medium — delta η hardcoded `0.05`; pooled mean as exact cell** → `UB-030`.
- **`11` Low — dtype filter survives switch** → `UB-032`.
- **`12` Low — voxel selection ignores cell/dtype change** → `UB-033`.

Fake (§2): hash/LCG synapses under "100% EXACT" (`hashSignedWeightFast`,
`isExact100PercentNeurons: neuronCount>0`) → `US-010`; nine hardcoded demo-ID donor
dropdowns (no custom donor) → `US-011`; `inkling_26b_nvfp4` default donor + fixed
ratios → `US-011`; "Batch (16E)" cap → `US-011`; "48-Layer"/128/32-cell schematics
→ `US-011`. Fairness: HF IDs + arXiv:2609.04453 verified real.

Cross-checks (§3): `BUG-019/020` fixed; `BUG-021` partial; `BUG-022/023` open;
"38 formats" (`Development.md`) vs "44" (plan); exactness promises vs paging.

---

## B.2 `BUGS.md` — BUG-001…BUG-023 (all Fixed)

`BUGS.md` read in full (198 lines; summary + detail agree). `BUG-022/023` were
Not Fixed in every audit; both Fixed now (`BUG-023` ≤1.5 GB, §B.7). Residuals
noted after the table flow into §B.3/§B.4.

| ID | Sev | Location | Root cause | Fix |
|---|---|---|---|---|
| BUG-001 | Critical | `quantCodecs.ts:quantizeBlock` | `Q5_1/Q5_K/Q2_K` missing → `Uint8Array(0)` zero-wipe. | Bit-exact quantizers (24/176/84 B). |
| BUG-002 | High | `quantCodecs.ts:f32ToF8E5M2,encode*` | `F8_E5M2/U16/U32/U64/I64` absent → F32 fallback; `BigInt` threw on NaN/Inf. | Encoders added; non-finite guarded. |
| BUG-003 | Critical | `useWeightLabStore.ts:buildVerifiedExport` | In-memory export ignored expert/layer overlays. | Composite segments materialized. (→UB-025) |
| BUG-004 | Critical | `useWeightLabStore.ts:buildVerifiedExport` | Windowed `.npy`: head floats + full-shape header. | Blocked on windowed tensors. (→UB-023) |
| BUG-005 | High | `useWeightLabStore.ts:commitFloatEdit` | Window decode used `elementCount` → zero-padded oversize. | Use `nextFloats.length` when windowed. |
| BUG-006 | High | `useWeightLabStore.ts:promoteTensorPrecision` | Head-only re-encode; tail kept old dtype. | Blocked on windowed tensors. |
| BUG-007 | High | `moeEngine.ts:captureFullLayerClipboard` | Hashed overrides, copied base sources. | `compositeSegments` honored on paste. |
| BUG-008 | High | `moeEngine.ts:buildCompositeSegments…` | Overlapping patches appended; length inflated. | Dedup + bounds + cursor skip. |
| BUG-009 | Medium | `moexCodec.ts:extractExpertsToMoex` | Wrong `modifiedExperts` key (`L:E` vs `layer:idx`). | Canonical key first. |
| BUG-010 | Medium | `moexCodec.ts:extractExpertsToMoex` | Filename used requested index post-fallback. | Use resolved `layerIndex`. |
| BUG-011 | High | `moexCodec.ts:parseMoex,readExact…,validate…` | Missing bounds/counts/alignment/integer checks. | Full hardening. (→UB-013) |
| BUG-012 | Medium | `schemas/moex.schema.json` | Missing `encoding`,`scaleTensorId`,3 roles. | Added. (runtime →UB-013) |
| BUG-013 | High | `ggufCodec.ts:BinaryWriter,buildGGUFHeaderBytes` | `u64/i64` threw on non-finite; 7 types → STRING. | Guarded; full type mapping. |
| BUG-014 | Medium | `weightMath.ts:applyBulkOp` | 0% pruned all minimum-magnitude ties. | Skip at ≤0. (Phase 0 exact-rank) |
| BUG-015 | Medium | `weightMath.ts:computePairwiseDiff` | Cosine 1 for zero-vs-nonzero. | 1 iff both zero, else 0. |
| BUG-016 | High | `wmapCodec.ts:parseWmap` | No LOD-dims/offset validation. | Dimension + range checks. |
| BUG-017 | Medium | `formatsCodec.ts:decodeTensorProto,parseNpy` | ONNX int64/double omitted; NPY v2 short-read crash. | Decoded + `<12` guard. (→UB-018) |
| BUG-018 | Medium | `useWeightLabStore.ts:revertTensor,inject…` | Orphaned MoE state; splice omitted `router`. | Cleanup + dynamic projections. (→UB-024) |
| BUG-019 | Medium | `MetadataLedgerWorkspace.tsx:validateAndCoerce` | Negative UINTs; `""`→0. | Reject empties + negative UINT. |
| BUG-020 | High | `DiffMergeWorkspace.tsx` | Raw `cols×rows` canvas OOM. | Cap 256×256 stride sample. |
| BUG-021 | Medium | `MoEXExtractorPanel.tsx,ExportVerifyModal.tsx` | Sync revoke; stale family; GLB leak. | Deferred revoke; sync; dispose. (→UB-027/029) |
| BUG-022 | Medium | `quantCodecs.ts:inspect…,patch…` | No field editing for 7 K/legacy dtypes. | Full bit-accurate fields + blast radius. |
| BUG-023 | Low | `ExportVerifyModal.tsx:streamArtifactToDisk` | No `showSaveFilePicker` → hard fail. | Blob fallback ≤1.5 GB; guided error above. |

Residuals → §B.3: `BUG-011`→UB-013, `BUG-014`→Phase 0 rank prune, `BUG-017`→UB-018,
`BUG-021`→UB-027/029, `BUG-022`→UB-026, `BUG-023` browser guard (§B.7).

---

## B.3 `UNSOLVED_BUGS.md` — UB-001…UB-034 + US-001…US-011 (all Fixed)

Read in full. Header at writing: `tsc` 0 errors, build PASS, **86/86** tests
(pre-Phase-0 baseline; now 149, §B.6). Grouped critical/high, medium/low, deceptive.

### B.3.1 Critical & high (`UB-001`…`UB-017`)

| ID | Sev | Location | Resolution |
|---|---|---|---|
| UB-001 | Critical | `quantCodecs,ggufCodec,store` | 4M truncation removed: decode defaults to full `elementCount` (`quantCodecs.ts:1541`); previews capped explicitly; GGUF length-vs-shape guarded. |
| UB-002 | Critical | `quantCodecs,tensorIO,hfLiveLoader,moe*` | `decode/encodePackedFp4` + sidecar linking; `U8` unpacks nibbles w/ real scales or errors. |
| UB-003 | Critical | `expertEvaluator,expertProfile` | Row-stride-aware (`hiddenDim`) streaming sampling. (→Phase 0 linspace) |
| UB-004 | High | `weightMath.ts` | Exact SHA parity same-format; decoded-float parity + length checks cross-format. |
| UB-005 | High | `weightMath.ts,ExportVerifyModal` | Full digests head+mid+tail; honest sampled/skipped counts in UI. |
| UB-006 | High | `ggufCodec,quantCodecs` | `littleEndian` threaded; BE writes rejected; BE flagged read-only. |
| UB-007 | High | `formatsCodec.ts` | Full NPY descr set incl. BE/unsigned + explicit errors. |
| UB-008 | High | `hfLiveLoader.ts` | All spanned shards streamed; failures throw (no zero cache). |
| UB-009 | High | `useWeightLabStore.ts` | `activateModel` clears grads+vault; gradient step shape-validated. |
| UB-010 | High | `types.ts,store` | `before/after…Diffs/Transfers` in journal, atomic undo/redo. |
| UB-011 | High | `moexCodec.ts` | Row-aligned gate/up, column-strided down, `U8`-aware clusters. |
| UB-012 | High | `moeEngine.ts` | Strided `[H,E]` column gather/write. (Scatter →Phase 0) |
| UB-013 | High | `moexCodec,schema` | `role`/`routingMechanism` enums, `encoding` const, `scaleTensorId`, `additionalProperties:false`, shape-vs-length. |
| UB-014 | High | `binary3DLayout,Scene3DModel` | `isExact100Percent` only single-page; else `PAGE X/N EXACT`. |
| UB-015 | High | `AblationWorkspace.tsx` | Reset on `model.id`; heads `[2,4,8,12,16,24,32,40,48,64]`+inferred. |
| UB-016 | High | `MoEStrategyPanel.tsx` | `useEffect` sync on preset change. |
| UB-017 | High | `MoEWorkspace,Health,Strategy` | Dynamic `donorMaxLayer` (64L/78L/93L+), no `47` clamp. |

### B.3.2 Medium & low (`UB-018`…`UB-034`)

| ID | Sev | Location | Resolution |
|---|---|---|---|
| UB-018 | Med | `formatsCodec.ts` | ONNX 64-bit via `BigInt64/Float64Array` raw bytes. |
| UB-019 | Med | `formatsCodec.ts` | Exact inner `raw_data` offset recorded. |
| UB-020 | Med | `formatsCodec.ts` | SafeTensors rejects bad dtypes; length validated. |
| UB-021 | Med | `meshExport,ExportVerifyModal` | `buildFullModel3DGroupAsync` real topography. |
| UB-022 | Med | `formatsCodec.ts` | Fortran→C transpose on load. |
| UB-023 | Med | `store` | `.npy` completeness gate / async hydrate. |
| UB-024 | Med | `store` | `revertTensor` journaled + redo cleared. |
| UB-025 | Med | `store` | Windowed + composite patches composed (no `else if`). |
| UB-026 | Med | `tensorEditor3DLayout,binary3DLayout,quantCodecs` | Q6_K `ql/qh/scales/d` map fixed. |
| UB-027 | Med | `Gradients,MoEHealthPanel` | Revoke deferred 10 s. |
| UB-028 | Med | `RightInspector.tsx` | `parseFiniteOr` honors explicit `0`. |
| UB-029 | Med | `meshExport,ExportVerifyModal` | Full-stack `.ply` + dispose in `finally`. |
| UB-030 | Med | `Scene3DHeightmap,Gradients,App` | Real η propagated; pooled-LOD labeled. |
| UB-031 | Low | `store` | Vault cleared on switch. |
| UB-032 | Low | `LeftExplorer.tsx` | Filter reset to `ALL` on switch. |
| UB-033 | Low | `Scene3DTensorEditor.tsx` | Selection synced to cell/dtype. |
| UB-034 | Low | `colormaps.ts` | `formatNumber(0)` respects digits. |

### B.3.3 Deceptive fallbacks (`US-001`…`US-011`)

| ID | Location | Resolution |
|---|---|---|
| US-001 | `wmapCodec.recordMoEWmap` | Real tiles/stats via `TensorIO`; `runnable_weights=false`. |
| US-002 | `wmapCodec.validate…` | 100% decode; full 64-hex recomputed digests. |
| US-003 | `wmapCodec.recordWmap` | Real slices streamed (no zero tiles). |
| US-004 | `moeEngine.ts` | Rotation deleted; unmeasured = `isMeasured:false`. |
| US-005 | `moeEngine,moeHealthEngine` | PRNG HOPE/κ deleted; empirical kurtosis/cosine. |
| US-006 | `hfProxyCore,moeEngine` | `router_derived` vs `ffn_weight` split; `0.14` gone. |
| US-007 | `moeHealthEngine,hfProxyCore,demoModels` | `0.05/0.06`, byte-RMS, index multipliers removed. |
| US-008 | `moeHealthEngine,evaluator,profile,strategy` | Throws/unavailable; strided reads; no `archGain`/PRNG. |
| US-009 | `hfProxyCore.ts` | Unsampled = deferred, never fabricated headers. |
| US-010 | `neuron3DLayout,Scene3DNeurons` | Hash synapses deleted; honest topology mode. |
| US-011 | `expertStrategy,hfLiveLoader`+panels | `custom_donor`; caps/lock-ins removed; live metadata. |

Drift closed too: flag-bit docs aligned (`0x1/0x2/0x4/0x8`), README rewritten
(`HF_TOKEN`), `Development.md` 38+6=44 types, live-network tests removed,
`remediation.test.ts` added for UB/US/BUG-022 (18 tests).

---

## B.4 Phase 0 — correctness wave (92 → 113 tests)

Second wave after ledgers closed: corner samplers, transposed-router *export*
corruption, toroidal adaptation, amax-only FP4. 21 tests: `phase0-quant` (6),
`phase0-moeEngine` (6), `phase0-health` (4), `phase0-evaluator` (3),
`phase0-profile` (2). Two items honestly have no dedicated test (flagged).

### B.4.1 MSE scale search (`quantCodecs.ts`)

`fp4BlockSse:707`, `searchMXFP4Scale:742`, `searchNVFP4SubblockScale:766` →
`quantizeBlock:789`. Old: `amax/6` only (UE4M3 nearest / E8M0 ceil). New: exact-SSE
candidates — MXFP4 `{base−1,base,base+1}` clamped `[0,254]`; NVFP4 `amax/6`,
`amax/4` four-over-six, `base±1..±4` (deduped, strict `<`, ties keep earlier =
byte-parity load-bearing). Gains vs amax/6: NVFP4 −26.6% Gaussian MSE, MXFP4 −7.3%.
Agent-found zero-scale fix (`:708–717`): zero scale returns `Σv²` so zero blocks
keep code 0. Tests (`phase0-quant`): *NVFP4/MXFP4 never worse than amax/6
(Gaussian+heavy-tailed, 200 blocks, 0 violations)*; *zero block → zero scale byte*;
*single-outlier kept (|decoded|≥3.0)*; *lengths NVFP4 36/64, MXFP4 17/32*.

### B.4.2 Exact-rank prune (`weightMath.ts` + `moeEngine.ts`)

`weightMath.ts:335–354`, `moeEngine.ts:1206–1216`. Old: sampled threshold —
ties pruned all-or-none (25% request pruned 32/64). New: sort `(mag,idx)`, prune
exactly `floor(pct·n)`; `pct≤0` no-op. Tests: `phase0-quant` *applyBulkOp exactly
25% tie-safe* (32 ties→16); `phase0-moeEngine` Fix 1 *exactly floor(30%×n)*
(100→indices 0–29; all-tied 20→6).

### B.4.3 Canonical TIES trim (`moeEngine.ts`)

`mixMatchedMatrix:2751–2794`. Old: opposite-sign damping + `0.72` fudge. New:
single-donor TIES = trim `|donor·rmsScale−target|` to exact-rank top-k%
(threshold+tie-quota), `out=target+α·trimmedDelta`. Tests: **none dedicated** —
exercised via `expertStrategy.test.ts` (`tiesTrimPercent`, `ties_sign_consensus`)
+ `moeEngine.test.ts` transplant. Recorded gap (§B.7).

### B.4.4 Crop/zero-pad adaptation (`moeEngine.ts`)

`adaptOrSpliceExpertBytes:1274` loop `:1331–1342`. Old: modulo-wrap toroidal tile
(2×2→4×4 repeated). New: `r<srcRows∧c<srcCols ? src : 0`, blended. Test: Fix 2
*2x2→4x4 zero-pads instead of tiling* (12 out-of-range cells zero).

### B.4.5 Transposed-router scatter (`moeEngine.ts`)

`buildCompositeSegmentsWithExpertPatches:1368`, detect `:1383–1392`, scatter
`:1400–1403`. Old: contiguous write corrupted rows (gather fixed, export not).
New: per-row 1-element patches at `h·E·elemBytes+e·elemBytes`. Test: Fix 3
*[8,16] column 3 scatters strided* (all 128 cells checked).

### B.4.6 Dense-down true columns (`moeEngine.ts`)

`readTensorColumnWindowFloats:2389–2428`, used `:2615`. Old: first-window rows +
modulo wrap repeated rows. New: all-rows column window (block-aligned, batch 32).
Test: Fix 4 *true columns incl. rows ≥2048* (`HIDDEN=4096`, unique `h·100+k`,
exact equality).

### B.4.7 Coupled sign alignment (`moeEngine.ts`)

`:2704–2721`. Old: gate/up flipped independently, down never. New: one sign per
neuron from combined gate+up dot vs target, applied to gate+up+down together.
Test: Fix 5 (`k<6` flip all; `k≥6` up-dominated → no flip; exact equality ×3 proj).

### B.4.8 Full-byte provenance hash (`moeEngine.ts`)

`:2823–2828`. Old: first 64 KiB only. New: full `sha256(g):sha256(u):sha256(d)`
combined digest. Tests: Fix 5 tail + Fix 5+6 demo (*inkling→qwen … hashes FULL
bytes*, 1,032,192 B/proj; ≠ truncated digest).

### B.4.9 HOPE sampler alignment + overlay-cap bug (`moeHealthEngine.ts`)

`inspectExpertDeepHealth:1070–1268`; decode `:1115–1129`, compare `:1239–1255`.
Old: (1) strided primary vs contiguous sibling heads; (2) agent-found: full-length
overlay primary vs 128 KB-capped siblings → mismatched coordinates. New: both
capped via `prefixBytes` (131072 B) + same sampler/projection. Test
(`phase0-health`): *exact sibling copy twins (cos>0.99)*; baseline must not twin.

### B.4.10 Degenerate router RMS → null (`hfProxyCore.ts`)

`:1394` (`[E,H]`), `:1442` (`[H,E]`): `span≤1e-12 → null`. Old: all-1.0 scores.
Tests (`phase0-health`): degenerate both orientations → null; non-degenerate
scores in [0,1], max exactly 1.0.

### B.4.11 Linspace sampling (evaluator + profile)

`expertEvaluator.ts:343–357`, `expertProfile.ts:269–282`. Old: top-left corner
only (16×32 / 64×48) — edits invisible. New: `round(i·(total−1)/(count−1))` over
full matrix (evaluator origin-rotated), block-aligned span reads. Tests:
`phase0-evaluator` *last-rows detected* (KL 0.00786>0.005, control 0; first-rows
0.010625; self-baseline `maxKL===0`); `phase0-profile` *tail-row edit detected*,
*self aligned*, `RMS` labels.

### B.4.12 Honest docs/labels

`moeEngine.ts:2430–2437,2497–2506`: *"NOT an SVD/Procrustes/CCA solve"* (4-tap
fold is the reality; IDs kept for saved strategies). Tests: none by design
(`phase0-moeEngine.test.ts:25`); guard is Fix 4/5 exact equality.

---

## B.5 Phase 1 — exactness moat (113 → 149 tests)

36 tests: fingerprint (5), certificates (9), patchAlgebra (13), structure (5),
evidence (4). Each delivery below: design exactly as implemented + wiring + tests.

### B.5.1 Layout fingerprint (`layoutFingerprint.ts`)

Two tiers (`:33/:46`): **logical** = `tensorName, archRole, logicalShape,
storageOrder(row-major|gguf-ne|column-major), dtype, quantizationScheme,
blockShape, scaleLayout, transposeState(none|transposed-router|gguf-ne-reversed),
byteLength`; **physical** = logical + `contentSha256`. `computeLogicalFingerprint:169`
(accepts `TensorRecord`; derives length `:152`, gguf-ne via `isReversedShape:145`),
`computePhysicalFingerprint:226`, `describeScaleLayout:89` (NVFP4 `ue4m3-per-16`,
MXFP4 `e8m0-per-32`, K `f16-scale[-min]-per-256`, floats `null`).
**Recomputable contract:** `layoutDigest:264` = SHA-256 over canonical JSON
(`canonicalStringify:235`, sorted keys) *excluding* `contentSha256` — validator
needs manifest fields only. `fingerprintDigest:255` covers full physical object;
`verifyPhysicalFingerprint:282` checks hash+length. `.moex`: entries carry
`fingerprint`+`layoutFingerprint` (`moexCodec.ts:535–538`, stamped `:1480–1508`);
validator `:1055–1148` optional-but-strict (64-hex, no-extra-keys, recompute==stored;
old manifests still validate; tamper fails). Tests (`phase1-fingerprint`):
(a) same layout/different bytes → same layout digest, different content digest;
(b) `[8,16]` vs `[16,8]` differ; (c) Qwen round-trip + tampered digest/layout fail;
(d) single-byte flip detected.

### B.5.2 Quantization certificates (`quantCodecs.ts`)

`BlockQuantCertificate:1351-1363`; `quantizeBlockWithCertificate:1528`;
`encodeFloat32ToTensorBytesWithCertificates:1939`; `buildBlockCertificate:1401`.
**Byte-parity:** same `quantizeBlock`/searches → identical bytes (tested).
Decomposition (JSDoc `:1301–1350` verbatim semantics; SSE sums, `mse=totalSSE/n`):
`totalSSE=Σ(orig−deq)²`; **clip** (FP4: `s>0 ∧ |orig|>6s ∧ |deq|=6s` per group —
MX whole-32, NV per-16; zero scale never clips; others: group-extremum + beyond,
groups 32 Q4_K/Q5_K, 16 Q6_K/Q3_K/Q2_K, else block; `clipEnergy=Σ(deq−orig)²`);
**scaleEnergy** (FP4 only) `max(0,totalSSE−bestCandidateSSE)`, normally 0, ≤1e-12
snapped; **roundEnergy** `max(0,total−clip−scale)` → sum = totalSSE bar clamp.
`scaleValue/Code`: FP4 chosen scale (NV first micro-block); others block `d` from
bytes (`trivialBlockScaleValue:1372`). Surfaced as `· cert MSE … clip N` summary
(`moeEngine.ts:1229–1243`) — summaries only (§B.7). Tests (`phase1-certificates`):
(a) byte-identity incl. partial blocks; scalars→`[]`. (b) mse/maxAbs match round-trip.
(c) `round+clip+scale==SSE` 1e-6. (d) saturation clipCount/Energy>0 at `6s`.
(e) never worse than amax/6. (f) zero→zero. Scale-field decode.

### B.5.3 Patch algebra (`patchAlgebra.ts` + store)

`PatchRecord:45` (range + before/after SHA + copied bytes + `semanticDeps`);
order `(tensor,byteStart,id)`. Semantics (JSDoc `:10–39` normative):
`makePatchRecord:111` (hashes, copies, throws on bad start); `patchesConflict:140`
(same tensor∧overlap∧differs; identical=idempotent; empty never; conservative on
partial overlaps); `mergePatchSets:154` (partition merged/conflicts/idempotent,
intra-batch checked, inputs unmutated); `findSemanticConflicts:186` (non-overlap
shared-tag pairs); `detectOrderHazards:212` (`later.before≠predecessor.after` →
hazard/link). Store: `patchLedgerRef/registerPatches` (`:259–276`) abort-on-conflict
before setters; gated paste (`:2009–2045`) + inject (`:2979`); **unwired**: full-layer
paste (composite segments, `:1958–1959`) + `commitFloatEdit`. Ledger comment
`:255–258`: stale across undo/switch, false-positive possible, journal authoritative.
Tests (`phase1-patchAlgebra`, 13): conflict/idempotent/adjacent/cross-tensor/empty,
record hashing+copy+throw, merge determinism/immutability/intra-batch, semantic
rules, hazard chain (exactly once), disjoint no-chain.

### B.5.4 Structure verifier (`structureVerifier.ts`)

`verifyModelStructure:186` **never throws** (extract-fail → `arch-extraction` error;
dense → `not-an-moe-model` info, `ok:true`). `ok` = no failed **error** check
(`:621`); pass carries nominal severity (`makeCheck:52`); `runCheck:76` catches throws.
8 checks (`:609–618`): `router-expert-count`(err; missing=warn) `:234`;
`topk-sane`(err) `:269`; `projection-shape-triple`(err; missing=warn) `:305`;
`packed-vs-split`(err; mixed=warn) `:372`; `shared-expert-sidecars`(info; warn issues)
`:443`; `router-bias`(warn, deepseek/qwen only) `:483`; `scale-sidecars`(warn) `:525`;
`dtype-consistency`(err; mixed=warn, block-router=err) `:563`.
`summarizeStructureFailures:628` = failed err+warn details. Wiring: toast on load
**only if `!ok`** (`store:425–438`); `ExportVerifyModal:162–167,443–465` banner +
**export disabled when `!ok`** (warnings never block; demo Qwen warns only).
Tests (`phase1-structure`): (a) Qwen ok/128E/48L/8 IDs; (b) Inkling info-note;
(c) remove down→triple fails; (d) router sabotage→err; (e) `expertsUsed=999`→err.

### B.5.5 Evidence labels (`types.ts` + threading)

`EvidenceLabel:651` = `exact|approximate|synthetic|calibration-required`;
`EvidenceTagged:653`; `evidenceLabelDescription:658` (distinct gloss each: bytes-no-
sampling / bytes-via-approximation / assumed probes / needs runtime data).
Assignments: deep-health scan=`exact` (`moeHealthEngine:1440`); findings exact =
Non-Finite/Super-Expert/Zero-Dead/Spectral×4/Quant (`:1283–1336`), synthetic =
Gate↔Up (`:1345`), Dead Channels sine-probe (`:1370`), approximate = HOPE twins
(`:1354/1361`) (rationale `:1271–1275`); router: sidecar→`exact:409`, static prior→
`approximate:359` (H/Gini/N_eff null `:334`), nothing→`calibration-required:324`;
evaluator note `Evidence class: synthetic…` (`expertEvaluator:934`); health-panel
chips. Rule: never upgrade label without changing computation. Tests
(`phase1-evidence`): (a) glosses distinct; (b) scan+findings tagged, Dead synthetic,
Zero exact; (c) no-sidecar≠exact, sidecar=exact; (d) methodology contains marker.

---

## B.6 Test inventory (`src/core/*.test.ts`)

Counts = `test(` per file; verified by running:
`npx tsx --test src/core/*.test.ts` → **149 pass / 0 fail** (~17.4 s), offline.
History: 86 (ledger close) → 92 baseline → +21 Phase 0 → +36 Phase 1 = 149.

| File | Tests | Lines | Covers |
|---|---|---|---|
| `codecs.test.ts` | 23 | 1,115 | ne reversal, IEEE toggles, quant round-trips, blast radius, GGUF invariants+SHA, ST/ONNX/NPY, `.wmap`v1, grad/ablation/SLERP, promotion, 3D layouts, streaming parse, sharded merge, Inkling/Qwen virtual fixtures + exact neurons |
| `expertEvaluator.test.ts` | 6 | 303 | KL/JS props, drift flagging, cross baselines, structural scores, 48L trend, Swap Confidence |
| `expertProfile.test.ts` | 4 | 128 | gaps/drift, self exactness, overlay reflection, donor-slot search |
| `expertStrategy.test.ts` | 5 | 177 | index lists, plan compile, alignment map, 128E scoring, asymmetric ratios |
| `hfProxyCore.test.ts` | 6 | 387 | validators, JSON errors, honest router decode, inference, offline shards, >4E streaming |
| `moeEngine.test.ts` | 10 | 526 | extraction 6,144E, scene data, transforms, bit-exact paste, health, diffs, transplant, `.wmap`v2, presets/gather/`U8`-refusal, no-rotation metrics |
| `moeHealthEngine.test.ts` | 6 | 274 | Gini, spectral, super-weight, FP4 decode±sidecar, overview nulls, deep scans |
| `moex.test.ts` | 9 | 456 | serializer interop, tamper, BUG-001/002/007/008/009/010/011/013/014/015/016/017 regressions |
| `moexCodec.test.ts` | 5 | 318 | 8 families, bit-exact extract, alignment/corruption, injection compat, schema+UB-013 negatives |
| `phase0-evaluator.test.ts` | 3 | 240 | §B.4.11 linspace KL (last/first/self) |
| `phase0-health.test.ts` | 4 | 133 | §B.4.9 HOPE twin; §B.4.10 degenerate null |
| `phase0-moeEngine.test.ts` | 6 | 457 | Fixes 1–6 (prune/crop/scatter/columns/sign/hash) |
| `phase0-profile.test.ts` | 2 | 83 | §B.4.11 linspace profile + RMS labels |
| `phase0-quant.test.ts` | 6 | 277 | §B.4.1 scale search; §B.4.2 bulk prune |
| `phase1-certificates.test.ts` | 9 | 288 | §B.5.2 (a)–(f) + scale fields |
| `phase1-evidence.test.ts` | 4 | 115 | §B.5.5 (a)–(d) |
| `phase1-fingerprint.test.ts` | 5 | 165 | §B.5.1 (a)–(d) + scale-layout map |
| `phase1-patchAlgebra.test.ts` | 13 | 124 | §B.5.3 all semantics |
| `phase1-structure.test.ts` | 5 | 112 | §B.5.4 (a)–(e) |
| `remediation.test.ts` | 18 | 963 | SHA vectors, UB-025 merge, TensorIO throw, BUG-022/UB-002/004/005/006/007/018/019/020/022/026, US-001/002/003, BUG-014/UB-029/034, bounds, 0-d, Q3_K isolation, integrity integration ×3 |

**Total measured: 149 / 149 pass** (74 pre-existing + 18 remediation = 92; +21 +36).

---

## B.7 Known limitations still open

1. **Patch-ledger staleness.** Append-only/in-memory (`store:255–258`): undo/switch
   don't prune → possible false-positive abort. Journal authoritative. *Close:*
   rebuild ledger from journal on undo/switch.
2. **Full-layer paste + `commitFloatEdit` unwired.** Full-layer after-value is
   composite segments (`store:1958–1959`); float edits never ledgered. Gated:
   single-expert paste, `.moex` inject only. *Close:* segment-list records +
   float→range mapping.
3. **Certificates in summaries only.** Folded into `transformExpertBinarySlice`
   summary string (`moeEngine:1229–1243`); not journal fields, not persisted/
   exportable. *Close:* structured journal cert fields.
4. **`moex.ts` duplicate** (~1,100 lines, tests-only, interop-proven). Production is
   `moexCodec.ts`. *Close:* delete + fold tests (Phase 5; do not extend).
5. **Unused deps + names.** `motion`, `@google/genai` unused; package still
   `react-example`; no `test` script, no `package-lock.json` (Bun-only). *Close:*
   remove/rename (Phase 5).
6. **`strict` not enabled.** `tsconfig.json` omits `strict`/`noUnusedLocals`
   (tree passes manual `--strict`; ~8 unused hits). *Close:* enable in Phase 5.
7. **Single-chunk bundle** (~1.92 MB / 534 kB gzip; no splitting in
   `vite.config.ts`; `__dirname` Vite-8 warning). Phase 5 plans splitting +
   `React.lazy`, Playwright smoke, ESLint/CI — none yet.
8. **Load-bearing guards (traps, not bugs):** 4M constant = preview recommendation
   only — explicit counts still required; windowed tensors block promotion/`.npy`;
   `BUG-023` fallback capped 1.5 GB; BE GGUF read-only; packed-`U8` float transforms
   refused. No dedicated tests: TIES trim (§B.4.3), honest comments (§B.4.12).

**Next (`CONTEXT.md §13`):** Phase 2 AIMER/spectral/router-geometry → Phase 3
Re-Basin/Hungarian + BYOT telemetry → Phase 4 126-scale/AdaRound/FWHT → Phase 5
cleanups above. Don't regress §B.4–B.5 invariants (`CONTEXT.md §16`).

*End of Section B.*


---

# Appendix C ? section-C-research.md

# Section C — Research dossier (verified literature, formulas, WeightLab grounding)

## How to read this section
Scope: 20 research items for WeightLab (browser TS, no GPU, no dataset/calibration engine).
Codebase claims were graph-first: `graphify.exe query/def/outline` + GitNexus CLI
(`impact computeLayerRouterHealth` = LOW, direct caller `buildModelHealthOverview`)
before any file read. External claims verified by websearch/webfetch Dec 2026:
llm-compressor docs (AIMER/REAP/HOPE/RAZOR/MoNe fetched), NVIDIA ModelOpt
local-Hessian announcement (fetched), ScaleSearch arXiv (fetched), TIES arXiv
(fetched), vLLM MoNe design doc (fetched).
4-AI tallies (CONTEXT.md §12): DeepSeek bugs 9C/1P; roadmap Qwen 7C/6P,
ChatGPT 5C/8P, Gemini 4C/9P; **0 WRONG**. Item verdicts cite item-specific
dissent only where recorded; otherwise "no item-specific dissent" = covered
by those tallies. `[local demo]` = executed in the Dec-2026 4-AI round, NOT
a literature value — do not quote as paper numbers.
Effort: S=days, M=1-2wk, L=multi-week/Phase-sized. ASCII formulas throughout.

## Summary table
| # | Item | Calibration? | Browser TS? | Effort | Roadmap |
|---|------|--------------|-------------|--------|---------|
| 1 | REAP | Yes (routed activations) | Import-only BYOT | M | Phase 3 |
| 2 | HOPE | Yes (matrix F) | Solver yes, F BYOT | M-L | Phase 3 |
| 3 | AIMER | **No** | **Yes, native** | S-M | **Phase 2 next** |
| 4 | RAZOR | Yes (per-token outputs) | Import-only BYOT | M | Phase 3 |
| 5 | MoNe | Yes (means+fluctuation) | Apply-only BYOT | M | Phase 3 |
| 6 | MESA | Yes, per-domain corpora | Allocator yes, harvest BYOT | M | Phase 3/none |
| 7 | NVFP4 scales | MSE no; local-Hessian yes | 126-sweep yes | S-M | Phase 4 |
| 8 | AdaRound | Yes (layer inputs) | Lite flips, BYOT cov | L | Phase 4 |
| 9 | GPTQ | Yes (H=2XX^T) | Block-local BYOT | L | Phase 4 |
| 10 | Re-Basin/PLeaS/REPAIR | Weight no; activation yes | Weight-only yes | M-L | Phase 3 |
| 11 | Theseus Procrustes | Yes (paired activations) | Import-only BYOT | M | Phase 3 |
| 12 | Hungarian/JV/Sinkhorn | No | Yes (Worker n=896) | S-M | Phase 3 |
| 13 | CKA/HSIC/stitching | Yes (paired activations) | Diagnostic BYOT | M | none |
| 14 | WeightWatcher HT-SR | No (spectra) | Yes, tail-gated | M | Phase 2 |
| 15 | Covariance probes | No (synthetic) | Yes, synthetic-labeled | M | Phase 4/last |
| 16 | Certificates/Merkle/BitX/DAG | No | Yes (Ph1 shipped) | S-M | Ph1 done/5 |
| 17 | FWHT QuaRot/QuIP# | No (random Hadamard) | Yes, KL-gated | M-L | Phase 4 |
| 18 | ConMoE remapping | Distance no; functional yes | Distance yes | M | Phase 3 |
| 19 | Schur Replay/SoScale | Yes (Hessian+GPTQ) | BYOT only | L | Phase 4 |
| 20 | RegMean | Yes Grams / ACTMat est | Yes, imported Grams | M | Phase 3 |

Consensus flagship order (all four AIs, CONTEXT §12): (1) patch algebra +
layout fingerprint → (2) data-free MSE certificates (drop "Hessian") →
(3) AIMER default + HOPE as imported solver → (4) weight-only
Re-Basin/Hungarian (Procrustes activation-gated) → (5) covariance probes
last, labeled synthetic, never as calibration.

## 1. REAP — Router-weighted Expert Activation Pruning
**Formula.** `S_j = (1/|X_j|) Σ_{x∈X_j} g_j(x)·||f_j(x)||₂`, X_j = tokens
routed to j, g = gate weight, f = expert output. Prune **lowest** S_j/layer.
The conditional mean over routed tokens (not global) is load-bearing: it
decouples impact from frequency, protecting rare-but-important specialists.
**Source (verified).** Lasby et al., "REAP the Experts", arXiv:2510.13999,
ICLR 2026 — https://arxiv.org/abs/2510.13999. llm-compressor REAP docs
confirm formula + lowest-pruned:
https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/reap_expert_pruning
**Calibration / token-free impossibility.** Needs per-token gate value AND
live expert output — both functions of input through all preceding layers.
No weight-only reformulation exists. llm-compressor ablation: dataset choice
moves REAP-50 GSM8K by +14.6..17.0pp vs sample count +1.4..3.7pp.
**4-AI verdict.** No item-specific dissent. Repo honesty rule already encodes
this: `analyzeMoEExpertHealth` (`src/core/moeEngine.ts:1964`) is router-z ×
static-RMS labeled "static prior", explicitly NOT REAP (CONTEXT §9).
**Feasibility.** Compute: impossible token-free. Import: trivial —
llm-compressor emits JSON {count, saliency}/layer incl. report-only mode.
**Sketch.** New `src/core/byotTelemetry.ts`: `ReapReport` parser/schema,
tagged `EvidenceLabel 'measured'`. Consumer: optional imported-saliency
column in `computeLayerRouterHealth()` (`src/core/moeHealthEngine.ts:282`);
absent report → unchanged honest null/static-prior. Application only via
journaled `transformExpertBinarySlice` (moeEngine.ts:1094).
**Status: Phase 3 (BYOT). First step:** BYOT REAP type + parser test,
2-layer synthetic fixture; no UI. Effort M.

## 2. HOPE — Higher-Order Pruning of Experts
**Formula.** Per layer F (E×E):
`F_ij = mean_{co-selected} g_i·g_j·||f_i||₂·||f_j||₂`; diag
`F_kk = E[a_k²]`, a=g·||f||. Prune-set:
`min_p pᵀFp s.t. p∈{0,1}^E, Σ p_k=|P|`.
Provably minimizes an upper bound on squared output error; off-diagonals
zeroed → empirically REAP ranking (paper §3.5/Fig S4).
**Solver.** Binary QP NP-hard; llm-compressor: continuous relaxation via
SciPy **SLSQP**, round to |P| largest p (API docs, fetched). TS port:
projected gradient on {0≤p≤1, Σp=|P|} + rounding + swap repair; E≤256 trivial.
**Variance nuance + counterexample (Qwen correction).**
`F_kk=E[a²]` vs squared REAP `(E[a])²`; differ by Var(a)≥0.
Expert A: a≡1 (E[a]=1, E[a²]=1). Expert B: a=0.1 w.p. .9, a=9.1 w.p. .1
(E[a]=1.0, E[a²]=8.29). REAP ties A=B; HOPE-diag ranks B 8.3× → prunes A.
So HOPE does **not** algebraically subsume REAP (docs' "recovers squared
REAP up to variance" is empirical). At 50% pruning HOPE > REAP on agentic
(+6.1pts cited; avg rank 1.58 vs 2.42/5).
**Source (verified).** arXiv:2609.18916 (HTML v3); code github.com/awslabs/HOPE;
llm-compressor HOPE API:
https://docs.vllm.ai/projects/llm-compressor/en/latest/api/llmcompressor/modifiers/pruning/
**4-AI verdict.** Qwen's variance counterexample CORRECT, adopted
(CONTEXT §12). Solver-with-imported-F feasibility agreed.
**Feasibility.** Solver pure TS yes; accumulating F needs routed per-token
outputs — BYOT only (same impossibility as §1).
**Sketch.** `byotTelemetry.ts`: `HopeMatrixReport` (per-layer F Float64 E·E,
symmetry/PSD check via Jacobi eigensolver `computeSymmetricEigenvaluesDesc`,
moeHealthEngine.ts:528). New `src/core/hopeSolver.ts`:
`solveHopePruneSet(F, nPrune)`. Display beside existing weight-space "HOPE
twin cosine" in `inspectExpertDeepHealth()` (moeHealthEngine.ts:1048),
which stays labeled `approximate`.
**Status: Phase 3 (BYOT). First step:** hopeSolver + tests incl. A/B
variance counterexample regression. Effort M (solver) + M (ingest).

## 3. AIMER — calibration-free ranking (direction VERIFIED)
**Formula.** `AIMER(w) = Σ|w| / sqrt(N·Σw²) = mean|w|/RMS(w) ∈ (0,1]`,
w = all expert weights (gate+up+down or fused gate_up+down). =1 iff all |w|
equal; scale-invariant (degree 0 homogeneous).
**Direction — VERIFIED by direct fetch** of
https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/aimer_expert_pruning:
*"As in the paper, the experts with the **highest** scores in each layer are
pruned."* Confirms Qwen's claim; resolves CONTEXT §13 "first verify
direction" gate. Intuition: uniform |w| = no outlier/specialist structure
= most redundant.
**Source.** "AIMER: Calibration-Free Task-Agnostic MoE Pruning",
arXiv:2603.18492 (linked from fetched docs). Impl notes: shard-by-shard
safetensors scoring, no model load; uniform=True default; incomplete
projection set = hard error; matched tensors F16/BF16/F32/F64 only
(packed/FP8 rejected → prune-before-quantize workflow).
**4-AI verdict.** Qwen direction now doc-confirmed. Only scorer of §1-6
honestly computable in WeightLab today.
**Feasibility.** Yes, streaming: Float64 Σ|w|, Σw² per expert via TensorIO
chunks, O(1) RAM, exact full-scan. Quantized: dequantize via
`decodeTensorBytesToFloat32` (quantCodecs.ts:1537, pass explicit counts vs
`MAX_SAFE_DECODED_FLOATS`) / `TensorIO.readFloatsRange` (tensorIO.ts:248);
packed-FP4 U8 via `decodePackedFp4` linking, never scalar-U8 decode.
**Sketch.** New `src/core/aimerScorer.ts` (CONTEXT §13 Phase-2 spec):
`scoreExpertsAimer()` → {layer,expert,score,evidence,coveragePct};
full=`exact`, windowed=`approximate`+coverage. Reuse
`getExpertSliceByteRange` (moeEngine.ts:266), `readExpertProjectionBytes`
(moeEngine.ts:700). UI column in `MoEHealthPanel.tsx` by
`MoELayerRouterHealth` (moeHealthEngine.ts:33), labeled
"AIMER (weight-only)". Later: journaled prune recommendation only.
**Status: Phase 2, first item (NEXT). First step:** aimerScorer core +
tests (scale invariance, highest-pruned order, packed GGUF fixture).
Effort S-M.

## 4. RAZOR — deletion damage, survivor renorm + router refill
**Formula.** Consensus `c(x)=Σ_{i∈S(x)} w_i f_i`; residual `r_j=f_j−c`.
Deleting i promotes top unselected r (pseudo-weight
`w_r = s_r/Σ_S s`), survivors renormalized. Damage (Prop.2, exact at
fixed input): `δ_i(x) = ||w_i r_i − w_r r_r||₂ / (1 − w_i + w_r)`;
aggregate `S_j = sqrt(Σ_t δ_j(t)²/max(n_j,1))` (conditional RMS).
Retain highest. Variants: rcs_loo `w_i||r_i||/(1−w_i)` (no refill),
rcs `w_i||r_i||`.
**Why norms fail (Prop.1).** Outputs (8,3,10) vs (8,3,−10), equal gates:
same norms/gates, least-harmful deletion is #1 in case 1 (shifts ½,2,3/2)
but #2 in case 2 (23/6,4/3,31/6). Direction vs consensus — invisible to
REAP norms — decides damage.
**Source (verified).** Song & Zheng, arXiv:2609.30465 v4 (Sep 2026):
+2.12..5.59pts over REAP, lower reverse-KL in 4/4 settings
(GLM-4.7-Flash, Qwen3.6-35B-A3B, 25/50%). llm-compressor
`RazorPruningModifier` mirrors formulas.
**4-AI verdict.** No dissent; adopted with paper's own caveat: "local
exactness ≠ better joint pruning" (residual criteria less stable than
REAP in Qwen3.6 calibration-budget study, App D.1). Use as reporter.
**Feasibility.** Needs selected + rank-(k+1) promoted expert outputs per
token (forward-only, no grads) — BYOT only; token-free impossible (§1).
**Sketch.** `byotTelemetry.ts`: `RazorReport` (conditional-RMS damage +
criterion tag). MoEHealthPanel: flag REAP-low ∧ RAZOR-high = irreplaceable
specialist warning.
**Status: Phase 3 (BYOT reporting). First step:** BYOT type + fixture
test. Effort M.

## 5. MoNe — novices = mean output, fluctuation saliency
**Formula.** Replace redundant expert by constant novice N_i; router
untouched, no renorm (vLLM: contribution `w_j(x)·N_j`):
`N_i* = argmin_N Σ||E_i(x)−N||² = mean_x E_i(x)` (closed form, unbiased).
Redundancy `φ_i = φ_var(i)·φ_freq(i)`; `φ_var = ||std_tokens(f_i)||₂`
(per-dim std, L2 = fluctuation); llm-compressor
`φ_freq = E_tokens[g_j·1(j∈top-k)]` over ALL tokens (paper form is
conditional on routed tokens: `ΣG·1/Σ1` — rankings differ by factor
N_j/N_all; note which form a report used). Collapse lowest φ; residual
error = fluctuation term itself.
**Source (verified, fetched).** arXiv:2507.00390 (ICLR 2026)
https://arxiv.org/abs/2507.00390; llm-compressor MoNe API:
https://docs.vllm.ai/projects/llm-compressor/en/latest/api/llmcompressor/modifiers/pruning/mone/base/
vLLM design doc: https://docs.vllm.ai/en/latest/design/expert_substitution/
(config `approximate_experts`, one `[hidden]` `approx_value`/expert,
weights never renormalized/redistributed).
**4-AI verdict.** ChatGPT initially couldn't verify existence; Gemini+Qwen
found it (CONTEXT §12) — now certain. No formula dissent.
**Feasibility.** Computing novices token-free = fabrication (prohibited).
*Applying* imported novices is easy: small [hidden] vectors as journaled
overlays via `buildCompositeSegmentsWithExpertPatches` (moeEngine.ts:1368)
+ new constant-broadcast segment kind; `structureVerifier` check (router
width & logical count unchanged). Export format (approx_value in
GGUF/.moex) is a Phase-3 design decision — never emit silently.
**Sketch.** `byotTelemetry.ts`: `MoneReport{novices, phi}`. Phase 3a:
collapse *preview* only (ranking, no mutation).
**Status: Phase 3 (BYOT). First step:** BYOT type + preview report.
Effort M.

## 6. MESA — minimax domain allocation
**Algorithm.** Minimax Expert Score Allocation: harvest per-domain
router-mass matrix (layers×experts per domain); objective
`minimize max_d degradation_d(plan)`; iterate (~15–20 steps): boost scores
of experts serving currently worst-affected domain, re-rank. Targets
worst-case, not average. Regime: **over-dispersed routing** (λ_aux≈0.9,
gpt-oss-20B): near-uniform routing collapses importance signals; PPL stops
predicting accuracy (lowest-PPL prune = worst math). At 25%: smallest
worst-case degradation; REAP-style scoring lost 18pts GPQA where frequency
lost math — no metric dominates.
**Source (verified).** Kapusuzoglu et al., arXiv:2609.04453
https://arxiv.org/abs/2609.04453 (11 benchmarks, gpt-oss-20B + Mixtral).
**Calibration.** Needs multiple **labeled-domain corpora** (paper: 11
benchmark domains; verifier framing "6 domain corpora") — per-domain
harvest. Categorically not token-free/single-corpus.
**4-AI verdict.** Existence: Gemini+Qwen (after ChatGPT non-verify). No
formula dissent.
**Feasibility.** Allocation loop trivial TS; harvest BYOT-only.
**Sketch.** `byotTelemetry.ts`: `DomainRouterMassReport{domains[],
mass[domain][layer][expert]}`. New `src/core/mesaAllocator.ts`: pure
minimax reweighting; prune-plan preview only.
**Status: Phase 3 (BYOT)/none. First step:** allocator + synthetic tests
(GPQA-vs-math fixture), no parser dependency. Effort M.

## 7. NVFP4 scale selection — amax/6, four-over-six, 126-MSE, local-Hessian
**Formats.** HF/ModelOpt: `x = x_e2m1·s_block·s_global`;
`s_global = global_amax/(448·6)`; `s_block=(block_amax/6)/s_global` as
E4M3 per 16. **GGUF NVFP4 here has NO global**: 64 weights = 4×UE4M3
(16 each) + 32B nibbles; baseline `roundUE4M3(amax/6)`. "amax/6" correct
locally, incomplete for HF (CONTEXT §12).
**Four-over-six** (Cook et al. arXiv:2512.02010): E2M1 gap widest near 6
(…,4,6); scaling block max→4 represents ~75%-of-max values exactly.
Quantize twice (→6, →4), keep better. ModelOpt Qwen3.5-9B avg-drop:
4/6 4.75 vs max 5.10.
**ModelOpt MSE 126-sweep (fetched).** All 126 positive finite E4M3
candidates (`valid/448`), per-block argmin weight-MSE; fused Triton
`nvfp4_fp8_scale_sweep`. Avg-drop 3.87.
**ScaleSearch (fetched).** Gupta et al. arXiv:2605.12464 (MLSys'26):
offsets in code space `s^(f)=reinterpret(int8(s)+f)`, window search
minimizing block SSE (Alg.1). Abstract: **27% MSE cut**; +15pts MATH500
(Qwen3-8B). [local demo] Qwen execution: −27% Gaussian / −36% heavy-tail —
headline consistent; −36% is local, not paper text.
**Local-Hessian (ModelOpt 2026-09-09, fetched).** Minimize OUTPUT error:
`E(s)=||ΔW X||²_F = tr(Δ(XXᵀ)Δᵀ)`, Δ=Q(W,s)−W; per 16-block
`E_b(s_b)=Δ_b(X_bX_bᵀ)Δ_bᵀ` (16×16 H_b shared across rows). Joint search
M^(Cin/16) intractable ⇒ **block-diagonal approx**: block errors
independent, cross-block Δ interactions ignored; sweep 126/block. Needs
calibration X. Qwen3.5-9B avg-drop: LH 3.10 (best), LH+GPTQ 2.94 — but
LH+GPTQ *worse* than LH on Qwen3.8-27B (shipped LH-only): model-dependent.
"Grid alignment alone doesn't explain gains."
**Sources.** https://nvidia.github.io/Model-Optimizer/announcements/20260909-local-hessian.html ;
https://arxiv.org/abs/2605.12464 ; https://arxiv.org/abs/2512.02010 ;
TE docs for s_global formula.
**4-AI verdict.** Qwen ScaleSearch execution + GGUF-no-global correction
agreed; no formula dissent.
**Repo state/feasibility.** Already fast tier: `searchNVFP4SubblockScale`
(quantCodecs.ts:766) = 9 candidates (amax/6, amax/4, ±1..±4), strict-`<`
ties; `searchMXFP4Scale` (ts:742) ±1 E8M0; `fp4BlockSse` (ts:707)
double-precision. Certificates rerun shared search
(`buildBlockCertificate` ts:1401). 126-tier = widen candidate loop over
codes 1..127, deterministic, no calibration. Local-Hessian needs BYOT
H_b (256 floats/cin-block group — small).
**Sketch.** Phase 4: `searchNVFP4SubblockScaleExhaustive` quality tier in
`quantizeBlock` (ts:789) + `encodeFloat32ToTensorBytesWithCertificates`
(ts:1939); keep 9-cand fast mode, byte-parity tests pin both. BYOT:
`localHessianScaleSearch` scoring ΔᵀH_bΔ; certificate field + "BYOT
covariance" badge, never plain-MSE-as-Hessian.
**Status: Phase 4. First step:** exhaustive tier + test (SSE ≤ fast;
byte-identical when optima coincide). Effort S (126) / M (BYOT).

## 8. AdaRound — sigmoid relaxation + anneal; white-noise degeneracy
**Objective (Nagel et al. ICML'20).** `min_V ||Wx−W̃x||²_F + λ·f_reg(V)`;
`W̃=s·clip(⌊W/s⌋+h(V),n,p)`; `h=clip(σ(V)(ζ−γ)+γ,0,1)` (rectified sigmoid
= per-weight round-up bit); `f_reg=Σ(1−|2h−1|^β)`, β annealed ↑ forcing
h→{0,1}. From Taylor/QUBO task-loss approx → layerwise local MSE.
**Degeneracy proof.** White-noise probes E[xxᵀ]=I ⇒
`E||ΔWx||² = tr(ΔW·ΔWᵀ) = ||ΔW||²_F` — separable per weight ⇒ optimum =
RTN exactly. AdaRound on white noise can only reproduce RTN at huge cost.
[local demo] 4-AI execution confirmed =RTN; with *wrong* covariance
(scrambled H) optimized rounding scored **worse than RTN** on true-input
SSE (exact % in verifier transcripts, not repo — quote qualitatively).
**Source (verified).** PMLR 119:7197-7206,
https://proceedings.mlr.press/v119/nagel20a.html (arXiv:2004.10568).
**4-AI verdict.** Consensus: value = covariance quality only; synthetic
probes ⇒ RTN-or-worse (flagship order #5).
**Feasibility.** Full annealed Adam in TS: L + pointless without true
inputs. Lite: greedy single-flip descent on user-*edited* blocks only
(256–4096 wts), score ΔᵀHΔ with imported H/diag(H), O(block)/flip.
**Sketch.** `quantCodecs.ts`: `greedyFlipRefineBlock(orig,codes,scale,H)`
from `patchQuantBlockSingleCellFloat` (ts:2403) paths; certificate records
flips + covariance source; badge required
(`measured|BYOT|synthetic|none`), refuse at `none`.
**Status: Phase 4 (lite). First step:** flip core + test asserting
white-noise identity (H=I ⇒ RTN bytes). Effort M lite / L full.

## 9. GPTQ — OBS update, Cholesky, damping, cost wall
**Algorithm (Frantar et al. ICLR'23).** H=2XXᵀ (factor inert). Quantize
column p, error err_p; compensate free columns
`δ_rest = −err_p·[H⁻¹]_{p,rest}/[H⁻¹]_{pp}` (OBS). Iterated H⁻¹
row-deletion = Cholesky(H⁻¹) precomputed once (stable production form).
Damping H+=λI, λ=0.01·mean(diag H).
**Cost (computed).** Cholesky O(d³/3) + H storage d²: d=4096 ⇒ 2.3e10
flops, 67MB f32/134MB f64 for H alone, accumulation O(N·d²); d=8192 ⇒
1.8e11 flops, 268MB f32. Browser TS zero-RAM doctrine: full-width
infeasible; 128-col block-local feasible.
**Limits.** White noise ⇒ H∝I ⇒ update 0 ⇒ RTN (same identity §8).
[local demo] Qwen: −2.6% SSE vs RTN with informative covariance — gain is
covariance information, not algorithm. ModelOpt corroborates value +
model-dependence (§7: LH+GPTQ 2.94 on 9B, worse on 27B).
**Source (verified).** arXiv:2210.17323 https://arxiv.org/abs/2210.17323
**4-AI verdict.** BYOT-only, block-local, never synthetic-as-calibration.
Schur Replay (§19) exists because naive block scoring misestimates error.
**Sketch.** New `src/core/blockHessianQuant.ts`: 128-col block GPTQ with
imported H_b (BYOT) or ACTMat-est. H (§15, labeled), hook
`quantizeBlockWithCertificateAt` (quantCodecs.ts:1507); Worker if needed.
**Status: Phase 4 (BYOT). First step:** block core + H=I⇒RTN-bytes test.
Effort L.

## 10. Git Re-Basin / PLeaS / REPAIR
**Formulas.** Activation matching (separable LAP/layer):
`P_l=argmin_P Σ||Zᴬ−PZᴮ||² = argmax <P, Zᴬ(Zᴮ)ᵀ>_F`.
Weight matching (data-free):
`max_π Σ_l <Wᴬ_l, P_l Wᴮ_l P_{l−1}ᵀ>` (SOBLAP NP-hard; coordinate
descent, each step LAP §12); permuted `W'=P_lWᴮ_lP_{l−1}ᵀ, b'=P_lb` —
function preserved exactly.
**Transformer constraints.** Safe: FFN-intermediate perm (gate/up rows +
down cols), expert-slot perm, head perm (Q,K,V,O jointly). Forbidden/
unsafe: GQA — no Q-head perm across KV groups; RoPE — head-dim perms must
respect rotary pairs (2i,2i+1) per frequency; residual dim — one global
perm across embedding/all linears/norms/lm_head ⇒ effectively identity
cross-model. Naive per-tensor LAPs silently violate these; encode the
allowed group by construction.
**PLeaS** (Nasery et al. CVPR'25): partial matching — merge only k_i
closest pairs/layer, keep rest separate (merged width free) — then
layerwise least-squares merged weights fitting permuted activations.
PLeaS-Weight: weight-matching perms (data-free), data only for LS.
**REPAIR note** (Jordan et al.): interpolated nets suffer variance
collapse; rescale preactivations/recompute norm stats post-merge (60–100%
barrier cut reported). LLM analogue: no BN stats ⇒ check activation-RMS
drift (evaluator, synthetic-labeled, or BYOT) and flag, never auto-fix.
**Sources (verified).** arXiv:2209.04836 (ICLR'23); arXiv:2407.02447
(CVPR'25); arXiv:2211.08403.
**4-AI verdict.** Flagship #4 agrees: weight-only first, activation-gated
Procrustes. Repo check: `transplantCrossArchExpert` (moeEngine.ts:2513)
id `coupled_svd_procrustes` is really stride-fold+coupled-sign+RMS
(honestly commented ts:2502) — new method ids required.
**Feasibility.** Weight matching pure TS (cost-matrix build dominates);
activation matching BYOT.
**Sketch.** New `src/core/rebasinMatch.ts`: expert-slot LAP (E≤256) +
FFN-neuron matching (Worker); perm group = FFN-intermediate + expert
slots in v1. Wire alt mode into `findBestMatchingDonorSlot`
(expertProfile.ts:911), id `rebasin_weight`.
**Status: Phase 3. First step:** expert-slot matching + §12 solver,
permuted-fixture recovery test. Effort M-L.

## 11. Theseus — rectangular Procrustes task-vector transport
**Formulas (Rinaldi et al. ICML'26).** Row convention H_B≈H_A·T:
`min_T ||H_A T−H_B||²_F s.t. TTᵀ=I` (semi-orthogonal: orthonormal ROWS,
T∈R^{d_A×d_B}); C=H_AᵀH_B=UΣVᵀ ⇒ **T=UVᵀ**. Transport:
**`τ_B = T_out·τ_A·T_inᵀ`**. Orientation is load-bearing — transposing
either map breaks it; pin in types/tests.
**Transported object.** Task UPDATE τ_A=θ_A^ft−θ_A, *not* base weights:
θ_B+α·τ_B. Pseudo-inverse transport blows up (paper ablation norm err
6.3e4 vs Theseus exact). **Norm preservation:** orthonormal rows ⇒
`||τ_B||_F=||τ_A||_F` exactly (paper proof). [local demo] verified
2e-14/1e-14 (f64 rounding). Correction: TTᵀ=I means wide T has
orthonormal rows (isometric embedding when d_B>d_A); TᵀT=I_{d_B} false.
**Source (verified).** arXiv:2602.12952 https://arxiv.org/abs/2602.12952
(Eqs 5–7, 10).
**Feasibility.** Needs paired activations on identical inputs:
BYOT-categorical. TS SVD of C needed (Jacobi eigensolver
`computeSymmetricEigenvaluesDesc` moeHealthEngine.ts:528 exists; polar
route care for ill-conditioned cross-covariances).
**Sketch.** New `src/core/theseusTransport.ts`:
`transportTaskVector(τA, HinA,HinB,HoutA,HoutB)` → τB + norm residual;
throws without activations. Id `theseus_transport`, distinct from
base-weight splice in `transplantCrossArchExpert` (moeEngine.ts:2513).
**Status: Phase 3 (activation-gated). First step:** core + round-trip
test (||τB||=||τA|| to 1e-12; refusal test). Effort M.

## 12. Hungarian/JV at n=896; Sinkhorn alternative
**Complexity.** O(n³) both (Hungarian shortest-augmenting-path; JV 1987
smaller constant via column reduction+augmentation, ~0.52× Hungarian
@n=1000 couplr bench; textbook O(n⁴) obsolete). n=896 ⇒ n³=**7.19e8
≈720M ops** solve-only; cost-matrix build (896² dot products at neuron
level) dominates. JS timing verified: hungarian-on3 README — 1000×1000
≈**2s** O(n³) vs ~26s O(n⁴) JS. Expert E≤256: 1.7e7 ops, ms-scale.
**Sinkhorn.** Entropic OT:
`P_ε=argmin <P,C>−εH(P)=diag(u)exp(−C/ε)diag(v)`, iterations O(n²),
total Õ(n²/ε²) (Altschuler'17/Lin'22). Soft doubly-stochastic ≠
permutation: needs argmax+repair rounding. Log-domain numerics (exp
underflow). Use Sinkhorn for differentiable/partial scores, JV for final
hard perm.
**Sources.** JV doi:10.1007/BF02278710; JS: github.com/mattkrick/hungarian-on3
(~2s@1000² ✓), github.com/Fil/lap-jv (its "O(n²)" = average-case marketing;
worst O(n³)); Sinkhorn arXiv:1706.00292.
**4-AI verdict.** Expert-level main-thread OK; n≈896 Worker-only. No dissent.
**Sketch.** New `src/core/linearAssignment.ts`: JV + Hungarian fallback,
Float64Array costs, dummy-pad rectangular, deterministic ties.
`src/core/assignmentWorker.ts` wrapper for n≥512. Consumed by §10.
**Status: Phase 3 (with §10). First step:** JV + brute-force correctness
n≤8 + n=256 timing smoke. Effort S-M.

## 13. CKA / debiased HSIC / stitching
**Formulas.** Centered X,Y (H=I−11ᵀ/n):
`CKA=||YᵀX||²_F/(||XᵀX||_F||YᵀY||_F) = HSIC(K,L)/√(HSIC(K,K)HSIC(L,L))`,
K=XXᵀ. Invariant: orthogonal + isotropic scale. NOT general-linear.
Widths may differ, n must match. **Debiased HSIC1 (Song'12):**
zero-diagonals K̃,L̃;
`HSIC1=1/(n(n−3))[tr(K̃L̃)+(1ᵀK̃1)(1ᵀL̃1)/((n−1)(n−2)) − 2/(n−2)·1ᵀK̃L̃1]`
— U-statistic, **can go negative**; minibatch CKA averages HSIC1
(batch-size independent). [local demo] independent reps floor ≈0.21 at
demo n — always report n+estimator.
**Stitching** (Lenc&Vedaldi'15; Bansal'21): trainable stitcher s:
B_top∘s∘A_bottom; penalty L(stitched)−L(B). Catches what CKA can't.
**Why similarity≠transplant validity.** CKA symmetric/basis-free/
downstream-blind: CKA≈1 yet transplant fails because the ignored
orthogonal freedom is exactly what downstream weights/norms/RoPE/scales
are *not* invariant to; scale/offset compatibility unmeasured. Repo
probes (`evaluateLayerExpertsKL` expertEvaluator.ts:598,
`runProbeSwiGLU` ts:200) are synthetic-labeled; CKA inherits that + this
caveat. Never gate transplant on CKA alone.
**Sources.** Kornblith arXiv:1905.00414; Song'12 via Kornblith/repsim;
Bansal NeurIPS'21 PDF.
**Feasibility.** Paired activations required: BYOT diagnostic only.
Cost O(n·d1·d2).
**Sketch.** `byotTelemetry.ts`: `linearCka`+`hsic1Debiased` returning
{value,n,estimator,noiseFloorWarn}; panel display only with BYOT data,
badge "similarity ≠ transplant validity".
**Status: none (diagnostic). First step:** pure cka core + tests
(identity=1, indep≈0, debiased<0 possible). Effort M.

## 14. WeightWatcher HT-SR — PLfit, tail gates, arXiv:2611.15621 critique
**Method.** X=WᵀW/N; ESD ρ(λ); tail ρ~λ^−α on [λmin,λmax]. PLfit: xmin
minimizing KS distance D_KS; Hill MLE
`α̂=1+n_tail/Σ_{λ≥xmin}ln(λ/xmin)`. Bands: α∈[2,4] fat-tail well-trained
(ideal≈2), [4,6] weak, >6 random-like, <2 very-heavy/overfit. WW default
`min_evals=50` (verified GitHub README: layers below skipped).
**Spread.** Hill sd≈(α−1)/√n_tail. [local demo] α=3: n=16 sd0.57
CI[2.40,4.19]; n=100 sd0.21 (theory 0.50/0.20 — matches). Below ~50 tail
eigenvalues: report "insufficient tail" with n/xmin/KS/CI, never bare α
(Phase-2 spec).
**Critique (verified exists).** Mason-Williams et al., arXiv:2611.15621,
NeurIPS'26 Neg.Results: re-randomizing functionally-inert ("robust")
layers gives function-preserving reparametrisations with arbitrary RMT
metrics ⇒ α-type metrics lack function-preserving invariance;
generalization links partly spurious/init-dependent. Cap presentation:
descriptive stats of *this parameterization*, never quality verdicts
(repo already labels spectral heuristic,
`computeSpectralMetricsFromMatrix` moeHealthEngine.ts:584).
**Sources.** Martin&Mahoney JMLR'21 + NatureComm 12:4122 (PMC8257709);
github.com/CalculatedContent/WeightWatcher; https://arxiv.org/abs/2611.15621
**Feasibility.** Weight-only yes; avoid forming WᵀW at d=8192 —
randomized power iteration (Phase-2: stable rank ‖W‖²_F/‖W‖²₂ seeded) +
exact Jacobi spectra only for small blocks.
**Sketch.** Extend `computeSpectralMetricsFromMatrix` (ts:584)/
`computeDistStats` (ts:864): `plFitTail(eigs)→{alpha,xmin,nTail,ks,ci95}|
{insufficient,nTail}`, gate nTail≥50; UI carries 2611.15621 caveat.
**Status: Phase 2 (gated α). First step:** plFitTail + synthetic-PL
recovery tests n=16 (wide CI) vs n=200. Effort M.

## 15. Covariance-matched probes — DP-KFC, ACTMat, failure modes
**DP-KFC (verified).** Molina Van den Bosch et al. ICML'26,
arXiv:2605.13418: FIM = architectural sensitivity (structured
synthetic-noise probes) × input correlations (frequency stats); KFAC from
probes matches private-data preconditioners; mismatched public data −4.8%.
Admission baked in: spectral decay invoked as universality — per-layer
failures expected.
**ACTMat (verified).** Abdel Hameed et al. COLM'26, arXiv:2604.01329:
`C_t≈Δ_tᵀΔ_t` from task vectors Δ=W^ft−W_base; RegMean-form merge (§20)
data-free. Error decomposition: (i) cross terms (ii) activation–gradient
correlation (iii) covariance drift; angular error bound empirically
tight. T5-Large 79.8 vs RegMean(data) 80.8 vs Iso-C 57.7. Only estimator
here tied to real deltas, not noise.
**Failure modes (4-AI round).** κ(H)>~200: outlier dirs dominate scores.
Routing collapse: probes ignore router; rare-expert covariances invented.
Depth drift: layerwise-independence ignores quantized l changing l+1
inputs. [Verifier scores] Qwen/Gemini: synthetic probes survive *only*
synthetic-labeled, never as calibration; numeric scores in transcripts,
not repo (qualitative consensus #5 in §12 is the in-repo record).
**Feasibility.** Probes easy (`runProbeSwiGLU` ts:200,
`buildDeterministicProbeInputs` ts:178) but degeneracy §8/§9 caps value:
architecture geometry only.
**Sketch.** `src/core/probeCovariance.ts`: diag/block H from seeded
probes, stamped `evidence:'synthetic'`, blocked from Hessian claims.
ACTMat: `actmatGram(Δ)` in new `linearAlgebra.ts` feeding §20/§9 as
`evidence:'estimated'` + error-source disclosure.
**Status:** ACTMat Phase 3; probes Phase 4/last. **First step:**
actmatGram + RegMean-form test. Effort M.

## 16. Certificates / Merkle / fingerprints / patch algebra — prior art
**Shipped Phase 1.** `layoutFingerprint.ts`: `computeLogicalFingerprint`
ts:169, `computePhysicalFingerprint` ts:226, `layoutDigest` ts:264
(validator-recomputable; `.moex` entries carry both, moexCodec).
`BlockQuantCertificate` quantCodecs.ts:1351 + `buildBlockCertificate`
ts:1401 + `encodeFloat32ToTensorBytesWithCertificates` ts:1939
(MSE/maxErr/clip + round/clip/scale energies). `patchAlgebra.ts`:
`patchesConflict` ts:140, `mergePatchSets` ts:154, `detectOrderHazards`
ts:212 (store ledger conflict-abort; journal authoritative).
`structureVerifier.ts`: `verifyModelStructure` ts:186 (8 checks; export
blocked on errors).
**Prior art (verified).** HF Xet: content-defined chunking (GearHash),
xorbs, term lists (hash+range) — inserts dedup-clean;
https://huggingface.co/docs/xet/file-reconstruction. ZipLLM BitX
(NSDI'26, arXiv:2505.06252): tensor dedup + XOR(ft,base) split
sign/exp/mantissa streams + zstd (XOR > numeric delta: similar floats
differ in few bits; numeric diff re-randomizes exponents); 54% over
3048 models/43.19TB. MergeKit (arXiv:2403.13257): YAML→DAG of Task
instances, working-set-minimal out-of-core; `mergekit-multi` pipelines.
**Fingerprint basis.** safetensors/GGUF headers deterministically encode
layout (dtype/shape/offsets) ⇒ logical fingerprint without payload;
physical binds full SHA-256 (Phase-0: prefix-only hashing fixed,
`combinedSha256` full bytes).
**MLX anecdote (verified).** ml-explore/mlx#2962: signed E4M3
(bias7,max448) used for NVFP4 scales vs unsigned UE4M3 (max61440) — 137×
range loss, PTX-incompatible. Repo guard: GGUF path uses
`ue4m3ToF32/f32ToUe4m3` (quantCodecs.ts:138/151) + zero-scale-byte fix;
signed F8_E4M3 (ts:81/92) is a *different* dtype, never shared decoder.
**Gaps.** Merkle root over block certificates (pairwise sha256 via
sha256.ts streaming) stored in journal summaries — tamper-evident export
(S, Phase 5). BitX XOR-delta option for `.wmap` v2 patch bundles vs base
referenced by layoutDigest (M, Phase 3). MergeKit-style DAG view of
patch order hazards (S-M).
**Status: Phase 1 done; Merkle/BitX Ph3/5. First step:** Merkle root in
certificates API return + test.

## 17. FWHT incoherence rotations — QuaRot/QuIP#
**Formula.** Randomized Hadamard R=H·diag(s)/√d, s∈{±1}^d seeded; FWHT
O(d·log d) adds only. Incoherence: μ-minimal when
max|W|≤μ||W||_F/√(mn); rotations UWVᵀ spread outlier mass (QuIP
lineage). QuaRot: *offline-fused* R1/R2 (residual + head rotations
absorbed into adjacent linears/norms) + *online* Hadamard where fusion
crosses nonlinearity (before down_proj: SwiGLU elementwise product
blocks fusion).
**Fusion correctness (expert).** Rotating intermediate dim: gate/up
CANNOT both absorb R pre-activation (SiLU(gx)⊙(ux) doesn't commute with
Hadamard); valid patterns: (i) hidden-dim residual rotation into
gate/up/down jointly; (ii) online R on down-input. Signed-permutation
only for pre-activation. Wrong fusion = silent function change ⇒
KL-validate (§13 probes) + certificates every time.
**Sources (verified).** QuaRot arXiv:2404.00456 NeurIPS'24 (99% zero-shot
@4bit W4A4KV4 LLaMA2-70B; RTN lossless 6/8bit claims); QuIP# PMLR235
(RHT + E8-lattice VQ, weight-only); llm-compressor transform docs
(block-128 Hadamard).
**4-AI verdict.** Gemini proposed; consensus: Phase-4 experiment
KL-gated before/after, no blind rollout.
**Feasibility.** FWHT trivial TS; surgery across 8 moexCodec families +
packed-expert re-encode is the work. Calibration-free (seeded signs).
**Sketch.** New `src/core/hadamard.ts`: `fwhtInplace(arr, seed)`, pow2
guards (no silent padding). Experiment: rotate one expert's down-input
basis, KL A/B via `evaluateLayerExpertsKL` (expertEvaluator.ts:598);
promote only within pre-registered KL threshold.
**Status: Phase 4 experiment. First step:** fwht + orthogonality/
involution tests + single-expert KL A/B. Effort M-L.

## 18. ConMoE — parameter-distance slot remapping
**Formulas (v1 App.B.1).**
`δ_m(e,e')=2||W_m^e−W_m^e'||_F/(||W_m^e||_F+||W_m^e'||_F+2ε)` per
projection m∈{gate,up,down}; `d(e,e')=mean_m δ_m`. v2 reframe: (pool
construction) + (assignment map slots→prototypes) as *separate*
decisions; proximity is proxy, assignment optimized vs router-conditioned
functional objective (+1.82pts@50% retention, +0.35@75% from assignment
alone). Remapping-only most stable ablation.
**Source (verified).** Yao et al. arXiv:2605.29350 (v1 "Prototype
Reassignment" May'26; v2 Oct'26) https://arxiv.org/abs/2605.29350 —
Gemini's suggestion, confirmed.
**Feasibility.** Distance version fully weight-only/streamed. Remap =
"slot e := bytes of prototype p" fits overlay machinery
(`buildCompositeSegmentsWithExpertPatches` moeEngine.ts:1368) as
reference segments — no copy/fusion, provenance via journal+
layoutFingerprint. Functional version BYOT.
**Sketch.** `expertEvaluator.ts`: `expertParameterDistance` (linspace
rows ts:347ff, identical coords both experts — Phase-0 rule; exact
full-scan via TensorIO option). `expertProfile.ts`: ConMoE mode in
`findBestMatchingDonorSlot` (ts:911) → remap table preview, apply via
clipboard path (journaled, patchAlgebra-checked).
**Status: Phase 3. First step:** distance fn + preview on demo twin
experts. Effort M.

## 19. Schur Replay / SoScale — both VERIFIED EXIST
**Schur Replay** (Ding et al. arXiv:2609.36654 Sep'26): local-Hessian's
block-independence is wrong under GPTQ (sequential updates). Replay GPTQ
recurrence per candidate scale + score by conditional Schur complement
δᵀS_Gδ (h=4→10 cands, J=3 rounds, 1% damping). Recovery 99.35%/100.84%
(Qwen3.5-397B/Llama-3.3-70B) vs ScaleSweep 97.28/99.03; ablations
−90/−15/−115 answers (scoring/replay/both). Independent GPTQModel gate
Qwen3-0.6B: relMSE 1.44e-2→1.08e-2, PPL 19.56→19.10 @~1.1× time.
https://arxiv.org/abs/2609.36654
**SoScale** (Zhao et al. arXiv:2611.16426 Nov'26): Hessian-weighted
legal scale-code search + GPTQ recovery across MXFP4/NVFP4/HiF4
(98.99–99.20% BF16 preserved NVFP4 Qwen3). Ablation: recovery helps only
with Hessian-aware selection, not plain MSE.
https://arxiv.org/abs/2611.16426
**4-AI verdict.** Qwen-introduced; ids unconfirmed then — **now both
verified**. Correction to independent-block scoring agreed.
**Feasibility.** Hessian+GPTQ ⇒ BYOT Phase-4 (§9 infra). Data-free
takeaway: current 126-tier (§7) inherits surrogate error — certificates
must say so.
**Sketch.** In §9 `blockHessianQuant.ts`: replayed conditional scoring
behind BYOT badge. Now: docstring caveat in `searchNVFP4SubblockScale`
(quantCodecs.ts:760) that block-MSE is a surrogate.
**Status: Phase 4 (BYOT). First step:** docstring caveat only. Effort L.

## 20. RegMean — closed-form merging from Grams
**Formula (Jin et al. ICLR'23).**
`W* = (Σ_i G_i/N_i)⁻¹ (Σ_i (G_i/N_i)W_i)`, G_i=Z_iᵀZ_i layer-input Grams
(row conv.; transpose for column conv.). 1/N_i = equal dataset weight.
Off-diagonals shrunk ×(0,1) (0.9 in follow-ups) for conditioning. Exact
normal-equations solve; needs Grams only, not data. Size: d=1024→4MB
f32, d=4096→67MB ⇒ CONTEXT "<5MB sidecar" implies quantized/block Grams
— schema must state which.
**Source (verified).** arXiv:2212.09849 https://arxiv.org/abs/2212.09849
(Eq.2 + App.A regularizer). ACTMat §15 = estimated-Gram RegMean.
**Repo state (two traps).** `mergeTensorArrays` (weightMath.ts:642)
'ties' branch (ts:661) is single-donor heuristic + 0.35 sign-conflict
damp — NOT canonical TIES (trim→elect-sign-by-Σ|·|→disjoint-mean/
|elected|, Yadav arXiv:2306.01708 fetched; canonical version lives in
moeEngine transplant `ties_sign_consensus` ts:2756). Document both;
add canonical multi-task TIES separately.
**Feasibility.** SPD solve O(d³/3) (d≤2048 fine, Worker/blockwise
beyond — §9 wall). ACTMat Grams computable in-browser from base+ft pair.
**Sketch.** New `src/core/linearAlgebra.ts`: `choleskySolveSPD`,
`gramFromActivations` (BYOT), `actmatGram`. `weightMath.ts`: `regmean`
merge taking Grams (new API; old signature pinned by tests) + canonical
`tiesMerge(τ[],density)`.
**Status: Phase 3 (BYOT/ACTMat). First step:** linearAlgebra core +
tests (K=1 identity; G_i∝I ⇒ simple average). Effort M.

## Appendix A — Verification ledger
**Fetched/verified online:** llm-compressor AIMER (highest-pruned ✓)/
REAP/HOPE/RAZOR/MoNe pages+API; ModelOpt local-Hessian announcement
(E_b, 126, tables) + TE s_global; ScaleSearch arXiv:2605.12464; TIES
arXiv:2306.01708; 4/6 arXiv:2512.02010; MoNe arXiv:2507.00390 + vLLM
expert_substitution; MESA arXiv:2609.04453; RAZOR arXiv:2609.30465;
HOPE arXiv:2609.18916; REAP arXiv:2510.13999; AdaRound PMLR119; GPTQ
arXiv:2210.17323; Re-Basin arXiv:2209.04836; PLeaS arXiv:2407.02447;
REPAIR arXiv:2211.08403; Theseus arXiv:2602.12952; hungarian-on3
(~2s@1000² ✓); CKA arXiv:1905.00414 + Song HSIC1; Bansal stitching
NeurIPS'21; WeightWatcher GH (min_evals=50 ✓) + NatureComm'21; critique
arXiv:2611.15621 ✓exists; DP-KFC arXiv:2605.13418; ACTMat
arXiv:2604.01329; ZipLLM arXiv:2505.06252/NSDI'26; HF Xet docs;
MergeKit arXiv:2403.13257; MLX#2962 (137× ✓); QuaRot arXiv:2404.00456;
QuIP# PMLR235; ConMoE arXiv:2605.29350 ✓; Schur arXiv:2609.36654 ✓;
SoScale arXiv:2611.16426 ✓; RegMean arXiv:2212.09849.
**Local-demo only (not re-verified online; don't cite as literature):**
GPTQ −2.6% SSE; AdaRound wrong-cov harm magnitude; CKA floor 0.21;
Theseus 2e-14/1e-14; Hill spreads (match (α−1)/√n theory); ScaleSearch
−36% heavy-tail (paper headline −27%); Qwen/Gemini numeric probe
"survival scores" (only qualitative consensus in-repo).

## Appendix B — Cross-cutting unlock: BYOT telemetry schema
Items 1,2,4,5,6,9,11,13,19,20 + Hessian half of 7 reduce to ONE
primitive: small schema-validated sidecars from an external
GPU/calibration run {imatrix/Gram blocks, REAP saliency, HOPE F, RAZOR
damage, MoNe means+φ, domain router-mass, local-Hessian H_b, sampled
paired activations}. Constraints: `measured` label only with provenance
{tool, dataset id, n samples, hash}; size budget stated (E-floats fine;
Grams need quant/compression note); parser `src/core/byotTelemetry.ts`
never throws on load (structureVerifier precedent: report, degrade to
honest null like router health today). Highest-leverage Phase-3
artifact — every Phase-3/4 item plugs into it.


---

# Appendix D ? section-D-operations.md

﻿# Section D — Operations Playbook (WeightLab)

> Scope: machine, shell, servers, graphs, MCP servers, subagent/browser workflows,
> config, restart procedures, and troubleshooting for this repo on this Windows machine.
> Audience: a fresh OpenCode session or a new model that has read `AGENTS.md` + `CONTEXT.md`
> and must now *operate* the project without re-deriving tooling facts.
> Rule of this section: every command below was grounded by running its `--help`
> (or `--version`/`list`/`status`) on 2026-12-09 — see the verification appendix (§10).
> If a command here disagrees with a live `--help`, trust the live `--help` and fix this file.

```text
Repo root:        C:\Users\rajwa\Downloads\weightsmith (2)
This file:        context-sections\section-D-operations.md
Parent context:   CONTEXT.md (§2 run/verify, §14 tooling, §15 OpenCode, §17 quirks, §18 numbers)
Agent rules:      AGENTS.md (Graphify section lines 1-13, GitNexus section lines 15-58)
Git status:       NOT a git repository (verified: `gitnexus status` -> "Not a git repository.")
```

How to use this section:

1. Starting a session: read §1 (environment) + §2 (daily commands) first.
2. Before any code question: §3/§4 (graph-first workflow). `AGENTS.md` mandates it.
3. Before editing any symbol: §4.6 impact-before-edit. No exceptions in `AGENTS.md`.
4. Something broken: §9 troubleshooting table first, then the deep section it points to.
5. Spawning agents or doing web research: §5/§6 playbooks (hard-won, Phase 0-1).

---

## 1. Environment — this machine, this shell, these versions

### 1.1 Verified toolchain (live, 2026-12-09)

| Tool | Verified version | Source path (verified via `Get-Command`) |
|---|---|---|
| Node | `v26.13.0` | `C:\Program Files\nodejs\node.exe` |
| npm | `11.20.0` | `C:\Program Files\nodejs\npm.ps1` |
| bun | `1.4.3` | WinGet `Oven-sh.Bun_...` under `%LOCALAPPDATA%\Microsoft\WinGet\Packages\` |
| uv | `0.12.23 (46b84fd0b 2026-10-03 x86_64-pc-windows-msvc)` | `C:\Users\rajwa\.local\bin\uv.exe` |
| Python | `Python 3.12.10` | `C:\Users\rajwa\AppData\Local\Programs\Python\Python312\python.exe` |
| graphify | `graphify 0.9.129` | `C:\Users\rajwa\.local\bin\graphify.exe` (also `graphify-mcp.exe`, same dir, 47,104 bytes each) |
| gitnexus | `1.6.12` | `%APPDATA%\npm\gitnexus.ps1` / `gitnexus.cmd` (npm-global shim) |

Re-verify in one shot (PowerShell):

```powershell
node --version; npm --version; bun --version; uv --version; python --version
& "$env:USERPROFILE\.local\bin\graphify.exe" --version   # -> graphify 0.9.129
gitnexus --version                                       # -> 1.6.12  (expect NativeCommandError noise, §1.3)
Get-Command node,npm,bun,uv,python,gitnexus,graphify -ErrorAction SilentlyContinue |
  Select-Object Name,Source | Format-Table -AutoSize
```

Notes:

- Node 26 is far above the README's "20+" floor. `npm start` = `node server.ts`
  relies on modern type-stripping; do not downgrade Node below 22 for this repo
  (`CONTEXT.md` §2 says "Node 22+ recommended").
- `typescript` in `package.json` devDependencies is `^7.0.2`; `@types/node ^22.14.0`.
  The repo `tsconfig` does **not** enable `strict` (see §2.5 for the strict gate).
- `vite ^8.3.0`, `react ^19.0.1`, `express ^4.21.2`, `tsx ^4.21.0` (see `package.json`).

### 1.2 Paths that matter

| Path | What lives there |
|---|---|
| `C:\Users\rajwa\Downloads\weightsmith (2)` | Repo root. Space + parentheses in the name: **always quote paths** in shell commands. |
| `%USERPROFILE%\.local\bin\graphify.exe` | Graphify CLI shim (uv tool). Use full path when `graphify` is not on PATH (§1.3). |
| `%APPDATA%\uv\tools\graphifyy\` | uv tool env for Graphify. Python recorded in `graphify-out/.graphify_python` = `%APPDATA%\uv\tools\graphifyy\Scripts\python.exe` (verified). |
| `%USERPROFILE%\.local\bin\uv.exe` | `uv` itself. |
| `%USERPROFILE%\.config\opencode\opencode.json` | **Global OpenCode config** (§7). Also backed up as many `opencode.json.bak-*` siblings — leave them alone. |
| `%USERPROFILE%\.config\opencode\skills\` | Global OpenCode skills (hundreds; incl. `gitnexus-*`, `graphify` global copies). |
| `%USERPROFILE%\.gitnexus\registry.json` | GitNexus global registry (all indexed repos). Verified present. |
| `%USERPROFILE%\.gitnexus\update-check.json` | GitNexus update-check cache. |
| `%APPDATA%\npm\gitnexus.cmd` (+ `.ps1`) | GitNexus CLI entry the OpenCode MCP config points at (§4.2). |
| `<repo>\.gitnexus\lbug` | LadybugDB binary index DB (verified 46,804,992 bytes ≈ 44.6 MiB). |
| `<repo>\.gitnexus\meta.json` (+ `gitnexus.json`, `run.cjs`) | Index metadata / CLI fallback runner (§4.5). |
| `<repo>\.opencode\skills\graphify\` | Project Graphify skill (`SKILL.md` + `references/*.md` + `.graphify_version`). |
| `<repo>\.opencode\plugins\graphify.js` | OpenCode plugin: prepends the graphify reminder to the first shell command of a session. |
| `<repo>\.claude\skills\gitnexus-*` (6 dirs) | Project GitNexus skills: `gitnexus-cli`, `gitnexus-debugging`, `gitnexus-exploring`, `gitnexus-guide`, `gitnexus-impact-analysis`, `gitnexus-refactoring` (verified listing). |
| `<repo>\graphify-out\` | `graph.json` (1,586,568 B), `graph.html`, `GRAPH_REPORT.md`, `manifest.json`, caches/labels (§3.4). |
| `C:\Users\rajwa\AppData\Local\Temp\opencode` | Preferred temp dir in this harness (pre-created, approved). Prefer over `%TEMP%`/`/tmp`. |

### 1.3 Windows PowerShell quirks (all verified live)

**Quirk 1 — `npx tsc` resolves a stub package, not TypeScript.**
Cause: dependencies were installed with Bun (`bun.lock`, 70,033 bytes, present;
no `package-lock.json` in repo root). Bun-style `node_modules/.bin/` contains
`tsc.exe` (8,192 bytes) and `tsc.bunx` (60 bytes) but **no `tsc.cmd` shim**.
PowerShell/`npx` therefore cannot resolve the `.exe` the way npm scripts do, and
`npx tsc --version` prints the stub banner:

```text
[41m ... This is not the tsc command you are looking for ... [0m
```

Workarounds (use these; do not fight `npx tsc`):

```powershell
npm run lint                                                  # package.json: "lint": "tsc --noEmit" (via npm script PATH)
node node_modules/typescript/bin/tsc --noEmit                 # direct, unambiguous
node node_modules/typescript/bin/tsc --noEmit --strict        # strict gate (§2.5)
```

`npm run lint` works because npm puts `node_modules/.bin` on PATH differently
and runs the `.exe`. Bare `npx tsc` is the broken path — record this if a future
agent burns 20 minutes on it (earlier agents did).

**Quirk 2 — `NativeCommandError` noise from gitnexus (and other npm-global shims).**
`gitnexus.ps1` launches `node.exe .../gitnexus/dist/cli/index.js`; Node writes
progress/warnings to stderr, and PowerShell 5.1 wraps *any* stderr line from a
native command as a `NativeCommandError` `RemoteException` block:

```text
node.exe :
At C:\Users\rajwa\AppData\Roaming\npm\gitnexus.ps1:24 char:5
+     & "node$exe"  "$basedir/node_modules/gitnexus/dist/cli/index.js"  ...
    + CategoryInfo          : NotSpecified: (:String) [], RemoteException
    + FullyQualifiedErrorId : NativeCommandError
```

This is **noise, not failure**: the real output follows immediately after
(e.g. `GitNexus List (1.6.12)` + repo table). Rule: if the expected payload is
present below the noise block, the command succeeded. Do not retry-loop on it.
Same pattern can appear for any `.ps1` npm-global shim. To reduce noise in
scripts, capture `2>&1` and filter, or invoke `gitnexus.cmd` directly.

**Quirk 3 — PATH may lack `graphify` in fresh shells.**
`graphify.exe` lives in `%USERPROFILE%\.local\bin\`, which is not always on the
inherited PATH of a spawned shell. Canonical invocation used throughout
`AGENTS.md`/`CONTEXT.md` and verified live:

```powershell
& "$env:USERPROFILE\.local\bin\graphify.exe" def quantizeBlock
& "$env:USERPROFILE\.local\bin\graphify.exe" query "how does quantizeBlock work"
```

If `Get-Command graphify` resolves, bare `graphify ...` also works (verified:
`graphify.exe C:\Users\rajwa\.local\bin\graphify.exe`). Prefer the full path in
docs/scripts for reproducibility.

**Quirk 4 — PowerShell 5.1 has no `&&` statement separator.**
The graphify OpenCode plugin comment records this explicitly (issue #1646):
hooks/echo prepends use `;` instead of `&&`. In your own one-liners use `;`
or separate lines. `&&` inside a *command argument* (e.g. a graphify query
string) is fine.

**Quirk 5 — Paths with spaces/parentheses.**
Repo dir is `weightsmith (2)`. Unquoted, PowerShell treats `(2)` ambiguously.
Always double-quote repo-rooted paths: `cd "C:\Users\rajwa\Downloads\weightsmith (2)"`.

**Quirk 6 — bun vs npm installs produce different `node_modules/.bin` shapes.**
Bun install => `.exe`/`.bunx` shims, no `.cmd` (Quirk 1). npm install => `.cmd`
shims. Both are present in this repo's history (`bun.lock` exists; CONTEXT says
"node_modules already installed"). If you run `npm install`, `.bin` gains `.cmd`
files and `npx tsc` starts working — but you also create `package-lock.json`,
which Phase 5 CI wants (`.github/workflows`, `npm ci`). Decide deliberately;
do not oscillate. See troubleshooting row "bun vs npm lockfile confusion" (§9).

### 1.4 Env vars / files the ops care about

| Name | Where | Purpose |
|---|---|---|
| `HF_TOKEN` | repo `.env` (see `.env.example`: `HF_TOKEN=`) | Optional authenticated Hugging Face streaming. Read **server-side only** (`hfProxyCore.ts`, `server.ts` via `dotenv/config`). Never commit a real value; never log it. |
| `PORT` | process env | WeightLab server port override (`Number(process.env.PORT ?? 3000)` in `server.ts`). |
| `NODE_ENV=production` | process env | Switches `server.ts` from Vite middleware to static `dist/` serving (§8.1). |
| `DISABLE_HMR` | `vite.config.ts` handling | Vite HMR opt-out used by the dev server config. |
| `GRAPHIFY_FORCE=1` | env alternative to `graphify update --force` | Overwrite `graph.json` even if rebuild has fewer nodes (verified in `graphify --help` update entry). |
| `GITNEXUS_SKIP_OPTIONAL_GRAMMARS=1` | install-time env | Skips optional tree-sitter grammars during `npm i -g gitnexus` (§4.1). |
| `GITNEXUS_LBUG_EXTENSION_INSTALL=auto` | env for FTS/vector repair | Allows LadybugDB extension download; pair with `gitnexus analyze --repair-fts` (§4.5). |
| `GITNEXUS_NO_GITIGNORE=1` | analyze env (verified in `analyze --help`) | Skip `.gitignore` parsing (still reads `.gitnexusignore`). |
| `GITNEXUS_STORAGE_PATH` / `GITNEXUS_STORAGE_ROOT` | analyze env (verified) | External index location overrides. Not used for this repo (index is in-repo `.gitnexus/`). |

No other secrets belong in this doc. Provider API keys live in the global
OpenCode config / OS env on the user's machine and are **never** copied here (§7).

---

## 2. Daily commands — dev / start / build / lint / test / coverage

All commands run from repo root in PowerShell. Exact `package.json` scripts
(verified by reading the file):

```json
"scripts": {
  "dev":     "tsx server.ts",
  "start":   "node server.ts",
  "build":   "vite build",
  "preview": "vite preview",
  "clean":   "rm -rf dist server.js",
  "lint":    "tsc --noEmit"
}
```

**There is no `test` script.** Tests run via `tsx --test` directly (below).

### 2.1 Install / dev / start

```powershell
npm install                 # or: bun install  (see Quirk 6 — pick one, stay consistent)
npm run dev                 # tsx server.ts -> Express API + Vite SPA middleware on port 3000
npm start                   # node server.ts -> same server, Node type-stripping (prod path)
```

| Command | Expected behaviour | Expected duration / output |
|---|---|---|
| `npm install` / `bun install` | Restore `node_modules` from lockfile. Bun writes `bun.lock`; npm writes `package-lock.json`. | ~10-60s cold; seconds if warm. |
| `npm run dev` | `tsx server.ts`; prints `WeightLab server running on http://0.0.0.0:3000`. Vite middleware mode (HMR). | Ready in ~1-3s. |
| `npm start` | `node server.ts`; if `NODE_ENV=production`, serves `dist/` statically; else Vite middleware. | Ready ~1s. Requires prior `npm run build` for prod. |
| `npm run preview` | `vite preview` static preview of `dist/`. | Only after build. |

Dev-server endpoints are listed in §8.1. Restart procedure: §8.3.

### 2.2 Lint / typecheck (the `tsc` you can trust)

```powershell
npm run lint        # tsc --noEmit — the daily gate. Clean at Phase 1 end.
```

Equivalent explicit form (immune to Quirk 1):

```powershell
node node_modules/typescript/bin/tsc --noEmit
```

Expected: silent exit 0 when clean (no output is success). Any diagnostics
print as `file(line,col): error TSxxxx: ...`.

### 2.3 Tests (full offline suite)

```powershell
npx tsx --test src/core/*.test.ts
```

| Fact (Phase 1 end, `CONTEXT.md` §2/§18) | Value |
|---|---|
| Tests passing | **149 / 149** (92 original + 21 Phase 0 + 36 Phase 1) |
| Duration | **~15-17 s** (transplant / column-read paths dominate) |
| Test files | `src/core/*.test.ts` incl. `phase0-*.test.ts`, `phase1-*.test.ts` |
| Network | None — fully offline (synthetic fixtures + in-memory codecs) |

Single-file run (e.g. regression hunt):

```powershell
npx tsx --test src/core/phase0-quant.test.ts
npx tsx --test src/core/codecs.test.ts
```

> `npx tsx` works even though `npx tsc` does not — `tsx` resolves via its
> package bin, not the broken `.bin/tsc` shim. If `npx tsx` ever fails the
> same way, fall back to `node node_modules/tsx/dist/cli.mjs --test ...`
> pattern or `bunx tsx --test ...`. Verify before inventing flags.

### 2.4 Build

```powershell
npm run build       # vite build -> dist/
```

Expected (verified `dist/` contents): single JS chunk
`dist/assets/index-BftF5RRr.js` = **1,922,811 bytes (~1.92 MB)**, gzip ~534 kB,
plus `index-*.css` (~50,823 B). Build time ~0.4-2 s on this machine
(`CONTEXT.md` §17: "~0.4s"). Single-chunk is a known Phase 5 item
(code-splitting via Vite 8 `build.rolldownOptions.output.codeSplitting` +
`React.lazy`) — not a regression when you see one chunk.

### 2.5 Strict check + coverage (phase gates)

```powershell
# Strict gate (repo tsconfig does NOT enable strict — this is the real bar):
node node_modules/typescript/bin/tsc --noEmit --strict
# Expected: clean (verified passing at Phase 1 end). Exit 0, no output.

# Core coverage (Node experimental test coverage):
npx tsx --experimental-test-coverage --test src/core/*.test.ts
```

Last measured coverage (recorded in `CONTEXT.md` §2, core = `src/core`):

| Metric | Value |
|---|---|
| Lines | **88.2%** |
| Branches | **73.9%** |

Phase 5 gate target (§13 of CONTEXT): coverage ≥88% core lines, maintained
per phase. If a change drops core lines below 88%, add tests in the same phase.

### 2.6 The standard verification gate (run after every phase)

```powershell
node node_modules/typescript/bin/tsc --noEmit --strict   # 1. strict types
npx tsx --test src/core/*.test.ts                        # 2. 149 tests (growing per phase)
npm run build                                            # 3. production bundle
# then refresh both graphs (§3.3, §4.4) and update CONTEXT.md counts
```

Phase 1 end state on all four: tsc clean, strict clean, 149/149, build passes.

---

## 3. Graphify operations — knowledge graph (code + docs)

Graphify turns the repo into a queryable graph (`graphify-out/graph.json`) with
god nodes, community structure, and cross-file relationships. `AGENTS.md`
lines 1-13 mandate graph-first: **use the graph before your first grep/search/
read for any codebase question**, and put that rule in every subagent prompt.

### 3.1 Install — the double-y trap

```powershell
uv tool install graphifyy
```

- PyPI package name is **`graphifyy` (double-y)**. The installed CLI command is
  **`graphify` (single-y)**. There is **no `graphify` package on PyPI** —
  `pip install graphify` / `uv tool install graphify` will fail or fetch an
  unrelated stub. This is the single most common Graphify install mistake.
- Verified installed version: `graphify 0.9.129` (`graphify --version`).
- Binary location: `%USERPROFILE%\.local\bin\graphify.exe`
  (+ `graphify-mcp.exe` alongside it). uv tool env:
  `%APPDATA%\uv\tools\graphifyy\`, whose Python is recorded verbatim in
  `graphify-out/.graphify_python`
  (`C:\Users\rajwa\AppData\Roaming\uv\tools\graphifyy\Scripts\python.exe`).
- Upgrade: `uv tool install --force graphifyy` (uv idiom) or
  `uv tool upgrade graphifyy`. Re-register the project skill after upgrade (§3.2).

### 3.2 Project registration (3000-ft view)

Three artifacts were wired into this repo at install time (all verified present):

| Artifact | Path | Role |
|---|---|---|
| Project skill | `.opencode/skills/graphify/SKILL.md` (+ `references/{add-watch,exports,extraction-spec,github-and-merge,hooks,query,transcribe,update}.md`, `.graphify_version`) | Full `/graphify` pipeline instructions the agent follows when the user types `/graphify`. |
| Agent rules | `AGENTS.md` §"graphify" (lines 1-13) | The graph-first rules summarised in §3.5. Always obey; never delete. |
| OpenCode plugin hook | `.opencode/plugins/graphify.js` | Prepends `[graphify] knowledge graph at graphify-out/. For focused questions, run graphify query ...` to the first shell command of a session (once per session, via `globalThis.__graphifyReminded`). Uses `;` not `&&` (PowerShell 5.1, Quirk 4). |

Registration command (verified in `graphify --help` / `graphify install --help`):

```powershell
& "$env:USERPROFILE\.local\bin\graphify.exe" opencode install
# equivalent generic form:
& "$env:USERPROFILE\.local\bin\graphify.exe" install --platform opencode
# verified help: "opencode install  write graphify section to AGENTS.md + tool.execute.before plugin (OpenCode)"
# flags: [--project] [--strict] [--platform P|P]; --strict blocks first raw Read/Grep per session (Claude Code hooks only)
```

Undo: `graphify opencode uninstall` (removes AGENTS.md section + plugin;
skill dir cleanup is manual if needed). `graphify uninstall --purge` also
deletes `graphify-out/` — **never run `--purge` on this repo casually**.

### 3.3 Refreshing the graph

After modifying code (mandatory per `AGENTS.md`):

```powershell
& "$env:USERPROFILE\.local\bin\graphify.exe" update .
```

- `update <path>` = "re-extract code files and update the graph (no LLM needed)"
  (verified in top-level `--help`). AST-only, fast, no API cost.
- `--force` (or env `GRAPHIFY_FORCE=1`): overwrite `graph.json` even if the
  rebuild has fewer nodes — use after refactors that *delete* code, otherwise
  the updater refuses a shrinking graph.
- `--no-cluster`: skip clustering, write raw extraction only.
- A full semantic rebuild (docs/papers/images + community naming) is the
  `/graphify` skill pipeline (§3.4), not `update`. Reserve it for major
  doc reshuffles; it costs LLM tokens/time.
- Dirty `graphify-out/` files after hooks/updates are **expected** — never a
  reason to skip graphify. A committed `graph.json` is rewritten whole each
  build, so a huge diff is normal, not churn (repo is not git yet — §3.7).

Related verified subcommands (from `graphify --help`):

```powershell
graphify watch <path>          # watch a folder, rebuild on code changes
graphify cluster-only <path>   # rerun clustering on existing graph (--no-viz, --no-label, --backend, --model, ...)
graphify label <path>          # (re)name communities with LLM backend (see caveat §3.6)
graphify check-update <path>   # cron-safe needs_update check
graphify hook install|uninstall|status   # git post-commit/post-checkout/... hooks (inactive: no git repo)
graphify merge-driver <base> <current> <other>  # git merge driver for graph.json unions
```

### 3.4 The full `/graphify` skill pipeline (what the skill does)

When the user types `/graphify` (per `.opencode/skills/graphify/SKILL.md`,
verified head), `AGENTS.md` says: **use the installed skill before anything
else.** The pipeline, in order:

1. **Detect** — inventory files in the target path (code/docs/papers/images).
2. **Extract** — AST extraction for code (free/local) + semantic LLM extraction
   for docs/papers/images (costs tokens; `--mode deep` = aggressive INFERRED
   edges; backend auto-detected from API keys, override with `--backend`).
3. **Build** — assemble `graphify-out/graph.json` (nodes/edges with
   EXTRACTED/INFERRED/AMBIGUOUS confidence + provenance), run community
   detection (Leiden; thin communities may be omitted from the report list).
4. **Label** — name communities (`graphify label`, §3.6).
5. **Emit** — `GRAPH_REPORT.md` (plain-language report), `graph.html`
   (interactive viz, default; `--no-viz` to skip, `--no-html` variants per
   skill), plus optional exports: `--wiki` (agent-crawlable wiki under
   `graphify-out/wiki/`), `--obsidian`, `--svg`, `--graphml`, `--neo4j[ -push]`,
   `--falkordb[ -push]`, `export callflow-html`, `export tree`.

Verified skill usage surface: bare `/graphify [path]`, `/graphify <github-url>`
(clone-then-build), `--update` (incremental), `--force` (full rebuild allowing
shrink), `--cluster-only`, `--watch`, `graphify add <url>` (fetch to `./raw`
then update), `graphify query|path|explain` (fast path, next subsection).

**Fast path (existing graph):** if `graphify-out/graph.json` exists and the
request is a codebase question (not an explicit rebuild), skip detect/extract
entirely and answer from terse lookups (§3.5). This is the daily-workflow —
99% of Graphify use on this repo is reads, not rebuilds.

Current `graphify-out/` contents (verified): `graph.json` (1,586,568 B),
`graph.html` (1,566,856 B), `GRAPH_REPORT.md` (28,753 B), `manifest.json`,
`.graphify_labels.json` (+ `.sig`, `.pending.json`), `.graphify_python`,
`.graphify_root`, `.graphify_partition_cache.json`, `.graphify_build*.json`,
`cost.json`, `cache/`, `2026-12-09/`. No `wiki/` dir at verification time
(`AGENTS.md`: use `wiki/index.md` *if it exists*).

### 3.5 Query commands — with this repo's real output shapes

Canonical prefix: `& "$env:USERPROFILE\.local\bin\graphify.exe" ...`
(abbreviated `graphify ...` below). All take `--graph <path>`
(default `graphify-out/graph.json`). Exit codes for `query|path|explain`:
`0` answer, `3` ambiguous name (candidates listed), `4` no node matches.

**Terse structural lookups (prefer these; far cheaper than `query`):**

| Command | Verified behaviour on this repo |
|---|---|
| `def NAME` | `src/core/quantCodecs.ts:789  export function quantizeBlock(values: Float32Array, dtype: string): Uint8Array {` — one `file:line  source-line` per definition; lists all if ambiguous. Accepts `Class.method` / `FILE:NAME`. |
| `callers NAME [--depth N]` | Graph call sites, then an **rg cross-check**: e.g. `quantizeBlock` graph hits (`demoModels.ts:405 makeBank()`, `quantCodecs.ts:1911 encodeFloat32ToTensorBytes()`, ...) followed by `rg found 28 call line(s) the graph has no edge for (graph-miss):` with test-file lines. **Do not re-grep to confirm** — the cross-check already ran. `--depth 3` = callers-of-callers. |
| `callees NAME` | Outgoing call sites: `dequantizeBlock` -> `f16ToF32()` L421, `getScaleMinK4()` L511, `e8m0ToF32()` L666, `ue4m3ToF32()` L679 (all `quantCodecs.ts`). |
| `chain FROM TO` | One hop per line `file:line  caller() -> callee()  <source line>`. Verified: `chain encodeFloat32ToTensorBytes quantizeBlock` -> `quantCodecs.ts:1911 encodeFloat32ToTensorBytes() -> quantizeBlock()  const encoded = quantizeBlock(chunk, upper);`. **No path is a valid answer**: `chain quantizeBlock dequantizeBlock` -> `no call path from 'quantizeBlock' to 'dequantizeBlock'` (they are siblings, not caller/callee). |
| `importers FILE_OR_MODULE` | Files importing it: `importers src/core/quantCodecs.ts` -> `RightInspector.tsx:12`, `Scene3DTensorEditor.tsx:23`, `binary3DLayout.ts:2`, `codecs.test.ts:24`, `demoModels.ts:4`, ... |
| `tests NAME` | Test files exercising NAME: `tests quantizeBlock` -> `src/core/phase0-quant.test.ts:116  compareSets()` (graph edges only; `callers` rg-check is broader). |
| `outline FILE` | Symbol table with lines: `outline src/core/quantCodecs.ts` -> `L11 _f32Buf`, `L25 f16ToF32()`, `L40 f32ToF16()`, ... Use before reading a big file. |

**Broad / relational queries:**

| Command | Verified behaviour on this repo |
|---|---|
| `query "<question>" [--dfs] [--budget N] [--depth N] [--seed X] [--context C]` | BFS (default depth 2, budget 2000 tokens) over `graph.json`. Verified: `query "how does quantizeBlock work"` -> header `Graph: graphify-out/graph.json (1452 nodes) \| Traversal: BFS depth=2 \| Start: ['quantizeBlock()'] \| 87 nodes found`, then `[!] TRUNCATED: showing 60 of 87 nodes (~2000-token budget)... raise the token budget to 2876`, then `NODE quantizeBlock() [src=src/core/quantCodecs.ts loc=L789 community=Quantization Codecs Core]` lines. Raise `--budget` or lower `--depth` when truncated; answer may be in cut nodes. |
| `path "A" "B" [--directed\|--undirected]` | Shortest path with edge provenance. Verified: `path quantizeBlock dequantizeBlock` -> `Shortest path (2 hops): quantizeBlock() <--contains [EXTRACTED]-- quantCodecs.ts --contains [EXTRACTED]--> dequantizeBlock()` + `Path confidence: EXTRACTED (weakest hop 1: contains)`. |
| `explain "X" [--all]` | Node card + neighbours (default top-20 most connected). Verified: `explain quantizeBlock` -> `ID: src_core_quantcodecs_quantizeblock`, `Source: src/core/quantCodecs.ts L789`, `Community: Quantization Codecs Core`, `Degree: 19`, then `<--/-->` connection list with relation, confidence, `file:line`. |
| `section "X" [--max-chars N]` | Prints a Markdown section (heading + subsections) by heading text; `docs/api.md#X` disambiguates files. **Caveat (verified):** `section "Run / verify commands"` and `section "CONTEXT.md#Run / verify commands"` both returned `No node matching ... found` on this repo — section lookup needs a *graph node* for the heading; if it misses, just read the file. Exit 1 on miss is expected, not a crash. |
| `affected "X" [--relation R] [--depth N]` | Reverse traversal (impacted nodes). Verified: `affected quantizeBlock` -> relation list (`calls, indirect_call, references, imports, ...`), `Depth: 2`, then `- makeBank() [calls] src/core/demoModels.ts:L405` etc. |
| `god-nodes [--top N] [--json]` | Most-connected hubs. Verified `--top 5`: `1. useWeightLabStore() - 88 edges`, `2. TensorRecord - 47`, `3. getDtypeSpecForName() - 47`, `4. decodeTensorBytesToFloat32() - 47`, `5. UnifiedModel - 43`. |
| `cycles [--max-length N] [--top N] [--json]` | Circular import detection at file level (default max length 5, top 20). |
| `benchmark [graph.json]` | Token-reduction vs naive full-corpus approach. |
| `diagnose multigraph [--json]` | Same-endpoint edge-collapse risk report. |
| `save-result` / `reflect` | Q&A memory loop: persist query/path/explain results (`--outcome useful\|dead_end\|corrected`) and aggregate into `graphify-out/reflections/LESSONS.md`. |

Reading discipline (from `AGENTS.md`, verbatim intent): graph first, then read
**only the lines the commands point to**. `GRAPH_REPORT.md` only for broad
architecture review. Dirty graph files never justify skipping the graph.

### 3.6 Graph stats history + label caveat

| Snapshot | Nodes | Edges | Communities | Note |
|---|---|---|---|---|
| Code-only AST build | 1,151 | — | — | First graph: code files only, no doc semantics. |
| + docs/semantic pass | 1,336 | — | — | Docs/papers/images merged (the `/graphify` full pipeline). |
| After Phase 1 (`graphify update .`) | **1,452** | **3,888** | **119** (67 shown, 52 thin omitted in report) | Verified live: `GRAPH_REPORT.md` header + `query` header `(1452 nodes)`. Extraction: 98% EXTRACTED / 2% INFERRED (90 edges, avg conf 0.84) / 0% AMBIGUOUS. Corpus: 84 files ≈ 281,920 words. |

Community labels are LLM-generated (`graphify label <path>`, verified flags:
`--missing-only`, `--backend`, `--model`, `--max-concurrency` default 4,
`--batch-size` default 100). **Caveat:** after `update` adds/removes code,
new or shifted communities can appear as `Community N` placeholders or carry
stale names until labels are refreshed. `graphify update .` deliberately does
**not** re-run LLM labeling (AST-only, zero API cost) — so a placeholder label
after an update is normal, not corruption. Refresh only when labels actually
matter for navigation: `graphify label .` (or `--missing-only` to name just
the placeholders, cheaper). `cluster-only --no-label` likewise keeps
placeholders on purpose.

### 3.7 `.graphifyignore` suggestion (future git hygiene)

This repo is **not git** today (verified), so nothing below is enforced yet.
If/when `git init` happens, a committed `graphify-out/graph.json` will be
rewritten whole on every build — huge diffs are expected (`AGENTS.md` says do
not flag as churn) — but the *derived/visual/cache* bulk should be ignored.
Suggested `.graphifyignore` (graphify's own ignore file; takes priority over
`.gitignore` unless `--no-gitignore` on `extract`) and `.gitignore` graph lines:

```gitignore
# .graphifyignore — keep graphify from re-ingesting its own output
graphify-out/
dist/
node_modules/
```

```gitignore
# .gitignore additions (decide deliberately at git-init time)
graphify-out/graph.html
graphify-out/cache/
graphify-out/.graphify_partition_cache.json
graphify-out/.graphify_labels.json.sig
# keep: graphify-out/graph.json + GRAPH_REPORT.md (shared navigation), or ignore all if team prefers rebuild-on-clone
```

Until git exists, `.graphifyignore` alone is still useful: it stops a future
`graphify` full rebuild from treating `graphify-out/` itself as corpus.

---

## 4. GitNexus operations — call graph, impact analysis, MCP

GitNexus (`AGENTS.md` lines 15-58) is the second graph: symbol-level call
graph + execution flows for blast-radius analysis. Its rules are stricter
than Graphify's: **impact before edit, detect-changes before commit, HIGH/
CRITICAL must be warned, UNKNOWN is never "safe"** (§4.6).

### 4.1 Install

```powershell
npm install -g gitnexus        # verified installed: 1.6.12
$env:GITNEXUS_SKIP_OPTIONAL_GRAMMARS = "1"   # set BEFORE install to skip optional tree-sitter grammars
npm install -g gitnexus
```

- Global shim: `%APPDATA%\npm\gitnexus.ps1` / `gitnexus.cmd` (PowerShell
  resolves `.ps1` first — source of Quirk 2 noise).
- Upgrade later: `gitnexus update` (verified help: installs latest published
  `npm i -g gitnexus@<x.y.z>`), or repeat `npm i -g gitnexus`.
- Remove everything: `gitnexus uninstall` (verified: dry-run preview by
  default, `-f/--force` to apply; reverses `setup` MCP entries/skills/hooks).

### 4.2 OpenCode registration (`setup -c opencode`)

```powershell
gitnexus setup -c opencode
```

Verified `gitnexus setup --help`: `-c, --coding-agent <agents>` — "Configure
only these coding agents (comma-separated or repeatable)". What it wrote here:

| Artifact | Location | Verified shape |
|---|---|---|
| MCP server entry | `%USERPROFILE%\.config\opencode\opencode.json` -> `mcp.gitnexus` | `{"type":"local","command":["C:\\Users\\rajwa\\AppData\\Roaming\\npm\\gitnexus.cmd","mcp"]}` (read live from config; no secrets involved). |
| Project skills (12 installed globally/by setup; 6 project copies) | `%USERPROFILE%\.config\opencode\skills\` + `<repo>\.claude\skills\gitnexus-*` | Project copies verified: `gitnexus-cli`, `gitnexus-debugging`, `gitnexus-exploring`, `gitnexus-guide`, `gitnexus-impact-analysis`, `gitnexus-refactoring` — the exact six `AGENTS.md` §CLI table points at (`.claude/skills/gitnexus-*/SKILL.md`). |
| Plugin/hooks | per-editor setup output | `gitnexus uninstall` reverses all of it. |

**Restart OpenCode after `setup`** (or after any `opencode.json` MCP edit):
MCP servers are loaded at session start; a running session will not pick up the new server until restart. Editors differ; when in doubt, restart and re-check with `list_repos` / `gitnexus list`.
### 4.3 Indexing this repo (`analyze --skip-git`)

This folder is **not a git repository**, so plain `gitnexus analyze` fails
git-root discovery. Always:

```powershell
gitnexus analyze --skip-git
# verified flag: "--skip-git  Treat the provided path/cwd as the index root
# and skip parent git-root discovery" (analyze --help)
```

Fallback runner (in-repo, verified `.gitnexus/run.cjs`, 19,564 B):

```powershell
node .gitnexus/run.cjs analyze --index-only --skip-git
node .gitnexus/run.cjs impact "quantizeBlock" --direction upstream --repo .
node .gitnexus/run.cjs detect-changes --scope all --repo .
```

Bootstrap with no `run.cjs`: `bunx gitnexus@latest analyze` (or `pnpm dlx`;
avoid npm 11 `npx` — known crash, AGENTS.md issue #1939). Add `--skip-git` here
regardless of runner. Useful verified flags: `--index-only` (skip AGENTS.md/
skills injection), `--repair-fts` (§4.5), `-f/--force`, `--pdg` (opt-in CFG/PDG
substrate, needed only for `explain` taint — not built for this index),
`--skills`/`--skip-skills`/`--skip-agents-md`, `--name <alias>`, `-v/--verbose`.

### 4.4 CLI command reference (all `--help`-verified, 1.6.12)

| Command | Verified signature | Notes for this repo |
|---|---|---|
| `gitnexus analyze [path]` | `--skip-git`, `--repair-fts`, `--index-only`, `-f`, `--pdg`, `--watch`, ... | The refresh command here. |
| `gitnexus status [-r repo] [--json]` | verified | Non-git folder: prints `Not a git repository.` — expected; use `list`. |
| `gitnexus list` | no options | Verified: `weightsmith (2)`, 104 files, 7452 symbols, 17150 edges, 115 clusters, 548 processes. |
| `gitnexus query [-q text] [-r repo] [-c context] [-g goal] [-l N] [--content]` | execution flows for a concept | **Degraded**: FTS unavailable, empty + warning (§4.5). |
| `gitnexus impact [target] [-d upstream] [--depth N] [--summary-only] [--include-tests] [-f file] [--kind] [-u uid]` | blast radius (depth 3, limit 100/level) | Pre-edit gate. `--summary-only` first for hubs. |
| `gitnexus context [name] [-r] [-f] [-u] [--content]` | 360° symbol view | Verified shape §4.6. |
| `gitnexus detect-changes [-s scope] [-b base-ref] [-r]` | `unstaged` (default)/`staged`/`all`/`compare` | Pre-commit gate; non-git folder => limited/no-op (§4.6). Alias `detect_changes`. |
| `gitnexus serve [-p port] [--host]` | port default `4747`, host `127.0.0.1` | Web UI; binds IPv6 `::1` here — use `localhost` (§8.2). |
| `gitnexus mcp [--http] [-p] [--host] [--auth-token]` | stdio default; HTTP = `POST /mcp` + SSE | How OpenCode launches it (`gitnexus.cmd mcp`). |
| `gitnexus clean [-f] [--all] [--branch]` | delete index for current repo | Destructive to index only; re-analyze rebuilds. |
| `gitnexus remove <target> [-f]` | by alias/name/path, no cwd needed | Idempotent on unknown targets. |
| `gitnexus index [path...] [-f] [--allow-non-git]` | register existing `.gitnexus/` | Recovery if registry entry lost. |
| `gitnexus doctor` | capabilities + embedding config | FTS/vector diagnostic (§4.5). |
| `gitnexus cypher <query> [-r] [-l N]` | raw Cypher | Read `gitnexus://repo/{name}/schema` first. |
| `gitnexus trace <from> <to>` | shortest directed call path | CLI twin of graphify `chain`. |
| `gitnexus check` | import-cycle checks | Read `enumeration` before `cycleCount`. |
| `gitnexus wiki [path]` / `group` / `embeddings` / `eval-server` / `publish` / `augment` / `auto-sync` / `watch` | niche | See `gitnexus --help`; `watch` ambiguous — use `analyze --watch`. |

Post-Phase-1 size (confirmed by `gitnexus list`): **7,452 nodes · 17,150 edges
· 115 clusters · 548 flows** (104 files).

### 4.5 Index storage, FTS failure + fix, refresh cadence

Verified `<repo>\.gitnexus\`: `lbug` 46,804,992 B (LadybugDB binary DB);
`meta.json`+`gitnexus.json` 8,733 B each (`repoPath`, `indexedAt:
2026-12-09T05:47:40.072Z`, `ftsProfile:"full"`, runner Node v26.13.0/CLI 1.6.12,
stats); `run.cjs` 19,564 B; `parse-cache/`, `parsedfile-cache/`, `graph-csv/`;
`.gitignore` (2 B). Global registry: `%USERPROFILE%\.gitnexus\registry.json`.

**FTS/BM25 broken here (structural tools fine).** Verified warning on every
query-flavoured call: `FTS extension unavailable; continuing without FTS
features. load-only policy (no install attempted); LOAD fts failed: Binder
exception: Extension: fts is an official extension and has not been installed.`
`gitnexus doctor` adds VECTOR unavailable, "exact-scan only", LadybugDB 0.18.3.
Verified consequence: `gitnexus query "expert transplant cross architecture"`
returned empty processes + FTS-degraded warning, while `impact`/`context` work.

Fix (network needed; not mid-task):

```powershell
$env:GITNEXUS_LBUG_EXTENSION_INSTALL = "auto"
gitnexus analyze --skip-git --repair-fts
# --repair-fts: "Repair/rebuild search FTS indexes without full re-analysis"
# then re-run `gitnexus doctor` + a sample query.
```

Refresh: `gitnexus analyze --skip-git` after every code-changing phase (same
moment as `graphify update .`), and before trusting impact numbers for recently
touched symbols. `indexedAt` in `meta.json` shows staleness. `--watch` +
`--debounce <ms>` exist but manual refresh was the Phase 0-1 habit.
### 4.6 Impact-before-edit rule + risk observed here

Non-negotiables (`AGENTS.md`): **impact before editing** any symbol
(`impact({target, direction:"upstream"})` MCP or `gitnexus impact <s>
--direction upstream` CLI) — never grep instead; **warn on HIGH/CRITICAL**,
never waive with `riskSharedAxes`; **UNKNOWN is unresolved, not low** —
confirm by text search; **`detect_changes({scope:"all"})` before committing**
(`partial`/`truncated:true` = unseen, not clean; re-run); **never rename by
find-replace** (MCP `rename`); graph-first (`query`/`context`/`impact`),
text search only for empty/UNKNOWN/literals; `explain` = taint (needs `--pdg`).

Live-verified 2026-12-09: `quantizeBlock` (`quantCodecs.ts:789`) ->
`risk:"CRITICAL"`, `impactedCount:35`, `direct:4, processes_affected:36,
modules_affected:8`, depths `{1:4,2:16,3:15}` (Phase-1 notes recorded 38
processes; counts drift as index refreshes — CRITICAL is stable). Direct:
`encodeFloat32ToTensorBytes`, `quantizeBlockWithCertificateAt`,
`patchQuantBlockSingleCellFloat`, `makeBank`. `transplantCrossArchExpert` ->
`HIGH`, impacted 4, direct 2, processes 4 (incl. `mixCrossArchExpert`,
`useWeightLabStore`). `pasteMoeClipboard` -> `UNKNOWN`, 0 callers, riskNote:
property-access dispatch not edged — text-search first, always. Scale:
LOW/MEDIUM/HIGH/CRITICAL/UNKNOWN; d1 WILL BREAK, d2 LIKELY, d3 MAY NEED TESTS.
`context quantizeBlock` shape: `{status:"found", symbol:{uid:"Function:src/core/
quantCodecs.ts:quantizeBlock", startLine:789, endLine:1299}, epistemic, incoming}`.

### 4.7 MCP access (Code Mode) + resources; 4.8 Web UI

Code-Mode: `tools["gitnexus"]` inside `execute`, discovered via catalog
`search(...)` (17 tools: `list_repos/query/context/impact/detect_changes/
rename/cypher` + verified `trace/explain/check` + helpers). Copy exact
signatures from search results — e.g. `tools.gitnexus.impact({target:
"quantizeBlock", direction:"upstream", summaryOnly:true})`,
`tools.gitnexus.cypher({statement:"MATCH ... RETURN ..."})`,
`tools.gitnexus.rename({symbol_name, new_name, dry_run:true})` (preview default).
Resources: `gitnexus://repo/weightsmith (2)/context|clusters|processes|
process/{name}` + `.../schema` (read before raw cypher). CLI twins (§4.4,
`node .gitnexus/run.cjs ...`) cover MCP-down cases.

Web UI: `gitnexus serve --port 4747` -> `http://localhost:4747` (NOT
`127.0.0.1` — IPv6 `::1`, §8.2). Stop Ctrl+C; re-`analyze` after code changes.

---

## 5. Subagent swarm playbook (Phases 0-1 pattern)

1. **Disjoint file lanes**: one owner per production file (+ its test file);
   lead alone integrates store/UI wiring. No concurrent edits to same file.
2. **Test naming**: `src/core/phaseN-<area>.test.ts` (e.g. `phase0-quant.test.ts`,
   `phase1-certificates.test.ts`); regression test names state the bug.
3. **Graph-first in every prompt**: AGENTS.md graphify rule verbatim (full-path
   exe, `def/callers/callees/chain/importers/tests/outline/query/path/explain`),
   GitNexus impact-before-edit + risk handling, "existing tests must pass",
   exact phase gate (§2.6). Prompts are big/self-contained (fresh context).
4. **Lead integration**: full gate, cross-lane wiring, both graph refreshes
   (`graphify update .`, `gitnexus analyze --skip-git`), `CONTEXT.md` counts.
   Agents never self-certify.

Failure mode: `Upstream request failed` (endpoint outage) — retry in-session
1-2x; if repeated, lead implements lane directly. Model notes: hub lanes
(`quantizeBlock` CRITICAL, `useWeightLabStore` god hook, `moeEngine`) deserve
strongest model + smallest lane; well-specified pure-function lanes tolerate
cheaper models; lead `muse-ember-1.1-free` 2M context (§7) holds both graphs +
4 transcripts. Subagent output untrusted until lead gate passes (Phase 0/1
catches: zero-scale byte, HOPE overlay cap — keep adversarial review).

---

## 6. Browser research playbook (four chatbot verifications, Dec 2026)

**Tool discipline (`browse` MCP, real user browser):** `navigate{url}` (no tab)
opens background tab -> pass returned `tab` everywhere; **snapshot before
acting**, act on refs (`e12`) via click/fill/type/select/hover/drag, re-snapshot
after every change (refs expire); verify with snapshot/screenshot/eval (a
returned click is not proof); most-specific tool (`navigate/press/scroll/
wait_for`, `eval` last resort); only use tabs you opened/were lent, close yours
at end; **logins/2FA/payments = `handoff{tab,what}` + wait** (captcha: try once,
hand off; never loop on blocked sites); no browser -> `status` explains, tell user.

**The four conversations** (user's Chrome history; **0 claims WRONG**):
DeepSeek *"MoE bug claims verification"* (exact title recorded) — bug claims
9 CORRECT/1 PARTLY (Claim-4 arithmetic wrong: offset 96B in [8,16] F32 =
row1·col8, not row3). Qwen (Qwen4-Max equivalent) — roadmap 7C/6P (HOPE does
not subsume REAP: `F_kk=E[a²]` vs `(E[a])²`; ACTMat; RegMean). ChatGPT
equivalent — 5C/8P (error decomposition -> certificates; structural analyzer;
evidence labels; initially missed MoNe/MESA). Gemini equivalent — 4C/9P (FWHT
QuaRot/QuIP#; BYOT telemetry; NVFP4 global-scale note). Converged order:
patch+fingerprint -> certificates -> AIMER/HOPE-solver -> Re-Basin/Hungarian ->
covariance probes last (synthetic-labelled).

**Honesty rule:** chatbots verify claims about *stated behaviour* against
web/literature; they cannot verify code (they never read `quantizeBlock`).
Code reads/graph edges/tests are ground truth; chatbot agreement =
"externally corroborated", never "proven here"; disagreements are leads to
reproduce by hand; record tallies CORRECT/PARTLY/WRONG in `CONTEXT.md` §12.

---
## 7. OpenCode configuration (global; names only, NO api keys)
Live-read `%USERPROFILE%\.config\opencode\opencode.json`: default `model=opencode/deepseek-v4.1-flash-free`; `compaction.auto=true`; `providers.opencode.models."muse-ember-1.1-free".limit.context=2000000` (added Phase 1, restart required, backend-limit caveat §9); provider keys (names only): `kaggle-llama, gwarden, opencode, tokenjuice, routixai, zro`; MCP keys: `servers, gitnexus` (value §4.2). `CONTEXT.md` §15 also names older tokenharbor/9router/freebuff-era presets — live keys above supersede. Never clobber: surgical one-key edits, timestamped `.bak` first (dir full of `opencode.json.bak-*`), restart after. Project surface: `.opencode/skills/graphify/`, `.opencode/plugins/graphify.js`, `.claude/skills/gitnexus-*/`.

## 8. Server operations
**WeightLab :3000** (`server.ts`): `npm run dev` (tsx+Vite middleware) / build+`npm start` (prod static `dist/`; `NODE_ENV=production`); `PORT` env override; binds `0.0.0.0`. Endpoints: `GET /api/health->{ok:true}`, `/api/hf/model-status?repo=&retry=1` (poll <10ms), `/api/hf/model?repo=` (manifest, max-age300), `/api/hf/tensor-slice?repo=&tensor=&start=&end=` (Range slice, `X-Tensor-*` headers, max-age3600), unknown `/api/*` JSON404, `/` SPA. `HF_TOKEN` in repo `.env` (`.env.example`), server-side only via `dotenv`+`hfProxyCore`; restart after change; never `VITE_`-expose.
**GitNexus UI :4747**: `gitnexus serve --port 4747` -> `http://localhost:4747` (IPv6 `::1` — `127.0.0.1` fails). Restart either: stop (Ctrl+C) -> edit/re-analyze if needed -> start -> health-check (`/api/health`, UI load, MCP `list_repos` after OpenCode restart).

## 9. Troubleshooting (symptom -> cause -> fix)
| `npx tsc` "not the tsc you are looking for" | bun `.bin` has `tsc.exe/.bunx`, no `.cmd` (§1.3) | `npm run lint` or `node node_modules/typescript/bin/tsc --noEmit --strict` |
| `graphify` not found; install fails `graphify` | PATH lacks `~/.local/bin`; PyPI pkg is `graphifyy` | Full-path exe; `uv tool install graphifyy` (§3.1) |
| `NativeCommandError` block over gitnexus output | PS wraps shim stderr (Quirk 2) | Ignore if payload follows; filter `2>&1` or use `.cmd` |
| `gitnexus status/analyze` "Not a git repository" | Folder is not git (§4.3) | `gitnexus list`; always `analyze --skip-git` |
| FTS 404/empty `query` ("install fts") | LadybugDB fts+vector never downloaded, load-only (§4.5) | Use impact/context; fix: `GITNEXUS_LBUG_EXTENSION_INSTALL=auto` + `analyze --skip-git --repair-fts`, check `doctor` |
| MCP/graph tools missing in session | Config/MCP read at start (§4.2/§7) | Restart OpenCode; verify `gitnexus list` + `list_repos` |
| `muse-ember` errors at huge context | Declared 2M > backend limit (§7) | Lower `limit.context` (bak first), restart; `compaction.auto=true` |
| Tests hang >~17s | Transplant paths regressed (§2.3) | Bisect single files; impact touched symbols; don't mask with timeouts |
| `section` no-match (exit1); `chain` no-path | No graph node / no directed call path (§3.5) | Read .md directly; try `path`/`explain` — negatives are answers |
| impact `UNKNOWN` 0 callers (store props) | Property dispatch not edged (§4.6) | Text-search + read object; treat unsafe until proven |
| `127.0.0.1:4747` refused, `localhost` works | IPv6 `::1` bind (§8.2) | Always `localhost` URLs |
| Port 3000 in use | Stale dev server | Ctrl+C old terminal or `$env:PORT=3001`; check `/api/health` |
| bun vs npm lockfile/shim churn | Mixed installers (Quirk 6) | One installer/phase; bun=>§2.2 tsc workaround, npm=>`.cmd`+Phase5 `npm ci` needs `package-lock.json` |
| `Community N` labels after update | AST-only update, no LLM label (§3.6) | `graphify label . --missing-only` |
| Subagent `Upstream request failed` | Endpoint outage (§5) | Retry in-session 1-2x, lead takes lane |
| Browser stuck login/2FA | Real-browser auth (§6.1) | `handoff` tab, wait; never loop |
| Grepped before graphs | AGENTS rule skipped | Stop, `def/callers/query/...` first; mandate in subagent prompts |

## 10. Appendix — verified by `--help` / live probes (2026-12-09)
Graphify: `--help` (all subcommands incl. update/label/query flags, exit 0/3/4), `--version` (0.9.129), `install --help`, `update/label/opencode install --help` (fallback to top-level), live `def callers callees chain importers tests outline query path explain section affected god-nodes` (outputs §3.5). GitNexus: `--help,--version` (1.6.12), `analyze serve setup query impact context detect-changes clean status list mcp doctor cypher trace remove wiki index uninstall update --help`, live `list` (7452/17150/115/548), `status` (not-a-git), `impact` quantizeBlock CRITICAL/transplant HIGH/paste UNKNOWN, `context`, `query` (FTS-empty), `doctor` (FTS+VECTOR down), `node .gitnexus/run.cjs --help`. Env: versions+`Get-Command` (§1.1), dir listings, live `opencode.json` keys (no secrets), `package.json`/`server.ts` reads, `npx tsc` stub repro, `dist` sizes, `bun.lock`, `.env.example`. *End Section D — keep gate green (§2.6), refresh both graphs, update CONTEXT.md counts per phase.*


---

# Appendix E ? section-E-roadmap.md

# Section E — Roadmap Specifications (Phase 2–5, implementation-ready)

> **Status:** SPECIFICATION ONLY. Nothing in Phases 2–5 is implemented yet (Phase 0–1 = 100%,
> 149 tests, per CONTEXT.md §§13/18). This section expands CONTEXT.md §§13–16 into
> buildable work packages. It does not repeat §13 verbatim; where this section and §13
> disagree, this section wins and the disagreement is listed under "Corrections".
> **Grounding:** every existing file/function below was verified 2026-12-09 via Graphify
> (`graphify.exe def/callers/outline`, full path `$env:USERPROFILE\.local\bin\graphify.exe`)
> and GitNexus CLI (`gitnexus impact/context`, v1.6.12; FTS disabled on this index).
> Line numbers are post-Phase-1. Re-run `gitnexus impact <symbol> --direction upstream`
> before editing any symbol flagged HIGH/CRITICAL below (AGENTS.md mandate).

## 0. Corrections to CONTEXT.md §13 and to the commissioning brief (read first)

These references turned out wrong or imprecise in current code. Each work package notes the correction where it applies; they are collected here so nobody rebuilds on sand.

1. **"±4 search" is half-wrong.** MXFP4 scale search is base±1 only (3 candidates: `searchMXFP4Scale`, `src/core/quantCodecs.ts:742`). NVFP4 is base + amax/4 "four-over-six" + ±1..±4 deduped (≤10 candidates: `searchNVFP4SubblockScale`, `quantCodecs.ts:766`). WP 4.1 defines tiers by enumeration rule, not by "±4".
2. **"Exhaustive 126-scale" is underivable as stated.** Valid E8M0 codes are 0..254 (255 values; 255 = NaN, excluded by the guard at `quantCodecs.ts:749`); UE4M3 codes are 0..127 (128 values). 126 matches neither. WP 4.1 supersedes the number with an explicit enumeration (255 / 128) and flags the recount as a lead decision.
3. **`coupled_svd_procrustes` is not SVD/Procrustes.** The code says so itself: `projectHiddenVectorOrthonormal` (`moeEngine.ts:2438`) is a deterministic 4-tap stride fold; doc comment `moeEngine.ts:2502-2503`; UI copy `MoEStrategyPanel.tsx:74`, `MoEWorkspace.tsx:122-124`. WP 3.4 adds a *new gated mode*; it must not silently change the legacy fold (saved strategies carry the historical id).
4. **No Theseus/AIMER/BYOT/FWHT/AdaRound/ACTMat code exists** (verified by text search over `src/**` — zero hits outside the historical id above and lucide `RotateCcw`). "Theseus orientation conventions" in WP 3.4 therefore means: implement the standard orthogonal-Procrustes solve, then *pin orientation with synthetic recovery tests* (the "Qwen experiments" = recovery fixtures at Qwen-shaped dims), not port code.
5. **The α≥50-eigenvalue gate cannot run on the current spectral path.** `computeSpectralMetricsFromMatrix` (`moeHealthEngine.ts:584`, HIGH risk) builds a d≤16 submatrix Gram — at most 16 eigenvalues exist. WP 2.2's randomized path must produce ≥50 tail values itself; legacy `weightWatcherAlpha` stays byte-identical.
6. **MoEHealthPanel has no expert table/column to extend.** It has a triage list (`MoEHealthPanel.tsx:891-972`) and layer-sweep rows (`:793-823`). WP 2.1 adds an AIMER chip to those rows, not a `<table>` column.
7. **`quantizeBlockWithCertificate` reports GitNexus `risk: UNKNOWN`, 0 impacted** — a graph miss, not safety (AGENTS.md: UNKNOWN ≠ safe). Text search shows 12 callers, all in `phase1-certificates.test.ts`. The production path is `encodeFloat32ToTensorBytesWithCertificates` (`quantCodecs.ts:1939`) → private `quantizeBlockWithCertificateAt` (`:1507`). WP 4.1 threads options through the `At` variant so bytes and certificates can never diverge again.
8. **Confirmed exact:** the "8 unused hits" for strict enablement (WP 5.4 reproduces the probe and lists all 8 with file:line), zero imports of `@google/genai`/`motion`, `findBestMatchingDonorSlot` exists (`expertProfile.ts:911`, LOW risk), and the test runner is `npx tsx --test src/core/*.test.ts` (`node:test`, README.md:20) — there is no `test` npm script today.

## 0.1 Binding constraints (CONTEXT.md §16 invariants, restated as build rules)

- **Byte-parity:** `quantizeBlock` default behavior, scale-search candidate order, and TIES trim must not change legacy encoder bytes. Every quant WP ships a fast/default tier that is byte-identical; quality tiers are opt-in.
- **Exact prune:** prune-percent stays `floor(pct·n)` rank-exact with index tie-break in `weightMath.applyBulkOp` and `moeEngine.transformExpertBinarySlice` (`:1206-1216`).
- **Additive-first:** new metrics are additive optional fields. No existing field of `ExpertSpectralScan` (`moeHealthEngine.ts:67`), `LayerDeepScanReport` (`:137`), `JournalEntry` (`types.ts:533`), or `BlockQuantCertificate` (`quantCodecs.ts:1351`) changes value or disappears. Old `.moex` manifests and journal entries keep working.
- **Evidence honesty:** `EvidenceLabel` (`types.ts:651`) — sampled → `approximate`, sine/noise probe → `synthetic`, needs activations → `calibration-required`. A label is upgraded only by changing the computation, never the copy.
- **HIGH/CRITICAL symbols** (table §0.2): impact re-run + full suite before and after; prefer new functions/files over editing these bodies.

## 0.2 Symbol risk register (GitNexus, this session; re-verify before editing)

| Symbol (file:line) | Risk | Impacted | Direct callers (verified) |
|---|---|---|---|
| `quantizeBlock` (`quantCodecs.ts:789`) | **CRITICAL** | 35 | `quantizeBlockWithCertificateAt`, `quantizeBlockWithCertificate`, tests |
| `projectHiddenVectorOrthonormal` (`moeEngine.ts:2438`) | **CRITICAL** | 4 | `transplantCrossArchExpert` (`:2700-2702`) only |
| `transformExpertBinarySlice` (`moeEngine.ts:1094`) | HIGH | 3 | store `editMoeExpert` (`useWeightLabStore.ts:1648`) + 17 test call sites |
| `transplantCrossArchExpert` (`moeEngine.ts:2513`) | HIGH | 4 | store `mixCrossArchExpert` (`:2139`), `executeMoeExpertStrategy` (`:2530`) |
| `computeSpectralMetricsFromMatrix` (`moeHealthEngine.ts:584`) | HIGH | 5 | `inspectExpertDeepHealth` (`:1048`) |
| `isTransposedRouterOverlay` (`moeEngine.ts:1383`, closure-local) | HIGH | 3 | `buildCompositeSegmentsWithExpertPatches` (`:1368`) |
| `findBestMatchingDonorSlot` (`expertProfile.ts:911`) | LOW | 3 | store `findBestProfileDonorSlot` (`:2497`) |
| `scanLayerExpertsDeepHealth` (`moeHealthEngine.ts:1451`) | LOW | 3 | store `scanMoeLayerDeepHealth` (`:2400`) |
| `buildModelHealthOverview` (`moeHealthEngine.ts:417`) | LOW | 2 | `MoEHealthPanel` (`:118`) |
| `quantizeBlockWithCertificate` (`quantCodecs.ts:1528`) | UNKNOWN (graph-miss) | 0 graph / 12 test | treat as MEDIUM; confirm by text search |

## 0.3 Global verification gate (every work package, PowerShell-accurate)

On this machine `npx tsc` resolves a stub (CONTEXT.md §17); use the explicit node path:

```powershell
node node_modules/typescript/bin/tsc --noEmit
npx tsx --test src/core/*.test.ts
npm run build
```

Per-phase additions (Playwright, ESLint, bundle check) are listed per work package and in Appendix C. Test-file convention: `src/core/phase<N>-<area>.test.ts`, `node:test` + `node:assert/strict`, seeded via `mulberry32` (`weightMath.ts:35`) — never `Math.random`. Lane convention (CONTEXT.md §14 swarm): one owner per file, disjoint test files, lead integrates store/UI wiring and runs the full gate.

---

# Phase 2 — Weight-only science

Goal: metrics computable from checkpoint bytes alone, with honest evidence labels, no calibration data. Three independent lanes (disjoint files), then lead-wired UI.

## WP 2.1 — AIMER scorer (`src/core/aimerScorer.ts`, new)

### Goal
Per-expert AIMER score `Σ|w| / √(N·Σw²)` over coupled gate+up+down weights, streamed with O(1) RAM, exact when fully covered and labeled `approximate` with coverage% when capped. UI surfaces a prune-first ranking in MoEHealthPanel.

### Step 0 (already executed for this spec — re-verify at build time)
Pruning direction verified against primary sources, 2026-12-09:
- llm-compressor docs (`docs.vllm.ai/projects/llm-compressor/.../aimer_expert_pruning`): "the experts with the **highest** scores in each layer are pruned"; formula `AIMER = sum(|w|) / sqrt(N * sum(w^2))` over gate+up+down; dtype restriction F16/BF16/F32/F64 only (packed/FP8 rejected — prune before quantizing).
- Paper (arXiv:2603.18492, Alg. 1 / Eq. 5): "we prune experts with larger AIMER scores"; score ∈ (0,1], =1 iff all |w| equal, →1/√N for one-hot concentration.
- Reference repo README (ZongfangLiu/AIMER): "Higher AIMER scores are treated as more removable." CONTEXT.md §13 ("Qwen: highest pruned") is therefore **correct**. Honesty consequence: AIMER is *inverted* vs REAP intuition — high AIMER = concentrated, replaceable weights = prune first; low AIMER = outlier-heavy/distinctive = keep. UI copy must say this verbatim; a test pins the direction (§ Tests NCT-8).

### Files
- CREATE `src/core/aimerScorer.ts` — scorer (pure async over TensorIO; no DOM imports).
- CREATE `src/core/phase2-aimer.test.ts`.
- EDIT `src/state/useWeightLabStore.ts` — new action `scoreMoELayerAimer` (near `inspectMoeExpertDeepHealth:2384` / `scanMoeLayerDeepHealth:2400`); builds `createTensorIO(model, {rawOverlays, layerOverrides, promotedDtypes})` mirroring the existing `createTensorIO` site at `:3472`. One owner.
- EDIT `src/components/MoEHealthPanel.tsx` — optional prop `onScoreLayerAimer`; AIMER chip in triage rows (`:963-965`, alongside REAP/HOPE text) and a short `AIMER x.xxx` token in layer-sweep rows (`:817`). Lead integrates.

### Algorithm
For expert *e*, concatenate w = gate ∪ up ∪ down elements (fused gate_up counts both halves — no split needed since the statistic is over the pooled multiset). Accumulate in Float64: `S1 = Σ|w|`, `S2 = Σw²`, `N` = elements actually read. `score = S2 > 0 ? S1 / √(N·S2) : null` (null = dead/zero expert, UI shows `—`). Streaming sources, in priority order:
1. Stacked single tensor (`resolveMoEProjectionTensor(layer, proj, e)`, `moeEngine.ts:636` — returns the stacked tensor): flat per-expert range `[e·perExpert, (e+1)·perExpert)` via `TensorIO.readFloatsRange` (`tensorIO.ts:428`) in 1M-element chunks. Handles `floatOverlays`/promoted dtypes and packed-FP4 sidecars internally (`readPackedFp4Range:371`).
2. Per-expert split tensors (`perExpertGateTensors` etc.): `readFloatsRange` over the whole split tensor (small by construction). Do NOT use `readExpertProjectionBytes` (`moeEngine.ts:700`) as the primary path — it materializes the full slice in RAM, defeating O(1) streaming on multi-GB checkpoints. Modes: `exact` iff N equals Σ `elementCount`-derived per-expert counts for all present projections; otherwise `approximate` with `coverage = N / expectedN`. Cap via `maxElementsPerExpert` (default: none). Missing projection (e.g. up-only fused layout) → score over present projections, noted in `evidenceNote` (never fabricate the absent third; llm-compressor rejects partial sets — we instead degrade loudly).

### API (proposed, `aimerScorer.ts`)
```ts
export interface ExpertAimerScore {
  expertIndex: number; score: number | null; elementCount: number;
  expectedElementCount: number; coverage: number; // [0,1]
  mode: 'exact' | 'approximate'; evidence: EvidenceLabel; evidenceNote?: string;
}
export interface AimerLayerResult {
  layerIndex: number; scores: ExpertAimerScore[]; mode: 'exact' | 'approximate';
  coverage: number; rankedPruneOrder: number[]; // descending score, ties: lower index first; nulls last
}
export async function scoreExpertAimer(io: TensorIO, layer: MoELayerRecord, expertIndex: number,
  opts?: { maxElementsPerExpert?: number }): Promise<ExpertAimerScore>;
export async function scoreLayerAimer(io: TensorIO, layer: MoELayerRecord,
  opts?: { maxElementsPerExpert?: number; onProgress?: (done: number, total: number) => void }): Promise<AimerLayerResult>;
```
Evidence: `exact` only for full-coverage F32/F16/BF16/F64 reads; quantized-storage decode (packed FP4/int4) → `approximate` + note "decoded from quantized storage". Determinism: Float64 accumulation in fixed chunk order; tie-break lower expertIndex.

### Tests (`phase2-aimer.test.ts`, in-memory `UnifiedModel` + raw F32 tensors via TensorIO)
- NCT-1 equal-magnitude expert (±1 pattern) → score exactly 1.0 (within 1e-12), mode exact.
- NCT-2 one-hot expert → score = 1/√N (within 1e-9) — lowest of the fixture set.
- NCT-3 scale invariance: ×1000 rescale → identical score (≤1e-12 rel.).
- NCT-4 ordering: crafted 4-expert layer (uniform, gaussian-ish, spiky, one-hot) → `rankedPruneOrder` = [uniform, …, one-hot] descending; dead (all-zero) expert last + null.
- NCT-5 chunk-boundary equivalence: chunk sizes 1 / 3 / 1024 elements → bit-identical Float64 sums (accumulate per-chunk then add; order fixed by element index).
- NCT-6 approximate mode: cap at 10% → mode `approximate`, coverage 0.1±ε; on uniform data score ≈ exact; on skewed-first-half data score differs (documents sampling risk).
- NCT-7 split-tensor layout (per-expert gate/up/down tensors) scores identically to stacked layout with same values.
- NCT-8 direction pin: `rankedPruneOrder[0]` is the equal-magnitude expert, with a comment citing llm-compressor ("highest pruned") so a future refactor cannot flip it.

### Risks / gotchas
- `resolveMoEProjectionTensor` returns a misleading `isPacked: true` for router (`moeEngine.ts:642`); do not branch on that flag for projections — branch on tensor identity/shape. (HIGH-adjacent code; this WP only *calls* it.)
- Stacked-tensor element math must use `logicalShape` (GGUF `ne` reversal via `ggufNeToLogicalShape`, `types.ts:140`), not raw `shape`.
- AIMER over *edited* overlays: TensorIO options must include current overlays or scores go stale after edits (panel already resubscribes on `editRevision`, `:175`).

**Dependencies:** none (Phase-2 entry point). **Effort:** M (2–3 days). **Gate:** §0.3 + `phase2-aimer` green; existing 149 tests untouched.

## WP 2.2 — Randomized spectral health (`moeHealthEngine.ts`, additive)

### Goal
Sketch-estimated stable rank and a *gated* heavy-tail α with xmin/KS/bootstrap CI, surfaced as additive fields on `ExpertSpectralScan`. Legacy α (d≤16 Gram+Jacobi, `computeSpectralMetricsFromMatrix:584`, **HIGH risk**) is not modified in any way.

### Files
- EDIT `src/core/moeHealthEngine.ts` — new exported `computeRandomizedSpectralHealth` + private helpers; additive optional fields on `ExpertSpectralScan` (`:67`) and `LayerDeepScanExpertRow` (`:121`); populate inside `inspectExpertDeepHealth` (`:1048`, LOW-risk caller chain via `scanLayerExpertsDeepHealth:1451`) immediately after the legacy call at `:1152`, consuming the *same* `decodeProjectionSample` (`:748`) outputs — no new reads, no sampler change (Invariant 7: capped-prefix alignment with siblings is preserved). `audit JSON` (`buildHealthAuditJsonReport:1699`) picks additive fields up automatically if serialized — verify no allowlist strips them.
- CREATE `src/core/phase2-spectral.test.ts`.
- EDIT `src/components/MoEHealthPanel.tsx` (lead) — findings chip only when primary and randomized α diverge (see below); no layout restructuring (`:494-621` grid untouched).

### Algorithm
Input: decoded sample `W` (Float32Array, rows×cols from `decodeProjectionSample`; cap 8192 elements today — the sketch is cheap at this size and honest about it).
1. **Sketch:** width `q = min(64, min(rows,cols)+10)`; Ω (cols×q) Gaussian via Box–Muller over `mulberry32(seed)` (reuse pattern `moeEngine.ts:1220-1224`; `seed = 0x5EED ^ (layerIndex<<16 | expertIndex)`, overridable for tests).
2. **Power iteration:** `Y = WΩ`; 2 rounds `Y = W(WᵀY)` with modified Gram–Schmidt QR re-orthonormalization after each multiply (thin QR, q columns).
3. **Singular values:** `B = QᵀW` (q×cols); eigenvalues of `BBᵀ` (q×q PSD) via existing `computeSymmetricEigenvaluesDesc` (`:528`) → `σ̂ᵢ²`; `σ̂` descending.
4. **Stable rank:** `sr = ‖W‖²F / σ̂₁²`, `‖W‖²F` computed exactly (Float64 over the sample). Only σ̂₁ carries sketch error; label `approximate`.
5. **Deflated tail:** drop top-4 σ̂ (spikes), tail λ = remaining σ̂ᵢ² (≥60 values at q=64). **Gate:** `tailCount ≥ 50` AND `Σln(λᵢ/xmin) > 1e-6`, else `randomAlpha = null`, `alphaStatus = 'insufficient-tail' | 'degenerate-tail'` (flat spectrum: all λ equal ⇒ log-sum 0 — distinct status, never a fake α=6.0; note the legacy estimator's `rawAlpha … : 6.0` fallback at `:676` is *not* copied).
6. **xmin/KS:** candidates = tail quantiles 30..90th pct (step 5); for each, Hill α(xmin), KS distance between empirical tail CDF and fitted Pareto `1−(xmin/x)^α`; pick min-KS xmin (ties → larger xmin). Report `tailXmin`, `tailKs`.
7. **Bootstrap CI:** B=200 resamples of tail λ with replacement (`mulberry32(seed ^ 0xB007)`), xmin fixed, percentile 95% CI. Deterministic per seed.

### API (proposed)
```ts
export interface RandomizedSpectralHealth {
  stableRank: number | null;            // null iff ‖W‖²F == 0
  randomAlpha: number | null;
  randomAlphaCi: [number, number] | null;
  alphaStatus: 'ok' | 'insufficient-tail' | 'degenerate-tail' | 'zero-matrix';
  tailEigenCount: number; tailXmin: number | null; tailKs: number | null;
  sketchWidth: number; seed: number; evidence: 'approximate';
}
export function computeRandomizedSpectralHealth(weights: Float32Array, rows: number, cols: number,
  opts?: { seed?: number; sketchWidth?: number; powerIters?: number; deflateTopK?: number }): RandomizedSpectralHealth;
```
Additive fields on `ExpertSpectralScan`: `stableRankApprox?: number | null`, `randomAlpha?: number | null`, `randomAlphaCi?: [number, number] | null`, `randomAlphaStatus?: RandomizedSpectralHealth['alphaStatus']`, `tailEigenCount?: number`. `LayerDeepScanReport` gains `meanStableRank: number | null` (computed in `scanLayerExpertsDeepHealth`). Panel: warn-finding (evidence `approximate`) iff both αs non-null and `|randomAlpha − weightWatcherAlpha| > 0.75`.

### Tests (`phase2-spectral.test.ts`, pure-matrix fixtures — no model needed)
- RST-1 rank-1 (`W = u·vᵀ`, 64×64): `stableRank ≈ 1 ± 2%`.
- RST-2 identity×2 (64×64): `‖W‖²F = 64·4`, σ̂₁≈2 ⇒ `stableRank ≈ 64 ± 5%`; flat tail ⇒ `alphaStatus = 'degenerate-tail'`, `randomAlpha = null`.
- RST-3 zero matrix → `alphaStatus='zero-matrix'`, all nulls, no NaN anywhere.
- RST-4 gate: 8×8 input (q=18 <50 tail) → `'insufficient-tail'`.
- RST-5 determinism: same seed → bit-identical CI; different seed → stableRank within 1%.
- RST-6 Pareto fixture: eigenvalues drawn from known α=2.5 Pareto (seeded inverse-CDF matrix via diagonal σ construction) → recovered `randomAlpha ∈ [2.0, 3.0]`, CI contains 2.5, `tailKs < 0.15`.
- RST-7 legacy untouched: `computeSpectralMetricsFromMatrix` output on fixed fixture equals pre-WP golden values (copy expectations from `phase0-health.test.ts` patterns).

### Risks / gotchas
- Sample is a capped prefix (`sampleReadCapBytes = 131072`, `:1072`) — tail is prefix-biased; that is exactly why evidence is `approximate`, forever.
- Gram–Schmidt on q=64 columns of length ≤8192 is fine; do not "optimize" into Householder in this WP.
- `computeSymmetricEigenvaluesDesc` is shared with the HIGH-risk legacy path — call only, never edit.

**Dependencies:** none hard (shares `mulberry32` only). **Effort:** L (3–4 days). **Gate:** §0.3 + RST-7 golden parity; panel divergence chip verified on demo model.

## WP 2.3 — Router geometry (`src/core/routerGeometry.ts`, new)

### Goal
Weight-only router structure: per-expert/hidden norms in both orientations, cosine duplicate detection (|cos| > 0.9), and a z-loss proxy that is labeled `synthetic`.

### Files
- CREATE `src/core/routerGeometry.ts`; CREATE `src/core/phase2-routerGeometry.test.ts`.
- EDIT `src/state/useWeightLabStore.ts` (lead, optional wiring) — action `analyzeRouterGeometryForLayer(layerIndex)` feeding `MoEHealthPanel` a findings block; geometry reads via existing router tensor resolution (`layer.routerTensor`).

### Algorithm / reuse (Phase-0 scatter logic)
Orientation predicates mirror `isTransposedRouterOverlay` (`moeEngine.ts:1383-1392`, **HIGH risk — copy the predicate, do not refactor the original in this WP**): 2-D, `role === 'ffn_router'`, `blockElements === 1`, `shape[0] !== shape[1]`.
- `[E,H]` ("EH"): expert vector = contiguous row *e* (offset `e·H·elemBytes`).
- `[H,E]` ("HE", transposed): expert vector = strided column *e* — the exact inverse gather of the export scatter at `moeEngine.ts:1400-1402` (`h*E*elemBytes + e*elemBytes`). A test asserts gather∘scatter = identity on bytes.
- Square (`shape[0] === shape[1]`): `orientation = 'unknown-square'`; report row-wise norms with an explicit warning field (never guess silently). Metrics: expert norms `‖r_e‖₂`, hidden norms `‖c_h‖₂` (Float64 accumulators); `deadExperts` (norm = 0); cosine pairs over expert vectors (E≤256 ⇒ ≤32k pairs, trivial); pairs with `|cos| > 0.9` → `duplicatePairs`; connected components via union-find at the same threshold → `clusters`. Zero-norm experts are excluded from cosine (undefined) and listed as dead — never emit cos=1.0 artifacts (Invariant 9 spirit: degenerate inputs → null/list, not fake scores). **z-loss proxy:** Switch-Transformer z-loss is `mean(logsumexp(logits)²)` over tokens. Weight-only proxy: `zProxy = mean_e (logsumexp(r_e))²` over raw router rows `r_e`, evidence **`synthetic`**, note "isotropic weight probe — not token logits; true z-loss requires activations". This is a magnitude regularizer heuristic, labeled as such.

### API (proposed)
```ts
export type RouterOrientation = 'EH' | 'HE' | 'unknown-square';
export interface RouterGeometryReport {
  layerIndex: number; orientation: RouterOrientation;
  expertNorms: number[]; hiddenNorms: number[];
  deadExperts: number[];
  duplicatePairs: { a: number; b: number; cosine: number }[];
  clusters: number[][]; zLossProxy: number;
  evidence: EvidenceLabel; evidenceNote: string;
}
export function analyzeRouterGeometry(matrix: Float32Array, rows: number, cols: number,
  expertCount: number, opts?: { duplicateCosThreshold?: number }): RouterGeometryReport;
export function detectRouterOrientation(logicalShape: number[], expertCount: number): RouterOrientation;
```
Caller supplies the decoded router matrix (existing decode paths); orientation check uses `detectRouterOrientation` against `logicalShape` before interpreting rows/cols.

### Tests (`phase2-routerGeometry.test.ts`)
- RTR-1 duplicate-row fixture: rows 1 and 3 identical ⇒ `duplicatePairs` contains (1,3) with cos≈1.0; same cluster; no other pairs.
- RTR-2 transposed fixture: known 4×3 [H,E] matrix ⇒ `expertNorms` equal hand-computed column norms; `detectRouterOrientation([4,3], 3) = 'HE'`.
- RTR-3 square 3×3 ⇒ `'unknown-square'` + warning present; row norms still reported.
- RTR-4 one all-zero expert row ⇒ in `deadExperts`, absent from all pairs, no NaN.
- RTR-5 orthogonal experts ⇒ `duplicatePairs = []`, clusters all singletons.
- RTR-6 `evidence === 'synthetic'` and note mentions non-token probe (label pin).
- RTR-7 gather/scatter round-trip on random bytes (property vs `moeEngine` offsets).

### Risks / gotchas
- Duplicating the orientation predicate creates drift risk vs `moeEngine.ts:1383`; mitigate with a cross-reference comment + RTR-7 sharing fixture constants.
- Real routers have `bias` tensors; geometry over weight only — note in `evidenceNote`.

**Dependencies:** none. **Effort:** S–M (1–2 days). **Gate:** §0.3 + RTR-1..7. **Phase-2 integration (lead):** wire store actions + panel chips; full gate; refresh Graphify (`graphify update .`) and GitNexus (`analyze --skip-git`).

---

# Phase 3 — Matching & transplant done right

Sequencing inside the phase: **3.1 first** (telemetry gates 3.2/3.4 and feeds 4.2/4.3), then 3.2 ∥ 3.3, then 3.4. Everything calibration-dependent is *imported* (BYOT), never faked: absent sidecar ⇒ existing sampled heuristics keep their current labels.

## WP 3.1 — BYOT telemetry schema (`src/core/byotTelemetry.ts`, new)

### Goal
A versioned import format (+ validator + store slot) for offline/GPU-produced telemetry: imatrix `Σx²` per channel, HOPE F-matrix, REAP saliencies, local-Hessian `H_b` blocks, ACTMat cross-covariance. Total payload < 5 MB (CONTEXT.md §13).

### Files
- CREATE `src/core/byotTelemetry.ts`; CREATE `schemas/byot.schema.json` (beside `schemas/moex.schema.json`); CREATE `src/core/phase3-byot.test.ts`.
- EDIT `src/state/useWeightLabStore.ts` — state `byotTelemetry: ByotTelemetry | null`, `byotStatus: 'idle' | 'loaded' | 'error'`, actions `importByotTelemetry(data)`, `clearByotTelemetry()`, helper export `getLayerByot(layerIndex)`. Reference data, **not** journaled (same class as `gradModel` secondary context, `useWeightLabStore.ts:232`).

### Format spec (v1 normative: JSON; binary layout specified + reader implemented)
Envelope `weightlab-byot/1`:
```jsonc
{
  "schema": "weightlab-byot/1",
  "modelTag": "string (free-form provenance, e.g. HF repo id)",
  "provenance": { "source": "string", "capturedAt": "ISO-8601", "tokenCount": 0 },
  "layers": {
    "12": {
      "imatrixGate": [/* len = hiddenDim, Σx² per input channel */],
      "imatrixUp":   [/* len = hiddenDim */],
      "imatrixDown": [/* len = intermediateDim */],
      "hopeF":       [/* E×E row-major, Fij = mean(gi·gj·‖fi‖·‖fj‖) over co-selections */],
      "reapSaliency":[/* len = E, Sj = mean( gj(t)·‖fj(t)‖₂ ) */],
      "hessianBlocks": { "blockSize": 16,
        "gate": [/* nBlocks×256 row-major symmetric Hb */], "up": [], "down": [] },
      "actMatCov": { "crossCov": [/* hiddenDst×hiddenSrc row-major Σt yt·xtᵀ */],
                     "srcHiddenDim": 0, "dstHiddenDim": 0 }
    }
  }
}
```
Binary `.byotb`: 16-byte header `magic 'WLBY' | version u16 | blockCount u16 | reserved u32`, then blocks `{tag u32, layer u16, proj u8, field u8, rows u32, cols u32, f32LE data…}` tags: `1=imatrix 2=hopeF 3=reap 4=hessian 5=crossCov`. Limits: JSON ≤ 5 MB raw; decoded element budget 4M (≈ `MAX_SAFE_DECODED_FLOATS`, `quantCodecs.ts:1535`); all numbers finite.

### Validator + API (proposed)
```ts
export interface ByotLayerTelemetry { imatrixGate?: Float64Array; imatrixUp?: Float64Array;
  imatrixDown?: Float64Array; hopeF?: Float64Array; reapSaliency?: Float64Array;
  hessianBlocks?: { blockSize: number; gate?: Float64Array; up?: Float64Array; down?: Float64Array };
  actMatCov?: { crossCov: Float64Array; srcHiddenDim: number; dstHiddenDim: number }; }
export interface ByotTelemetry { schema: 'weightlab-byot/1'; modelTag: string;
  provenance: { source: string; capturedAt: string; tokenCount?: number };
  layers: Map<number, ByotLayerTelemetry>; }
export interface ByotExpectedDims { hiddenDim: number; intermediateDim: number; expertCount: number }
export function validateByotTelemetry(raw: unknown,
  expectedByLayer: Map<number, ByotExpectedDims>): { ok: boolean; errors: string[]; telemetry?: ByotTelemetry };
export function parseByotJson(text: string, expected): …; export function parseByotBinary(bytes: Uint8Array, expected): …;
```
Validator checks (error strings carry `layers.<i>.<field>` paths): schema tag; integer layer keys; exact vector lengths vs expected dims (from `extractMoEArchitecture`, `moeEngine.ts:315` — caller supplies dims, validator stays model-agnostic); F symmetry `|Fij−Fji| ≤ 1e-6·max(1,|Fij|)`; F/Hb diagonals ≥ 0 (Hb > 0 after loading, WP 4.2); finite everywhere; size/element budgets. Unknown extra fields ignored (forward-compat).

### Tests (`phase3-byot.test.ts`)
- BYT-1 minimal valid fixture (1 layer, all fields tiny) → parses; `getLayerByot` shape.
- BYT-2 wrong imatrix length → error names `layers.0.imatrixGate`.
- BYT-3 asymmetric F (one off-diag perturbed) → symmetry error.
- BYT-4 NaN / negative diagonal / >5 MB JSON → three distinct errors.
- BYT-5 binary round-trip: test-local encoder → `parseByotBinary` equals JSON parse.
- BYT-6 unknown layer in file but not in `expectedByLayer` → kept, flagged in errors? Spec decision: **error** (fail closed — silent half-loads caused Phase-0-class bugs).

### Risks / gotchas
- Dims drift (model changed after calibration): `modelTag` is advisory only; the length/dim validator is the real guard. Never index telemetry by position unchecked.
- Float64Array storage: a 5 MB JSON of floats is ~100 MB in memory transiently during `JSON.parse` — acceptable, but parse off the file-input event, show progress toast.

**Dependencies:** none (gates 3.2, 3.4, 4.2, 4.3). **Effort:** M (2–3 days). **Gate:** §0.3 + BYT-1..6.

## WP 3.2 — HOPE QP solver (`src/core/hopeSolver.ts`, new; gated on BYOT F)

### Goal
True HOPE prune-set selection `min pᵀFp s.t. p∈{0,1}^E, Σp=k` (k = prune count) via capped-simplex projected gradient + rounding + 2-opt swaps. Pure function of F — enabled in UI only where `ByotLayerTelemetry.hopeF` exists (WP 3.1). Without F, the existing sampled twin-cosine heuristic (`inspectExpertDeepHealth`, `realHopeUniqueness`) is unchanged and keeps its current evidence label.

### Algorithm (verified against llm-compressor HOPE docs)
Objective/gradient: `f(p)=pᵀFp`, `∇f=2Fp` (F symmetrized `(F+Fᵀ)/2` on entry). Lipschitz `L = 2·λmax(F)` (power iteration, seeded `mulberry32`); step `η = 1/L`. Projection onto capped simplex `{0≤p≤1, Σp=k}`: bisect τ (60 iters) s.t. `Σ clamp(vᵢ−τ,0,1) = k`. Iterate ≤500 or `‖Δp‖∞ < 1e-7`. Rounding: k largest relaxed `pᵢ` (ties → lower index first — deterministic). 2-opt swaps: with prune set P / keep K, swap gain for (i∈P, j∈K) computed from F row-sums over P/K in O(1) amortized per candidate via maintained row sums `rᵢ = Σ_{j∈P} Fᵢⱼ`; apply best strictly-negative swap; ≤20 passes; stop when none. Non-PSD guard: if power iteration / Jacobi check finds `λmin < 0`, shift `F ← F + |λmin|·I` (binary objective unchanged since `Σ pᵢ² = k` on vertices) and record `shifted: true` in the result — documented, never silent.

### API (proposed)
```ts
export interface HopeSolveResult { pruneSet: number[]; objective: number;
  relaxed: Float64Array; iterations: number; shifted: boolean;
  method: 'projected-gradient+2opt'; }
export function solveHopePruneSet(F: Float64Array, expertCount: number, pruneCount: number,
  opts?: { seed?: number; maxIters?: number }): HopeSolveResult;
export function hopeObjective(F: Float64Array, expertCount: number, pruneSet: readonly number[]): number;
```

### Tests (`phase3-hope.test.ts`) — brute-force oracle for small E
- HOP-1 E≤10, seeded random PSD F (A·Aᵀ), all k: solver objective ≤ brute-force optimum + 1e-9 (compare objective, not set identity — ties allowed).
- HOP-2 diagonal F ⇒ prune set = k smallest diagonals (reduces to REAP exactly).
- HOP-3 k=0 → empty; k=E → all; objective matches `hopeObjective`.
- HOP-4 asymmetric input → symmetrized result equals solving pre-symmetrized F.
- HOP-5 determinism: same seed ⇒ identical set/objective; negative-eigenvalue F ⇒ `shifted=true` and objective still ≤ brute optimum of the *shifted* problem.

### Risks / gotchas
- Relaxed optimum can be far from integral at high sparsity (40–50% is HOPE's home turf per llm-compressor) — 2-opt is load-bearing; do not ship rounding-only.
- E up to 256: F is 256² Float64 = 512 KB — fine in memory; solver O(iters·E²) ≈ 33M ops worst case, acceptable on click, not per-keystroke.

**Dependencies:** WP 3.1 (gating/UI only; solver core independent). **Effort:** M (2–3 days). **Gate:** §0.3 + HOP-1..5 (brute-force oracle is the acceptance bar).

## WP 3.3 — Hungarian expert matching (Worker-ready pure TS)

### Goal
Weight-only optimal bipartite expert matching (Jonker–Volgenant) replacing the sampled-greedy search inside `findBestMatchingDonorSlot` (`expertProfile.ts:911`, **LOW risk**, 1 direct caller: store `findBestProfileDonorSlot:2497`), with a greedy fallback and a coupled-permutation primitive for gated-MLP neuron alignment.

### Files
- CREATE `src/core/expertMatching.ts` — **purity constraint:** no TensorIO/DOM/store imports (type-only imports from `moeEngine.ts` allowed) so the module can move into a Web Worker unchanged in Phase 3.3b. CREATE `src/core/phase3-matching.test.ts`.
- EDIT `src/core/expertProfile.ts` — new `buildExpertCostMatrix` (read-only addition reusing `computeComparativeExpertProfile:568`, `loadActiveExpertMatrices:462`, `loadDonorSlotMatrices:498`, `cosineSim:199`); rewrite `findBestMatchingDonorSlot` internals behind its existing signature/return shape.
- EDIT `src/state/useWeightLabStore.ts` (lead) — `executeMoeExpertStrategy:2530` gains `matching?: 'stride' | 'hungarian'` (default `'stride'` = today's behavior, byte-identical for saved strategies). `findBestProfileDonorSlot:2497` unchanged API.

### Cost model
Target experts a∈[0,n), donor slots b∈[0,m). Tier-A cost (v1, main thread): `C[a][b] = 1 − |cosCoupled(a,b)|` where cosCoupled pools sampled floats from gate+up+down (row-prefix samples via existing loaders; coupled sign: single sign per expert pair from gate+up — mirrors Invariant 6). Optional BYOT hook: if `reapSaliency` present for target layer, `C[a][b] -= 0.1·normSaliency[a]` (REAP preference breaks cost ties toward salient targets) — hook only, default weight 0. Evidence: sampled ⇒ `approximate` (result carries it). Full n·m profile computation via `computeComparativeExpertProfile` per pair (65k calls at 256×256) is **not** the v1 path — it remains the single-pair scorer inside `findBestMatchingDonorSlot`.

### Solver: Jonker–Volgenant + greedy fallback
Rectangular assignment by square-padding to `N=max(n,m)`; dummy cost = 2.0 (the maximum real cost, since cos∈[−1,1] ⇒ C∈[0,2]) so dummies never steal a real match; dummy assignments discarded and counted. JV implementation: standard shortest- augmenting-path with potentials (u/v duals), column reduction init; all tie-breaks by lowest index. Validation: explicit permutation check (each row/col assigned once); any failure ⇒ `greedyMatching` (global-min-edge iterative, same tie-breaks) and `method:'greedy'`. Threshold: N>256 or `opts.preferGreedy` ⇒ greedy directly.

### API (proposed)
```ts
export interface ExpertMatchingResult { assignment: Map<number, number>;
  matchedPairs: { target: number; donor: number; cost: number }[];
  totalCost: number; dummyCount: number; method: 'jonker-volgenant' | 'greedy'; }
export function solveExpertMatching(cost: Float64Array, rows: number, cols: number,
  opts?: { preferGreedy?: boolean }): ExpertMatchingResult;
export function greedyMatching(cost: Float64Array, rows: number, cols: number): ExpertMatchingResult;
/** Gated-MLP neuron permutation: ONE perm π applied to gate rows, up rows, down columns. */
export function applyNeuronPermutation(gate: Float32Array, up: Float32Array, downT: Float32Array,
  ffnDim: number, hiddenDim: number, perm: readonly number[]): void;
```
`findBestMatchingDonorSlot` keeps its exact current signature/return (`expertProfile.ts:921`): internally build the 1×m cost row for the active expert, solve (argmin ≡ JV on 1×N), map the winning slot back through `computeComparativeExpertProfile` *once* to fill `profileCosine`/`latentGapPercent` (existing test at `expertProfile.test.ts:131` must pass unmodified). New export `findMatchingDonorSlots(...)` (full bipartite) serves the strategy executor.

### Tests (`phase3-matching.test.ts`)
- MAT-1 JV vs brute-force permutations, n≤8, seeded random costs: equal optimal cost.
- MAT-2 rectangular 3×5 and 5×3: `matchedPairs.length = min(n,m)`, no dummy leakage.
- MAT-3 dummy-cost trap: all real costs > 0 ⇒ still matches min(n,m) real pairs.
- MAT-4 greedy fallback: forced `preferGreedy` + corrupted-cost path (NaN → error, not silent fallback); greedy result is a valid partial permutation.
- MAT-5 compat: `findBestMatchingDonorSlot` on existing `expertProfile.test` fixture returns same slot (or documented-equivalent slot with ≥ profileCosine).
- MAT-6 neuron-perm invariance: `applyNeuronPermutation` then `simulateSwiGLUProfile` (`expertProfile.ts:378`) output identical (≤1e-6) for random perm — proves the shared-π constraint across gate/up/down.

### Risks / gotchas
- Cost sampling bias is the ceiling on match quality; label `approximate` everywhere.
- JV is the easiest code in this roadmap to get subtly wrong — MAT-1 brute force is non-negotiable; keep the implementation textbook, not clever.
- Worker move (3.3b, out of scope): cost-matrix builder yields rows via async generator so transport needs no redesign later.

**Dependencies:** none hard (BYOT hook optional). **Effort:** L (4–5 days). **Gate:** §0.3 + MAT-1..6; `gitnexus impact findBestMatchingDonorSlot` re-run (LOW).

## WP 3.4 — Rectangular Procrustes transplant, gated mode (ACTMat)

### Goal
A **new** alignment method solving orthogonal Procrustes from supplied ACTMat cross-covariance (BYOT `actMatCov`), badged unverified until KL-validated. Legacy tap-fold behavior (`projectHiddenVectorOrthonormal`, **CRITICAL**, 4 impacted) is untouched; saved strategies keep byte-identical results.

### Files
- CREATE `src/core/procrustesAlign.ts`; CREATE `src/core/phase3-procrustes.test.ts`.
- EDIT `src/core/moeEngine.ts` — add `'procrustes_actmat'` to `CrossArchAlignmentMethod` (`:21`); optional `procrustes?: { crossCov: Float64Array; srcHiddenDim: number; dstHiddenDim: number }` on `transplantCrossArchExpert` options (`:2513`); branch **before** the legacy calls at `:2700-2702` only when the new method is selected. Add optional `alignmentEvidence`/`alignmentNote` to `MoETransferProvenance` (`:42`).
- EDIT `src/components/MoEWorkspace.tsx` (lead) — method entry beside `:122` with honest copy ("ACTMat Procrustes — requires BYOT covariance; unverified until KL check"), disabled unless BYOT actMatCov present for the donor/target pair.

### Math (orientation pinned by recovery tests — the "Theseus conventions" step)
Paired activations X (n×dSrc), Y (n×dDst); cross-covariance `M = YᵀX` (dDst×dSrc; BYOT stores exactly this, WP 3.1). Semi-orthogonal R (dSrc×dDst) minimizing `‖XR − Y‖²F`: if dSrc ≤ dDst require `RRᵀ = I_dSrc`; else `RᵀR = I_dDst`. Solution via SVD `M = UΣVᵀ` ⇒ **`R = V·Uᵀ`** under this M-definition (transposing the M-definition transposes R — the classic footgun). Step 0 (before any UI exposure): recovery fixtures with known Q (square, tall 2048→1024, wide 1024→2048, Qwen-shaped 3584→2048) must reconstruct Q̂=Q ≤1e-6 — test names encode dims so the convention is auditable. SVD implementation: eigendecomposition of `MMᵀ` — full cyclic-Jacobi with vectors for d≤1024; above that, WP 2.2's randomized sketch machinery (top-r subspace, evidence `approximate`). Residual gate: `‖RRᵀ−I‖F < 1e-4` asserted pre-transplant; failure ⇒ typed error, no silent fold fallback. Application: replace the three `projectHiddenVectorOrthonormal` applications (gate rows, up rows, downT hidden axis) with R when method=`procrustes_actmat`; missing covariance ⇒ throw (fail closed).

### Badge path (unverified-alignment honesty)
`bridgeLabel` becomes e.g. `ACTMat-Procrustes (unverified)`; provenance `alignmentEvidence='calibration-required'` until KL validation passes: `evaluateLayerExpertsKL` (`expertEvaluator.ts:598`) on the transplanted expert vs fold-baseline same-budget transplant — passes iff mean KL ≤ fold baseline; then evidence upgrades to `approximate` (still not `exact` — probes are synthetic).

### Tests (`phase3-procrustes.test.ts`)
- PRO-1 rotation recovery: square/tall/wide/Qwen-dims, known Q, `‖R̂−Q‖ ≤ 1e-6`.
- PRO-2 semi-orthogonality residuals < 1e-10 on fixtures; covariance-only path (from `M` built in-test) equals paired-sample path.
- PRO-3 missing covariance with method selected ⇒ throws; method unset ⇒ legacy byte-identical (existing transplant tests green, incl. `phase0-moeEngine`).
- PRO-4 sketched path (d=2048>1024): residual < 1e-3, evidence `approximate`.
- PRO-5 provenance carries `alignmentEvidence='calibration-required'` pre-KL.

### Risks / gotchas
- **CRITICAL** `projectHiddenVectorOrthonormal`: impact re-run mandatory; the new branch must leave the legacy code path textually/behaviorally untouched.
- Exhaustive switches over `CrossArchAlignmentMethod` (store/UI) — grep all sites (`MoEStrategyPanel`, `MoEWorkspace`, evaluator) and add the new member explicitly.
- Covariance from a *different* layer/dims than the transplant ⇒ WP 3.1 dims validator + an explicit dims equality assert here.

**Dependencies:** WP 3.1 (ACTMat), WP 2.2 sketch (optional, d>1024). **Effort:** L (5–7 days). **Gate:** §0.3 + PRO-1..5 + full transplant regression suite byte-identical.

---

# Phase 4 — Quantization perfection

Sequencing: **4.1 → 4.2 → 4.3** (shared option plumbing), 4.4 independent experiment. The single rule for this whole phase: **default = today's bytes.** Every quality tier is opt-in per operation, and certificates always.describe the bytes actually written.

## WP 4.1 — Exhaustive ScaleSearch tier (126 → enumeration rule)

### Goal
Opt-in exhaustive FP4 scale search with first-class plumbing through `quantizeBlock` (**CRITICAL**, 35 impacted), the certificate path, and store settings — without changing a single default byte.

### Correction applied (see §0.1)
Today: MXFP4 = {base−1, base, base+1} (`searchMXFP4Scale:742`); NVFP4 = {base, amax/4, base±1..±4} deduped (`searchNVFP4SubblockScale:766`); strict `<` keeps the earliest candidate on ties (load-bearing for parity). Tiers are therefore defined as:
- `fast` (default): candidate lists **verbatim as today**.
- `exhaustive`: MXFP4 — all E8M0 codes 0..254 ascending (255 candidates; 255/NaN excluded per `:749` guard); NVFP4 — all UE4M3 codes 0..127 ascending (128). Strict `<`, ascending order ⇒ ties resolve to the smallest code. (CONTEXT.md's "126" is superseded; if the lead wants 126 = 128 − {0, 127}, that is a one-line candidate-set change — flagged as Open Question Q1, recommendation: 255/128.)

### Files
- EDIT `src/core/quantCodecs.ts` (CRITICAL — impact first): `searchMXFP4Scale(values, opts?)`, `searchNVFP4SubblockScale(values, offset, opts?)` with `QuantSearchOptions { tier?: 'fast' | 'exhaustive' }`; `quantizeBlock(values, dtype, opts?)` (3rd param optional ⇒ all existing callers get `fast`); `quantizeBlockWithCertificateAt(values, dtype, blockIndex, blockElements, opts?)` threading the **same** opts into both `quantizeBlock` and the `buildBlockCertificate` rerun (`:1426`, `:1435`) — divergence here is the #1 footgun (cert would describe fast bytes while file holds exhaustive bytes, breaking Invariant 1's spirit); `encodeFloat32ToTensorBytesWithCertificates(values, dtype, opts?)` (`:1939`); `encodeFloat32ToTensorBytes(values, dtype, opts?)` (`:1787`, optional 3rd param). `BlockQuantCertificate` (`:1351`) gains optional `searchTier?: 'fast' | 'exhaustive'`.
- EDIT `src/core/moeEngine.ts` — `MoEExpertEditOp` (`:191`) requantizing variants (scale/clamp/prune/noise) gain optional `quantTier?`, forwarded at the encode site (`:1229`). **HIGH-risk** `transformExpertBinarySlice`: additive optional field only.
- EDIT `src/state/useWeightLabStore.ts` (lead) — state `quantSearchTier: 'fast' | 'exhaustive'` (in-memory v1, default `'fast'`) + setter; UI select in `MoEWorkspace` edit controls + summary strings already surface tier via cert chip.
- CREATE `src/core/phase4-scalesearch.test.ts`.

### Tests (`phase4-scalesearch.test.ts`)
- SS-1 **byte-parity golden:** `fast` (and omitted opts) byte-identical to today on seeded fixtures for MXFP4/NVFP4/Q8_0 (existing `phase0-quant` + `phase1-certificates` must pass unmodified — that is the parity proof).
- SS-2 exhaustive SSE ≤ fast SSE per block (seeded random blocks, incl. amax=0 block: pin exhaustive behavior — code 0 scale, SSE 0).
- SS-3 certificate truthfulness: `quantizeBlockWithCertificate(v, 'MXFP4', {tier:'exhaustive'})` ⇒ `certificate.scaleCode` equals an independent brute-force argmin recomputed in-test via `dequantizeBlock` round-trip; `searchTier==='exhaustive'`; `scaleEnergy` consistent.
- SS-4 tie behavior: crafted block with two equal-SSE scales ⇒ smallest code wins.

### Risks / gotchas
- CRITICAL `quantizeBlock`: any edit must keep the fast candidate order and strict-`<` semantics bit-for-bit. Perf: exhaustive is 255×16 ops/block — fine per-edit, but the setting must be visibly opt-in (UI copy: "slower, better MSE").

**Dependencies:** none. **Effort:** M (2–3 days). **Gate:** §0.3 with SS-1 parity across the *entire* pre-existing suite (zero golden changes allowed).

## WP 4.2 — Local-Hessian scales with BYOT covariance

### Goal
FP4 scale candidates scored by `errᵀ H_b err` (per-block 16×16 Hessian from BYOT) instead of plain SSE, same tier machinery as WP 4.1, with clean MSE fallback.

### Algorithm / files
- EDIT `src/core/quantCodecs.ts` — extend `QuantSearchOptions`: `{ tier?; hessianForBlock?: (blockIndex: number) => Float64Array | null; objective?: 'mse' | 'local-hessian' }`. Inside `searchNVFP4SubblockScale`/`searchMXFP4Scale` variants: candidate scoring `Σᵢⱼ eᵢ Hᵢⱼ eⱼ` (e = dequantized−orig for the candidate scale); H symmetrized and diagonal-loaded `H + λI`, `λ = 1e-3·mean(diag H)` (PD guard). `BlockQuantCertificate` gains `objective?: 'mse' | 'local-hessian'`. NVFP4 micro-blocks are 16-wide ⇒ Hb alignment is exact; MXFP4 32-wide blocks use `H = blockdiag(H₁₆, H₁₆)` from two BYOT blocks (documented approximation) — or MSE if only one block supplied.
- EDIT `src/core/moeEngine.ts` / store (lead) — v1 wires hessian **only on full-tensor paths** (`encodeFloat32ToTensorBytesWithCertificates` callers: promote/bulk), where block indices align trivially with BYOT `hessianBlocks`. Expert-slice path needs tensor-global→slice-local block offset mapping (audit in 4.2b); until then slice edits fall back to MSE with a toast note. Never guess offsets.
- CREATE `src/core/phase4-hessian.test.ts`.

### Tests (`phase4-hessian.test.ts`)
- LH-1 `H = I` ⇒ bytes identical to MSE tier (parity pin).
- LH-2 `H = diag(w)` seeded random w ⇒ chosen scale minimizes weighted SSE vs in-test brute force over all codes.
- LH-3 missing/null Hessian ⇒ MSE bytes; non-PD H (negative eigenvalue fixture) ⇒ loaded result deterministic (same code across runs).
- LH-4 certificate `objective==='local-hessian'` iff path taken; MSE path omits it.

**Dependencies:** WP 3.1 (Hb import), WP 4.1 (option plumbing). **Effort:** M–L (3–4 days). **Gate:** §0.3 + LH-1 parity + full suite.

## WP 4.3 — AdaRound-lite per edited block (`src/core/adaroundLite.ts`, new)

### Goal
Greedy code-flip rounding refinement under supplied covariance, applied **per edited block only**, with damping, a covariance-quality badge, and a hard white-noise no-op guard (no fake gains from diagonal/identity covariance).

### Algorithm
Stage: values x (block n≤32), dtype ∈ {MXFP4 (32), NVFP4 (16/sub-block), Q8_0 (32)} — v1 scope only; other dtypes return badge `unsupported-dtype` unchanged.
1. RTN baseline: `bytes0 = quantizeBlock(x, dtype)`; dequantize ⇒ codes→values q₀.
2. Covariance Σ (n×n) from BYOT Hb block (WP 4.2 plumbing) or diag(imatrix); damp: `Σ ← Σ + λI`, `λ = 0.05·mean(diag Σ)` (configurable, documented).
3. Cost `C(e) = eᵀΣe`, `e = q − x`. Steepest-descent flips: per pass (≤3), for each i try step `δᵢ⁺ = deq(codeᵢ+1) − qᵢ`, `δᵢ⁻ = deq(codeᵢ−1) − qᵢ` (nonuniform FP4 steps via code-table neighbors); `ΔC = 2δ(Σe)ᵢ + δ²Σᵢᵢ`; apply the single best negative flip, update `e` and `Σe` incrementally; stop when no ΔC < −1e-12·C₀.
4. Safety asserts: final C ≤ initial C (else return RTN bytes); flips applied at code level then re-encoded — final bytes must dequantize to the flipped q (test-enforced). Guards/badges (`covarianceBadge`):
- `white-noise-noop`: offdiag ratio `‖Σ−diag Σ‖F / ‖Σ‖F < 1e-3` ⇒ **zero flips** (identity/diagonal covariance cannot beat RTN on correlated error — claiming gains there would be dishonest; imatrix-diag input lands here unless paired Hb exists).
- `diagonal-only`: diag from imatrix but ratio computed on a *supplied* full Σ… (v1: unreachable unless Hb present; reserved for future imatrix-covariance import).
- `full-covariance`: Hb path, ratio ≥ 1e-3, PD after damping.
- `unsupported-dtype` / `no-covariance`: RTN bytes unchanged.

### API (proposed)
```ts
export interface AdaRoundResult { bytes: Uint8Array; flippedIndices: number[];
  initialWeightedSse: number; finalWeightedSse: number;
  covarianceBadge: 'full-covariance' | 'white-noise-noop' | 'unsupported-dtype' | 'no-covariance'; }
export function adaroundBlock(values: Float32Array, dtype: string, covariance: Float64Array | null,
  opts?: { damping?: number; maxPasses?: number }): AdaRoundResult;
```
Integration: post-pass hook in the certificate encode path when `opts.adaround && covariance` — implement as wrapper used by `quantizeBlockWithCertificateAt` only under explicit opt (default off ⇒ parity). `BlockQuantCertificate` gains `adaround?: { flips: number; badge: string }`.

### Tests (`phase4-adaround.test.ts`)
- AR-1 Σ=I ⇒ zero flips, bytes == `quantizeBlock` (white-noise guard pin).
- AR-2 correlated fixture (seeded 4×4-ish block embedded in 16-block): ≥1 flip, weighted SSE strictly decreases; final ≤ initial asserted.
- AR-3 single-flip optimality: after pass 1, no remaining single flip improves (brute-force check in-test on tiny block).
- AR-4 singular Σ (all zeros) ⇒ damping path: bounded flips, final C ≤ initial C.
- AR-5 Q4_K (unsupported v1) ⇒ badge + RTN bytes; MXFP4/NVFP4/Q8_0 round-trip `dequantizeBlock(result.bytes)` matches flipped q within fp tolerance.

### Risks / gotchas
- Code-level flip bugs corrupt blocks silently — AR-5 round-trip is mandatory per dtype.
- Σ alignment (BYOT block index vs slice-local index): same rule as WP 4.2 — full-tensor paths v1; misaligned ⇒ `no-covariance` fallback, never shifted indexing.

**Dependencies:** WP 3.1, WP 4.1 (options), WP 4.2 (Hb plumbing shared). **Effort:** L (4–6 days). **Gate:** §0.3 + AR-1..5; default-off parity across suite.

## WP 4.4 — FWHT (QuaRot-style)
rotation fusion experiment

### Goal
Calibration-free Hadamard rotation experiment on demo models with a pre-registered KL validation protocol. This is an *experiment behind a flag*, not a shipping default: no behavior changes unless `fwhtExperiment` is explicitly enabled.

### Honest scope (fusion points that are actually valid)
Rotation `x̂ = Hx` (normalized Walsh-ordered FWHT, `H/√n`) fuses only across **linear** pairs. Valid v1 fusions:
1. **Hidden → gate/up columns:** `Ŵ = W·Hᵀ` with input pre-rotated — exact identity pre-quantization: `(WHᵀ)(Hx) = Wx`. Applies to expert gate/up projections.
2. **Dense attention o/v pairs** where model shape permits (same pattern). Explicitly **invalid**: rotating the intermediate (post-SiLU) channel space on the gate/up side, since SiLU(gate)·up is nonlinear — a Hadamard mix there is *not* fusible. QuaRot-style residual-stream rotation (embedding/lm_head pair) is out of scope for v1 and must not be claimed. Eligible dims: powers of two only; else skip+log. Also note: expert weights are stored quantized — rotating *decoded* weights then requantizing (`Ŵ` → encode) is the measurement; the runtime float identity above is the algebraic baseline the KL protocol tests against.

### Files
- CREATE `src/core/fwhtRotation.ts` — `fwhtInPlace(v: Float32Array, seed)` (random sign flips + Walsh–Hadamard, in-place, n power-of-two assert), `rotateGateUpColumns(...)` pure helpers. CREATE `src/core/phase4-fwht.test.ts`.
- EDIT `src/core/moeEngine.ts` (flag-gated branch only, default off) + `src/state/useWeightLabStore.ts` — `fwhtExperiment: boolean` (default false); affected journal summaries tagged `(FWHT experiment)`.

### KL validation protocol (pre-registered pass criteria)
Fixtures: offline demo models from `demoModels.ts` (`loadDemoModel:990`, Inkling/Qwen virtual fixtures). For each of ≥2 fixtures × 3 seeds: quantize baseline vs FWHT-rotated+quantized expert slices; run `evaluateLayerExpertsKL` (`expertEvaluator.ts:598`) before/after. **Pass:** mean KL(rotated) ≤ mean KL(baseline) on every fixture AND cert MSE on rotated blocks reported (improvement expected from outlier spreading but not required). **Fail ⇒ experiment stays flag-off, results recorded in test comments; no UI claim.** Report table (fixture × seed × KLΔ × MSEΔ) lands in the WP test file header.

### Tests (`phase4-fwht.test.ts`)
- FW-1 involution: `fwht(fwht(v)) == v` (≤1e-6); energy preserved `‖Hv‖=‖v‖`.
- FW-2 fused-linear identity pre-quantization on random matrices ≤1e-5.
- FW-3 non-power-of-two dim ⇒ typed skip, no mutation.
- FW-4 protocol test on micro fixture (small dims for CI speed): KL assertion per pass criteria; skipped-large marker for the full protocol (documented command).

### Risks / gotchas
- `transformExpertBinarySlice` is HIGH-risk; flag-gated branch must be provably inert when off (suite parity with flag off is the gate).
- SiLU non-fusibility (above) is the most likely place for a future contributor to over-claim — the module doc-comment must state it.

**Dependencies:** WP 4.1 optional. **Effort:** M–L (3–5 days, mostly validation). **Gate:** §0.3 (flag off = parity) + FW-1..4; protocol table recorded either way.

---

# Phase 5 — Proof & polish

Sequencing: **5.4 (tsconfig part) first** — strict must be green before CRITICAL-path work in Phase 4 ideally, and certainly before 5.5/5.6; then 5.1 → 5.2 → 5.3 ∥ 5.5 → 5.6. (If Phase 5 is pulled forward, 5.4-lockfile + 5.3 are safe standalone early wins.)

## WP 5.1 — Structured certificates into `JournalEntry`

### Goal
Certificates stop living only in summary strings (`cert MSE … clip N`, `moeEngine.ts:1242`) and become structured journal data, forward/backward compatible.

### Files / schema
- EDIT `src/core/types.ts` — additive optional fields on `JournalEntry` (`:533`): `quantCertificates?: BlockQuantCertificate[]` (import type from `quantCodecs.ts`), `quantCertificateSummary?: { blocks: number; mseAgg: number; clipCount: number; searchTier?: string; objective?: string; adaroundFlips?: number }`, `patchRecords?: PatchRecord[]` (WP 5.2 shares this extension).
- EDIT `src/core/moeEngine.ts` — `transformExpertBinarySlice` return type gains additive `certificates?: BlockQuantCertificate[]` (HIGH-risk symbol; optional field, existing consumers unaffected — impact re-run mandatory). Its internal aggregate loop (`:1236-1242`) already computes over the full array; return it.
- EDIT `src/state/useWeightLabStore.ts` — populate at **every** journaling site: `pushJournal` passthrough (`:955`) plus the sites that bypass or predate it: `editMoeExpert` (`:1721`), `commitFloatEdit` (`:1198`), `pasteMoeClipboard` (`:1931`, `:2090`), `executeMoeExpertStrategy` (`:2653`), and the manual entry in `injectMoexExpertIntoActiveModel` (`:3024` — constructs `JournalEntry` directly, easy to miss). Step 0: grep `pushJournal({` + `JournalEntry = {` to enumerate sites.
- EDIT `src/components/MetadataLedgerWorkspace.tsx` (lead) — cert chip in journal rows when summary present (MSE/clips/tier/objective).

### Migration care
Optional fields ⇒ old entries (and any persisted journal snapshots via wmap export) remain valid; missing ⇒ UI renders today's summary-only row. Step-0 audit: find journal serialization in `wmapCodec.ts`/`useWeightLabStore.ts` (`generateWmapSnapshot`) — if journal is serialized, add the new fields to the serializer or document explicit drop-on-export with a test. Never bump a version byte for an additive optional field.

### Tests (`phase5-journalCerts.test.ts`, core-level)
- JC-1 legacy-shaped entry (no new fields) type-checks and round-trips JSON.
- JC-2 `transformExpertBinarySlice` (scale op on F32 slice) returns certificates whose aggregate matches the existing summary-string MSE (parity of numbers).
- JC-3 summary builder: empty certs ⇒ summary undefined; clips>0 reflected.

**Dependencies:** WP 4.1 (tier field), WP 4.2/4.3 (objective/adaround fields). **Effort:** S–M (1–2 days). **Gate:** §0.3 + JC-1..3; HIGH-impact re-run on `transformExpertBinarySlice`. **Risk:** missing the `:3024` manual entry site — mitigated by the Step-0 grep, enforced in review checklist (Appendix C).

## WP 5.2 — Patch-ledger undo/redo rebuild + full-layer paste gating

### Goal
Fix the documented Phase-1 limitation: `patchLedgerRef` is append-only and goes stale across undo/redo/model-switch (store comment `:254-258`), causing false-positive conflict aborts. Ledger becomes *derived from the journal*; full-layer paste and `commitFloatEdit` get ledgered via composite-segment hashing.

### Verified current state
- `registerPatches` (`useWeightLabStore.ts:261`): `mergePatchSets` (`patchAlgebra.ts:154`) or toast-abort. `makePatchRecord` sites: paste single-expert (`:2010`), inject (`:2942`). NOT ledgered: full-layer paste branch (comment `:1958`), `commitFloatEdit` (`:1164`), `editMoeExpert` (`:1648`).
- `undo:3067`/`redo:3168` restore overlay maps from journal snapshots; model load clears journal (`setJournal([])`, `:417`) — ledger currently survives all of these.

### Design
1. **Derived ledger:** `rebuildPatchLedger(entries: JournalEntry[]): PatchRecord[]` in `patchAlgebra.ts` — replay entries in `seq` order, collecting each entry's `patchRecords` (WP 5.1 field) through `mergePatchSets` incrementally (conflicts during replay are impossible by construction — they were gated at write time). Store calls it after every `undo`/`redo`/model-load and whenever `journal` changes shape; `patchLedgerRef.current = rebuild…`. Old entries without `patchRecords` contribute nothing (grandfathered, documented).
2. **Ledger the gaps:** `editMoeExpert` registers its slice ranges; `commitFloatEdit` registers the bounding interval of changed elements (over-approximation documented; byte range via dtype spec `getDtypeSpecForName`, `quantCodecs.ts:1965`).
3. **Full-layer paste gating via composite-segment hashing:** after-value is `CompositeByteSegment[]` (`types.ts:351`). Digest = SHA-256 over the concat of per-segment `(kind, length, sha256hex(segmentBytes))` — segmentation-invariant by construction (same bytes, different splits ⇒ same digest). Segment hashing: `bytes` direct; `slice` streamed in 4 MB chunks from `ByteSliceSource.readSlice` (`types.ts:292`) with an incremental hasher (extend `src/core/sha256.ts` if it lacks one — Step 0 check; else chunked `sha256Bytes`, `weightMath.ts:725`, only for ≤64 MB segments and document the cap). Register one `PatchRecord` per tensor: `byteStart=0, byteEnd=tensor.byteLength, afterSha256=compositeDigest` — but `PatchRecord` (`patchAlgebra.ts:45`) semantics are per-byte-range with literal `afterBytes`; whole-tensor records must **not** materialize multi-GB `afterBytes`. Spec: add `PatchRecord.afterBytes?: Uint8Array` → optional with `afterSha256` authoritative when bytes absent; `mergePatchSets` idempotence (`:93-105`, hash-equality) already works hash-only. Conflict copy updated: "…overlaps full-layer composite `…` (digest …)".

### Tests (`phase5-patchLedger.test.ts`)
- PL-1 regression: edit A → undo → paste different-bytes over A's range ⇒ **no abort** (today's stale-ledger bug, now fixed).
- PL-2 edit A → undo → redo ⇒ conflicting paste aborts again (ledger rebuilt on redo).
- PL-3 segmentation invariance: same logical bytes as 1 segment vs 3 segments ⇒ identical composite digest; different bytes ⇒ different digest.
- PL-4 replay equivalence: seeded random op sequence (push/undo/redo) ⇒ derived ledger equals incremental ledger at every step (property-style, core-only harness with fake entries — no React rendering).
- PL-5 model-switch: cleared journal ⇒ empty rebuilt ledger.

### Risks / gotchas
- Hashing a multi-GB layer on paste is O(layer) — acceptable (paste already copies segments); stream chunks, never materialize.
- `PatchRecord` shape change is additive-optional; `patchAlgebra` tests (`phase1-patchAlgebra.test.ts`) must pass unmodified.

**Dependencies:** WP 5.1 (journal extension). **Effort:** M (3 days). **Gate:** §0.3 + PL-1..5; manual paste→undo→paste smoke on demo model.

## WP 5.3 — Delete duplicate `moex.ts` (after interop test migration)

### Goal
Remove `src/core/moex.ts` (~1,100 lines) once its unique test coverage is ported. **Verified:** production importers of `moexCodec.ts`: store (`useWeightLabStore.ts:57`), `MoEXExtractorPanel.tsx:35`. Production importers of `moex.ts`: **none**. Sole importer of `./moex` is `moex.test.ts:19` (14 symbols); it also imports `./moexCodec` (`:24`: `extractExpertsToMoex`, `parseMoex`, `validateMoexManifestAgainstExpxSchema`). `moeEngine.test.ts`, `moexCodec.test.ts`, `phase1-fingerprint.test.ts` use codec only.

### Migration plan (test-by-test, do not bulk-move)
1. Inventory `moex.test.ts` cases into three buckets: - **Portable to codec:** header/alignment/checksum assertions with codec equivalents (`alignUp64` exists at `moexCodec.ts:657`; `MOEX_MAGIC`/`MOEX_HEADER_BYTES`/ `MOEX_ALIGNMENT` at `:33-35` mirror `MOEX_MAGIC_TEXT`/`MOEX_HEADER_BYTE_LENGTH`/ `MOEX_ALIGNMENT_BYTES`; `parseMoex:1937` covers header parse validation; `MoEXVerificationReport:621` covers checksum verification). - **moex.ts-unique API:** `serializeToMoex:554` (serializes caller-supplied `MoexExpertTensorInput[]` — codec's `extractExpertsToMoex:1420` instead extracts from a `UnifiedModel`; different inputs), `deserializeMoex:953`, `parseMoexBinaryHeader:927`, `computeMoexSha256Hex:432`. - **Interop:** serialize with moex.ts → parse with codec (and vice versa) — the cases that justify keeping both alive until now.
2. Create temporary `src/core/moexInterop.test.ts` holding buckets 2+3 verbatim (importing both modules); run green §0.3. This is the safety snapshot.
3. Port bucket-2 assertions onto codec equivalents where semantics match; where the input-API genuinely differs (manual tensor lists), decide per-case: replicate via a minimal in-test `UnifiedModel` fixture + `extractExpertsToMoex`, or drop with a written justification in the test header (never silent deletion).
4. Port bucket-1 into `moexCodec.test.ts` appends; bucket-3 interop cases that passed in step 2 become codec self-round-trip cases (`extractExpertsToMoex` → `parseMoex` → `verifyMoexChecksums`-equivalent report assert). If any interop case proves the old writer emitted bytes the codec reader rejects (or vice versa), **stop** — that is a format bug to fix in codec, not a deletion.
5. Delete `src/core/moex.ts`; grep `from './moex'` / `core/moex'` ⇒ zero hits (exclude `moexCodec`). `schemas/moex.schema.json` stays (codec validates inline schema `MOEX_EXPX_JSON_SCHEMA:162`; file is documentation/contract).
6. Refresh graphs: `graphify update .`; `gitnexus analyze --skip-git` (node/edge counts will drop — expected, note in PR).

### What breaks
Only `moex.test.ts` (moved). Nothing in prod. If step 4 surfaces interop failures, deletion blocks until codec handles legacy moex.ts-written archives — check `parseMoex` tolerance for old manifests (CONTEXT Invariant 10: fingerprints optional-but-validated).

**Dependencies:** none (parallel-safe). **Effort:** S (1 day incl. test porting care). **Gate:** §0.3 green with moex.ts absent; test count ≥ 149 − (justified drops, listed).

## WP 5.4 — Tooling: ESLint, Prettier, CI, tsconfig strict, package hygiene

### 5.4a ESLint flat config — TS 7.0.2 caveat VERIFIED (websearch, Dec 2026)
`package.json:36` pins `typescript ^7.0.2`. **typescript-eslint (8.7x) does not support TS 7.0**: peer range is `typescript >=4.8.4 <6.1.0`, and TS 7.0 ships **no JS compiler API** (`require('typescript')` ⇒ `{version, versionMajorMinor}` only), so a forced install then crashes at lint start ("typescript-eslint does not support TS 7.0"). `--legacy-peer-deps` does not fix it. Options:
- **A (recommended, Microsoft-documented two-alias):** `"typescript": "npm:@typescript/typescript6@^6.0.2"` (ESLint gets the TS6 API) + `"@typescript/native": "npm:typescript@^7.0.2"` (your `tsc` stays 7.0.2), plus `"overrides": { "@typescript/native": "$@typescript/native" }` to prevent nested nightly copies (field-reported). DevDeps: `eslint ^10`, `typescript-eslint ^8.7x`, `@eslint/js`. Verify: `npx tsc --version` ⇒ 7.0.2; `npm ls typescript` clean.
- **B (simplest):** pin `typescript ^6.0.2`, single compiler; lose TS7 speed.
- **C:** Oxlint only (no TS API needed) — fast, but rule parity differs; react-hooks rules still want ESLint. Not recommended as sole linter here. Decision gate for lead: **A**, with B as fallback if bun dev flow breaks under aliases (CI is npm-based, see 5.4c, so bun parity is a local-dev concern only). Flat config `eslint.config.js` (v1, deliberately non-type-checked): `@eslint/js` recommended + tseslint recommended; ignores `dist/`, `graphify-out/`, `.gitnexus/`, `node_modules/`; `no-unused-vars` error (aligns with tsconfig below), `no-explicit-any` warn. Scripts: rename today's `"lint": "tsc --noEmit"` (`:12`) to `"typecheck"`, new `"lint": "eslint ."`, add `"test": "tsx --test src/core/*.test.ts"`.

### 5.4b Prettier — config first, enforce later
Add `.prettierrc` matching observed style (`semi`, `singleQuote`, `trailingComma: "all"`, `printWidth: 100`) + `prettier` devDep. CI runs `prettier --check` in **warn-only** mode for one phase; mass-reformat (if any) is a separate chore commit — never mixed with functional diffs on a ~52k-LOC tree. Scripts: `"format:check"`.

### 5.4c CI workflow + lockfile parity (`.github/workflows/ci.yml`, new)
```yaml
jobs: check: runs-on: ubuntu-latest
  steps: checkout@v4; setup-node@v4 {node-version: 22, cache: npm}
    - run: npm ci            # needs package-lock.json — generate + commit (step below)
    - run: npm run typecheck
    - run: npm run lint
    - run: npm test
    - run: npm run build
```
Today: `bun.lock` present, `package-lock.json` absent, `.github/` absent, and this folder is **not a git repo** (CONTEXT §17) — the workflow lands now and activates on first push. Parity procedure (Step 0, blocking): `npm install --package-lock-only`, then diff resolved majors for `react`, `three`, `vite`, `typescript` between `bun.lock` and `package-lock.json`; pin ranges in `package.json` until they agree; commit the lockfile. Never hand-edit the lockfile.

### 5.4d tsconfig strict + noUnusedLocals (8 hits — reproduced this session)
Probe (whole project): `node node_modules/typescript/bin/tsc --noEmit --strict --noUnusedLocals --noUnusedParameters` ⇒ **exactly 8 errors**, matching CONTEXT.md §13. Current `tsconfig.json` has neither `strict` nor unused flags. The 8 hits:
| # | File:line | Code | Fix |
|---|---|---|---|
| 1 | `src/components/ComparativeExpertProfileView.tsx:798` | TS6133 `p` | remove param/use `_p` |
| 2 | `src/components/LayerAlignmentMapView.tsx:470` | TS6133 `g` | remove param/use `_g` |
| 3 | `src/components/MoEHealthPanel.tsx:19` | TS6133 `DemoModelId` import | delete import |
| 4 | `src/core/binary3DLayout.ts:409` | TS6198 destructure all-unused | drop binding |
| 5 | `src/core/hfProxyCore.ts:1177` | TS6133 `E2M1_MAGNITUDE_LUT` | delete const (verify no textual refs) |
| 6 | `src/core/moeEngine.test.ts:6` | TS6192 whole import unused | delete import decl |
| 7 | `src/core/tensorEditor3DLayout.ts:303` | TS6133 `floats` | remove/use `_floats` |
| 8 | `src/state/useWeightLabStore.ts:89` | TS6133 `quantizeBlock` import | delete import |
Enablement order: fix 8 → run `--strict` alone (expect clean, since combined probe showed only these 8) → set `"strict": true, "noUnusedLocals": true, "noUnusedParameters": true` in `tsconfig.json`. If `--strict`-alone surfaces new hits (e.g. in tests), fix them in the same WP — no excludes escape hatch without lead approval.

### 5.4e Package hygiene
- Rename `"name": "react-example"` (`package.json:2`) → `"weightlab"`; grep `react-example` repo-wide first (config/docs may reference it).
- Remove `"@google/genai": "^2.4.0"` (`:15`) and `"motion": "^12.23.24"` (`:22`): **verified zero imports in `src/**` this session** (grep `@google/genai`, `from 'motion'`, `from "motion"` ⇒ empty). Re-grep at implementation; then `npm install` (regenerates lockfile per 5.4c) + full gate.
- Add `"engines": { "node": ">=22" }` (Vite 8 needs 20.19+/22.12+; `@types/node ^22.14` already present, `:29`) + `.node-version` containing `22`.

**Dependencies:** none (tsconfig part recommended *before* Phase 4). **Effort:** M (2–3 days). **Gate:** §0.3 + `npm run lint` + CI-mirror commands all green locally; lockfile parity table in PR.

## WP 5.5 — Bundle code-splitting (React.lazy + Vite 8 rolldown groups)

### Goal
Break the single 1.92 MB / 534 kB-gzip chunk (CONTEXT.md §18) into lazy workspace chunks + a dedicated three.js vendor chunk, with enforced budgets.

### Verified current state
`App.tsx` statically imports everything (`:15-31`): all 5 three.js `Scene3D*` components, `MoEWorkspace` (→ `MoEXExtractorPanel`, `Scene3D*`), `ExportVerifyModal` (always in graph, conditionally mounted `:583`). `vite.config.ts` has **no `build` section** (custom `copy-unbundled-src-assets` plugin `:15-29` must be preserved verbatim).

### React.lazy plan (module-level `lazy()` only — never inside render)
```tsx
const MoEWorkspace = lazy(() => import('./components/MoEWorkspace'));
const GradientsWorkspace = lazy(() => import('./components/GradientsWorkspace'));
const AblationWorkspace = lazy(() => import('./components/AblationWorkspace'));
const DiffMergeWorkspace = lazy(() => import('./components/DiffMergeWorkspace'));
const MetadataLedgerWorkspace = lazy(() => import('./components/MetadataLedgerWorkspace'));
const ExportVerifyModal = lazy(() => import('./components/ExportVerifyModal'));
const Scene3DModel = lazy(() => import('./components/Scene3DModel'));
const Scene3DNeurons = lazy(() => import('./components/Scene3DNeurons'));
const Scene3DHeightmap = lazy(() => import('./components/Scene3DHeightmap'));
const Scene3DTensorEditor = lazy(() => import('./components/Scene3DTensorEditor'));
const ArchitectureGraph = lazy(() => import('./components/ArchitectureGraph'));
```
Suspense boundaries: (a) around the `workspaceTab` switch (`App.tsx:500-576`), fallback card with `data-testid="workspace-loading"`; (b) around the lens switch (`:350-469`); (c) modal (fallback `null` — it mounts only when `exportOpen`). Keep static: `TopBar`, `LeftExplorer`, `RightInspector`, `HeatmapCanvas`, `DistributionView`, `NumericGrid` (studio core path). Named-export components need `.then(m => ({ default: m.X }))` adapters — enumerate per component at build time.

### Vite 8 config (syntax verified vs Rolldown `codeSplitting` docs, Dec 2026)
`manualChunks` object form is removed/deprecated in Vite 8; use groups:
```ts
// vite.config.ts — inside defineConfig return, alongside existing plugins/resolve/server
build: {
  rolldownOptions: { output: { codeSplitting: { groups: [
    { name: 'vendor-three', test: /node_modules[\\/]three[\\/]/, priority: 30 },
    { name: 'vendor-react', test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/, priority: 20 },
    { name: 'vendor-icons', test: /node_modules[\\/]lucide-react[\\/]/, priority: 10 },
  ] } } },
}
```

### Budgets (acceptance thresholds, enforced by `scripts/check-bundle.mjs`, new)
Plain node script scanning `dist/assets/*.js` (name→gzip via `node:zlib`), exit 1 on breach; wired into CI after `npm run build`. Honest framing: default lens is `3d-model` (`App.tsx:350`), so three.js loads on first paint with a model anyway — budgets are therefore: **entry+react+three first-load ≤ 700 kB gzip**; each lazy workspace chunk **≤ 150 kB gzip additional**; total ≤ 534 kB×1.05 + three-split delta documented. If first-load misses, the lever is default lens → `heatmap` (lead decision Q2, not a silent change).

**Dependencies:** WP 5.4 (CI home for budget check). **Effort:** M (2 days). **Gate:** `npm run build` + `node scripts/check-bundle.mjs` + WP 5.6 lazy-route flows.

## WP 5.6 — Playwright smoke E2E (3 flows)

### Goal
Boot/demo/edit/MoE/export smoke coverage against the real server, hermetic (offline demo fixtures only, HF proxy blocked), in CI as its own job.

### Files
- CREATE `playwright.config.ts`, `e2e/smoke.spec.ts`; devDep `@playwright/test`; CI step `npx playwright install --with-deps chromium` (cache `~/.cache/ms-playwright`).
- Selector plumbing (small): add `data-testid` where absent — demo-load button in `LeftExplorer`, tensor rows (`data-testid="tensor-row"` + name attr), export button (`TopBar.tsx:71`, currently text-only "Export & Verify"). Existing hooks to reuse: `data-testid="moe-health-panel"` (`MoEHealthPanel.tsx:264`), `expert-spectral-audit` (`:456`), `layer-deep-batch-scan` (`:738`), tablist `aria-label="Studio visualization lenses"` (`App.tsx:251`).

### Server fixture strategy (`server.ts` verified: express, `PORT` env ?? 3000)
CI/prod mode (default): `webServer: { command: 'npx tsx server.ts', url: 'http://localhost:4173/api/health', env: { PORT: '4173', NODE_ENV: 'production' }, reuseExistingServer: false, timeout: 120_000 }` — serves built `dist/` (`server.ts` IS_PROD branch), so CI runs `npm run build` first. Local dev override `E2E_DEV=1`: unset NODE_ENV (Vite middleware mode) + `DISABLE_HMR=true` (per `vite.config.ts:39`) on PORT 3000. Health probe uses the real `GET /api/health` ⇒ `{ok:true}` endpoint.

### Flows (each asserts zero `pageerror`; console errors collected, three.js WebGL headless warnings allowlisted by exact pattern)
1. **boot + demo load:** goto `/` → header visible → click demo-load testid → tensor list non-empty (`loadDemoModel`, `demoModels.ts:990`, fully offline) → canvas container mount assert. Route-abort all `/api/hf/**` (hermetic).
2. **tensor select + edit:** select first tensor row → inspector shows dtype → lens tab `grid` (role=tab) → select a cell → bulk-scale ×1.0 apply → journal/edit-count increments (`TopBar` editCount) → Undo enabled → click Undo → edit-count decrements. (Minimal-mutation: ×1.0 keeps bytes stable while exercising the commit+undo path.)
3. **MoE tab + export modal:** click MoE workspace tab → `moe-health-panel` visible (demo MoE fixture) → click Export & Verify → modal `role="dialog"` visible → close via button → dialog gone. (With WP 5.5: also assert `workspace-loading` fallback disappears — lazy chunk resolved.)

**Dependencies:** WP 5.5 (lazy routes), WP 5.4 (lockfile/CI). **Effort:** M (2–3 days). **Gate:** `npx playwright test` green locally (prod-mode webServer) + CI `e2e` job.

---

## Appendix A — Sequencing & lane plan

```
Phase 2 (parallel lanes, disjoint files):  2.1 aimerScorer.ts ∥ 2.2 moeHealthEngine.ts (additive) ∥ 2.3 routerGeometry.ts
→ lead: store wiring + panel chips → full gate → graph refresh
Phase 5.4-tsconfig (strict)  [pull forward: before Phase-4 CRITICAL edits]
Phase 3:  3.1 byotTelemetry ─┬─ 3.2 hopeSolver        ─┐
                             ├─ 3.3 expertMatching     ├─ 3.4 procrustesAlign (ACTMat)
Phase 4:  4.1 scalesearch ── 4.2 hessian ── 4.3 adaround ∥ 4.4 fwht (flag-off experiment)
Phase 5:  5.1 journal certs ── 5.2 patch ledger ∥ 5.3 delete moex.ts ∥ 5.5 splitting ── 5.6 playwright
```
Every CRITICAL/HIGH symbol edit: `gitnexus impact` before, `detect_changes` before commit-equivalent, full §0.3 gate after. Graphs refreshed at each phase boundary (`graphify update .` + `gitnexus analyze --skip-git`).

## Appendix B — Verification gate commands per phase (add to §0.3)

| Phase | Extra gate |
|---|---|
| 2 | new `phase2-*.test.ts` green; demo-model panel smoke (manual) |
| 3 | `phase3-*.test.ts` incl. brute-force oracles (HOP-1, MAT-1, PRO-1); legacy transplant suite byte-identical |
| 4 | SS-1/LH-1/AR-1 parity pins; full pre-existing suite zero golden changes |
| 5 | `npm run lint` + `prettier --check` (warn) + `check-bundle.mjs` + `playwright test` |

## Appendix C — Open questions for the lead (with recommendations)

- **Q1 (WP 4.1):** exhaustive counts — implement 255 (MXFP4) / 128 (NVFP4) as spec'd, or honor CONTEXT's "126" (=128−{0,127} for NVFP4 only)? *Recommend enumeration rule (255/128).*
- **Q2 (WP 5.5):** if first-load budget misses because default lens is `3d-model`, flip default lens to `heatmap`? *Recommend: measure first; decide with numbers.*
- **Q3 (WP 5.4a):** ESLint path A (two-alias TS6/TS7) vs B (pin TS6)? *Recommend A; fallback B if bun local flow breaks.*
- **Q4 (WP 3.3):** Tier-A cost sampling density (rows sampled per expert) — accuracy vs interactive latency tradeoff; default 32 rows/expert, tune on Qwen demo fixture.
- **Q5 (WP 5.2):** whole-tensor composite records change `PatchRecord` semantics (hash-only `afterBytes`) — confirm `patchAlgebra` consumers all honor hash-only records before enabling full-layer gating.

## Appendix D — Reference corrections log (for CONTEXT.md §13 on next edit)

Compress into §13 at next CONTEXT.md refresh: (1) ±4→per-dtype candidate sets; (2) 126→255/128 enumeration; (3) `coupled_svd_procrustes` label honesty; (4) α≥50 needs the WP 2.2 sketch (legacy d≤16 untouched); (5) AIMER direction = highest-pruned (verified, §WP 2.1 Step 0); (6) typescript-eslint ✗ TS 7.0.2 — WP 5.4a two-alias plan; (7) `quantizeBlockWithCertificate` UNKNOWN = graph-miss.
