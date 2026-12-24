# Graph Report - weightsmith (2)  (2026-12-09)

## Corpus Check
- 104 files · ~406,140 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: .example 1, (none) 1, .lock 1)

## Summary
- 1703 nodes · 4550 edges · 139 communities (88 shown, 51 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 90 edges (avg confidence: 0.84)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- MOEX Serializer Core
- byotTelemetry.ts
- Neuron Synapse 3D Scene
- MoE Health Panel UI
- quantCodecs.ts
- expertEvaluator.ts
- MoEStrategyPanel.tsx
- GGML Type Registry
- tensorIO.ts
- ONNX/SafeTensors Protobuf Codecs
- Whole-Model 3D Scene
- ColormapName
- MOEX Schema & Layout Standards
- App Shell & Studio Lenses
- phase3-procrustes.test.ts
- Export & Verify Modal
- Demo Model Fixtures
- Metadata Ledger UI
- Tensor Editor 3D Layout
- Dev Dependencies
- hfProxyCore.ts
- hfProxyCore.test.ts
- MoE Engine: Health & Patches
- Virtual GGUF Byte Sources
- Comparative Expert Profiling
- Strategy & Profile Tests
- byteSource.ts
- routerGeometry.ts
- types.ts
- TypeScript Config
- MOEX Container Spec Docs
- patchAlgebra.ts
- GGUF Binary Reader
- Runtime Dependencies
- hopeSolver.ts
- MoEExpertEvaluatorPanel.tsx
- moeEngine.ts
- Master Plan: Bit-Level Editing
- App
- encodeFloat32ToTensorBytes
- MoE Workspace Shell
- Export/Overlay Bug History
- useWeightLabStore.ts
- Phase0 Quantization Tests
- Quantization Bug History
- expertMatching.ts
- phase2-spectral.test.ts
- expertStrategy.ts
- GGUF Layout Standard Docs
- MOEX Extractor UI Logic
- MoEHealthPanel.tsx
- Project Roadmap & Milestones
- NPM Scripts
- phase2-live.test.ts
- Audit: Silent Zero Fallbacks
- Audit: Synthetic Probe Fakes
- Graphify In This Repo
- Unsolved Bugs Ledger
- Profile & Strategy Docs
- Evaluator & Swap Docs
- Master Plan: GGUF Format Spec
- Master Plan: Product Synthesis
- Audit: Fabricated Router RMS
- REAP/HOPE Health Docs
- Zero-RAM Streaming Design
- SafeTensors Header Audit
- Master Plan: WMAp Recorder
- layoutFingerprint.ts
- phase1-certificates.test.ts
- Audit: Fabricated WMAp Tiles
- Audit: NVFP4 Scale Fakes
- ONNX/NumPy Bug Fixes
- Bug Ledgers Index
- App Entry Point
- Master Plan: 3D Views
- Master Plan: FastAPI Engine (Historical)
- Master Plan: Gradient Editor
- Audit: Synthetic Preview RMS
- Audit: NPY Dtype/Truncation
- Audit: Packed U8 NVFP4 Handling
- Audit: MOEX Schema Drift
- Audit: Hardcoded Donor Caps
- BUG 020 Unbounded Diff Heatmap Canvas
- NumPy
- ONNX
- Milestone 1 Foundational Local First Workbench
- Whole file ByteMap and blk N
- Precision promotion to F16 Q8 0
- BUG 022 block micro editor lacks
- BUG 023 multi GB streaming save
- Finite weight validation samples at most
- formatNumber 0 digits ignores digits and
- NPY Fortran order input accepted with
- ONNX int64 data and double data
- Every ONNX tensor assigned graph payload
- SafeTensors export relabels non whitelisted dtyp
- Test suite not runnable offline node
- Transfer provenance SHA 256 accepted if
- Real SwiGLU Dead Neuron Probe and
- Dense virtual cluster extraction slices raw
- Transposed router extraction reads contiguous bl
- Attached gradient model survives model switch
- Hardcoded Live HF preset specs and
- metadata json declares MAJOR CAPABILITY SERVER
- moex session vault never cleared on
- README instructs GEMINI API KEY in
- revertTensor is not journaled and does
- Undo redo desynchronizes MoE binary diffs
- 48 Layer alignment strip and 128
- Ablation workspace keeps stale tensor head
- Bulk math inputs silently convert user
- Explorer dtype filter not cleared when
- Every MoE donor comparison dropdown is
- 3D step delta preview hardcodes eta
- moex Batch 16E extracts only 16
- Synchronous URL revokeObjectURL in gradient and
- Strategy rules not reset when switching
- Voxel editor selection does not follow
- sha256.ts
- phase0-quant.test.ts
- fwhtRotation.ts
- createHfTensorByteSource
- HeatmapCanvas
- wmapCodec.ts
- buildNanoClassifierONNXBytes
- searchIn
- extractExpertsToMoex
- localHessianQuant.ts
- phase4-localhessian.test.ts
- phase3-byot.test.ts
- phase4-integration.test.ts
- server.ts
- collectValidation
- phase4-quant.test.ts
- readRowStridedMatrixHead
- TopBar.tsx
- normalizeCopied

## God Nodes (most connected - your core abstractions)
1. `useWeightLabStore()` - 92 edges
2. `decodeTensorBytesToFloat32()` - 57 edges
3. `getDtypeSpecForName()` - 52 edges
4. `TensorRecord` - 49 edges
5. `UnifiedModel` - 45 edges
6. `extractMoEArchitecture()` - 44 edges
7. `loadDemoModel()` - 44 edges
8. `GGMLType` - 43 edges
9. `encodeFloat32ToTensorBytes()` - 40 edges
10. `readExpertProjectionBytes()` - 37 edges

## Surprising Connections (you probably didn't know these)
- `IEEE-754 bit flipping` --conceptually_related_to--> `Direct binary / bit-level editor`  [INFERRED]
  index.html → public/assets/aistudio/weightlab_master_plan_6569df18.md
- `verifyExportIntegrity marks all untouched tensors verified on cross-format export without comparing hashes` --conceptually_related_to--> `Atomic SHA-256 verified export`  [INFERRED]
  w1.txt → public/assets/aistudio/weightlab_master_plan_6569df18.md
- `Streaming export drops windowed float edits when expert patches coexist on same tensor` --conceptually_related_to--> `Atomic SHA-256 verified export`  [INFERRED]
  w3.txt → public/assets/aistudio/weightlab_master_plan_6569df18.md
- `Q6_K byte-to-element mapping and header highlight wrong in 3D editors; real scales at bytes 192-209 not 0-17` --conceptually_related_to--> `ggml_type table, 44 types`  [INFERRED]
  w4.txt → public/assets/aistudio/weightlab_master_plan_6569df18.md
- `GGUF` --conceptually_related_to--> `GGUF v2/v3 binary format`  [INFERRED]
  index.html → public/assets/aistudio/weightlab_master_plan_6569df18.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Cross-Architecture MoE Surgery (Inkling ↔ Qwen4)** — development_cross_architecture_mixer, development_expert_strategy_builder, development_comparative_expert_profile_engine, progress_inkling_2_mini_26b, progress_qwen4_35b_a3b [EXTRACTED 1.00]
- **Fabricated or toy MoE metrics presented as real analysis** — w2_hope_kurtosis_prng_filename_length_seed, w2_reap_saliency_router_rms_pseudo_metric, w2_toy_swiglu_probe_512_weights_32x16, w2_weightwatcher_alpha_16x64_hill_tail, w3_real_hf_router_expert_rms_bias_rank_fabrication [INFERRED 0.75]
- **Copy-on-Write Surgical Editing Lifecycle** — development_copy_on_write_overlay_architecture, development_weightlab_unified_state_store, bugs_bug_003_in_memory_export_expert_overlays, bugs_bug_007_capture_full_layer_clipboard [INFERRED 0.85]
- **Deceptive verification and 100% exactness claims across audits** — w1_verify_export_integrity_cross_format_false_verified, w1_streaming_sha256_head_sample_overclaim, w1_finite_validation_4096_sample_claim, w1_transfer_sha256_length_only_check, w4_exact_100_percent_badge_paged_scope, w4_hash_prng_weights_labeled_100_exact_neurons [INFERRED 0.85]
- **Lossless .moex Extraction Flow (EXPX manifest + 64B header + raw payload)** — development_moex_v1_container, moe_arch_standardization_moex_v1_binary_container, moe_arch_standardization_expx_schema, progress_milestone_11_moex_taxonomy [INFERRED 0.85]
- **Stale state not cleared across model switches** — w3_attached_gradients_survive_model_switch, w3_moex_session_vault_not_cleared_on_switch, w4_ablation_workspace_stale_head_tensor_state, w4_strategy_rules_not_reset_on_model_switch, w4_explorer_dtype_filter_stale_across_models [INFERRED 0.85]

## Communities (139 total, 51 thin omitted)

### Community 0 - "MOEX Serializer Core"
Cohesion: 0.06
Nodes (48): alignUp64(), bytesToHex(), computeMoexSha256Bytes(), computeMoexSha256Hex(), createMoexDownloadUrl(), DEFAULT_LAYOUT_PATTERNS, DEFAULT_ROUTING_BY_FAMILY, defaultMoexFileName() (+40 more)

### Community 1 - "byotTelemetry.ts"
Cohesion: 0.10
Nodes (19): BYOT_KIND, BYOT_MAX_BLOCK_SIZE, BYOT_MAX_TOTAL_NUMBERS, BYOT_SYMMETRY_TOL, BYOT_VERSION, ByotHopeF, ByotImatrixEntry, ByotLocalHessianBlocks (+11 more)

### Community 2 - "Neuron Synapse 3D Scene"
Cohesion: 0.07
Nodes (42): createTextLabelSprite(), detectSoftwareWebGL(), getCameraForNeurons(), getEdgeColorComponents(), Scene3DNeurons(), pickPeakNeuron(), selectNeuronAndSync(), setCameraPreset() (+34 more)

### Community 3 - "MoE Health Panel UI"
Cohesion: 0.11
Nodes (28): analyzeSuperWeightAndQuantRisk(), bootstrapHillCi90(), computeDistStats(), computeGiniCoefficient(), computeLayerRouterHealth(), computeSpectralMetricsFromMatrix(), computeSymmetricEigenvaluesDesc(), cosineSim() (+20 more)

### Community 4 - "quantCodecs.ts"
Cohesion: 0.08
Nodes (51): transformExpertBinarySlice(), decodeWith(), adaroundBlock(), AdaRoundBlockResult, bf16ToF32(), buildBlockCertificate(), bytesToHex(), certificateClipGroupSize() (+43 more)

### Community 5 - "expertEvaluator.ts"
Cohesion: 0.10
Nodes (34): buildCompactHistogram(), buildDeterministicProbeInputs(), classifyDepthZone(), ComponentCompatibilityGuide, computeCosineSimilarity(), computeKLAndJSDivergence(), computeSignAgreementPct(), computeStd() (+26 more)

### Community 6 - "MoEStrategyPanel.tsx"
Cohesion: 0.13
Nodes (27): ComparativeExpertProfileViewProps, PROFILE_DONOR_OPTIONS, ALIGNMENT_DONOR_OPTIONS, LayerAlignmentMapView(), LayerAlignmentMapViewProps, SuitabilityFilter, suitabilityMeta(), MoEHealthPanelProps (+19 more)

### Community 7 - "GGML Type Registry"
Cohesion: 0.05
Nodes (37): GGMLType, BF16, F16, F32, F64, F8_E4M3, I16, I32 (+29 more)

### Community 8 - "tensorIO.ts"
Cohesion: 0.07
Nodes (33): DistributionViewProps, NumericGridProps, accumulate(), Accumulator, aimerScoreFromStats(), bytesForElements(), ComputeExpertAimerOptions, computeExpertAimerScores() (+25 more)

### Community 9 - "ONNX/SafeTensors Protobuf Codecs"
Cohesion: 0.12
Nodes (33): byteSwapElementsInPlace(), concatBytes(), decodeProtoFields(), decodeStringStringEntry(), decodeTensorProto(), DTYPE_TO_NPY_DESCR, DTYPE_TO_ONNX, encodeNodeProto() (+25 more)

### Community 10 - "Whole-Model 3D Scene"
Cohesion: 0.11
Nodes (27): createGlyphAtlasTexture(), createTextLabelSprite(), detectSoftwareWebGL(), getCameraForMode(), Scene3DModel(), appendCornerTicks(), BinaryColorMode, BinaryGlyphMode (+19 more)

### Community 11 - "ColormapName"
Cohesion: 0.29
Nodes (7): DiffMergeWorkspaceProps, HeatmapCanvasProps, Scene3DHeightmapProps, Scene3DModelProps, Scene3DNeuronsProps, ColormapName, MergeMethod

### Community 12 - "MOEX Schema & Layout Standards"
Cohesion: 0.05
Nodes (38): LogicalTensorFingerprint, PhysicalTensorFingerprint, CanonicalMoELayoutStandard, CITATION_ALLOWED_KEYS, EXPERT_ALLOWED_KEYS, INTEGRITY_ALLOWED_KEYS, LAYOUT_FINGERPRINT_ALLOWED_KEYS, LAYOUT_FINGERPRINT_BLOCK_ALLOWED_KEYS (+30 more)

### Community 13 - "App Shell & Studio Lenses"
Cohesion: 0.13
Nodes (28): lucide-react, react, LENSES, AblationWorkspace(), AblationWorkspaceProps, DiffMergeWorkspace(), DistributionView(), GradientsWorkspace() (+20 more)

### Community 14 - "phase3-procrustes.test.ts"
Cohesion: 0.13
Nodes (17): addGaussianNoise(), gaussianStream(), orthonormalizeVectors(), randomMatrix(), semiOrthogonal(), assertFiniteArray(), covarianceSqrt(), estimateCovarianceFromDeltas() (+9 more)

### Community 15 - "Export & Verify Modal"
Cohesion: 0.20
Nodes (16): three, downloadBlob(), downloadBytes(), ExportTab, ExportVerifyModal(), handleDownloadArtifact(), handleExportMesh(), SaveFilePickerWindow (+8 more)

### Community 16 - "Demo Model Fixtures"
Cohesion: 0.14
Nodes (25): buildMicroLlamaGGUFBytes(), buildMicroLlamaGradientsSafetensorsBytes(), buildStandaloneGradNpyBytes(), buildVirtualGGUFByteSourceFromDescs(), fillRange(), buildVisionPatchSafetensorsBytes(), CachedInklingBanks, createVirtualBigLLMByteSource() (+17 more)

### Community 17 - "Metadata Ledger UI"
Cohesion: 0.14
Nodes (14): GGUFValueType, ARRAY, BOOL, FLOAT32, FLOAT64, INT16, INT32, INT64 (+6 more)

### Community 18 - "Tensor Editor 3D Layout"
Cohesion: 0.16
Nodes (19): cellToInitialByteIndex(), createEditorGlyphAtlas(), createEditorLabelSprite(), detectSoftwareWebGL(), Scene3DTensorEditor(), jumpSlice(), Scene3DTensorEditorProps, readExactRouterRowBytes() (+11 more)

### Community 19 - "Dev Dependencies"
Cohesion: 0.12
Nodes (23): devDependencies, autoprefixer@^10.4.21, esbuild@^0.25.0, tailwindcss@^4.3.3, tsx@^4.21.0, @types/express@^4.17.21, @types/node@^22.14.0, @types/react@^19.3.0 (+15 more)

### Community 20 - "hfProxyCore.ts"
Cohesion: 0.08
Nodes (40): buildHfResolveUrl(), CachedRepoIndex, CachedTensorSlice, computeRealRouterMetricsFromSlice(), computeSampledByteRms(), decodeBf16ToFloat32(), decodeF16ToFloat32(), decodePackedFp4() (+32 more)

### Community 21 - "hfProxyCore.test.ts"
Cohesion: 0.22
Nodes (11): startServer(), parseApiJsonOrThrow(), clearHfProxyCachesForTests(), fetchHfTensorSlice(), getOrLoadHfRepoIndex(), MAX_HF_SLICE_BYTES, setHfProxyFetcherForTests(), startOrPollHfRepoManifest() (+3 more)

### Community 22 - "MoE Engine: Health & Patches"
Cohesion: 0.12
Nodes (35): getQwen(), archShape(), effectiveShape(), errorMessage(), fmtExamples(), fmtShape(), hasArchShape(), hasScaleSidecar() (+27 more)

### Community 23 - "Virtual GGUF Byte Sources"
Cohesion: 0.34
Nodes (3): BinaryWriter, buildGGUFHeaderBytes(), writeGGUFValue()

### Community 24 - "Comparative Expert Profiling"
Cohesion: 0.11
Nodes (25): decodeProbeRowSlice(), ActivationOverlayChannel, ChannelActivationEntry, ComparativeProfileVerdict, computeComparativeExpertProfile(), cosineSim(), getCanonicalStimulusBank(), LatentGapRegion (+17 more)

### Community 25 - "Strategy & Profile Tests"
Cohesion: 0.15
Nodes (14): analyzeMoEExpertHealth(), makeExpertSliceKey(), MoELayerRecord, readExpertProjectionBytes(), buildGateRowOverlay(), Fixture, getFixture(), loadFixture() (+6 more)

### Community 26 - "byteSource.ts"
Cohesion: 0.11
Nodes (12): buildPriorityTensorSegments(), FileByteSliceSource, MemoryByteSliceSource, PriorityBytePatch, sliceCompositeSegments(), StreamingSerializableTensor, patchQuantBlockSingleCellFloat(), encodeVarint() (+4 more)

### Community 27 - "routerGeometry.ts"
Cohesion: 0.27
Nodes (9): AimerLayerReport, ExpertAimerScore, ExpertSpectralScan, MoELayerRouterHealth, analyzeRouterGeometry(), makeGaussianGenerator(), RouterGeometryReport, unavailableReport() (+1 more)

### Community 28 - "types.ts"
Cohesion: 0.10
Nodes (32): MetadataLedgerWorkspaceProps, GGUF_VALUE_TYPE_NAMES, SerializableTensor, serializeGGUFStreamingParts(), TEXT_DECODER, TEXT_ENCODER, buildUnifiedModelFromHfManifest(), decodeBase64Bytes() (+24 more)

### Community 29 - "TypeScript Config"
Cohesion: 0.11
Nodes (17): compilerOptions, allowImportingTsExtensions, allowJs, experimentalDecorators, isolatedModules, jsx, lib, module (+9 more)

### Community 30 - "MOEX Container Spec Docs"
Cohesion: 0.12
Nodes (15): BUG-011 .moex Parser, Router Row Reader and Manifest Validator Hardening, BUG-012 moex.schema.json Missing encoding/scaleTensorId/Roles, Universal Eight-Family MoE Taxonomy, MOEX Version One (.moex) Standalone Expert Container, Cross-Format Canonical Role Mapping (ffn_gate/ffn_up/ffn_down/router_row/quant_scale_sidecar), Eight-Family Universal Mapping Table for .moex, .expx Expert Exchange JSON Schema (Draft 2020-12, schemas/moex.schema.json), Jacobs et al. (1991) Adaptive Mixtures of Local Experts (+7 more)

### Community 31 - "patchAlgebra.ts"
Cohesion: 0.25
Nodes (14): comparePatchRecords(), detectOrderHazards(), findSemanticConflicts(), isEmptyRange(), isIdempotentWith(), makePatchRecord(), mergePatchSets(), MergePatchSetsResult (+6 more)

### Community 32 - "GGUF Binary Reader"
Cohesion: 0.28
Nodes (4): BinaryReader, HeaderEOFError, parseGGUFInternal(), readGGUFValue()

### Community 33 - "Runtime Dependencies"
Cohesion: 0.10
Nodes (18): dependencies, @google/genai@^2.4.0, lucide-react@^0.546.0, motion@^12.23.24, react@^19.0.1, react-dom@^19.0.1, @tailwindcss/vite@^4.3.3, three@^0.187.0 (+10 more)

### Community 34 - "hopeSolver.ts"
Cohesion: 0.21
Nodes (17): bruteForceHope(), dfs(), hopeObjective(), HopeSolveResult, matVec(), projectCappedSimplex(), quadForm(), refineSwaps() (+9 more)

### Community 35 - "MoEExpertEvaluatorPanel.tsx"
Cohesion: 0.11
Nodes (24): KLLayerTrendChart(), KLLayerTrendChartProps, COMPAT_COMPARE_OPTIONS, CompatFilterMode, confidenceStyle(), EvalSubTab, gradeBadgeClass(), KL_BASELINE_OPTIONS (+16 more)

### Community 36 - "moeEngine.ts"
Cohesion: 0.09
Nodes (25): HF_LIVE_PRESETS, HfModelManifestResponse, buildCompositeSegmentsWithExpertPatches(), captureFullLayerClipboard(), captureSingleExpertClipboard(), computeExpertBinaryDiff(), CrossArchDonorLayerInfo, CrossArchProjectionAlphas (+17 more)

### Community 37 - "Master Plan: Bit-Level Editing"
Cohesion: 0.14
Nodes (14): IEEE-754 bit flipping, Atomic SHA-256 verified export, Direct binary / bit-level editor, ggml_type table, 44 types, CPU-only libggml ctypes bridge, Read-only mmap zero-duplication loader, Golden-vector, property round-trip and fuzz QA strategy, SQLite overlay journal with undo/redo (+6 more)

### Community 38 - "App"
Cohesion: 0.13
Nodes (14): App(), ArchitectureGraph(), ArchitectureGraphProps, PositionedNode, LeftExplorer(), LeftExplorerProps, ROLE_ORDER, segmentColor() (+6 more)

### Community 39 - "encodeFloat32ToTensorBytes"
Cohesion: 0.21
Nodes (13): makeTensor(), push(), generateStructuredMatrix(), getCachedInklingBanks(), computeRms(), makeBank(), adaptOrSpliceExpertBytes(), buildFabricatedFixture() (+5 more)

### Community 40 - "MoE Workspace Shell"
Cohesion: 0.11
Nodes (22): ComparativeExpertProfileView(), verdictMeta(), ALIGNMENT_BRIDGES, ALL_PROJECTIONS, CROSS_ARCH_DONOR_OPTIONS, MoEPanelTab, MoEWorkspace(), handleDownloadMoeWmap() (+14 more)

### Community 41 - "Export/Overlay Bug History"
Cohesion: 0.18
Nodes (11): BUG-003 In-Memory Export Dropped expertSliceOverlays and layerBinaryOverrides, BUG-007 captureFullLayerClipboard Ignored layerBinaryOverrides, BUG-008 buildCompositeSegmentsWithExpertPatches Overlap Inflation, BUG-016 .wmap parseWmap Bounds Validation, BUG-023 Multi-GB Streaming Save Without showSaveFilePicker, Integrity Validation and SHA-256 Cryptographic Export, Four-Tier Layered Software Architecture, Mixture of Experts Core Studio Engine (moeEngine.ts) (+3 more)

### Community 42 - "useWeightLabStore.ts"
Cohesion: 0.13
Nodes (25): ExportVerifyModalProps, GradientsWorkspaceProps, RightInspectorProps, loadDemoGradientModel(), findBestMatchingDonorSlot(), detectModelFormat(), detectModelFormatFromFile(), parseSafetensors() (+17 more)

### Community 43 - "Phase0 Quantization Tests"
Cohesion: 0.21
Nodes (9): MetadataLedgerWorkspace(), handleAddKey(), handleSaveEdit(), validateAndCoerce(), DocBlock, parseMarkdownToBlocks(), ProjectDocsViewer(), ProjectDocsViewerProps (+1 more)

### Community 44 - "Quantization Bug History"
Cohesion: 0.20
Nodes (10): BUG-001 quantizeBlock Missing Q5_1, Q5_K, Q2_K, BUG-002 Missing F8_E5M2/U16/U32/U64 Encoders and BigInt NaN Guard, BUG-022 Block Micro-Editor for Q5_0/Q5_1/Q8_1/Q2_K/Q3_K/Q5_K/Q6_K/Q8_K, 44 Supported Tensor Formats (38 GGML + 6 Non-GGML), MXFP4 (32 weights / 17 bytes, E8M0 scale + E2M1 nibbles), NVFP4 (64 weights / 36 bytes, UE4M3 micro-scales + E2M1 nibbles), Quantization Block and Bit-Level Codec Engine (quantCodecs.ts), Quantization Block Alignment Matrix (NVFP4/MXFP4/Q4_K/Q6_K/Q8_0) (+2 more)

### Community 45 - "expertMatching.ts"
Cohesion: 0.22
Nodes (11): applyNeuronPermutation(), AssignmentResult, ExpertSignatureMatch, expertWeightSignature(), greedyAssignment(), hungarianAssignment(), matchExpertsBySignature(), signatureDistance() (+3 more)

### Community 46 - "phase2-spectral.test.ts"
Cohesion: 0.28
Nodes (5): computeStableRank(), SPECTRAL_ALPHA_MIN_TAIL, gaussianStream(), matrixWithSingularValues(), seededOrthogonal()

### Community 47 - "expertStrategy.ts"
Cohesion: 0.11
Nodes (24): MoEStrategyPanel(), applyPreset(), CompatibilityVerdict, AlignedLayerPairSummary, AttentionGroupAlignment, AttentionHeadTopology, buildLayerAlignmentMap(), clamp01() (+16 more)

### Community 48 - "GGUF Layout Standard Docs"
Cohesion: 0.25
Nodes (8): BUG-013 GGUF BinaryWriter BigInt Crash and Metadata Type Downgrade, GGUF Binary Format Codec (ggufCodec.ts), DeepSeekMoE (ACL 2024) and DeepSeek-V3 Technical Report, GGUF ne[] Innermost-First Dimension Ordering vs PyTorch shape[], GGUF v3 MoE Tensor Layout Standard (llama.cpp/GGML), Mistral AI — Mixtral of Experts (arXiv:2401.04088), Auxiliary-Loss-Free Router Bias e_score_correction_bias / exp_probs_b.bias, Hugging Face SafeTensors MoE Layout Standard

### Community 49 - "MOEX Extractor UI Logic"
Cohesion: 0.13
Nodes (20): formatByteSize(), MoEXExtractorPanel(), handleExtract(), MoEXExtractorPanelProps, MoEXVaultEntry, triggerBinaryDownload(), CANONICAL_MOE_LAYOUT_STANDARDS, checkMoexInjectionCompatibility() (+12 more)

### Community 50 - "MoEHealthPanel.tsx"
Cohesion: 0.23
Nodes (14): byotDefaultPruneCount(), MoEHealthPanel(), handleExportAuditJson(), handleQueueLayerRemediation(), regimeLabel(), spectralZoneInfo(), byotHopeMatrixForLayer(), byotReapForLayer() (+6 more)

### Community 51 - "Project Roadmap & Milestones"
Cohesion: 0.33
Nodes (7): Non-MergeKit Cross-Architecture Surgical Mixer, Inkling-2-Mini 26B (48L, hidden 5120, dense FFN 29440, 435 tensors), MoE 3D Studio — 6,144-Expert Arena (Milestone 4), Phases 11-15 Roadmap (Multi-Donor, Batch Sweeps, Inference Bridge), Qwen4-35B-A3B (48L x 128E Top-8 MoE, hidden 2048, 6144 experts), Qwen4-35B-A3B-Coder NVFP4 (coding-specialized donor variant), UB-011 Dense Virtual Cluster Row-Aligned .moex Extraction

### Community 52 - "NPM Scripts"
Cohesion: 0.29
Nodes (7): scripts, build, clean, dev, lint, preview, start

### Community 53 - "phase2-live.test.ts"
Cohesion: 0.24
Nodes (11): HfSliceFetcher, buildPacked3DFixture(), concatBytes(), encodeBf16Array(), fetcherFromBlobs(), makeManifest(), PackedFixture, patternBytes() (+3 more)

### Community 54 - "Audit: Silent Zero Fallbacks"
Cohesion: 0.33
Nodes (6): Full-model GLB renders flat zero geometry for unhydrated disk-backed tensors, decodeTensorBytesToFloat32 capped at 4,194,304 elements truncates large tensor edits/exports, recordWmap on unhydrated tensors records zero stats and zero tiles as pattern snapshot, Missing tensor bytes silently become zero arrays producing valid-looking zero outputs and grades, Split-expert live reads over 4 experts silently return zero-filled tail bytes, Full 3D Model Stack .ply export only exports one tensor

### Community 55 - "Audit: Synthetic Probe Fakes"
Cohesion: 0.40
Nodes (5): Comparative expert profile uses synthetic 48-probe bank, invented 64x48 matrix, archGain*3.2 and index-band regimes, Donor Procrustes compatibility is 64-weight gate-only cosine plus heuristic points partly driven by PRNG health, Probe matrices ignore real row width, reshaping 512/3072 contiguous weights into invented 16x32/64x48 matrices, Swap Confidence latent score averages top-4 experts toy head probes ignoring router, residuals, attention, Real SwiGLU forward probes are 512-weight 32x16 toy computation with synthetic inputs

### Community 56 - "Graphify In This Repo"
Cohesion: 0.50
Nodes (4): graphify-out/graph.json, Graphify CLI Commands (def/callers/callees/query/path/explain/section), Graphify Knowledge Graph, graphify update . (AST-only graph refresh)

### Community 57 - "Unsolved Bugs Ledger"
Cohesion: 0.50
Nodes (4): BUG-004 Windowed >24MB .npy Export Truncated Data, Automated Testing and Headless Browser Verification Ledger, UB-001–UB-034 All Fixed (Critical/High + Medium/Low), Verification: tsc 0 errors, vite build PASS, 86/86 offline tests

### Community 58 - "Profile & Strategy Docs"
Cohesion: 0.67
Nodes (4): Comparative Expert Profile Engine, Expert Strategy Builder and Layer Alignment Engine, Comparative Expert Profile Overlay — 48 Probes, 6 Regimes, Latent Gaps (Milestone 9), Expert Strategy Builder + Layer Alignment Map (Milestone 8)

### Community 59 - "Evaluator & Swap Docs"
Cohesion: 0.50
Nodes (4): KL/JS Divergence Expert Evaluator, Structural Compatibility Checker and Swap Confidence Report, 48-Layer KL-Divergence Trend and Swap Confidence (Milestone 7), Expert Evaluator KL/JS Ranking (Milestone 6)

### Community 60 - "Master Plan: GGUF Format Spec"
Cohesion: 0.50
Nodes (4): GGUF, GGUF v2/v3 binary format, LogicalShape ne[] reversal, Big-endian GGUF header accepted but payloads always decoded little-endian

### Community 61 - "Master Plan: Product Synthesis"
Cohesion: 0.50
Nodes (4): Agent Squad Rex, Alex and Aria synthesis of Plans 1-3, Netron, Weights Viz, WeightScope, JetBrains GGUF Editor, gguf-tools as fragmented viewers, Local-first zero-inference mandate, WeightLab

### Community 62 - "Audit: Fabricated Router RMS"
Cohesion: 0.50
Nodes (4): HOPE uniqueness and kurtosis risk are PRNG seeded by filename length and layer index, REAP saliency uses router-derived RMS not expert output/weight energy, Unmeasured Live HF layers inherit shifted copies of measured layer router scores while reported hf_real, Real HF router expertRms is fabricated linear function of bias rank, not expert-weight RMS

### Community 63 - "REAP/HOPE Health Docs"
Cohesion: 0.67
Nodes (3): REAP/HOPE Health Auditor, Expert Health Audit — REAP/HOPE/Cosine Redundancy (Milestone 5), US-001–US-011 Deceptive Fallbacks, Fabricated Data and Pseudo-Metrics — All Fixed

### Community 65 - "SafeTensors Header Audit"
Cohesion: 0.67
Nodes (3): SafeTensors, SafeTensors single and sharded index.json, Fabricated dtype/shape/byteLength 0 for SafeTensors tensors whose headers were not sampled

### Community 66 - "Master Plan: WMAp Recorder"
Cohesion: 0.67
Nodes (3): .wmap file, trimesh .glb/.ply 3D asset export, .wmap Weight Pattern Recorder

### Community 67 - "layoutFingerprint.ts"
Cohesion: 0.17
Nodes (20): canonicalStringify(), computeLayoutDigest(), computeLogicalFingerprint(), computePhysicalFingerprint(), deriveByteLength(), describeQuantizationScheme(), describeScaleLayout(), fingerprintDigest() (+12 more)

### Community 68 - "phase1-certificates.test.ts"
Cohesion: 0.22
Nodes (12): assertDecomposition(), assertRelClose(), baselineMXFP4(), baselineNVFP4(), BLOCKS, E2M1_LEVELS, gaussianBlock(), nearestE2M1Decoded() (+4 more)

### Community 69 - "Audit: Fabricated WMAp Tiles"
Cohesion: 0.67
Nodes (3): recordMoEWmap fabricates 4x4 tiles and stats from single previewRms scalar, .wmap metadata declares runnable_weights true while parser stores zero runnable weights, Deterministic hash/PRNG weights displayed as 100% EXACT neurons and exact synapses

### Community 70 - "Audit: NVFP4 Scale Fakes"
Cohesion: 0.67
Nodes (3): NVFP4 block scales replaced by fixed 0.05 in decodePackedFp4E2M1Bytes, WeightWatcher alpha is Hill tail fit on at most 16x64 resampled prefix with invented row boundaries, NVFP4 Real RMS uses invented fixed 0.06 scale on raw nibbles, ignoring UE4M3 block scales

### Community 120 - "sha256.ts"
Cohesion: 0.23
Nodes (8): populateFastInklingPreviews(), parseSafetensorsStreaming(), parseGGUFStreaming(), K, Sha256, sha256ByteSourceRange(), verifyStreamingExportIntegrity(), readHeadTailHash()

### Community 121 - "phase0-quant.test.ts"
Cohesion: 0.29
Nodes (11): baselineMXFP4(), baselineNVFP4(), compareSets(), E2M1_LEVELS, gaussianBlock(), heavyTailedBlock(), mse(), nearestE2M1Decoded() (+3 more)

### Community 122 - "fwhtRotation.ts"
Cohesion: 0.20
Nodes (16): applyNormalizedSegmentInPlace(), assertMatrixLength(), assertPositiveInt(), excessKurtosis(), fuseRotationIntoGateUpDown(), fwhtInPlace(), fwhtNormalized(), largestPowerOfTwoAtMost() (+8 more)

### Community 124 - "HeatmapCanvas"
Cohesion: 0.53
Nodes (5): HeatmapCanvas(), coordsFromEvent(), getDrawRect(), handleMouseDown(), handleMouseMove()

### Community 125 - "wmapCodec.ts"
Cohesion: 0.16
Nodes (19): MoETransferProvenance, parseExpertSliceKey(), createTensorIO(), TensorStats, WmapTileData, computeLodChannels(), computeTensorStats(), sha256Bytes() (+11 more)

### Community 126 - "buildNanoClassifierONNXBytes"
Cohesion: 0.67
Nodes (6): buildNanoClassifierONNXBytes(), concat(), encVarint(), pBytes(), pStr(), pVar()

### Community 127 - "searchIn"
Cohesion: 0.83
Nodes (4): findBestExchange(), evaluate(), searchIn(), searchOut()

### Community 128 - "extractExpertsToMoex"
Cohesion: 0.27
Nodes (10): alignUp64(), detectModelMoEFamily(), extractExpertsToMoex(), pushRawTensor(), getMoEFamilySpec(), parseMoex(), validateMoexManifestAgainstExpxSchema(), check() (+2 more)

### Community 129 - "localHessianQuant.ts"
Cohesion: 0.21
Nodes (16): assertFiniteValues(), chooseMicroScale(), E2M1_MAGNITUDES, e2m1Decoded(), f32ToUe4m3Local(), fastCandidateCodes(), LOCAL_HESSIAN_EVIDENCE_ORIGIN, LocalHessianBlockResult (+8 more)

### Community 130 - "phase4-localhessian.test.ts"
Cohesion: 0.22
Nodes (8): decodeMicro(), E2M1_MAG, gaussian(), nearestE2M1Code(), normal(), plainExhaustiveDecoded(), spikedHessian(), ue4m3Decode()

### Community 131 - "phase3-byot.test.ts"
Cohesion: 0.23
Nodes (7): BYOT_MAX_EXPERTS, byotImatrixForTensor(), ByotTelemetry, ByotTelemetryError, mergeByotTelemetry(), serializeByotTelemetry(), validateByotTelemetry()

### Community 132 - "phase4-integration.test.ts"
Cohesion: 0.22
Nodes (5): MoEExpertBinarySlice, makeNvfp4Raw(), makeValues(), normal(), SHAPE

### Community 133 - "server.ts"
Cohesion: 0.20
Nodes (6): dotenv@^17.2.3, express@^4.21.2, dotenv, express, __dirname, PORT

### Community 134 - "collectValidation"
Cohesion: 0.47
Nodes (9): checkImatrixEntry(), checkIntField(), checkNumberArray(), checkTensorName(), collectValidation(), countNumbers(), fmtVal(), isRecord() (+1 more)

### Community 135 - "phase4-quant.test.ts"
Cohesion: 0.43
Nodes (4): gaussianBlock(), heavyTailedBlock(), normal(), spikedFixture()

### Community 136 - "readRowStridedMatrixHead"
Cohesion: 0.53
Nodes (5): readRowStridedMatrixHead(), decodeRowFromSpan(), rowByteEnd(), rowByteStart(), rowSpan()

### Community 137 - "TopBar.tsx"
Cohesion: 0.50
Nodes (4): NAV_ITEMS, TopBar(), TopBarProps, WorkspaceTab

### Community 138 - "normalizeCopied"
Cohesion: 0.67
Nodes (4): has(), normalizeCopied(), copyImatrix(), numArr()

## Knowledge Gaps
- **172 isolated node(s):** `ARRAY`, `BOOL`, `FLOAT32`, `FLOAT64`, `INT16` (+167 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 607 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **51 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `GGMLType` connect `GGML Type Registry` to `Demo Model Fixtures`, `quantCodecs.ts`, `types.ts`, `phase2-live.test.ts`?**
  _High betweenness centrality (0.045) - this node is a cross-community bridge._
- **What connects `ARRAY`, `BOOL`, `FLOAT32` to the rest of the system?**
  _172 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `MOEX Serializer Core` be split into smaller, more focused modules?**
  _Cohesion score 0.059506531204644414 - nodes in this community are weakly interconnected._
- **Why does `UnifiedModel` connect `types.ts` to `Neuron Synapse 3D Scene`, `expertEvaluator.ts`, `tensorIO.ts`, `ONNX/SafeTensors Protobuf Codecs`, `Whole-Model 3D Scene`, `ColormapName`, `MOEX Schema & Layout Standards`, `App Shell & Studio Lenses`, `Export & Verify Modal`, `Demo Model Fixtures`, `MoE Engine: Health & Patches`, `Comparative Expert Profiling`, `byteSource.ts`, `moeEngine.ts`, `App`, `encodeFloat32ToTensorBytes`, `useWeightLabStore.ts`, `expertStrategy.ts`, `MOEX Extractor UI Logic`, `phase2-live.test.ts`, `wmapCodec.ts`?**
  _High betweenness centrality (0.044) - this node is a cross-community bridge._
- **Should `byotTelemetry.ts` be split into smaller, more focused modules?**
  _Cohesion score 0.1 - nodes in this community are weakly interconnected._
- **Why does `react` connect `App Shell & Studio Lenses` to `Runtime Dependencies`, `Neuron Synapse 3D Scene`, `MoEExpertEvaluatorPanel.tsx`, `App`, `MoEStrategyPanel.tsx`, `MoE Workspace Shell`, `Whole-Model 3D Scene`, `Phase0 Quantization Tests`, `useWeightLabStore.ts`, `Export & Verify Modal`, `MOEX Extractor UI Logic`, `MoEHealthPanel.tsx`, `Dev Dependencies`, `Tensor Editor 3D Layout`, `types.ts`?**
  _High betweenness centrality (0.041) - this node is a cross-community bridge._
- **Should `Neuron Synapse 3D Scene` be split into smaller, more focused modules?**
  _Cohesion score 0.07400555041628122 - nodes in this community are weakly interconnected._