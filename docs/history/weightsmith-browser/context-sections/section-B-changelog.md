> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../../README.md), [integrated browser guide](../../../BROWSER-WORKBENCH.md), [actual integration QA](../../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../../ARCHIVE-PROVENANCE.md#uploaded-source).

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



