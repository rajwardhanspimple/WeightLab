> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../../README.md), [integrated browser guide](../../../BROWSER-WORKBENCH.md), [actual integration QA](../../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../../ARCHIVE-PROVENANCE.md#uploaded-source).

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
