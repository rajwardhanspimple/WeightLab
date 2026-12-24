> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../../README.md), [integrated browser guide](../../../BROWSER-WORKBENCH.md), [actual integration QA](../../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../../ARCHIVE-PROVENANCE.md#uploaded-source).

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
