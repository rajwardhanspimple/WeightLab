# Native workflow reference

This file is generated from the native executable’s embedded workflow directory. Use `weightlab-studio --help COMMAND` or Ctrl+K → **Browse offline workflow guide** before opening a file. Neither looking up an entry nor copying its template runs it. Replace placeholders with your own paths.

[Run and receipt guide](RUN-LEDGER.md) · [Installation](INSTALLING.md)

Windows: use `weightlab-studio.exe` for the console and `WeightLabStudio.exe` for the GUI. Linux: `weightlab-studio`.

## Inspect stored structure

### Open model atlas

    weightlab-studio --open MODEL

**Result:** Native window with Stack, Exploded and Layer views.

**Limit:** Stored descriptors are not activations. An index needs sibling shards for tensor values.

**In Studio:** Open checkpoint or archive. [Offline guide](DESIGN.md).

### Inspect stored tensors

    weightlab-studio --inspect MODEL [EXACT_TENSOR_NAME]

**Result:** weightlab.atlas-summary/1; optional exact tensor location and sample.

**Limit:** Samples are prefixes; names do not prove execution order.

**In Studio:** Focus selected tensor. [Offline guide](T5-DENSE.md).

### Read index without weights

    weightlab-studio --catalog-only INDEX [EXACT_TENSOR_NAME]

**Result:** weightlab.index-catalog/1 with named membership and shard IDs.

**Limit:** No payloads, scalar values or undeclared shapes.

**In Studio:** Open index catalog without weights. [Offline guide](INDEX-CATALOG.md).

### Replay saved Kimi capsule against local originals

    weightlab-studio --verify-kimi-capsule CAPSULE.moex INDEX CONFIG SHARD02_HEADER SLICE.bin

**Result:** All six stored bytes/roles and original source metadata match; localOriginalReplay is true.

**Limit:** One original range, not the whole shard or checkpoint.

**In Studio:** Replay saved Kimi capsule against originals. [Offline guide](KIMI-MOEX-V4.md).

### Inspect verified pinned Kimi capsule

    weightlab-studio --inspect-kimi-capsule CAPSULE.moex

**Result:** V4 six-plane source manifest and exact pin-matched receipt.

**Limit:** No local-original replay, router, target authority or whole-model inference.

**In Studio:** Inspect saved Kimi latent capsule. [Offline guide](KIMI-MOEX-V4.md).

### Inspect one verified Kimi MXFP4 block

    weightlab-studio --kimi-storage-block INDEX CONFIG SHARD02_HEADER SLICE.bin w1|w2|w3 ROW GROUP

**Result:** 32 original packed nibbles, scale byte, decoded values and exact source byte positions.

**Limit:** One original L1/E0 range from shard 02, not Kimi inference, a full shard, a native target, or a learned translation.

**In Studio:** Open index catalog without weights. [Offline guide](KIMI-MXFP4.md).

### Map Kimi physical coefficient magnitudes

    weightlab-studio --kimi-storage-map INDEX CONFIG SHARD02_HEADER SLICE.bin

**Result:** 384 physical tiles, half-byte and exponent histograms over three original matrices.

**Limit:** One original L1/E0 range from shard 02, not Kimi inference, a full shard, a native target, or a learned translation.

**In Studio:** Open index catalog without weights. [Offline guide](KIMI-MXFP4.md).

### Inspect a pinned Kimi slot contract

    weightlab-studio --kimi-expert-preflight INDEX CONFIG SHARD_02_RAW_HEADER_JSON_OR_SAFETENSORS_PREFIX LAYER EXPERT [VERIFIED_REFERENCE.moex]

**Result:** weightlab.kimi-expert-preflight/1 with known planes and explicitly unknown fields.

**Limit:** Metadata only. Matching dimensions do not establish hidden basis or authorization to stage.

**In Studio:** Open index catalog without weights. [Offline guide](KIMI-EXPERT-PREFLIGHT.md).

### Identify the known Granite profile

    weightlab-studio --granite-binding LOCAL_CHECKPOINT LAYER

**Result:** weightlab.binding/2 on standard output after full input verification.

**Limit:** Applies only to the recognized pinned checkpoint. The command does not save a binding file.

**In Studio:** Verify known Granite profile. [Offline guide](GRANITE-EXPERT-EXPORT.md).

### Locate stored expert slices

    weightlab-studio --expert-orbit CHECKPOINT.safetensors BINDING.json

**Result:** weightlab.expert-orbit/1: physical ranges for the bound layer and its router.

**Limit:** Packed weights and stored slices are distinct from observations of routing.

**In Studio:** Explore bound expert orbit. [Offline guide](EXPERT-ORBIT.md).

### Map physical OLMoE shard coverage

    weightlab-studio --olmoe-shard-atlas INDEX.json CONFIG.json SHARD03.safetensors

**Result:** All 3,072 indexed expert projections and 16 routers; exact local shapes and ranges only for verified resident descriptors.

**Limit:** Only source shard 03 is present. Index-only entries have null dtype/shape/offset. No traffic, inference, staging or editing.

**In Studio:** Inspect OLMoE shard coverage. [Offline guide](OLMOE-SHARD-CUTAWAY.md).

### Decode one known quantized block

    weightlab-studio --inspect-quant-block FILE.moex gate|up|down ROW BLOCK

**Result:** weightlab.nvfp4-block/1: raw nibbles, scales, decoded values and source offsets.

**Limit:** The supported NVFP4 profile is not a generic MXFP4 decoder or an inference trace.

**In Studio:** Inspect quantized weights. [Offline guide](QUANT-LENS.md).

## Read imported evidence

### Open an archived evaluation

    weightlab-studio --report REPORT.json

**Result:** Native Evidence Desk: source, identity control and supported paired outcomes.

**Limit:** Imports a previously recorded run; it does not run the model.

**In Studio:** Open evaluation report. [Offline guide](EVIDENCE-DESK.md).

### Inspect archived quality contrasts

    weightlab-studio --inspect-report REPORT.json

**Result:** weightlab.native-evidence/1; no contrasts if the identity check failed.

**Limit:** An unavailable interval stays unavailable. A gain on one corpus is not general quality.

**In Studio:** Open evaluation report. [Offline guide](EVIDENCE-DESK.md).

### Inspect archived routing counts

    weightlab-studio --inspect-routing REPORT.json

**Result:** weightlab.imported-routing/1 when a validated trace is present.

**Limit:** Positions and assignments have different denominators; a missing histogram is not zero.

**In Studio:** Open evaluation report. [Offline guide](OBSERVED-ROUTING.md).

## Run a fresh calculation

### Evaluate one isolated expert

    weightlab-studio --probe-expert EXPERT.moex [LOCAL_VECTORS.json]

**Result:** weightlab.isolated-expert-probes/1: per-vector response and intermediate statistics.

**Limit:** Diagnostic vectors are not tokens; no router, complete model or training.

**In Studio:** Probe expert response. [Offline guide](PROBE-LAB.md).

## Write a new file

### Write lossless pinned Kimi latent capsule

    weightlab-studio --export-kimi-capsule INDEX CONFIG SHARD02_HEADER SLICE.bin NEW.moex

**Result:** New v4 file containing six original physical planes, exact verified readback and full digest.

**Limit:** No source mutation, target binding, general import or overwrite.

**In Studio:** Export pinned Kimi latent capsule. [Offline guide](KIMI-MOEX-V4.md).

### Save a declared coordinate expert

    weightlab-studio --export-projected-expert SOURCE.moex RECEIVER.moex even|odd NEW.moex

**Result:** New MOEX v3 with three real projected matrices, map, archive identities and output digest.

**Limit:** Never modifies either parent. No learned basis, router or original expert slot.

**In Studio:** Compare cross-width coordinate projections. [Offline guide](DERIVED-EXPERT.md).

## Inspect stored structure

### Replay both original archives

    weightlab-studio --verify-projected-expert DERIVED.moex SOURCE.moex RECEIVER.moex

**Result:** Recomputes the complete header and every projected source word.

**Limit:** Requires two exact parent archives; this proves provenance under the declared map, not translation quality.

**In Studio:** Replay derived expert provenance. [Offline guide](DERIVED-EXPERT.md).

### Inspect authenticated original Qwen3.6 selected ranges

    weightlab-studio --inspect-qwen36-source EVIDENCE_DIRECTORY

**Result:** Official pinned config/index/two headers and three exact original BF16 range receipts.

**Limit:** No whole shard, checkpoint, target binding or runtime.

**In Studio:** Inspect original Qwen3.6 source evidence. [Offline guide](KIMI-QWEN36-COMPATIBILITY.md).

## Run a fresh calculation

### Calculate original Qwen isolated slot and diagnostic router

    weightlab-studio --probe-qwen36-source EVIDENCE_DIRECTORY [VECTORS.json]

**Result:** Full original slot0 SwiGLU response, actual 256 stored router logits, full softmax and selected top8.

**Limit:** Explicit hidden vectors, FP64 lower-slot tie convention, no tokens or original runtime/target writes.

**In Studio:** Probe original Qwen3.6 isolated slot and router. [Offline guide](KIMI-QWEN36-COMPATIBILITY.md).

### Compare declared Kimi budgets against real Qwen geometry

    weightlab-studio --study-kimi-qwen36-budget CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin QWEN_EVIDENCE_DIRECTORY [VECTORS.json]

**Result:** Two explicit H2048/F512 budgets, actual isolated original Qwen reference/router, exact global standard-SwiGLU ray witness.

**Limit:** No shared basis, actual model/quality or target writes; exact algebra rejection only specific declared full wrapper.

**In Studio:** Compare Kimi budgets to original Qwen3.6 slot. [Offline guide](KIMI-QWEN36-COMPATIBILITY.md).

## Write a new file

### Capture token-embedding proxy activations (audit-only)

    weightlab-studio --capture-target-activations TARGET.safetensors LAYER DATASET.json NEW_ACTIVATIONS.json

**Result:** weightlab.authentic-activations/1 tagged captureSource=token-embedding-proxy (precedingTransformerExecuted=false, stagingEligible=false) bound to checkpoint and dataset SHA-256.

**Limit:** Reads embed_tokens with optional layernorm and skips preceding transformer execution; native staging remains disabled for proxy-only captures.

**In Studio:** Console-only QA. [Offline guide](KIMI-LOCAL-SWIGLU-FOLD.md).

### Fold Kimi expert into native local SwiGLU

    weightlab-studio --fold-kimi-local-swiglu CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin TARGET.safetensors LAYER SLOT ACTIVATIONS.json MAX_REL_L2 prefix|spread [NEW_STAGED.safetensors]

**Result:** weightlab.kimi-local-swiglu-fold-receipt/1 with empirical norm calibration, non-additivity bounds, held-out BF16 verification and optional byte-isolated SafeTensors staging.

**Limit:** Finite-domain approximation only; staging requires real target-layer captured inputs (captureSource=target-layer-forward, precedingTransformerExecuted=true) and independently held-out examples; proxy captures keep staging disabled.

**In Studio:** Fold Kimi expert into local native SwiGLU. [Offline guide](KIMI-LOCAL-SWIGLU-FOLD.md).

## Run a fresh calculation

### Matched router policy bench for full Kimi wrappers

    weightlab-studio --kimi-wrapper-factorial GRANITE_BASE_INDEX PREFIX.moex SPREAD.moex CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin ID,ID,... OFFSET [--full-logits]

**Result:** Seven complete source-authenticated receiver runs, actual same-policy exposure and matched target NLL effects.

**Limit:** No training, weight writes, original Kimi routed aggregate, shared basis or quality. Explicit fixed score only.

**In Studio:** Compare matched router policies for full Kimi wrappers. [Offline guide](KIMI-WRAPPER-ROUTER.md).

### Compare two full Kimi external wrappers in the same Granite receiver

    weightlab-studio --kimi-wrapper-receiver GRANITE_BASE_INDEX PREFIX.moex SPREAD.moex CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin ID,ID,... [--full-logits]

**Result:** Fresh original/identity/prefix/spread conditions with original parent replay, exact router exposure, target NLL/ranked routes.

**Limit:** Read-only one pinned receiver and two fixed maps. No Kimi aggregate routing, shared basis, training, staging, general usefulness or model quality.

**In Studio:** Compare Kimi wrappers in the pinned Granite receiver. [Offline guide](KIMI-WRAPPER-RECEIVER.md).

## Write a new file

### Save a pinned two-slot Kimi composition

    weightlab-studio --export-kimi-mixture V5.moex V4.moex INDEX CONFIG HEADER ADAPTERS.bin E1.bin NEW.moex

**Result:** Fifteen exact chunks, both original source ranges, replay of the shared gathered adapter parent.

**Limit:** No overwrite, target staging, router, training or shared receiver basis.

**In Studio:** Save Kimi two-slot composition. [Offline guide](KIMI-MOEX-V6.md).

## Inspect stored structure

### Inspect two-slot source composition storage

    weightlab-studio --inspect-kimi-mixture V6.moex

**Result:** Both original source pins, original gamma, embedded v5 identity and stored digests.

**Limit:** Gathered parent provenance is not replayed.

**In Studio:** Inspect Kimi two-slot composition. [Offline guide](KIMI-MOEX-V6.md).

### Replay two-slot source composition parents

    weightlab-studio --verify-kimi-mixture V6.moex V5.moex V4.moex INDEX CONFIG HEADER ADAPTERS.bin E1.bin

**Result:** Full parent replay of all fifteen chunks and the exact file.

**Limit:** No claim whole checkpoint, actual router, quality or target compatibility.

**In Studio:** Replay Kimi composition parents. [Offline guide](KIMI-MOEX-V6.md).

## Run a fresh calculation

### Calculate caller-fixed two-slot latent aggregation

    weightlab-studio --probe-kimi-mixture V6.moex COEFF_E0 COEFF_E1 [VECTORS.json]

**Result:** Both isolated latent outputs, weighted sum, shared post-mix norm and up; separately normalized wrong-order control.

**Limit:** Declared mathematical FP64 operator, no real router, inference, basis fit or staging.

**In Studio:** Probe Kimi two-slot mixture. [Offline guide](KIMI-MOEX-V6.md).

## Write a new file

### Write a portable external coordinate wrapper

    weightlab-studio --export-kimi-wrapper CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin WIDTH prefix|spread NEW.moex

**Result:** Complete new derived v5 wrapper, original pins, exact gathered-word replay and full digest.

**Limit:** No staging, overwrite, smaller inner widths or shared basis.

**In Studio:** Save declared Kimi external wrapper. [Offline guide](KIMI-MOEX-V5.md).

## Inspect stored structure

### Inspect Kimi external wrapper storage

    weightlab-studio --inspect-kimi-wrapper WRAPPER.moex

**Result:** Nine stored chunks, original expert and norm pins; declared map and digests.

**Limit:** Gathered adapter provenance is not replayed.

**In Studio:** Inspect Kimi external wrapper. [Offline guide](KIMI-MOEX-V5.md).

### Replay external wrapper source parents

    weightlab-studio --verify-kimi-wrapper WRAPPER.moex CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin

**Result:** Rebuild exact map, all nine chunks and full canonical file.

**Limit:** This authenticates derivation, not recipient compatibility or useful skill.

**In Studio:** Replay Kimi external wrapper parents. [Offline guide](KIMI-MOEX-V5.md).

## Run a fresh calculation

### Calculate stored Kimi external wrapper responses

    weightlab-studio --probe-kimi-wrapper WRAPPER.moex [VECTORS.json]

**Result:** Five explicit mathematical stages, per-input exact selected coordinates and norm witness.

**Limit:** Stored math only; no fresh parent replay, actual router, quality or staging.

**In Studio:** Probe Kimi external wrapper. [Offline guide](KIMI-MOEX-V5.md).

### Compare two declared smaller Kimi coordinate budgets

    weightlab-studio --study-kimi-budget CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin RECEIVER.moex [VECTORS.json]

**Result:** Exact gathered external source wrapper, verified full injection/readback, physically restricted latent/FF budget, source-only errors and separate receiver responses.

**Limit:** No outcome-selected map, learned basis, actual router or quality, standard SwiGLU equivalence or staging.

**In Studio:** Compare declared smaller Kimi residual budgets. [Offline guide](KIMI-RESIDUAL-BUDGET.md).

### Compute a Kimi single-slot residual counterfactual

    weightlab-studio --probe-kimi-residual CAPSULE.moex INDEX CONFIG SHARD02_HEADER ADAPTERS.bin [VECTORS.json]

**Result:** Ten stages, original BF16 adapter ranges, unit-mixture post-output RMS and residual-coordinate output.

**Limit:** One fixed unit mixture. No real router, aggregate or additive marginal output, adapters outside pinned range, kernel parity, target edits or model quality.

**In Studio:** Probe Kimi unit-mix residual counterfactual. [Offline guide](KIMI-UNIT-RESIDUAL.md).

### Probe a pinned Kimi v4 operator

    weightlab-studio --probe-kimi-capsule CAPSULE.moex [VECTORS.json]

**Result:** The same seven-stage isolated mathematical SiTU receipt as the original-range command.

**Limit:** Latent-only FP64, no adapters/router/target/kernel parity.

**In Studio:** Probe saved Kimi latent capsule. [Offline guide](KIMI-MOEX-V4.md).

### Calculate one pinned Kimi latent SiTU response

    weightlab-studio --kimi-latent-probe INDEX CONFIG SHARD02_HEADER SLICE.bin [VECTORS.json]

**Result:** weightlab.kimi-latent-situ/1 with exact local range provenance and seven binary64 mathematical stages.

**Limit:** One isolated 3584-wide latent expert only. No original kernel parity, external adapter, router, compatible target basis, staging, or model quality.

**In Studio:** Probe pinned Kimi latent SiTU. [Offline guide](KIMI-LATENT-SITU.md).

### Probe a standalone derived operator

    weightlab-studio --probe-projected-expert DERIVED.moex [VECTORS.json]

**Result:** Isolated SwiGLU response arrays and the complete file digest.

**Limit:** No parent replay, full model, token routing or quality claim.

**In Studio:** Probe derived expert outputs. [Offline guide](DERIVED-EXPERT.md).

### Compare matched router policies over predeclared articles

    weightlab-studio --score-matched-router-cohort BASE_INDEX OLMOE_L12_E0.moex PINNED_13_ARTICLE_MANIFEST.json

**Result:** Seven complete conditions over 13 fixed article windows, paired descriptive article intervals and all signed article effects.

**Limit:** One predeclared score offset and two fixed maps; no significance, holdout, training or checkpoint claim.

**In Studio:** Run predeclared matched router cohort. [Offline guide](ROUTER-COHORT-PROTOCOL.md).

### Separate router policy from foreign expert content

    weightlab-studio --foreign-router-factorial BASE_INDEX OLMOE_L12_E0.moex ID,ID,... OFFSET [--full-logits]

**Result:** Seven fresh model conditions, exact routing exposure, matched NLL effects and paired interaction per target.

**Limit:** One pinned receiver and source, one fixed L0 score offset. No checkpoint edits, training or evidence of transferable skill.

**In Studio:** Compare router policy versus foreign content. [Offline guide](FOREIGN-ROUTER-FACTORIAL.md).

### Compare declared cross-width coordinates

    weightlab-studio --coordinate-projection SOURCE.moex RECEIVER.moex [VECTORS.json]

**Result:** Verified archive and index-map hashes, five isolated outputs per vector, crop-vs-full errors.

**Limit:** Source must be twice both receiver widths. Fixed even/odd maps are not learned alignment; no staging, tokens or quality measurement.

**In Studio:** Compare cross-width coordinate projections. [Offline guide](COORDINATE-PROJECTION.md).

### Compare retained widths

    weightlab-studio --study-width FILE.moex KEEP [LOCAL-VECTORS.json]

**Result:** weightlab.width-study/1: selected strategies, errors and bounds.

**Limit:** Read-only approximate comparison; cannot stage a compact model or guarantee better accuracy.

**In Studio:** Study narrower expert width. [Offline guide](WIDTH-STUDY.md).

### Compare isolated routed responses

    weightlab-studio --routed-study BASE.index.json INSTRUCT-L0E0.moex [VECTORS.json]

**Result:** weightlab.routed-operator-study/1: original and two controlled routed branches.

**Limit:** Pinned Granite layer zero on explicit hidden vectors, not tokens or a whole-model endpoint.

**In Studio:** Compare routed Granite responses. [Offline guide](ROUTED-STUDY.md).

### Replay the first causal block

    weightlab-studio --replay-granite-block BASE.index.json PINNED-DONOR.moex ID[,ID…]

**Result:** weightlab.granite-first-block-replay/1: causal attention, routes and first-block outputs.

**Limit:** Pinned Granite and literal IDs only. Does not score the full vocabulary or all 24 layers.

**In Studio:** Replay first causal Granite block. [Offline guide](CAUSAL-BLOCK-REPLAY.md).

### Score original target IDs

    weightlab-studio --score-granite-tokens BASE.index.json ID,ID[,ID…] [--full-logits]

**Result:** weightlab.granite-token-score/1: teacher-forced logits, rank, NLL and route traces.

**Limit:** One original pinned model, at most four next-token targets, no generation or broad benchmark.

**In Studio:** Score original Granite token sequence. [Offline guide](WHOLE-TOKEN-SCORE.md).

### Compare four token conditions

    weightlab-studio --study-granite-token-conditions BASE.index.json PINNED-L0E0.moex ID,ID[,ID…] [--full-logits]

**Result:** weightlab.granite-token-condition-study/1: independent original, identity, sibling and canonical donor forwards.

**Limit:** At most three prespecified targets. Route fields derive from this actual calculation, not imported counts.

**In Studio:** Compare complete token conditions. [Offline guide](TOKEN-CONDITIONS.md).

### Run fixed cross-family token conditions

    weightlab-studio --trial-foreign-coordinates BASE.index.json OLMOE-L12-E0.moex ID,ID[,ID…] [--full-logits]

**Result:** Four independently computed full receiver conditions, causal exposure, ranked routes and signed per-target NLL changes.

**Limit:** Only pinned Granite Base and pinned OLMoE L12/E0. Three known targets maximum, no fitting, general-quality claim or checkpoint write.

**In Studio:** Score fixed foreign coordinates. [Offline guide](FOREIGN-TOKEN-TRIAL.md).

### Score preregistered article openings

    weightlab-studio --score-foreign-cohort BASE.index.json OLMOE-L12-E0.moex PINNED-COHORT.json

**Result:** 24 genuine separate four-arm trials; paired article means and 20,000 prespecified bootstrap draws; exact identity and exposure results.

**Limit:** 72 known next tokens from very short openings. No fitting, automatic winner, verified pretraining holdout or general quality estimate.

**In Studio:** Score preregistered article openings. [Offline guide](FOREIGN-COHORT.md).

### Test a fixed router offset

    weightlab-studio --study-granite-router-bias BASE_INDEX CANONICAL_DONOR TOKEN_IDS FIXED_OFFSET [--full-logits]

**Result:** weightlab.granite-fixed-router-study/1: four arms, admitted/retained/removed slots and signed target-NLL differences.

**Limit:** Caller-fixed layer-0 expert-0 offset, not fitting or an edited router. Target signs can reverse.

**In Studio:** Study fixed router offset. [Offline guide](ROUTER-OFFSET.md).

## Review a proposed change

### Check an exact contraction

    weightlab-studio --assess-exact-width VERIFIED_ARCHIVE.moex SMALLER_WIDTH

**Result:** weightlab.exact-width-assessment/1: certified pairs/inert channels or no plan.

**Limit:** Successful inspection can return planFound=false. Assessment cannot stage; no hidden-basis adaptation.

**In Studio:** Check exact channel contraction. [Offline guide](EXACT-CHANNEL-FOLD.md).

### Review witnessed expert transfer

    weightlab-studio --plan-transfer ARCHIVE.moex TARGET.safetensors TARGET.binding.json SLOT

**Result:** weightlab.native-transfer/1 with allowed, planned and protected ranges.

**Limit:** Status 3 means unsupported after inspection. Use the separate native review to stage a new checkpoint.

**In Studio:** Compare incoming expert. [Offline guide](NO-TRAINING-TRANSFERS.md).

### Preview joint slot exchange

    weightlab-studio --plan-reindex TARGET BINDING SLOT_A SLOT_B

**Result:** weightlab.router-reindex/1: router rows and expert ranges together.

**Limit:** No write from this CLI; native staging writes a copy. Top-k ties are order-sensitive.

**In Studio:** Exchange router and experts. [Offline guide](NO-TRAINING-TRANSFERS.md).

### Preview calibrated router row stage

    weightlab-studio --plan-calibrated-router MODEL BINDING SLOT ROW.bin RECEIPT.json

**Result:** weightlab.router-row-stage/1 with bound receipt check and review hash.

**Limit:** Requires a bound weightlab.router-calibration-receipt/1 matching checkpoint SHA-256, layer, slot, and before/after row digests. No file write.

**In Studio:** Console-only QA. [Offline guide](ROUTER-REDIRECT.md).

## Write a new file

### Stage a reviewed calibrated router row

    weightlab-studio --apply-calibrated-router MODEL BINDING SLOT ROW.bin RECEIPT.json REVIEW_SHA NEW.safetensors

**Result:** weightlab.router-row-stage/1 with new file SHA-256 and exact untouched-byte verification.

**Limit:** New SafeTensors file only; never overwrites source. Refuses mismatched review hash or unbound calibration receipt.

**In Studio:** Console-only QA. [Offline guide](ROUTER-REDIRECT.md).

## Review a proposed change

### Preview router-only exchange

    weightlab-studio --plan-router-redirect MODEL BINDING A B

**Result:** weightlab.router-redirect/1 with ranges and review hash.

**Limit:** Weights stay in their slots; swapping router coordinates can change behavior.

**In Studio:** Redirect router traffic only. [Offline guide](ROUTER-REDIRECT.md).

## Write a new file

### Stage a reviewed router redirect

    weightlab-studio --apply-router-redirect MODEL BINDING A B REVIEW_SHA NEW.safetensors

**Result:** New checkpoint plus weightlab.router-redirect/1 output receipt.

**Limit:** Requires the reviewed plan hash and unused destination. No training or quality certification.

**In Studio:** Redirect router traffic only. [Offline guide](ROUTER-REDIRECT.md).

### Export a bound expert

    weightlab-studio --export-expert MODEL BINDING SLOT NEW.moex

**Result:** New MOEX v2 archive plus output, sha256, manifestSHA256, bytes and chunks.

**Limit:** Full binding and supported dependencies required; refuse existing files.

**In Studio:** Export expert .moex. [Offline guide](GRANITE-EXPERT-EXPORT.md).

### Export a trained OLMoE shard expert

    weightlab-studio --export-olmoe-expert INDEX CONFIG SHARD_03 LAYER EXPERT NEW.moex

**Result:** New export-only .moex plus weightlab.olmoe-shard-export/1 with exact source matrices and synthetic router controls.

**Limit:** Only the pinned complete third shard and layers 12–15, not all model weights. Top eight weights are not renormalized. No target staging or router editing.

**In Studio:** Export pinned OLMoE shard expert. [Offline guide](OLMOE-SHARD-EXPORT.md).

### Convert a portable expert container

    weightlab-studio --bridge-expert INPUT NEW_OUTPUT

**Result:** New marked .safetensors or restored .moex plus weightlab.expert-interchange-receipt/1.

**Limit:** Lossless container bridge for supported archives; the standalone capsule is not a whole model.

**In Studio:** Exchange MOEX and standalone SafeTensors. [Offline guide](EXPERT-INTERCHANGE.md).

### Combine local shards

    weightlab-studio --materialize-set INDEX.safetensors.index.json NEW.safetensors

**Result:** New single-file checkpoint plus weightlab.materialized-set/1 per-source verification.

**Limit:** Every indexed member must be present; cannot materialize a header-only catalog.

**In Studio:** Combine local shards. [Offline guide](COMBINE-SHARDS.md).

### Align an expert across architectures offline

    weightlab-studio --align-expert SOURCE TARGET OUT_EXPERT OUT_ARTIFACT [--mode whitened-ridge|weight-svd] [--activations ACTIVATIONS.json] [--lambda FLOAT] [--max-rank INT] [--dtype BF16|F16|F32] [--probes VECTORS.json]

**Result:** Native target SafeTensors/MOEX expert plus weightlab.basis-alignment/1 compact artifact and weightlab.align-expert-receipt/1.

**Limit:** Whitened Ridge requires real calibration activations (no synthetic generation). Weight-space SVD leaves basis rotation ambiguity uncalibrated.

**In Studio:** Console-only QA. [Offline guide](BASIS-ALIGNMENT.md).

### Align authenticated Kimi K3.1 Pro to Qwen3.6-35B-A3B

    weightlab-studio --align-kimi-qwen36 CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin QWEN_EVIDENCE_DIR OUT_EXPERT OUT_ARTIFACT [--mode whitened-ridge|weight-svd] [--activations ACTIVATIONS.json] [--lambda FLOAT] [--max-rank INT] [--probes VECTORS.json]

**Result:** Native BF16 Qwen3.6 target expert plus weightlab.basis-alignment/1 artifact and weightlab.kimi-qwen36-alignment/1 receipt.

**Limit:** Requires authenticated Kimi and Qwen3.6 ranges; whitened Ridge requires real paired calibration activations with no synthetic probes.

**In Studio:** Console-only QA. [Offline guide](BASIS-ALIGNMENT.md).

## Run a UI check

### Exercise synthetic acceptance checks

    weightlab-studio --self-test FIXTURE_DIRECTORY --proof-dir PROOF_DIRECTORY

**Result:** Native checks, console verdict and PNGs in the requested proof directory.

**Limit:** Use the supplied synthetic controls and a fresh private proof directory; no trained checkpoint evaluation.

**In Studio:** Console-only QA. [Offline guide](INSTALLING.md).

### Capture actual startup

    weightlab-studio --ui-smoke NEW.png [--open MODEL]

**Result:** New PNG from the live native Qt window; exits after the capture.

**Limit:** An offscreen capture is not physical monitor, GPU speed or clean-install proof on its own.

**In Studio:** Console-only QA. [Offline guide](INSTALLING.md).
