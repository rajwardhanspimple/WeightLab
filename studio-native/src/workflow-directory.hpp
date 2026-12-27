#pragma once
#include <QtCore/QJsonArray>
#include <QtCore/QJsonDocument>
#include <QtCore/QJsonObject>
#include <QtCore/QStringList>
namespace wl {
// One embedded ledger used by headless help, packaged docs verification and native browsing.
inline QJsonObject workflowDirectory(){static const QJsonObject d=QJsonDocument::fromJson(R"WLREF({
  "schema": "weightlab.workflow-directory/1",
  "scope": "Native, offline C++ Studio. No command trains a model. Guide entries are descriptions; viewing or copying one never runs it.",
  "categories": {
    "structure": "Inspect stored structure",
    "recorded": "Read imported evidence",
    "fresh": "Run a fresh calculation",
    "plan": "Review a proposed change",
    "write": "Write a new file",
    "qa": "Run a UI check"
  },
  "workflows": [
    {
      "command": "--open",
      "arguments": "MODEL",
      "category": "structure",
      "title": "Open model atlas",
      "receipt": "Native window with Stack, Exploded and Layer views.",
      "limits": "Stored descriptors are not activations. An index needs sibling shards for tensor values.",
      "guide": "docs/DESIGN.md",
      "gui": "Open checkpoint or archive"
    },
    {
      "command": "--inspect",
      "arguments": "MODEL [EXACT_TENSOR_NAME]",
      "category": "structure",
      "title": "Inspect stored tensors",
      "receipt": "weightlab.atlas-summary/1; optional exact tensor location and sample.",
      "limits": "Samples are prefixes; names do not prove execution order.",
      "guide": "docs/T5-DENSE.md",
      "gui": "Focus selected tensor"
    },
    {
      "command": "--catalog-only",
      "arguments": "INDEX [EXACT_TENSOR_NAME]",
      "category": "structure",
      "title": "Read index without weights",
      "receipt": "weightlab.index-catalog/1 with named membership and shard IDs.",
      "limits": "No payloads, scalar values or undeclared shapes.",
      "guide": "docs/INDEX-CATALOG.md",
      "gui": "Open index catalog without weights"
    },
    {"command":"--verify-kimi-capsule","arguments":"CAPSULE.moex INDEX CONFIG SHARD02_HEADER SLICE.bin","category":"structure","title":"Replay saved Kimi capsule against local originals","receipt":"All six stored bytes/roles and original source metadata match; localOriginalReplay is true.","limits":"One original range, not the whole shard or checkpoint.","guide":"docs/KIMI-MOEX-V4.md","gui":"Replay saved Kimi capsule against originals"},
    {"command":"--inspect-kimi-capsule","arguments":"CAPSULE.moex","category":"structure","title":"Inspect verified pinned Kimi capsule","receipt":"V4 six-plane source manifest and exact pin-matched receipt.","limits":"No local-original replay, router, target authority or whole-model inference.","guide":"docs/KIMI-MOEX-V4.md","gui":"Inspect saved Kimi latent capsule"},
    {"command":"--kimi-storage-block","arguments":"INDEX CONFIG SHARD02_HEADER SLICE.bin w1|w2|w3 ROW GROUP","category":"structure","title":"Inspect one verified Kimi MXFP4 block","receipt":"32 original packed nibbles, scale byte, decoded values and exact source byte positions.","limits":"One original L1/E0 range from shard 02, not Kimi inference, a full shard, a native target, or a learned translation.","guide":"docs/KIMI-MXFP4.md","gui":"Open index catalog without weights"},
    {"command":"--kimi-storage-map","arguments":"INDEX CONFIG SHARD02_HEADER SLICE.bin","category":"structure","title":"Map Kimi physical coefficient magnitudes","receipt":"384 physical tiles, half-byte and exponent histograms over three original matrices.","limits":"One original L1/E0 range from shard 02, not Kimi inference, a full shard, a native target, or a learned translation.","guide":"docs/KIMI-MXFP4.md","gui":"Open index catalog without weights"},
    {
      "command": "--kimi-expert-preflight",
      "arguments": "INDEX CONFIG SHARD_02_RAW_HEADER_JSON_OR_SAFETENSORS_PREFIX LAYER EXPERT [VERIFIED_REFERENCE.moex]",
      "category": "structure",
      "title": "Inspect a pinned Kimi slot contract",
      "receipt": "weightlab.kimi-expert-preflight/1 with known planes and explicitly unknown fields.",
      "limits": "Metadata only. Matching dimensions do not establish hidden basis or authorization to stage.",
      "guide": "docs/KIMI-EXPERT-PREFLIGHT.md",
      "gui": "Open index catalog without weights"
    },
    {
      "command": "--granite-binding",
      "arguments": "LOCAL_CHECKPOINT LAYER",
      "category": "structure",
      "title": "Identify the known Granite profile",
      "receipt": "weightlab.binding/2 on standard output after full input verification.",
      "limits": "Applies only to the recognized pinned checkpoint. The command does not save a binding file.",
      "guide": "docs/GRANITE-EXPERT-EXPORT.md",
      "gui": "Verify known Granite profile"
    },
    {
      "command": "--expert-orbit",
      "arguments": "CHECKPOINT.safetensors BINDING.json",
      "category": "structure",
      "title": "Locate stored expert slices",
      "receipt": "weightlab.expert-orbit/1: physical ranges for the bound layer and its router.",
      "limits": "Packed weights and stored slices are distinct from observations of routing.",
      "guide": "docs/EXPERT-ORBIT.md",
      "gui": "Explore bound expert orbit"
    },
    {
      "command": "--olmoe-shard-atlas",
      "arguments": "INDEX.json CONFIG.json SHARD03.safetensors",
      "category": "structure",
      "title": "Map physical OLMoE shard coverage",
      "receipt": "All 3,072 indexed expert projections and 16 routers; exact local shapes and ranges only for verified resident descriptors.",
      "limits": "Only source shard 03 is present. Index-only entries have null dtype/shape/offset. No traffic, inference, staging or editing.",
      "guide": "docs/OLMOE-SHARD-CUTAWAY.md",
      "gui": "Inspect OLMoE shard coverage"
    },
    {
      "command": "--inspect-quant-block",
      "arguments": "FILE.moex gate|up|down ROW BLOCK",
      "category": "structure",
      "title": "Decode one known quantized block",
      "receipt": "weightlab.nvfp4-block/1: raw nibbles, scales, decoded values and source offsets.",
      "limits": "The supported NVFP4 profile is not a generic MXFP4 decoder or an inference trace.",
      "guide": "docs/QUANT-LENS.md",
      "gui": "Inspect quantized weights"
    },
    {
      "command": "--report",
      "arguments": "REPORT.json",
      "category": "recorded",
      "title": "Open an archived evaluation",
      "receipt": "Native Evidence Desk: source, identity control and supported paired outcomes.",
      "limits": "Imports a previously recorded run; it does not run the model.",
      "guide": "docs/EVIDENCE-DESK.md",
      "gui": "Open evaluation report"
    },
    {
      "command": "--inspect-report",
      "arguments": "REPORT.json",
      "category": "recorded",
      "title": "Inspect archived quality contrasts",
      "receipt": "weightlab.native-evidence/1; no contrasts if the identity check failed.",
      "limits": "An unavailable interval stays unavailable. A gain on one corpus is not general quality.",
      "guide": "docs/EVIDENCE-DESK.md",
      "gui": "Open evaluation report"
    },
    {
      "command": "--inspect-routing",
      "arguments": "REPORT.json",
      "category": "recorded",
      "title": "Inspect archived routing counts",
      "receipt": "weightlab.imported-routing/1 when a validated trace is present.",
      "limits": "Positions and assignments have different denominators; a missing histogram is not zero.",
      "guide": "docs/OBSERVED-ROUTING.md",
      "gui": "Open evaluation report"
    },
    {
      "command": "--probe-expert",
      "arguments": "EXPERT.moex [LOCAL_VECTORS.json]",
      "category": "fresh",
      "title": "Evaluate one isolated expert",
      "receipt": "weightlab.isolated-expert-probes/1: per-vector response and intermediate statistics.",
      "limits": "Diagnostic vectors are not tokens; no router, complete model or training.",
      "guide": "docs/PROBE-LAB.md",
      "gui": "Probe expert response"
    },
    {"command":"--export-kimi-capsule","arguments":"INDEX CONFIG SHARD02_HEADER SLICE.bin NEW.moex","category":"write","title":"Write lossless pinned Kimi latent capsule","receipt":"New v4 file containing six original physical planes, exact verified readback and full digest.","limits":"No source mutation, target binding, general import or overwrite.","guide":"docs/KIMI-MOEX-V4.md","gui":"Export pinned Kimi latent capsule"},
    {"command":"--export-projected-expert","arguments":"SOURCE.moex RECEIVER.moex even|odd NEW.moex","category":"write","title":"Save a declared coordinate expert","receipt":"New MOEX v3 with three real projected matrices, map, archive identities and output digest.","limits":"Never modifies either parent. No learned basis, router or original expert slot.","guide":"docs/DERIVED-EXPERT.md","gui":"Compare cross-width coordinate projections"},
    {"command":"--verify-projected-expert","arguments":"DERIVED.moex SOURCE.moex RECEIVER.moex","category":"structure","title":"Replay both original archives","receipt":"Recomputes the complete header and every projected source word.","limits":"Requires two exact parent archives; this proves provenance under the declared map, not translation quality.","guide":"docs/DERIVED-EXPERT.md","gui":"Replay derived expert provenance"},
    {"command":"--inspect-qwen36-source","arguments":"EVIDENCE_DIRECTORY","category":"structure","title":"Inspect authenticated original Qwen3.6 selected ranges","receipt":"Official pinned config/index/two headers and three exact original BF16 range receipts.","limits":"No whole shard, checkpoint, target binding or runtime.","guide":"docs/KIMI-QWEN36-COMPATIBILITY.md","gui":"Inspect original Qwen3.6 source evidence"},
    {"command":"--probe-qwen36-source","arguments":"EVIDENCE_DIRECTORY [VECTORS.json]","category":"fresh","title":"Calculate original Qwen isolated slot and diagnostic router","receipt":"Full original slot0 SwiGLU response, actual 256 stored router logits, full softmax and selected top8.","limits":"Explicit hidden vectors, FP64 lower-slot tie convention, no tokens or original runtime/target writes.","guide":"docs/KIMI-QWEN36-COMPATIBILITY.md","gui":"Probe original Qwen3.6 isolated slot and router"},
    {"command":"--study-kimi-qwen36-budget","arguments":"CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin QWEN_EVIDENCE_DIRECTORY [VECTORS.json]","category":"fresh","title":"Compare declared Kimi budgets against real Qwen geometry","receipt":"Two explicit H2048/F512 budgets, actual isolated original Qwen reference/router, exact global standard-SwiGLU ray witness.","limits":"No shared basis, actual model/quality or target writes; exact algebra rejection only specific declared full wrapper.","guide":"docs/KIMI-QWEN36-COMPATIBILITY.md","gui":"Compare Kimi budgets to original Qwen3.6 slot"},
    {"command":"--capture-target-activations","arguments":"TARGET.safetensors LAYER DATASET.json NEW_ACTIVATIONS.json","category":"write","title":"Capture token-embedding proxy activations (audit-only)","receipt":"weightlab.authentic-activations/1 tagged captureSource=token-embedding-proxy (precedingTransformerExecuted=false, stagingEligible=false) bound to checkpoint and dataset SHA-256.","limits":"Reads embed_tokens with optional layernorm and skips preceding transformer execution; native staging remains disabled for proxy-only captures.","guide":"docs/KIMI-LOCAL-SWIGLU-FOLD.md","gui":""},
    {"command":"--fold-kimi-local-swiglu","arguments":"CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin TARGET.safetensors LAYER SLOT ACTIVATIONS.json MAX_REL_L2 prefix|spread [NEW_STAGED.safetensors]","category":"write","title":"Fold Kimi expert into native local SwiGLU","receipt":"weightlab.kimi-local-swiglu-fold-receipt/1 with empirical norm calibration, non-additivity bounds, held-out BF16 verification and optional byte-isolated SafeTensors staging.","limits":"Finite-domain approximation only; staging requires real target-layer captured inputs (captureSource=target-layer-forward, precedingTransformerExecuted=true) and independently held-out examples; proxy captures keep staging disabled.","guide":"docs/KIMI-LOCAL-SWIGLU-FOLD.md","gui":"Fold Kimi expert into local native SwiGLU"},
    {"command":"--kimi-wrapper-factorial","arguments":"GRANITE_BASE_INDEX PREFIX.moex SPREAD.moex CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin ID,ID,... OFFSET [--full-logits]","category":"fresh","title":"Matched router policy bench for full Kimi wrappers","receipt":"Seven complete source-authenticated receiver runs, actual same-policy exposure and matched target NLL effects.","limits":"No training, weight writes, original Kimi routed aggregate, shared basis or quality. Explicit fixed score only.","guide":"docs/KIMI-WRAPPER-ROUTER.md","gui":"Compare matched router policies for full Kimi wrappers"},
    {"command":"--kimi-wrapper-receiver","arguments":"GRANITE_BASE_INDEX PREFIX.moex SPREAD.moex CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin ID,ID,... [--full-logits]","category":"fresh","title":"Compare two full Kimi external wrappers in the same Granite receiver","receipt":"Fresh original/identity/prefix/spread conditions with original parent replay, exact router exposure, target NLL/ranked routes.","limits":"Read-only one pinned receiver and two fixed maps. No Kimi aggregate routing, shared basis, training, staging, general usefulness or model quality.","guide":"docs/KIMI-WRAPPER-RECEIVER.md","gui":"Compare Kimi wrappers in the pinned Granite receiver"},
    {"command":"--export-kimi-mixture","arguments":"V5.moex V4.moex INDEX CONFIG HEADER ADAPTERS.bin E1.bin NEW.moex","category":"write","title":"Save a pinned two-slot Kimi composition","receipt":"Fifteen exact chunks, both original source ranges, replay of the shared gathered adapter parent.","limits":"No overwrite, target staging, router, training or shared receiver basis.","guide":"docs/KIMI-MOEX-V6.md","gui":"Save Kimi two-slot composition"},
    {"command":"--inspect-kimi-mixture","arguments":"V6.moex","category":"structure","title":"Inspect two-slot source composition storage","receipt":"Both original source pins, original gamma, embedded v5 identity and stored digests.","limits":"Gathered parent provenance is not replayed.","guide":"docs/KIMI-MOEX-V6.md","gui":"Inspect Kimi two-slot composition"},
    {"command":"--verify-kimi-mixture","arguments":"V6.moex V5.moex V4.moex INDEX CONFIG HEADER ADAPTERS.bin E1.bin","category":"structure","title":"Replay two-slot source composition parents","receipt":"Full parent replay of all fifteen chunks and the exact file.","limits":"No claim whole checkpoint, actual router, quality or target compatibility.","guide":"docs/KIMI-MOEX-V6.md","gui":"Replay Kimi composition parents"},
    {"command":"--probe-kimi-mixture","arguments":"V6.moex COEFF_E0 COEFF_E1 [VECTORS.json]","category":"fresh","title":"Calculate caller-fixed two-slot latent aggregation","receipt":"Both isolated latent outputs, weighted sum, shared post-mix norm and up; separately normalized wrong-order control.","limits":"Declared mathematical FP64 operator, no real router, inference, basis fit or staging.","guide":"docs/KIMI-MOEX-V6.md","gui":"Probe Kimi two-slot mixture"},
    {"command":"--export-kimi-wrapper","arguments":"CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin WIDTH prefix|spread NEW.moex","category":"write","title":"Write a portable external coordinate wrapper","receipt":"Complete new derived v5 wrapper, original pins, exact gathered-word replay and full digest.","limits":"No staging, overwrite, smaller inner widths or shared basis.","guide":"docs/KIMI-MOEX-V5.md","gui":"Save declared Kimi external wrapper"},
    {"command":"--inspect-kimi-wrapper","arguments":"WRAPPER.moex","category":"structure","title":"Inspect Kimi external wrapper storage","receipt":"Nine stored chunks, original expert and norm pins; declared map and digests.","limits":"Gathered adapter provenance is not replayed.","guide":"docs/KIMI-MOEX-V5.md","gui":"Inspect Kimi external wrapper"},
    {"command":"--verify-kimi-wrapper","arguments":"WRAPPER.moex CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin","category":"structure","title":"Replay external wrapper source parents","receipt":"Rebuild exact map, all nine chunks and full canonical file.","limits":"This authenticates derivation, not recipient compatibility or useful skill.","guide":"docs/KIMI-MOEX-V5.md","gui":"Replay Kimi external wrapper parents"},
    {"command":"--probe-kimi-wrapper","arguments":"WRAPPER.moex [VECTORS.json]","category":"fresh","title":"Calculate stored Kimi external wrapper responses","receipt":"Five explicit mathematical stages, per-input exact selected coordinates and norm witness.","limits":"Stored math only; no fresh parent replay, actual router, quality or staging.","guide":"docs/KIMI-MOEX-V5.md","gui":"Probe Kimi external wrapper"},
    {"command":"--study-kimi-budget","arguments":"CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin RECEIVER.moex [VECTORS.json]","category":"fresh","title":"Compare two declared smaller Kimi coordinate budgets","receipt":"Exact gathered external source wrapper, verified full injection/readback, physically restricted latent/FF budget, source-only errors and separate receiver responses.","limits":"No outcome-selected map, learned basis, actual router or quality, standard SwiGLU equivalence or staging.","guide":"docs/KIMI-RESIDUAL-BUDGET.md","gui":"Compare declared smaller Kimi residual budgets"},
    {"command":"--probe-kimi-residual","arguments":"CAPSULE.moex INDEX CONFIG SHARD02_HEADER ADAPTERS.bin [VECTORS.json]","category":"fresh","title":"Compute a Kimi single-slot residual counterfactual","receipt":"Ten stages, original BF16 adapter ranges, unit-mixture post-output RMS and residual-coordinate output.","limits":"One fixed unit mixture. No real router, aggregate or additive marginal output, adapters outside pinned range, kernel parity, target edits or model quality.","guide":"docs/KIMI-UNIT-RESIDUAL.md","gui":"Probe Kimi unit-mix residual counterfactual"},
    {"command":"--probe-kimi-capsule","arguments":"CAPSULE.moex [VECTORS.json]","category":"fresh","title":"Probe a pinned Kimi v4 operator","receipt":"The same seven-stage isolated mathematical SiTU receipt as the original-range command.","limits":"Latent-only FP64, no adapters/router/target/kernel parity.","guide":"docs/KIMI-MOEX-V4.md","gui":"Probe saved Kimi latent capsule"},
    {"command":"--kimi-latent-probe","arguments":"INDEX CONFIG SHARD02_HEADER SLICE.bin [VECTORS.json]","category":"fresh","title":"Calculate one pinned Kimi latent SiTU response","receipt":"weightlab.kimi-latent-situ/1 with exact local range provenance and seven binary64 mathematical stages.","limits":"One isolated 3584-wide latent expert only. No original kernel parity, external adapter, router, compatible target basis, staging, or model quality.","guide":"docs/KIMI-LATENT-SITU.md","gui":"Probe pinned Kimi latent SiTU"},
    {"command":"--probe-projected-expert","arguments":"DERIVED.moex [VECTORS.json]","category":"fresh","title":"Probe a standalone derived operator","receipt":"Isolated SwiGLU response arrays and the complete file digest.","limits":"No parent replay, full model, token routing or quality claim.","guide":"docs/DERIVED-EXPERT.md","gui":"Probe derived expert outputs"},
    {"command":"--score-matched-router-cohort","arguments":"BASE_INDEX OLMOE_L12_E0.moex PINNED_13_ARTICLE_MANIFEST.json","category":"fresh","title":"Compare matched router policies over predeclared articles","receipt":"Seven complete conditions over 13 fixed article windows, paired descriptive article intervals and all signed article effects.","limits":"One predeclared score offset and two fixed maps; no significance, holdout, training or checkpoint claim.","guide":"docs/ROUTER-COHORT-PROTOCOL.md","gui":"Run predeclared matched router cohort"},
    {"command":"--foreign-router-factorial","arguments":"BASE_INDEX OLMOE_L12_E0.moex ID,ID,... OFFSET [--full-logits]","category":"fresh","title":"Separate router policy from foreign expert content","receipt":"Seven fresh model conditions, exact routing exposure, matched NLL effects and paired interaction per target.","limits":"One pinned receiver and source, one fixed L0 score offset. No checkpoint edits, training or evidence of transferable skill.","guide":"docs/FOREIGN-ROUTER-FACTORIAL.md","gui":"Compare router policy versus foreign content"},
    {
      "command": "--coordinate-projection",
      "arguments": "SOURCE.moex RECEIVER.moex [VECTORS.json]",
      "category": "fresh",
      "title": "Compare declared cross-width coordinates",
      "receipt": "Verified archive and index-map hashes, five isolated outputs per vector, crop-vs-full errors.",
      "limits": "Source must be twice both receiver widths. Fixed even/odd maps are not learned alignment; no staging, tokens or quality measurement.",
      "guide": "docs/COORDINATE-PROJECTION.md",
      "gui": "Compare cross-width coordinate projections"
    },
    {
      "command": "--study-width",
      "arguments": "FILE.moex KEEP [LOCAL-VECTORS.json]",
      "category": "fresh",
      "title": "Compare retained widths",
      "receipt": "weightlab.width-study/1: selected strategies, errors and bounds.",
      "limits": "Read-only approximate comparison; cannot stage a compact model or guarantee better accuracy.",
      "guide": "docs/WIDTH-STUDY.md",
      "gui": "Study narrower expert width"
    },
    {
      "command": "--routed-study",
      "arguments": "BASE.index.json INSTRUCT-L0E0.moex [VECTORS.json]",
      "category": "fresh",
      "title": "Compare isolated routed responses",
      "receipt": "weightlab.routed-operator-study/1: original and two controlled routed branches.",
      "limits": "Pinned Granite layer zero on explicit hidden vectors, not tokens or a whole-model endpoint.",
      "guide": "docs/ROUTED-STUDY.md",
      "gui": "Compare routed Granite responses"
    },
    {
      "command": "--replay-granite-block",
      "arguments": "BASE.index.json PINNED-DONOR.moex ID[,ID…]",
      "category": "fresh",
      "title": "Replay the first causal block",
      "receipt": "weightlab.granite-first-block-replay/1: causal attention, routes and first-block outputs.",
      "limits": "Pinned Granite and literal IDs only. Does not score the full vocabulary or all 24 layers.",
      "guide": "docs/CAUSAL-BLOCK-REPLAY.md",
      "gui": "Replay first causal Granite block"
    },
    {
      "command": "--score-granite-tokens",
      "arguments": "BASE.index.json ID,ID[,ID…] [--full-logits]",
      "category": "fresh",
      "title": "Score original target IDs",
      "receipt": "weightlab.granite-token-score/1: teacher-forced logits, rank, NLL and route traces.",
      "limits": "One original pinned model, at most four next-token targets, no generation or broad benchmark.",
      "guide": "docs/WHOLE-TOKEN-SCORE.md",
      "gui": "Score original Granite token sequence"
    },
    {
      "command": "--study-granite-token-conditions",
      "arguments": "BASE.index.json PINNED-L0E0.moex ID,ID[,ID…] [--full-logits]",
      "category": "fresh",
      "title": "Compare four token conditions",
      "receipt": "weightlab.granite-token-condition-study/1: independent original, identity, sibling and canonical donor forwards.",
      "limits": "At most three prespecified targets. Route fields derive from this actual calculation, not imported counts.",
      "guide": "docs/TOKEN-CONDITIONS.md",
      "gui": "Compare complete token conditions"
    },
    {
      "command": "--trial-foreign-coordinates",
      "arguments": "BASE.index.json OLMOE-L12-E0.moex ID,ID[,ID…] [--full-logits]",
      "category": "fresh",
      "title": "Run fixed cross-family token conditions",
      "receipt": "Four independently computed full receiver conditions, causal exposure, ranked routes and signed per-target NLL changes.",
      "limits": "Only pinned Granite Base and pinned OLMoE L12/E0. Three known targets maximum, no fitting, general-quality claim or checkpoint write.",
      "guide": "docs/FOREIGN-TOKEN-TRIAL.md",
      "gui": "Score fixed foreign coordinates"
    },
    {
      "command": "--score-foreign-cohort",
      "arguments": "BASE.index.json OLMOE-L12-E0.moex PINNED-COHORT.json",
      "category": "fresh",
      "title": "Score preregistered article openings",
      "receipt": "24 genuine separate four-arm trials; paired article means and 20,000 prespecified bootstrap draws; exact identity and exposure results.",
      "limits": "72 known next tokens from very short openings. No fitting, automatic winner, verified pretraining holdout or general quality estimate.",
      "guide": "docs/FOREIGN-COHORT.md",
      "gui": "Score preregistered article openings"
    },
    {
      "command": "--study-granite-router-bias",
      "arguments": "BASE_INDEX CANONICAL_DONOR TOKEN_IDS FIXED_OFFSET [--full-logits]",
      "category": "fresh",
      "title": "Test a fixed router offset",
      "receipt": "weightlab.granite-fixed-router-study/1: four arms, admitted/retained/removed slots and signed target-NLL differences.",
      "limits": "Caller-fixed layer-0 expert-0 offset, not fitting or an edited router. Target signs can reverse.",
      "guide": "docs/ROUTER-OFFSET.md",
      "gui": "Study fixed router offset"
    },
    {
      "command": "--assess-exact-width",
      "arguments": "VERIFIED_ARCHIVE.moex SMALLER_WIDTH",
      "category": "plan",
      "title": "Check an exact contraction",
      "receipt": "weightlab.exact-width-assessment/1: certified pairs/inert channels or no plan.",
      "limits": "Successful inspection can return planFound=false. Assessment cannot stage; no hidden-basis adaptation.",
      "guide": "docs/EXACT-CHANNEL-FOLD.md",
      "gui": "Check exact channel contraction"
    },
    {
      "command": "--plan-transfer",
      "arguments": "ARCHIVE.moex TARGET.safetensors TARGET.binding.json SLOT",
      "category": "plan",
      "title": "Review witnessed expert transfer",
      "receipt": "weightlab.native-transfer/1 with allowed, planned and protected ranges.",
      "limits": "Status 3 means unsupported after inspection. Use the separate native review to stage a new checkpoint.",
      "guide": "docs/NO-TRAINING-TRANSFERS.md",
      "gui": "Compare incoming expert"
    },
    {
      "command": "--plan-reindex",
      "arguments": "TARGET BINDING SLOT_A SLOT_B",
      "category": "plan",
      "title": "Preview joint slot exchange",
      "receipt": "weightlab.router-reindex/1: router rows and expert ranges together.",
      "limits": "No write from this CLI; native staging writes a copy. Top-k ties are order-sensitive.",
      "guide": "docs/NO-TRAINING-TRANSFERS.md",
      "gui": "Exchange router and experts"
    },
    {
      "command": "--plan-calibrated-router",
      "arguments": "MODEL BINDING SLOT ROW.bin RECEIPT.json",
      "category": "plan",
      "title": "Preview calibrated router row stage",
      "receipt": "weightlab.router-row-stage/1 with bound receipt check and review hash.",
      "limits": "Requires a bound weightlab.router-calibration-receipt/1 matching checkpoint SHA-256, layer, slot, and before/after row digests. No file write.",
      "guide": "docs/ROUTER-REDIRECT.md",
      "gui": ""
    },
    {
      "command": "--apply-calibrated-router",
      "arguments": "MODEL BINDING SLOT ROW.bin RECEIPT.json REVIEW_SHA NEW.safetensors",
      "category": "write",
      "title": "Stage a reviewed calibrated router row",
      "receipt": "weightlab.router-row-stage/1 with new file SHA-256 and exact untouched-byte verification.",
      "limits": "New SafeTensors file only; never overwrites source. Refuses mismatched review hash or unbound calibration receipt.",
      "guide": "docs/ROUTER-REDIRECT.md",
      "gui": ""
    },
    {
      "command": "--plan-router-redirect",
      "arguments": "MODEL BINDING A B",
      "category": "plan",
      "title": "Preview router-only exchange",
      "receipt": "weightlab.router-redirect/1 with ranges and review hash.",
      "limits": "Weights stay in their slots; swapping router coordinates can change behavior.",
      "guide": "docs/ROUTER-REDIRECT.md",
      "gui": "Redirect router traffic only"
    },
    {
      "command": "--apply-router-redirect",
      "arguments": "MODEL BINDING A B REVIEW_SHA NEW.safetensors",
      "category": "write",
      "title": "Stage a reviewed router redirect",
      "receipt": "New checkpoint plus weightlab.router-redirect/1 output receipt.",
      "limits": "Requires the reviewed plan hash and unused destination. No training or quality certification.",
      "guide": "docs/ROUTER-REDIRECT.md",
      "gui": "Redirect router traffic only"
    },
    {
      "command": "--export-expert",
      "arguments": "MODEL BINDING SLOT NEW.moex",
      "category": "write",
      "title": "Export a bound expert",
      "receipt": "New MOEX v2 archive plus output, sha256, manifestSHA256, bytes and chunks.",
      "limits": "Full binding and supported dependencies required; refuse existing files.",
      "guide": "docs/GRANITE-EXPERT-EXPORT.md",
      "gui": "Export expert .moex"
    },
    {
      "command": "--export-olmoe-expert",
      "arguments": "INDEX CONFIG SHARD_03 LAYER EXPERT NEW.moex",
      "category": "write",
      "title": "Export a trained OLMoE shard expert",
      "receipt": "New export-only .moex plus weightlab.olmoe-shard-export/1 with exact source matrices and synthetic router controls.",
      "limits": "Only the pinned complete third shard and layers 12–15, not all model weights. Top eight weights are not renormalized. No target staging or router editing.",
      "guide": "docs/OLMOE-SHARD-EXPORT.md",
      "gui": "Export pinned OLMoE shard expert"
    },
    {
      "command": "--bridge-expert",
      "arguments": "INPUT NEW_OUTPUT",
      "category": "write",
      "title": "Convert a portable expert container",
      "receipt": "New marked .safetensors or restored .moex plus weightlab.expert-interchange-receipt/1.",
      "limits": "Lossless container bridge for supported archives; the standalone capsule is not a whole model.",
      "guide": "docs/EXPERT-INTERCHANGE.md",
      "gui": "Exchange MOEX and standalone SafeTensors"
    },
    {
      "command": "--materialize-set",
      "arguments": "INDEX.safetensors.index.json NEW.safetensors",
      "category": "write",
      "title": "Combine local shards",
      "receipt": "New single-file checkpoint plus weightlab.materialized-set/1 per-source verification.",
      "limits": "Every indexed member must be present; cannot materialize a header-only catalog.",
      "guide": "docs/COMBINE-SHARDS.md",
      "gui": "Combine local shards"
    },
    {
      "command": "--align-expert",
      "arguments": "SOURCE TARGET OUT_EXPERT OUT_ARTIFACT [--mode whitened-ridge|weight-svd] [--activations ACTIVATIONS.json] [--lambda FLOAT] [--max-rank INT] [--dtype BF16|F16|F32] [--probes VECTORS.json]",
      "category": "write",
      "title": "Align an expert across architectures offline",
      "receipt": "Native target SafeTensors/MOEX expert plus weightlab.basis-alignment/1 compact artifact and weightlab.align-expert-receipt/1.",
      "limits": "Whitened Ridge requires real calibration activations (no synthetic generation). Weight-space SVD leaves basis rotation ambiguity uncalibrated.",
      "guide": "docs/BASIS-ALIGNMENT.md",
      "gui": ""
    },
    {
      "command": "--align-kimi-qwen36",
      "arguments": "CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin QWEN_EVIDENCE_DIR OUT_EXPERT OUT_ARTIFACT [--mode whitened-ridge|weight-svd] [--activations ACTIVATIONS.json] [--lambda FLOAT] [--max-rank INT] [--probes VECTORS.json]",
      "category": "write",
      "title": "Align authenticated Kimi K3.1 Pro to Qwen3.6-35B-A3B",
      "receipt": "Native BF16 Qwen3.6 target expert plus weightlab.basis-alignment/1 artifact and weightlab.kimi-qwen36-alignment/1 receipt.",
      "limits": "Requires authenticated Kimi and Qwen3.6 ranges; whitened Ridge requires real paired calibration activations with no synthetic probes.",
      "guide": "docs/BASIS-ALIGNMENT.md",
      "gui": ""
    },
    {
      "command": "--self-test",
      "arguments": "FIXTURE_DIRECTORY --proof-dir PROOF_DIRECTORY",
      "category": "qa",
      "title": "Exercise synthetic acceptance checks",
      "receipt": "Native checks, console verdict and PNGs in the requested proof directory.",
      "limits": "Use the supplied synthetic controls and a fresh private proof directory; no trained checkpoint evaluation.",
      "guide": "docs/INSTALLING.md",
      "gui": ""
    },
    {
      "command": "--ui-smoke",
      "arguments": "NEW.png [--open MODEL]",
      "category": "qa",
      "title": "Capture actual startup",
      "receipt": "New PNG from the live native Qt window; exits after the capture.",
      "limits": "An offscreen capture is not physical monitor, GPU speed or clean-install proof on its own.",
      "guide": "docs/INSTALLING.md",
      "gui": ""
    }
  ]
})WLREF").object();return d;}
inline QString workflowDescription(const QJsonObject&o){
    auto d=workflowDirectory();auto category=d["categories"].toObject()[o["category"].toString()].toString();
    return QString("%1\n%2\n\nweightlab-studio %3 %4\n\nResult: %5\nLimit: %6\nNative action: %7\nOffline guide: %8").arg(o["title"].toString(),category,o["command"].toString(),o["arguments"].toString(),o["receipt"].toString(),o["limits"].toString(),o["gui"].toString().isEmpty()?QString("Console only"):o["gui"].toString(),o["guide"].toString());
}
inline QString workflowHelp(){
    auto d=workflowDirectory();QStringList out{"WeightLab Studio · native, offline, no training","Use weightlab-studio --help COMMAND for its arguments, result, limits and offline guide.","For structured output: weightlab-studio --workflow-guide --json","Start the GUI without arguments. Windows: use weightlab-studio.exe for console output.",{}};
    QString previous;for(auto v:d["workflows"].toArray()){auto w=v.toObject();auto cat=w["category"].toString();if(cat!=previous){out<<d["categories"].toObject()[cat].toString();previous=cat;}out<<"  "+w["command"].toString().leftJustified(34,' ')+w["title"].toString();}
    out<<""<<"Other options: -h/--help, --help-all (Qt options), -v/--version; -o is an alias for --open."<<"--proof-dir modifies --self-test; --full-logits modifies only the calls that list it.";return out.join('\n');
}
}
