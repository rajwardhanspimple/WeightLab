# Four full-model conditions, no training or checkpoint writes

Use this to answer a small question: **for these known next-token targets, what changed when the first block used a particular expert?** It is not a quality leaderboard. Open the materialized [pinned Granite Base](WHOLE-TOKEN-SCORE.md), choose **Ctrl+K → Compare complete token conditions**, enter two to four literal vocabulary IDs, then select the [canonical Instruct layer 0 expert 0 export](GRANITE-EXPERT-EXPORT.md). All work is offline. Four complete CPU forward passes can take minutes; the progress dialog is cancellable. No parameter is fitted or written.

- **Original:** the published Base model.
- **Copied identity:** independently recompute all 24 blocks, using a separate byte-for-byte copy of original expert 0's unchanged coefficients when the first-layer router picks slot 0. All vocabulary logits, scores, ranks and layer traces must agree exactly with Original or comparisons are withheld. This is a numerical identity control, not installation of a changed model.
- **Base sibling:** if layer 0 chooses slot 0, its FFN computation uses Base slot 1's stored gate, up and down projections instead. All other slots stay as in Base.
- **Canonical Instruct:** under the same condition, use the exact pinned Instruct L0E0 archive. Other archives and unsupported configurations are refused; no general cross-basis transplant is authorized.

All four conditions start from the real input IDs, not a stored trace. Later attention and routers recompute from each condition's own states. Thus a position **not** selecting the target itself can still change after an earlier exposed position. Before the first exposure, the complete vocabulary must match exactly. The result plots both alternatives on one signed vertical axis in nats: positive ΔNLL means the known target became less likely, negative means it became more likely. A group label is not a confidence interval. Use the selector or click a position to see its exact change, rank and exposure. Copy JSON for all four receipts, including actual later expert selections. The desktop copy omits bulky full logits; the CLI can include them:

    weightlab-studio --study-granite-token-conditions BASE.index.json CANONICAL-L0E0.moex 39,418,31551 [--full-logits]

## Observed example and limit

The IDs 39,418,31551 provide exactly **two** targets. Layer 0 selected slot 0 at the first input position but not at the second. The sibling condition's signed NLL changes were **−0.7447893, +0.1091251** nats; the Instruct condition's were **+0.0346379, −0.0472743**. Both alternatives helped one target and hurt the other. On the separate unexposed prefix 1,32, every condition independently produced the very same 49,152 logits, NLL, rank and all 24 layer traces. These deliberately small controls do not establish held-out or broad capabilities, a generally better model, or benefits from changing another layer.

[Numeric evidence](QA-TOKEN-CONDITIONS.json) records the worker verification: independent ONNX Runtime 1.21.0 FP64 per-layer causal attention/router, separately accumulated raw BF16 experts and vocabulary, **393,216** logits and **1,536** selected route entries across the four arms. For the Instruct alternative the reference uses the original full publisher-hashed model, not the archive under test. Maximum absolute logit difference was 5.51e−13. An optional actual native GUI witness runs the palette, original chooser, selected bar/condition and complete compact JSON. Synthetic CI does not ship or execute these trained weights.

To reproduce the optional independent math, capture a full native JSON with the CLI, then run:

    node tests/granite-token-score-oracle.mjs --conditions ORT_WITNESS BASE_DIRECTORY NEW_QA_DIRECTORY ORIGINAL_INSTRUCT.safetensors NATIVE_FULL_REPORT.json

Model-derived temporary ONNX graphs are local only. Keep the same [reference dependencies and privacy precautions](WHOLE-TOKEN-SCORE.md). This fresh small experiment is distinct from [previously imported corpus evaluation reports](EVIDENCE-DESK.md).

The [verified layer-major solver](VERIFIED-FORWARD-PASSES.md) avoids repeated authenticated tensor rereads while preserving separate forward states, complete original-file verification and exact outputs.
