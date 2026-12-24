# Router Control: one fixed, virtual score offset

**Question:** For these few known token targets, does changing one expert’s router score actually change its selection or mixture weight? What then happens to the known next-token loss? This is a no-training simulation, not a rewritten router, a fitted bias, or proof that a donor generally improves a model.

Open the complete pinned Granite Base index, choose **Ctrl+K → Study fixed router offset**, enter 2–4 literal vocabulary IDs and one finite offset in [−8, +8], and choose the canonical Instruct layer-0/expert-0 archive. Defaults use zero as the control. Four independent 24-layer CPU runs can take minutes. The progress can be canceled; neither source nor reference is modified.

    weightlab-studio --study-granite-router-bias BASE.index.json CANONICAL_L0_E0.moex 1,39,418 5 --full-logits

## What is held fixed

- **Original:** published Base without expert substitution.
- **Copied identity:** an independently evaluated copy of the original expert. Its complete traces and vocabulary scores must match Original.
- **Natural donor:** the canonical Instruct expert supplies L0/E0’s computation when selected; the actual Base router is unmodified.
- **Fixed-offset donor:** same donor, same coefficients, same literal IDs, but **add the one requested constant to E0’s L0 router score before sorting and softmax**. Every other raw router score is untouched in that first block. The entire top eight and renormalized mixture are recomputed. Later hidden states, attention and routes also rerun and can diverge.

The dashed line marks the eighth-highest *rival* score, excluding E0. On this profile an exact equality selects the lower ID (E0). A missing rank means the expert wasn't selected; its effective mixture weight is zero, not a statement that its original router score was zero. A rank can stay fixed while its normalized weight changes. A downstream prediction can change due to earlier causal context. Changing a stored router row, training, calibrating a new expert, or selecting a best offset is **not** performed.

## Measured examples, with counterexamples

For the known input/targets **1,39,418**, input 1 needs +4.1467837 score units to tie the eighth rival:
- At **+2**, E0 remains outside at input 1 and all 49,152 first-position predicted logits are unchanged. At input 39 E0 stays rank 1 but its mixture weight moves 0.425938→0.845738.
- At **+5**, input 1 now routes E0 at rank 4. The next-target NLL changes by −1.3206934 nats at position 0 and −2.9129888 at position 1 relative to the natural donor.
- At **−4**, E0 exits at input 39. That target’s NLL also fell (−1.6902029), illustrating that membership alone does not explain useful performance.
- Change **only the final target 418→31551** in the +5 example: all four arms keep exactly the same full predicted distributions, residual traces and routes, but the position-1 offset effect is **+0.3508452 nats**, worse rather than better. The two classes are observations for those specified targets, not a performance estimate.
- At **zero** both donor runs matched exactly. The app also withholds comparisons if a causal prefix whose entire mixture stayed untouched yields changed logits.

[QA record](QA-ROUTER-OFFSET.json): three complete independent source-weight ORT/CPU and reverse-order FP64 checks at +2, +5 and −4 covered **1,179,648 vocabulary logits**, **4,608 expert route entries**, raw gate/cutoff values, mixture weights and token losses. Maximum absolute logit discrepancy was 2.10e−13; no broad utility, captured user traffic, trained basis map or Kimi parameter result is implied. A native 150% Qt replay exercised the actual setup, local donor chooser, both held-fixed position charts and exact compact clipboard receipt. Synthetic CI controls cover threshold equality, a just-below tie, exit, probability-only change and nonfinite/out-of-bounds refusal. No model weights, per-vocabulary numerical arrays or generated graphs are distributed.

Optional numerical reproduction (models and intermediate graphs stay local):

    node tests/granite-token-score-oracle.mjs --router-bias ORT_WITNESS BASE_DIRECTORY NEW_PRIVATE_QA_DIR ORIGINAL_INSTRUCT.safetensors NATIVE_FULL_REPORT.json
