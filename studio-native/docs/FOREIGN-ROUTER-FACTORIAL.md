# Router Bench: separate a routing decision from foreign expert content

A routing intervention can change loss **even if the original expert is left in place**. Comparing a foreign expert under a new router to the unmodified model mixes those effects. Router Bench therefore runs three pairs of complete receiver computations and an independently recomputed identity control.

Open the original local [Granite Base index](WHOLE-TOKEN-SCORE.md), then **Ctrl+K → Compare router policy versus foreign content**. Enter 2–4 literal receiver IDs and a single manual L0/E0 log-score offset between −8 and +8, and choose the [exact original OLMoE L12/E0 archive](FOREIGN-TOKEN-TRIAL.md). No model bytes are written. The first token is context; each later ID is the next known target. No tokenizer, search over offsets, training, or generation is performed.

    weightlab-studio --foreign-router-factorial BASE.index.json OLMOE-L12-E0.moex 0,0,39,227 1.4
    weightlab-studio --foreign-router-factorial BASE.index.json OLMOE-L12-E0.moex 0,0,39,227 -4 --full-logits

Keep the fixed offset explicit when recording a run. Do not compare arms at different policies as though only expert content changed. A positive offset increases E0's score relative to the other slots; it does **not** guarantee entry into top eight, double its eventual mixture weight, or improve loss.

| Computation | Natural router | Same fixed score offset |
| --- | --- | --- |
| Receiver expert | Original + exact independently recomputed identity | Original-offset |
| Declared even coordinates | Even-natural | Even-offset |
| Declared odd coordinates | Odd-natural | Odd-offset |

Every arm advances all 24 receiver layers and evaluates the full 49,152-ID vocabulary. Both maps are the predeclared stride-two/FFN-prefix reductions, not learned alignment. All other L0 router scores are unmodified; usual top-eight selection, tie-breaking and selected-weight normalization are recomputed. Later token states and downstream router decisions may change through the causal prefix.

**Reading the signed chart.** Negative NLL differences mean the listed target token had higher teacher-forced likelihood. “Router only” = original-offset minus original-natural. “Foreign · offset” compares foreign to original *at that same offset*. “Foreign · natural” uses the natural router on both sides. “Interaction” is their difference, not another intervention. All rows, targets and coordinate maps share a zero-centered scale. The exposure badge distinguishes the current selection/mixture from exposure anywhere in the prefix. **Matched 3D** opens on the selected position and shows measured rank changes against the original expert under the selected policy. Copy JSON retains full per-target comparisons, exact router evidence and all seven traces. The optional console flag additionally retains all vocabulary scores.

**Examples, not an evaluation cohort.** At the last target in `0,0,39,227`, a −4 offset removes E0. Both foreign-offset arms then agree exactly with the offset original, even though changing the router alone lowers this target's NLL by 0.411779 nats. With +1.4 on the same sequence, the odd map's *matched* effect at the second target is +1.74843 nats (worse), while the last target's matched effect is −1.39577 (better). Looking at just one direction or target would be misleading. Zero offset is an exact replay control. The tiny deliberately selected literal inputs do not support a claim about language quality, generalization, or useful skill transfer.

Original-file optional audit (no pretrained inputs in hosted packages): `tests/granite-token-score-oracle.mjs --router-factorial ORT_WITNESS GRANITE_DIR NEW_QA_DIR ORIGINAL_OLMOE_SHARD FULL_NATIVE_RECEIPT`. It uses original BF16 payloads, separately computed ONNX attention/router outputs and an explicit original-width projection. Hosted Windows/Linux and clean-package tests use synthetic controls. Results and limitations: [compact QA](QA-FOREIGN-ROUTER-FACTORIAL.json).
