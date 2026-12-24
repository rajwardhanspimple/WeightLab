# A fixed foreign expert inside a small receiver, without training

**Question:** If a larger expert is reduced by either one of two declared coordinate maps, does it change the next-token distribution **when the smaller receiver actually calls it**? This is a read-only intervention calculated in memory. It writes neither an expert nor a model checkpoint. It is not finding a hidden-space alignment.

### Inputs

1. The complete original IBM Granite 3.1 1B-A400M Base revision already supported by the [whole token scorer](WHOLE-TOKEN-SCORE.md). Use its original two local SafeTensors shards, index, and config. Studio requires exact publisher file identities, not a reshaped model.
2. The exact OLMoE L12/E0 archive exported using [the pinned third-shard source preset](OLMOE-SHARD-EXPORT.md), whole archive SHA-256 `30d5b32151a81908bdd5bf84fbb307cd5b4e2b418c890b65c71bd9745a7bf794`. A valid but different MOEX is not an input to this experiment. Merely changing metadata does not make one equivalent. The two other OLMoE source shards are not needed or claimed verified.
3. Two to four literal receiver vocabulary IDs (0–49,151). First ID is the first input; each following ID is a known next target. The final ID is scored but not fed as context.

Open the full local Granite Base index. Ctrl+K → **Score fixed foreign coordinates**. Type the IDs, then select the specific OLMoE archive. Source verification and the four forward passes can be canceled. Select a target and map in the result window or choose **3D routes** to inspect measured ordered slots, not guessed connectivity. **Copy JSON** includes all signed target changes and the original layer-zero mixture. The console adds optional full-vocabulary logits:

    weightlab-studio --trial-foreign-coordinates BASE.index.json OLMOE-L12-E0.moex 39,418,31551
    weightlab-studio --trial-foreign-coordinates BASE.index.json OLMOE-L12-E0.moex 39,418,31551 --full-logits

### Conditions, fixed before scoring

- **Original:** unmodified Granite Base, all 24 causal decoder blocks.
- **Identity:** independently repeat the entire receiver run, copying L0/E0's original matrices when it is selected. Refuse comparisons unless every trace and every scored logit agrees.
- **Even crop:** only the computation at receiver L0/E0 is replaced. Receiver hidden coordinate j is injected into source coordinate 2j; source output 2j is read back. Use source intermediate indices 0–511. Gate, up and down coefficient words are copied exactly from the wider BF16 source.
- **Odd crop:** same experiment for coordinate 2j+1, also retaining the first 512 of 1,024 source intermediate channels. Both maps are reported, not sampled or selected based on performance. See [Projection Bench](COORDINATE-PROJECTION.md) for full-vs-cropped isolated controls.

The original receiver router, normalization and attention operators remain in place. OLMoE routing is **not** used to choose receiver slots. At layer zero the four ordered mixtures must agree before intervention. Subsequent positions may change through causal attention even when L0/E0 is not selected at that later position; all subsequent attention, routing, experts, residuals and the tied vocabulary head are recomputed for each condition. Without earlier or current selection, every original logit, ordered route and residual statistic must be exactly unchanged.

A positive delta NLL means worse for that one supplied target; negative means better for that target. A correctly computed change, even a favorable one, is not a quality benchmark or evidence of successful skill transfer. This deliberately rejects arbitrary capsules, targets, quantization, operators and coordinate correspondences. No model is trained, tuned, saved or deployed by this study.

### Three explicit exposure controls

The [original-weight framework receipt](QA-FOREIGN-TOKEN-TRIAL.json) covers seven known targets in three literal-ID sequences. A separate ONNX Runtime FP64 causal block oracle plus reverse-order source-matrix/vocabulary evaluation checked **1,376,256** vocabulary values. All identity and unexposed distributions agree exactly. In `39,418,31551`, both maps lowered NLL for ID 418 (even −0.5072, odd −0.8843 nats) but raised it for ID 31551 (+2.0275 and +0.2490). The latter position did not call L0/E0 itself: it inherited context from the first. In the never-exposed `1,1,1` example every distribution was unchanged. No averages over these deliberately chosen exposure controls are advertised as a quality result.

The optional original-file oracle is `tests/granite-token-score-oracle.mjs --foreign`; it uses a separate ONNX Runtime witness and the complete original OLMoE third shard, **not Studio’s already projected matrices**, to recreate the experiment. Native hosted automated tests use synthetic fixtures without pretrained weights; pretrained matrix bytes and full-vocabulary arrays are never bundled; the small aggregate receipt is included.
