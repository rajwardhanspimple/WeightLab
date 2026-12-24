# Preregistered short-prefix article cohort (no training)

**Frozen input before scoring:** [24 article fingerprints and four literal IDs per article](QA-FOREIGN-COHORT-INPUTS.json), exact file SHA-256 `ec9c8af8d068fa0a67164aae590fa04722354061bfc06aafd7cafb0070d12a95`. This is a paired benchmark of the already-defined [two cross-family maps](FOREIGN-TOKEN-TRIAL.md). It is not choosing a winning map or training a router. It will report both maps, every selected article, and the original and independently recomputed copied identity.

## Source and disjointness

- [Salesforce WikiText, raw WikiText-2 test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1), by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher, derived from English Wikipedia. Dataset card: [license and attribution](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md). Exact source Parquet SHA-256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`. No full articles or titles bundled.
- [IBM Granite Base tokenizer](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base/tree/408b6e90baab8cf24f4aa9f8e19703ffa0a53b29). Both tokenizer.json and tokenizer_config.json are pinned separately in the manifest. Do **not** add BOS, EOS or other special tokens.
- Split rows on a top-level heading; concatenate non-top-level-heading rows in source order; trim surrounding whitespace from the body. For eligibility tokenize its first 16,384 Unicode characters; require at least 64 tokens. In source order drop duplicate normalized titles and duplicate first-64-ID sequences. The pinned materialized data reproduced the archived first-24 group/sample set SHA `002b212d239fcda36b030cd66af646125377c511d77173333587f46c689e2ce9` exactly. Skip those 24 and take eligible articles **25–48**. New group/sample set SHA `012c51dbaf86516c0d2c1311950f1e37f6a4dcabbeb72718de8784d97addbca8`. No routing or score is consulted by the selection script.
- Take **only the first four body IDs** and score three successive known targets per article. No other windows or domain labels. Articles, not tokens, are the 24 resampling units. The publisher calls this its test split; unknown base-model pretraining overlap precludes calling it a verified pretraining holdout.

## Estimand and uncertainty, fixed in advance

Use four independently calculated arms of the complete pinned 24-block Granite receiver: original, copied original, and the fixed even/odd maps from OLMoE L12/E0 to receiver L0/E0. Use each article’s *mean of its three* per-target NLL differences vs its original, then average all 24 article means with equal weight. Higher means worse on these 72 known targets. Include all zero and unexposed groups; do not use conditional exposure to select the primary sample. Report inferred exposure only as a descriptive check alongside the actual measured count.

Use 20,000 paired bootstrap draws of 24 whole article IDs with replacement, seeded 20261223, xorshift32 plus rejection sampling for uniform indexes. Use the same drawn articles for both maps; linearly interpolate 2.5% and 97.5% empirical percentiles. These are descriptive paired intervals for this specific short-prefix design, not familywise hypothesis tests or evidence about general language quality. No prompt generation, fitting, checkpoint mutation or donated router.

## Run locally in native Studio

Open the complete pinned Granite Base index. Ctrl+K → **Score preregistered article openings**, select the authentic OLMoE L12/E0 archive, then confirm **Run all 24**. The installed package supplies the frozen input JSON; a development copy can select it explicitly. Only the public token IDs and group digests are bundled, not model weights or dataset text. The calculation can occupy the CPU for many minutes. Canceling discards partial work and writes no report or model. In the completed view select an article or click its diagram mark and choose **Inspect targets** for the three predictions and measured 3D routes. **Copy full JSON** is the complete fresh result.

    weightlab-studio --score-foreign-cohort BASE.index.json OLMOE-L12-E0.moex QA-FOREIGN-COHORT-INPUTS.json

Archive and receiver identities are the same exact inputs as the single [foreign token trial](FOREIGN-TOKEN-TRIAL.md). The software authenticates the originals and processes four articles per layer batch. Each article has its own causal attention, four separate forward states, target labels and router mixture; immutable authenticated coefficients can be shared for efficiency. Each article's copied identity and unexposed positions must match before any complete result is returned. Laptop allocations are bounded to four four-token articles per batch.

For independent data preparation only, the optional JS script `tests/prepare-foreign-cohort.mjs` uses hyparquet 1.35.3 and @huggingface/tokenizers 0.3.0. Both library versions/registry integrity values and local publisher file identities are checked. No JavaScript or dataset library is required by the shipped native application.

## What happened on this cohort?

All 24 preregistered openings contributed three next-token targets each. The original and freshly recomputed identity arms had the same mean loss, **6.16848 nats per target**. Even-coordinate cropping gave **6.16030**, and odd-coordinate cropping gave **6.16306**. Relative to the original, the paired whole-article means and prespecified percentile intervals were:

| Declared map | Mean change in loss (nats) | 95% paired article interval |
|---|---:|---:|
| Even coordinates, first 512 channels | −0.00818 | −0.04155 to +0.01445 |
| Odd coordinates, first 512 channels | −0.00542 | −0.05432 to +0.03350 |

Both intervals include zero. **This experiment did not establish a reliable benefit from either map.** Nine of 24 articles used the substituted L0 slot; 11/72 positions used it directly, and 24/72 had direct or preceding exposure. The other 15 articles were retained, not filtered out. These short openings do not measure longer-context behavior, pretraining novelty, general skill or the effect of a learned alignment. For overlapping chart marks use the article selector or keyboard to inspect each article individually.

To audit the native result, run the single-article `--trial-foreign-coordinates` command on each frozen group, save its complete receipt as `25.json` through `48.json` and compare:

    node tests/verify-article-cohort.mjs docs/QA-FOREIGN-COHORT-INPUTS.json GROUPED.json STANDALONE_DIR [GUI_COPY.json]

The [small recorded replay summary](QA-FOREIGN-COHORT.json) contains the paired outcome and checks only, not raw logits or article bodies. The optional verifier checks the entire four-arm standalone receipt for each article, all identity and unexposed controls, and separately reconstructs the article resampling.
