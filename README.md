# WeightLab

Inspect real expert weights, plan exact copies without training, and compare patches on real model outputs. WeightLab starts empty. It does not invent weights, runtime observations, or quality scores.

## Current checkout

`main` is a **private source backup**, not a runnable application. The v2.6 React/TypeScript/Rust source is preserved in [`archives/WeightLab-v2.6-Basalt.zip`](archives/WeightLab-v2.6-Basalt.zip). [Archive checksum](archives/SHA256SUMS.txt) · [Architecture and integration map](docs/architecture/CONVERGENCE.md).

The separate C++/Qt native Studio is in the [open foundation PR](https://github.com/rajwardhanspimple/WeightLab/pull/5) and [draft integration PR](https://github.com/rajwardhanspimple/WeightLab/pull/35); it is not merged into `main`. The archive itself contains its own README, scripts, no-training guides, tests and `LICENSE_STATUS.md`. Verify ownership and license permissions before publishing the expanded source or frontend builds.

## No-training policy

WeightLab inspects checkpoints and evaluates exact-copy plans without training. The archived app starts empty: it does not invent weights, runtime observations or quality scores. Its recorded Granite/WikiText aggregate does not establish transfer quality for different architectures. Raw pretrained weights, corpus text, token IDs, logits and private traces are not distributed in this backup.

## Basalt experiment

[Open the notebook](notebooks/WeightLab-Basalt.ipynb) to inspect a captured MoE run. The [status ledger](docs/research/BASALT.md) and [runbook](docs/research/BASALT_RUNBOOK.md) separate hardware placement from model changes. The audit host could not run Blackwell inference. **No Basalt trace or quality result is bundled.** Existing Granite results are independent.

## Next steps

[The convergence map](docs/architecture/CONVERGENCE.md) explains how the archived application and W8SMITH2- overlap, the independent native Studio PR chain, verification boundaries, and the release gate. No files from either application should be copied blindly into `main`.
