# WeightLab

Inspect real expert weights, plan exact copies without training, and compare patches on real model outputs. WeightLab starts empty. It does not invent weights, runtime observations, or quality scores.

## Native Windows and Linux Studio

The native desktop app is in [studio-native](studio-native/README.md). It runs locally using C++17 and Qt Widgets, with no Python or embedded browser runtime. Start with the [Windows / Ubuntu installation guide](studio-native/docs/INSTALLING.md) or [build from source](studio-native/README.md#build).

Open a model to browse its actual stored layers in Stack, Exploded or Layer view. Use **Ctrl+K** for actions, including [index-only inspection](studio-native/docs/INDEX-CATALOG.md) when you do not have all shards, or [standalone SafeTensors interchange](studio-native/docs/EXPERT-INTERCHANGE.md) for a verified expert archive. There is no general cross-model translator or inferred model-quality score.

[Integration evidence, known limits and private package gates](studio-native/docs/INTEGRATION-CANDIDATE.md). CI downloads are short-lived private previews, not published release assets.

## Archived web application

The remainder describes the earlier web project. Run its commands from the extracted `WeightLab/` project inside [the original source archive](archives/WeightLab-v2.6-Basalt.zip), not the root of this repository.

### Start locally

Requires Node.js 22.12+. Install dependencies once, then:

~~~sh
npm ci --ignore-scripts
npm run dev
~~~

Open **http://127.0.0.1:3000**. In **Expert Lab** open a real checkpoint binding, weights, or an evaluation capture. **Studio** starts empty and opens local files. Optional Hub streaming requires both explicit enablement and a repository choice.

## Real expert evaluation

~~~sh
npm run -s evaluate:expert -- --recorded
npm run -s evaluate:expert -- /your/private/evaluation.json --json
~~~

The recorded benchmark uses pretrained **IBM Granite 3.1 1B MoE** and real **Salesforce WikiText-2 Raw test** articles. It compares the original, an exact identity copy, a Base donor from the same layer, and an exact-shape donor from Granite Instruct. [See the measured result and reproduce it locally](docs/guides/GRANITE_REAL_EVALUATION.md).

[Expert Evaluation](docs/guides/EXPERT_EVALUATION.md) separates scores from routing, occupancy, and activation drift. The product ships only an aggregate receipt: **no pretrained weights, corpus text, token IDs, logits, or raw traces**. The recorded result does not establish skill transfer or compatibility across architectures.

## Basalt experiment

[Open the notebook](notebooks/WeightLab-Basalt.ipynb) to inspect a captured MoE run. The [status ledger](docs/research/BASALT.md) and [runbook](docs/research/BASALT_RUNBOOK.md) separate hardware placement from model changes. The audit host could not run Blackwell inference. **No Basalt trace or quality result is bundled.** Existing Granite results are independent.

## Expert copy and code

Open a checkpoint with its binding, pack or import an expert archive, inspect the intended target slot, then stage a verified copy. Copies never overwrite the original, and the exact-copy path preserves the router. [File contracts](docs/guides/EXPERT_LAB.md) · [Rust/WASM](docs/guides/RUST_KERNEL.md) · [Repo map](docs/architecture/REPOSITORY.md).

~~~sh
npm run verify
~~~

Numerical edge cases are isolated under [tests/fixtures](tests/fixtures/README.md) and are never loaded by the product. [Contribution guide](CONTRIBUTING.md) · [License and third-party notices](LICENSE_STATUS.md).

The app binds to loopback, has no analytics, and does not upload local files. Optional Hub access needs **npm run dev -- --hf**. This private candidate has not been published.
