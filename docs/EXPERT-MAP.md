# Find experts by observing routing

Open **Translate expert → Expert map**. Choose an experiment and a label. A slot with a high selection rate for that label and a low rate elsewhere is worth investigating. **Use expert as donor** sets the pinned Qwen4 layer and expert number. It leaves the receiver and its weights alone. An OLMoE BF16 archive is useful for analysis. It cannot be dropped into an NVFP4 slot.

## What the measurements say

These layer-zero experiments predict an input label from the pattern of selected experts. Each score is the mean of the per-label accuracies on held-out inputs.

| Input | Train | Held out | Neural | Nearest class mean | Shuffled training labels |
|---|---:|---:|---:|---:|---:|
| [OLMoE question subjects](../src/data/expert-maps/olmoe.json) | 400 | 240 | 90.0% | 85.0% | 20.8% |
| [Qwen4 token forms](../src/data/expert-maps/qwen4.json) | 3,907 | 4,023 | 90.4% | 76.5% | 24.4% |

- OLMoE routes the question text only, up to the first expert dispatch. The probe identified 216 of 240 subject labels. It never saw choices, answers or subject headings in the text. The five subjects come from a deduplicated, hash-ordered slice of the MMLU test split. This is a separate routing experiment. Do not use these questions to certify subsequent task performance.
- Qwen4 routes single tokens independently. The probe uses ASCII tokens among IDs 0–4095 for training and 4096–8191 for evaluation. It distinguishes initial capitals, space-prefixed lowercase words, other lowercase words and a mixed group. The offline regression fixture uses the first 32 capitalized and space-prefixed lowercase tokens per group from IDs 0–4095 and 6144–8191.
- Subject associations can reflect prompt length, style and vocabulary. A slot that activates on medicine questions may have no effect on medical accuracy. To test a proposed skill, compare answers with and without that expert on a fresh, matched evaluation set.

## Reproduce and extract

Use Python 3.11 or 3.12 in a fresh environment from the repository root. The base install suffices for Qwen4 and local traces. Install the atlas extra for OLMoE. Use new output paths.

```sh
python -m pip install .
python -m weightlab_translation identify --stream qwen4 --out qwen4.json --archives qwen4-experts
python -m pip install '.[atlas]'
python -m weightlab_translation identify --stream olmoe --out olmoe.json --archives olmoe-experts
```

The worker reads pinned public files and byte ranges. It stops at the router. With optional `--archives` it also fetches the first supported slot per label, deduplicates slots, writes complete native `.moex` archives and reopens each to verify its identity. See the [streamed evaluation workflow](../.github/workflows/streamed-evaluation.yml) for CPU package pins. Actions runs expert translation, subject identification and factuality checks in parallel. Only JSON reports leave temporary storage.

## Bring your own routing data

```sh
python -m weightlab_translation identify --cases dispatch.json --out map.json
python -m weightlab_translation identify --inputs capture --patch candidate.moepatch --label Physics --out focus.json
```

- For another MoE, export a JSON object with `schema` equal to `weightlab.routing-cases/1`, `realForwardPass` true, `model`, `revision`, zero-based `layer`, expert count `width` (2–1024), `top` (less than width), training count `split` and a `cases` array in training-first order. Each case needs a unique string `id`, string `label`, and `routes`, one list of distinct zero-based top-k slot IDs per real token. Omit padding. Use one independent prompt per case, up to 4096 tokens, 8192 cases and 32 MiB total. Use 2–16 labels with at least 32 prompts per label in **each** partition. Keep duplicates and related prompts together. The worker can check IDs and structure but cannot authenticate user-supplied observations.
- For a [Qwen4 capture](SIMULATION.md), provide the matching patch and one focus flag per real prompt. The simulation and [Expert Zero](EXPERT-ZERO.md) reports automatically include a focus/control map when both groups have enough examples. Import these reports or a standalone map in the browser.

## How it works

1. Each input contributes one vector of per-expert selection fractions. Training data determines scaling and the three largest positive differences per label with at least eight observations.
2. A [32-unit neural classifier](../weightlab_translation/neural.py) subtracts the population mean before tanh activation, a simple form of lateral inhibition. It learns a class-balanced softmax readout on CPU. A nearest-mean baseline and a shuffled-label network use the same split.
3. The [identification engine](../weightlab_translation/identification.py) requires accuracy above chance and shuffled labels. Each supported slot must retain a positive difference on held-out inputs, appear in at least eight of them for that label, and pass a one-sided whole-input permutation test with 999 shuffles and Bonferroni correction across the shortlist at 0.05.
4. Replacing that slot’s signal with its training mean must reduce the classifier’s mean probability for the correct label. This tests the classifier. It does not disable the expert inside the language model. The diagnostic runs after stabilization decisions and never overrides a blocked implant.
