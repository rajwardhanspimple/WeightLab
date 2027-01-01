# Expert Zero

Expert Zero trains a new routed expert with the receiver's dimensions. It learns from the complete gate, up and down matrices of one selected donor. You choose which existing slot to replace. “Zero” is the name of the trainer and its output. It does not select slot 0.

## See the comparison first

[Open WeightLab](https://rajwardhanspimple.github.io/WeightLab/WeightLab.html) and choose **Translate expert → Expert Zero**. Start with **Energy-ranked DeepSeek**. Select **Qwen4 anchor** to see how much information a matching donor preserves before and after stabilization. The **Earlier channel mix** illustrates a drift regression that now vetoes export. Expand **Full-model trial** to inspect a separate dense decoder experiment. **DeepSeek**, **Kimi**, **Inkling**, **Qwen4** and **Blocked slot** retain the original five runs. Switch the metric to compare activation scale, directional similarity and high-error inputs. The hosted and offline pages display reports and generate a command. Training runs locally on your CPU. No AI account or remote inference service is required.

## Train your first expert

Use Python 3.11 or newer in a virtual environment. Download the [worker wheel](https://github.com/rajwardhanspimple/WeightLab/releases/download/v0.4.0/weightlab_translation-0.4.0-py3-none-any.whl), open a terminal in that folder and run

```sh
python -m pip install ./weightlab_translation-0.4.0-py3-none-any.whl
expert-zero
```

Accept the prompts for DeepSeek layer 6 expert 0 → Qwen4 layer 0 slot 174. The router stays frozen unless you opt in. Pick a new output directory for every run. From source you can install with `python -m pip install .`. If the script is outside your PATH, use `python -m weightlab_translation.expert_zero`.

**Local web app** — follow [development setup](../README.md#develop-locally), start `WEIGHTLAB_ENABLE_HF=1 bun run dev` and choose **Train Expert Zero**. Save the downloads within 15 minutes. **Native Studio** — set `WEIGHTLAB_PYTHON` to your installed Python executable and choose **Train Expert Zero** in Expert translation. Local browser and desktop presets use Qwen4 layer 0. Use the command line for custom files, different layers and offline runs.

### Reproduce the recorded runs

```sh
expert-zero --source deepseek --layer 6 --expert 0 --target qwen4 --target-layer 0 --slot 174 --check
expert-zero --source deepseek --layer 6 --expert 0 --slot 174 --tune-router --out deepseek
expert-zero --source kimi --layer 1 --expert 0 --slot 174 --tune-router --out kimi
expert-zero --source inkling --layer 6 --expert 0 --slot 174 --tune-router --compare-refit --out inkling
expert-zero --source qwen4 --layer 0 --expert 58 --slot 174 --tune-router --compare-refit --out qwen4
expert-zero --source deepseek --layer 6 --expert 0 --slot 0 --out slot0
```

The check inspects configurations, tensor headers, coordinates, format and sizes before requesting checkpoint payloads. Existing archives are read and verified. Training downloads the donor ranges (about 19 MiB for DeepSeek or 116 MiB for Kimi including shared adapters), one receiver slot, metadata and the [Qwen4 first-layer probe](SIMULATION.md). The probe reads additional prefix tensors. Allow several GiB of memory and free disk for local work. NumPy and BLAS versions can change rounding, especially near quantization boundaries. Exact source revisions, sample fingerprints and settings are in each report. Change `--steps` from 1 to 128 to adjust refinement time. The optional `--skill` only labels a later benchmark.

Open **comparison.json** with **Open comparison**. The five historical examples below predate energy ranking and use relative L2 error against the aligned donor response. Lower is closer. The donor compared with itself has zero error by definition.

| Donor | Original Qwen4 | Expert Zero | Stabilized blend | Routed holdout hits | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek V4.1 Flash L6 E0 | 1.3689 | 0.7576 | 1.2729 | 51 → 51 | Experimental |
| Kimi K3.1 Pro L1 E0 | 1.3971 | 0.7035 | 1.2748 | 51 → 52 | Experimental |
| Inkling-2-Small L6 E0 | 1.3649 | 0.7566 | 1.2638 | 51 → 52 | Experimental |
| Qwen4 L0 E58 | 1.3696 | 0.1627 | 1.2340 | 51 → 51 | Experimental |
| DeepSeek into slot 0 | 1.4347 | 0.7578 | — | 3 → 3 | Blocked |

The comparison evaluates all 2,048 held-out inputs. Router guards separately evaluate traffic and active responses. The stabilized blend retains more of the original receiver behavior at a cost in donor agreement. This test measures one layer under isolated single-token inputs. Reasoning, factual accuracy and whole-model quality remain unknown.

### Choose a strategy

Use `--compare-refit` for a fast baseline alongside the trained student. The conservative default stops at the first acceptable blend. **Compare weight blends and channel mixes** (`--search-blends`) tests two weight blends and three donor shares, then evaluates output refitting and fixed-width channel replacement. Install the worker from this source revision for these experiments. The earlier release wheel predates channel mixing. Inspect **Training trials** for the trade-off. Lower donor error can cost substantial drift from the receiver. Holdout guards can still reject the winner.

[Run the Actions benchmarks](WEIGHT-SPACE.md#repeat-the-evaluation) to test all four donors, a starved slot and a fresh holdout. These runs use the search option. The table above uses the conservative strategy. Expert Zero trains with gradients. The [weight-space experiment](WEIGHT-SPACE.md) separately tests a direct parameter change without training.

## Save, apply and restore

- **expert-zero.moex** is the isolated trained expert in the target layout, reusable as a donor. SafeTensors runs also write **expert-zero.safetensors**. Neither is a complete model. **source.moex** contains the original donor weights. Keep these files private and follow the publishers' licenses.
- **selection.json** records both identities. **comparison.json** includes fit errors, packing errors, selected blend trials, hashes, status and reasons. Qwen4 also writes **simulation.json** for the [simulator](SIMULATION.md).
- Only a passing run writes **candidate.moeimplant** for Qwen4 or **candidate.moepatch** for other receivers. This is the stabilized result. A blocked run has no applicable candidate. Choose a better-supported slot or collect more independent inputs. A successful command can still report `status=blocked`. Automation must check the status and artifact fields.
- Keep the original model intact. Apply the candidate to its exact original shard and save in a separate directory. Restore using the same candidate. The recorded slot 174 implants compete for the same slot. Test them separately.

```sh
python -m weightlab_translation apply deepseek/candidate.moeimplant model-00006-of-00011.safetensors changed.safetensors
python -m weightlab_translation rollback deepseek/candidate.moeimplant changed.safetensors restored.safetensors
expert-zero --source deepseek/source.moex --baseline deepseek/candidate.moeimplant --inputs deepseek/inputs --steps 48 --out retrained
```

The third command reruns entirely offline using files from a command-line run. A saved baseline uses the original bytes, ignoring the proposed changes. Archive coordinates are fixed. Supply `--source-dir` and `--target-dir` for local copies of the pinned repositories. Automatic probing still contacts Hugging Face unless you pass `--inputs`.

## Training without Qwen4

Select **OLMoE → Granite** or **Granite → OLMoE** in the recorded examples. To train a new student, install the current checkout with `python -m pip install .` and use the selectors in the local web app or run

```sh
expert-zero --source olmoe --layer 0 --expert 1 --target granite --target-layer 0 --slot 12 --compare-refit --search-blends --out granite-student
expert-zero --source granite --layer 0 --expert 1 --target olmoe --target-layer 0 --slot 0 --compare-refit --search-blends --out olmoe-student
```

The two pinned BF16 receivers support automatic first-layer sampling. Each vocabulary ID starts an independent one-token context. With one causal key, attention returns its value, including grouped head repetition on Granite. The worker applies the checkpoint’s embedding scale, normalization, value and output projections, residual scale and first router. It freezes the router and keeps only positions that select the requested slot. IDs 0–6143 supply training inputs and 6144–8191 supply the test inputs. Fewer than 64 training or 32 test hits stops the run. Granite slot 12 had the most training hits. Slot 0 had only 13 test hits.

The [Granite receiver](../src/data/expert-zero/granite.json) and [OLMoE receiver](../src/data/expert-zero/olmoe.json) reports measure agreement with a mapped donor on routed inputs. The widening method can reproduce this proxy closely because the coordinate map is known. Stabilization preserves receiver behavior at the cost of donor agreement. Neither report measures whole-model task accuracy. A passing run writes a reversible `candidate.moepatch`.

## Compatibility and training

| Donor and receiver | Calibration | Limits |
| --- | --- | --- |
| Pinned DeepSeek V4.1 Flash, Inkling-2-Small, Kimi K3.1 Pro or Qwen4 → Qwen4 35B-A3B | Automatic layer 0 or a [real router capture](SIMULATION.md) with `--inputs` | ModelOpt NVFP4 SafeTensors. Deeper target layers require captures. |
| BF16 SwiGLU → Granite or OLMoE presets | Automatic at layer 0 or paired traces | Frozen receiver router |
| Matching SafeTensors → compatible SafeTensors including DeepSeek, Kimi or Inkling | Paired forward traces | Use the receiver’s actual expert input, including the internal 3584-wide Kimi latent if applicable. |
| Local little-endian stacked GGUF → local stacked GGUF | Paired forward traces | Same codec on both sides, BF16, F16, F32, Q4_K or NVFP4. Install the gguf extra. |

For local files verify both architectures use the [supported equations and names](EXPERT-TRANSLATION.md). Shape alone cannot establish activation or router semantics. Unrecognized fused projections, extra dependencies, mixed codecs and cross-container conversion are unsupported. The receiver expert must be in one shard. Each dimension must be at most 8,192 and each projection at most 33,554,432 weights. Large runs may require more memory. Both wider and narrower receivers are supported within these limits.

For a public Hub donor or receiver, give a full Hugging Face commit. The reader verifies metadata and requests only the selected tensor ranges. It never executes repository code. For example, with a matching local receiver

```sh
expert-zero --source hf://allenai/OLMoE-1B-7B-0924@6d84c48581ece794365f2b8e9cfb043c68ade9c5 --layer 0 --expert 0 --target receiver.safetensors --target-layer 0 --slot 1 --prepare --out selected
expert-zero --source selected/source.moex --target receiver.safetensors --target-layer 0 --slot 1 --traces paired --out local
```

Between these commands use `selected/selection.json` as the report for [record_traces](EXPERT-TRANSLATION.md). Capture identical UTF-8 prefixes where both slots actually routed, at least 64 training and 32 independent holdout examples. Local receivers leave the router untouched. The engine validates IDs, shapes, hashes and the split. The operator is responsible for trace authenticity.

The teacher evaluates every donor channel at its full native intermediate width. Without paired inputs, normalized pooling or its transpose maps receiver coordinates into the donor and back. Kimi uses its shared projections, norm and isolated unit routing mass. The pinned Inkling profile reads fused alternating gate and up rows and per-expert scales from NVFP4 layers 0–39, slots 0–383. It applies the clipped activation in floating point and does not emulate activation quantization. This is a proxy. Paired mode learns the output alignment on training inputs. Training-only RMS scaling matches the receiver's response level. For a narrower student, rank donor neurons using training activation energy times the squared norm of the down column. Keep intact gate and up pairs, then regress those projections on receiver activations. The output target still includes every donor neuron. Equal or wider students normally use the geometry map. A second solve fits the down projection. Straight-through updates refine all three matrices through the receiver quantizer. The exported student is decoded again for measurement. Matching formats still requires numerical computation and re-encoding.

### Matching and widening experts

For matching Qwen4 dimensions without paired traces the input map is the identity. For unpaired widening between standard SwiGLU models, lift the donor matrices with normalized repetition and divide outgoing columns across duplicated channels. Start with the donor gate and up matrices. Repack them with the receiver scales. Scale the donor down matrix to the receiver response RMS, then fit only the residual left by the packed hidden features. Compare the decoded starting point and the gradient result on training rows. Pass the lower-error one to output refinement. Paired traces and different architectures retain the learned alignment.

In the [recorded run](../src/data/expert-zero/anchored.json), Qwen4 layer 0 expert 58 transferred to slot 174. The starting point had training error 0.0708 and the gradient update had 0.0780. On token IDs 8192–12287, relative L2 was 0.0645 for the refined student and 0.7886 for the stabilized result. The gap measures how much agreement the edit gave up to preserve receiver behavior. The 0.5490 drift estimate uses only 73 routed inputs.

Blends, gain and any router adjustment are chosen using training rows only. Holdout checks can veto the result. Both the trained and stabilized outputs must improve donor agreement over the baseline. [Replay guards and full-model evaluation](SIMULATION.md) cover the remaining checks. The per-input error statistic is the 95th percentile of row RMSE. Cosine uses the flattened output arrays.

Run `python -m unittest scripts.test_expert_zero scripts.test_simulation scripts.test_expert_translation` from source. Set `WEIGHTLAB_TEST_ZERO` to the parent of the deepseek, kimi and slot0 directories for identity checks against the recorded reference environment.

## How the fixed-width channel mix works

The student and receiver have the same physical width by this stage. The worker ranks each hidden channel by its measured SwiGLU activation energy times the squared norm of its output column. It gives equal weight to all training rows and the routed subset. It tests replacing the lowest-ranked eighth and quarter of the receiver with complete student gate/up pairs. Sparse Qwen4 slots with at least 64 training hits and traffic below 50% also try three eighths and one half. Wider candidates reserve extra drift and RMS margin before quantization. It retains the original slot dimensions and quantization format.

With the actual repacked hidden layer, the worker fits two down projections. One reconstructs the receiver and the other approximates the donor. It searches between them with bounds on output RMS and drift, repacks the candidate and checks it again. The candidate must beat the previous best on both routed and overall training error without increasing routed training drift. Among qualifying mixes, the smallest geometric mean of routed and overall training error wins. The channel search requires at least 128 training inputs, 32 routed training examples and eight hidden channels. Existing safety limits still apply. A held-out failure vetoes export without choosing another candidate.

**Read the comparison carefully.** Overall donor error covers all held-out inputs. Routed error and drift use only the subset that reached the slot. Lower donor error can coincide with higher held-out receiver drift. These are local output measurements against a mapped reference. They do not establish gains in generated answers.

The earlier DeepSeek layer 6 expert 0 → Qwen4 layer 0 slot 174 channel example trained on token IDs 0–4095, then compared both frozen candidates on IDs 8192–12287. It retained 384 receiver channels and used 128 student channels. Of the 4,096 held-out inputs, 75 reached the slot. Overall relative error fell from 1.0053 to 0.9611. Routed error fell from 1.4439 to 1.4041, while routed drift rose from 59.70% to 60.56%. The single-token probe does not include subsequent layers.

The new search reserves 0.042 relative drift below the incumbent or a ceiling of 0.61, whichever is lower. The pre-packing target RMS ratio is 0.73–0.74. These are experimental margins. Reject a channel mix if routed donor error or receiver drift increases on held-out rows, even when overall donor agreement improves. The new DeepSeek example uses the same windows. The standalone student changed from 0.7768 to 0.5966 relative L2, the stabilized output from 0.9611 to 0.9200 and drift from 60.56% to 56.12%. The selected router row can change between experiments. The within-run comparison always uses the same traffic.

## Training coverage and packing

Install the current checkout with `python -m pip install .` to reproduce these changes. The release wheel linked above predates them. At 32 steps, gradient batches now cover 4,096 distinct training rows. Smaller step counts spread up to 256 rows per update across the training partition. Select **Train on 6,144 inputs** or use `--expanded` for automatic Qwen4 layer 0. This adds tokens 6144–8191 to training. The test set stays at 4096–6143. Avoid reusing the added range for a separate evaluation. Imported captures keep their original split.

The NVFP4 encoder tests the initial E4M3 scale and its two finite neighbors for each 16-value block. It keeps the lowest decoded squared error and preserves global scales and the original packing layout. Training uses the center scale for gradient steps. Each NVFP4 projection reports both packing errors on identical final weights.

The [streamed evaluation](../scripts/streamed_evaluation.py) repeats each donor with the second window and checks that changing the holdout leaves the student identity and training decisions identical. The JSON files named `audit-*.json` contain these runs. The control and candidate are evaluated on identical inputs. A third Qwen4 run in `replication.json` uses token IDs 12288–16383 with the same training IDs and frozen decision. The files contain no weights.

## Full-model trial

Install the CPU version of PyTorch and `python -m pip install '.[facts]'`. Use a complete local single-file BF16 decoder with its tokenizer and a verified BF16 SafeTensors donor archive. To repeat the bundled trial, the streamed evaluation fetches pinned Qwen2.5-0.5B, OLMoE-1B-7B-0924 layer 0 expert 0 and TruthfulQA MC0. The equivalent local command is

```sh
python -m weightlab_translation.full_model --model Qwen2.5-0.5B --donor donor.moex --cases mc_task.json --offset 256 --out full-model.json
```

The trial trains two independent edits of 512 SwiGLU channels in dense layer 12. One uses the first 512 as a control. The other selects channels with the lowest sum of squared hidden activations times squared down-column norm on unpadded training tokens. Both choices and fits are frozen before measurement. Each edit replaces the gate and up rows and corresponding down columns temporarily. All tokens pass through these channels. BF16 weights are evaluated in FP32. The first 64 questions supply training activations. The next 64 measure single-token A/B decisions before and after the edit. Twelve of those questions also run without choices for up to 12 tokens of greedy generation. Only aggregate counts and digests leave the worker. A loop means the same token in the last six positions. A change in continuation alone has no quality interpretation.

The [paired report](../src/data/placement.json) includes mean and 95th-percentile total variation, half the sum of absolute differences in the full next-token probabilities for each A/B prompt. It counts top-token changes separately. The low-energy edit moved 1.09% of probability mass on average versus 1.75% for the first 512. Both edits got 31 of 64 correct versus 30 originally. Both raised Brier loss above 0.34754, so the probability warning remains. Only two of 12 low-energy continuations changed versus three for the control. These are results from one small sample.

The worker always restores the original slices and never saves a modified checkpoint. It flags fewer correct decisions, more confident errors, any worsening of Brier loss, empty outputs and increased loop counts. A clear result still needs independent replication. Load the report under **Full-model trial**. The trial does not run a Qwen4 MoE router, validate a Qwen4 implant or establish free-form factual accuracy.
