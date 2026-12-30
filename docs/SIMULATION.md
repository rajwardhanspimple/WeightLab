# Simulate a Qwen4 expert implant

Use **Translate expert → Simulate routing & review scores**. Open a worker-generated simulation or benchmark JSON in the hosted or offline browser. Local generation uses the [Python worker](EXPERT-TRANSLATION.md#start-here). The local web server requires explicit Hub opt-in. In Native Studio press **Ctrl+K → Translate one routed expert → Simulate layer 0**.

**An expert has no automatic handshake with the router.** A replacement inherits the traffic of its slot. A useful first check is whether the slot receives inputs at all. This experiment replays the selected layer and can train a student, propose one changed gate row, or keep routing frozen. Full generation, downstream propagation and factual verification require external runs.

## Reproduce the experiments

Use Python 3.11+ with NumPy and the installed worker from the release or `python -m pip install .`. Choose new output directories. These commands target the same slot in the same Qwen4 revision.

```sh
python -m weightlab_translation translate --source deepseek --layer 6 --expert 0 --target-layer 0 --slot 174 --out ds
python -m weightlab_translation translate --source kimi --layer 1 --expert 0 --target-layer 0 --slot 174 --skill three-d --out kimi
python -m weightlab_translation probe ds/candidate.moepatch --out inputs
python -m weightlab_translation simulate ds/candidate.moepatch --inputs inputs --out frozen
python -m weightlab_translation simulate ds/candidate.moepatch --inputs inputs --student ds/source.moex --tune-router --out ds-run
python -m weightlab_translation simulate kimi/candidate.moepatch --inputs inputs --student kimi/source.moex --tune-router --out kimi-run
```

Use `--stream` instead of `--inputs inputs` for a one-off replay. The worker reads about 110 MiB of pinned Qwen4 prefix weights. It uses BF16 tensors in FP32, repeats the input over four residual streams, computes layer-zero mixing, the first causal convolution tap, the empty-state gated delta rule and the MLP input. It computes top-eight softmax routing across 256 rows and decodes the selected NVFP4 matrices. It does not simulate activation quantization, the other experts' outputs, the full residual stream after this slot, or the rest of the model. Device rounding and ties may differ. See the [reference architecture](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py).

Each vocabulary ID from 0 through 6143 is an independent one-token input. The first 4096 are for training. The remaining 2048 are held out. This stress test does not represent natural prompt frequencies. To check another layer or actual tasks, call `weightlab_translation.probe.capture(path, patch(file)[0], inputs, gate, ids, split, kind="forward", focus=flags)` with `patch` from `weightlab_translation.artifacts`. Supply real pre-router hidden states of shape [N,2048], original router BF16 bytes [256,2048], unique prompt IDs, split index, and optionally task/control booleans. Include non-selected positions. Both partitions need 128+ samples and, if labeled, 32+ of each class. Maximum 8192 rows. Use a consistent ID per independent prompt across captures and benchmarks. Keep private captures local.

## How decisions are made

1. **Replay.** Recompute routing. Inspect the number of selected inputs, new selections, lost traffic, total variation of mixture probabilities and largest changes to this slot's weighted contribution. Suggested slots are nearest average training traffic. Specialization cannot be inferred from traffic.
2. **Train.** With `--student source.moex`, verify the donor identity. Project the full-width expert onto Qwen4 coordinates, approximate the Kimi shared maps when needed, rank channels by training responses, fit fresh gate, up and down matrices by regularized regression, then refine through 16 quantization-aware updates. This teacher is a projected approximation. The isolated student file is a research export without a router.
3. **Adjust routing.** By default keep every router byte. With `--tune-router`, fit one BF16 row toward the top-eight boundary on training task examples or, without labels, the highest quarter of candidate response norms. The latter is a proxy with no task interpretation. Cap the proposed update at 8% of original row RMS before rounding. Back off through four step sizes. If none improves training selectivity within limits, keep the original row. A labeled update must also improve held-out task selection more than controls.
4. **Stabilize.** Try decreasing blends from 100% down to 12.5%. Recalibrate packed output gain on routed training inputs. For smaller student blends, fit a residual toward 70% baseline and 30% projected teacher and correct the resulting scale. Freeze the first passing proposal before evaluating held-out rows. The holdout can veto export.
5. **Block.** Require at least eight selections on each partition, retention of at least 80% of existing selections where present, at most five percentage points of changed selections, three points of traffic growth, one point of control growth and mean route total variation at most 0.02. Require routed output RMS ratio 0.70–1.35, peak ratio at most 3 and relative L2 drift at most 0.65. Nonfinite computations stop the worker. These are experimental guardrails, not guarantees.

The worker writes `simulation.json`. Passing runs also write `candidate.moeimplant` and, if trained, `student.safetensors`. Apply only the joint artifact to the original shard. It binds all 12 slot tensors and the complete router matrix, permits only the chosen row to differ, re-derives file offsets, preserves global scales and verifies a separate output before publication. Requires the gate and slot in the same shard. Hashes detect changes but do not authenticate the supplier. Keep originals and never stack the two candidates.

```sh
python -m weightlab_translation apply ds-run/candidate.moeimplant model-00006-of-00011.safetensors changed.safetensors
python -m weightlab_translation rollback ds-run/candidate.moeimplant changed.safetensors restored.safetensors
```

## Two separate scores

**Replay stability** gives equal weight to four preservation measures. Each starts at one and subtracts respectively the fraction of changed slot selections, mean route total variation, absolute output RMS ratio error from one, or relative output drift. Floor components at zero and multiply the mean by 100. An unchanged model can score 100. A blocking condition takes precedence. No score is assigned with too few routed examples or no stable blend.

**Whole-model benchmark** requires independent, externally reviewed paired generations. Run `python -m weightlab_translation benchmark ds-run/candidate.moeimplant results.json --out benchmark.json`. The worker neither fabricates missing results nor executes model-generated code. Supply:

- `schema` equal to `weightlab.model-trials/1`, the precise simulation's `originalId`, `implantId`, `skill`, and true flags `realForwardPass`, `matchedSettings`, `heldOut`, `factChecked`.
- `cases` containing 100–4096 unique pairs per task. Each has a unique `id`, `task`, and objects `before` and `after`. Both objects need boolean `passed`, `hallucinated`, `failed`. Failed or hallucinatory answers cannot pass. Use the same reference, prompts, sampling settings and runtime for each pair. Reusing an ID from the simulation or another trial is rejected.
- Include `general` plus `solve` and `retry` for reasoning, or `scene` for 3D code. Preregister task tests. Review factual claims against sources. Mark unsupported claims as hallucinated, crashes/timeouts/nonfinite generation as failed. Use an isolated sandbox for generated code. Check actual scene requirements separately from factuality.

Each task earns 60 points times pass rate, 25 times the fraction completing without hallucinations and 15 times completion rate. Average tasks equally. A score covers only that suite. Review per-task deltas, strongest and weakest areas, paired sign tests, regression alerts and failing case IDs. The worker cannot verify reviewer judgments or how the models ran. No automatic deployment follows a score.

## v0.2.0 validation

On the pinned [DeepSeek, Kimi and Qwen4 profiles](EXPERT-TRANSLATION.md#what-gets-downloaded), the original slot 0 had only three held-out selections and was blocked. Slot 174 was chosen from training traffic. The final 2048 test IDs were separate from development. Small numerical differences can occur across BLAS libraries.

| Slot 174 experiment | Hits before → after | Lost | RMS ratio | Replay stability / 100 |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek refit, frozen router | 51 → 51 | 0 | 0.868 | 87.22 |
| DeepSeek student, tuned row | 51 → 53 | 0 | 0.964 | 90.95 |
| Kimi student, tuned row | 51 → 52 | 0 | 0.967 | 91.12 |

These runs change more than one variable. They do not isolate the benefit of router tuning. Stabilization reduces teacher fidelity. The projected-teacher relative error was 0.585 for the DeepSeek student and 1.275 after stabilization, compared with 1.369 for the original. Kimi measured 0.511, 1.250 and 1.366 respectively. No independent whole-model results were available.

Run `python -m unittest -v scripts.test_expert_translation scripts.test_simulation` with optional `WEIGHTLAB_TEST_IMPLANT` and `WEIGHTLAB_TEST_PATCH` pointing to real artifacts. The integration tests repack authentic slot and router bytes for a bounded rollback test. This does not verify a complete checkpoint load.
