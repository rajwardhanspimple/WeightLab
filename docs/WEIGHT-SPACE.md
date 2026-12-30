# Testing a change to model weights

**Weight-space programming** means writing a program that reads a model's parameters and edits selected numbers according to a rule. For example, a channel that contributes more strongly on mistakes might be worth testing. Multiply its output weights by 0.9, replay exactly the same questions and keep the original if that fails to help. The rule can run again without an AI assistant.

## Try the inspector

1. [Open WeightLab](https://rajwardhanspimple.github.io/WeightLab/WeightLab.html) and select **Check factuality**. The recorded run used the complete Qwen2.5-0.5B base model. The small starter file only contains attention weights.
2. Inspect the layer ranking. Each entry is a lead from the calibration questions. Only the column in the paired trial was changed. **Locate in matching tensor** checks the exact tensor bytes before jumping to a representative weight.
3. **Current weights** finds large values and nonfinite numbers in the loaded data. Preview a single value, apply it to a working copy and use **Restore original** to undo. This manual edit has no measured effect on answers until you test it.

### What happened in the [first Actions run](https://github.com/rajwardhanspimple/WeightLab/actions/runs/52803306725)?

The strongest signal came from layer 20, column 1261 of the MLP down projection. Multiplying the column by 0.9 fixed zero answers and broke zero. **Keep the original.**

| Test on 128 held-out questions | Correct | Wrong with ≥80% confidence | Brier ↓ |
| --- | ---: | ---: | ---: |
| Original | 64 | 29 | 0.34911 |
| Edited column | 64 | 29 | 0.34916 |
| Original with temperature 8 | 64 | 0 | 0.25402 |

Temperature scaling softened the original probabilities. The same 64 answers were still wrong. Guessing 50/50 on every question scores 0.25 Brier here. This test provides no evidence of better factual knowledge. A large weight, an activation correlation and even a binary choice error cannot locate a general source of hallucinations.

## Repeat the evaluation

In [GitHub Actions](https://github.com/rajwardhanspimple/WeightLab/actions/workflows/streamed-evaluation.yml), select **Run workflow** on main. The two CPU jobs publish tables and JSON reports for 30 days. No model credentials are required. To run either job in a fresh Python 3.11+ environment from the repository root, choose a new output directory.

```sh
python -m pip install . numpy==2.3.5
OPENBLAS_NUM_THREADS=2 python -m scripts.streamed_evaluation experts expert-reports

python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
python -m pip install '.[facts]'
python -m scripts.streamed_evaluation factuality fact-reports
```

- **Experts** reads selected NVFP4 tensors and the Qwen4 layer 0 prefix. See [Expert Zero](EXPERT-ZERO.md) for interpretation. A low-traffic slot must be blocked. A second DeepSeek test changes only the held-out token IDs and checks that the student and training choices stay identical. Accepted candidates are read back. The workflow uploads only reports.
- **Factuality** downloads the entire [Qwen2.5 checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) in verified ranges and checks the [TruthfulQA source](https://github.com/sylinrl/TruthfulQA/blob/d71c110897f5d31c5d7f309e7bc316c152f6f031/data/mc_task.json). Allow several GiB of RAM. A passing job means the measurements and checks ran correctly. Rejection is a valid outcome.

For your own model use a local dense SiLU Qwen2, Llama or Mistral folder with tokenizer, config and one unquantized F32, F16 or BF16 model.safetensors. Use a reviewed JSON array of questions in TruthfulQA mc0 format. Each question needs two distinct answers with integer labels 0 and 1.

```sh
weightlab-facts --model ./checkpoint --cases ./mc_task.json --count 256 --out factuality.json
```

Open **Check factuality → Open report**. For a preselected hypothesis add, for example, `--layer 20 --column 1261 --gain 0.9`. Use new questions for independent confirmation after exploring multiple edits.

### How the decisions work

The worker sorts distinct normalized questions by SHA-256 and alternates the correct letter. It uses the first half for discovery and temperature selection. For each channel it multiplies the last prompt token's absolute activation by the length of the corresponding down-projection weight column. The difference in means between errors and correct answers is divided by the layer's RMS contribution. The highest contrast nominates one column. The worker rounds the edit to the stored precision, evaluates the second half before and after and restores the column in memory. It never writes a checkpoint.

The test compares only the next tokens “ A” and “ B”. The Brier score averages the squared difference between the probability of B and its 0/1 label. Reject if accuracy falls, confident errors increase or Brier improves by less than 0.001. Passing that threshold only warrants another trial. Check answer-position bias, new topics, paraphrases, unrelated skills and independently graded free responses before adopting an edit.

### Further reading

- [Exploring Weight-Space Programming](https://arxiv.org/abs/2611.09382) studies localized edits and uneven transfer across tasks. [WeightLoop](https://arxiv.org/abs/2611.07319) shows how measured feedback can drive repeatable updates.
- [Extinguishing the Sparks of Weight-Space Programming](https://arxiv.org/abs/2612.07194) shows how recognizable weight patterns can mislead an editor. [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) illustrates causal intervention experiments.
- [TruthfulQA](https://arxiv.org/abs/2109.07958) motivates testing misconceptions. The binary subset here is a custom probe. [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) explains temperature scaling.
