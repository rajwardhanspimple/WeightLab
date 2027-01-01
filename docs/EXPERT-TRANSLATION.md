# Translate one expert

Create a reversible candidate for **one existing routed slot**. The router, attention, shared experts, vocabulary and checkpoint structure stay unchanged. A smaller expert can fit physically and still make answers worse. Keep a clean copy. This feature is experimental.

## Start here

In [WeightLab](https://rajwardhanspimple.github.io/WeightLab/WeightLab.html), choose **Translate expert**. Choose a donor, a receiver and the layer and expert number on each side. Coordinates start at zero. The hosted and offline apps show the exact local command and can open translation patches for review. They never upload your checkpoint.

To generate patches, install the worker from the WeightLab repository with Python 3.11 or newer. Use a virtual environment. On Windows use `.venv\Scripts\activate` in place of the shell activation below.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m weightlab_translation translate --source deepseek --layer 6 --expert 0 --target-layer 0 --slot 0 --out deepseek-run
```

### Switch models

Both selectors offer the same six models. Choose **Other checkpoint** to enter a local path or a public `hf://owner/repo@40-character-commit` identifier. Local paths are used only in the displayed command. The local server accepts presets and pinned public IDs. The two sides need the same container and encoding. Choose a new output folder for each run.

```sh
python -m weightlab_translation translate --source olmoe --layer 0 --expert 1 --target granite --target-layer 0 --slot 12 --out into-granite
python -m weightlab_translation translate --source granite --layer 0 --expert 1 --target olmoe --target-layer 0 --slot 0 --out into-olmoe
python -m weightlab_translation translate --source qwen4 --layer 0 --expert 58 --target deepseek --target-layer 6 --slot 0 --out into-deepseek
```

For a second independent candidate, use a new directory. These choices exercise real weights. Neither expert has a verified specialty.

```sh
python -m weightlab_translation translate --source kimi --layer 1 --expert 0 --target-layer 0 --slot 0 --method learn --skill three-d --out kimi-run
```

- **Local browser** — install the [web dependencies](../README.md#develop-locally), then run `WEIGHTLAB_ENABLE_HF=1 bun run dev` in the active environment. Open the printed loopback URL. **Translate expert** now has a run button. Save the downloads within 15 minutes. Only one job runs at a time.
- **Native Studio built from this branch** — set `WEIGHTLAB_PYTHON` to the absolute path of the installed environment's Python executable before starting Studio. Press **Ctrl+K → Translate one routed expert**. **Stream and translate** starts the Python worker with Hub access and writes a new folder. **Apply patch** and **Restore original** only read local files. The Python worker is optional and installed separately.
- **Command line** — replace `translate` with `inspect` and omit `--out` to check compatibility from metadata. To save only the original donor, run `python -m weightlab_translation extract --source deepseek --layer 6 --expert 0 --out donor`. Reuse it with `--source donor/source.moex` in place of the source, layer and expert arguments.

## What gets downloaded

| Pinned SafeTensors profile | Expert hidden × intermediate | Routed layers | Slots |
| --- | --- | --- | --- |
| [Granite 3.1 1B A400M Instruct, BF16](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct/tree/0da7a48b0276d500ce5922fd2b33944091fc6c09) | 1024 × 512 | 0–23 | 0–31 |
| [OLMoE 1B-7B, BF16](https://huggingface.co/allenai/OLMoE-1B-7B-0924/tree/6d84c48581ece794365f2b8e9cfb043c68ade9c5) | 2048 × 1024 | 0–15 | 0–63 |
| [Inkling 2 Small, NVFP4](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c) | 4608 × 2304 | 0–39 | 0–383 |
| [DeepSeek V4.1 Flash](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4/tree/c48dca0146b56d64c8116dbb6fcace8b7cc835f8) | 5120 × 2304 | 0–39 | 0–383 |
| [Kimi K3.1 Pro](https://huggingface.co/nvidia/Kimi-K3.1-Pro-NVFP4/tree/3af0462972c9cc07e5ba6e0867b44f961ce95e9b) | 3584 × 3072 latent | 1–92 | 0–895 |
| [Qwen4 35B-A3B](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53) | 2048 × 512 | 0–39 | 0–255 |

The worker records config and index hashes where available, reads shard headers and requires exact HTTP 206 ranges for selected tensors. Metadata, especially the Kimi index, can be large. The donor contributes about 19 MiB for DeepSeek or 116 MiB for Kimi including shared maps and normalization. Qwen4 contributes about 1.7 MiB. For local snapshots of the four NVFP4 presets, supply `--source-dir` and `--target-dir` containing the config, index and required shards. No checkpoint code or inference engine is loaded. Review the upstream model licenses before redistribution.

## Review, apply and undo

- `source.moex` is a byte-preserving donor archive with physical layout and SHA-256 hashes. MOEX v7 is a worker-specific profile. Older archive readers cannot open it.
- `candidate.moepatch` contains the original slot, replacement slot, layout and measurement report. Keep it for rollback. Apply each candidate to its own **fresh baseline**.
- `report.json` records source, baseline and candidate IDs, weight count ratio, before/after histograms and relative L2 packing error. That error compares the refitted floating-point matrices to their encoded values. It says nothing about task accuracy.

Open a translation patch in WeightLab to inspect the histograms. For Expert Zero, open `comparison.json` instead. Apply non-Qwen patches with the worker. For a supported Qwen4 destination in the browser, choose **Select original shard** and the named file, or **Restore from patched shard** to reverse it. Browser downloads have a prefix. For large files prefer the worker with enough free space for a full shard on a filesystem supporting hard links.

```sh
python -m weightlab_translation apply deepseek-run/candidate.moepatch model-00006-of-00011.safetensors candidate.safetensors
python -m weightlab_translation rollback deepseek-run/candidate.moepatch candidate.safetensors restored.safetensors
```

The worker re-derives offsets from the actual file and checks header, shape, byte length and every affected tensor before writing. It reads the new copy back before publishing it and refuses existing output paths. Only the selected slot and header are bound to the patch. Hashes detect changes, and do not authenticate a publisher or certify untouched tensors. Use trusted files. Place the verified copy under the original shard name in a **separate checkpoint directory** alongside the matching config, index and unchanged shards. Check loadability and task behavior with your runtime before deployment.

## Format and fitting rules

Container **and** encoding must match. Shrinking changes weights. The worker decodes the selected matrices for calculation and packs them back into the receiver's encoding. Only the original archive and rollback preserve source bytes exactly.

- ModelOpt NVFP4 requires all 12 tensors. The worker preserves Qwen4 input and global scales and refits packed E2M1 weights and E4M3 block scales in groups of 16. Kimi also requires two shared BF16 projections and the routed normalization vector.
- Local SafeTensors files, directories with an index and single-file or indexed Hub repositories support bias-free SwiGLU experts. Recognized split names include `mlp.experts.E.{gate,up,down}_proj.weight` and Mixtral-style `block_sparse_moe.experts.E.{w1,w3,w2}.weight`. Standard stacked layouts must put the slot first. Fused `gate_up_proj` and Granite `input_linear.weight` must store the gate rows followed by up rows. Granite uses `output_linear.weight` for down. Floating-point formats include BF16, F16 and F32. Standard split NVFP4 requires all scale tensors.
- Granite’s MoE 3D view recognizes `block_sparse_moe.router.layer.weight` and keeps the fused input together as **Gate + Up**. The local read-only inspector shows the two physical ranges separately. The [header fixture](../tests/fixtures/granite-3.1.header) contains the first 26,392 bytes of the pinned IBM checkpoint and no tensor payload.
- The Inkling preset restores alternating gate and up rows with receiver scales. Kimi keeps its shared maps and normalization unchanged. The candidate operates in the receiver’s internal coordinates. A frozen slot probe cannot establish equivalence after the surrounding mixture and normalization.
- A v7 `.moex` can supply either side. For an archived donor omit `--layer` and `--expert`. For an archived target supply its original coordinates. Apply to the original checkpoint shard.
- For local GGUF install `python -m pip install '.[gguf]'`. Both paths must be little-endian GGUF with three stacked `blk.L.ffn_{gate,up,down}_exps.weight` matrices and the same supported type throughout (BF16, F16, F32, Q4_K or GGML NVFP4). Use the worker to apply those patches. Generic layouts require you to verify the activation and model semantics separately.
- No cross-format conversion, partial slot, split destination across shards or extra expert registration. Packed GGUF and ModelOpt NVFP4 are different layouts.

Wider receivers use the transpose of normalized pooling on the hidden axis. The worker duplicates whole neurons and divides each outgoing column among its copies before matching scales. For reductions, **automatic refit** pools the hidden axis and selects coupled gate/up rows and down columns by joint weight energy. **Whole-expert learning** estimates a shared weighted principal subspace using all three projections. Both start by matching target RMS. These are weight-only approximations without paired traces. Hidden coordinates need not correspond between models. Nonlinear gating and Kimi's mixture normalization cannot in general be preserved by a fixed projection.

## Optional evidence from real runs

No traces, routing statistics or benchmark results are bundled. Import these from your own trusted runs. The worker checks structure and identities but cannot establish how observations were collected.

1. **Find candidates.** Run `python -m weightlab_translation discover routing.json`. Provide `schema` equal to `weightlab.routing/1`, `realForwardPass` true, `revision`, `skill` and `slots`. Each row needs integer `layer, slot, hits, tokens, controlHits, controlTokens`. Use at least 100 tokens per cohort. Ranking uses the excess selection rate over controls and omits slots with fewer than 10 hits.
2. **Calibrate.** Capture aligned layer inputs from both models at identical UTF-8 prefixes where both slots were routed. Use independent prompts, one per row. Call `weightlab_translation.evidence.record_traces(folder, report, sample_ids, split, donor=donor, receiver=receiver)` with the parsed weight-only report and float32 matrices in sample order. Provide at least 64 training rows followed by 32 disjoint holdout rows, at most 8192 total. DeepSeek inputs have 5120 columns and Qwen4 inputs 2048. Kimi needs 7168 pre-adapter columns plus `other` (remaining weighted routed mixture, 3584 columns) and `mass` (selected weight, one column). Run the same translation with `--traces folder` and a new output folder. Ridge maps use training rows only. The learning method adds quantization-aware student fitting. Read held-out mapped output error against the original slot.
3. **Measure task gain.** Run `python -m weightlab_translation evaluate candidate.moepatch results.json`. Provide `schema` equal to `weightlab.paired-results/1`, true flags `realForwardPass, matchedSettings, heldOut`, the exact report's `baselineId, candidateId, skill` and a `cases` array. Each independent paired case needs a unique `id`, `task` and boolean `before, after`. Use 100–4096 trials per task under identical conditions. For `reasoning` measure both `solve` and `retry` (correction from a shared failed attempt). For `three-d` score `scene` with sandboxed execution and predefined Blender or Three.js scene checks. Include a separate `general` regression set in either case.

A recommendation requires lower held-out expert error, at least two percentage points of improvement on every selected task, one-sided exact paired sign tests below 0.05 divided by the number of skill tasks, and at most one point of general regression. Independent evaluation is still necessary.

## Tests

Run `python -m unittest -v scripts.test_expert_translation` and `bun run test`. Set `WEIGHTLAB_TEST_PATCH` to an actual worker-generated Qwen4 patch to exercise the integration tests. Python repacks just its real slot bytes into a small temporary shard for apply/rollback. Set `WEIGHTLAB_TEST_SHARD` as well for the browser code to check a matching shard. No checkpoints are fetched by these tests.
