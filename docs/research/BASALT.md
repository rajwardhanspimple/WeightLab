# WeightLab × Basalt | inference and placement

**Result: REPLAY_ONLY. No Basalt generation, live trace, accuracy or speed claim.** The release CLI runs on the audit host. Its hardware checks fail before inference. No benchmark questions were opened. The earlier Granite/WikiText receipt is a separate experiment; it is not used here.

Start with the [notebook](../../notebooks/WeightLab-Basalt.ipynb) in an extracted WeightLab tree. See the [step-by-step runbook](BASALT_RUNBOOK.md) for capture commands, experiment controls and scoring. The [protocol](../../scripts/research/basalt/protocol.json) is the machine-readable specification. Replaying captures does not need CUDA, a model file, a network connection, or a Basalt checkout.

## What to measure

1. **Layer execution:** Count recorded input positions per layer and phase. A completed MoE route records passage through that block's router; it does not attribute a skill to the block. A dense feed-forward block has no routed selection. This adapter is specific to a 40-layer MoE and rejects a missing layer instead of guessing that it was dense.
2. **Selection:** Compare top-eight assignment frequency, gate mass and load balance. An expert with twice as many selections is not necessarily twice as valuable.
3. **Utility:** Compare outcomes on the same locked examples after a bounded intervention. Placement and rerouting can implement the same dispatch function. Matching results would be informative, not evidence that moving bytes added a new skill.

## Provenance and fit

- **Base:** WeightLab v2.6 source ZIP, SHA-256 `34cf44e5300b33acb37d6732221273976fe4c338de39ed525559d471b2bd773d`. All 225 listed source digests matched. The ZIP lacks Git history; `663ab31d1387aadb2eb74a2f7134a6043ecdf73b` is the supplied revision, not independently reconstructed. The restored local base is `ec89e2274c9d8eb0f395ea4a23b18caf04723ea2`. No application schema or existing test changed.
- **Engine:** [jesdga95/basalt v0.8.0](https://github.com/jesdga95/basalt/tree/bb70ebecd4fa0a0413aceaa42922f36b3fe810b7), `bb70ebecd4fa0a0413aceaa42922f36b3fe810b7`. The [patch](../../scripts/research/basalt/basalt-v0.8.0.patch) includes upstream context; see the accompanying [MIT notice](../../scripts/research/basalt/LICENSE.basalt). WeightLab's license status stays unchanged. The protocol pins the upstream source archive, Linux release binary, patch, expected modified source hashes, exact CMake arguments and two JSON presets.
- **Model:** [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/fde27ca96fb02865c677d689a453ae23e826ddfb) at `fde27ca96fb02865c677d689a453ae23e826ddfb`, `Qwen4-35B-A3B-NVFP4.basalt` (Apache-2.0), 34,384,266,513 bytes. Expected SHA-256 `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0` from upstream metadata, **not** a local full-file measurement. Only the 65,536-byte header and 1,257-byte expert layout were inspected. Their hashes and the layout's 40 rows matched. Full validation streams the file, checks all 20 section hashes, offsets, alignments and the whole digest, and rejects an unknown layout.
- **Data:** [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453), Allen Institute for AI, CC BY-SA 4.0, revision `210d026faf9955653af8916fad021475a3f00453`. Four pinned Parquet files; the protocol includes exact names, sizes, row counts and expected SHA-256. No records or weights are redistributed. Text is formatted with sequential letter choices and labels remapped by index.

This pack has a documented, contiguous NVFP4 expert layout: 40 layers × 256 routed experts × 1,769,488 bytes = 18,119,557,120 bytes (16.88 GiB), plus one shared branch per layer. The pack size is **not** VRAM usage. The preliminary screen leaves 6 GiB for fixed allocations, 96 MiB for int8 KV at 8,192 tokens (12 KiB/token allowance) and 1 or 6 GiB reserve. It requires at least 1 GiB for experts under each policy and about 20.88 GiB available host memory for a full mirror and margin. This is a planning envelope; the engine's single-card `--gpu-plan` and actual startup must also pass. A 64 MiB CUDA host-pin test is not proof that 16.88 GiB can be pinned.

On a 16 GiB card with **all** memory free, these estimates leave 8.91 and 3.91 GiB for experts. Less free VRAM may make the second policy infeasible. Neither configuration is verified on such a card. Use an SSD for `ple-io=direct`. This accesses n-gram rows; it does not demonstrate SSD expert residency. Budget at least 101 GiB for the original, two independent derivatives and a safety margin, **plus** room for source builds, downloads, logs and traces.

## Execution Status Ledger

`RAN_AND_VERIFIED` below describes only the operation in that row. Real CLI and host checks are not model runs. `IMPLEMENTED_ONLY` means that the analysis or live path exists but has no real Blackwell result. `BLOCKED` means evidence is absent; the last column identifies what would change that.

| Requirement | Status | Observation or next condition |
| --- | --- | --- |
| Restore v2.6, baseline and regression checks | RAN_AND_VERIFIED | Source digest verification and the existing 289 tests passed. 22 new Python contract tests passed separately. |
| Pin release, inspect source and pack layout | RAN_AND_VERIFIED | Actual source inspected, release archive/binary hashes matched, header and layout only verified. |
| Host and CLI preflight | RAN_AND_VERIFIED | Linux x86-64, glibc 2.41, GLIBCXX 3.4.33. 9.73 GiB physical RAM, 4.14 GiB available at the recorded probe, 8 MiB memlock, 2.87 GiB free disk there. `--list-flags` returned 150 flags; both `config check` runs passed. `doctor` exited 1. |
| Replay gate, notebook and missing evidence | RAN_AND_VERIFIED | Notebook format validated; all code cells ran in local IPython with and without the release binary. Static inventory chart only. Missing-capture diagnostic and strict-mode failure verified. Separate Jupyter kernel transport was denied local socket operations here. Hosted Colab not tested. |
| Native engine instrumentation | IMPLEMENTED_ONLY | Eight-file patch applies and reverses against the pin. C++ helper syntax checked; no CUDA compile, unpatched-vs-disabled equivalence or trace timing result. |
| Live runtime, full section checks and actual inference | BLOCKED | No visible NVIDIA GPU, driver, NVML, nvcc or cuBLAS 13. No VRAM or pinned-capacity measurement. Host memory and disk also fail. Run on a qualifying Linux Blackwell host with the exact pack. |
| Per-token traces, WeightLab summaries and charts | IMPLEMENTED_ONLY | Parser checks schema, hashes and full routing grid. No real captures available. Tiny parser literals are not captures and never feed the notebook. |
| Replay of real data and causal findings | BLOCKED | Supply a trusted trace folder, or run the study below. No synthetic substitute, external engine or score. |
| Matched controls, tracing overhead and hardware placement A | IMPLEMENTED_ONLY | Comparison and telemetry checks exist. Need matched native requests and measured residency changes. No TTFT, throughput, memory or PCIe gain measured. |
| Discovery, compatibility and placement B | IMPLEMENTED_ONLY | Pair shortlist, slot checks, two private derivatives, inverse-stream hash test and four arms written. No pair selected or bytes replaced during this audit. |
| Preregistration and holdout | RAN_AND_VERIFIED | Split indices computed from metadata, without reading questions or labels. A plan cannot overwrite an existing plan. No holdout attempted. |
| Locked scoring and uncertainty | IMPLEMENTED_ONLY | One-attempt marker, paired contrasts, bootstrap, flips, thresholds and costs implemented. Real identity, treatment and retention results remain blocked by the live gate. |

## Decision

Do not recommend a memory policy or expert swap yet. The next useful evidence is a [matched native control run](BASALT_RUNBOOK.md) with a verified pack. If the instrumentation changes tokens or reported scores, stop before the held-out test. If a validated trace already exists, replay it instead; no model download is needed.
