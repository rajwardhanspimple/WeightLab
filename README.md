# WeightLab

**Inspect model weights down to a single bit.** Open a SafeTensors or GGUF checkpoint locally, explore its tensors in 3D, and trace a value back to the bytes that store it. The browser workbench supports individual edits and verified exports. Native Studio runs offline on Windows and Linux.

[**Download the offline browser app**](https://github.com/rajwardhanspimple/WeightLab/releases/download/v0.1.0-preview.3/WeightLab.html) · [**Studio Preview 3**](https://github.com/rajwardhanspimple/WeightLab/releases/tag/v0.1.0-preview.3) · [**Try the offline demo**](#try-it-without-installing-anything) · [**First read-only inspection**](docs/FIRST-INSPECTION.md)

**Preview 3 downloads:** [Windows x64 portable ZIP](https://github.com/rajwardhanspimple/WeightLab/releases/download/v0.1.0-preview.3/WeightLabStudio-0.1.0-preview.3-Windows-x64.zip) · [Ubuntu 24.04 amd64 DEB](https://github.com/rajwardhanspimple/WeightLab/releases/download/v0.1.0-preview.3/weightlab-studio_0.1.0-preview.3_ubuntu24.04_amd64.deb) · [Ubuntu 24.04 arm64 DEB](https://github.com/rajwardhanspimple/WeightLab/releases/download/v0.1.0-preview.3/weightlab-studio_0.1.0-preview.3_ubuntu24.04_arm64.deb) · [SHA-256 checksums](https://github.com/rajwardhanspimple/WeightLab/releases/download/v0.1.0-preview.3/SHA256SUMS.txt). See the [installation guide](studio-native/docs/INSTALLING.md) for verification, platform limits, and the older Preview 1 MSI.

### New to model weights?

Save **WeightLab.html** from the link above and open it in a desktop browser. The [browser workbench](#2-run-the-integrated-browser-workbench) starts in **Explore** with a small sample. Select any square to see its value, try **Edit value**, then **Undo**. [First steps and offline HTML build](docs/BROWSER-WORKBENCH.md#first-steps-in-explore).

### Explore and edit the binary stack

![WeightLab browser workbench showing five exploded layer plates with attention, normalization and feedforward lanes](docs/binary-stack.webp)

1. In the [browser workbench](#2-run-the-integrated-browser-workbench), choose **Open model**, then **Advanced studio**. Drag the stack to rotate it. **Layers** shows one plate per stored group, with a short binary sample from the first tensor in each role. Page through larger models five plates at a time.
2. Pick a plate to inspect its tensors. Pick a tensor to isolate eight bytes at a time. Hover over a digit to preview the byte change. Click to flip, or use the arrow keys and Space. Amber digits differ from the original. **Stack** or **Esc** returns to the model.
3. For supported MoE layouts, choose **Experts**, a layer and a zero-based slot. Inspect individual projections or router rows. Offsets are relative to the physical tensor, even for a slice. Use **MoE 3D** for the wider expert map, **Neurons** for weight connections and **DAG** for architecture. Stored names and shapes alone cannot establish runtime routing.
4. Use **Undo**, **Redo** and **Export & Verify** to check your work. Editing requires loaded, writable bytes. Partial loads expose only the loaded window. Conflicting or strided expert layouts cannot be edited through the expert view. Raw bit flips can invalidate weights. Keep the original and test any saved copy separately.

<details>
<summary>See a sign bit changed on a packed expert projection</summary>

![A SafeTensors fixture with the high bit of byte 195 highlighted and the F32 value changed to minus one](docs/binary-edit.webp)

</details>

In **Native Studio**, select a layer or tensor in a single SafeTensors checkpoint and press **Binary** (Alt+6). Pick a tensor, jump to a byte and click the raised digits. **Save copy** writes one edited eight-byte page into a new checkpoint, verifies the copy and leaves the original open. The final page can be shorter. Native edits support F32, F16 and BF16, reject new infinities and NaNs, and preserve restrictions on pinned shards and expert archives. Reset or save before changing pages. Original bindings do not carry over to the changed file.

### Try it without installing anything

[**Download the weight microscope**](docs/weight-microscope.html?raw=true) and open the HTML file in a browser. If GitHub shows the source, use **Download raw file**. The demo runs offline with a tiny synthetic matrix. No model download, account or GPU required.

[![WeightLab microscope showing a 14 by 20 heatmap and the FP16 sign bit changing 0.375 to −0.375](docs/weight-microscope.png)](docs/weight-microscope.html?raw=true)

1. Flip the first bit of the selected FP16 weight. At row 6, column 8, `0.375` becomes `-0.375`. The stored bytes change from `00 36` to `00 B6`.
2. Enter `0.1` and press **Apply** to compare FP16, BF16 and FP32 rounding. Each precision keeps separate edits.
3. Choose **Save .safetensors**. To inspect your matrix in the [full browser workbench](#2-run-the-integrated-browser-workbench), choose **Open model** and select the saved file. Open **Advanced studio**. Pick `demo.weight` in the binary stack.

The demo illustrates stored values. It does not run inference or read your files. For your own checkpoints, choose a workbench below.

**Project status:** Public repository · [Apache-2.0 for original project-owned source](LICENSE) · [License scope and third-party boundaries](LICENSING.md) · [Contributors](CONTRIBUTING.md). [Public preview downloads](https://github.com/rajwardhanspimple/WeightLab/releases/tag/v0.1.0-preview.3) are separate from time-limited CI artifacts. Arbitrary cross-model transfer and useful router acceptance are not established.

The project integrates the historical WeightSmith workbench and newer W8SMITH2- implementation with the native Studio. Each entry point has its own supported formats and verification scope.

| Start here | Choose this when… |
|---|---|
| **Native Studio** · [Windows/Linux installation](studio-native/docs/INSTALLING.md) · [Full native guide](studio-native/README.md) | You want a standalone offline desktop atlas, verified original storage, explicit expert operations and scientific diagnostics. |
| **Browser workbench** · [Browser capabilities and local server](docs/BROWSER-WORKBENCH.md) | You want individual weight edits, interactive 3D tensor/bit/neuron views, format codecs, gradient/ablation/diff workspaces and WeightSmith's newer analytical tools. |
| **Safe hand-off** · [Shared file contract and exact cross-entry test](docs/BROWSER-WORKBENCH.md#native-file-handoff) | You want to export a supported local SafeTensors file from one entry point and inspect it in the other without changing the original. |
| **Evidence and source integration** · [File mapping and collision decisions](docs/FULL-INTEGRATION.md) · [Native acceptance matrix](studio-native/docs/NATIVE-ACCEPTANCE-MATRIX.md) | You want to review exactly what was preserved, what changed intentionally, and what has actually been tested. |

**Maintainer navigation:** [Repository and documentation index](docs/README.md) · [Contributors and contribution guidelines](CONTRIBUTING.md) · [Historical browser notes](docs/history/weightsmith-browser/README.md).

## 1. Run the native desktop application (Windows and Linux)

For a prebuilt copy, start with [Studio Preview 3](https://github.com/rajwardhanspimple/WeightLab/releases/tag/v0.1.0-preview.3) and the [installation guide](studio-native/docs/INSTALLING.md). If you prefer to build from source, install CMake 3.18+, a C++17 compiler and Qt 5.15 Core, Gui and Widgets. No Python, Node, browser or network connection is needed by the native executable.

From the repository root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 2
```

Linux (single-config): `./build/weightlab-studio`.

Windows (Visual Studio): `build\Release\WeightLabStudio.exe` for GUI, or `build\Release\weightlab-studio.exe --help` for console. With a single-config generator, look directly in `build\`. Use matching Qt DLLs/plugins for local builds, or the [native CI previews](studio-native/docs/INSTALLING.md) (expiring Ubuntu 24.04 amd64 and Windows x64 CI packages, separate from the public preview and not a physical-user-PC test).

If Bun is installed for the browser tools, root conveniences `bun run native:configure`, `bun run native:build` and `bun run native:launch` invoke the same native build and executable. These commands are optional; native itself has no Bun dependency.

### Desktop Studio capabilities

- **Stored data atlas**: real SafeTensors, local validated sharded sets, names-only index catalog, GGUF metadata and the qualified native MOEX profiles. Stack, Exploded and Layer modes; separate physical encoder/decoder/language/non-layer decks, selected role/dtype/shape/byte ranges, hierarchy paging, true orbit/pick/hover/Fit, focused full canvas, related tensor detail and linked comparison. Layout is stored structure, never an invented execution graph.
- **MoE storage**: exact eligible split/packed expert banks, native Expert Orbit, real original source offsets, OLMoE selected authenticated shard cutaway, quant block and Kimi MXFP4 nibble/scale microscope. Missing data is unknown, not fabricated.
- **New-file operations**: verified source-bound expert extraction, container exchange/restore, exact witnessed same-source clone, precision changes with disclosed rounding, exact neutral width changes or representable duplicate folding, reviewed router coordinate permutation/rows, materialize complete local shard set. Existing outputs and unrelated original bytes protected. Unsupported/partial sources cannot acquire write authority.
- **Evidence and numerical labs**: imported historical quality/observed routing with identity and consistency checks, isolated known expert response, width/coordinate diagnostics, real-source pinned Granite first/full causal decoder and read-only controlled counterfactuals, literal-ID and predeclared cohort/router policy studies, measured route 3D and exact rank tables. These are not general inference or actual token generation.
- **Generalized experimental MOEX**: native v2 bound/portable expert and archive-only contracts, v3 declared derived coordinate operator, v4 exact authenticated Kimi latent capsule, v5 external-coordinate wrapper with all original inner dimensions, and v6 caller-fixed two-original-slot source composition. Standalone storage validity and replay from authenticated original parents are separate. No format is a universal foreign-model write or skill guarantee.
- **Usability and reproducibility**: empty local first-open workspace, source capability cards, Ctrl+K actions, offline searchable command/receipt guide, keyboard navigation, compact/high-DPI native interactions, cancellation, new destinations only, exact evidence links. See [architecture coverage](studio-native/docs/ARCHITECTURE-COVERAGE.md), [design](studio-native/docs/DESIGN.md), [full acceptance matrix](studio-native/docs/NATIVE-ACCEPTANCE-MATRIX.md).

## 2. Run the integrated browser workbench

Install Node.js 22.12 or newer and Bun 1.5.0; the frozen source uses TypeScript/React/Vite/Three.js. From the same repository root (**not** `cd weightsmith`):

```sh
bun install --frozen-lockfile --ignore-scripts
bun run lint
bun run test
bun run build
bun run check-bundle
bun run dev
```

Open `http://127.0.0.1:3000`. The canonical server is loopback-only. Build and tests need no API key, no pretrained model, and no remote requests. The original historical workbench is retained at [weightsmith/](weightsmith/) for reproducibility (its independently frozen 51-test suite remains in CI); the superseding active app is compiled from [src/](src/).

For built production assets, run with `NODE_ENV=production` and `bun run start` (set that environment variable using your shell). Local SafeTensors/GGUF/ONNX/NumPy/WMAP use the existing supported codec scope. Optional live Hugging Face reads are disabled by default; opt in locally using `WEIGHTLAB_ENABLE_HF=1` on the server and restart. See [exact revision and range limits](docs/BROWSER-WORKBENCH.md#optional-live-source). No external API token is placed in a browser build or committed.

### WeightSmith and W8SMITH2- features now in the root app

| Workspace / component | What it provides |
|---|---|
| Studio: [3D Model](src/components/Scene3DModel.tsx), [Neurons](src/components/Scene3DNeurons.tsx), [3D bit and tensor editor](src/components/Scene3DTensorEditor.tsx), [Heightmap](src/components/Scene3DHeightmap.tsx), [DAG](src/components/ArchitectureGraph.tsx) | Binary/model layouts, selectable shape and LOD, byte/bit hitboxes, shape/role views, independent physical stored matrix coordinate links from own complete blocks only, physical stored scope/role groups with no invented execution edges, actual ONNX declared graph separately labeled; GLB/PLY geometry export. [Exact browser physical atlas](docs/BROWSER-PHYSICAL-ATLAS.md) · [Stored matrix connectivity](docs/BROWSER-STORED-MATRIX-CONNECTIVITY.md). |
| [Numeric Grid](src/components/NumericGrid.tsx), [Heatmap](src/components/HeatmapCanvas.tsx), [Distribution](src/components/DistributionView.tsx), [Inspector](src/components/RightInspector.tsx) | Weight values, regions and histograms; edit cells, IEEE bits, raw bytes and quantized fields, show affected regions/blast radius; metadata, selection, undo/redo/revert. |
| [Model formats](src/core/formatsCodec.ts), [GGUF](src/core/ggufCodec.ts), [byte sources](src/core/byteSource.ts), [tensor IO](src/core/tensorIO.ts), [WMAP](src/core/wmapCodec.ts) | Local and supported disk-streamed parsing/serialization, shard-path validation, metadata, quantized blocks, snapshot maps, supported file exports. ONNX/NumPy/browser WMAP are not native decoder claims. |
| [Quantization](src/core/quantCodecs.ts), [FWHT](src/core/fwhtRotation.ts), [Local Hessian](src/core/localHessianQuant.ts) | Float/int and supported quantization codecs, exact block edit and precision promotion, certificates, AdaRound-style local rounding, transform/rotation and local Hessian experiments. Not trained model-quality verification. |
| [MoE 3D](src/components/MoEWorkspace.tsx), [strategy](src/components/MoEStrategyPanel.tsx), [expert evaluator](src/components/MoEExpertEvaluatorPanel.tsx), [health](src/components/MoEHealthPanel.tsx) | [Read-only local physical expert atlas](src/components/PhysicalMoEWorkspace.tsx), existing separately scoped fixture/live route/expert profiles, isolated mathematical/heuristic evaluator, legacy expert/edit/copy/ablation and comparative tools; distinguish stored descriptor ranges, synthetic, static or unavailable metrics from actual token routing. No new manipulation authority. |
| [Expert matching](src/core/expertMatching.ts), [router geometry](src/core/routerGeometry.ts), [Procrustes](src/core/procrustesTransport.ts), [HOPE](src/core/hopeSolver.ts), [AIMER](src/core/aimerScorer.ts) | Matching, geometric transport, router and spectral diagnostics, prune-set experiments and candidate scoring; not a validated universal model translator. |
| [BYOT](src/core/byotTelemetry.ts), [expert profile](src/core/expertProfile.ts), [comparison](src/components/ComparativeExpertProfileView.tsx), [layer alignment](src/components/LayerAlignmentMapView.tsx), [KL trend](src/components/KLLayerTrendChart.tsx) | Import caller telemetry, profile/compare, inspect reported and derived metrics with evidence labels; no automatic training or claim of actual token quality from an estimate. |
| [MOEX v1 extractor](src/components/MoEXExtractorPanel.tsx), [codec](src/core/moexCodec.ts), [schema](schemas/moex.schema.json) | Browser expert archive and compatibility contracts; distinguish original bytes and transformation evidence. V1 is not automatically native v2–v6 or a complete checkpoint. |
| [Gradients](src/components/GradientsWorkspace.tsx), [Ablation](src/components/AblationWorkspace.tsx), [Diff & Merge](src/components/DiffMergeWorkspace.tsx), [Metadata & Ledger](src/components/MetadataLedgerWorkspace.tsx) | Attach local/synthetic gradient input, explicitly requested offline arithmetic on a copy; suppress/select, compare/merge tensor content, inspect/edit metadata and journal. No hidden optimizer/training or automatic model overwrite. [Read-only expert evidence explorer](docs/EXPERT-COMPATIBILITY-EVIDENCE.md) compares exact saved research outcomes and limitations; [MOEX version/compatibility reference](docs/MOEX-CONTRACT-REFERENCE.md) documents six distinct contracts without archive or model operations. |
| [Patch algebra](src/core/patchAlgebra.ts), [layout fingerprint](src/core/layoutFingerprint.ts), [structure verifier](src/core/structureVerifier.ts), [export verification](src/components/ExportVerifyModal.tsx) | Byte-level patch algebra, fingerprints, SHA-256, supported structure and untouched-byte verification, certificates, reviewed new export. |
| [Hugging Face local proxy](server.ts), [manifest/ranges](src/core/hfProxyCore.ts), [bounded transport](src/core/hfTransport.ts) | Optional explicit local opt-in, immutable revision, exact bounded ranges, no default remote requests; unverified U8 and provisional template geometry distinguished from authenticated observations. |
| [Progress](docs/history/weightsmith-browser/Progress.md), [Development](docs/history/weightsmith-browser/Development.md), [context](docs/history/weightsmith-browser/CONTEXT.md), [known bugs](docs/history/weightsmith-browser/BUGS.md), [unsolved bugs](docs/history/weightsmith-browser/UNSOLVED_BUGS.md), [architecture conventions](docs/history/weightsmith-browser/MoE_Arch_Standardization.md) | The uploaded project's retained historical development notes; original assertions are source history, not today's acceptance claims. |

Exact GGUF metadata frames, literal tokenizer UTF-8, exact typed 64-bit fields, framed ONNX names and guarded same-format Save: [Browser framed metadata integrity](docs/BROWSER-FRAMED-METADATA.md) · [independent actual QA](docs/QA-BROWSER-FRAMED-METADATA.json).

Physical LayerGrid exact member selection and own-source 3D Model coverage (no substituted/missing tensor glyphs), explicit Granite/Qwen storage roles: [Physical coverage guide](docs/BROWSER-PHYSICAL-COVERAGE.md) · [QA](docs/QA-BROWSER-PHYSICAL-COVERAGE.json).

[Architecture evidence and workflow index](docs/ARCHITECTURE-EVIDENCE-INDEX.md) distinguishes verified original descriptor families, actual declared ONNX branches, source materialization, stored coefficients, no-training mathematical probes and byte-exact edits. [Live matrix and WMAP evidence](docs/BROWSER-MATRIX-EVIDENCE.md) · [actual QA](docs/QA-BROWSER-MATRIX-EVIDENCE.json): missing raw coordinates are unavailable rather than zero; fully original-source all-outer WMAP pattern, explicit derived tile inspector and complete-block guards. Recorded review scope integrated in the approved stack; no universal architecture or editing accuracy claim. [Stored matrix connectivity](docs/BROWSER-STORED-MATRIX-CONNECTIVITY.md) · [QA](docs/QA-BROWSER-STORED-MATRIX.json): physically independent actual tensor slices, row/column edges, exact outer and coordinate picks, source-vs-GPU precision and explicit observed/unavailable counts, no inferred runtime links. [Exact physical 3D byte addressing and wide-source selected values](docs/BROWSER-EXACT-BYTE-ADDRESS.md) · [actual QA](docs/QA-BROWSER-EXACT-BYTE-ADDRESS.json): preserves physical outer/row/column into editor; actual rank-three F32, Q4_0 shared-nibble and F64 raw one-byte verified new-file edits, missing-block refusal, exact source versus projected preview.

[Read-only browser physical MoE atlas](docs/BROWSER-PHYSICAL-MOE.md) · [actual QA](docs/QA-BROWSER-PHYSICAL-MOE.json): 6,219 original header role address records, explicit fused halves, local-only coverage, separate shared-role ranges and unknown runtime top-K. Strided source metadata describes address sets, not contiguous edits; no new local whole-slot write/export authority. [Responsive Studio panels](docs/BROWSER-STUDIO-PANES.md): persistent Explorer/Inspector/focus controls and compact canvas navigation. [View and edit capability matrix](docs/VIEW-AND-EDIT-CAPABILITY-MATRIX.md) covers all entry points and their exact evidence boundaries. The [priority GGUF, NVFP4 and FP8 evidence](docs/VIEW-AND-EDIT-CAPABILITY-MATRIX.md#priority-format-coverage-gguf-nvfp4-and-fp8) distinguishes containers, numeric profiles and same-format limits. Existing writer/validator/operation code remains unchanged; previously blocked legacy Save remains blocked/unverified.

## 3. Native commands, study scope, and verified changes

The [offline native workflow directory](studio-native/docs/COMMANDS.md) includes actual arguments, receipts and limitations for every command. Use `weightlab-studio --help` or `--help COMMAND` and Ctrl+K in Studio. The following index is generated from the real compiled workflow directory (not invented feature names).


### Run a fresh calculation

| Command | Workflow and guide |
|---|---|
| `--probe-kimi-mixture` | [Calculate caller-fixed two-slot latent aggregation](studio-native/docs/KIMI-MOEX-V6.md) |
| `--probe-expert` | [Evaluate one isolated expert](studio-native/docs/PROBE-LAB.md) |
| `--probe-qwen36-source` | [Calculate original Qwen isolated slot and diagnostic router](studio-native/docs/KIMI-QWEN36-COMPATIBILITY.md) |
| `--study-kimi-qwen36-budget` | [Compare declared Kimi budgets against real Qwen geometry](studio-native/docs/KIMI-QWEN36-COMPATIBILITY.md) |
| `--kimi-wrapper-factorial` | [Matched router policy bench for full Kimi wrappers](studio-native/docs/KIMI-WRAPPER-ROUTER.md) |
| `--kimi-wrapper-receiver` | [Compare two full Kimi external wrappers in the same Granite receiver](studio-native/docs/KIMI-WRAPPER-RECEIVER.md) |
| `--probe-kimi-wrapper` | [Calculate stored Kimi external wrapper responses](studio-native/docs/KIMI-MOEX-V5.md) |
| `--study-kimi-budget` | [Compare two declared smaller Kimi coordinate budgets](studio-native/docs/KIMI-RESIDUAL-BUDGET.md) |
| `--probe-kimi-residual` | [Compute a Kimi single-slot residual counterfactual](studio-native/docs/KIMI-UNIT-RESIDUAL.md) |
| `--probe-kimi-capsule` | [Probe a pinned Kimi v4 operator](studio-native/docs/KIMI-MOEX-V4.md) |
| `--kimi-latent-probe` | [Calculate one pinned Kimi latent SiTU response](studio-native/docs/KIMI-LATENT-SITU.md) |
| `--probe-projected-expert` | [Probe a standalone derived operator](studio-native/docs/DERIVED-EXPERT.md) |
| `--score-matched-router-cohort` | [Compare matched router policies over predeclared articles](studio-native/docs/ROUTER-COHORT-PROTOCOL.md) |
| `--foreign-router-factorial` | [Separate router policy from foreign expert content](studio-native/docs/FOREIGN-ROUTER-FACTORIAL.md) |
| `--coordinate-projection` | [Compare declared cross-width coordinates](studio-native/docs/COORDINATE-PROJECTION.md) |
| `--study-width` | [Compare retained widths](studio-native/docs/WIDTH-STUDY.md) |
| `--routed-study` | [Compare isolated routed responses](studio-native/docs/ROUTED-STUDY.md) |
| `--replay-granite-block` | [Replay the first causal block](studio-native/docs/CAUSAL-BLOCK-REPLAY.md) |
| `--score-granite-tokens` | [Score original target IDs](studio-native/docs/WHOLE-TOKEN-SCORE.md) |
| `--study-granite-token-conditions` | [Compare four token conditions](studio-native/docs/TOKEN-CONDITIONS.md) |
| `--trial-foreign-coordinates` | [Run fixed cross-family token conditions](studio-native/docs/FOREIGN-TOKEN-TRIAL.md) |
| `--score-foreign-cohort` | [Score preregistered article openings](studio-native/docs/FOREIGN-COHORT.md) |
| `--study-granite-router-bias` | [Test a fixed router offset](studio-native/docs/ROUTER-OFFSET.md) |

### Review a proposed change

| Command | Workflow and guide |
|---|---|
| `--assess-exact-width` | [Check an exact contraction](studio-native/docs/EXACT-CHANNEL-FOLD.md) |
| `--plan-transfer` | [Review witnessed expert transfer](studio-native/docs/NO-TRAINING-TRANSFERS.md) |
| `--plan-reindex` | [Preview joint slot exchange](studio-native/docs/NO-TRAINING-TRANSFERS.md) |
| `--plan-router-redirect` | [Preview router-only exchange](studio-native/docs/ROUTER-REDIRECT.md) |

### Run a UI check

| Command | Workflow and guide |
|---|---|
| `--self-test` | [Exercise synthetic acceptance checks](studio-native/docs/INSTALLING.md) |
| `--ui-smoke` | [Capture actual startup](studio-native/docs/INSTALLING.md) |

### Read imported evidence

| Command | Workflow and guide |
|---|---|
| `--report` | [Open an archived evaluation](studio-native/docs/EVIDENCE-DESK.md) |
| `--inspect-report` | [Inspect archived quality contrasts](studio-native/docs/EVIDENCE-DESK.md) |
| `--inspect-routing` | [Inspect archived routing counts](studio-native/docs/OBSERVED-ROUTING.md) |

### Inspect stored structure

| Command | Workflow and guide |
|---|---|
| `--verify-kimi-mixture` | [Replay two-slot source composition parents](studio-native/docs/KIMI-MOEX-V6.md) |
| `--inspect-kimi-mixture` | [Inspect two-slot source composition storage](studio-native/docs/KIMI-MOEX-V6.md) |
| `--open` | [Open model atlas](studio-native/docs/DESIGN.md) |
| `--inspect` | [Inspect stored tensors](studio-native/docs/T5-DENSE.md) |
| `--catalog-only` | [Read index without weights](studio-native/docs/INDEX-CATALOG.md) |
| `--verify-kimi-capsule` | [Replay saved Kimi capsule against local originals](studio-native/docs/KIMI-MOEX-V4.md) |
| `--inspect-kimi-capsule` | [Inspect verified pinned Kimi capsule](studio-native/docs/KIMI-MOEX-V4.md) |
| `--kimi-storage-block` | [Inspect one verified Kimi MXFP4 block](studio-native/docs/KIMI-MXFP4.md) |
| `--kimi-storage-map` | [Map Kimi physical coefficient magnitudes](studio-native/docs/KIMI-MXFP4.md) |
| `--kimi-expert-preflight` | [Inspect a pinned Kimi slot contract](studio-native/docs/KIMI-EXPERT-PREFLIGHT.md) |
| `--granite-binding` | [Identify the known Granite profile](studio-native/docs/GRANITE-EXPERT-EXPORT.md) |
| `--expert-orbit` | [Locate stored expert slices](studio-native/docs/EXPERT-ORBIT.md) |
| `--olmoe-shard-atlas` | [Map physical OLMoE shard coverage](studio-native/docs/OLMOE-SHARD-CUTAWAY.md) |
| `--inspect-quant-block` | [Decode one known quantized block](studio-native/docs/QUANT-LENS.md) |
| `--verify-projected-expert` | [Replay both original archives](studio-native/docs/DERIVED-EXPERT.md) |
| `--inspect-qwen36-source` | [Inspect authenticated original Qwen3.6 selected ranges](studio-native/docs/KIMI-QWEN36-COMPATIBILITY.md) |
| `--inspect-kimi-wrapper` | [Inspect Kimi external wrapper storage](studio-native/docs/KIMI-MOEX-V5.md) |
| `--verify-kimi-wrapper` | [Replay external wrapper source parents](studio-native/docs/KIMI-MOEX-V5.md) |

### Write a new file

| Command | Workflow and guide |
|---|---|
| `--export-kimi-mixture` | [Save a pinned two-slot Kimi composition](studio-native/docs/KIMI-MOEX-V6.md) |
| `--export-kimi-capsule` | [Write lossless pinned Kimi latent capsule](studio-native/docs/KIMI-MOEX-V4.md) |
| `--export-projected-expert` | [Save a declared coordinate expert](studio-native/docs/DERIVED-EXPERT.md) |
| `--export-kimi-wrapper` | [Write a portable external coordinate wrapper](studio-native/docs/KIMI-MOEX-V5.md) |
| `--apply-router-redirect` | [Stage a reviewed router redirect](studio-native/docs/ROUTER-REDIRECT.md) |
| `--export-expert` | [Export a bound expert](studio-native/docs/GRANITE-EXPERT-EXPORT.md) |
| `--export-olmoe-expert` | [Export a trained OLMoE shard expert](studio-native/docs/OLMOE-SHARD-EXPORT.md) |
| `--bridge-expert` | [Convert a portable expert container](studio-native/docs/EXPERT-INTERCHANGE.md) |
| `--materialize-set` | [Combine local shards](studio-native/docs/COMBINE-SHARDS.md) |

## 4. Research evidence, source identity, and verification

This project does **not** establish arbitrary cross-model expert transfer, automatic reliable router acceptance or universal 99% accuracy. Original-file evidence, literal mathematical probes, archived empirical reports and synthetic tests are separate.

- [Exact historical integration and promotion lineage](studio-native/docs/INTEGRATION-CANDIDATE.md), [historical verified runs](studio-native/docs/HISTORICAL-VERIFIED-RUNS.md), [recent independently verified native runs](studio-native/docs/RECENT-VERIFIED-RUNS.md), [run ledger](studio-native/docs/RUN-LEDGER.md) and [scope-specific acceptance matrix](studio-native/docs/NATIVE-ACCEPTANCE-MATRIX.md) index the original Studio features and later changes. Check live branch/CI before assuming an unmerged feature is installed.
- [Archived 24-article cohort](studio-native/docs/QA-FOREIGN-COHORT.json) and [matched router-policy 13-article study](studio-native/docs/QA-ROUTER-POLICY-COHORT.json): no reliable improvement. Explicitly predeclared short literal windows, unchanged controls, both maps; no skill claim.
- [MOEX v6 two-slot composition](studio-native/docs/KIMI-MOEX-V6.md) and [exact independently audited native receipt](studio-native/docs/QA-KIMI-MOEX-V6.json): two actual authenticated original selected expert ranges, explicit pre-norm caller-fixed mixture and wrong-order control, full portable parent replay. This historical receipt was independently validated before integration via #101; no router, target edit, original kernel or useful transfer claim.
- [Original Kimi storage/latent/outer operation](studio-native/docs/KIMI-LATENT-SITU.md), [budget study](studio-native/docs/KIMI-RESIDUAL-BUDGET.md), [full-wrapper matched policy](studio-native/docs/KIMI-WRAPPER-ROUTER.md), [authentic original Qwen selected source and exact mathematical limitation](studio-native/docs/KIMI-QWEN36-COMPATIBILITY.md): only actual bounded original source ranges, declared isolated mathematical operators, measured unfavorable reduced-budget loss, mixed literal effects. The exact predetermined ray rejects **same-coordinate global finite bias-free standard SwiGLU equivalence**; no assertion about all approximate fits, other operators or actual Qwen/full Kimi inference.
- [Safe source integration](docs/FULL-INTEGRATION.md) and [machine-readable every-file audit](docs/FILE-INTEGRATION-MAP.json) retain the original source tree identities, explicit per-file collision decisions, tested root capabilities and historical reproducibility. Original browser and uploaded historical source identities remain intact; see [archive provenance](docs/ARCHIVE-PROVENANCE.md). No model payloads or credentials are added. [Actual integrated local QA](docs/QA-FULL-INTEGRATION.json) records 253/253 canonical tests, 51/51 preserved legacy tests and real two-way browser/native file hand-off.
- Earlier research-only Basalt material was removed from the current tree; [provenance and publication limits](docs/ARCHIVE-PROVENANCE.md) explain why it remains in Git history, which is now accessible through the public repository. Native tests now use [checked-in synthetic fixtures](studio-native/tests/fixtures/checkpoint-format/) without an archived application ZIP.

## 5. Repository map

| Path | Purpose |
|---|---|
| `src/`, `server.ts`, `schemas/`, root `package.json` and `bun.lock` | **Canonical active browser workbench**, from the newer uploaded implementation with audited compatibility/security refinements. |
| `CMakeLists.txt`, `studio-native/` | **Canonical native Windows/Linux application**; C++ source, tests, offline guides, packages. |
| `scripts/`, `.github/workflows/`, `docs/` | Shared root checks, exact runtime handoff, source identity, indexed current guides and preserved historical research. |
| `docs/history/weightsmith-browser/` | Relocated historical browser notes and inherited inactive AI Studio metadata; original bodies and original uploaded snapshot preserved. |
| `weightsmith/` | Byte-identical original older browser sources and original Git history; reproducible legacy entry retained but not active root implementation. |
| Historical W8SMITH2- upload | [Pinned archive provenance](docs/ARCHIVE-PROVENANCE.md#uploaded-source). Original source and upload remain in exact historical Git records; the redundant current-tree folder is retired. Active root code is separately audited. |
| `studio-native/tests/fixtures/` | Synthetic native/checkpoint test inputs, independent of the removed historical research archive. |

[Current-tree archive provenance](docs/ARCHIVE-PROVENANCE.md) · [Release-readiness checklist](docs/RELEASE-READINESS.md).

The WeightLab repository is public. Original project-owned source is available under [Apache-2.0](LICENSE) within the [documented license scope](LICENSING.md). The [public preview packages](https://github.com/rajwardhanspimple/WeightLab/releases/tag/v0.1.0-preview.3) are separate from this source grant. Neither the source license nor the public preview implies hosted model training, physical-machine testing, checkpoint redistribution rights or general compatibility.
