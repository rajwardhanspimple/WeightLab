# WeightLab Studio — native desktop workbench

A C++17/Qt Widgets workbench for local checkpoint inspection, verified expert export, and witnessed no-training slot cloning, including declared floating-point derivatives. No embedded web runtime, Python dependency, or remote service. A separate read-only operation scores up to four explicit next-token targets through all 24 layers of one pinned Granite Base model; a separate fixed four-condition experiment can compare one pinned expert across up to three targets. Neither is a generator or a general model runtime. Probe Lab computes a single archived expert response only on explicit diagnostic inputs. The application starts empty rather than inventing data. This native application is part of the public WeightLab repository and builds independently from the browser workbench; it does not change the original checkpoint or its source archive.

**Start here:** [Workflow guide](docs/COMMANDS.md) · [Read a run receipt](docs/RUN-LEDGER.md) · [Install a native CI preview](docs/INSTALLING.md). Ctrl+K → **Browse offline workflow guide** works with an empty workspace. Console `--help COMMAND` and `--workflow-guide --json` do not require a graphical display.

## Build

Use a C++17 toolchain, CMake 3.18+, and Qt 5.15 Core/Gui/Widgets development packages.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release --parallel

On Linux run build/weightlab-studio. On Windows with Visual Studio multi-config generators run build/Release/weightlab-studio.exe. Use the Qt deployment tool (windeployqt) from the same Qt SDK for redistribution and honor Qt's licensing requirements. For CI previews and exact native/clean-run evidence on both platforms, see [installation and verification](docs/INSTALLING.md). A previous commit’s green result does not verify the commit you build. Qt is linked dynamically where provided. Original project-owned native source follows the [Apache-2.0 license scope](https://github.com/rajwardhanspimple/WeightLab/blob/main/LICENSING.md); Qt and other runtime libraries retain separate terms.

## Features

- [Original token score](docs/WHOLE-TOKEN-SCORE.md): run the real pinned Granite Base end to end on a tiny sequence of known token IDs, inspect target likelihood, rank, route and per-layer residuals, and copy the receipt.
 
- [Routed Response Lab](docs/ROUTED-STUDY.md) compares the pinned trained Granite Base MoE block and two reported same-architecture expert conditions on explicit diagnostic vectors, without writing weights or rerunning a token holdout.
 
- **Focus canvas** (Alt+5) maximizes real 3D storage geometry while preserving selection, camera and user-sized panels; [focus controls](docs/CANVAS-FOCUS.md) and [observed architecture coverage](docs/ARCHITECTURE-COVERAGE.md).
- **Tensor Focus** (Alt+4) opens a dedicated, orbitable stored-shape plate with exact source ranges, peer selection and a return to the original camera. See [Tensor Focus](docs/TENSOR-FOCUS.md).

- Local SafeTensors and little-endian GGUF v2/v3 header parsing, with bounded, validated file ranges. No whole-model load for inspection; preview is a bounded exact prefix, and unsupported quantized layouts display raw bytes rather than invented weights.
- MOEX v2 reader verifies its exact header, contract, manifest hash, ordered chunk dependencies and every payload hash. Unsupported versions and malformed data fail closed.
- Stack, exploded and isolated layer views are interactive native 3D orthographic diagrams of real tensor structure. Each overview block represents a tensor role within a layer or consecutive group. Isolated view uses individual tensor blocks; geometry is a logarithmic storage diagram, not learned activation or synapse geometry. Isolated view pages up to 96 tensor blocks and always includes the selected tensor; navigate with Previous/Next or search the complete model hierarchy to select a different page. Role labels follow explicit naming rules. Switch-style encoder and decoder blocks retain separate scope and original block ordinal, even when both are called block 2; equal-numbered decoder-only language layers are separate again. Shared-expert input gating is separate from routed-expert selection, and fused GGUF experts, score correction bias and FP8 inverse-scale sidecars have explicit roles; unrecognized names remain Other; every actual role appears in the adaptive legend.
- File SHA-bound export of exact single-slot SwiGLU expert from split or stacked single-file SafeTensors with an original WeightLab binding v2. F32/F16/BF16 and the v2 narrow NVFP4 dialect including all scale sidecars; source/target operators are not guessed from filename. Original router and original checkpoint are never modified. Export creates a new file, reads back the result and verifies all chunks, refuses existing destination. No generalized cross-family transplant or GGUF-to-MOEX conversion is claimed. Native MOEX previews recheck the selected chunk from the same stream as the sample, and a changed source invalidates the selection and binding. Open, bind and export through the GUI use a cancelable worker with local progress.
- Searchable hierarchy, inspector, exact bounded prefix sample and heatmap, keyboard mode switching (Alt+1/2/3), drag orbit, wheel zoom, arrow rotation and R to fit. Local-only operation.

## Local sharded SafeTensors inspection

Open a materialized **model.safetensors.index.json** with all shard files beside it. Studio builds one hierarchy from their actual headers and reads bounded samples only from the selected tensor’s shard. The index, each shard’s declared members and optional total size must agree; the selected index and shard header are rechecked before preview. This verifies metadata consistency, **not** model provenance or the integrity of all weight bytes. Inspecting a set neither runs the model nor enables multi-file export or training.

A display-free exact-name query exposes the same role counts, totals, source shard, dimensions and first 16 decoded values (or raw bytes for formats without a decoder). Integer byte and dimension fields are decimal strings to avoid losing precision in JSON consumers:

    weightlab-studio --inspect model.safetensors.index.json model.layers.0.self_attn.q_proj.weight

Only simple local .safetensors basenames are accepted. Symlinks, directories, URLs and incomplete sets are refused; copy materialized shards beside the index if using a symlink-based cache. Bounds: 32 MiB index, 512 shards, 128 MiB aggregate headers and 500,000 total tensor descriptors. No network lookup or model-code execution occurs. Format reference: [Transformers sharded checkpoints](https://huggingface.co/docs/transformers/v4.48.1/big_models#shard-metadata).

## Short desktop screens

Short windows compact the decorative header and secondary captions, not the font sizes or interactive controls. The inspector remains independently scrollable. Startup size respects the available desktop work area, and expanding the window restores the full layout.

## No-training expert slot clone

This operation clones an existing expert slot into another slot of **the same bound checkpoint**, or a declared derivative that independently reproduces the original slot, either byte-for-byte or after the documented numeric conversion. It does not insert foreign experts, invent a hidden-basis mapping, train, or adapt a router. Equal shapes alone do not establish compatibility.

1. Open the target SafeTensors checkpoint and load its trusted binding. In the inspector, choose **Compare incoming expert…**, select a verified MOEX v2 archive, and choose the destination slot.
2. Inspect source and target identities, the three projection ranges (or all required NVFP4 sidecars), affected and protected byte counts, and whether each range will actually change. **Copy plan JSON** provides full offsets and digests.
3. For an allowed plan only, **Stage new checkpoint…** writes another file after rechecking both inputs. Every protected byte range, the unchanged header, and every requested projection are re-read and verified. Existing output paths are refused. The source checkpoint, router and archive stay untouched. Behavior and model quality are unvalidated.
4. The completion dialog contains the new file digest and detailed JSON receipt. **Copy updated binding JSON** identifies the verified output for further inspection/export. This does not certify any model capability. Keep the original binding for the original file.

A read-only, display-free CLI emits the same plan as JSON:

    weightlab-studio --plan-transfer ARCHIVE.moex TARGET.safetensors TARGET.binding.json SLOT

Exit 0 means the described byte operation is supported; 3 means the verified inputs are incompatible or unsupported; 1 means parsing/validation failed; 2 means invalid command arguments. Same-precision copies and witnessed F32/F16/BF16 numeric conversions are supported; see [no-training transfer contracts](docs/NO-TRAINING-TRANSFERS.md). Numeric conversions are limited to 32 MiB per projection, measured in both encodings. Single-file target limit: 4 GiB. Foreign checkpoints/bases, hidden-dimension changes, shard-set writes and quantization conversion are not supported. The narrow intermediate-width exception below requires proven neutral channels.

## Verification

Studio includes a trained Qwen2.5-0.5B layer 0 excerpt under `examples/`. For regression tests, extract the historical control data into a new directory from a full Git checkout. The controls stay out of the package.

    bash studio-native/tests/prepare-controls.sh test-controls
    QT_QPA_PLATFORM=offscreen build/weightlab-studio --self-test test-controls --proof-dir /path/to/new-proof

The suite checks known SafeTensors and MOEX bytes, exact cross-implementation v2 fixture parity, stacked projection parity, simple GGUF axes/values, invalid-file refusal, non-overwrite, source integrity, and actual Qt widget rendering and interactions. It produces screenshots of the real application. Clean package consumption has been exercised by separate Ubuntu stock-container and Windows PATH-isolated jobs, with native X11/Win32 launches; [exact recorded run](docs/INSTALLING.md#verified-example). This is not a test of the user’s physical PC, GPU, monitor or every software configuration. Whole-model inference and a universal model-accuracy rate were not tested by this suite. Compact geometry down to 1092×550 logical at 125%, late-layer paging and cancellable work are exercised by native controls.

WeightLab is public. Original project-owned application source uses [Apache-2.0](https://github.com/rajwardhanspimple/WeightLab/blob/main/LICENSE) under the [documented scope](https://github.com/rajwardhanspimple/WeightLab/blob/main/LICENSING.md); no pretrained model, third-party material or durable binary release is granted by that source license.

## Optional trained-checkpoint evidence

With the SHA-pinned [SmolLM2-135M revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) already downloaded, run `node tests/smollm2-inspection.mjs /path/to/weightlab-studio /path/to/model.safetensors`. Node is only an optional independent QA oracle, not an app/build dependency. The oracle verifies the published file digest, creates a temporary two-shard repack, independently decodes original BF16 bytes and checks the native entry point for every tensor on both layouts. [Recorded result](docs/QA-SMOLLM2.json): 272 descriptors, 30 layers, 4,352 values per layout. This is one dense checkpoint, not a trained MoE-transfer or inference test. No model files are bundled.

## Browse dense layers without typing a filter

Select a layer heading to open its first 128 matching tensor rows. The arrows immediately below the hierarchy show the next/previous page for that layer, independently of the 3D viewport's 96-block geometry pages. Each page change selects a real tensor; the inspector and spatial view follow. Selecting by name or from the 3D view jumps to its hierarchy page. Search covers every indexed tensor, not just rows currently on screen. A filter that hides the inspected tensor leaves the inspection intact; clearing the filter restores that exact row. Collapsed groups release their displayed rows.

## Installable CI previews

See [Installing the native preview](docs/INSTALLING.md) for the Windows portable archive and Ubuntu 24.04 .deb, digest checks, menu/desktop entry points and the two independent clean-consumer CI jobs. Only tiny synthetic controls are bundled. No public release or signing is implied.

## Exploded role atlas

Stack keeps the entire vertical overview. **Exploded** reorganizes the *same* stored layer/role groups as a shelf of banks: read a bank top to bottom, then move to the next. Each layer gets a guide plate; actual role columns remain aligned across all banks and missing roles stay empty. The highlighted plate follows your selected layer, even when inspecting a tensor. Use the keyboard-accessible **Separation** slider to open or tighten the spacing, drag to orbit, hover a real block for its identity and byte count, or click it to inspect the represented layer. Guide plates are not tensors, activations, routing edges, or extra parameters. Models above 128 groups retain explicit consecutive-layer grouping rather than inventing geometry.

## Exact intermediate-width translation

[Check an archive for an exact contraction](docs/EXACT-CHANNEL-FOLD.md), including a read-only `--assess-exact-width` command, actual witness requirements, and examples of sources that cannot shrink.

For a declared derivative in the same hidden basis and unchanged float precision, Transfer Lab can map its incoming expert to a smaller existing intermediate width **only** when enough whole channels are algebraically inert or duplicate activations have exactly representable down-column sums, or pad a larger intermediate width with zero channels. The original target slot must reproduce the mapped donor bytes. Review the exact destination-to-source coordinate map and per-channel zero evidence, stage to a new file, and re-export the translated expert as MOEX v2 using the copied binding. [Contract, limits, and evidence](docs/NO-TRAINING-TRANSFERS.md#exact-neutral-channel-width-bridge-unchanged-precision). This is not arbitrary Kimi-to-small-model adaptation.

## Router and expert coordinate edit

**Exchange router + expert slots…** moves two existing bound expert payloads and their associated router rows together into a separately saved copy. Review every range/digest in the native dialog or with `--plan-reindex TARGET BINDING A B`. Every unrelated byte remains untouched; repeating the exchange restores the input. Different top-k tie-breaking may change behavior; this is not arbitrary router training. [Contract and tested limits](docs/NO-TRAINING-TRANSFERS.md#router-lab-explicit-slot-relabeling).

## Scoped model families

The hierarchy and every atlas mode independently represent Switch-style encoder, decoder and decoder-only language namespaces. Supported Switch router, expert, self/cross-attention, dense-feedforward and normalization names report their matching evidence; unknown operators remain Other. An expert ID is assigned only when explicit in the name. The CLI exposes `scope`, `blockOrdinal` and `groupLabel`. Granite-style fused expert input/output matrices get role Expert without guessing an individual slot. These naming rules do not authorize expert editing under an unrelated graph.

Optional public-metadata check: supply the pinned [IBM Granite 3.1 1B A400M Base index](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base/blob/408b6e90baab8cf24f4aa9f8e19703ffa0a53b29/model.safetensors.index.json) to `node tests/granite-index-roles.mjs STUDIO INDEX`. All 218 published identifiers agreed with the named role/ordinal reference: 96 attention, 49 norm, 48 packed expert, 24 router, one embedding across 24 language blocks plus globals. This test uses synthetic scalar placeholder payloads, not the original checkpoints, tensor shapes or inference. Switch validation uses scoped synthetic controls, not a real Switch runtime.

## Trained Granite export

[Real Granite expert → MOEX v2](docs/GRANITE-EXPERT-EXPORT.md): Studio includes an optional, whole-file-pinned binding for the local IBM Granite 3.1 1B A400M Instruct revision. It resolves fused gate/up and down storage, preserves BF16 bytes, and verifies the resulting generalized-format expert. No model weights or network client are bundled. Regular bindings can still be loaded for other supported graphs; no compatibility with an unrelated model is implied.

## Recorded experiment results

[Evidence Desk](docs/EVIDENCE-DESK.md) opens existing WeightLab causal holdout reports in a native score table and paired interval chart. It distinguishes stored model-output measurements from a new inference run, preserves the actual uncertainty, and withholds comparison when the identity check fails.

Combine a complete local SafeTensors shard set into a verified new single-file checkpoint: [guide](docs/COMBINE-SHARDS.md).

Inspect an isolated floating-point expert on explicit hidden-coordinate vectors: [Probe Lab](docs/PROBE-LAB.md).

[Router-only policy redirects](docs/ROUTER-REDIRECT.md) intentionally move routing regions without moving any expert weights.

Press **Ctrl+K** or choose **Actions…** to find local file, evidence, atlas, binding, expert and router operations. Unavailable actions explain their prerequisites.

## Browse a large index without its weights

**Ctrl+K → Open index catalog without weights** maps the listed tensor names to scoped layers and shard files in an isometric count atlas. Paste an exact tensor name to jump to its cell and copy its source. The separate catalog view deliberately cannot show values, shape, dtype or inferred parameter counts. It does not replace the materialized-shard reader. [Usage, resource bounds and pinned Kimi index QA](docs/INDEX-CATALOG.md).

## Use .moex expert tensors with other tools

Open a verified expert and choose **Ctrl+K → Exchange MOEX and standalone SafeTensors**. Inspect the ordinary tensor file in other readers, or restore the exact original .moex if the preserved metadata and tensors are intact. No model training, re-quantization or target checkpoint change. [Operator guide and two real third-party round trips](docs/EXPERT-INTERCHANGE.md).

Inspect the actual bytes and scales behind a verified narrow NVFP4 expert: [Quantized Weight Lens](docs/QUANT-LENS.md).

Compare retained widths of one same-basis archived expert, including observed loss and a mathematical bound, without training or changing a file: [Width Study](docs/WIDTH-STUDY.md).

Explore exact bound expert slots in three pickable isometric projection tracks: [Expert Orbit](docs/EXPERT-ORBIT.md).

Trace actual token embeddings through one causal trained Granite decoder block and compare local expert conditions: [Causal Block Replay](docs/CAUSAL-BLOCK-REPLAY.md).

[T5 encoder/decoder role coverage](docs/T5-DENSE.md): ordinary and gated dense projections are not experts.

On narrow desktops the atlas remains visible: **Alt+E / Alt+I** switch Explore and Inspect without losing the current tensor. See [native workspace layout](docs/DESIGN.md).

[Full token conditions](docs/TOKEN-CONDITIONS.md): independently recompute original, identity, same-model sibling and one pinned Instruct donor through all 24 blocks. Honest per-target signed changes, no checkpoint edits or training.

[Measured Route Field](docs/ROUTE-FIELD.md) turns a completed token score or controlled study into a native 3D atlas of its actual top-eight selections, with an exact rank table and provenance for each selectable layer/slot.

[Verified four-condition solver](docs/VERIFIED-FORWARD-PASSES.md): reuse each authenticated layer's fixed coefficients, not activations, while computing all four conditions. See measured reread reduction, wall time and byte-exact parity controls.

[Kimi expert preflight](docs/KIMI-EXPERT-PREFLIGHT.md) checks the pinned config, index and shard-02 header before comparing any optional verified .moex reference. It distinguishes Kimi's residual/latent/FFN dimensions, evidence-backed physical ranges and index-only unknowns. No donor payload or transplant required.

[Linked Stack and Exploded atlas](docs/LINKED-ATLAS.md): look at the same checkpoint with one synchronized camera and exact selected-group counts. Includes the auditable native entry-point and linker-reachability review.

[Fixed router-offset study](docs/ROUTER-OFFSET.md): measure whether a caller-chosen score shift changes a donor’s selection, mixture and next-token loss. Real coordinates, baseline and identity controls, no training or checkpoint write.

**Real OLMoE shard export:** [Archive a trained expert without materializing the whole model](docs/OLMOE-SHARD-EXPORT.md). The preset verifies the complete third publisher shard, preserves the non-renormalizing gate policy and never enables target or router edits.

**Cross-width Projection Bench:** [Inspect two declared index maps](docs/COORDINATE-PROJECTION.md) on a wider source and smaller receiver. Full-FFN, cropped-FFN and receiver outputs stay distinct; no basis inference or checkpoint write.

**Fixed cross-family token trial:** [Calculate whether a declared OLMoE width reduction changes Granite's actual next-token predictions](docs/FOREIGN-TOKEN-TRIAL.md). The receiver router stays original; both index maps and a copied-identity control are reported. No checkpoint is written.

**Paired short-prefix cohort:** [score two fixed foreign maps across 24 preregistered WikiText test articles](docs/FOREIGN-COHORT.md). Every article counts, including cases where the receiver never used the changed expert. The unit of uncertainty is the article, not each token.

The preregistered 24-opening run found **no reliable loss improvement for either fixed map**. Nine articles encountered the intervention; all 24 contributed to the estimate. [Exact effects, intervals and limitations](docs/FOREIGN-COHORT.md).

**Single-shard architecture cutaway:** [Explore the 16-layer OLMoE index versus its verified third shard](docs/OLMOE-SHARD-CUTAWAY.md). The exact partial expert boundary is visible without pretending the other two weight files are available.

**Portable, derived experts:** [Save a cross-width fixed operator as MOEX v3](docs/DERIVED-EXPERT.md), verify its three matrices against both original archives, or open it independently and probe its stored response. This is a reusable mathematical artifact, not checkpoint staging or established skill translation.

**Kimi range microscope:** [Inspect the actual L1/E0 MXFP4 source words](docs/KIMI-MXFP4.md), from a physical matrix-magnitude map down to a 32-coefficient group, its scale address and selected low/high nibble. Only the verified slice is supported; no Kimi model or expert is run or inserted.

[Router Bench](docs/FOREIGN-ROUTER-FACTORIAL.md) compares original, even, and odd expert content under the same natural or manually offset router, with a separately recomputed identity. It is a read-only controlled experiment.

[Matched router policy cohort](docs/ROUTER-COHORT-PROTOCOL.md) predeclares thirteen previously unused article windows, one fixed log-score offset and both matched foreign comparisons. Primary effects resample whole articles, not tokens.

[Prespecified matched-policy cohort and measured limits](docs/RUN-LEDGER.md): both paired intervals included zero on 13 short article windows.

[File scope](docs/FILE-SCOPE.md) identifies the active file, its proven limits, and available actions. Use Ctrl+K → Explain current file scope for the same panel.

[Measured Kimi latent SiTU diagnostic](docs/KIMI-LATENT-SITU.md) evaluates the two pinned nonlinear limbs from authenticated six-plane MXFP4 bytes using explicit latent coordinates. It cannot stage a target or execute the full Kimi model.

[GPT-NeoX / Pythia atlas coverage](docs/NEOX-ATLAS.md) adds explicit layer and dense FFN roles over the original stored descriptors.

[First-open source workspace](docs/WELCOME-WORKSPACE.md) offers authentic local/model, index-only, imported evidence and offline guidance before entering the atlas.

[MOEX v4 pinned Kimi latent source](docs/KIMI-MOEX-V4.md) preserves the six authenticated MXFP4 planes and explicit SiTU contract, with no target write authority.

[Original Kimi shared adapter unit-mix diagnostic](docs/KIMI-UNIT-RESIDUAL.md) computes the authenticated BF16 layer projections and post-unit-mix RMSNorm around the pinned source operator.

[Declared smaller Kimi residual budgets](docs/KIMI-RESIDUAL-BUDGET.md) compare exact full-source external coordinate gathers against smaller physically restricted source axes, without a learned basis or target edit. The tested smaller internal budgets exhibit substantial source-response loss.

[MOEX v6 pinned two-slot source composition](docs/KIMI-MOEX-V6.md) adds an independently authenticated original L1/E1 selected range to one declared v5 wrapper: explicit caller coefficients before shared post-aggregate RMSNorm, distinct wrong-order control, exact source replay and no target authority or real routing.

[MOEX v5 declared Kimi full-latent external wrapper](docs/KIMI-MOEX-V5.md) uses exact original packed expert/norm and gathered shared BF16 external coordinates, with full original-source replay kept separate from standalone integrity and mathematical probe. No normal receiver or target authority.

[Read-only full Kimi wrapper receiver trial](docs/KIMI-WRAPPER-RECEIVER.md) compares two fully replayed declared external maps under unchanged Granite natural routing, exact independent identity and causal exposure. Literal controls produce mixed target-conditioned outcomes; they do not establish useful transfer.

[Distinct physical scope decks](docs/SCOPE-DECKS.md) spatially separate actual encoder, decoder, language and non-layer/other families when explicitly named; no inferred connections, exact stored role groups and precise same-ordinal drill-down. Short measured rank tables retain complete values and exact selected result/route state.

[Full Kimi wrapper matched router policy](docs/KIMI-WRAPPER-ROUTER.md) isolates source response effects under the same original or explicitly offset Granite receiver policy, retains both maps, and measures literal target effects without training or model edits.

- [Pinned original Qwen3.6 selected original range and Kimi comparison](docs/KIMI-QWEN36-COMPATIBILITY.md) measures original isolated Qwen and both declared fixed source maps; the exact nonzero ray rejects same-coordinate global finite bias-free SwiGLU equivalence only, not all approximate or other operators.
- [Historical independently verified research and build runs](docs/HISTORICAL-VERIFIED-RUNS.md) and [declared native acceptance matrix](docs/NATIVE-ACCEPTANCE-MATRIX.md) distinguish actual stored source and mathematical evidence from synthetic tests and unsupported cases.
