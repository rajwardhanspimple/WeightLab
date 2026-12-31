# Repository map and documentation

This index is the navigation entry for the integrated WeightLab source. See the [quick start](../README.md), [complete feature and command inventory](../REFERENCE.md), or [Contributors](../CONTRIBUTING.md) for attribution and contribution guidelines. WeightLab is public; a reviewed branch is not a durable release. See the [original-source Apache-2.0 scope](../LICENSING.md).

## Where each directory belongs

The browser starts at [main.tsx](../src/main.tsx). [App.tsx](../src/App.tsx) selects a workspace, and the [store](../src/state/useWeightLabStore.ts) owns the loaded model, selection and edit history.

| If you are changing… | Start here |
| --- | --- |
| Screens, inspectors and controls | [components](../src/components/) groups shell, inspection, spatial, editing, experts and MoE views. Reusable controls live in [ui](../src/components/ui/) and [a11y](../src/components/a11y/). |
| Reading, editing or drawing tensors | [core](../src/core/) separates [formats](../src/core/formats/), [storage](../src/core/storage/), [editing](../src/core/editing/), [visualization](../src/core/visualization/) and [evidence](../src/core/evidence/). |
| Model analysis | [engines](../src/engines/) holds independent computation modules. [Lazy loaders](../src/engines/lazyEngines.ts) keep expensive tools out of the first screen. |
| Recorded results or the starter model | [data](../src/data/) contains the [Qwen excerpt](QWEN.md) and measured reports. Test inputs live separately in [fixtures](../tests/browser/fixtures/). |
| Browser tests | [tests/browser](../tests/browser/) mirrors the main subjects. Run `bun run test` for all suites or `node --import tsx --test tests/browser/experts/expertPatch.test.ts` for one suite. |
| Local server and streaming | [server.ts](../server.ts) connects [Hugging Face access](../src/core/huggingface/) and the [local worker bridge](../src/server/translationServer.ts). |
| Python worker | [weightlab_translation](../weightlab_translation/) keeps the installed commands and Python import paths stable. |
| Native Studio | [CMake](../studio-native/CMakeLists.txt) builds five translation units in [src](../studio-native/src/). [Engines](../studio-native/src/engines/), [views](../studio-native/src/views/) and [built-in checks](../studio-native/src/checks/) have separate folders. Standalone [tests](../studio-native/tests/), [offline guides](../studio-native/docs/) and [packaging](../studio-native/packaging/) keep their own entry points. |
| Builds, distribution and formats | [Site](../site/), [scripts](../scripts/), [schemas](../schemas/) and [Actions](../.github/workflows/). |

## Engine entry points

| Task | Browser | Local worker |
| --- | --- | --- |
| Inspect experts and routing | [Expert analysis](../src/engines/experts/) and [MoE](../src/engines/moe/) | [Probe](../weightlab_translation/probe.py) |
| Translate an expert | [Patch reader](../src/engines/translation/expertPatch.ts) | [Selection](../weightlab_translation/selection.py) and [fitting](../weightlab_translation/fit.py) |
| Train Expert Zero | [Comparison](../src/components/experts/ExpertZero.tsx) | [Trainer](../weightlab_translation/expert_zero.py) and [distillation](../weightlab_translation/zero_training.py) |
| Simulate an implant | [Replay report](../src/components/experts/SimulationPanel.tsx) | [Simulation](../weightlab_translation/simulation.py) and [implant](../weightlab_translation/implant.py) |
| Check factuality | [Inspector logic](../src/engines/factuality.ts) | [Paired evaluation](../weightlab_translation/factuality.py) |
| Quantize weights | [Numerical methods](../src/engines/quantization/) and [codecs](../src/core/formats/quantCodecs.ts) | [Quantization](../weightlab_translation/quant.py) |

### Source history

The [original browser](../weightsmith/) and [historical notes](history/weightsmith-browser/README.md) retain their own provenance. Use the [archive guide](ARCHIVE-PROVENANCE.md) for retired material. The [integration map](FILE-INTEGRATION-MAP.json) records historical identities and current paths. Run `bun run verify:source` from a full Git checkout to verify them.

## Current browser guide and evidence

New to WeightLab? [Complete a first read-only inspection](FIRST-INSPECTION.md) with the trained Qwen excerpt, and record what the application actually shows.

| Topic | Actual guide and QA |
| --- | --- |
| Build, local server, supported file hand-off, optional network scope | [Browser workbench](BROWSER-WORKBENCH.md) |
| Capture a local PyTorch run, find sensitive weights and record exact edits | [Run capture and manual edits](RUN-CAPTURE.md) · [Python helper](../scripts/weightlab_capture.py) |
| Repository consolidation, source identity and exact collision decisions | [Repository integration](REPOSITORY-INTEGRATION.md), [full integration](FULL-INTEGRATION.md), [every-file map](FILE-INTEGRATION-MAP.json), [integration QA](QA-FULL-INTEGRATION.json) |
| Architecture evidence and limits | [Architecture evidence index](ARCHITECTURE-EVIDENCE-INDEX.md), [view/edit capability matrix](VIEW-AND-EDIT-CAPABILITY-MATRIX.md) |
| Read-only expert compatibility research | [Evidence explorer and primary research](EXPERT-COMPATIBILITY-EVIDENCE.md): exact saved receipt provenance, paired outcomes, failed budgets, scoped non-equivalence, and unknown states. [MOEX contract reference](MOEX-CONTRACT-REFERENCE.md): distinct versioned representations and evidence boundaries, not archive conversion. |
| Physical stored graph and declared ONNX edges | [Physical atlas](BROWSER-PHYSICAL-ATLAS.md), [atlas QA](QA-BROWSER-PHYSICAL-ATLAS.json), [source oracle](QA-BROWSER-PHYSICAL-ATLAS-ORACLE.json) |
| Actual source coverage, scoped grid and finite values | [Physical coverage](BROWSER-PHYSICAL-COVERAGE.md), [coverage QA](QA-BROWSER-PHYSICAL-COVERAGE.json) |
| Matrix availability and derived WMAP | [Matrix evidence](BROWSER-MATRIX-EVIDENCE.md), [matrix QA](QA-BROWSER-MATRIX-EVIDENCE.json) |
| Stored matrix coordinate connectivity | [Stored matrix guide](BROWSER-STORED-MATRIX-CONNECTIVITY.md), [stored matrix QA](QA-BROWSER-STORED-MATRIX.json) |
| Framed metadata, selected address integrity | [Framed metadata](BROWSER-FRAMED-METADATA.md), [metadata QA](QA-BROWSER-FRAMED-METADATA.json), [exact byte address](BROWSER-EXACT-BYTE-ADDRESS.md), [address QA](QA-BROWSER-EXACT-BYTE-ADDRESS.json) |
| Read-only local physical expert descriptors | [Physical MoE](BROWSER-PHYSICAL-MOE.md), [MoE QA](QA-BROWSER-PHYSICAL-MOE.json), [source oracle](QA-BROWSER-MOE-STORAGE-ORACLE.json) |
| Responsive panes | [Studio panes](BROWSER-STUDIO-PANES.md): actual #98 responsive canvas, panel controls and camera/source selection. Separate compact-navigation #99 is unmerged and not included here; its new live GUI behavior remains unverified. |

## Native verification

- [Native overview](../studio-native/README.md), [installation](../studio-native/docs/INSTALLING.md), [design](../studio-native/docs/DESIGN.md), [architecture coverage](../studio-native/docs/ARCHITECTURE-COVERAGE.md), [all commands](../studio-native/docs/COMMANDS.md).
- [Native acceptance matrix](../studio-native/docs/NATIVE-ACCEPTANCE-MATRIX.md), [run ledger](../studio-native/docs/RUN-LEDGER.md), [historical verified runs](../studio-native/docs/HISTORICAL-VERIFIED-RUNS.md) and [recent verified runs](../studio-native/docs/RECENT-VERIFIED-RUNS.md). Retain actual tested source identity, no-training scope and known limitations.
- [Historical source retirement and publication boundary](ARCHIVE-PROVENANCE.md).

## Release-readiness boundaries

See the [release-readiness checklist](RELEASE-READINESS.md) and [exact archive provenance](ARCHIVE-PROVENANCE.md) before any maintainer-authorized publication.

The public repository's original project-owned source is licensed under [Apache-2.0](../LICENSE) within the [license scope](../LICENSING.md). Current-tree organization does not license upstream or historical materials, establish binary release compliance, or sanitize any earlier public-accessible history. Retired uploaded source, historical .aistudio/.agents/.opencode/dist/graphify records, media, notebooks and Basalt archive remain in historical Git records; their separate rights, privacy and workflow-log exposure require review. The earlier Basalt MIT notice is historical and does not license WeightLab. Current synthetic test fixtures remain distinct from trained data and are not newly licensed by the source grant.

This organizational review does not alter model operations, source writer/validator, staging authority, existing denied paths, original snapshots, or release settings. Use the normal existing hosted checks and independently review the exact candidate before a future merge.
