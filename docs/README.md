# Repository map and documentation

This index is the navigation entry for the integrated WeightLab source. See the [quick start](../README.md), [complete feature and command inventory](../REFERENCE.md), or [Contributors](../CONTRIBUTING.md) for attribution and contribution guidelines. WeightLab is public; a reviewed branch is not a durable release. See the [original-source Apache-2.0 scope](../LICENSING.md).

## Where each directory belongs

| Path | Responsibility |
| --- | --- |
| [src/](../src/) | Canonical browser application; React entry points, visual workspaces and local source selection. |
| [src/components/](../src/components/) | Browser panels, visualization lenses, physical descriptor atlas, navigation and inspectors. |
| [src/core/](../src/core/) | Typed storage/format and mathematical modules, evidence/availability rules and adjacent `*.test.ts` files. Keep storage identity distinct from declared graph and derived evidence; do not move modules merely to change their names. |
| [src/state/](../src/state/) | Canonical browser state, selection, source ownership and existing operation boundaries. |
| [server.ts](../server.ts), [schemas/](../schemas/) | Loopback application entry and browser-format schemas. The unused inherited root static assets are retired from the current tree; see [archive provenance](ARCHIVE-PROVENANCE.md). |
| [studio-native/](../studio-native/) | Independent C++17/Qt desktop entry, built by root [CMakeLists.txt](../CMakeLists.txt). |
| [studio-native/src/](../studio-native/src/), [studio-native/tests/](../studio-native/tests/) | Native source and tests; retain existing compilation/include topology and fixture contracts. |
| [studio-native/docs/](../studio-native/docs/), [studio-native/packaging/](../studio-native/packaging/) | Offline native guide, command index, exact per-run QA and hosted Ubuntu/Windows packaging. |
| [docs/](./), [docs/history/weightsmith-browser/](history/weightsmith-browser/) | Current guides, machine-readable QA and relocated historical browser documents. Historical notes are not current operating instructions. |
| [scripts/](../scripts/), [.github/workflows/](../.github/workflows/) | Actual root build/check helpers, source/history verification, local hand-off checks and hosted native/web jobs. |
| [weightsmith/](../weightsmith/) | Exact older browser snapshot with its separate frozen build/test entry and source ancestry. Not the canonical working tree. |
| Historical W8SMITH2- upload | [Pinned historic source identity](ARCHIVE-PROVENANCE.md#uploaded-source); redundant current-tree folder retired after functional integration. Agent configurations, logs and generated output remain historical, never active tooling. |
| [studio-native/tests/fixtures/](../studio-native/tests/fixtures/) | Checked-in synthetic native test fixtures; no archived application dependency. |

Root package/lock/toolchain configuration deliberately stays at root for both entry points. Existing native compile paths, schemas and unrelated archived source bytes stay unchanged; exactly 220 requested current historical paths are retired under pinned proof. The relocated historical notes have their original bodies, with only the modern provenance-link preface rebased. See [history index](history/weightsmith-browser/README.md) for exact relocation and use.

## Current browser guide and evidence

New to WeightLab? [Complete a first read-only inspection](FIRST-INSPECTION.md) with a tiny synthetic source fixture, and record what the application actually shows.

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
