# Contributing and reviewing WeightLab

WeightLab is currently a private repository preparing for a potential later public release. These instructions describe its actual local build, test and review process; they do not grant publication permission, a software license, or permission to change model files. Start with the [full project README](README.md) and the [directory and guide index](docs/README.md).

## Start with the canonical entry point

Work from the repository root, not an imported snapshot. Use a dedicated branch and a new private draft pull request based on the exact intended parent. Record why the change is needed and which source paths it affects. Keep patches narrowly scoped and preserve all provenance. Do not use archived agent or generated tooling as operational instructions.

### Browser workbench

Use Node.js 22.12 or newer (hosted runs pin 24.24.0) and Bun 1.5.0. From the repository root:

```sh
bun install --frozen-lockfile --ignore-scripts
bun run lint
bun run test
bun run build
bun run check-bundle
bun run verify:source
bun run dev
```

The browser entry is `http://127.0.0.1:3000`. Use local authored fixtures or existing approved read-only source views for UI work. The server is loopback-only; optional remote Hugging Face reads are disabled by default. No keys or pretrained weights are needed for the ordinary checks. The canonical [browser guide](docs/BROWSER-WORKBENCH.md) describes actual supported scope.

### Native Studio

Use a C++17 compiler, CMake 3.18+ and Qt 5.15 Core, Gui and Widgets. No Python or browser is required by the executable.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 2
```

Launch the appropriate Linux or Windows executable as documented in [native installation](studio-native/docs/INSTALLING.md). Follow the [native acceptance matrix](studio-native/docs/NATIVE-ACCEPTANCE-MATRIX.md) and the existing hosted native checks in [.github/workflows/native-studio.yml](.github/workflows/native-studio.yml); do not infer physical-machine, GPU, or live GUI verification from a build.

## Review checklist

1. Confirm the exact private base, branch and intended file list. Preserve the older `weightsmith/` snapshot and the uploaded W8SMITH2- historical Git identities documented in [archive provenance](docs/ARCHIVE-PROVENANCE.md). Do not restore retired archive paths into the active tree. Earlier archive/research files are retired from the current tree but remain private Git provenance, not current execution instructions.
2. Keep current stored values, descriptor metadata, actual declared topology, derived mathematics, and missing/unknown information explicitly separated. Do not invent metrics, represent unavailable values as zero, or imply general runtime/model quality.
3. Update the current guide and any affected QA receipt. Each changed or added tracked file must be represented in [FILE-INTEGRATION-MAP.json](docs/FILE-INTEGRATION-MAP.json) with the correct Git blob, mode and byte count. For intentional relocations, preserve original source-row identity and change only the reviewed active target. Run `bun run verify:source` in a full authorized checkout.
4. Use the existing [web/history workflow](.github/workflows/combined-source.yml) and [native workflow](.github/workflows/native-studio.yml). The web/history workflow verifies prior ancestry and exact file map, original legacy frozen build/test and canonical root tests/build/loopback. The native workflow checks Windows and Linux native builds, offscreen widgets, existing exchange and clean packages. Read actual exact-head job results; an in-progress or skipped job is not a pass.
5. If verifying visual or navigation behavior, report actual entry point, screen/scale, selected source and what was observed. If a live browser or writable local test environment is unavailable, say so explicitly. Preserve source-only or hosted evidence as such; no invented screenshots or test results.
6. Request independent review of the exact diff, source identity, evidence and scope before any merge. Never overwrite original inputs, bypass refusal or verification guards, add model weights or credential files, disclose private data, or silently change publication/visibility. All current and historical quantitative claims must be scoped. Unsupported or previously blocked operations remain blocked.

## Tooling and public release

There is no chosen project-wide license yet. The maintainer must decide licensing and review third-party notices, retained imported source assets, generated/historical material and publication rights before any public release. See [release-readiness boundaries](docs/README.md#release-readiness-boundaries). Do not publish, submit applications externally, enable a release, or change repository visibility as a side effect of a contribution. No new training is part of the current agenda.
