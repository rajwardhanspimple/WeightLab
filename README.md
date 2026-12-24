# WeightLab

WeightLab contains a native desktop Studio, the original WeightSmith browser workbench, and the archived Basalt project. A separate W8SMITH2- snapshot is preserved under [`imports/W8SMITH2-/`](imports/W8SMITH2-/IMPORT_PROVENANCE.md). Choose the entry point you want; they are not three interchangeable runtimes.

| Start with | Use it for |
| --- | --- |
| [Native Studio](studio-native/README.md) · [Windows / Linux installation](studio-native/docs/INSTALLING.md) | Inspect actual stored model layers in Stack, Exploded and Layer views; inspect or export verified expert data under explicitly supported contracts. |
| [WeightSmith browser workbench](weightsmith/) · [original development notes](weightsmith/Development.md) | Run the original React/TypeScript and Three.js project locally. Its complete Git history and source tree are preserved. |
| [Basalt archive](archives/WeightLab-v2.6-Basalt.zip) · [runbook](docs/research/BASALT_RUNBOOK.md) | Reproduce the older WeightLab project from the extracted `WeightLab/` folder, including its evaluation tooling and fixtures. |

## Run native Studio

Install CMake 3.18+, a C++17 compiler and Qt 5.15 Core, Gui and Widgets. From this repository root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 2
```

On Linux with a single-config generator, run `./build/weightlab-studio`. On Windows with Visual Studio, run `build\Release\WeightLabStudio.exe` for the GUI or `build\Release\weightlab-studio.exe --help` for the console. With a single-config Windows generator the executables are directly under `build\`. If building locally, use the Qt DLLs/plugins from your matching SDK; the [private package instructions](studio-native/docs/INSTALLING.md) cover the bundled distribution.

Studio opens empty. Open your own file and choose **File scope** to see what can actually be inspected, exported, or verified. **Ctrl+K** opens the command picker. See [source capabilities](studio-native/docs/FILE-SCOPE.md), the [workflow guide](studio-native/docs/COMMANDS.md), and the [evidence ledger](studio-native/docs/RUN-LEDGER.md). No Python, browser runtime or pretrained weights are required for the native synthetic checks.

## Run WeightSmith in a browser

Install Bun 1.5.0. From the root:

```sh
cd weightsmith
bun install --frozen-lockfile --ignore-scripts
bun run lint
bun run build
bun test --timeout 60000
bun run dev --host 127.0.0.1
```

Visit **http://127.0.0.1:3000**. No API keys are needed for the build or synthetic tests. This checkout preserves the original project, including its historical development notes. Do not treat the browser project's simulated metrics, file formats or examples as independently verified native results.

## Historical and scientific evidence

- The [archive checksum](archives/SHA256SUMS.txt), [original Basalt notebook](notebooks/WeightLab-Basalt.ipynb) and historical research files are unchanged.
- Read the [consolidation record](docs/REPOSITORY-INTEGRATION.md) for source identities, test scope and exclusions. Private CI packages are not a public release.
- The [predeclared matched router-policy study](studio-native/docs/QA-ROUTER-POLICY-COHORT.json) did not show a reliable improvement on its 13 short article windows. It does not establish a general expert translator, cross-model skill transfer or model quality.

## Architecture and convergence

[The C4 diagram and convergence map](docs/architecture/CONVERGENCE.md) distinguish the archived TypeScript/Rust application, the native Studio now on `main`, and the isolated W8SMITH2- snapshot. The Basalt archive remains unexpanded and its application license is still unresolved.
