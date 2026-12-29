# Source archive provenance and current-tree retirement

WeightLab's active source is the canonical browser `src/` and native `studio-native/` entry points. The original WeightSmith repository and its `weightsmith/` snapshot remain intact. The later W8SMITH2- upload is no longer duplicated in the active tree after functional integration and documented source preservation. This is **current-tree organization, not historical data sanitization**.

## Exact retired paths

| Prior location | Count | Bytes | Historical proof |
| --- | ---: | ---: | --- |
| `imports/W8SMITH2-/` | 217 | 14,852,163 | Pinned integrated historical commit `f9c2708392b0bb87b2ddbc4180305db6a2528b2a`, uploaded subtree `73d966559cc7adab56b966a9ed680553a4f3f228`. |
| `notebooks/WeightLab-Basalt.ipynb` | 1 | 20,247 | Same historical commit, Git blob `5b2f78bd262ad5111376f085a3a20e4d147452e6`; the ZIP was retired from the current tree and remains in Git history accessible through public WeightLab. |
| `public/assets/aistudio/` | 2 | 142,738 | Exact formerly promoted blobs in independently accepted commit `dddc925c654ed84e6fb35e275010a23710029e8a` and identical original uploaded blobs. No active source imports of those files were found (the historical context note retains a reference). |
| **Total retired from current tree** | **220** | **15,015,148** | Sorted path/Git blob/mode/length SHA-256 `5d082e756820efe7ccebbb59b00f22bb377e81c369b615c519c965e0a3af7e8a`. |
| `archives/`, `docs/research/`, `scripts/research/basalt/` | 18 | 1,229,788 | Original files in pinned commit `f9c2708392b0bb87b2ddbc4180305db6a2528b2a`, separately sorted historical path/blob/mode/size SHA-256 `d8ce3b6a02e659595716ae9ccfa8e5ba19470d596a196e4f4afe13f2015357e3`. |
| **Total after research retirement** | **238** | **16,244,936** | Current-tree-only retirements; all 238 original blobs are checked against the pinned historical tree. |

## Uploaded source

The original uploaded W8SMITH2- source repository commit `cd2e394dbc881d590cda6f65f9d68e6823a30f84` remains untouched. Its 216 tracked source blobs and the import provenance file were retained as the exact historical 217-entry snapshot in WeightLab. All 99 uploaded runtime source paths have current mapped active targets in the canonical workbench. Original snapshots were reconciled during the independently reviewed functional integration, not merely copied into folders; historical-only generated artifacts and agent materials are not active application dependencies.

The [source map](FILE-INTEGRATION-MAP.json) retains the original per-file identity and overlap decisions. Version 2 distinguishes **current tracked paths**, **retired historical paths**, and **active versus retired promotion targets**. The verifier requires a full Git history checkout; it checks the exact historical commit trees, ancestry, path, mode, byte length and Git blob for every retired entry, and every current tracked file. Missing history, changed bytes, restored retired paths or unaccounted current paths cause refusal. No original repository, historical Git ref, or source history is deleted or rewritten.

## Retired research and fixtures

The earlier research ZIP, its checksum, two research guides, and 14 research scripts were added in historical commit [`b108ac4`](https://github.com/rajwardhanspimple/WeightLab/commit/b108ac47e05e2a01934203a237169ca3432c6684). The ZIP contains `WeightLab/notebooks/WeightLab-Basalt.ipynb`, matching the former current notebook SHA-256 `f99a30e4fb76954173a033b019f808988aae5a47d74c0fa1f926fc458dc9a951` (20,247 bytes). All 18 research paths are retired from the current tree, but the exact prior Git blobs and archive remain in Git history accessible through public WeightLab. The 21 native regression files were retired from the current tree. CI reads only the pinned test data from commit `33530f185f80a80d6980f55b48e0b59c0b004e12` with [prepare-controls.sh](../studio-native/tests/prepare-controls.sh). These controls stay separate from the [Qwen excerpt](QWEN.md) shipped with the apps.

## Publication boundary

This reorganization does not make prior commits private from anyone who can read repository history. GitHub explains that [deleted files remain in Git history](https://docs.github.com/en/repositories/working-with-files/managing-files/deleting-files-in-a-repository), and that [Actions history and logs become visible on conversion from private to public](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility). WeightLab is now public, so retained history and previously recorded workflow material may already be accessible. Historical generated/agent records, media, archived binaries, notes, full Git history, workflow logs, and third-party rights require separate review. The [current original-source license scope](../LICENSING.md) does not grant new rights over retired archives or sanitize history; no history rewrite or privacy/rights clearance is implied. See [release readiness](RELEASE-READINESS.md).
