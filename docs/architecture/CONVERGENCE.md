# WeightLab convergence map

WeightLab `main` is private and now contains a runnable native C++/Qt Studio and the original WeightSmith browser workbench as separate applications. The verified v2.6 React/TypeScript/Rust application remains in `archives/WeightLab-v2.6-Basalt.zip`, not as expanded source. An unchanged W8SMITH2- tracked-file snapshot is also preserved under `imports/W8SMITH2-/`; it is not a functional integration. [The diagram](weightlab-architecture.svg) shows these boundaries; its [editable source](weightlab-architecture.puml) is C4-PlantUML. Do not interpret a diagram edge as proof of a merged branch or a working cross-architecture transfer.

## What belongs where

| Concern | W8SMITH2- | WeightLab v2.6 archive | Convergence rule |
| --- | --- | --- | --- |
| Checkpoint codecs and streaming | `src/core/` | `src/core/checkpoints/` | Compare behavior and fixtures; retain the host-neutral archive boundary. |
| Expert evaluation, router and strategy | `src/core/` | `src/core/moe/`, `src/core/evaluation/`, `src/features/moe/` | Move only tested capabilities missing from the archive; protect router bytes unless a separate authorized operation changes them. |
| MOEX and expert portability | `src/core/moexCodec.ts` and extractor UI | `src/core/portability/`, `src/features/expert-lab/` | Preserve exact shape, axes, IDs, encoding sidecars, source integrity and target readback. Reject unsupported cross-width transfers rather than claiming quality. |
| Architecture and 3D views | `src/components/` | `src/features/visualization/`, `src/core/visualization/` | Separate observed tensor topology and exact byte addressing from inferred geometry and presentation LOD. |
| App and platform boundaries | Flat app, Express server | `src/app/`, `src/platform/`, `server/`, Rust crate | Keep UI in TypeScript/React, core host-neutral, server/Node out of browser imports. |
| Native Studio | Not in this repository | `studio-native/` on `main` | Build and package the native application independently; do not silently copy it into the archived browser app. |

The file-name comparison is not a feature parity proof: W8SMITH2- and archived WeightLab have many same-name files with different contents. Audit a concrete missing behavior and its tests before migrating it. Source and binary layouts must be validated with synthetic fixtures and independently authorized local inputs. Never present visual completeness, an approximate 3D layout, or a successful file load as measured 99–100% model-quality accuracy.

## Safe integration sequence

1. Confirm ownership and permission for inherited app/Rust material and choose explicit distribution terms. The archived `LICENSE_STATUS.md` identifies a release gate; do not publish expanded source or builds until it is resolved. Keep the repository private while assessing restrictions on copying and AI use.
2. Verify the archive against `archives/SHA256SUMS.txt`, inspect Git history for private binaries, and restore the expanded application in a focused source PR without changing the existing research notebook. The [restoration issue](https://github.com/rajwardhanspimple/WeightLab/issues/67) tracks the gate.
3. Run the archive's `npm ci --ignore-scripts && npm run verify` (typecheck, deterministic tests, distribution, build, bundle) and offline browser smoke checks. Review native Studio's CI and its own gates separately from archived app checks.
4. Port one missing W8SMITH2- capability per semantic layer with a failing synthetic regression first. Validate exact byte/readback properties separately from actual held-out model outcomes. Keep new documentation explicitly no-training after every substantive run.
5. After rights clearance and integration review, land each meaningful dependency-ordered PR only once. Native Studio is now on `main`; do not create artificial PRs merely to reach a count.

No model weights, raw private traces, checkpoint exports, or deployment credentials belong in the repository. Optional remote Hub reads remain opt-in; ordinary local inspection and editing are not training.
