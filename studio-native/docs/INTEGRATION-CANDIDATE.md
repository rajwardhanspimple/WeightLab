# Native Studio integration review

This is a single private review target for bringing the completed source stack to `main`. **It is not merged, tagged or released by creating this candidate.** Do not count this integration wrapper as another implementation milestone.

## Exact source and scope

- Main baseline: [`b108ac47e05e2a01934203a237169ca3432c6684`](https://github.com/rajwardhanspimple/WeightLab/commit/b108ac47e05e2a01934203a237169ca3432c6684).
- Candidate implementation: [`f1cfc921f31927613db8f9e539ffdddd1b6be069`](https://github.com/rajwardhanspimple/WeightLab/commit/f1cfc921f31927613db8f9e539ffdddd1b6be069), ending at [#34](https://github.com/rajwardhanspimple/WeightLab/pull/34).
- [Direct source comparison](https://github.com/rajwardhanspimple/WeightLab/compare/b108ac47e05e2a01934203a237169ca3432c6684...f1cfc921f31927613db8f9e539ffdddd1b6be069): 28 commits ahead, zero behind; all 24 individual PR heads in the table are present in that ancestry. Upstream `main` is the merge base. All 87 cumulative file changes were additions: the native Studio tree and its verification workflow. Original archives, existing models, legacy notebooks and scripts were not changed by the implementation. This wrapper separately adds this guide and updates the repository landing page.
- Git tree identities on the pinned implementation: `studio-native` = `7d69dc1a08cd18c4924ff509ddae432ccb9ba482`; `.github/workflows/native-studio.yml` blob = `93fcb30a5c3488feb03525d79144dc2550de25fc`. The wrapper adds **documentation only** to the native tree; it does not alter reviewed C++/CI sources.

## How to review

1. Run the [development checks](DEVELOPMENT.md), then follow the [private package guide](INSTALLING.md). The app opens empty. Synthetic packaged fixtures are labeled; there are no pretrained weights in the distribution.
2. Check [the final implementation run](https://github.com/rajwardhanspimple/WeightLab/actions/runs/51441868882) and the **current wrapper PR's own run**. Require all four: native Linux, native Windows, clean Ubuntu package consumer and clean Win32 package consumer. A successful build or an uploaded file alone is insufficient. CI packages currently expire after 14 days; a durable release is a separate owner decision.
3. Review [index-only Kimi evidence](INDEX-CATALOG.md), [two trained Granite expert extractions](GRANITE-EXPERT-EXPORT.md), [exact MOEX interoperability](EXPERT-INTERCHANGE.md), [the imported evaluation](EVIDENCE-DESK.md) and [the narrow no-training transfer contracts](NO-TRAINING-TRANSFERS.md). Verify provenance and limits rather than treating all outputs as model-quality scores.
4. Before any release: review licensing/notices, the required version, both final package digests, installation guidance and distribution audience. This PR does not request publication of pretrained weights, unsigned binaries to a public audience, or automatic merging of the stacked PRs.

## Reviewed source lineage

The SHA column records each PR’s head when this integration comparison was made. It identifies source, not a claim that every historical job passed. Recent checks: [#32](https://github.com/rajwardhanspimple/WeightLab/actions/runs/51439512342) and [#33](https://github.com/rajwardhanspimple/WeightLab/actions/runs/51440762662) were successful; use the live #34 and wrapper runs for later heads.

| PR | Scope | Source |
|---|---|---|
| [#5](https://github.com/rajwardhanspimple/WeightLab/pull/5) | Native WeightLab Studio: C++ desktop atlas and verified MOEX v2 foundation | [`96b191486b`](https://github.com/rajwardhanspimple/WeightLab/commit/96b191486b0c01118cd4ff2dabf4e86003ff7129) |
| [#6](https://github.com/rajwardhanspimple/WeightLab/pull/6) | Native Studio: verify Linux and Windows builds and synthetic UI proofs in CI | [`827a3e51fc`](https://github.com/rajwardhanspimple/WeightLab/commit/827a3e51fc96f203ac94356cf53841711efa81e3) |
| [#8](https://github.com/rajwardhanspimple/WeightLab/pull/8) | Native Studio: preserve no-overwrite export across Windows file handles | [`f6674e66c0`](https://github.com/rajwardhanspimple/WeightLab/commit/f6674e66c02faf66c2b8e6340dee1fbdbc9bb4c6) |
| [#9](https://github.com/rajwardhanspimple/WeightLab/pull/9) | Native Studio: evidence-labelled architecture roles and navigable layer atlas | [`83a9613d73`](https://github.com/rajwardhanspimple/WeightLab/commit/83a9613d7317cb8cfd0cbc0d2439344a2c5d4c9e) |
| [#11](https://github.com/rajwardhanspimple/WeightLab/pull/11) | Native Studio: review and stage witnessed expert-slot clones without training | [`827644ce11`](https://github.com/rajwardhanspimple/WeightLab/commit/827644ce118fe6b44b23eb672f010c7d91ba99a0) |
| [#12](https://github.com/rajwardhanspimple/WeightLab/pull/12) | Native Studio: fit compact desktop work areas at 125% scaling | [`15fe89f306`](https://github.com/rajwardhanspimple/WeightLab/commit/15fe89f3064188f4c25cec64116ac792830e04de) |
| [#14](https://github.com/rajwardhanspimple/WeightLab/pull/14) | Native Studio: inspect materialized sharded checkpoints with per-shard sample provenance | [`5d39ea2a11`](https://github.com/rajwardhanspimple/WeightLab/commit/5d39ea2a113c60f0b9bd62fd82fe1e13d3e85f12) |
| [#15](https://github.com/rajwardhanspimple/WeightLab/pull/15) | Native Studio: browse later layers with lazy, independently paged tensor rows | [`26d77fbd63`](https://github.com/rajwardhanspimple/WeightLab/commit/26d77fbd636b45a9082f353b6fbcbfeb4c3261da) |
| [#16](https://github.com/rajwardhanspimple/WeightLab/pull/16) | Native Transfer Lab: translate witnessed MOEX projections across finite float formats | [`ff2569995b`](https://github.com/rajwardhanspimple/WeightLab/commit/ff2569995b381176393b70e52a93f2991dd591d2) |
| [#17](https://github.com/rajwardhanspimple/WeightLab/pull/17) | Package the native desktop app for Windows x64 and Ubuntu, with fresh consumer smoke tests | [`a1f45413f6`](https://github.com/rajwardhanspimple/WeightLab/commit/a1f45413f6b2d6a17e7803f9f4b16021215ddcbc) |
| [#18](https://github.com/rajwardhanspimple/WeightLab/pull/18) | Native 3D atlas: unfold real layers into banks with adjustable role separation | [`4c24f2789c`](https://github.com/rajwardhanspimple/WeightLab/commit/4c24f2789c64f98ae74ca05748396be7362cccda) |
| [#19](https://github.com/rajwardhanspimple/WeightLab/pull/19) | Native MOEX: map provably neutral expert channels to a witnessed smaller or wider derivative | [`8864740350`](https://github.com/rajwardhanspimple/WeightLab/commit/886474035032573805bf973d034ec1f7ad4bbc28) |
| [#21](https://github.com/rajwardhanspimple/WeightLab/pull/21) | Native atlas: reject masked-out 3D hits at every zoom level | [`819612168f`](https://github.com/rajwardhanspimple/WeightLab/commit/819612168fc6b1195fbe81641aacd3d6abd44f94) |
| [#22](https://github.com/rajwardhanspimple/WeightLab/pull/22) | Native Router Lab: exchange two bound experts and their actual router rows together | [`b65dec7393`](https://github.com/rajwardhanspimple/WeightLab/commit/b65dec739376af07e2c5be26d6f089de58ac83d8) |
| [#23](https://github.com/rajwardhanspimple/WeightLab/pull/23) | Native atlas: separate encoder/decoder namespaces and identify public Granite expert roles | [`4aec770da5`](https://github.com/rajwardhanspimple/WeightLab/commit/4aec770da593756bc20d0fe6065aa485bced0b24) |
| [#24](https://github.com/rajwardhanspimple/WeightLab/pull/24) | Native MOEX: export actual pretrained IBM Granite routed experts from fused storage | [`39ee87a4e5`](https://github.com/rajwardhanspimple/WeightLab/commit/39ee87a4e55bfe459c002c23c112d435ffecf0d1) |
| [#25](https://github.com/rajwardhanspimple/WeightLab/pull/25) | Studio: native evidence desk for paired expert-evaluation reports | [`4b1dda805f`](https://github.com/rajwardhanspimple/WeightLab/commit/4b1dda805fd0cbac1a3b56b4ada835d66fd520fe) |
| [#27](https://github.com/rajwardhanspimple/WeightLab/pull/27) | Studio: combine local shards to a new single-file checkpoint and verify every tensor | [`4a69dcb4df`](https://github.com/rajwardhanspimple/WeightLab/commit/4a69dcb4df83a34bd00ba13120a502cbc9b21549) |
| [#29](https://github.com/rajwardhanspimple/WeightLab/pull/29) | Evidence Desk: verify reported point gains against their arm scores | [`8c0a927acb`](https://github.com/rajwardhanspimple/WeightLab/commit/8c0a927acbe8e71593f1344af3d6245bdae371e9) |
| [#30](https://github.com/rajwardhanspimple/WeightLab/pull/30) | Studio: measured isolated expert responses, with a native coordinate explorer | [`926a45eace`](https://github.com/rajwardhanspimple/WeightLab/commit/926a45eaceb142f17f3174d894963a05062dbb2e) |
| [#31](https://github.com/rajwardhanspimple/WeightLab/pull/31) | Router Lab: deliberately redirect traffic without moving expert weights | [`b728e6d847`](https://github.com/rajwardhanspimple/WeightLab/commit/b728e6d847424f3a7e4cab8cbabbc43d63ecd81a) |
| [#32](https://github.com/rajwardhanspimple/WeightLab/pull/32) | Studio UX: searchable actions, above-fold results and honest expert response scales | [`61f950ed41`](https://github.com/rajwardhanspimple/WeightLab/commit/61f950ed4148d797d899c3ebabc8e08d89274c5b) |
| [#33](https://github.com/rajwardhanspimple/WeightLab/pull/33) | Studio: inspect massive shard indexes without opening checkpoint weights | [`2a97c39ede`](https://github.com/rajwardhanspimple/WeightLab/commit/2a97c39edea16e3593c82ffeb7ec9c21464b0304) |
| [#34](https://github.com/rajwardhanspimple/WeightLab/pull/34) | Studio: lossless verified expert interchange with standard SafeTensors | [`f1cfc921f3`](https://github.com/rajwardhanspimple/WeightLab/commit/f1cfc921f31927613db8f9e539ffdddd1b6be069) |

## What this does not establish

This is not a general Kimi-to-small-model transplant. Only the documented file, numeric, witness and limited width/router contracts are supported. Index membership is not proof of loaded weights. Two trained experts, a pinned dense decoder and synthetic fixtures are not a universal accuracy benchmark. CI does not establish physical-display behavior, Windows signing, every Linux distribution, long production soak time or whole-model utility. No skills, inference advantage or improvement was inferred from copying bytes.
