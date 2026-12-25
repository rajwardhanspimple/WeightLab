# Release-readiness checklist

WeightLab is public. Original project-owned source is licensed under [Apache-2.0](../LICENSE) within the [documented scope](../LICENSING.md). Public source and a source license do not mean a durable binary release, complete third-party rights clearance or program acceptance.

## Maintainable source and checks

- Start from the exact approved main commit. Confirm reviewed branches, provenance, clean current tree and complete history verification. A source archive alone cannot verify retired historical entries; use a full authorized Git checkout for the [source map](FILE-INTEGRATION-MAP.json).
- Run the existing [web/history](../.github/workflows/combined-source.yml) and [native](../.github/workflows/native-studio.yml) workflows. Check exact head/merge commit, actual jobs and known limitations, not only a status badge. See [contributors and contribution guidelines](../CONTRIBUTING.md) and [native installation](../studio-native/docs/INSTALLING.md).
- Verify actual supported entry points, including real user hardware where available. Do not claim a live GUI from static rendering/policy checks, or hardware verification from hosted runners.
- Keep synthetic, stored-source and derived numerical evidence separate. No arbitrary model inference, successful general expert transfer or universal accuracy is established.

## License and third-party obligations

- [LICENSE](../LICENSE), [NOTICE](../NOTICE) and [LICENSING.md](../LICENSING.md) define the original project source grant and exclusions. This does not license separate upstream materials, historical archives, publisher models, datasets or fixture payloads.
- Retain original upstream terms/notices for dependencies and retained source materials. The retired upstream Basalt notice remains in history; audit exact frozen dependency graph and actual distributed output. Package metadata alone is not a completed redistribution review.
- Native uses dynamically linked Qt 5.15 components. Windows CI previews include bundled DLLs and vendor license/package notices; before a maintained public binary release, verify corresponding source arrangements, replaceability, license and notice obligations for the exact libraries under applicable [Qt LGPL guidance](https://www.qt.io/development/open-source-lgpl-obligations). Linux runtime dependencies retain their own terms. No new binary distribution is cleared by this source-license change.

## Privacy and current-tree organization

The [archive provenance guide](ARCHIVE-PROVENANCE.md) records exact historical/current distinctions. Public WeightLab exposes historical Git references and may expose earlier workflow logs and artifacts. Retired paths remain in history; limited heuristic token scans and current-tree cleanup do not establish historical content, media, generated material, archive or privacy clearance. Do not redistribute original research payloads, private data, credentials or unreviewed generated content; separately review historical exposure and upstream rights.

## Release preparation and usage

- Current GitHub Actions artifacts are expiring CI previews, not maintained releases. A green run is not a license or privacy audit.
- Before a future authorized release, prepare an accurately versioned tag, source-license and complete third-party material, actual Windows/Linux packages with checksums and provenance, scope limitations, and a concise changelog. Review the actual package contents and supported environments.
- Verify meaningful user feedback and adoption evidence. Stars, internal clones, contribution attribution, CI activity and PR totals are not independent user evidence.

## Open-source program readiness

[OpenAI Codex for Open Source](https://openai.com/form/codex-for-oss/) requests a public profile and repository plus maintainer/project information. Its [program guidance](https://developers.openai.com/community/codex-for-oss) and [terms](https://learn.chatgpt.com/docs/codex-for-oss-terms) describe an active open-source project and discretionary selection. Public visibility and a scoped Apache-2.0 source license are useful prerequisites, not a guarantee of acceptance. Actual adoption, complete rights/privacy review and durable release evidence remain separate matters. Do not create or inflate usage; no application has been submitted here. An external application, binary release, outreach or visibility change requires its own maintainer decision.
