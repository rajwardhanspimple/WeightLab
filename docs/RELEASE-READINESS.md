# Release-readiness checklist

WeightLab is public. Original project-owned source is licensed under [Apache-2.0](../LICENSE) within the [documented scope](../LICENSING.md). [Preview 2](https://github.com/rajwardhanspimple/WeightLab/releases/tag/v0.1.0-preview.2) and [Preview 1](https://github.com/rajwardhanspimple/WeightLab/releases/tag/v0.1.0-preview.1) are public binary prereleases. The source license and the existence of preview packages do not establish complete third-party rights clearance or program acceptance.

## Maintainable source and checks

- Start from the exact approved main commit. Confirm reviewed branches, provenance, clean current tree and complete history verification. A source archive alone cannot verify retired historical entries; use a full authorized Git checkout for the [source map](FILE-INTEGRATION-MAP.json).
- Run the existing [web/history](../.github/workflows/combined-source.yml) and [native](../.github/workflows/native-studio.yml) workflows. Check exact head/merge commit, actual jobs and known limitations, not only a status badge. See [contributors and contribution guidelines](../CONTRIBUTING.md) and [native installation](../studio-native/docs/INSTALLING.md).
- The existing `check-bundle` step also measures all emitted CSS, including deferred stylesheets, as the sum of individual level-9 gzip sizes. The 20 KiB workbench CSS guard is based on the approximately 17.75 kB of gzip CSS reported by Vite at verified main `4723ee7d` ([web build](https://github.com/rajwardhanspimple/WeightLab/actions/runs/52155001286)); Vite and the exact gate may use different compression settings. The workbench retains its 670 KiB JS limit. The separate Explore chunk adds at most 8 KiB JS and 4 KiB CSS, with its JS counted toward the existing first-load limit. This is an asset-size regression check, not observed startup traffic, rendering speed, or memory use.
- Verify actual supported entry points, including real user hardware where available. Do not claim a live GUI from static rendering/policy checks, or hardware verification from hosted runners.
- Keep synthetic, stored-source and derived numerical evidence separate. No arbitrary model inference, successful general expert transfer or universal accuracy is established.

## License and third-party obligations

- [LICENSE](../LICENSE), [NOTICE](../NOTICE) and [LICENSING.md](../LICENSING.md) define the original project source grant and exclusions. This does not license separate upstream materials, historical archives, publisher models, datasets or fixture payloads.
- Retain original upstream terms/notices for dependencies and retained source materials. The retired upstream Basalt notice remains in history; audit exact frozen dependency graph and actual distributed output. Package metadata alone is not a completed redistribution review.
- Native uses dynamically linked Qt 5.15 components. Windows CI previews include bundled DLLs and vendor license/package notices; for each actual public or proposed binary package, verify corresponding source arrangements, replaceability, license and notice obligations for the exact libraries under applicable [Qt LGPL guidance](https://www.qt.io/development/open-source-lgpl-obligations). Linux runtime dependencies retain their own terms. The source license does not by itself clear binary redistribution.

## Privacy and current-tree organization

The [archive provenance guide](ARCHIVE-PROVENANCE.md) records exact historical/current distinctions. Public WeightLab exposes historical Git references and may expose earlier workflow logs and artifacts. Retired paths remain in history; limited heuristic token scans and current-tree cleanup do not establish historical content, media, generated material, archive or privacy clearance. Do not redistribute original research payloads, private data, credentials or unreviewed generated content; separately review historical exposure and upstream rights.

## Release preparation and usage

For Preview 3 and later, create an empty prerelease draft with the intended tag. Wait for the web, native and ARM64 push workflows to pass on the same main commit. Push a tag such as `v0.1.0-preview.3` at that commit. [Stage verified release downloads](../.github/workflows/stage-preview.yml) checks the commit, CI results and native digests before attaching the browser HTML, Windows ZIP, Ubuntu packages and SHA-256 manifest. Review the draft and independently check its downloads before publishing. Confirm release freshness after publication.

- Public [Preview 2](https://github.com/rajwardhanspimple/WeightLab/releases/tag/v0.1.0-preview.2) is tagged at [`1ec3a0e1d4`](https://github.com/rajwardhanspimple/WeightLab/commit/1ec3a0e1d40e0ecbb01b5b884b9b284a5a9520db), with a Windows x64 portable ZIP, Ubuntu 24.04 amd64 DEB and [SHA-256 sums](https://github.com/rajwardhanspimple/WeightLab/releases/download/v0.1.0-preview.2/SHA256SUMS.txt). Earlier [Preview 1](https://github.com/rajwardhanspimple/WeightLab/releases/tag/v0.1.0-preview.1) has a different Windows MSI. Do not treat open branches, a newer source commit, or an unlisted platform as part of those previews.
- Review the exact shipped assets against their checksums and intended source revision. Independently confirm install or extraction, launch and removal on supported systems, and review matching third-party material before stronger release or redistribution claims. Green hosted CI and expiring CI artifacts are separate from final-package, rights and privacy verification.
- For a future authorized release, retain that provenance and support scope alongside the exact version tag, published package checksums, third-party materials and a concise changelog.
- Verify meaningful user feedback and adoption evidence. Stars, internal clones, contribution attribution, CI activity and PR totals are not independent user evidence.

## Open-source program readiness

[OpenAI Codex for Open Source](https://openai.com/form/codex-for-oss/) requests a public profile and repository plus maintainer/project information. Its [program guidance](https://developers.openai.com/community/codex-for-oss) and [terms](https://learn.chatgpt.com/docs/codex-for-oss-terms) describe an active open-source project and discretionary selection. Public visibility and a scoped Apache-2.0 source license are useful prerequisites, not a guarantee of acceptance. Actual adoption, complete rights/privacy review and independent release-package verification remain separate matters. Do not create or inflate usage; no application has been submitted here. An external application, binary release, outreach or visibility change requires its own maintainer decision.

## Stable 0.1.0 review

The [hosted browser app](https://rajwardhanspimple.github.io/WeightLab/WeightLab.html) can be tested before the release. Use the [site checks](SITE.md) and [independent user test](https://github.com/rajwardhanspimple/WeightLab/issues/212). Record what a tester actually did, where they stopped, and whether the saved change survived reopening. Resolve blocking findings and verify the final build.

Create a draft for `v0.1.0` with prerelease disabled and the exact main commit as its target. Run **Stage verified release downloads** on main with that tag. It checks all three successful builds from that commit, the matching empty draft, package architectures and checksums. It attaches the four downloads and their SHA-256 manifest without creating a tag or publishing. Independently inspect the staged files, notices and platform checks against the requirements above before publishing. Keep the draft unpublished if validation is incomplete. After publication, confirm the tag resolves to the tested commit and rerun release freshness.
