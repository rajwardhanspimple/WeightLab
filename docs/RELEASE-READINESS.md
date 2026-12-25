# Release-readiness checklist

WeightLab is private. This guide defines conditions to check before the maintainer explicitly authorizes a public source or binary release. It neither sets a project license nor grants distribution rights.

## Maintainable source and checks

- Start from the exact approved main commit. Confirm reviewed branches, correct provenance, a clean current tree and complete history verification. A source archive alone cannot verify retired historical entries: use a full authorized Git checkout for the [source map](FILE-INTEGRATION-MAP.json).
- Run the existing [web/history](../.github/workflows/combined-source.yml) and [native](../.github/workflows/native-studio.yml) workflows. Check exact head/merge commit, all five actual jobs and known limitations, not only a status badge. See [Contributing](../CONTRIBUTING.md) and [native installation](../studio-native/docs/INSTALLING.md).
- Verify actual supported entry points, including real user hardware where available. Do not claim a live GUI from source/policy tests or a hosted runner from a physical PC test.
- Keep synthetic evidence, stored-source evidence and derived numerical studies separate. No arbitrary-model inference, successful general expert transfer or universal accuracy is established.

## License and third-party obligations

- The project-wide license is not selected. Only the maintainer can approve a license after establishing authority for all applicable original contributor rights and source/assets. Apache-2.0 is a possible permissive choice for rights-cleared owned code because it includes explicit copyright and patent grants ([official license](https://www.apache.org/licenses/LICENSE-2.0.html)); it does not relicense separate upstream material.
- Retain the original terms/notices for all dependencies and retained material; the retired upstream Basalt patch and notice remain only in private history. Audit the exact frozen dependency graph on target platforms and actual distributed output; package metadata alone is not a completed redistribution review.
- Native uses dynamically linked Qt 5.15 components. Windows private previews include bundled DLLs and vendor license/package notices; before public binary distribution, verify corresponding source arrangements, replaceability, license and notice obligations for the exact Qt and other library versions under applicable [Qt open-source LGPL guidance](https://www.qt.io/development/open-source-lgpl-obligations). Linux package runtime dependencies have their own terms. Do not distribute until these obligations and all other rights are satisfied.

## Privacy and current-tree organization

The [archive provenance guide](ARCHIVE-PROVENANCE.md) records the exact previous/current distinction. Retired paths remain in the original private history. Complete appropriate historical content, workflow logs, archived application ZIP, binaries, media, generated materials and privacy review before changing visibility. Do not publish original research artifacts, private data, credentials, or unreviewed generated content. A current-tree cleanup and limited heuristic token scan do not establish that history is safe to disclose.

## Release preparation and usage

- Check that a reviewed commit has exact successful hosted gates. Current private GitHub Actions build artifacts are expiring previews, not durable releases.
- For a future authorized release, prepare an accurately versioned tag, source/license/third-party material, tested Windows x64 portable and Ubuntu amd64 package checksums and source provenance, scope limitations, and a concise changelog. Review the actual package contents; a successful clean CI install is not a license audit.
- Verify meaningful user feedback and adoption evidence. Stars, internal clones, contributor attribution, CI activity and PR totals do not establish independent product users.
- Any public source release, durable release, external contact or program application is a separate maintainer decision. Do not silently change repository visibility or use a private validation report as an external submission.

## Codex for Open Source application readiness

[OpenAI's Codex for Open Source program](https://openai.com/form/codex-for-oss/) considers maintainers of **active open-source projects** using signals such as meaningful usage, ecosystem importance and ongoing PR review, issue triage and releases. [Program details](https://developers.openai.com/community/codex-for-oss) and [terms](https://learn.chatgpt.com/docs/codex-for-oss-terms) are maintained by OpenAI; acceptance is not guaranteed. This repository is currently private and has **no project-wide license**, so documentation polish or a high PR count cannot make it eligible on its own. No application has been submitted here.

Before the maintainer describes WeightLab as open source or applies on that basis:

1. Choose whether to keep the prior no-copy/no-AI-use restriction or instead authorize an actual open-source license for rights-cleared material. A prohibition on copying, derivatives or AI use conflicts with an ordinary open-source grant; a public repository without a license is not automatically open source. Review third-party rights and the native binary obligations above before deciding.
2. Complete the private full-history, archived-media, workflow-log and dependency review above **before** any visibility change. Decide explicitly what code and assets may be published; the exact historical Git objects cannot be made safe by deleting only current-tree files.
3. If public release is authorized, provide tested source and binaries under clear terms, security/contact guidance, and usable contribution and release instructions. Keep the existing [contributor review checklist](../CONTRIBUTING.md) and [source/evidence index](README.md) accurate.
4. Show independently verifiable adoption or ecosystem importance and real maintainer work. [PRs](https://github.com/rajwardhanspimple/WeightLab/pulls) and [issues](https://github.com/rajwardhanspimple/WeightLab/issues) include open review branches and unresolved reports; do not count them as merged features, resolved defects, independent users or releases. Reconcile issue status with accepted changes before citing it.

Any license, public conversion, external application or claim of acceptance requires an explicit maintainer decision; this checklist grants none of them.
