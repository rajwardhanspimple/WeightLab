# Licensing

WeightLab is a public repository. The maintainer has chosen the **Apache License, Version 2.0** for the original, project-owned WeightLab software in the active source tree. The [LICENSE](LICENSE) contains the full Apache-2.0 terms, with the maintainer's copyright identification in its Appendix; [NOTICE](NOTICE) identifies the original work. The grant permits use, copying, modification and distribution under its terms, including commercial use and the license's express patent provisions. The previous no-copy/no-AI-use restriction is not part of this Apache-2.0 grant.

## Scope of the project grant

- Original project-owned application source in the active browser workbench and native Studio, including the project-owned incorporated browser source, original build/configuration and maintenance scripts, schemas, and original project-authored documentation and test code, is covered by Apache-2.0.
- The retained byte-identical historical source snapshot under `weightsmith/`, historical browser records under `docs/history/`, and material retired from the current tree or retained only in historical Git revisions are **not** included in this new grant. Their existing provenance and applicable rights remain unchanged.
- Model/checkpoint/expert payloads, external datasets, publisher model material, and the historical native test data are not licensed by this project grant. The original project-owned source code of test/fixture generators is separate from their data outputs. No license to unknown or external model weights, derived model data, or training data is implied.
- Third-party code, dependencies, assets, quoted source material, trademarks and other externally governed content continue under their own applicable terms. Apache-2.0 applies only to rights the maintainer can grant; it does not relicense third-party contributions or override upstream notices.

## Qwen attention excerpt

The [Qwen2.5-0.5B excerpt](docs/QWEN.md) retains its upstream Apache-2.0 license, Copyright 2024 Alibaba Cloud. The excerpt contains only the indicated BF16 attention slices.

## Dependencies and binary previews

The browser application uses separately licensed npm dependencies declared in [package.json](package.json) and the frozen lockfile. The npm package remains marked private to prevent unintended registry publication; this setting does not describe GitHub repository visibility. Native Studio links Qt 5.15 dynamically on desktop and Qt 6.8.3 on [Android](studio-native/android/README.md). The Android codec engine uses QuickJS under the MIT license. Qt and distributed runtime libraries have separate terms. See the [Qt LGPL obligations](https://www.qt.io/development/open-source-lgpl-obligations). Existing CI package notices and exact hosted test results do not establish complete binary redistribution compliance. The exact dependency and runtime notices, corresponding-source arrangements, replaceability and other applicable obligations require separate verification before a maintained binary release.

Git history and previously recorded artifacts remain subject to their original rights and privacy concerns. Current-tree cleanup or this source license does not sanitize history, license upstream archives, authorize distribution of models or replace a third-party rights review. See [archive provenance](docs/ARCHIVE-PROVENANCE.md) and [release readiness](docs/RELEASE-READINESS.md). No durable binary release or external program application is authorized by this license announcement alone.
