# Contributors & contributing

WeightLab is public. Thanks to everyone who has helped build, test and review the project.

## Contributors

GitHub currently attributes repository commits to:

- [@rajwardhanspimple](https://github.com/rajwardhanspimple) — project maintainer and primary contributor.
- [@ragestar9](https://github.com/ragestar9) — contributor account recorded in Git history.
- `devin-ai-integration[bot]` — automated engineering contribution recorded in Git history.

See the [live GitHub contributors graph](https://github.com/rajwardhanspimple/WeightLab/graphs/contributors) and [pull requests](https://github.com/rajwardhanspimple/WeightLab/pulls) for evolving attribution. A commit attribution is not automatically a separate maintainer role or evidence of independent product users. These credits do not alter copyright ownership or third-party licensing.

## How to contribute

- Report a reproducible problem or propose a focused improvement in an issue. Include source revision, expected versus observed behavior, and the smallest appropriate synthetic fixture or evidence. Never attach credentials, sensitive data, or pretrained model weights.
- Create a focused branch and pull request; explain what changed, why, exact checks performed and what remains unverified. Keep historical provenance intact and do not restore retired archive material.
- Build and test using the [project quickstart](README.md), [browser workbench guide](docs/BROWSER-WORKBENCH.md), or [native installation and development guides](studio-native/docs/INSTALLING.md). The [documentation index](docs/README.md) identifies the relevant source and test entry points.

## Review checklist

- Distinguish original storage, metadata, declared execution topology, mathematical results and missing/unknown information. Do not invent metrics, imply general model quality or bypass existing verification/refusal guards.
- Update affected documentation and exact evidence. Add every changed/new tracked file to the [source identity map](docs/FILE-INTEGRATION-MAP.json) and verify it with the existing `bun run verify:source` check from a full authorized Git checkout; preserve original historical identities.
- Check exact-head [web/history](.github/workflows/combined-source.yml) and [native Windows/Linux](.github/workflows/native-studio.yml) jobs, including clean package checks. A build or static rendering result is not a current live GUI, physical hardware or universal accuracy result.
- Request independent review before merging. Do not overwrite original inputs, change publication settings, add protected source/model material, or change existing denied operation paths. No new training is part of the current agenda.

## License

Original project-owned source is licensed under [Apache-2.0](LICENSE) within the [license scope](LICENSING.md). Submit only work you have authority to contribute under those terms and preserve separately applicable upstream licenses/notices. Historical archives, third-party material and model/data rights are separate. See [release readiness](docs/RELEASE-READINESS.md) before any maintained binary release or external program application.
