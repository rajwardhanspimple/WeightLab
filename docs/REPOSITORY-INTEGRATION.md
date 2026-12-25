# Repository consolidation

WeightLab is the destination. The source repository is not a submodule or an external runtime dependency. Its existing branch is not renamed or deleted. This integration makes no repository public, publishes no release and chooses no new license.

## Immutable inputs

- Original WeightLab default branch: `b108ac47e05e2a01934203a237169ca3432c6684`. The Basalt source ZIP, research, scripts and notebook were present in that historical tree, then retired from the current tree.
- Original private `rajwardhanspimple/Weightsmith`: signed root `6ea0e478c96adc56ce2a9131d2684032d5ea46f2`, source tip `dc61aca461f2e727113e69ced4e399df7cca5cdf`, source tree `305ac5706e51e06622272097333a03b86366b27d`. All 66 original files, modes and blob IDs appear unchanged under [weightsmith/](../weightsmith/); the original signed commit and source tip are Git ancestors, not a snapshot-only copy. The original repository has no tags or releases at the recorded snapshot.
- Prior integration draft `fbab605ba737e6f6d7f73b5accbf3141de80c1e0` retained the reviewed native snapshot through #43. [Original review ledger](../studio-native/docs/INTEGRATION-CANDIDATE.md).
- New Studio baseline includes #66 `12fb1429522e71cffd63a1937b922bd86575de49`, the outcome-free protocol `4498543dc5bc3e11f2fa6779f76ebf98bf91d07b`, and completed cohort source `476c5aadfc6bba587850ebcab3abc4b265948012`. The protocol tip includes all the other contemporary native feature-branch tips; the draft's separate ancestry is retained too.
- Joint history anchor: `4bfcc32759be83686d476e830da63938129bf292`. Its three parents are the prior integration draft, completed cohort, and original WeightSmith tip. The next integration commit adds only the remaining source-capability work, repository entry points, documentation and checks. PR counts are not inflated by this wrapper.

## Verify the union

```sh
git merge-base --is-ancestor dc61aca461f2e727113e69ced4e399df7cca5cdf HEAD
git merge-base --is-ancestor 4498543dc5bc3e11f2fa6779f76ebf98bf91d07b HEAD
git merge-base --is-ancestor fbab605ba737e6f6d7f73b5accbf3141de80c1e0 HEAD
git rev-parse 4bfcc32759be83686d476e830da63938129bf292:weightsmith
```

The last command must return `305ac5706e51e06622272097333a03b86366b27d`. Checking the immutable join keeps this proof valid even after future intentional web edits. No branch-by-branch squash/rebase is needed or implied.

## Entry points and evidence

[Root build/run instructions](../README.md). The native and web applications build independently; neither compiles or launches the other. The desktop tests run the actual Qt entry on Linux and Windows and install/launch the CI packages on clean consumer runners. The browser gate uses Bun 1.5.0, the original frozen lockfile, static type check, original tests, Vite production build and loopback HTTP entry. These checks are separate from real-human physical desktop or GPU performance tests.

The [native cohort QA](../studio-native/docs/QA-ROUTER-POLICY-COHORT.json) records 13 independent article replays / 273 scores and an identical native UI clipboard. Both prespecified matched-offset intervals included zero. [File scope](../studio-native/docs/FILE-SCOPE.md) describes what each available file is and what it cannot establish. Recovered publications, pretrained weights, customer files, personal tokens and build directories have not been added. Time-limited CI previews are not durable release assets.

## Concurrent main update preserved

During review, the destination main branch advanced independently to `cbdfe1979b9fa270794649ce209efda6150b23b9`. Its sole change from the recorded original baseline was the separate top-level `imports/` tree `dfe78c021388660dd6b632fdec61bae136f6682e`. This integration retains that commit as a Git ancestor and carries the existing tree untouched. It does not fetch from, modify or verify that separate project.
