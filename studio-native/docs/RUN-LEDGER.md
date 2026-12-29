# Native run ledger: how to interpret a result

This guide covers the native Studio in public WeightLab, not historical browser experiments. Launch **WeightLabStudio.exe** on Windows or **WeightLab Studio** on Ubuntu for the UI. Use **weightlab-studio.exe** (Windows) or **weightlab-studio** (Linux) for standard output. The application works locally; nothing here trains a model. In Studio, Ctrl+K → **Browse offline workflow guide** works before you load a model. Selecting an entry or copying its template never executes it. **Read guide** opens the bundled manual in a native offline reader. Relative links to other bundled articles and aggregate JSON receipts work; outside links and images are not fetched.

## Pick the evidence you need

| Question | Start here | What the result can establish |
|---|---|---|
| Where is a tensor or slot actually stored? | [Index catalog](INDEX-CATALOG.md), [Expert orbit](EXPERT-ORBIT.md), [Linked atlas](LINKED-ATLAS.md), [tensor focus](TENSOR-FOCUS.md) | Verified files can give exact shapes and byte locations. An index by itself gives only named membership. Neither is a signal-flow trace. |
| What happened in a previously recorded evaluation? | [Evidence Desk](EVIDENCE-DESK.md) and [observed routing](OBSERVED-ROUTING.md) | Reads existing measurements, provenance and controls. It does not replay inference. An interval that crosses zero is not evidence of an improvement. |
| How does an isolated trained expert respond now? | [Probe Lab](PROBE-LAB.md), [width study](WIDTH-STUDY.md), [routed operator](ROUTED-STUDY.md), [Kimi latent SiTU](KIMI-LATENT-SITU.md) | Fresh arithmetic on the specified hidden vectors, scoped to the supported expert/operator. A dimensional match does not establish semantic equivalence. |
| What happens to literal next-token predictions? | [First block](CAUSAL-BLOCK-REPLAY.md), [original 24-layer scores](WHOLE-TOKEN-SCORE.md), [controlled conditions](TOKEN-CONDITIONS.md), [fixed router offset](ROUTER-OFFSET.md) | First-block replay stops before the full model; whole-model modes compute target NLL for one pinned Granite model and a bounded sequence. Gains may reverse for a different target. No training, text generation or corpus quality claim. |
| Can I see measured routing change? | [Route field](ROUTE-FIELD.md) | The interactive 3D field compares *ordered routes from a fresh supported run*; empty cells are not probabilities. The recorded-report histogram is a separate view. |
| Can this source be transported without guessing? | [Exact contraction](EXACT-CHANNEL-FOLD.md), [transfer contracts](NO-TRAINING-TRANSFERS.md), [Kimi preflight](KIMI-EXPERT-PREFLIGHT.md) | Assessment is not staging. Look for the exact lineage/basis, operator, physical witnesses and explicit limitations. A Kimi metadata preflight never enables transfer. |
| What can create a new file? | [Bound export](GRANITE-EXPERT-EXPORT.md), [standalone interchange](EXPERT-INTERCHANGE.md), [shard combine](COMBINE-SHARDS.md), [router redirect](ROUTER-REDIRECT.md) | Review destination and protected ranges, when applicable. Writes use new destinations; a copied/rebound digest identifies bytes, not their behavioral quality. Synthetic acceptance proofs also write screenshots to a chosen directory. |

## Save the evidence from this run

1. Record the exact **source commit** or **package/executable SHA-256**, OS and version. A green predecessor run is not evidence for a new source head.
2. Record the operation, its input file digests and declared model/revision, the requested layer/slot/token IDs or vector-set digest, and whether this was a synthetic control, trained source, metadata-only input, or imported result. Keep paths, model bytes and report contents private.
3. Record the command’s exit status **and** receipt fields. All pipeline commands write JSON to standard output except native help/version and the visual/acceptance modes. A successful inspection can find **no valid plan**. For a new-file action also record the output digest, protected-byte coverage, and whether input bytes remained unchanged. Never infer model quality from check sums.
4. For a score include every arm, exposure/identity controls, target counts and signed differences. Keep per-token details local; mark absent observations unavailable rather than zero. A read-only score can be a real fresh calculation; a freshly opened archive can still be *old* evidence.
5. For a corrected UI record the actual input action, logical size and scale, rendered result, prior failure and exact-host checks. A local offscreen screenshot is not a physical monitor or clean machine.
6. Keep an **append-only record per actual run** with its limit and any failed/canceled controls. Studio does not silently log a user's filenames, prompts or vectors. Nothing below claims that every historical shell or GUI invocation was retained. Maintainers can run the offline acceptance audit below after changes; it emits an individual timestamped JSON receipt on stdout.

Example (read-only): `weightlab-studio --help --inspect` prints the syntax and scope without opening a display. From the installed package data directory, `weightlab-studio --inspect examples/Qwen2.5-0.5B-excerpt.safetensors` inspects the bundled layer 0 excerpt. Use `--workflow-guide --json` for the complete current executable directory, or [the packaged command reference](COMMANDS.md) for a printable copy. In PowerShell invoke the console binary as `.\weightlab-studio.exe` from its extracted directory. Relative guide paths below are in the package data directory, not your arbitrary working directory.

## Reviewed milestones and recorded sources

| Series | Evidence at the time | Important limits |
|---|---|---|
| Early Studio through M19 | [Original development notes](DEVELOPMENT.md), [package installation](INSTALLING.md), [Granite export](QA-GRANITE-EXPERT.json), [expert interchange](QA-EXPERT-INTERCHANGE.json), [router edits](QA-GRANITE-ROUTER.json) | Host-tested native packaging and protected bytes are separate from physical-PC testing. Joint router+expert reindex is not a router-only redirect. |
| M20–M28 | [Kimi index](QA-KIMI-CATALOG.json), [scoped finder](QA-CATALOG-FINDER.json), [imported routing](QA-OBSERVED-ROUTING.json), [focus](QA-TENSOR-FOCUS.json), [routed comparison](QA-GRANITE-ROUTED-STUDY.json), [nibbles/scales](QA-QUANT-LENS.json), [width bounds](QA-GRANITE-WIDTH-STUDY.json), [storage orbits](QA-EXPERT-ORBIT.json) | Index-only samples had no weight payload. NVFP4 decoding is a declared format, not a Kimi MXFP4 converter. |
| M29–M33 | [Causal first block](QA-GRANITE-CAUSAL-BLOCK.json), [full original scores](QA-GRANITE-TOKEN-SCORE.json), [token-condition study](QA-TOKEN-CONDITIONS.json), [route-field interpretation](ROUTE-FIELD.md), [T5 role coverage](QA-T5-DENSE.json) | Fresh runs are pinned-model controls. Verified desktop work areas do not certify other screen sizes. |
| M34–M38 | [Layer-major parity](QA-VERIFIED-FORWARD.json), [Kimi preflight](KIMI-EXPERT-PREFLIGHT.md), [linked atlas/source audit](QA-NATIVE-REACHABILITY.json), [router-offset experiment](QA-ROUTER-OFFSET.json), [exact-fold control](QA-EXACT-CHANNEL-FOLD.json) | The speed comparison is same-host. Kimi descriptor/slot locations are not verified raw donor bytes. The redundant 513-channel control was explicitly manufactured; the natural 512-channel source did not certify a reduction. |

No checklist, release or broad scientific acceptance is implied by this inventory. The first 19 milestones above are historical summaries, not an assertion that every early run has a machine-readable receipt.

### Offline help acceptance

At the M39 acceptance revision the native console directory listed 27 workflows: 23 directly dispatched commands plus four primary GUI/QA switches. The maintainer check compares each entry’s actual help, expects usage errors on missing arguments, confirms native action labels against the source, follows every local Markdown guide/receipt reference, and compares packaged text to the reviewed source byte-for-byte. It also actually inspects a model, assesses a proposed width, plans a transfer, exports and refuses an overwrite, round-trips interchange, and stages a reviewed synthetic router redirect while proving the original input digests unchanged. This is not a numerical rerun of all 27 workflows.

Run from the native source directory: `node tests/workflow-audit.mjs PATH_TO_CONSOLE --package PACKAGE_DATA_ROOT --fixtures PATH_TO_TEST_CONTROLS`. Save standard output in a fresh private JSON file. Linux native CI repeats it against the extracted .deb; both stock-consumer jobs verify the embedded command directory from the package. The Windows clean job also resolves every directory entry’s declared guide. Those checks only certify the exact run whose results you examined. Node is optional for maintainers, not a Studio or end-user package dependency.

Local acceptance at executable SHA-256 `40bec1af53bab4a162a93acf7baca935a99adc6dc51fc4a7701457894161e965`: all 27 native choices and their copied templates, three Qt offscreen scales, and actual pointer navigation into bundled JSON and back. The local staged package tree had 52 source-and-package text files and 143 resolvable local links. This Debian development host lacks package-database ownership metadata for its live Qt libraries, so no official local .deb or Windows result is inferred; use the exact hosted package gates.

Reader correction: a real 150% pointer-followed JSON receipt inherited Qt's blue hyperlink style. On the corrected run (executable SHA-256 `143c8de2cc2e42f074691c77a50d96d62a60127b7e22cd15292d38b501e82667`), the same crop contained zero pure-blue pixels versus 5,765 previously; those pixels were now the intended neutral body color. Markdown anchors are underlined teal. Native tests inspect actual text formats before navigation, after opening JSON, and after Back. No claim about untested system themes.

### Real OLMoE archive-only extension

The [OLMoE third-shard export](OLMOE-SHARD-EXPORT.md) is a new-file operation: two real weight endpoints and a separately verified router matrix on diagnostic vectors are not a whole-model evaluation. The workflow directory now lists 28 primary entries (24 directly dispatched commands). Keep the source revision, full **shard** digest, slot and archive receipt with each run; do not report a complete checkpoint digest or cross-model staging.

## Declared cross-family coordinates

[Projection Bench](COORDINATE-PROJECTION.md) is a fresh isolated mathematical calculation on two verified archives. Full source-FFN and cropped results are calculated separately. Even and odd coordinate maps are both prespecified, not selected or fitted for quality. A copyable report is not a derived checkpoint or evidence that an imported skill works.

[Fixed foreign token trial](FOREIGN-TOKEN-TRIAL.md) goes beyond the isolated Projection Bench. The native receiver computes all 24 causal blocks and every vocabulary logit on up to three explicit targets, including exact identity and no-exposure guards. Neither this result nor a lower NLL on one target establishes general utility, and neither branch is staged as a checkpoint.

The [preregistered 24-article cohort](FOREIGN-COHORT.md) is a fresh, potentially long CPU calculation on 72 known targets. Its fixed input ledger replays the prior first-24 article fingerprint and uses the next 24. It reports both prespecified maps, uses whole-article paired uncertainty, and does not filter unexposed articles or claim generalization.

On that preregistered cohort, neither even nor odd showed a clear benefit: both article-level paired intervals crossed zero. All 24 articles are in the displayed estimate, including 15 with no substitution exposure. This is a fresh from-original run, distinct from the older imported evidence.

[OLMoE shard cutaway](OLMOE-SHARD-CUTAWAY.md) is a fresh structural check. Index-only cells carry names and shard assignment; an explicit whole-shard check precedes all physical ranges. No generated routing traffic, inferred unseen weights or edit capability.

[Derived MOEX](DERIVED-EXPERT.md) is a new local file, not an edit to either source. Standalone payload verification and original-pair provenance replay have separate receipts. An isolated probe reconstructs the cropped operator from its saved words; it does not establish a useful cross-family basis.

[Kimi MXFP4 source storage](KIMI-MXFP4.md) differs from the metadata-only preflight and the NVFP4 Lens. It needs one pinned six-plane range, not the entire checkpoint, to compute actual coefficient magnitudes and inspect source nibbles. The two CLI outputs are read-only storage evidence, not inference results.

[Matched foreign router bench](FOREIGN-ROUTER-FACTORIAL.md) computes seven independent conditions from verified originals. Separate changing router policy from changing content at that policy. An illustrative difference is not evidence of generally effective transfer.

[Prespecified matched router cohort](ROUTER-COHORT-PROTOCOL.md) uses thirteen four-ID windows; seven model conditions run per article with fixed +ln(2). Compare each foreign map with the original under the same router policy.

[Matched-policy cohort results](QA-ROUTER-POLICY-COHORT.json): 13 predeclared articles, 39 known targets and 273 scores. All 13 separate runs matched the grouped implementation; native clipboard matched CLI. Adding +ln(2) raised exposure from 6 to 11 articles, but neither matched-offset interval excludes zero: even +0.08036 [−0.04513, +0.27295]; odd +0.10659 [−0.00487, +0.28114] nats. This is not a generally useful-transplant result.

[Read-only Kimi latent SiTU](KIMI-LATENT-SITU.md) computes the seven mathematical stage arrays from the authenticated original 17.5 MB group32 range. This is separate from [raw coefficient visualization](KIMI-MXFP4.md), v2/v3 expert interchange, or a model-quality experiment. It does not establish original runtime parity or cross-model grounding.

[GPT-NeoX atlas](NEOX-ATLAS.md) classifies explicit stored names, never an inferred inference graph or universal target layout.

[Welcome and source capability QA](WELCOME-WORKSPACE.md) checks native entry choices and exact source classes, including GGUF v2/v3. This is UI and file-type correctness, not a scientific quality run.

[MOEX v4](KIMI-MOEX-V4.md) writes exactly the original verified packed-source planes and an explicit SiTU contract; inspecting a pinned range, replaying originals and fresh mathematical probing are distinct operations. No conversion or target stage.

[Fixed unit-mix residual counterfactual](KIMI-UNIT-RESIDUAL.md) is a fresh original-byte mathematical calculation using actual shared layer adapters after explicit unit mixing, not token routing or additive contribution.

[Full atlas focus](CANVAS-FOCUS.md) is a native visual state operation, not a model execution. [Architecture coverage](ARCHITECTURE-COVERAGE.md) identifies observed independent descriptor/byte controls and a same-host index workload, not performance on a user's hardware or a universal accuracy estimate.

[Declared Kimi coordinate budgets](KIMI-RESIDUAL-BUDGET.md) compute fresh full external-map and physically restricted source responses against the same caller vectors. Both prespecified maps are reported; actual independent receiver response is separate. This is an unfavorable smaller-budget experiment, not evidence of a useful transplant.

[Two-slot source composition MOEX v6](KIMI-MOEX-V6.md): new source archive, both original selected range pins and exact parent replay; standalone stored validation; fresh caller-fixed pre-norm latent aggregation with a deliberately wrong separately normalized control. No training or target writes.

[Declared Kimi external wrapper MOEX v5](KIMI-MOEX-V5.md): write a new portable full-latent operator under the explicit prefix/spread map; inspect stored validity; independently replay every gathered original word; fresh stored mathematics. These are distinct operations. Standalone checksums do not prove original parent derivation, source-to-target semantics or quality.

[Full Kimi wrapper in a pinned Granite receiver](KIMI-WRAPPER-RECEIVER.md) is a fresh read-only four-condition natural-router study of a hypothetical single-slot response, not the original Kimi aggregate routing or a weight edit. Both parent maps are authentically replayed before any receiver scoring. Copied identity and before-exposure full-distribution controls must be exact.

[Physical scope decks](SCOPE-DECKS.md) show distinct stored scope families without inferred edges. No model run. The [recent finalized run ledger](RECENT-VERIFIED-RUNS.md) records exact independently accepted source and CI, corrections, controls and evidence boundaries; it does not reconstruct every historical invocation.

[Matched router policy for full Kimi wrappers](KIMI-WRAPPER-ROUTER.md) computes original, exact independent identity, two source maps under natural routing, original under fixed offset and both maps under the same fixed offset. Compare within matched policy; no natural/offset mismatch, training or stage.

- [Original Qwen3.6 and source compatibility](KIMI-QWEN36-COMPATIBILITY.md) separates source-byte inspection, fresh isolated original reference and exact mathematical non-equivalence. [Historical verified research/build runs](HISTORICAL-VERIFIED-RUNS.md), [recent finalized runs](RECENT-VERIFIED-RUNS.md) and the [declared native acceptance matrix](NATIVE-ACCEPTANCE-MATRIX.md) index retained real evidence, not fabricated incidental invocations or a universal score.
