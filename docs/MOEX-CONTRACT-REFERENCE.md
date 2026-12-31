# MOEX representation and compatibility reference (metadata only)

WeightLab's long-term research question is whether a generalized interchange can represent different original expert operators and help assess an approximate transfer into a separately verified receiver. **A documented representation is not executable compatibility.** No single archive format establishes that an arbitrary receiver shares the original function, hidden coordinates, routing semantics, or downstream usefulness.

The browser [expert evidence explorer](EXPERT-COMPATIBILITY-EVIDENCE.md) now includes a MOEX representation reference for the six existing archive contracts. Choose a documented version and a historical source/reference identity; an unknown version, unsupported source context or missing receiver evidence stays unknown/not established. The view does not open a file, parse a container, create a new format, estimate missing weights, convert any representation, execute a model or alter/export/stage an expert. It has no target-operation or file authority.

## Distinct observed contracts

| Existing representation | What its documentation establishes | What it does not establish |
| --- | --- | --- |
| Browser MOEX v1 | [EXPX archive metadata schema](../schemas/moex.schema.json), [browser workbench boundary](BROWSER-WORKBENCH.md). | Schema fields and declarations do not independently establish original source authenticity, complete coverage or a native v2–v6 binding. |
| Native MOEX v2 | [Original/source archive and narrow existing scopes](../studio-native/README.md), [standalone interchange](../studio-native/docs/EXPERT-INTERCHANGE.md), [pinned Granite prior evidence](../studio-native/docs/GRANITE-EXPERT-EXPORT.md), [OLMoE archive-only profile](../studio-native/docs/OLMOE-SHARD-EXPORT.md). | Archive integrity, verified original provenance and preexisting narrowly witnessed same-basis binding are distinct. The OLMoE archive-only profile stays archive-only. No arbitrary foreign-model compatibility. |
| Native MOEX v3 | [Declared cropped coordinate derivative](../studio-native/docs/DERIVED-EXPERT.md). | Matching derived storage is not original-parent replay or behavioral utility; no target authority. |
| Native MOEX v4 | [Pinned isolated original Kimi latent source](../studio-native/docs/KIMI-MOEX-V4.md). | Surrounding residual adapter/router interface is absent. Not an ordinary standard SwiGLU receiver or entire donor. |
| Native MOEX v5 | [Full original inner source operator with declared external interface](../studio-native/docs/KIMI-MOEX-V5.md). | Internal dimensions are not shrunk; external dimensions do not establish a shared learned basis. Standalone integrity does not itself establish parent replay or compatible execution. |
| Native MOEX v6 | [Pinned two-slot source mathematical composition](../studio-native/docs/KIMI-MOEX-V6.md), with common post-aggregate normalization. | No observed original token routing, complete model, compatible smaller receiver or target binding follows from the source-only evidence. |

This classification documents what the existing WeightLab source and prior reviewed receipts say; it does not expand any supported reader, writer, validator, model operation, router or stage scope. Browser v1 and native v2–v6 cannot be assumed interchangeable, and version equality is not a sufficient condition for the same model or operator.

## Separate evidence boundaries

The reference keeps eight distinct dimensions instead of reducing compatibility to a green badge:

1. Representation identity: documented version/profile, or unknown.
2. Source identity and scope: exact publisher and historical revision when actually cited; the active file is never authenticated by this view.
3. Physical integrity: known roles and own source byte/shape evidence versus declarations or missing ranges.
4. Provenance: an internally consistent archive differs from independent replay of an original source or derived artifact.
5. Operator/interface correspondence: external/inner coordinates, operator and normalization semantics, and routing context are distinct evidence; a shape match alone proves nothing about usefulness.
6. Receiver execution: separate actual runtime evidence would be necessary; **not established** by this reference, including when an archived mathematical pair is available.
7. Independent usefulness: related saved observations may be shown as historical diagnostics, preserving unfavorable, inconclusive and unexposed outcomes; no new result or broad skill evidence.
8. Rights: source and distribution rights are not inferred from an available archive or its representation.

Under the current no-training agenda, these are evidence definitions and limitations, not a procedure for model fitting or conversion. Unknown models, unsupported operators, incomplete original source evidence and unverified receiver behavior must remain explicitly unknown. An architecture-independent interchange representation is a design goal; arbitrary architecture-to-architecture executable transfer has **not** been established by WeightLab. See the [primary literature and current empirical limits](EXPERT-COMPATIBILITY-EVIDENCE.md).

## Implementation and checks

The [display-only reference catalog and policy](../src/core/evidence/moexContractReference.ts) classify only exact local selector strings, use no archive parser or model callbacks and attach related archived studies without implying format compatibility. The [read-only reference UI](../src/components/experts/MoexContractReference.tsx) is inside the expert evidence explorer, with no file input or write/export action. [Static tests](../tests/browser/formats/moexContractReference.test.ts) check every cited source documentation Git blob, all six representation identities, unknown and mismatched cases, related evidence boundaries, 180 known reference/source/receiver combinations, and static React rendering. Existing hosted source/history, browser build/test and native/clean-package gates apply. No current live GUI, new transfer, or actual target model execution is verified by those tests.
