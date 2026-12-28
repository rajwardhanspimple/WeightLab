# Tied embedding declarations and stored tensor evidence

**Scope:** a read-only architecture reference and proposed inspection acceptance criteria. This is not a new WeightLab feature or a checkpoint validation result.

## Why a separate output tensor may be absent

A model configuration can declare that its token embedding and output embedding are tied. This is a statement about the model design, not a list of independently stored tensors.

The [upstream SafeTensors shared-tensor guide](https://huggingface.co/docs/safetensors/torch_shared_tensors) explains that a model serializer may retain a single name for a buffer with multiple logical names. A separate name can therefore be absent from the serialized tensor list even when the model defines that logical parameter. The format does not itself establish arbitrary runtime aliases.

When reading a physical atlas or shard inventory, keep these questions separate:

- **Declared:** does matching publisher configuration explicitly declare tying? If the configuration is absent, malformed, or not established as belonging to this artifact, the declaration is unknown.
- **Observed:** which names, shapes, dtypes, and ranges are actually present in opened headers? Each independently observed descriptor remains separate. An index-only entry identifies a declared shard location, not a locally observed storage range.
- **Runtime:** does the loaded model actually share a parameter? Configuration, missing names, matching shapes, and even equal numerical values do not independently establish runtime aliasing.

If a separate output descriptor is not visible, do not conclude either that the checkpoint is corrupt or that a second tensor has been observed. In a partial checkpoint it may simply be outside the available sources. For an unrecognized naming scheme, keep the physical role unclassified instead of guessing the logical partner.

## Verified publisher declarations

The following are values read from publisher configuration files on 2026-12-27 (UTC), not tests of any model's implementation or tensor payload.

| Publisher configuration | Declared `tie_word_embeddings` |
|---|---|
| [SmolLM2-135M, config at 28e66ca](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/28e66ca6931668447a3bac213f23d990ad3b0e2b/config.json) | `true` |
| [SmolLM3-3B, config at 988f1dd](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/988f1dde6bd2a36e3e7f45777a36507ea004fe22/config.json) | `true` |
| [OLMoE-1B-7B-0924-Instruct, current published config](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct/blob/main/config.json) | `false` |

These examples are useful positive and negative declaration controls. They are not measurements of which tensor names or values appear in a particular shard. Do not apply the declaration from one checkpoint or model variant to another.

WeightLab's existing [architecture coverage](../studio-native/docs/ARCHITECTURE-COVERAGE.md) documents physical descriptor evidence, including SmolLM2. Its [run-capture guide](RUN-CAPTURE.md) separately describes aliases recorded by that capture mechanism. Neither makes a publisher configuration alone evidence of runtime sharing.

## Proposed metadata-only inspection acceptance criteria

The following cases specify expected user-visible evidence for a future ordinary checkpoint inspector. They can be evaluated using authored small configuration and header records, without model parameter payloads or execution. The names in the cases are illustrative roles, not a universal naming convention.

| Authored input | Expected evidence |
|---|---|
| Matching known-family configuration declares tying; one input-embedding descriptor is observed and a separate output descriptor is not observed. | Show the explicit declaration and exactly one observed storage record. Label the output storage as not separately observed; do not create a second descriptor, range, or graph edge. |
| Same declaration, but two separate named descriptors are observed. | Retain both physical records and the declaration. Do not automatically deduplicate or assert a contradiction: a serialization layout does not establish runtime aliasing. |
| Matching configuration explicitly declares no tying. | Report that declaration; if a role is not observed, leave its storage availability unestablished. |
| Configuration omitted, invalid, from another artifact, or role mapping unrecognized. | Use unknown/unclassified evidence as appropriate. Keep the independently observed storage inventory and counts unchanged. |
| Output name appears only in an index for an unopened shard. | Report index-only membership separately from local header observations; do not invent its shape, dtype, or byte range. |

Completion requires each case to preserve the original physical inventory and accurately separate the declared and observed facts. It does not require inference, inspection of tensor payloads, an alias resolver for every architecture, or any modification to model files.

Return to the [architecture and evidence index](ARCHITECTURE-EVIDENCE-INDEX.md).
