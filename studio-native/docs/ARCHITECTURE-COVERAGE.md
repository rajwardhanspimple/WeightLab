# Observed architecture and format coverage

These are concrete independent original-file controls since the native foundation. They do **not** estimate accuracy on arbitrary unseen architectures or assert inference support. Tensor state is physical storage, not a runnable graph; unknown roles, external ranges, and fused or quantized representations remain explicit.

| Local verified source | Observed independent descriptor/control scope |
|---|---|
| EleutherAI Pythia-14m (GPT-NeoX) | 76/76 exact role/scope/ordinal tuples, 1,216 original F16 prefix values, six distinct language blocks, actual native Stack, Exploded and Layer selection. Before the GPT-NeoX correction only 2/76 full role/scope/ordinal tuples were resolved. |
| Google T5-small | 132 exact stored descriptors / 2,112 actual F32 samples; 24 known feedforward projections, six encoder and six decoder scopes. |
| Google FLAN-T5-small | 190 actual original descriptors, 3,040 F32 samples, 48 explicit gated FFN projections; 8 encoder and 8 decoder blocks, separate global output. |
| SmolLM2-135M | 272 original and repacked BF16 descriptors; all original/repack payloads matched and 8,704 prefix values were independently checked across the two layouts. |
| Granite-1B-MoE Instruct | 218 actual original descriptors, 24 layers, 98 role blocks; physical packed selection and source-byte receipts. |
| AllenAI OLMoE official third shard | 875 actual stored tensors, four complete layers. Cutaway: 3,072 relevant role names, 835 physical resident and 2,237 index-only. No complete checkpoint assertion. |
| llama.cpp TinyStories Q4_0 GGUF v3 | 57 exact descriptors, six layers: 43 Q4_0, 13 F32, one Q8_0; 208 F32 prefix values and 704 raw encoded bytes independently checked. Quantized sample is raw, not decoded coefficient. |
| Kimi K3.1-Pro original index | 497,340 exact name/shard/architecture tuples; 494,592 explicit packed/scale grammar matches. Raw file offsets generally unknown without materialized data. Only specifically authenticated ranges support byte inspection. |

## Index efficiency

Independent same-host serial ABBA across the original Kimi index compared the older M20 name catalog with the actual Pythia-corrected M51 build. Old 20.013 and 29.800 s (mean 24.906 s), current 5.952 and 5.643 s (mean 5.798 s), observed 4.30× speedup. Shared-host load varied; this is neither a physical-PC performance promise nor a general memory benchmark. The sampled peak RSS was about 245,894 → 239,546 KiB. All 497,340 complete semantic tuples and the role census stayed identical. No per-architecture inference claim.

Exact original identifiers, artifact verification and stage contracts are in [GPT-NeoX](NEOX-ATLAS.md), [OLMoE shard coverage](OLMOE-SHARD-CUTAWAY.md), and the [run ledger](RUN-LEDGER.md); see current corresponding evidence receipts under docs. Public model accessions are tested local inputs, not package content.

Full atlas focus: [native review](CANVAS-FOCUS.md).

### Current full-canvas integrated control

The exact corrected canvas-focus executable was independently exercised against **1,435/1,435** full stored descriptor tuples across eight materialized layouts: original plus split SmolLM2 (544), Granite Instruct plus two-shard Base (436), T5 dense (132), FLAN-T5 gated (190), GPT-NeoX (76), and actual GGUF (57). Every independently parsed name, shape, dtype, storage file/range, role, scope and ordinal matched; **22,256 exact decoded scalar prefixes plus 704 raw encoded GGUF bytes**. The original and repacked layouts are separate storage controls, not separate model families. Current pinned OLMoE original shard cutaway additionally checks 3,072 role rows (835 resident / 2,237 index-only) and 1,024 router rows (256 resident / 768 unknown), including the actual split L11/E41 boundary. Kimi original catalog membership/role census unchanged; exact unchanged core index parser from M51. No broader accuracy estimate.

The current [physical scope-deck control](SCOPE-DECKS.md) independently checked actual T5 and gated FLAN all 13/17 physical original groups in both wide and compact Stack and Exploded, with every original role slab retained and same-ordinal encoder/decoder selected-layer isolation. A 136-group mixed-scope stress preserves every source membership in bounded groups without combining families. This is added visual geometry evidence, not a new inference or universal accuracy result.
