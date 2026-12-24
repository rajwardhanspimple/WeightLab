# Actual original Qwen3.6 slot reference and exact source-operator non-equivalence witness

This is explicitly the original official **Qwen/Qwen3.6-35B-A3B** publisher revision **345d467b117d1fd5eda9b879a5988de9ae5f47a7**, with text hidden width2048, 512 inner channels, 256 experts, top8 and 40 text layers. Official [pinned repository](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7) declares BF16 SiLU. Neither whole shard nor complete Qwen checkpoint was retrieved/verified. Actual pinned upstream [Transformers expert and router implementation](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L929-L986) shows axes [expert, 2F, H], gate first/up second, [expert, H, F] down, full softmax then selected top-eight renormalization. Our original reference math uses FP64 and deterministic lower-slot tie in a diagnostic, not actual runtime casts/ties or real tokens.

## Local fixed original evidence

Both worker and independent reviewer fetched the same exact immutable bounded publisher HTTP206 ranges separately. One fixed L0/E0 expert ordinal chosen before payload/outcomes; all L0 router rows are separate original stored reference. Supply a local directory with these exact files:

- config.json and model.safetensors.index.json (publisher exact pinned metadata).
- 00001-raw-header.json and 00002-raw-header.json (raw JSON excluding the initial 8-byte SafeTensors prefix, exact pinned bytes).
- gate_up_slot0.bin: shard01 absolute [1084230432,1088424736), 4,194,304 BF16 bytes.
- down_slot0.bin: shard02 absolute [371536,2468688), 2,097,152 BF16 bytes.
- router_all.bin: shard02 absolute [537242448,538291024), 1,048,576 BF16 bytes.

Only 7,340,032 original payload bytes. Native receipts independently check every pinned file, both headers and exact ranges/shapes with distinct provenance. No full-shard identity asserted, no fake v2 target binding or staging. Original gate/up halves and down retain exact stored orientation. The actual original isolated E0 function on explicit width2048 vectors is computed regardless of diagnostic E0 selection; router full logits/softmax and top8 renormalized weights are distinct, not whole mixture or token traffic.

## Exact ray and budget controls

Both declared Kimi maps fix original external axis0 as the first input and output. Using the pinned Kimi original v4 and shared original BF16 adapters (see [source](KIMI-UNIT-RESIDUAL.md)), test positive ray x=t e0, output coordinate0, before any proof outcome, no coordinate search.

For any finite bias-free standard same-coordinate SwiGLU expert, each output along this ray is a finite sum of terms t² c_i sigmoid(a_i t) with zero-slope contributions zero. If positive-slope leading sum is nonzero it diverges quadratically, otherwise the exponentially vanishing tail gives zero. It cannot approach a finite **nonzero** limit.

Original Kimi SiTU gate saturates to 4 for positive exact slope and 0 otherwise; up to signed 25 or0. Compute all original BF16 down-column and MXFP4 gate/up exact signed dyadic slope signs (integer limbs, no floating-point sign guess). The exact mixed limit is signed100/0. Expand the original output numerator using W2, original gamma and up row0 in exact dyadic arithmetic. Fixed divisor3584 and epsilon1e-5 yield finite strictly positive normalization denominator. If exact numerator nonzero, this fixed same-coordinate wrapper cannot be globally equal to *any finite bias-free standard SwiGLU expert in ideal real arithmetic*. If numerator zero, ray inconclusive. This is not a claim about biased/additional operators, arbitrary basis maps, approximate finite-domain fitting, quality or useful transfer.

Both full external Kimi H2048 maps use all 3584 latent and3072 FFN dimensions; exact original coordinate injection/readback. Separately restrict latent to2048 and FFN to512; omitted original axes zero and original norm denominator remains3584. Both maps retained, no fitting/training/winner. The real Qwen isolated output on the same literal input vectors is a separate, unaligned reference, not a quality metric.

## Native operations

Ctrl+K → **Inspect original Qwen3.6 source evidence**, **Probe original Qwen3.6 isolated slot and router**. Open pinned Kimi v4 for **Compare Kimi budgets to original Qwen3.6 slot**, authenticating original Kimi and both Qwen physical ranges. Actual chart and precise values, Qwen source details and exact dyadic ray receipt separately available, full Copy JSON. No source/target writes.

```text
weightlab-studio --inspect-qwen36-source QWEN_EVIDENCE_DIRECTORY
weightlab-studio --probe-qwen36-source QWEN_EVIDENCE_DIRECTORY VECTORS.json
weightlab-studio --study-kimi-qwen36-budget CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin QWEN_EVIDENCE_DIRECTORY VECTORS.json
```

No Python runtime/implementation, no full checkpoint fetching inside Studio, no actual original model execution, no learned basis or general quality.

The mathematical router reports both the full diagnostic rank and selected-top-eight rank (null if not selected), with an explicit eighth/ninth boundary-tie indicator. The zero hidden vector has all equal logits: lower-slot selection is only this deterministic reference, never claimed to be original runtime tie order. A separate constructed original router-row input checks positive slot0 activation, not actual token traffic or a chosen Kimi comparison vector.

## Independent actual checks

[QA receipt](QA-KIMI-QWEN36.json) records alternate six width2048 probes, separate source-only constructed router-row control and complete exact original-range witness. Independent source arithmetic checked 61,440 output coordinates, 9,216 original-Qwen intermediate values, 1,792 full router logits/probabilities, and 56 top-eight rows. The maximum absolute output difference was 4.27e-14. Both smaller source budgets were highly lossy (relative L2 ≈0.978–1.295). The predetermined ray numerator is exactly 4064628331375 × 2^-43 (positive), and limiting latent sum of squares exactly 521536908125 × 2^-14. Its separately rounded finite nonzero limit is about 0.00490323233438. Both maps therefore reject exact global same-coordinate finite bias-free standard SwiGLU equivalence, as stated above; no learned-basis or approximate quality conclusion follows.

Actual reviewer 200% source-only receipt, positive isolated router probe, budget result, nested original and exact proof windows all passed complete Copy, exact source range/values, visible compact rank rows and selection retention. Seven individually altered original pinned files and empty directory were refused. Three native synthetic scales each produced 76 capture screenshots.
