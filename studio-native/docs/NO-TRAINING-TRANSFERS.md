# What “no training” means in the native Transfer Lab

This tool moves **already represented expert data**. It does not learn a basis, predict model quality, run inference, or decide which expert should replace another. The file you opened is never modified. Only a **new**, explicitly named checkpoint can be staged after reviewing a permitted plan.

## Supported contracts

| Incoming MOEX → target | Requirement | Operation |
| --- | --- | --- |
| Same file | Identical bound file digest and source identity; original archived slot must match the target witness | Exact expert bytes |
| Repacked derivative | Declares the original checkpoint SHA; named source slot agrees byte-for-byte; same profile, route, shape and precision | Exact expert bytes in split or stacked layout |
| Floating-point derivative | Same lineage and routing checks; declares original checkpoint SHA; every converted role must exactly reproduce the existing source slot in the target encoding | Deterministic F32 ↔ F16 ↔ BF16 conversion, including each directed pair |

For the three contracts above, the checkpoint name and revision, basis digest, layer number, expert IDs, top-k, hidden/intermediate dimensions, router contract and SwiGLU profile must agree. Equal tensor shapes alone do not satisfy these checks. The supported graph has explicit gate, up and down projections; quantized sidecars are only admitted under the existing exact, narrow NVFP4 dialect. A different hidden-space basis, a genuinely foreign expert, profile mismatch, quantization conversion, insertion/deletion, different hidden dimensions or an unverified router is blocked. This is not a general large-model-to-small-model translator.

## Numeric path

1. Verify the archive manifest, all input chunks, and the target's full-file SHA against its binding. Read the selected target slot's true ranges and the source slot's target-side witness from the target header.
2. Read finite source scalars in bounded chunks; interpret little-endian IEEE F32, F16 or BF16. Convert to the target type using round-to-nearest, ties-to-even. Preserve signed zero. Subnormals can round to zero; overflow to infinity is refused, not clamped. Never reinterpret BF16 bytes as F16. No training, scaling, normalization or quantization calibration occurs.
3. For each role, **require the converted donor bytes to match that role in the existing target-side source slot**. Recording a parent SHA or manually writing a binding cannot substitute for the actual witness. Verify roles, logical shapes and bounded sizes (≤32 MiB per projection in *both* encodings). The target file must be single-file SafeTensors ≤4 GiB.
4. Review destination ranges, old/new digests, planned and protected byte counts, precision pair, number of scalars rounded and maximum absolute scalar error. These are **weight-space** errors, not output, perplexity, quality or safety measurements. The native dialog marks this a numeric conversion rather than an exact byte plan.
5. Stage only to a new path. The program revalidates both inputs, converts through the same bounded algorithm, reopens the temporary copy, checks all protected ranges, header, destination projections and final digest, then refuses to replace any intervening destination. The router, every non-target tensor and both inputs stay byte-for-byte unchanged. Copy the updated binding JSON from the receipt if you need to inspect/export the new copy.

### Reproduce without a display

    weightlab-studio --plan-transfer studio-native/tests/fixtures/checkpoint-format/small-e0.moex studio-native/tests/fixtures/checkpoint-format/derived.safetensors studio-native/tests/fixtures/checkpoint-format/derived.binding.json 2

Run from the repository root or use absolute paths. This command **never writes an output model**. Exit 0 is an allowed operation, not a model-quality verdict; exit 3 reports incompatible verified inputs and exit 1 reports invalid input or I/O. Staging is deliberate in the native UI. The integrated self-test includes whole-file output oracles across all six mixed precision directions, finite overflow refusal, mismatched witness, original hash protection and rounding boundary cases. All transfer fixtures in these tests are synthetic.

If two models have different hidden dimensions, nontrivial active intermediate channels, or different latent bases, an arbitrary reshape, zero padding or a routing patch cannot establish semantic compatibility. Do not label such operations as no-training equivalence. A separate operator mapping, controlled router policy and held-out behavioral evaluation would be required for any stronger claim.

## Exact neutral-channel width bridge (unchanged precision)

The fourth, separate contract handles **intermediate** width only. Hidden width and basis, SwiGLU profile, checkpoint/revision, router and expert IDs still must agree; a derivative must declare the donor's exact checkpoint SHA and reproduce the mapped donor in its existing source slot. Shape alone never authorizes a transfer. The shrink and pad directions each work at unchanged F32, F16 or BF16. Quantized/fused/bias-bearing, simultaneous precision conversion, arbitrary reordering, or foreign architectures are not accepted.

For the validated bias-free expert `y = D (SiLU(Gx) ⊙ Ux)`, intermediate channel `i` contributes zero in real arithmetic if **any one** condition holds:

- Every scalar in gate row `G[i,:]` is signed or unsigned zero, or
- Every scalar in up row `U[i,:]` is signed or unsigned zero, or
- Every scalar in down column `D[:,i]` is signed or unsigned zero.

A down **row** is not a down column. A merely small value is not zero. The planner scans exact stored scalar words and never uses a tolerance or magnitude pruning. To shrink `n` to `m`, the planner first removes provably inert channels, highest eligible source index first. If more removals are needed, it can also coalesce disjoint duplicate input-row pairs with provably exact down sums. Survivors stay in their original order. With neither sufficient inert channels nor certified duplicate pairs, no stage is allowed. To expand, it appends all-positive-zero channels in all three projections; nothing is learned or filled with guessed values. Limits are 16,384 intermediate channels and 32 MiB per projection in both layouts.

The preview JSON gives `intermediateMapping.destinationToSource` (null = all-zero padding) and an evidence list per dropped source channel. Each resulting target-side donor projection must match its independently encoded witness byte-for-byte. Staging changes only the requested destination slot; it does not resize the original model. Reopen the copy with its updated binding and **Export expert .moex** to get a verified MOEX v2 archive at the target width.

**Evidence:** six synthetic combinations, 8→5 and 8→10 in F32/F16/BF16, independently reconstructed all three complete output ranges; every other file byte and the router stayed unchanged. Re-export produced an archive with the mapped target width. Independent forward evaluation decodes the actual before/after weights and compares six output coordinates for 24 finite input vectors in every case. This narrow algebraic property assumes finite intermediate arithmetic, does not prove identical floating-point reduction across inference kernels, and makes no promise about whole-model quality, routing policy or unrelated donor/target models. The tested 8→5 source has distinct gate-row, up-row, and down-column witnesses; changing zeros to finite nonzero magnitudes is refused.

## Router Lab: explicit slot relabeling

The Transfer Lab contracts above do **not** modify the router. Router Lab is a separate opt-in edit: exchange the complete weights of two existing routed expert slots, including their graph-bound scale sidecars, and exchange the *corresponding rows* of the bound softmax router. Neither the router alone nor the experts alone are relabeled. Nothing is sent over a network and the original file stays untouched. This is not router training or routing a foreign expert into a different hidden basis.

1. Open your single-file bound checkpoint and load its matching binding. Choose **Exchange router + expert slots…**, select different IDs, and **Review exchange…**.
2. Inspect the source SHA, pair, per-range before/after digests and exact source/target offsets. The read-only CLI gives the same plan: `weightlab-studio --plan-reindex TARGET.safetensors TARGET.binding.json 0 4`.
3. Choose **Stage new checkpoint…** and a new unused .safetensors path. Both inputs to every pair and all untouched ranges are independently verified. The receipt includes the new digest and a copied binding can identify that output. Applying the same pair again, using that updated binding, restores every original byte.

For ideal finite arithmetic and non-tied top-k, the logits and their associated expert functions are permuted together, leaving the routed mixture unchanged. This is not a guarantee at ties: if the runtime breaks ties by its numerical slot ID at a top-k boundary, a different expert may win. Device kernels/reduction may also change floating-point roundoff. The synthetic test evaluates 32 untied 6D inputs and an explicit tied nonzero input; the latter *does* change the output in the index-tiebreak reference. Do not treat a successful byte plan as whole-model quality validation.

For same-basis, same-dtype contractions, see [Exact channel contraction](EXACT-CHANNEL-FOLD.md): a verified duplicate activation pair can also be folded when every down sum is exactly representable. This does not broaden the target-witness rules.

[Export-only expert archives](OLMOE-SHARD-EXPORT.md) are not a fifth edit contract. They and recognized partial OLMoE shards are excluded from target staging and router edits.
