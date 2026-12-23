# Exact channel contraction

**Can this verified expert fit a smaller intermediate width without learning new weights?** Open its verified floating-point v2 `.moex`, press Ctrl+K, and choose **Check exact channel contraction**. Enter a width smaller than the stored one. The verdict names a proven map or explains why no map was found. **Copy assessment** includes every retained coordinate and proof, even if the visible list is capped. A successful assessment never creates a checkpoint.

For a terminal check, run:

    weightlab-studio --assess-exact-width incoming.moex 512

Successful *inspection* exits 0 even when `planFound` is false. Missing, unsupported or invalid input is an error. `canStage` and `targetVerified` are always false here. Unexamined counts are null, not zero. The interactive transfer review is separate.

## What is proved

For the supported bias-free SwiGLU graph, channel i contributes the down column multiplied by SiLU(gate_i · x) times (up_i · x). A zero row or zero output column can make a channel inert. Two non-inert channels with **both raw gate rows equal and both raw up rows equal** have the same scalar activation. Combining them preserves that expert’s real-arithmetic function if *every* pair of down coefficients has an exact finite sum in the original stored precision. Unchanged gate/up rows are copied; the sums are rechecked while writing. Equivalent numerical results are not substituted for different raw input-row bytes.

Studio tests inert channels first, then deterministic disjoint duplicate pairs from the highest source coordinate downward; survivors keep their original order. This is not an exhaustive factorization solver. The implementation is limited to unchanged F32/F16/BF16, at most 16,384 intermediate channels and 32 MiB per projection; no bias, sidecars, hidden-basis conversion, cross-family transplant or quantized-kernel claim. For duplicate sums, unsupported arithmetic modes decline certification. Staged cancellation sums are stored as positive zero. Reordered finite accumulation, overflow, signed zero, or device-specific subnormal handling can still change an actual kernel’s result. It is not a claim of bit-identical inference or equal model quality.

## When a copy can be staged

Open the existing target checkpoint and its matching binding; use **Compare incoming expert** and select the incoming archive and destination slot. The independently verified target must already witness the complete transformed incoming expert in its source slot under the supported same-lineage, same-basis contract. Inspect the protected bytes and three destination ranges, then choose **Stage new checkpoint…** and a new filename. The original files and router are protected; the new binding pins only the new bytes, not model behavior. A falsely declared lineage or matching dimensions cannot substitute for the actual byte witness. The copied plan records `intermediateMapping.foldedPairs` when used. No equivalent pair means the operation is declined unless enough channels are independently inert.

## What was tested

* Disjoint nonadjacent folds in each of F32/F16/BF16 on synthetic 8→6 controls: actual staged bytes against a separately constructed expected target, unchanged original inputs, and numerical evaluations. Overflow, half-ULP sums, distinct signed-zero input-row bytes, exact cancellation, a one-ULP up-row difference and F32 1 + 2^-100 guard against false matches.
* The pinned trained Granite Instruct layer-0 expert-0 archive has **no certified 512→511 map** here. In a deliberately redundant *constructed* local control, channel 37 was duplicated as 512 and all 1,024 down coefficients were divided into exact BF16 halves. This manufactured 513→512 control restores all 3,145,728 trained projection bytes on re-export. The complete 6,300,659-byte staged fixture matched its independent expected output. Four inputs (4,096 coordinates) had maximum observed accumulation difference 7.05e-19. No IBM checkpoint was compressed; training, token-loss and quality were not evaluated.
* Optional local reproduction, with your privately held verified original archive: compile `tests/stage-transfer-witness.cpp` against the core and architecture translation units; run `node tests/trained-duplicate-fold.mjs APP STAGE_WITNESS ORIGINAL.moex NEW_DIRECTORY`. `tests/exact-fold-witness.cpp` drives the real Qt assessment, chooser, plan, staging and updated-binding buttons. Never commit a checkpoint, extracted trained weights, or a real-input .moex.
