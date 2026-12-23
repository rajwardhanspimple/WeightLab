# What “no training” means in the native Transfer Lab

This tool moves **already represented expert data**. It does not learn a basis, predict model quality, run inference, or decide which expert should replace another. The file you opened is never modified. Only a **new**, explicitly named checkpoint can be staged after reviewing a permitted plan.

## Supported contracts

| Incoming MOEX → target | Requirement | Operation |
| --- | --- | --- |
| Same file | Identical bound file digest and source identity; original archived slot must match the target witness | Exact expert bytes |
| Repacked derivative | Declares the original checkpoint SHA; named source slot agrees byte-for-byte; same profile, route, shape and precision | Exact expert bytes in split or stacked layout |
| Floating-point derivative | Same lineage and routing checks; declares original checkpoint SHA; every converted role must exactly reproduce the existing source slot in the target encoding | Deterministic F32 ↔ F16 ↔ BF16 conversion, including each directed pair |

For all three contracts, the checkpoint name and revision, basis digest, layer number, expert IDs, top-k, hidden/intermediate dimensions, router contract and SwiGLU profile must agree. Equal tensor shapes alone do not satisfy these checks. The supported graph has explicit gate, up and down projections; quantized sidecars are only admitted under the existing exact, narrow NVFP4 dialect. A different hidden-space basis, a genuinely foreign expert, profile mismatch, quantization conversion, insertion/deletion, different hidden dimensions or an unverified router is blocked. This is not a general large-model-to-small-model translator.

## Numeric path

1. Verify the archive manifest, all input chunks, and the target's full-file SHA against its binding. Read the selected target slot's true ranges and the source slot's target-side witness from the target header.
2. Read finite source scalars in bounded chunks; interpret little-endian IEEE F32, F16 or BF16. Convert to the target type using round-to-nearest, ties-to-even. Preserve signed zero. Subnormals can round to zero; overflow to infinity is refused, not clamped. Never reinterpret BF16 bytes as F16. No training, scaling, normalization or quantization calibration occurs.
3. For each role, **require the converted donor bytes to match that role in the existing target-side source slot**. Recording a parent SHA or manually writing a binding cannot substitute for the actual witness. Verify roles, logical shapes and bounded sizes (≤32 MiB per projection in *both* encodings). The target file must be single-file SafeTensors ≤4 GiB.
4. Review destination ranges, old/new digests, planned and protected byte counts, precision pair, number of scalars rounded and maximum absolute scalar error. These are **weight-space** errors, not output, perplexity, quality or safety measurements. The native dialog marks this a numeric conversion rather than an exact byte plan.
5. Stage only to a new path. The program revalidates both inputs, converts through the same bounded algorithm, reopens the temporary copy, checks all protected ranges, header, destination projections and final digest, then refuses to replace any intervening destination. The router, every non-target tensor and both inputs stay byte-for-byte unchanged. Copy the updated binding JSON from the receipt if you need to inspect/export the new copy.

### Reproduce without a display

    weightlab-studio --plan-transfer tests/fixtures/checkpoint-format/small-e0.moex tests/fixtures/checkpoint-format/derived.safetensors tests/fixtures/checkpoint-format/derived.binding.json 2

Run from the original source archive root or use absolute paths. This command **never writes an output model**. Exit 0 is an allowed operation, not a model-quality verdict; exit 3 reports incompatible verified inputs and exit 1 reports invalid input or I/O. Staging is deliberate in the native UI. The integrated self-test includes whole-file output oracles across all six mixed precision directions, finite overflow refusal, mismatched witness, original hash protection and rounding boundary cases. All transfer fixtures in these tests are synthetic.

If two models have different dimensions or latent bases, a tensor reshape, zero padding or a routing patch cannot establish semantic compatibility. Do not label such operations as no-training equivalence. A separate operator mapping, controlled router policy and held-out behavioral evaluation would be required for any stronger claim.
