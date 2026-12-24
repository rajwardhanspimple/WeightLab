# Quantized Weight Lens

Open a local, verified **NVFP4 MOEX v2** archive. Click **Inspect quantized weights…** in the inspector or press **Ctrl+K** and type **quantized**. Pick gate, up or down and enter a row and column. Click a plotted value or use Previous/Next block to move sixteen columns while retaining the offset. **Copy block JSON** copies all 16 values and their absolute byte positions in the archive without closing the lens.

Each row is an output coordinate, each column an input coordinate. Selecting the last input column on one projection never spills into another row. A block uses eight packed bytes plus its own E4M3FN scale. The earlier column is the low nibble of a byte. Exactly one positive finite F32 global weight scale and a separate F32 input scale are retained per projection:

    reconstructed weight = signed E2M1 code value × E4M3FN block scale × F32 weight_scale_2

Input scale is **not** a second weight multiplier. Raw 0x8 is negative zero; receipts retain the nibble and an explicit sign flag even if the JSON numeric zero lacks a sign. A wider default axis is intentional: it spans the largest possible magnitude for the stored scales anywhere in the projection. Choose the unscaled ±6 code view to compare levels, or **fit this block** to read a small signal. The fitted heights are not comparable between blocks; numeric ticks and receipts stay in the correct units. If all weights in a block are zero, the projection bound is retained rather than dividing by zero.

Only the complete twelve-role narrow row-major contract is supported, in a verified v2 archive no larger than 192 MiB. Packed weights, block scales and global/input sidecars are checked and captured. No unverified partial slice, alternate packing, arbitrary NVFP4 checkpoint, GGUF NVFP4, MXFP4, activation scale fitting, training, runtime emulation, target conversion or inference is implied. Archive integrity is not external publisher identity.

For a headless receipt (row and block indices are zero-based):

    weightlab-studio --inspect-quant-block specialist.moex down 15 1

Validation: the independent synthetic oracle (source-only `studio-native/tests/quant-lens-oracle.mjs`) constructs its own row-major payload and source header, then compares **every one of 4,608 weights / 288 blocks** at unequal hidden and intermediate widths, including all 16 signed nibble codes, negative zero, smallest positive subnormal and largest finite positive block scale, byte offsets, scale separation and refusals. [Exact receipt](QA-QUANT-LENS.json). The native GUI suite separately exercises an opposite aspect ratio, actual block buttons, selection, scale modes, copy and both rendering scales. This is a storage-decoding result, not measured numerical equivalence to a vendor inference kernel on trained weights.

Format context: [NVIDIA Transformer Engine NVFP4 documentation](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html). The narrower accepted roles/packing and offset contract belong to WeightLab's v2 interchange format; hardware layout variants are not assumed compatible.
