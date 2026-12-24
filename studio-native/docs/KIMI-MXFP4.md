# Kimi storage microscope: original bytes, not a transplant

In the pinned [Kimi index preflight](KIMI-EXPERT-PREFLIGHT.md), choose **L1 / E0 → Open L1/E0 MXFP4 bytes…**. Select your local raw 17,547,264-byte capture of the six contiguous tensor planes, not an entire shard. The app verifies its identity and positions against the exact local config, index and original shard-02 header. It never fetches weights and cannot edit a checkpoint from this window.

    weightlab-studio --kimi-storage-block INDEX CONFIG SHARD02_HEADER SLICE.bin w1 0 0
    weightlab-studio --kimi-storage-map INDEX CONFIG SHARD02_HEADER SLICE.bin

The [pinned range provenance](QA-KIMI-MXFP4-RANGES.json) records six separate HTTP 206 responses and per-plane digests. Bytes [1,268,562,960, 1,286,110,224) relative to the start of shard 02 are bound by SHA-256 `627e8079e3ac133a93d922cae5813378a3c8b74dcf984efb3cfc22196453f684`. An independent earlier contiguous-range fetch gave identical bytes. The original reported file length, 16,990,911,504, is not proof all its bytes were examined. No weights, signed transport URLs or user inputs are distributed with Studio.

## Read one block

Select the physical matrix (**w1/w2/w3**), stored row, and 32-column group. The chart spans 16 bytes, with the low nibble first and the high nibble second. Click a bar or use Left/Right; crossing column 31 moves to the next physical group. Copy block includes every raw code, byte address and decoded coefficient, plus the selected column. Packed sign code 8 preserves negative zero, including when JSON numbers print zero.

The publisher [quantization config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) declares compressed-tensors MXFP4 group size 32. The [compressor implementation](https://docs.vllm.ai/projects/compressed-tensors/en/latest/api/compressed_tensors/compressors/mxfp4/base/) and [packed FP4 reader](https://docs.vllm.ai/projects/compressed-tensors/en/latest/api/compressed_tensors/compressors/nvfp4/helpers/) identify the consecutive-nibble order. Using [OCP Microscaling Formats v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), low three bits select 0, 0.5, 1, 1.5, 2, 3, 4 or 6. Bit 3 supplies sign. An E8M0 scale byte e=0…254 multiplies by 2^(e−127); 255 is reserved/unavailable. This is **not** group-16 NVFP4 with E4M3 scales.

**Matrix map…** displays mean absolute stored coefficients in 8 row bins × 16 group bins. Each matrix uses one linear brightness scale from zero to its brightest tile. Selecting a tile shows exact boundaries and number of finite values; **Open center block** goes to a real row and group in that tile. The map does not encode learned routes, activations or relevance. All coefficients, including zeros, contribute; unavailable groups have no invented numerical mean.

The local matrices are w1/w3 [3072 × 3584] and w2 [3584 × 3072]. They do not contain the surrounding 7168↔3584 transforms, latent norm, router or full SiTU operator. A separate [latent SiTU math diagnostic](KIMI-LATENT-SITU.md) evaluates the three original matrices on explicit latent coordinates using the pinned activation equation. Storage decoding and this diagnostic do not prove a no-training mapping to another model or useful quality.

[Independent local complete-range census](QA-KIMI-MXFP4.json): all 33,030,144 quantized words, all 1,032,192 native scales and the 384 mean-magnitude matrix tiles were checked against the six original ranges. The real inputs contain signed zeros; no exponent 255 was observed. Manufactured controls separately cover both exponent 0 and reserved 255. No model response was inferred from those counts.

[Save the original source planes in MOEX v4](KIMI-MOEX-V4.md) only after verifying their original range identity.
