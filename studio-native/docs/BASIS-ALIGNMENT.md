# Offline Basis Alignment (Whitened Ridge and Weight-Space SVD)

`weightlab-studio` includes an offline C++ basis-alignment engine backed by Eigen3 for high-dimensional cross-architecture expert alignment (up to 8192 hidden dimensions, including 7168→2048 and 3584→2048).

## Modes

1. **Whitened / Tikhonov-Regularized Ridge (`--mode whitened-ridge`)**:
   - Fits bidirectional FP64 Ridge transport maps `T_out = (H_src^T H_src + lambda I)^{-1} H_src^T H_tgt` and `T_in = (H_tgt^T H_tgt + lambda I)^{-1} H_tgt^T H_src` from real paired calibration activations supplied via `--activations ACTIVATIONS.json`.
   - Uses the exact primal-dual Woodbury solver when `N < d` so 7168→2048 solves complete in seconds with bounded memory.
   - Validates `lambda > 0`, finite inputs, and regularized condition numbers before solving, failing closed on ill-conditioned inputs.
   - Never generates synthetic activations or synthetic probes.
   - Marks `basisCorrespondence: "verified-whitened-ridge"` and `calibrated: true`.

2. **Weight-Space SVD Subspace Alignment (`--mode weight-svd`)**:
   - Fits principal hidden subspaces directly from real checkpoint weights when paired activations are unavailable.
   - Applies coupled SwiGLU Hungarian neuron matching across `gate`, `up`, and `down` projections together.
   - Explicitly marks `basisCorrespondence: "weight-space-only (uncalibrated basis rotation ambiguity)"` and `calibrated: false`.

## Outputs

- **Native target expert** (`.safetensors` or `.moex`) in exact target shapes and native dtype (`BF16`, `F16`, or `F32`) with SHA-256 receipts and zero custom inference wrappers.
- **Versioned compact projection artifact** (`weightlab.basis-alignment/1` JSON) that can be imported directly into the WeightLab browser workbench (`transplantCrossArchExpert` with `native_basis_alignment`) without running large-matrix SVD in JavaScript.

## Commands

- `weightlab-studio --align-expert SOURCE TARGET OUT_EXPERT OUT_ARTIFACT [--mode whitened-ridge|weight-svd] [--activations ACTIVATIONS.json] [--lambda FLOAT] [--max-rank INT] [--dtype BF16|F16|F32] [--probes VECTORS.json]`
- `weightlab-studio --align-kimi-qwen36 CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin QWEN_EVIDENCE_DIR OUT_EXPERT OUT_ARTIFACT [--mode whitened-ridge|weight-svd] [--activations ACTIVATIONS.json] [--lambda FLOAT] [--max-rank INT] [--probes VECTORS.json]`
