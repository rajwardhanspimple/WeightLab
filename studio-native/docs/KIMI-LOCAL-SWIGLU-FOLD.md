# Finite-Domain Local SwiGLU Folding with Empirical Norm Calibration

This native workflow fits a single-slot bias-free SwiGLU expert `(gate_up_proj, down_proj)` in target SafeTensors geometry (for example Qwen3.6-35B-A3B `H=2048, F=512`, BF16) from a pinned Kimi K3.1 Pro expert (`L=3584, F=3072`, MXFP4) and its shared BF16 adapters, calibrated over authentic hidden-state activations captured from the unmodified pre-trained target checkpoint.

## Commands

### Capture token-embedding proxy activations (audit-only, staging disabled)

    weightlab-studio --capture-target-activations TARGET.safetensors LAYER DATASET.json NEW_ACTIVATIONS.json

Reads `embed_tokens.weight` rows (with optional layer norm) from the unmodified target SafeTensors checkpoint for an authentic evaluation dataset (`weightlab.authentic-eval-dataset/1`, `synthetic: false`), writing `weightlab.authentic-activations/1` tagged `captureSource: "token-embedding-proxy"`, `precedingTransformerExecuted: false`, and `stagingEligible: false`. Because this skips preceding transformer execution, it does **not** establish the target layer's activation domain and keeps native SafeTensors staging disabled (`canStage: false`). Synthetic datasets are strictly refused.

### Fit, verify, and optionally stage a native BF16 SwiGLU slot

    weightlab-studio --fold-kimi-local-swiglu CAPSULE.moex KIMI_INDEX CONFIG HEADER ADAPTERS.bin TARGET.safetensors LAYER SLOT ACTIVATIONS.json MAX_REL_L2 prefix|spread [NEW_STAGED.safetensors]

To enable native SafeTensors staging (`canStage: true`), `ACTIVATIONS.json` must contain real forward-pass activations captured at the actual target layer (`captureSource: "target-layer-forward"`, `precedingTransformerExecuted: true`, non-empty `captureHook`, matching `layer`) with independently held-out examples (`independentHeldOut: true` and zero overlap between `calibration` and `heldOut` example IDs or vectors).

## Mathematical Method and Guardrails

1. **Dequantization & Adapter Composition**: Dequantizes the pinned Kimi MXFP4 expert (`w1`, `w2`, `w3`) and composes with the shared BF16 down-adapter and up-adapter over the declared target hidden coordinate map (`prefix` or `spread`).
2. **Empirical Post-Aggregate RMSNorm Calibration**: Computes the energy-weighted optimal empirical inverse-RMS scale over the calibration activation distribution and `shared_post_mix_norm.weight`, then folds that scale directly into target `down_proj`. Records explicit non-additivity error bounds because Kimi's true post-aggregate RMSNorm couples co-activated experts ([MOEX v6](KIMI-MOEX-V6.md)).
3. **Activation-Weighted SVD + Variable-Projection Local Least-Squares**: Initializes `(W_gate, W_up)` from top activation-weighted Kimi channels projected onto the empirical activation SVD subspace, solves `W_down` optimally via ridge-regularized Cholesky normal equations, and refines `(W_gate, W_up)` with backtracking Variable-Projection steps.
4. **Bounded-Domain Verification Receipt**: Evaluates the quantized target-dtype (BF16) SwiGLU slot against the full Kimi operator on held-out real activations and records source digests, dataset digest, activation provenance (`captureSource`, `captureHook`, `precedingTransformerExecuted`, `independentHeldOut`, `calibrationHeldOutDisjoint`), empirical activation radius, relative L2 error, cosine similarity, BF16 conversion error, and explicit non-additivity bounds.
5. **No Global Equivalence Claim**: Respects the exact dyadic ray proof (`proveKimiSwiGLURay`) in [Kimi/Qwen3.6 compatibility](KIMI-QWEN36-COMPATIBILITY.md) (`globalEquivalenceClaimed: false`).
6. **Guarded Native SafeTensors Staging**: Writes only the target slot's native `(gate_up_proj, down_proj)` (or split/stacked `(gate_proj, up_proj, down_proj)`) byte slices into a new SafeTensors file when all fidelity gates pass (`canStage: true`). Refuses staging whenever activations are a token-embedding proxy (`precedingTransformerExecuted: false`), target layer or `captureHook` disagrees, held-out examples are not attested independent or overlap with calibration, held-out relative L2 exceeds `MAX_REL_L2`, any held-out activation falls outside the verified empirical domain radius, target SafeTensors header geometry disagrees, or synthetic data is supplied.
