# Actual shared adapters around one Kimi unit-mix counterfactual

The [pinned latent source capsule](KIMI-MOEX-V4.md) contains only one isolated 3584-wide SiTU operator. This optional, read-only diagnostic adds the real **shared layer-1 BF16 down projection, latent RMSNorm, and BF16 up projection** from the same source revision. It evaluates explicit caller residual coordinates. It does not run Kimi's real router, other experts, shared-expert branch, residual additions, attention or tokens.

    weightlab-studio --probe-kimi-residual CAPSULE.moex INDEX CONFIG SHARD02_HEADER ADAPTERS.bin [VECTORS.json]

Open the supported Kimi MOEX v4, then File scope → **Probe a fixed unit-mix residual** or Ctrl+K → **Probe Kimi unit-mix residual counterfactual**. Select the exact local pinned source index, config, header and independent 102,767,616-byte adapter capture. Supply four fixed vectors or the standard local `weightlab.probes/1` vectors of width 7,168. No pretrained contents are fetched or shipped by the app.

The same original Kimi revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16` and shard 02 contain the following three consecutive BF16 planes. Their original absolute byte intervals and SHA-256 pins were independently verified with a contiguous publisher HTTP 206 transfer and separate bounded 206 transfers per plane; all 102,767,616 bytes matched.

| Plane | Shape | Absolute start (inclusive) | End (exclusive) | Original plane SHA256 |
|---|---|---:|---:|---|
| routed_expert_down_proj.weight | 3584×7168 | 14307344 | 65687568 | 630e60eec15d4760f1323987a90177f4e5e03b85570ddac61e3182a036eafcb6 |
| routed_expert_norm.weight | 3584 | 65687568 | 65694736 | fa90ca474be73004c05bef2f09c7da7f1ba4cdf5fcb37b568c0efe8d7cae805d |
| routed_expert_up_proj.weight | 7168×3584 | 65694736 | 117074960 | 54ff8d1747e2bbe177b70a87647bd5e4046d47e6a9b11b942523c833125927cf |

Aggregate range SHA256 `25d10cd5a2c279a8a9f079ca0125fcec2c74560aaa57c8452bc0be575d4a1d71`. The authentic header and index identify these three shared operators and ensure they are not mistaken for individual expert planes or a complete original checkpoint.

## The post-mixture transform is essential

The [pinned vLLM KimiRoutedOutputTransform](https://github.com/vllm-project/vllm/blob/5e2296e447b9d076b231f87bc788b67ca693d271/vllm/models/kimi_k3/nvidia/model.py#L334-L365) applies normalization **after** routed latent aggregation and before the shared up projection. Input is down-projected without the output norm; the [routed forward](https://github.com/vllm-project/vllm/blob/5e2296e447b9d076b231f87bc788b67ca693d271/vllm/models/kimi_k3/nvidia/model.py#L765-L797) then applies the output transform. The [pinned config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) enables the latent norm with epsilon 1e-5.

This isolated counterfactual stipulates exactly one slot and unit mixing coefficient. Compute:

1. actual BF16 shared down matrix times supplied residual x (no input RMSNorm);
2. the complete original group32 MXFP4 SiTU latent operator: W1, W3, two nonlinear limbs, product, W2;
3. treat that latent output as the *stipulated* aggregate; normalize using the original RMS weight and inverse square root of the mean square plus 1e-5;
4. actual BF16 shared up matrix times normalized latent.

This is scalar binary64 over original stored BF16 words and decoded MXFP4 values. It is not the original kernel's FP32/BF16 rounding, cast, fusion or quantized runtime. Because real output normalization sees the **sum of all routed experts**, these isolated normalized outputs do not combine linearly; they cannot be described as measured independent contributions to a real routed token. No actual router policy or target basis is assumed.

Native stage selection presents all ten explicit coordinate arrays with RMS/peak, exact selected coordinate, and common per-stage scale across supplied vectors. The zero-anchored per-pixel extrema do not imply one bar per value. Copy captures every stage, norm mean square/inverse coefficient, input/source pins and fixed-mixing scope. A future declared coordinate reduction can now compare against this *specific counterfactual residual operator*, but preserving shape does not prove useful model quality.

[Recorded original-byte ten-stage and native proofs](QA-KIMI-UNIT-RESIDUAL.json) cover six separate diagnostic inputs, actual source refusal/cancellation and all three native suites. No trained weights or probe output arrays are bundled.

Dense chart bars start at zero: each pixel bucket draws its largest positive and most negative included values, not necessarily the true value-range support. The selected marker/value is an exact coordinate; clipboard retains all values.

[Smaller coordinate budgets](KIMI-RESIDUAL-BUDGET.md) test the exact external injection/readback and narrower latent/FFN restrictions. Neither is an automatic target operation.
