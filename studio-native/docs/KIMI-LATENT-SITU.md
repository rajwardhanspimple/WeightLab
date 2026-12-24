# Kimi L1/E0 — isolated latent SiTU

This optional read-only diagnostic uses the same exact [six-plane source range](KIMI-MXFP4.md) as the storage microscope. It never runs the whole Kimi model, writes a checkpoint, or assumes an aligned hidden basis. In Studio, Ctrl+K → **Probe pinned Kimi latent SiTU**, or open the verified range in the microscope and choose **Probe latent SiTU…**. Supply the exact local index, configuration, shard-02 raw header (or header-only SafeTensors prefix), and 17,547,264-byte L1/E0 capture. Data authentication happens before any reported value.

    weightlab-studio --kimi-latent-probe INDEX CONFIG SHARD02_HEADER SLICE.bin [VECTORS.json]

Four fixed diagnostic vectors are available. Alternatively choose a local JSON object with schema `weightlab.probes/1` and one to eight distinct `vectors` rows, each with a label and 3,584 finite numeric values. These values are **already in latent coordinates**, not token IDs or residual stream coordinates. The existing probe magnitude and 1 MiB input bounds apply.

The publisher config at [pinned 80aff651e](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) specifies SiTU with two coefficients, 4 and 25. The [pinned loader](https://github.com/vllm-project/vllm/blob/5e2296e447b9d076b231f87bc788b67ca693d271/vllm/models/kimi_k3/nvidia/model.py#L1411-L1427) establishes W1=gate, W3=up, W2=down. For an explicit latent vector x, compute g=W1x and u=W3x; combine (4 tanh(g/4) sigmoid(g)) elementwise with (25 tanh(u/25)); apply W2 to that product. This implements the mathematical equation of the [pinned SiTU activation](https://github.com/vllm-project/vllm/blob/5e2296e447b9d076b231f87bc788b67ca693d271/vllm/model_executor/layers/activation.py#L148-L174), not its FP32 intermediate/cast or quantized hardware arithmetic.

Every coefficient uses its original low-first MXFP4 nibble and E8M0 group32 scale. A reserved scale causes whole-probe refusal, even where an input coordinate is zero. No substitute values are invented. All multiply-accumulate and nonlinearity calculations are scalar binary64. Native results report the input, both preactivations, both bounded limbs, product, and latent output with exact coordinate arrays and RMS/peak for each vector. The receipt identifies exact source bytes, dimensions, role order, input digest and operator source commit. Copy JSON preserves the complete result.

Select any stage and vector. The plot uses the **same symmetric scale across all supplied vectors for the selected stage**, with positive/negative extrema in each pixel bucket; it is not auto-normalized per vector. Pointer selection and arrow keys or the coordinate spinner select one true coordinate. Every selected coordinate belongs to the chosen mathematical stage; the input matrices retain their exact original storage intervals. No token traffic is inferred.

The 7168↔3584 layer-wide projections, latent norm, router, other experts, residual stream, model quality, quantized-kernel parity, and a target model's learned basis are **not established**. This result does not make SiTU a valid SwiGLU MOEX or authorize staging. It is mathematical evidence for one verified original range, and a prerequisite for considering any explicitly declared latent mapping.

[Recorded numerical and native checks](QA-KIMI-LATENT-SITU.json) measure six local diagnostic inputs (four fixed, two separately supplied), each compared across all seven stage arrays with a separate reverse-order compensated original-byte reference. No real prompt, corpus or target score was tested.

[Lossless pinned MOEX v4 source](KIMI-MOEX-V4.md) preserves the six authenticated planes and identical mathematical probe without authorizing a target.

Dense chart bars start at zero: each pixel bucket draws its largest positive and most negative included values, not necessarily the true value-range support. The selected marker/value is an exact coordinate; clipboard retains all values.
