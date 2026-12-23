# Width Study: what is lost when the expert gets smaller?

Open a verified local floating-point MOEX and choose **Study narrower expert…**, or find **Study narrower expert width** under Ctrl+K. Keep the same hidden width, choose how many intermediate channels to retain, and use four fixed vectors or a local weightlab.probes/1 file. The tool compares the exact original stored expert function to two narrower mathematical alternatives. It cannot produce or install a replacement checkpoint.

The spectrum ranks original intermediate channels by a data-free bound factor. Cyan is retained by the **currently selected strategy**; purple is omitted. Gold marks a pixel bin containing both. Prefix mode keeps original channel IDs < K, not the first K ranks: its colors may be scattered, and it has no contiguous cutoff line. For a dense plot, each bin shows its leading (largest) rank, not a summed contribution. Click a rank or enter it to recover the exact channel ID and factor. Switch between top factors and the original first K channels. Read the **observed output difference** on each explicit vector beside a theoretical upper bound. The bound can be orders of magnitude too loose; it is not a forecast. Relative error is unavailable when the original output vector is zero. The clipboard includes every output coordinate, each original channel identity and whether it was kept.

## What the bound says

For channel j, let g and u be its gate/up rows, and d the corresponding down column. Its vector contribution is d · SiLU(g·x) · (u·x). Because sigmoid is in [0,1], its magnitude is no greater than ||d|| · |(g·x)(u·x)|. On the unit sphere the absolute quadratic-form maximum for that latter product is (||g|| ||u|| + |g·u|)/2: the symmetric product matrix has extreme eigenvalues (g·u ± ||g|| ||u||)/2. This also covers zero rows. Thus

    factor_j = ||d_j||₂ · (||g_j||₂ ||u_j||₂ + |g_j·u_j|) / 2
    ||full(x) − reduced(x)||₂ ≤ ||x||₂² · sum(factor_j for omitted j)

The inequality is a real-arithmetic triangle bound; displayed floating-point values are not certified interval arithmetic. Retaining the K largest factors minimizes this particular additive bound. It **does not** minimize error on any particular input, never measures language understanding and does not infer compatibility with another model. Equal stored numerical factors break ties by original zero-based channel ID; retained contributions accumulate in original order. Keeping all channels is an identity control.

## Independent trained-weight result

Using the whole publisher-hash-verified IBM Granite Instruct file, an independent implementation read the original fused BF16 matrices of layer 0 / slot 0 and layer 23 / slot 31. It checked **92,160** baseline/ranked/prefix output coordinates across five explicit mathematical vectors and widths 97, 256 and 512, and every per-channel factor. Maximum absolute coordinate disagreement: **1.22e−17**. Every tested input obeyed the stated analytic estimate. [Exact results including unfavorable cases](QA-GRANITE-WIDTH-STUDY.json).

The result is **not lossless compression**: for layer 23 / slot 31 at 256 of 512 and the dyadic vector, ranked channels yielded **51.66% relative L2 error**; plain prefix yielded **66.89%**. Layer 0 / slot 0 at 97 channels on the four-sparse input went the other way: **93.93%** ranked versus **92.74%** prefix. No structurally inert channels were found in either trained example. At full width, the implementation returned byte-for-byte identical JSON coordinate arrays for the original and both controls. No training, hidden-basis adaptation, routing changes, language inference or quality verdict.

## Command and replay

    weightlab-studio --study-width ARCHIVE.moex KEEP [VECTORS.json]
    node tests/granite-width-study.mjs APP ORIGINAL-GRANITE.safetensors TWO-ARCHIVES-DIR NEW-QA-DIR

The numerical assay is optional and runs on local authorized files. The separate Qt tests include exact orthogonal/parallel and tied factors, a constructed case where prefix wins, inactive channels, missing relative denominator, full-width identity, invalid width, cancellation and native control/clipboard interaction. Entry and coordinate capture on the actual Granite archive can be reproduced with tests/width-study-witness.cpp linked against the application’s native objects other than main. No trained model assets, copied vectors or executable are tracked in this source change.

Limits: bias-free verified three-role F32, F16 or BF16 SwiGLU archives ≤64 MiB; ≤4,096 coordinates per axis, ≤2,097,152 coefficients per matrix; 1–8 explicit finite input vectors, bounded length and magnitude. The working path never stages a checkpoint. This does not replace the existing strictly neutral same-basis width transfer.
