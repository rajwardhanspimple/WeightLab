# MOEX v6: caller-fixed two-slot Kimi source composition

A typed, read-only mathematical operator, not a compatible target checkpoint. This extends the pinned v4 source (one L1/E0), and v5 declared external wrapper, with original L1/E1. Both slots retain all 3,584 latent axes and 3,072 SiTU channels. The two separate latent outputs are weighted **before** one shared RMSNorm and up projection. In actual Kimi, this norm sees the routed aggregate; independent normed expert outputs are not generally additive. Only this explicit two-slot source counterfactual is calculated here, not Kimi token routing, shared-expert branch, whole-model inference or original runtime precision.

## Physical source provenance

Pinned public `moonshotai/Kimi-K3.1-Pro` revision [80aff651e9b2d2f5b9f70f92a0a7a77054418e16](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/80aff651e9b2d2f5b9f70f92a0a7a77054418e16). Exact local config, complete index membership, original shard-02 raw header and selected source ranges only. The original complete shard length is 16,990,911,504 bytes; it is not present or whole-file verified. E0 and shared BF16 adapter source provenance remain those of v4/v5. E1 original contiguous range [1,286,110,224, 1,303,657,488) is 17,547,264 bytes, SHA-256 `50eacf021f7015856ea7ba498b91bacd080e53d45c589e4953d0d1831b0d72a5`. Exact physical w1 packed / scale, w2 packed / scale, w3 packed / scale ranges are respectively [1286110224,1291615248), [1291615248,1291959312), [1291959312,1297464336), [1297464336,1297808400), [1297808400,1303313424), [1303313424,1303657488). All source planes and aggregate are pinned. No source payload is bundled.

Pinned upstream implementation: [vLLM source](https://github.com/vllm-project/vllm/blob/5e2296e447b9d076b231f87bc788b67ca693d271/vllm/models/kimi_k3/nvidia/model.py), [SiTU activation](https://github.com/vllm-project/vllm/blob/5e2296e447b9d076b231f87bc788b67ca693d271/vllm/model_executor/layers/activation.py). The mathematical diagnostic uses decoded MXFP4 group-32 E2M1/E8M0 and BF16 words, SiTU with beta4/25 as in prior latent probe, FP64 arithmetic, and original epsilon 1e-5, divisor 3584.

## Write, inspect, replay and probe

```sh
weightlab-studio --export-kimi-mixture V5.moex V4.moex INDEX CONFIG HEADER ADAPTERS.bin E1.bin NEW.moex
weightlab-studio --inspect-kimi-mixture NEW.moex
weightlab-studio --verify-kimi-mixture NEW.moex V5.moex V4.moex INDEX CONFIG HEADER ADAPTERS.bin E1.bin
weightlab-studio --probe-kimi-mixture NEW.moex 0.5 0.5 VECTORS.json
```

In Studio open a v5 wrapper, open File scope or Ctrl+K, and select Save Kimi two-slot composition. Choose the exact original v4, index, config and header, original shared adapter range, separate E1 range and a **new** .moex destination. Reopen v6; source scope Inspect, Replay and Probe are distinct actions. Probe uses two caller-fixed nonnegative coefficients each <=8 and total <=8, no automatic normalization. Optional custom explicit width-H latent-wrapper input vector JSON follows the v5 schema. Four fixed diagnostic vectors are available without a custom file. Probe chart offers shared down, both separate latent outputs, weighted aggregate, post-aggregate norm, each unit output, correct output, wrong separate norm output and exact difference. Copy preserves all arrays and witness statistics.

The canonical v6 file comprises the exact 64-byte MOEX prefix/version6, bounded canonical JSON manifest, exact 15 chunks (first nine reproduce embedded v5, then the six E1 planes). Source-layout pins, original gamma, v4/v5 reconstructed parent identity, canonical manifest and each payload SHA-256 checked. Self-contained validity does not prove the gathered down/up bytes were obtained from original parents. Replay independently rebuilds all 15 chunks and compares full file identity. New file write is staged, full readback checked, committed without overwrite. No v2 target/stage/binding or ordinary interchange permission.

For external axis injection P and readback Q declared in v5, math is:
`x' = down(P*x)`, `y0 = expert0(x')`, `y1 = expert1(x')`, `z = a*y0+b*y1`,
`correct = Q*up(gamma*z/sqrt(sum(z²)/3584+1e-5))`.
The deliberately wrong order adds coefficient-weighted separately normalized unit outputs. It is NOT an alternative proven source model. Difference is correct minus wrong; relative L2 is null when the correct output norm is zero. Discrete axes and all coefficients remain caller-declared, not fitted. Endpoints (1,0),(0,1) and (0,0) provide exact mathematical controls. Tiny epsilon-dominated cases need not have material differences.

No training, no real token inference or original kernel parity, no learned/shared receiver basis, no standard bias-free SwiGLU equivalence, no staging, no practical skill claim. Source archive and tests do not authenticate the entire Kimi model.

## Verified native evidence

The [bounded actual QA receipt](QA-KIMI-MOEX-V6.json) records both H1024 maps and all six prespecified vectors × six fixed mixtures. Both actual new files were replayed byte-for-byte, independently checked against the pinned original BFloat16/MXFP4 words, and 72 mixture rows were independently evaluated (1,732,608 stage/summary coordinate checks, maximum absolute large-latent intermediate difference 1.51e-12; correct external output difference at most 1.88e-16). Actual 200% native file choosers, source-capability scope, all 15 storage chunks, receipt copy, weight sum rejection, pointer and keyboard coordinate selection and comparison passed. The wrong-order output differs substantially on various nontrivial prescribed controls; zero and endpoint controls remain exact. This illustrates order of operations, not the utility of transfer. Fresh full native synthetic suites at 1/1.25/1.5 and earlier independent source-replay/digest refusal evidence are retained. Audit of the exact submitted hosted version remains separate.
