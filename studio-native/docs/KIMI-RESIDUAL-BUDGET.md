# Declared smaller residual coordinate budgets (no training)

A verified floating-point v2 expert from another architecture supplies the **requested geometry only**. A verified Kimi MOEX v4 and the independently pinned BF16 layer adapters define the original source operator. A receiver archive does not establish learned latent correspondence, authorization to edit the target, or plausible original Kimi token routing.

    weightlab-studio --study-kimi-budget CAPSULE.moex INDEX CONFIG HEADER ADAPTERS.bin RECEIVER.moex [VECTORS.json]

In the native app, open the supported Kimi v4, then Ctrl+K → **Compare declared smaller Kimi residual budgets**. Supply the original adapter evidence and the verified floating receiver; choose four fixed or explicit local vectors of receiver hidden width. The app reports both maps regardless of observed errors; there is no dose search, fitted projection, best-map selection, or target modification.

## Two fixed maps, two source sizes

Let source residual H=7168, latent L=3584 and FFN F=3072. The receiver hidden h and intermediate f set the external budget and internal latent/FFN budgets (l=h, f). Require h≤L and f≤F.

For each of the two prespecified policies, select exact original coordinate indices:
- prefix: j ↦ j;
- uniform-floor spread: j ↦ floor(j × originalWidth / keptWidth).

Use each external map both for input injection P and matching output readback Q. **Full wrapper:** gather the original BF16 shared down *columns* and shared up *rows* exactly, keeping all source latent and FFN axes and the original post-unit-mixture norm. Compare actual gathered-down values with the unmodified original large down projection on an injected zero-padded residual; compute the complete independent source path, then compare gathered output to literal original Q readback. The executable requires exact numeric equality for each supplied vector.

**Budget wrapper:** physically read only the declared original expert/adapter coordinates, retaining l latent and f intermediate coordinates according to the same policy. Gate/up use original SiTU; omitted FFN and latent contributions are stipulated zero, not imputed. Keep the original normalization denominator **3584**, same epsilon and gamma on selected axes: this is the source-width norm applied to the vector with omitted coordinates set to zero, not a new smaller norm. All selected nibble/scale words are decoded exactly from their original physical positions; no repacking or guessed weights. A manufactured test with provably zero omitted coordinates independently verifies exact contraction and would fail if the kept-width denominator replaced the original.

For each map report the exact ordered indices and U32LE digests, SHA-256 of the gathered original BF16 down/up/norm words, actual source-adapter bytes in memory, actual selected MXFP4 logical coefficients and touched packed/scale byte addresses. Touched byte addresses are **not** a claimed compact archive size, especially for spread selections.

Each input has three separate explicit arrays:
1. the exact external-coordinate restriction of the complete source unit-mix counterfactual;
2. the physically smaller-budget source approximation;
3. the original receiver operator's isolated response on the caller coordinates, shown separately without a declared shared learned basis.

Report L2, maximum absolute difference, relative L2 (unavailable on a zero reference) and cosine (unavailable for zero norm) only for the budget **versus its own full source path**. Native paired source envelopes have one shared symmetric scale across all vectors and both maps, and exact coordinate selection. The receiver is unaligned and is not used as a quality metric. This is not standard SwiGLU equivalence, an actual runtime integration or an editable receiver.

[Original shared adapter proof and fixed unit mixing](KIMI-UNIT-RESIDUAL.md) explains why the real model's RMSNorm acts on a routed aggregate and why these stipulated computations cannot be called real independent routed contributions. The [MOEX v4 source](KIMI-MOEX-V4.md) remains unchanged; this study writes no derived checkpoint or target.

Dense chart bars start at zero: each pixel bucket draws its largest positive and most negative included values, not necessarily the true value-range support. The selected marker/value is an exact coordinate; clipboard retains all values.

[Recorded numerical and native QA](QA-KIMI-RESIDUAL-BUDGET.json) includes both maps, fixed and independent vectors, unfavorable measured errors and actual compact chart scope.

The exact full external wrapper (all original latent/FFN axes) can be serialized independently as [MOEX v5](KIMI-MOEX-V5.md); the unfavorable smaller internal budget is not serialized or endorsed as compatible.
