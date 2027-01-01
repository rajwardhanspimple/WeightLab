# Neural experiments across WeightLab

The 24 entries below are capabilities. They share a competitive classifier, a quantization-aware SwiGLU student and an error predictor. A higher classifier score cannot authorize an edit. A candidate must still pass format, structural, routing and output checks.

## Try it

1. Open **Translate expert → Expert map → Which slots matter most?** Compare masking by neural influence with masking by traffic. The bundled examples contain summaries. [Run identification](EXPERT-MAP.md) for a full map.
2. In the MoE health view, open **Protect sensitive slots**. Import a full map, check its exact source and revision, then opt in. The app checks layer, width and top-k. It cannot authenticate the local checkpoint or its telemetry. The suggestions change no weights.
3. Train [Expert Zero](EXPERT-ZERO.md) and open the new comparison. Compare **Before output refit** with **Expert Zero** on the same held-out rows. Check **Stabilized blend** separately.
4. Run the [factuality probe](WEIGHT-SPACE.md) with 256 or more questions and import the report. Compare errors found at a fixed review budget with probability error measured by the Brier score. Lower Brier is better. A ranking can improve while the probabilities get worse.

## Implementation and boundaries

| Capability | New behavior | Where |
|---|---|---|
| 1. Expert Zero | Fit residuals of the actual packed neural output and compare against the original student | Python and comparison UI |
| 2. Translation | Apply the same output refit to learned transfers with paired traces | Python worker |
| 3. Identification | Attribute the classifier’s label scores to individual slots | Worker and Expert map |
| 4. Profiling | Report a signed contribution vector per slot and training traffic | Full map JSON |
| 5. Matching | Match observed roles across aligned labelled experiments | TypeScript API |
| 6. Evaluation | Compare two equal-budget masking interventions on held-out rows | Worker and Expert map |
| 7. Strategy | Flag operations touching sensitive or unprofiled slots | TypeScript API |
| 8. MoE | Check layer, expert count and top-k before using an imported profile | Health panel |
| 9. Health | Preserve supported associations and optionally high-influence slots in pruning suggestions | Health panel |
| 10. Router calibration | Distil a labelled nonlinear teacher into a bounded update to one BF16 router row | Python simulator |
| 11. Router geometry | Highlight near-duplicate pairs involving protected slots and expose active zero-norm rows | Health panel and API |
| 12. Router audition | Compare four step sizes for ridge and neural proposals on labelled replay | Python simulator only. The separate native C++ audition remains unchanged |
| 13. Simulation | Refit distilled students and replay the selected packed result | Python worker |
| 14. Stabilization | Compare output refitting and two [channel mixes](EXPERT-ZERO.md#how-the-fixed-width-channel-mix-works) against six blends. Reject increased routed training or held-out drift | Python worker |
| 15. Benchmark | Optionally prioritize failures using separate reviewed calibration cases. Scores and alarms remain independent | Worker and report viewer |
| 16. Factuality | Learn error risk from pooled layer activations and logit margin | Worker and report viewer |
| 17. Neural readout | Compute integrated gradients for centered class logits and compare with shuffled labels | Python |
| 18. AIMER | Exclude protected slots from the original ranked suggestions | Health panel |
| 19. HOPE | Restrict the interaction matrix before solving and restore original slot IDs | Health panel |
| 20. Local Hessian quantization | Measure neural-weighted versus ordinary GGUF NVFP4 output error | TypeScript experiment |
| 21. Hadamard rotation | Repeat both tests in a rotated basis, undo rotation before scoring | TypeScript experiment |
| 22. Procrustes | Fit plain and neural-weighted transport on paired training activations | TypeScript experiment |
| 23. Patch algebra | Preserve byte conflicts, semantic conflicts and order hazards in strategy review | Deterministic API |
| 24. Structure verifier | Block strategy review on structural failures and incompatible layer counts | Deterministic API |

## Evaluation protocol

- The [classifier](../weightlab_translation/neural.py) learns from measured dispatches. [Attribution](../weightlab_translation/sensitivity.py) integrates along a straight line from mean traffic to the standardized, clipped sample. Contributions sum to the change in the correct class logit minus the mean logit. Average by class and rank by mean absolute class contribution. Replace the lowest half by mean traffic in the classifier. Compare with replacing the least active half. This does not simulate removal from an LLM.
- The health view reserves statistically supported associations. It additionally reserves the top half by influence only when neural masking beats traffic masking and full accuracy beats chance and the shuffled-label control. This is a heuristic selected using that evaluation. Validate subsequent pruning on fresh data.
- The [refit](../weightlab_translation/refinement.py) uses at least 128 training rows. Every fifth row checks residual corrections fitted on the rest. Keep a row only if both parts improve after packing, then check the combined output. The initial student previously saw both parts. Only the external holdout measures generalization. No extra layer is inserted into the checkpoint.
- For labelled [router captures](SIMULATION.md), a 16-unit teacher sees all other logits. It scales focus examples for a second ridge proposal. Training selectivity and then traffic disruption determine the winner. Held-out failures can veto it. Unlabelled runs retain the existing response proxy.
- Error prediction requires at least 44 examples of each outcome in calibration. An inner split selects the mixture with the baseline. The reported outcomes never enter fitting. In benchmark JSON, supply optional `riskCalibration` with 88–8192 separately reviewed rows containing unique `id`, `after.failed`, `after.hallucinated` and `riskFeatures`. Include the same 1–64 finite measurements per case in `cases[].riskFeatures`. Use only features available before grading. Inputs are caller supplied. The benchmark comparator is constant calibration prevalence with ties in input order.

## Developer entry points

[Route advice](../src/engines/neural/routeAdvice.ts) accepts full maps through `readProfile`. Use `compareProfiles` only with matching prompt IDs, label order and split. Use `reviewStrategy` with the actual plan, verifier report and patch ledger. The caller must establish checkpoint identity.

[Calibration experiments](../src/engines/neural/calibration.ts) recheck the ordered case and route digests with `activationWeights`. Training weights range from 1 to 2. `alignedTransport` requires explicit widths. `quantizationAudit` expects one 64-value weight block and aligned activations with at least 32 held-out rows. The returned errors do not authorize format conversion. These functions are opt-in research APIs.

[Regression tests](../tests/browser/integration/neural.test.ts) use the [Qwen4 token IDs](../tests/fixtures/qwen4-routes.json). The little-endian float32 fixture contains the first 64 layer-zero input coordinates for each of 128 corresponding rows, then the first 64 entries of router row 64. The pinned RadixArk/Qwen4-35B-A3B-NVFP4 source is Apache-2.0. The extracted slice is decoded to float32 for the tests. The solver test uses empirical co-selection to check indexing only. Production HOPE requires its own measured interaction matrix.

## Updated experiments

- [Expert Zero](EXPERT-ZERO.md#training-coverage-and-packing) selects complete donor neuron pairs on calibration inputs, covers more training rows and searches adjacent NVFP4 scales. The [full-model trial](EXPERT-ZERO.md#full-model-trial) executes a separate dense edit through all 24 Qwen2.5 layers.
- HOPE scans for improving one-for-one swaps until stable or until a layer-sized scan budget expires. When all two-for-two exchanges exceed two million combinations, the solver ranks each slot by its cheapest single exchange and tries all pairs among up to 24 endpoints on each side. The UI reports stability separately from convergence of the continuous relaxation. Local stability makes no global optimality claim.
- Narrowing Procrustes starts at the cross-covariance polar factor. For at most 128 source features, at least as many rows as features and sufficient compute budget, it also tests the orthogonal projection of a damped least-squares map. Both this seed and bounded projected descent must lower the paired residual. Large problems can exhaust the compute budget before any refinement. Widening retains the closed form.

The Qwen4 fixture tests include recovering 16 known coordinates from 32 on 64 unseen activations. A separate test uses the centered activation Gram as a search diagnostic. Its objective fell from 2.4963 to 1.6378 after a pair swap. These tests measure numerical recovery and search behavior. They cannot predict cross-model alignment or the accuracy of a pruned model.

## Next validation

Compare profiles across independently captured donor and receiver runs. Measure held-out generation after each proposed change, including matched controls and unrelated tasks. Keep research APIs opt-in until replicated. Native parity requires a separate C++ implementation and cross-platform replay checks.
