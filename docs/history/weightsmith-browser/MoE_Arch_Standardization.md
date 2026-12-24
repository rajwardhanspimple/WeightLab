> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../README.md), [integrated browser guide](../../BROWSER-WORKBENCH.md), [actual integration QA](../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../ARCHIVE-PROVENANCE.md#uploaded-source).

# MoE_Arch_Standardization.md
## Technical Standardization Report: GGUF & SafeTensors Mixture-of-Experts (MoE) Tensor Layouts, Gate/Expert Indexing, and Lossless `.expx` → `.moex` Container Specification

**Version:** 1.0  
**Scope:** Cross-architecture tensor layout normalization and zero-loss binary expert extraction for all eight Mixture-of-Experts (MoE) taxonomy families, standardizing the `.expx` (Expert Exchange) JSON manifest schema into **`.moex` (MOEX v1)** as the sole canonical standalone binary file format.

---

## 1. Executive Summary

Modern Mixture-of-Experts (MoE) checkpoints diverge sharply across runtime ecosystems in how they name, pack, transpose, quantize, and index gating networks ("routers"), routed experts, shared experts, and load-balancing bias vectors:

1. **GGUF v3 (`llama.cpp` / GGML):** Collapses all routed experts per transformer block into **contiguous 3D stacked tensors** (`blk.{N}.ffn_{gate,up,down}_exps.weight` or fused `blk.{N}.ffn_gate_up_exps.weight`) where the slowest-varying axis `ne[2]` is the expert index $E \in [0, N_{\text{exp}} - 1]$, while keeping the router (`blk.{N}.ffn_gate_inp.weight`), auxiliary-loss-free score correction bias (`blk.{N}.exp_probs_b.bias`), and shared experts (`blk.{N}.ffn_*_shexp.weight`) as separate high-precision or block-aligned tensors.
2. **Hugging Face SafeTensors (PyTorch State Dicts):** Stores an 8-byte little-endian header length followed by a UTF-8 JSON index mapping each tensor to `{ dtype, shape, data_offsets: [begin, end] }`. Most architectures (Mixtral, DeepSeekMoE/V2/V3, Qwen2-MoE, Qwen3-MoE) store **unstacked 2D tensors per expert** (`experts.{j}.w1/w2/w3` or `experts.{j}.gate_proj/up_proj/down_proj`), whereas newer ultra-sparse checkpoints increasingly adopt **fused 3D expert tensors** (`experts.gate_up_proj`, `experts.down_proj`) and per-block FP8 inverse scale sidecars (`*.weight_scale_inv`).
3. **Zero-Loss Requirement:** Any dequantization to FP32 followed by re-quantization destroys quantization scales, sub-scales, and mantissa grids—especially in sub-byte block formats like **NVFP4** (64 weights / 36 bytes), **MXFP4** (32 weights / 17 bytes), **Q4_K** (256 weights / 144 bytes), and **FP8 E4M3** blockwise quantized checkpoints. A lossless extraction container MUST copy **raw untouched native binary blocks** verbatim, preserve exact dimension ordering (`logicalShape` + `ggufNe`), capture exact FP32/FP16 router rows and family sidecars, align every tensor blob to **64-byte SIMD/mmap boundaries**, and verify every byte with **SHA-256**.
4. **Canonical Output Decision (`.expx` Schema → `.moex` Final File Only):** The **`.expx` (Expert Exchange)** JSON Schema (Draft 2020-12, codified in `schemas/moex.schema.json`) defines the canonical interoperable manifest structure for metadata headers, tensor blobs, indexing provenance, and cryptographic checksums. Every serialized archive emitted on disk MUST use the **`.moex` (MOEX v1)** binary container format exclusively (`MOEX\x01\x00\x00\x00` 64-byte header + 64-byte-aligned JSON manifest conforming to the `.expx` schema + 64-byte-aligned raw binary payload).

---

## 2. GGUF v3 MoE Tensor Layout & Indexing Standard (`llama.cpp` / GGML)

### 2.1 Dimension Ordering & Memory Contiguity

GGUF/GGML stores tensor dimensions in **innermost-first (fastest-varying first)** order `ne = [ne[0], ne[1], ne[2], ne[3]]`, which is the exact reverse of PyTorch/NumPy/SafeTensors row-major `shape = [d_outer, ..., d_inner]`:

| Representation | 2D Matrix Shape | 3D Stacked MoE Expert Tensor (`ffn_gate_exps`) |
| :--- | :--- | :--- |
| **GGUF (`ne[]`)** | `[n_in, n_out]` | `[n_embd, n_ff_exp, n_expert]` (with `ne[3] = 1`) |
| **SafeTensors / PyTorch (`shape[]`)** | `[n_out, n_in]` | `[n_expert, n_ff_exp, n_embd]` |

Because `ne[2]` (`n_expert`) is the **outermost (slowest-varying) axis** in GGUF:
- Each individual expert $E \in [0, N_{\text{exp}} - 1]$ occupies a **strictly contiguous byte plane** inside the 3D tensor.
- For any block-quantized dtype with `blockElements` $B_e$ and `bytesPerBlock` $B_b$ (where $N_{\text{plane}} = ne[0] \times ne[1]$ is an exact multiple of $B_e$):

$$\text{expertPlaneBytes} = \frac{ne[0] \times ne[1]}{B_e} \times B_b$$

$$\text{byteRange}(E) = \Big[\text{tensorDataOffset} + E \cdot \text{expertPlaneBytes},\;\; \text{tensorDataOffset} + (E + 1) \cdot \text{expertPlaneBytes}\Big)$$

This guarantees **zero cross-expert quantization block bleed**: slicing raw bytes for expert $E$ never splits an NVFP4 (64-weight), MXFP4 (32-weight), or K-quant (256-weight) super-block across neighboring experts.

### 2.2 Canonical GGUF MoE Tensor Naming Reference

| Functional Role | GGUF v3 Tensor Name | Rank & `ne[]` Dimensions | Typical Precision | Indexing & Lossless Extraction Rule |
| :--- | :--- | :--- | :--- | :--- |
| **Router / Gate Network** | `blk.{N}.ffn_gate_inp.weight` | 2D `[n_embd, n_expert]` | `F32` (or `F16`) | Row $E$ lives at offset $E \times ne[0] \times \text{sizeof(dtype)}$. Must NEVER be quantized; copy exact bytes for expert $E$'s routing vector. |
| **Router Score-Correction Bias** | `blk.{N}.exp_probs_b.bias` | 1D `[n_expert]` | `F32` | Scalar element $E$ at offset $E \times 4$. Critical for DeepSeek-V3 / Qwen `noaux_tc` auxiliary-loss-free balancing ($\text{TopK}(\text{logits} + b)$). |
| **Routed Expert Gate (SwiGLU $W_1$)** | `blk.{N}.ffn_gate_exps.weight` | 3D `[n_embd, n_ff_exp, n_expert]` | Native (`NVFP4`, `Q4_K`, `Q6_K`, `F16`, `BF16`, `F8_E4M3`) | Contiguous plane $E$ along `ne[2]`. Copy raw bytes verbatim. |
| **Routed Expert Up (SwiGLU $W_3$)** | `blk.{N}.ffn_up_exps.weight` | 3D `[n_embd, n_ff_exp, n_expert]` | Native | Contiguous plane $E$ along `ne[2]`. Copy raw bytes verbatim. |
| **Routed Expert Down ($W_2$)** | `blk.{N}.ffn_down_exps.weight` | 3D `[n_ff_exp, n_embd, n_expert]` | Native | Contiguous plane $E$ along `ne[2]`. Copy raw bytes verbatim. |
| **Fused Gate+Up Expert Stack** | `blk.{N}.ffn_gate_up_exps.weight` | 3D `[n_embd, 2 \cdot n_ff_exp, n_expert]` | Native | Contiguous plane $E$ along `ne[2]`; preserves fused interleaved/concatenated layout via role `ffn_gate_up_fused` without splitting blocks. |
| **Shared Expert Gate ($W_{1,\text{sh}}$)** | `blk.{N}.ffn_gate_shexp.weight` | 2D `[n_embd, n_ff_shexp]` | Native | Always-active sidecar (DeepSeekMoE, Qwen2-MoE); attached wholesale as `shared_gate`. |
| **Shared Expert Up ($W_{3,\text{sh}}$)** | `blk.{N}.ffn_up_shexp.weight` | 2D `[n_embd, n_ff_shexp]` | Native | Always-active sidecar; attached wholesale as `shared_up`. |
| **Shared Expert Down ($W_{2,\text{sh}}$)** | `blk.{N}.ffn_down_shexp.weight` | 2D `[n_ff_shexp, n_embd]` | Native | Always-active sidecar; attached wholesale as `shared_down`. |
| **Shared Expert Input Gate** | `blk.{N}.ffn_gate_inp_shexp.weight` | 1D/2D `[n_embd]` or `[n_embd, 1]` | `F32` / `F16` | Sigmoid modulation vector for shared expert output (Qwen2-MoE); attached as `shared_router_gate`. |

### 2.3 Quantization Block Alignment Matrix

Lossless extraction requires exact block geometry validation before raw byte slicing:

| Quantization Format | GGML Type ID | Block Elements ($B_e$) | Bytes per Block ($B_b$) | Bits / Weight | Lossless Slice Requirement |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **NVFP4 (E2M1 + UE4M3)** | `40` | `64` | `36` | `4.50` | $(ne[0] \cdot ne[1]) \bmod 64 = 0$ |
| **MXFP4 (E2M1 + E8M0)** | `39` | `32` | `17` | `4.25` | $(ne[0] \cdot ne[1]) \bmod 32 = 0$ |
| **Q4_K** | `12` | `256` | `144` | `4.50` | $(ne[0] \cdot ne[1]) \bmod 256 = 0$ |
| **Q6_K** | `14` | `256` | `210` | `6.5625` | $(ne[0] \cdot ne[1]) \bmod 256 = 0$ |
| **Q8_0** | `8` | `32` | `34` | `8.50` | $(ne[0] \cdot ne[1]) \bmod 32 = 0$ |
| **F8_E4M3 / FP8** | `43` | `1` (or `128×128` tile scale) | `1` | `8.00` | Must co-extract `weight_scale_inv` sidecar if present |
| **BF16 / F16** | `30` / `1` | `1` | `2` | `16.00` | Exact 2-byte element stride |
| **F32** | `0` | `1` | `4` | `32.00` | Exact 4-byte element stride (router standard) |

---

## 3. Hugging Face SafeTensors MoE Layout & Indexing Standard

### 3.1 Binary Header & Zero-Copy `data_offsets`

A `.safetensors` file (or sharded `model.safetensors.index.json` collection) consists of:
1. **Bytes `[0..8)`:** Little-endian `uint64` header size `N`.
2. **Bytes `[8..8+N)`:** UTF-8 JSON dictionary mapping each tensor key to `{ "dtype": "BF16" | "F8_E4M3" | ..., "shape": [...], "data_offsets": [begin, end] }`, plus optional `__metadata__`.
3. **Bytes `[8+N..EOF)`:** Contiguous raw tensor byte buffer where each tensor's exact slice is `[8 + N + begin, 8 + N + end)`.

Because `data_offsets` gives direct byte ranges, an extractor can `mmap` or `File.slice()` **only** the requested layer and expert index without loading multi-hundred-gigabyte checkpoints into RAM.

### 3.2 Architecture-Specific SafeTensors Naming Conventions

| Architecture | Router / Gate Tensor | Router Bias / Auxiliary | Routed Expert Tensor Pattern | Shared Expert Tensor Pattern | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Mixtral (8×7B / 8×22B)** | `model.layers.{i}.block_sparse_moe.gate.weight` | None (aux loss during training) | `model.layers.{i}.block_sparse_moe.experts.{j}.{w1,w3,w2}.weight` | None | `w1` = gate, `w3` = up, `w2` = down. Unstacked 2D per expert. |
| **DeepSeekMoE / DeepSeek-V2 / V3 / R1** | `model.layers.{i}.mlp.gate.weight` | `model.layers.{i}.mlp.gate.e_score_correction_bias` | `model.layers.{i}.mlp.experts.{j}.{gate_proj,up_proj,down_proj}.weight` (+ `*.weight_scale_inv` for FP8) | `model.layers.{i}.mlp.shared_experts.{gate_proj,up_proj,down_proj}.weight` | Fine-grained (64–256 routed experts), sigmoid affinity + group-limited top-k + bias-balanced (`noaux_tc`). |
| **Qwen2-MoE / Qwen3-MoE / Qwen4-MoE** | `model.layers.{i}.mlp.gate.weight` | Optional `e_score_correction_bias` | `model.layers.{i}.mlp.experts.{j}.{gate_proj,up_proj,down_proj}.weight` (or fused `experts.gate_up_proj`) | `model.layers.{i}.mlp.shared_expert.{gate_proj,up_proj,down_proj}.weight` + `shared_expert_gate.weight` | Qwen3-MoE drops shared expert in favor of 128 fine-grained routed experts (top-8); Qwen2-MoE retains sigmoid-gated shared expert. |
| **Llama-4 / Fused 3D SafeTensors** | `model.layers.{i}.feed_forward.router.weight` | Optional | `model.layers.{i}.feed_forward.experts.gate_up_proj` & `down_proj` (3D `[n_expert, ...]`) | `model.layers.{i}.feed_forward.shared_expert.*` | Leading axis `shape[0] = n_expert` enables single-range slice per expert. |
| **Switch Transformer / GShard** | `encoder.block.{i}.layer.1.mlp.router.classifier.weight` | Capacity factor metadata | `...mlp.experts.expert_{j}.{wi,wo}.weight` | None | Top-1 (Switch) or Top-2 (GShard) token-choice routing; GeLU/ReLU 2-matrix FFN (`wi`/`wo`). |

---

## 4. Universal Mapping Across All Eight MoE Taxonomy Families

To guarantee that one single standalone format extracts experts cleanly from **any** MoE model family without architectural data loss, every `.moex` manifest binds its extracted tensor blobs to one of the eight canonical families and preserves family-specific routing descriptors and sidecars:

| # | MoE Family ID | Gate / Router Representation Preserved | Expert & Sidecar Tensors Preserved | Canonical Research Basis |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `dense_classical` | Full-ensemble softmax gate row (`router_row`) | Expert FFN projections (`ffn_gate`, `ffn_up`, `ffn_down`) | Jacobs et al. (1991); Shazeer et al. (ICLR 2017) |
| 2 | `topk_token_choice` | Exact F32/F16 router row + `topK`, `capacityFactor`, `auxLossCoeff` | Routed SwiGLU/fused projections (`ffn_gate`, `ffn_up`, `ffn_down` or `ffn_gate_up_fused`) | GShard (2020), Switch (2021), Mixtral (2024), Qwen MoE |
| 3 | `expert_choice` | Transposed expert-to-token router column (`router_row`) + `expertCapacityTokens` | Routed expert projections (perfect load balance, no aux loss) | Zhou et al., Expert Choice Routing (NeurIPS 2022) |
| 4 | `soft_differentiable` | Slot-assignment dispatch/combine weights (`soft_slot_phi`) + `numSlotsPerExpert`, `otIterations`, `dirichletAlpha` | Differentiable expert projections (no discrete argmax) | Soft MoE (ICLR 2024), DOT-MoE (ICML 2026), DirMoE (ICLR 2026) |
| 5 | `fine_grained_shared` | Fine-grained router row + `e_score_correction_bias` (`router_bias`) + `sharedExpertCount`, `routedScalingFactor` | Fine-grained routed projections + always-on `shared_gate`, `shared_up`, `shared_down`, `shared_router_gate` | DeepSeekMoE (ACL 2024), DeepSeek-V2 / V3 |
| 6 | `mixture_of_depths` | Scalar per-layer token-skip router (`mod_router_row`) + `modCapacityRatio` | Compute-block FFN/expert projections + optional attention-skip metadata | Raposo et al., Mixture-of-Depths (2024), p-MoD, RankMoD |
| 7 | `hierarchical_multilevel` | Coarse task/domain router + fine expert router (`router_row`, `hierarchical_coarse_router`) + `hierarchyLevels`, `loraRank` | Base expert projections + optional LoRA adapter pairs (`lora_a`, `lora_b`) | HMoRA (ICLR 2025), LayerMoE (ACL 2025) |
| 8 | `multimodal_structured` | Modality-aware / cross-modal router row + `modalities[]`, `modalityRoutingPolicy` | Modality-specific or shared-width expert projections (`ffn_*`, `modality_projector`) | LIMoE (NeurIPS 2022), MoE-LLaVA (2024), CuMo, Uni-MoE |

---

## 5. Cross-Format Canonical Normalization Rules (GGUF ↔ SafeTensors ↔ `.moex`)

When WeightLab extracts an expert from either GGUF or SafeTensors into `.moex`:

1. **Canonical Role Mapping:**
   - Mixtral `w1` / DeepSeek `gate_proj` / GGUF `ffn_gate_exps` → role `ffn_gate`
   - Mixtral `w3` / DeepSeek `up_proj` / GGUF `ffn_up_exps` → role `ffn_up`
   - Mixtral `w2` / DeepSeek `down_proj` / GGUF `ffn_down_exps` → role `ffn_down`
   - Fused `gate_up_proj` / GGUF `ffn_gate_up_exps` → role `ffn_gate_up_fused`
   - Router `ffn_gate_inp` / `block_sparse_moe.gate` / `mlp.gate` → role `router_row` (single row $E$ sliced losslessly)
   - Router Bias `exp_probs_b.bias` / `e_score_correction_bias` → role `router_bias` (scalar $E$ sliced losslessly)
   - Shared Experts `ffn_*_shexp` / `shared_experts.*` / `shared_expert_gate` → roles `shared_gate`, `shared_up`, `shared_down`, `shared_router_gate`
   - FP8 Block Scales `*.weight_scale_inv` → role `quant_scale_sidecar` (linked to parent tensor via `scaleTensorId`)
2. **Exact Source Provenance Preservation:** Every tensor descriptor inside the `.moex` manifest retains its original `sourceTensorName`, `sourceFormat` (`gguf` | `safetensors`), `sourceLayoutStandard`, `sourceByteOffset`, `logicalShape` (row-major), and `ggufNe` (innermost-first).
3. **Strict 64-Byte Alignment & Zero-Copy Layout:** Every tensor blob in the `.moex` binary payload starts at a 64-byte-aligned offset (`payloadOffset % 64 === 0`), supporting AVX-512 / Apple Silicon AMX / CUDA DMA aligned memory mapping directly off disk.
4. **Two-Tier Cryptographic Verification:**
   - **Per-Tensor SHA-256:** Every extracted projection, router row, and sidecar stores its exact 64-hex SHA-256 digest.
   - **Payload-Wide SHA-256:** Stored both in the JSON manifest (`integrity.payloadSha256`) and duplicated in raw 32-byte binary form inside bytes `[32..64)` of the 64-byte fixed `MOEX` header, guaranteeing single-bit tamper and corruption detection on read.

---

## 6. `.expx` (Expert Exchange) JSON Schema → Final `.moex` Binary Container

To unify clean, interoperable JSON metadata (`.expx` Expert Exchange schema) with zero-copy, 64-byte-aligned binary performance in a **single self-contained file**, WeightLab binds the **`.expx` JSON Schema (Draft 2020-12)** directly as the manifest section of **`.moex` (MOEX v1)** — **and emits `.moex` files exclusively**:

```text
+-------------------------------------------------------------------+
|  [0 .. 64)    Fixed 64-Byte MOEX v1 Binary Header                 |
|               - Bytes 0..7:   Magic "MOEX" + v1.0 (01 00 00 00)   |
|               - Bytes 8..11:  Flags (0x1 = BIT_EXACT_RAW,         |
|                                      0x2 = INCLUDES_ROUTER,       |
|                                      0x4 = INCLUDES_SIDECARS,     |
|                                      0x8 = ALIGNED_64B)           |
|               - Bytes 12..15: uint32 manifestByteLength           |
|               - Bytes 16..23: uint64 totalPayloadByteLength       |
|               - Bytes 24..27: uint32 expertCount                  |
|               - Bytes 28..31: uint32 tensorCount                  |
|               - Bytes 32..63: Raw 32-byte SHA-256 of Payload      |
+-------------------------------------------------------------------+
|  [64 .. P)    UTF-8 JSON Manifest conforming to schemas/moex.     |
|               schema.json (.expx-1.0-to-moex-v1) + zero-pad to    |
|               next 64-byte boundary P                             |
+-------------------------------------------------------------------+
|  [P .. EOF)   64-Byte-Aligned Raw Untouched Quantized Tensor      |
|               Blobs (0 bits lost; zero dequantization/requant)    |
+-------------------------------------------------------------------+
```

### Canonical Schema File
The complete, machine-verifiable **Draft 2020-12 JSON Schema** for `.expx` → `.moex` is stored at `/schemas/moex.schema.json` and enforced at runtime inside WeightLab's `.moex` codec (`validateMoexManifestAgainstExpxSchema`) on every extraction and import.

---

## 7. Primary Technical Sources & References

1. **GGML / `llama.cpp` GGUF v3 Specification & `tensor_mapping.py`:** Stacked 3D MoE tensor conventions (`blk.{N}.ffn_{gate,up,down}_exps.weight`, `blk.{N}.ffn_gate_up_exps.weight`, `blk.{N}.ffn_gate_inp.weight`, `blk.{N}.ffn_*_shexp.weight`, `blk.{N}.ffn_gate_inp_shexp.weight`, `blk.{N}.exp_probs_b.bias`).
2. **Hugging Face SafeTensors Specification:** 8-byte header length prefix, JSON tensor index with `[begin, end]` `data_offsets`, zero-copy `mmap` lazy slicing.
3. **Mistral AI — Mixtral of Experts (arXiv:2401.04088):** Top-2 sparse token-choice MoE with unstacked `block_sparse_moe.gate` and `experts.{j}.{w1,w2,w3}` layout.
4. **DeepSeek-AI — DeepSeekMoE (ACL 2024, arXiv:2401.06066) & DeepSeek-V3 Technical Report (arXiv:2412.19437):** Fine-grained expert segmentation, always-active `shared_experts`, auxiliary-loss-free load balancing via `e_score_correction_bias`, and FP8 `weight_scale_inv` block scaling.
5. **Qwen Team — Qwen2-MoE / Qwen3-MoE Architecture:** Sigmoid-gated `shared_expert_gate` (Qwen2-MoE) and 128-expert top-8 fine-grained sparse routing (Qwen3/4-MoE).
6. **Extended MoE Taxonomy Standards:** Jacobs et al. (1991), Shazeer et al. (ICLR 2017, arXiv:1701.06538), GShard (arXiv:2006.16668), Switch Transformer (arXiv:2101.03961), Expert Choice Routing (NeurIPS 2022, arXiv:2202.09368), Soft MoE (ICLR 2024, arXiv:2308.00951), DOT-MoE (ICML 2026), DirMoE (ICLR 2026), Mixture-of-Depths (arXiv:2404.02258), HMoRA (ICLR 2025), LayerMoE (ACL 2025), LIMoE (NeurIPS 2022, arXiv:2206.02770), MoE-LLaVA (arXiv:2401.15947).
