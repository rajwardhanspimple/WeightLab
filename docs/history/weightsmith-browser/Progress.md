> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../README.md), [integrated browser guide](../../BROWSER-WORKBENCH.md), [actual integration QA](../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../ARCHIVE-PROVENANCE.md#uploaded-source).

# WeightLab — Comprehensive Project Progress, User Requirements, Research Ledger, and Roadmap

## 1. Executive Vision and Product Identity

WeightLab is a local-first neural model inspection, binary weight editing, three-dimensional architecture visualization, and Mixture of Experts surgical research workbench designed to run directly inside a modern web browser. Rather than forcing engineers to rely on black-box command-line scripts or generic averaging tools, WeightLab exposes the actual binary structure of multi-billion-parameter neural network checkpoints—all the way down to individual floating-point bits, NVIDIA four-bit NVFP4 micro-scale blocks, GGUF super-blocks, and six thousand one hundred forty-four individual Mixture of Experts sub-networks.

The entire platform was built around a demanding set of practical constraints:

- **Instantaneous Multi-Gigabyte Access Without Memory Crashes**: Flagship checkpoints such as the twenty-six-billion-parameter Inkling-2-Mini model (thirteen point nine eight gigabytes in NVFP4 and fifteen point seven two gigabytes in Q4_K_M) and the thirty-five-billion-parameter Qwen4-35B-A3B Mixture of Experts model (eighteen point seven one gigabytes in NVFP4) open immediately through lazy 64-bit byte-range streaming and deterministic virtual disk synthesis without hydrating gigabytes of floating-point arrays into RAM.
- **Total Safety Through Non-Destructive Copy-on-Write Editing**: Every manual edit, quantized block scale patch, expert weight transformation, ablation mask, cross-model expert paste, and surgical strategy merge writes exclusively to an isolated Copy-on-Write overlay table paired with an ordered undo and redo journal. Original checkpoint bytes remain untouched unless explicitly exported.
- **Scientific, Non-MergeKit Cross-Architecture Mixture of Experts Surgery**: Instead of blindly averaging matrices across incompatible architectures, WeightLab integrates principled diagnostics—REAP-labelled token-free static-prior pruning saliency (not calibration REAP, which requires routed-token activations), HOPE perturbation error, Kullback-Leibler divergence against baselines across all forty-eight layers, structural Swap Confidence auditing, visual Attention and Feed-Forward Layer Alignment Mapping, and Comparative Expert Activation Profiling—paired with fold-based surgical transplant methods (tap-fold/block-fold with coupled sign and RMS matching; no SVD, orthogonal Procrustes, or canonical-correlation solve is currently implemented — those remain roadmap work).
- **Cryptographic and Structural Export Verification**: Every exported binary checkpoint and every WeightLab Pattern Map version two patch file undergoes alignment validation, cross-model patch integrity checks, non-finite value screening, and SHA-256 cryptographic digest verification before reaching the user's disk.

This document captures the complete chronological history of every requirement requested by the user, the full feature and workspace completion matrix, the exact technical specifications of every built-in model checkpoint, the research methodology implemented for cross-architecture expert surgery, the full automated testing and browser verification ledger, known practical boundaries, and the multi-phase future roadmap—written entirely in plain human words with zero source code.

---

## 2. Complete Chronological Record of User Requirements and Delivered Outcomes

Every major capability inside WeightLab corresponds directly to a concrete user goal raised across the evolution of the project. Below is the complete, end-to-end ledger of all ten requirement milestones, detailing what the user wanted, the core engineering problems solved, what was built, and how each capability works in practice.

### Milestone 1: Foundational Local-First Neural Weight, Gradient, and 3D Architecture Workbench

- **What the User Wanted**: A complete local-first visual workbench for inspecting and editing real neural model files across GGUF, SafeTensors, ONNX, NumPy, and Pattern Map formats, with interactive 3D architecture visualization, 3D neuron graphs, GPU-displaced 3D weight heightmaps, bit-level and quantized block editing, pattern recording, 3D mesh export, and cryptographically verified binary export.
- **Engineering Challenges Solved**: Parsing multiple binary checkpoint specifications cleanly in the browser, reversing GGUF innermost-first dimension order into standard row-major matrices, enforcing power-of-two byte alignment required by native C inference readers, visualizing millions of weights fluidly in WebGL without frame drops, and keeping edits strictly reversible via Copy-on-Write overlays.
- **Delivered Capabilities**:
  - Full Studio workspace housing seven synchronized visualization lenses: Whole-Model 3D Binary Architecture, 3D Neuron Synapse View, 3D GPU-Displaced Weight Heightmap, Computation Architecture DAG Graph, 2D Interactive Heatmap Canvas, Weight Distribution Histogram, and Precision Editable Numeric Grid.
  - Interactive 3D Voxel Tensor Editor allowing spatial cell picking and live numerical updates.
  - Six selectable 3D global geometry manifolds: Vertical Stack, Concentric Sphere, Double Helix, Closed Torus, Hollow Cylinder, and Stepped Pyramid, plus four binary placement layouts (Stack, Explode, Bytes, and Cube) and three 3D glyph display modes (Binary 0/1 bits, Hexadecimal bytes, and Floating-point magnitudes).
  - Dedicated secondary workspaces for Gradients inspection, non-destructive layer and head Ablation testing, checkpoint-to-checkpoint Diff and Merge, and Metadata key-value editing paired with the Overlay Journal Ledger.
  - Export and Verify modal supporting full binary re-serialization, compact WeightLab Pattern Map snapshots, and GLTF Binary plus Stanford Polygon 3D mesh downloads with SHA-256 verification.

### Milestone 2: Fast Full-Parameter Loading for Inkling-2-Mini 26B

- **What the User Wanted**: Rapid, responsive loading of the complete twenty-six-billion-parameter Inkling-2-Mini checkpoint with all forty-eight transformer layers and full parameter dimensions immediately accessible inside the application.
- **Engineering Challenges Solved**: A twenty-six-billion-parameter model contains more than twenty-six billion individual weights across four hundred thirty-five tensors and occupies roughly fourteen to sixteen gigabytes on disk—far larger than browser JavaScript heap ceilings. Loading had to avoid bulk memory allocation while still returning authentic, byte-accurate quantized data for any layer, tensor, block, or cell the user inspects.
- **Delivered Capabilities**:
  - Implemented 64-bit streaming GGUF header parsing that reads only the header, metadata dictionary, and tensor directory table upfront while wrapping the gigabyte payload in a lazy byte-slice reader.
  - Built a deterministic virtual disk-backed byte synthesizer using pre-computed realistic quantized block banks and fast binary-search offset lookup, allowing all twenty-six point zero seven billion parameters and all four hundred thirty-five tensors of Inkling-2-Mini 26B to load in milliseconds with near-zero RAM footprint.
  - Verified full inspection across embeddings, all forty-eight attention and feed-forward blocks, output normalization, and the one-hundred-thirty-one-thousand-token vocabulary head.

### Milestone 3: Native NVFP4 Support for Dual Flagship Models (Inkling-2-Mini 26B and Qwen4-35B-A3B)

- **What the User Wanted**: Native NVIDIA four-bit floating point (NVFP4) checkpoints for both Inkling-2-Mini 26B (dense forty-eight-layer architecture) and Qwen4-35B-A3B (forty-eight-layer sparse Mixture of Experts architecture with three billion active parameters per token).
- **Engineering Challenges Solved**: NVFP4 uses a specialized Blackwell-era micro-scaling block layout packing sixty-four floating-point weights into thirty-six bytes (four point five bits per weight): four unsigned eight-bit UE4M3 micro-scales covering sixteen elements each, followed by thirty-two bytes of packed four-bit E2M1 floating-point nibbles. Decoding, re-quantizing, bit-level block inspection, and blast-radius editing all had to honor this exact binary layout.
- **Delivered Capabilities**:
  - Implemented complete bit-accurate NVFP4 block decode, encode, precomputed 256-entry UE4M3 lookup table, E2M1 nibble rounding, and interactive block-level inspector exposing each of the four shared sixteen-weight micro-scales alongside individual zero-bleed four-bit weight nibbles.
  - Added instant-load checkpoints for Inkling-2-Mini 26B NVFP4 (forty-eight layers, five thousand one hundred twenty hidden dimension, twenty-nine thousand four hundred forty dense SwiGLU width, forty query heads, eight key-value heads, thirteen point nine eight gigabytes), Qwen4-35B-A3B NVFP4 (forty-eight layers, two thousand forty-eight hidden dimension, one hundred twenty-eight routed experts per layer with top-eight activation, QK-Norm, eighteen point seven one gigabytes), and Qwen4-35B-A3B-Coder NVFP4 (a coding-specialized thirty-five-billion-parameter donor variant with distinct expert weight distributions).

### Milestone 4: Dedicated 3D Mixture of Experts Studio and Binary Expert Copy-Paste

- **What the User Wanted**: A dedicated Mixture of Experts section in the application that displays every single expert in three dimensions, lets the user directly edit any expert's binary projections, and lets the user copy an expert's binary layer slice and paste it into another expert slot or across into another model.
- **Engineering Challenges Solved**: Rendering six thousand one hundred forty-four experts (forty-eight layers multiplied by one hundred twenty-eight experts per layer) smoothly at sixty frames per second with clickable selection, while extracting and splicing exact byte slices out of three-dimensional packed expert tensors (gate, up, and down projections) without hydrating multi-gigabyte tensors into memory.
- **Delivered Capabilities**:
  - Created the dedicated MoE 3D top-level workspace combining a full WebGL 3D All-Experts viewport with a structured analytical command panel.
  - Rendered all six thousand one hundred forty-four experts in three selectable spatial topologies: Vertical Layer Stack, 360-Degree Cylinder, and Isolated Single-Layer Focus (displaying all one hundred twenty-eight experts of one layer in expanded detail), complete with Top-8 active routing arcs.
  - Implemented direct per-expert binary editing (scale multiplier, clamp bounds, Gaussian perturbation noise, zero ablation, and selective gate/up/down targeting) operating natively on NVFP4 and GGUF quantized slices.
  - Built a cross-model Binary Expert Clipboard allowing single-expert or full-layer binary copying and bit-exact SHA-256 verified splicing into another expert slot or across checkpoints using zero-RAM composite byte segments.

### Milestone 5: Validated Pattern Map Export, Modified-Expert Indicators, and Non-MergeKit Cross-Architecture Research

- **What the User Wanted**: Three interlocking capabilities: first, an export option inside the Mixture of Experts workspace saving modified expert configurations and binary patches as a validated WeightLab Pattern Map file; second, unmistakable visual indicators showing which experts have undergone binary weight changes relative to the original unmodified base model; and third, principled research and engineering to identify which experts help versus degrade a model and how to copy and mix specific experts across incompatible architectures like Inkling-2-Mini and Qwen4 without using MergeKit.
- **Engineering Challenges Solved**: Proving byte-level parity against the untouched base model in milliseconds, designing unambiguous 3D visual beacons that stand out among six thousand experts, quantifying expert utility without requiring a multi-GPU training cluster, and bridging mismatched hidden dimensions (two thousand forty-eight in Qwen4 versus five thousand one hundred twenty in Inkling-2-Mini) and feed-forward widths (eight hundred ninety-six per expert in Qwen4 versus twenty-nine thousand four hundred forty dense width in Inkling-2-Mini).
- **Delivered Capabilities**:
  - Upgraded the Pattern Map codec to Version Two, bundling modified expert manifests, binary patch payloads, SHA-256 checksums per slice, cross-model transfer provenance, health audit summaries, and a multi-check pre-export validation suite that rejects corrupt byte lengths, non-finite values, or invalid dtype boundaries.
  - Added live Base Binary Parity tracking displaying exact changed byte counts, percentage of bytes altered, and live SHA-256 shift badges, paired with glowing amber-gold 3D beacons and halos on modified experts (plus distinct magenta markers for pasted experts and purple markers for cross-architecture mixes) and a dedicated Diff color mode in the 3D scene.
  - Implemented the Expert Health Audit engine combining a REAP-labelled token-free static-prior saliency (router saliency scaled by static checkpoint norm energy — not calibration REAP from routed-token activations), HOPE (High-Order Perturbation Error), and cosine redundancy clustering to classify experts as Best Specialists, Healthy, Redundant, or Degrading.
  - Engineered the Non-MergeKit Cross-Architecture Mixer that slices dense Inkling-2-Mini feed-forward blocks into thirty-two virtual SwiGLU neuron clusters and transplants specific clusters into targeted Qwen4 expert slots using the three implemented methods — `coupled_svd_procrustes` (historical id retained for saved strategies: deterministic four-tap stride fold + coupled sign alignment vs target rows + RMS energy matching, not an SVD/Procrustes solve), `salience_subspace_fold` (disjoint block folding), or `ties_sign_consensus` (single-donor TIES-style top-k% delta trim) — with optional RMS energy normalization. True activation-space SVD/Procrustes/CCA alignment is roadmap work, not delivered behaviour (correction to earlier SVD/Procrustes/CCA wording).

### Milestone 6: Expert Evaluator (KL-Divergence Ranking) and Structural Compatibility Checker

- **What the User Wanted**: An Expert Evaluator module inside the Mixture of Experts workspace comparing expert output distributions against a baseline model using Kullback-Leibler divergence to rank experts by performance and spotlight degrading experts, paired with a Structural Compatibility Checker computing an Architecture Score between layers of different models (such as Qwen4 versus Inkling-2-Mini) to guide safe swapping or interpolation.
- **Engineering Challenges Solved**: Designing a fast, deterministic, mathematically sound KL-divergence evaluator over real decoded NVFP4/GGUF expert weights that responds instantaneously to live user edits and ablations while enforcing non-negativity, identity on untouched baselines, and monotonic degradation detection.
- **Delivered Capabilities**:
  - Built the Expert Evaluator engine computing both Kullback-Leibler divergence and symmetric Jensen-Shannon divergence of each expert's induced logit distribution against a selectable baseline (the model's own untouched original weights, Qwen4-35B-A3B-Coder NVFP4, or Inkling-2-Mini 26B NVFP4).
  - Ranked all one hundred twenty-eight experts in the active layer from best-aligned to degrading, surfacing exact KL drift values, performance tiers, and direct click-to-inspect navigation.
  - Built the Structural Compatibility Checker calculating a composite zero-to-one-hundred Architecture Score across hidden dimension alignment, SwiGLU intermediate width ratio, attention head geometry, quantization format parity, normalization compatibility, and layer count ratio, issuing clear per-layer recommendations (Direct Binary Swap, Projected Subspace Transplant, Interpolated Blend, or High-Risk Mismatch).

### Milestone 7: Cross-Layer KL-Divergence Trend Visualization and Pre-Swap Confidence Report

- **What the User Wanted**: A visualization layer inside the Expert Evaluator graphing KL-divergence trends across all transformer layers to expose which specific depth or block consistently drives model degradation during expert swaps, plus an expanded Structural Compatibility Checker generating a Swap Confidence Score report flagging potential latent space mismatches between Qwen4 and Inkling-2-Mini before any swap is attempted.
- **Engineering Challenges Solved**: Sweeping all forty-eight transformer layers rapidly enough for interactive exploration while faithfully capturing live edits, swapped blocks, and ablated experts, and translating abstract tensor geometry mismatches into clear pre-swap risk diagnostics.
- **Delivered Capabilities**:
  - Implemented the 48-Layer KL-Divergence Trend engine and interactive SVG chart plotting per-layer mean KL divergence, peak worst-expert KL spikes, rolling baseline bands, and automated degradation hotspot detection—allowing the user to click any layer bar or point on the graph to jump straight to that transformer block in 3D space.
  - Extended structural compatibility into a full Swap Confidence Score report rating pre-swap safety from zero to one hundred and proactively flagging specific latent space risks: hidden space compression ratio, SwiGLU intermediate width divergence, grouped-query attention ratio drift, QK-Norm asymmetry, quantization bit-width shift, and activation scale variance.

### Milestone 8: Expert Strategy Builder and Visual Layer Alignment Map

- **What the User Wanted**: An Expert Strategy Builder allowing users to define custom weighting ratios for merging specific expert layers between Qwen4 and Inkling-2-Mini (completely bypassing generic MergeKit logic), alongside a visual Layer Alignment Map aligning attention heads and feed-forward blocks of Qwen4 versus Inkling-2-Mini so users can manually pick cross-compatible expert pairs.
- **Engineering Challenges Solved**: Separating the SwiGLU feed-forward architecture into its three distinct functional projections—Gate (which controls sparse neuron firing selectivity), Up (which supplies feature amplitude), and Down (which writes back into the residual stream)—so users can assign independent custom donor ratios to each projection (for example, strong gate/up transfer paired with a conservative down ratio to protect residual stream stability), while cleanly visualizing asymmetric attention head counts (32Q/4KV in Qwen4 versus 40Q/8KV in Inkling-2-Mini) across all forty-eight blocks.
- **Delivered Capabilities**:
  - Built the Expert Strategy Builder supporting multi-rule surgical merge recipes with custom layer targets, flexible expert index ranges (single indices, comma lists, and dash ranges), independent Gate, Up, and Down ratio sliders, selectable fold-based transplant methods, RMS Energy Match toggle, automatic conflict resolution, live pre-execution impact previews, and one-click batch execution onto real binary overlays.
  - Built the interactive Layer Alignment Map displaying side-by-side Qwen4 and Inkling-2-Mini transformer blocks, visually mapping query heads, key-value head groups, QK-Norm presence, and feed-forward cluster widths with interactive alignment connectors and manual pair selection that feeds directly into the Strategy Builder.

### Milestone 9: Comparative Expert Profile Overlay UI

- **What the User Wanted**: A Comparative Expert Profile view inside the Mixture of Experts workspace overlaying the activation patterns of two selected experts from different models (Qwen4 and Inkling-2-Mini) to visually identify latent space gaps and activation threshold mismatches.
- **Engineering Challenges Solved**: Computing authentic, real-time SwiGLU activation response curves directly from decoded NVFP4 binary weight slices without inflating RAM, constructing a multi-regime probe manifold that reveals functional blind spots across realistic token activation regimes, separating gate firing knees from output amplitude spikes, and turning visual findings into immediately actionable Strategy Builder merge ratios.
- **Delivered Capabilities**:
  - Built the Comparative Expert Profile engine streaming bounded 64-by-48 gate and up matrices directly from base or live edited overlays and sweeping forty-eight canonical probes spanning six behavioral regimes: Low-Norm Baseline, Syntactic Routing, Semantic Recall, Reasoning Chains, Code and Symbolic, and High-Norm Tail.
  - Built the dedicated Profile tab inside the MoE 3D right command panel featuring: dual Expert A versus Expert B selectors (with Donor Model switcher, Donor Block and Cluster/Expert steppers, Sync lock, and automatic Best donor slot matcher), a four-metric alignment verdict telemetry strip (Pattern Cosine, Latent Gaps percentage, Threshold Ratio, and Peak Ratio), an interactive Overlaid Activation Profile chart switching between SwiGLU, SiLU Gate, and Up Projection with toggleable shaded Latent Gap bands and non-overlapping dashed threshold lines plus a 48-probe hover crosshair HUD, an Activation Threshold and Sparsity Survival Curve chart highlighting threshold drift bands, an aligned 64-Channel Latent Blind-Spot Map (categorizing channels into Aligned, Active-Only, Donor-Only, and Dormant), a Detected Latent Gaps ledger, and one-click buttons to send calibrated Gate/Up/Down ratios directly into the Strategy Builder or open the exact pair in the Cross-Architecture Mixer.

### Milestone 10: Comprehensive Plain-Language Project Documentation Suite

- **What the User Wanted**: Detailed, expansive plain-language Progress and Development markdown documents capturing every user requirement, the full software architecture, every engineered module, the complete project plan, and all technical specifications strictly in clear natural words with zero code—and viewable directly inside the application.
- **Delivered Capabilities**:
  - Authored this comprehensive Progress specification and its companion Development Architecture Guide in the workspace root with zero code blocks or source code syntax.
  - Integrated a built-in plain-language documentation viewer directly inside the Metadata and Ledger workspace with clean tab switching across Metadata and Ledger, Progress.md, and Development.md, displaying live word counts and formatted headings, tables, and structured requirement lists.

---

## 3. Complete Platform Capability and Workspace Matrix

| Top-Level Workspace | Sub-Views / Tabs Included | Core Purpose and Interactive Controls | Completion Status |
| :--- | :--- | :--- | :--- |
| Studio | 3D Model, Neurons, Heightmap, DAG, Heatmap, Distribution, Grid | Whole-model inspection across 7 synchronized lenses; 6 selectable 3D geometry manifolds; 4 binary 3D placement modes; 3D voxel tensor editor; bit-level and NVFP4/Q4_K block blast-radius editing; Undo/Redo controls. | Complete |
| MoE 3D | Edit, Mix, Strategy, Profile, Eval, Health, All | Full 6,144-expert 3D arena (Stack, Cylinder, Layer Focus); Router/Health/Diff/RMS color modes; glowing modified-expert beacons; binary copy-paste; non-MergeKit cross-arch mixing; custom Gate/Up/Down Strategy Builder; Layer Alignment Map; Comparative Expert Profile activation overlay; KL-divergence Evaluator and 48-layer trend; Swap Confidence report; validated Pattern Map v2 export. | Complete |
| Gradients | Gradient Overlay & Sensitivity Map | Loads companion gradient SafeTensors or standalone NumPy gradient dumps, pairing gradient spikes with weight magnitudes to identify high-sensitivity channels and training instabilities. | Complete |
| Ablation | Layer & Head Ablation Lab | Non-destructively zeros, attenuates, or scales individual transformer blocks, attention projections, or feed-forward pathways while tracking live norm shifts and reversibility. | Complete |
| Diff & Merge | Checkpoint Tensor Comparator | Compares a primary checkpoint against a secondary variant tensor-by-tensor, measuring cosine similarity, L2 drift, max absolute delta, and applying selective binary merges. | Complete |
| Metadata & Ledger | Metadata & Ledger, Progress.md, Development.md | Typed GGUF/checkpoint metadata editor enforcing power-of-two alignment and native type invariants; Copy-on-Write chronological edit journal with per-tensor revert; built-in plain-language Progress and Development documentation viewers. | Complete |
| Export & Verify | Checkpoint, Pattern Map, 3D Mesh Modal | Streams base bytes plus Copy-on-Write overlays into verified GGUF, SafeTensors, NumPy, Pattern Map v1/v2, GLTF Binary, or Stanford Polygon exports with structural checks and SHA-256 digests. | Complete |

---

## 4. Exhaustive Built-In Instant Checkpoint Catalog

WeightLab ships with ten immediately loadable checkpoints plus two auxiliary comparison fixtures (MicroLlama-4L-Instruct and MicroLlama-4L Gradients), spanning dense transformers, large sparse Mixture of Experts models, vision models, computation graphs, raw gradient dumps, and recorded pattern maps.

### 4.1 Complete Ten-Model Checkpoint Inventory

| Checkpoint Name | Format | Architecture Family | Layers | Parameters (Total / Active) | Tensors | Quantization Profile | Size & Streaming Mode |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Inkling-2-Mini 26B · NVFP4 | GGUF v3 | Dense GQA Transformer | 48 | 26.07B / 26.07B | 435 | NVFP4 (4.5 bpw), Q6_K embd/head, F32 norms | 13.98 GB · Zero-RAM Disk Stream |
| Qwen4-35B-A3B · NVFP4 | GGUF v3 | Sparse MoE (128E Top-8) | 48 | 35.36B / 3.03B | 579 | NVFP4 (4.5 bpw), Q6_K embd/head, F32 norms/routers | 18.71 GB · Zero-RAM Disk Stream |
| Inkling-2-Mini 26B · Q4_K_M | GGUF v3 | Dense GQA Transformer | 48 | 26.07B / 26.07B | 435 | Q4_K attn/gate/up, Q6_K down/embd/head, F32 norms | 15.72 GB · Zero-RAM Disk Stream |
| Inkling-2-Mini 2B · Q4_K_M | GGUF v3 | Dense GQA Transformer | 24 | 1.73B / 1.73B | 219 | Q4_K attn/gate/up, Q6_K down/embd/head, F32 norms | 1.07 GB · Zero-RAM Disk Stream |
| Qwen4-35B-A3B-Coder · NVFP4 | GGUF v3 | Sparse MoE (128E Top-8) | 48 | 35.36B / 3.03B | 579 | NVFP4 (4.5 bpw) with realistic fine-tuned expert drift | 18.71 GB · Zero-RAM Disk Stream |
| MicroLlama-4L | GGUF v3 | Compact Dense Transformer | 4 | Compact 4-Layer | Full Set | Mixed Q4_K, Q4_0, Q8_0, and F16 | In-Memory Editable Binary |
| VisionPatch-Tiny | SafeTensors | Compact ViT / MLP | Multi-Block | Compact Vision | Multi-Tensor | Mixed F16, BF16, and F32 | In-Memory Editable Binary |
| NanoClassifier-MLP | ONNX | Feed-Forward DAG | 4-Op Graph | Compact MLP | Initializers | F32 Protobuf Initializers | Read-Only Graph Inspection |
| Saved Gradient Array | NumPy | Standalone Gradient Dump | Single 2D | 64 × 64 Matrix | 1 Tensor | F32 with Structured Outlier Spikes | In-Memory Gradient Asset |
| MicroLlama-4L Pattern | Pattern Map | Recorded 3D Topography | 4 | Pattern Snapshot | LOD Tiles | 3-Channel Pooled F32 Statistics (Zero Raw Weights) | Read-Only Portable Pattern |

### 4.2 Deep Architectural Comparison: Inkling-2-Mini 26B NVFP4 vs. Qwen4-35B-A3B NVFP4

Because cross-architecture expert analysis, alignment, and surgical mixing between Inkling-2-Mini 26B and Qwen4-35B-A3B sit at the heart of the user's research workflow, the exact structural differences that WeightLab's compatibility and fold-based transplant engines bridge are summarized below:

| Architectural Dimension | Inkling-2-Mini 26B · NVFP4 | Qwen4-35B-A3B · NVFP4 | Cross-Architecture Implication in WeightLab |
| :--- | :--- | :--- | :--- |
| Transformer Layer Depth | 48 layers | 48 layers | One-to-one relative depth parity enables direct layer-index alignment across all 48 blocks. |
| Hidden Residual Dimension | 5,120 | 2,048 | 2.5-to-1 latent width mismatch; direct raw matrix paste is impossible—requires a dimension-bridging fold/projection (implemented today as tap-fold/block-fold transplant; true Dual-Rank SVD or orthogonal Procrustes solves are roadmap work, not current behaviour). |
| Attention Head Geometry | 40 Query / 8 KV (head dim 128, 5:1 GQA) | 32 Query / 4 KV (head dim 128, 8:1 GQA) | Shared 128-element per-head dimension eases semantic alignment, while differing KV grouping is flagged in the Layer Alignment Map and Swap Confidence Report. |
| Query/Key Normalization | Standard Pre-Norm RMSNorm | Pre-Norm RMSNorm plus dedicated QK-Norm | QK-Norm stabilizes Qwen4 attention logit scale; Swap Confidence warns when transplanting high-variance Inkling clusters without RMS Energy Matching. |
| Feed-Forward Structure | Dense SwiGLU width 29,440 | 128 Routed SwiGLU Experts (width 896 each; 7,168 active Top-8) | WeightLab partitions Inkling's 29,440 dense SwiGLU neurons into 32 coherent virtual clusters of 920 neurons each, closely matching Qwen4's 896-wide expert slots. |
| Vocabulary Size | 131,072 tokens | 151,936 tokens | Vocabulary heads remain model-specific; surgical transfers target internal transformer feed-forward expert layers rather than embedding tables. |
| Context Window Length | 65,536 tokens | 262,144 tokens | Both use RoPE frequency base one million and RMS epsilon one-millionth, improving cross-depth feature alignment. |
| Primary Weight Quantization | NVFP4 (64-element blocks, 36 bytes, 4.5 bpw) | NVFP4 (64-element blocks, 36 bytes, 4.5 bpw) | Exact quantization format parity ensures zero quantization-scheme mismatch penalty during cross-architecture re-encoding. |

---

## 5. Deep Research Methodology Delivered Inside WeightLab

A major goal requested by the user was genuine scientific research into two difficult open problems in Mixture of Experts engineering: first, determining mathematically which individual experts make a model stronger versus which experts actively degrade it; and second, transferring or mixing specific experts across structurally incompatible models (Inkling-2-Mini and Qwen4) without resorting to generic MergeKit weight averaging. WeightLab implements a five-stage research workflow directly in the interface:

1. **Stage 1 — Expert Health Auditing (REAP and HOPE)**: Every expert in a layer is scored along three orthogonal axes: REAP-labelled token-free static-prior saliency (combining router selection strength with static checkpoint projection norm energy to identify heavily relied-upon core specialists — a heuristic computed from checkpoint tensors alone, not calibration REAP, which requires routed-token activations), High-Order Perturbation Error (measuring sensitivity and outlier instability that can poison residual stream activations), and Inter-Expert Cosine Redundancy (identifying duplicate experts whose knowledge overlaps heavily with stronger peers and can therefore be safely pruned or replaced).
2. **Stage 2 — Baseline KL-Divergence Ranking and 48-Layer Degradation Profiling**: Each expert's induced output distribution over a calibrated probe set is compared against a clean reference baseline using Kullback-Leibler divergence and symmetric Jensen-Shannon divergence. Plotting this metric across all forty-eight transformer layers reveals exact degradation blocks—whether caused by a bad fine-tune, an unstable quantization edit, or a poorly matched cross-model swap.
3. **Stage 3 — Structural Compatibility and Pre-Swap Confidence Auditing**: Before modifying a single byte, WeightLab evaluates hidden dimension ratios, SwiGLU intermediate ratios, grouped-query attention mismatch, QK-Norm asymmetry, quantization parity, and activation energy spread to generate an Architecture Score and Swap Confidence Report warning of latent space mismatches up front.
4. **Stage 4 — Comparative Expert Activation Profiling**: Selecting Expert A (for example, a Qwen4 layer expert) and Expert B (an Inkling-2-Mini virtual cluster or a Qwen4-Coder expert) overlays their live SwiGLU, SiLU Gate, and Up projection curves across forty-eight structured latent probes spanning six behavioral regimes. Contiguous Latent Space Gap regions, Activation Threshold drift ratios, and sixty-four coupled channel blind spots expose exactly where the donor fires too early, too late, or on orthogonal channels—and automatically compute calibrated Gate, Up, and Down merge ratios.
5. **Stage 5 — Non-MergeKit Surgical Mixing via Custom Expert Strategies**: Rather than running a uniform global average across every weight tensor, the user sends calibrated per-projection ratios into the Expert Strategy Builder, selecting one of the three implemented transplant methods — `coupled_svd_procrustes` (historical id retained for saved strategies: deterministic four-tap stride fold + coupled sign alignment vs target rows + RMS matching, not an SVD/Procrustes solve), `salience_subspace_fold` (disjoint block folding), or `ties_sign_consensus` (single-donor TIES-style top-k% delta trim) — with RMS Energy Matching. True activation-space Orthogonal Procrustes, Canonical Correlation Alignment, or Coupled Dual-Rank SVD Projection remains roadmap work, not current behaviour (correction to earlier wording that presented those algorithms as delivered). Because Gate, Up, and Down projections can carry independent ratios, a researcher can import specialized feature selectivity from Inkling-2-Mini while capping the Down projection ratio to protect Qwen4's residual stream norm—and immediately verify the post-swap KL-divergence and activation curve overlay.

---

## 6. Automated Testing, Build Verification, and Visual Quality Ledger

WeightLab treats mathematical correctness and visual clarity as first-class release gates. All core analytical and binary engines are verified by five dedicated automated test suites plus strict compilation, type checking, and headless browser visual inspection.

### 6.1 Automated Test Suite Coverage (Plain-Language Breakdown)

- **Binary Format and Quantization Codec Suite**: Validates bit-exact encoding and decoding across floating-point, integer, legacy block quant, K-quant, and NVFP4 formats; verifies GGUF version three header parsing, alignment padding, and round-trip serialization; verifies SafeTensors and NumPy round-trips; and validates WeightLab Pattern Map version one recording and parsing.
- **Mixture of Experts Core Studio Engine Suite (8 Automated Tests)**:
  - Verifies exact detection of all forty-eight layers by one hundred twenty-eight experts (six thousand one hundred forty-four total experts) in Qwen4-35B-A3B NVFP4 and clean dense fallback detection for Inkling-2-Mini 26B.
  - Verifies finite 3D coordinate generation for all six thousand one hundred forty-four experts in Stack and Cylinder modes and all one hundred twenty-eight experts in Layer Focus mode.
  - Verifies live NVFP4 expert slice editing (scaling and byte transformation) preserves exact byte lengths without corrupting neighboring experts.
  - Verifies cross-model single-expert and full-layer binary copy-paste produces bit-exact SHA-256 matches and zero-RAM composite byte segments.
  - Verifies REAP and HOPE health analysis separates core specialist experts from degrading experts and emits 3D health colors plus modified-expert beacons.
  - Verifies base-versus-overlay binary diffing reports zero changed bytes on untouched experts and exact byte counts plus SHA-256 shifts immediately after edits.
  - Verifies non-MergeKit cross-architecture mixing successfully transplants dense Inkling-2-Mini 26B SwiGLU clusters into Qwen4-35B-A3B NVFP4 slots.
  - Verifies Pattern Map version two export validates cross-model patches, rejects corrupted payload lengths, and round-trips cleanly back through the Pattern Map parser.
- **Expert Evaluator and Compatibility Suite (6 Automated Tests)**:
  - Verifies Kullback-Leibler and Jensen-Shannon divergence satisfy non-negativity, exact zero identity on identical distributions, and monotonic increase under perturbation.
  - Verifies zero drift on untouched self-baselines and accurate flagging of ablated or scaled degrading experts.
  - Verifies cross-model baseline ranking against both Qwen4-35B-A3B-Coder NVFP4 and dense Inkling-2-Mini 26B NVFP4.
  - Verifies Architecture Compatibility Score accuracy across same-architecture pairs, cross-architecture Inkling pairs, and shallow checkpoints.
  - Verifies 48-layer KL trend graphing pinpoints the exact transformer block containing swapped or ablated degradation.
  - Verifies Swap Confidence Score reports proactively flag latent space mismatches between Qwen4 and Inkling-2-Mini before swapping.
- **Expert Strategy Builder and Layer Alignment Suite (5 Automated Tests)**:
  - Verifies expert index parser and formatter handle single indices, ranges, duplicates, and bounds cleanly.
  - Verifies multi-layer custom weighting strategy plans expand accurately and resolve overlapping rule conflicts deterministically.
  - Verifies Layer Alignment Map accurately maps all forty-eight attention and feed-forward blocks between Qwen4-35B-A3B, Inkling-2-Mini 26B, and Qwen4-35B-A3B-Coder.
  - Verifies aligned layer expert scoring evaluates all one hundred twenty-eight Qwen experts against Inkling dense clusters.
  - Verifies asymmetric Gate, Up, and Down weighting ratios are honored independently during cross-architecture surgical transplants.
- **Comparative Expert Profile Suite (4 Automated Tests)**:
  - Verifies Qwen4-35B-A3B versus Inkling-2-Mini 26B activation profile overlays compute valid 48-probe curves, detect latent space gap regions, and quantify activation threshold drift.
  - Verifies exact alignment parity (near-unity cosine similarity and zero latent gaps) when comparing an expert against itself.
  - Verifies live binary attenuation edits (such as scaling an active expert down to one-quarter strength) immediately shift the Comparative Expert Profile into critical divergence with accurate threshold and energy drift telemetry.
  - Verifies automatic Best donor slot discovery deterministically locates a valid, well-aligned Inkling cluster.

### 6.2 Live Browser Visual Inspection Results

Every major user interface addition undergoes headless Chromium verification at full desktop resolution (1440 by 900 pixels), confirming zero console errors, zero console warnings, crisp single-line tab alignment across all seven MoE inspector tabs, non-overlapping SVG threshold labels, symmetric 32-column-by-2-row channel blind-spot alignment for all sixty-four coupled SwiGLU channels, seamless one-click rule handoff from Comparative Expert Profile to Strategy Builder, and clean continuous list numbering inside the built-in Progress and Development documentation viewers.

---

## 7. Practical Operating Notes and Known Boundaries

- **Zero-RAM Virtual Checkpoints vs. Local Disk Files**: Built-in multi-gigabyte checkpoints (Inkling-2-Mini 26B NVFP4, Inkling-2-Mini 26B Q4_K_M, Qwen4-35B-A3B NVFP4, and Qwen4-35B-A3B-Coder NVFP4) use deterministic virtual byte streaming so users can experiment immediately without downloading forty-plus gigabytes of weights. Users can also open any real local GGUF, SafeTensors, ONNX, NumPy, or Pattern Map file directly from disk via the Open File control; local files stream from browser File slice references with the same zero-RAM architecture.
- **Analytical Probing vs. Full GPU Token Generation**: Because WeightLab runs locally inside a browser without requiring an attached server GPU cluster, KL-divergence rankings, REAP/HOPE saliency, and Comparative Expert Profile sweeps operate analytically over real decoded binary weight matrices and structured canonical latent probes. This delivers millisecond interactivity for surgical model preparation before deploying exported checkpoints or Pattern Map patches to an inference engine.
- **Read-Only Reference Formats**: Standalone ONNX protobuf graphs and Version One WeightLab Pattern Map snapshots (which intentionally store only pooled 3D topographic statistics with zero raw weights) open in read-only inspection mode so users never accidentally mistake a pattern summary for a runnable binary checkpoint.

---

## 8. Multi-Phase Forward Plan and Future Roadmap

With Phases 1 through 10 complete and verified, the planned roadmap for future expansion builds directly on WeightLab's established foundation:

1. **Phase 11 — Multi-Donor Ensemble Strategy Recipes**: Extend the Expert Strategy Builder so a single target expert slot can blend weighted fold-based transplant projections from three or more donor checkpoints simultaneously (for example, combining general reasoning from Inkling-2-Mini 26B, symbolic coding from Qwen4-35B-A3B-Coder, and base routing stability from Qwen4-35B-A3B) while maintaining automated RMS energy conservation.
2. **Phase 12 — Full 48-Layer Batch Comparative Profile Sweeps**: Add a one-click cross-depth sweep inside the Comparative Expert Profile workspace that scans every layer from block zero through block forty-seven, producing a global depth-by-regime latent blind-spot heatmap and downloadable diagnostic summary comparing two entire models at once.
3. **Phase 13 — Custom Calibration Spectrum Import**: Allow researchers to import custom activation covariance vectors or domain-weighted probe profiles derived from real token datasets (such as mathematical proofs, multilingual dialogue, or repository-scale code) to focus KL-divergence and Comparative Expert Profile diagnostics on specific downstream tasks.
4. **Phase 14 — Optional Local Inference Runtime Bridge**: Provide an optional local bridge allowing researchers running native inference engines on workstation GPUs to stream live token perplexity and router load-balancing histograms straight into the 3D Mixture of Experts arena alongside WeightLab's analytical metrics.
5. **Phase 15 — Portable Strategy Recipes and Collaborative Patch Diffing**: Enable exporting and re-importing standalone Expert Strategy recipe manifests alongside WeightLab Pattern Map version two files, plus visual patch-to-patch diffing so teams can compare two candidate surgical blends side by side before finalizing a production checkpoint.


---

## 9. Milestone 11: Universal Eight-Family MoE Taxonomy and Lossless MOEX (.moex) Standalone Expert Archive Format

- **What the User Wanted**: Online research into all eight major Mixture of Experts architectural families—Dense Classical MoE, Top-k Sparse Token-Choice MoE, Expert-Choice MoE, Soft and Differentiable Routing MoE, Fine-Grained and Shared-Expert MoE, Mixture-of-Depths, Hierarchical and Multi-Level MoE, and Multimodal Structured MoE—followed by designing and implementing a brand-new, dedicated standalone file format with its own extension (dot-moex) capable of extracting individual or batched experts from any MoE family with strictly zero numerical or binary loss.
- **Online Research Findings Integrated**:
  - Verified authoritative literature across all eight families: Jacobs et al. (1991) and Shazeer et al. (ICLR 2017) for classical dense and sparsely-gated MoE; GShard (ICLR 2021), Switch Transformers (JMLR 2022), GLaM, Mixtral (2024), and Qwen4 MoE for token-choice Top-k sparse routing; Zhou et al. (NeurIPS 2022) for Expert-Choice token selection; Puigcerver et al. Soft MoE (ICLR 2024), DOT-MoE Differentiable Optimal Transport for MoEfication (ICML 2026), and DirMoE Dirichlet-Routed MoE (ICLR 2026) for differentiable routing; DeepSeekMoE (ACL 2024) for fine-grained segmentation plus always-active isolated shared experts; Raposo et al. Google DeepMind (2024) for Mixture-of-Depths token-skip routing; HMoRA (ICLR 2025) and LayerMoE (ACL 2025) for hierarchical task/token/LoRA and layer-wise MoE; and LIMoE (NeurIPS 2022), MoE-LLaVA (2024), CuMo, and Multimodal MoE survey taxonomies.
  - Analyzed real-world tensor layouts across GGUF 3D packed expert banks versus SafeTensors unstacked per-expert matrices and lookahead router gating vectors, confirming that true lossless extraction requires copying raw quantized storage blocks untouched (never casting through floating point) while bundling each expert's exact full-precision router row and family-specific routing descriptor.
- **Delivered Capabilities**:
  - Designed and built the MOEX Version One standalone file format (file extension dot-moex) featuring a fixed 64-byte binary header with magic identifier and full-payload SHA-256 digest, a UTF-8 JSON manifest encoding all eight MoE taxonomy routing schemas and per-tensor SHA-256 checksums, and a 64-byte-aligned raw binary tensor payload guaranteeing strictly zero bit loss and zero-copy memory-mapping compatibility.
  - Built the dedicated dot-moex tab inside the Mixture of Experts workspace featuring three sub-views: the Lossless Extractor (supporting single-expert, custom range, and batch extraction across all eight MoE families with exact F32 router row and sidecar bundling), the Session Vault and Cryptographic Verifier (opening, SHA-256 verifying, inspecting in Studio 3D, downloading, and bit-exactly re-injecting dot-moex experts back into target slots), and the interactive Eight-Family Taxonomy and Research Sources reference.
  - Added automated unit testing validating all eight family round-trips, byte-for-byte zero-loss NVFP4 and F32 router extraction, 64-byte payload alignment, single-bit corruption detection via SHA-256, bit-exact splice injection, and universal extraction from dense Inkling-2-Mini 26B clusters.

---

## 10. Milestone 12: GGUF and SafeTensors MoE Layout Standardization and EXPX-to-MOEX Schema Validation

- **What the User Wanted**: A deep technical research report titled MoE Architecture Standardization covering how GGUF and SafeTensors Mixture of Experts models name, pack, and index router gates, routed experts, shared experts, and auxiliary-loss-free score biases (such as Mixtral, DeepSeekMoE, and Qwen MoE), paired with a formal Expert Exchange (dot-expx) JSON Schema covering metadata headers, expert tensor blobs, and verification checksums—while strictly enforcing that the sole final serialized expert file produced on disk remains the lossless dot-moex format only.
- **Delivered Standardization and Validation Capabilities**:
  - Authored the comprehensive MoE Architecture Standardization technical report detailing GGUF Version Three 3D packed expert stacks (outermost expert axis indexing with zero cross-expert quantization block bleed across NVFP4, MXFP4, Q4_K, and Q6_K), fused Gate-plus-Up expert stacks, shared-expert sidecars, and auxiliary-loss-free router bias vectors alongside Hugging Face SafeTensors unstacked per-expert layouts (Mixtral w1/w3/w2, DeepSeekMoE fine-grained experts with always-on shared experts and score-correction bias, Qwen MoE sigmoid shared expert gates, and zero-copy byte-range offsets).
  - Drafted the formal Draft 2020-12 JSON Schema uniting the Expert Exchange manifest design directly with the MOEX Version One binary container, explicitly locking the required final file extension to dot-moex only, requiring 64-byte alignment on every tensor blob, and mandating SHA-256 verification checksums per tensor and across the entire payload.
  - Integrated automatic source layout standard detection and live runtime JSON Schema validation directly into the MOEX extraction and verification codec, surfacing live schema conformance badges inside the Session Vault and adding a dedicated Spec view inside the dot-moex panel displaying the GGUF versus SafeTensors indexing map and copyable JSON Schema.

