# WeightLab — Master Engineering & Architecture Plan (v1.0)

> **Unified Master Blueprint** synthesized by the Agent Squad (**Rex** · Requirements, **Alex** · Strategy & Planning, **Aria** · System Architecture) from the technical audit of Plans 1, 2, and 3 ("WeightForge") plus all verified 2026 format specifications and user mandates.
>
> **Date:** 2026-11-30 · **Status:** LOCKED FOR IMPLEMENTATION  
> **Core Mandate:** Local-first · Zero GPU VRAM required · Zero LLM inference · Zero chat UI · Full 3D Model View & GPU-displaced 3D Heightmap · Portable `.wmap` Weight Pattern Recorder & `.glb`/`.ply` 3D Asset Exporter · Direct Binary Bit-Level Editing · Bit-Exact Universal Quantization via `libggml` · Offline Gradient & Optimizer-State Editing

---

## 1. Executive Vision & Core Product Mandate

**The Problem.** Open-weight ML checkpoints (4 GB–140 GB GGUF and sharded SafeTensors files) are black boxes. Existing tools are fragmented and read-mostly:
- [Netron](https://github.com/lutzroeder/netron) visualizes computation graphs (with experimental GGUF support) but cannot inspect/edit multi-GB weight values.
- [Weights Viz](https://www.justinchuby.com/weights-viz/) and [WeightScope](https://marketplace.visualstudio.com/items?itemName=MariaRajabzadeh.weightscope) offer byte maps, layer drift maps, and distribution checks inside VS Code, but are viewers only.
- [JetBrains GGUF Editor](https://plugins.jetbrains.com/plugin/31505-gguf-editor) and `gguf-py`'s built-in `gguf_editor_gui.py` ([gguf-py README](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/README.md)) edit metadata and tensor names, not weight values or raw bits.
- [antirez/gguf-tools](https://github.com/antirez/gguf-tools) and [abliterate.cpp](https://github.com/kabachuha/abliterate.cpp) are CLI tools without visual exploration, 3D topography, or bit-level editing.

**The Solution — WeightLab.** A local-first browser workbench backed by a lightweight `127.0.0.1` Python/FastAPI engine and a ~2 MB CPU-only `libggml` shared library that lets you:
1. **Open any 7B–70B GGUF, SafeTensors, NumPy, or saved gradient/optimizer checkpoint in < 5 seconds** using read-only `mmap` — **0 MB of GPU model VRAM**, **< 500 MB system RAM**, and **zero 2× disk duplication**.
2. **Explore the entire model visually** via a **Full 3D Model Architecture View**, a **60 fps GPU-displaced 3D Weight/Gradient Heightmap**, a whole-file **ByteMap**, and a **`blk.N × role` LayerGrid**.
3. **Record a compact Weight Pattern Snapshot (`.wmap`, ~2–25 MB)** containing *only* the spatial weight topography and statistics (never the multi-GB runnable model) to reconstruct an interactive **3D Model Full of Weights** anywhere or export standard **`.glb` / `.ply` 3D mesh & point-cloud files** for Blender/Three.js.
4. **Edit weights and saved gradients with zero compromises** in three modes:
   - **Direct Binary / Bit-Level Mode:** Toggle IEEE-754 Sign/Exponent/Mantissa bits or edit raw GGUF block bytes (`d`, `dmin`, `scales`, `qh`, `qs` nibbles) with **zero neighbor bleed** on nibble edits and live **3D blast-radius highlighting** on scale edits.
   - **Float & Offline Gradient-Step Mode:** Edit floats, apply bulk transforms, or apply offline gradient steps (`W' = W - η·G`) with **bit-exact block re-encoding across all 44 `ggml_type` formats** via CPU-only `libggml`.
   - **Precision Promotion Mode:** Losslessly promote any single sensitive quantized tensor to `F16` or `Q8_0` while leaving all other tensors untouched.
5. **Export safely and verify byte-exact integrity** via atomic temp-file copy-and-patch (or streaming rewrite), SHA-256 checks on every untouched tensor, and strict GGUF/SafeTensors structural validation.

**Strict Non-Goals (Hard Boundaries):**
- **NO LLM inference engine, prompt runner, or chat UI.** WeightLab is strictly for viewing, analyzing, recording 3D patterns, and editing weights/gradients.
- **NO live training loop or forward/backward autograd pass.** Gradients are loaded from saved files/checkpoints, inspected/edited, and optionally applied offline (`W' = W - η·G`).
- **NO GPU VRAM required for models.** Only the browser's WebGL2 canvas uses standard integrated laptop graphics (~10–50 MB) to draw the visible 3D scene.
- **NO runnable model reconstruction from `.wmap` files.** `.wmap` is a lossy visual/statistical pattern snapshot (~1000× smaller than the checkpoint).

---

## 2. Audit Synthesis: How We Built the Master Plan from Plans 1, 2 & 3

Before locking this plan, the Agent Squad fact-checked all three candidate plans against live 2026 specifications ([gguf.md](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [Tensref](https://tensref.org/formats/gguf), [SafeTensors](https://deepwiki.com/huggingface/safetensors/2.2-core-rust-library), [`@huggingface/hub`](https://huggingface.co/docs/huggingface.js/hub/modules), [PyTorch](https://docs.pytorch.org/docs/stable/notes/serialization.html), [ONNX Runtime](https://onnxruntime.ai/docs/tutorials/web/large-models.html)).

| Dimension | Plan 1 (5.1/10) | Plan 2 (8.2/10) | Plan 3 "WeightForge" (7.8/10) | Master Plan Decision |
|---|---|---|---|---|
| **Ingestion & Storage** | 96 MB browser upload + 40×96 crop in Postgres JSONB *(dead-end)* | Local `mmap` + SQLite journal *(winner)* | Positioned `fs.FileHandle.read()`, but copies 2× (`original`+`working`) on open *(disk bomb)* | **Plan 2's read-only `mmap` + SQLite overlay journal** (0 disk duplication until export) |
| **Quantization Codec** | Node `DataView`; wrong symmetric `max/levels` for K-quants | Python `gguf-py` *(overstates K-quant re-encode support)* | Node `DataView` v1 + C port in Phase 3; wrong `NVFP4`/`Q6_K`/`Q4_0` details | **CPU-only `libggml` via `ctypes`** (`ggml_get_type_traits` + `ggml_quantize_chunk`) — bit-exact for all 44 types on Day 1 |
| **Visualization** | 2D 40×96 heatmap only | 2D LOD min-max tiles + histogram + SVD | 2D heatmap + **ByteMap** + **`blk.N × role` LayerGrid** | **Full 3D Model View + GPU-displaced 3D Heightmap + `.wmap`/`.glb` + Plan 3's ByteMap & LayerGrid** |
| **Editing Modes** | Preview-window float ops + exported Python script | Float ops + overlay journal + surgery | Float ops + raw hex inspector for uneditable types | **All 3 modes:** Binary bit/nibble editor + bit-exact `libggml` float/gradient-step + promote-to-F16/Q8_0 |
| **Hallucinations / Bugs Caught** | Reversed GGUF axes; missed FP8/F4/MXFP4; 3 fake repos/tools (`llama-gguf-info`, `CLVwp/Neural_Network_Visualizer`, `anttiluode/LLM-Studio`) | 1 fake repo (`ibouazizi/NNEditor`); toy `llama-gguf` binary aborts on real models ([#12617](https://github.com/ggml-org/llama.cpp/issues/12617)); missed `gguf_editor_gui.py` | Wrong `NVFP4` (said 16×8 B, real is 64×36 B); wrong `Q6_K` (said 8×32, real is 16×16); off `Q4_0` scale (`amax/8` vs `max_signed/-8`); unverified `abbndz/GGUF_Editor_D` | **Every bug corrected, every citation verified, all fake tools purged** |

---

## 3. Authoritative Format & Binary Specifications (Verified Reference)

### 3.1 GGUF v2/v3 Binary Format & C-Reader Gotchas
Per [ggml/docs/gguf.md](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) and [Tensref](https://tensref.org/formats/gguf):
- **Header:** `magic` (`0x47 0x47 0x55 0x46` = `"GGUF"`), `uint32 version` (v2/v3 supported; reject v1), `uint64 tensor_count`, `uint64 metadata_kv_count`, followed by packed `metadata_kv[]` and `tensor_infos[]`, zero-padded to `ALIGNMENT` (relative to the GGUF magic), then `tensor_data[]`.
- **Metadata value types (0–12):** `0 UINT8, 1 INT8, 2 UINT16, 3 INT16, 4 UINT32, 5 INT32, 6 FLOAT32, 7 BOOL (0 or 1 only), 8 STRING (u64 len + non-NUL UTF-8), 9 ARRAY (u32 elem_type + u64 len + packed elems), 10 UINT64, 11 INT64, 12 FLOAT64`.
- **Critical Empirical Rules (C `gguf.cpp` enforcement):**
  1. **NO nested arrays on write:** Although `docs/gguf.md` permits `ARRAY` of `ARRAY`, `ggml`'s C reader (`gguf.cpp`) rejects nested arrays (`"invalid GGUF type 9"`). WeightLab's writer must never emit nested arrays.
  2. **Strict `general.alignment`:** Default is `32` if omitted. If present, it MUST be exact `UINT32` and a **non-zero power of two** (not merely a multiple of 8; `gguf.cpp` rejects non-powers-of-two with no fallback).
  3. **Tensor name length:** Must be **≤ 64 bytes** (`GGML_MAX_NAME = 64` incl. NUL in `ggml`).
  4. **Dimension order (`ne[]` reversal):** GGUF stores `ne[0]` as the **fastest-varying (innermost)** dimension — the **exact reverse** of NumPy/PyTorch row-major order. Always convert via `logical_shape = list(reversed(ne))` in one tested helper (`LogicalShape`), and require `ne[0] % block_elements(type) == 0`.
  5. **Permuted architectures:** Surface `llama.tensor_data_layout = "Meta AI original pth"` (and `falcon.tensor_data_layout = "jploski"`) with an explicit logical un-permute toggle in the viewer while keeping raw binary offsets strictly physical.
  6. **Big-endian detection:** `docs/gguf.md` declares no explicit endian flag, so use `gguf-py`'s heuristic (`version & 0xFFFF == 0` → byte-swap check, [llama.cpp #3957](https://github.com/ggml-org/llama.cpp/issues/3957)) with a warning banner and manual override.
  7. **Zero-tensor files & bounds checks:** Files with `tensor_count == 0` (vocab/metadata-only) are valid without trailing alignment padding. Always verify `data_start + offset + nbytes <= file_size` before reading (preventing `CVE-2026-133610`-class OOB reads, [NVD](https://nvd.nist.gov/vuln/detail/CVE-2026-133610)).
  8. **Unknown future `ggml_type` fallback:** Compute `byte_length = next_tensor.offset - this.offset` (or `file_size - data_start - offset` for the last tensor), mark as `raw-only`, and expose raw hex/bit inspection without crashing.

### 3.2 Verified GGML Quantization Block Table (`enum ggml_type`, count = 44)
Per [ggml/docs/gguf.md](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [Tensref](https://tensref.org/formats/gguf), and [dwarez](https://dwarez.dev/blog/gguf-quantization-bit-by-bit):

| ID | Type | Block (`ne[0]`) | Bytes / Block | Exact bpw | Physical Byte Layout & Editing Semantics |
|---:|---|---:|---:|---:|---|
| 0 | `F32` | 1 | 4 | 32.0 | IEEE-754: 1 sign, 8 exp, 23 mantissa. Exact bit & float edit. |
| 1 | `F16` | 1 | 2 | 16.0 | IEEE-754 half: 1 sign, 5 exp, 10 mantissa. Exact bit & float edit. |
| 30 | `BF16` | 1 | 2 | 16.0 | Brain float: 1 sign, 8 exp, 7 mantissa. Exact bit & float edit. |
| 28 | `F64` | 1 | 8 | 64.0 | IEEE-754 double. Exact bit & float edit. |
| 24–27 | `I8/16/32/64` | 1 | 1/2/4/8 | 8–64 | Two's-complement integers. Exact bit & value edit. |
| 43 | `F8_E4M3` | 1 | 1 | 8.0 | 8-bit FP8 (`0x7E` = finite 448). Exact bit & float edit. |
| 8 | `Q8_0` | 32 | 34 | 8.5 | `f16 d@0`, `i8 qs[32]@2`. `x = qs[j] * d`. Near-lossless. |
| 2 | `Q4_0` | 32 | 18 | 4.5 | `f16 d@0`, `u8 qs[16]@2`. Low nibble = `0..15`, high = `16..31`. `x = (q - 8) * d`. Scale `d = max_signed / -8`. |
| 3 | `Q4_1` | 32 | 20 | 5.0 | `f16 d@0`, `f16 m@2`, `u8 qs[16]@4`. `x = q * d + m`. |
| 6 | `Q5_0` | 32 | 22 | 5.5 | `f16 d@0`, `u8 qh[4]@2`, `u8 qs[16]@6`. 5-bit `q = nibble \| (qh_bit << 4)`. |
| 7 | `Q5_1` | 32 | 24 | 6.0 | `f16 d@0`, `f16 m@2`, `u8 qh[4]@4`, `u8 qs[16]@8`. Asymmetric 5-bit. |
| 10 | `Q2_K` | 256 | 84 | 2.625 | `u8 scales[16]@0`, `u8 qs[64]@16`, `f16 d@80`, `f16 dmin@82` (16 sub-blocks × 16; note `d/dmin` at end). |
| 11 | `Q3_K` | 256 | 110 | 3.4375 | `u8 hmask[32]@0`, `u8 qs[64]@32`, `u8 scales[12]@96`, `f16 d@108` (16 sub-blocks × 16). |
| 12 | `Q4_K` | 256 | 144 | 4.5 | `f16 d@0`, `f16 dmin@2`, `u8 scales[12]@4`, `u8 qs[128]@16` (8 sub-blocks × 32; 6-bit scale+min packed via `get_scale_min_k4`). |
| 13 | `Q5_K` | 256 | 176 | 5.5 | `f16 d@0`, `f16 dmin@2`, `u8 scales[12]@4`, `u8 qh[32]@16`, `u8 qs[128]@48` (8 sub-blocks × 32). |
| 14 | `Q6_K` | 256 | 210 | 6.5625 | `u8 ql[128]@0`, `u8 qh[64]@128`, `i8 scales[16]@192`, `f16 d@208` (**16 sub-blocks × 16**). |
| 16–23, 29 | `IQ1_S..IQ4_XS` | 32–256 | 18–136 | 1.56–4.5 | Codebook/grid quants (e.g., `IQ4_NL` 32×18 B, `IQ4_XS` 256×136 B, `IQ1_M` 256×56 B). |
| 34, 35 | `TQ1_0 / TQ2_0` | 256 | 54 / 66 | 1.69 / 2.06 | Ternary `{-1, 0, +1} * d` ([llama.cpp #24477](https://github.com/ggml-org/llama.cpp/issues/24477)). |
| 39 | `MXFP4` | 32 | 17 | 4.25 | `u8 e@0` (E8M0 scale), `u8 qs[16]@1` (E2M1 nibbles, [llama.cpp #15095](https://github.com/ggml-org/llama.cpp/discussions/15095)). |
| 40 | `NVFP4` | 64 | 36 | 4.5 | `u8 d[4]@0` (4 × UE4M3 scales, 1 per 16 elems), `u8 qs[32]@4` ([llama.cpp #26989](https://github.com/ggml-org/llama.cpp/issues/26989)). |
| 41, 42 | `Q1_0 / Q2_0` | 128 / 64 | 18 / 18 | 1.125 / 2.25 | New 1-bit / 2-bit blocks; handled natively via `libggml` (not yet in `gguf-py 0.19.0`). |

*Note:* Removed types (`Q4_2`=4, `Q4_3`=5, ARM repacked `31..33`, `36..38`) have `type_size == 0` and are rejected cleanly. Intermediate activation types (`Q8_1`=9, `Q8_K`=15) are read-only/raw-only if encountered.

### 3.3 SafeTensors, NumPy & Gradient/Optimizer Checkpoints
- **SafeTensors** ([DeepWiki](https://deepwiki.com/huggingface/safetensors/2.2-core-rust-library), [`@huggingface/hub`](https://huggingface.co/docs/huggingface.js/hub/modules)): `[u64 LE N] + [N bytes UTF-8 JSON] + [flat row-major LE buffer]`. Enforce `N <= 100 MB`, contiguous non-overlapping offsets with zero holes, `__metadata__` string→string only, full modern dtype set (`BOOL, U8, I8, F8_E5M2, F8_E4M3, F4, F6_E3M2, F6_E2M3, I16, U16, F16, BF16, I32, U32, F32, F64, I64, U64, C64`), and `*.safetensors.index.json` shard resolution (rejecting `..` and symlink escapes outside index dir).
- **NumPy `.npy`:** `\x93NUMPY` magic + header dict (`descr`, `fortran_order`, `shape`) + raw buffer. Ideal for standalone gradient dumps and unit test fixtures.
- **PyTorch `.pt`/`.bin` (Gradient / Optimizer States):** Loaded **strictly** with `torch.load(..., map_location="cpu", weights_only=True)` (default since PyTorch 2.6, [PyTorch Serialization Docs](https://docs.pytorch.org/docs/stable/notes/serialization.html)). Never executes arbitrary pickle payloads. Supports `.grad` dicts and AdamW `state[param_id]["exp_avg" | "exp_avg_sq"]`.

---

## 4. Requirements Specification (`REX_REPORT_v1.4` — Locked)

### 4.1 MoSCoW Feature Matrix
- **Must Have (v1 Core):**
  1. Zero-duplication lazy `mmap` loader (GGUF v2/v3, SafeTensors single/sharded, `.npy`, `weights_only=True` `.pt` gradients/optimizer states).
  2. Universal bit-exact codec via CPU-only `libggml` (`ctypes` binding to `ggml_get_type_traits` + `ggml_quantize_chunk`) supporting all 3 quantized editing modes: **Direct Binary/Bit**, **Float/Gradient-Step Block Re-Encode**, and **Promote-to-F16/Q8_0**.
  3. **Full 3D Model Architecture View** + **GPU-displaced 3D Tensor Weight/Gradient Heightmap** (abs-max pooled LOD tiles ≤ 512×512, 60 fps, raycast picking).
  4. **Weight Pattern Recorder (`.wmap` Snapshot)** + **Standalone 3D Reconstruction** + **`.glb` / `.ply` 3D Asset Exporter** (server-side via [`trimesh`](https://trimesh.org/)).
  5. **Whole-File ByteMap** + **`blk.N × role` LayerGrid** + **Metadata KV Editor**.
  6. **Binary & Bit-Level Editor** (IEEE-754 Sign/Exponent/Mantissa bit toggles + GGUF raw block header/nibble inspector + live 3D blast-radius highlighting + `NaN`/`±Inf` guard).
  7. **Offline Gradient & Optimizer-State Editor** (inspect `.grad`/`exp_avg`/`exp_avg_sq` in 3D, clip/mask/zero/scale/bit-edit, preview `W' = W - η·G` on matching weights, export patched gradients or weights — zero inference).
  8. **SQLite Overlay Journal, Per-Model Write Lock, Undo/Redo, & Atomic Verified Export** (copy-and-patch or streaming rewrite + per-tensor SHA-256 verification).
  9. **Built-in Demo Fixtures (< 5 MB)** (valid multi-dtype GGUF, SafeTensors, matching gradient dump, and `.wmap` snapshot).
- **Should Have (v1.1):** Bulk float transforms (scale/clamp/prune/zero/noise), non-destructive quantization preview ("what would `Q4_K` do?"), synchronized 2D heatmap + hex dump, Model/Gradient/`.wmap` Diff & Layer-Drift Map.
- **Nice to Have (v2+):** SVD spectrum/truncation, rank-1 updates (ROME/MEMIT), weight orthogonalization ([Arditi et al. 2024](https://arxiv.org/abs/2406.11717)), LoRA merge/extract, Ollama/HF cache discovery, ONNX external-data support ([ONNX Runtime](https://onnxruntime.ai/docs/tutorials/web/large-models.html)), Tauri desktop packaging, and `weightlab` headless CLI.

### 4.2 Core User Stories & Acceptance Criteria
- **US-001 (Fast Multi-GB Open):** Open a 7B Q4_K_M GGUF (~4.5 GB) in < 5 s with < 500 MB RAM, 0 MB GPU model VRAM, 0 disk duplication, and read-only source file.
- **US-002 (Full 3D Model → 3D Heightmap Drill-Down):** Orbit the 32-layer 3D model stack, click `blk.14.ffn_down.weight`, and explore its 512×512 abs-max GPU-displaced 3D terrain at ≥ 30–60 fps with raycast hover showing logical `[row, col]`, float value, and raw hex.
- **US-003 (`.wmap` Recording & `.glb`/`.ply` Export):** Stream a 7B GGUF with < 500 MB RSS to produce a < 25 MB `.wmap` file (zero runnable weights); reopen `.wmap` with the original GGUF removed to fly through the 3D weight model and export a valid vertex-colored `.glb` mesh.
- **US-004 (IEEE-754 Bit Editing):** Flip bit 14 of an `F16` weight in the Binary Inspector; decoded float and 3D spike update live, `NaN`/`Inf` warning triggers when exponent = `11111`, and export blocks non-finite values unless the opt-in override is enabled.
- **US-005 (Quantized Block Editing — All 3 Modes):** On a `Q4_K` or `Q4_0` tensor: (a) editing a `qs` nibble mutates only 1 weight (0 neighbor bleed); (b) editing `d` highlights all 32/256 block weights in 3D; (c) entering a float value re-encodes only the touched block via `libggml` and reports exact `max |Δ|`; (d) promoting to `F16`/`Q8_0` marks the tensor for lossless streaming rewrite.
- **US-006 (Offline Gradient Editing):** Attach a `.safetensors`/`.npy` gradient file `G` to weight checkpoint `W`, clip `G` to `[-0.5, 0.5]`, preview `W' = W - η·G` in 3D, commit to overlay journal, and export without any inference runtime.
- **US-007 (Atomic Verified Export):** Export patched GGUF/SafeTensors to a temp file, verify identical SHA-256 hashes on all untouched tensors and full header/alignment compliance, atomically rename, and leave the source file byte-identical.

---

## 5. System Architecture Blueprint (`ARIA_BLUEPRINT_v1.0`)

### 5.1 System Topology

```
┌──────────────────────── Browser UI (Next.js 15 + React 19 + Three.js) ───────────────────────┐
│  • 3D Model View (Three.js InstancedMesh)    • 3D Tensor Heightmap (Float32 DataTexture GPU) │
│  • ByteMap & blk.N×role LayerGrid (Canvas2D) • Binary Bit & GGUF Block Inspector             │
│  • Offline Gradient & Step (W - ηG) Panel    • Overlay Journal (Undo/Redo) & Export Wizard   │
└──────────────▲───────────────────────────────────────────────────────────────────────────────┘
               │ HTTP JSON + Binary Float32/Uint8 ArrayBuffers + SSE Progress
               │ (127.0.0.1 only · X-WeightLab-Token · Strict Origin Check)
┌──────────────┴────────────────── Local Engine (Python 3.11+ / FastAPI) ──────────────────────┐
│  • Format Adapters: gguf.py · safetensors.py · npy.py · pt_grads.py (weights_only=True)      │
│  • Universal Codec Bridge: libggml_bridge.py ──ctypes──▶ libggml-base.so/.dll/.dylib (~2 MB) │
│  • Services: tiles.py (abs-max LOD) · stats.py · binary_ops.py · gradient_ops.py             │
│  • Pattern & 3D Export: wmap_codec.py (Zstd binary) · mesh_export.py (trimesh .glb / .ply)   │
│  • Safe Writer & Verifier: exporter.py (copy-patch / stream-rewrite) · verifier.py (SHA-256) │
│  • State & Cache: SQLite (sessions, journal_entries, tile_cache, stats_cache) + write locks  │
└──────────────▲───────────────────────────────────────────────────────────────────────────────┘
               │ Read-Only mmap / positioned pread (0 disk duplication, < 500 MB RSS)
        Local Model Checkpoints (.gguf / .safetensors / .npy / .pt) & Saved .wmap Files
```

### 5.2 Native `libggml` C ABI Bridge (Zero-Compromise Codec)
- Build CPU-only `libggml` from `ggml-org/ggml` (CMake `-DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_VULKAN=OFF -DBUILD_SHARED_LIBS=ON`) → produces a portable ~2 MB shared library with **zero LLM inference code**.
- Python `ctypes` wrapper (`engine/weightlab/codecs/libggml_bridge.py`) binds:
  - `ggml_get_type_traits(int type_id)` → reads `blck_size`, `type_size`, `to_float` function pointer, and `from_float_ref` function pointer dynamically at runtime ([`ggml.h`](https://github.com/ggml-org/ggml/blob/master/include/ggml.h)).
  - `ggml_quantize_chunk(int type_id, float* src, void* dst, int64 start, int64 nrows, int64 n_per_row, float* imatrix)` → bit-exact block re-encoding for `Q4_0`–`Q8_0`, `Q2_K`–`Q6_K`, `IQ*`, `MXFP4`, `NVFP4`, `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0`.
- **Fallback safety:** If a future GGUF introduces a type ID `>= GGML_TYPE_COUNT`, the adapter automatically falls back to offset-delta sizing and exposes raw byte/bit editing without crashing.

### 5.3 Portable `.wmap` Weight Pattern File Specification (v1)
Designed to capture a 7B–70B model's complete 3D weight topography in **2–25 MB** with **zero runnable model weights**:

```
WMAP Binary Container (Little-Endian)
├─ Header (32 bytes)
│   ├─ magic           char[4]  = "WMAP" (0x57 0x4D 0x41 0x50)
│   ├─ version         uint16   = 1
│   ├─ flags           uint16   (bit 0 = Zstd compressed payload, bit 1 = includes gradient layer)
│   ├─ tensor_count    uint32
│   ├─ json_meta_len   uint32   (length of UTF-8 JSON model skeleton + tensor index)
│   ├─ payload_len     uint64   (length of compressed tile/stats binary blob)
│   └─ sha256_prefix   uint8[8] (integrity checksum prefix over payload)
├─ JSON Skeleton (json_meta_len bytes)
│   └─ { source_name, source_format, arch, total_params, layer_count, recorded_at,
│        tensors: [{ name, logical_shape, dtype, layer_idx, role,
│                    stats: {min, max, mean, std, rms, sparsity, nan_count, inf_count, hist64[]},
│                    top_outliers: [[r, c, val], ...],
│                    tile_offset, tile_lod_dims: [rows, cols] }] }
└─ Zstd-Compressed Pattern Blob (payload_len bytes)
    └─ Per tensor: Float16/Int8-quantized 3-channel LOD grid [abs_max, signed_mean, std_dev]
       (default 128×128 for standard layers, 256×256 for embeddings/output; 0 raw weights stored)
```

- **3D Mesh Generation (`mesh_export.py` via `trimesh`):**
  - Reads any `.wmap` file, builds either a single-tensor displaced grid mesh or a full-model stacked 3D scene (each layer block positioned along the Y-axis with its top surface displaced by `abs_max` height and vertex-colored with a diverging blue/white/red palette for signed mean).
  - Exports via `trimesh.exchange.gltf.export_glb` (with optional `extension_draco=True` when `DracoPy` is installed) or `trimesh.PointCloud(..., colors=...).export(..., file_type="ply")` ([trimesh docs](https://trimesh.org/trimesh.exchange.gltf.html)).

### 5.4 SQLite State & Cache Schema (`engine/weightlab/db/schema.sql`)

```sql
CREATE TABLE models (
  id              TEXT PRIMARY KEY,
  display_name    TEXT NOT NULL,
  format          TEXT NOT NULL,       -- 'gguf' | 'safetensors' | 'npy' | 'wmap'
  paths_json      TEXT NOT NULL,       -- JSON array of local read-only paths
  arch            TEXT,
  total_params    INTEGER NOT NULL,
  total_bytes     INTEGER NOT NULL,
  tensor_count    INTEGER NOT NULL,
  is_readonly     INTEGER NOT NULL DEFAULT 0, -- 1 for .wmap
  attached_grad_id TEXT REFERENCES models(id),
  created_at      TEXT NOT NULL
);

CREATE TABLE journal_entries (
  id              INTEGER PRIMARY KEY AUTOINCREMENT,
  model_id        TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
  seq             INTEGER NOT NULL,    -- monotonic per-model order
  tensor_name     TEXT NOT NULL,
  edit_mode       TEXT NOT NULL,       -- 'binary_bit' | 'binary_bytes' | 'float_op' | 'gradient_step' | 'promote_dtype' | 'meta_kv'
  params_json     TEXT NOT NULL,       -- op params, bit masks, step eta, or target dtype
  byte_ranges_json TEXT NOT NULL,      -- [{offset, orig_b64, new_b64}] for exact undo/redo
  affected_count  INTEGER NOT NULL,
  max_abs_delta   REAL NOT NULL,
  has_non_finite  INTEGER NOT NULL DEFAULT 0,
  enabled         INTEGER NOT NULL DEFAULT 1,
  created_at      TEXT NOT NULL,
  UNIQUE(model_id, seq)
);

CREATE TABLE stats_cache (
  model_id        TEXT NOT NULL,
  tensor_name     TEXT NOT NULL,
  journal_seq     INTEGER NOT NULL,
  stats_json      TEXT NOT NULL,
  PRIMARY KEY (model_id, tensor_name, journal_seq)
);
```

### 5.5 API Contract (FastAPI, `127.0.0.1` Only)
Every request requires `X-WeightLab-Token: <session_token>` and a whitelisted `Origin: http://localhost:3000`. Errors use a uniform envelope `{ "error": string, "code": string, "details"?: object }`.

| Method & Path | Payload / Params | Response |
|---|---|---|
| `POST /api/models/open` | `{ paths: string[], kind?: "weights"\|"gradients"\|"wmap" }` or `{ demo: true }` | `201 { modelId, summary, byteMap, layerGrid }` |
| `GET /api/models/{id}` | `?page=1&q=&dtype=` | `{ model, metadata[], tensors[], journalHead }` |
| `POST /api/models/{id}/attach-gradients` | `{ paths: string[] }` | `{ gradModelId, matchedTensors, unmatched[] }` |
| `GET /api/models/{id}/tensors/{name}/tile` | `?level=0&x=0&y=0&w=256&h=256&agg=absmax&source=weights\|grad\|delta` | `application/octet-stream` (`Float32Array` + `X-Tile-Min/Max` headers) |
| `GET /api/models/{id}/tensors/{name}/block` | `?row=&col=` | `{ physicalOffset, blockIndex, blockBytesHex, fields: [{name, bitStart, bitLen, hex, decoded}], affectedElements: [[r,c],...] }` |
| `POST /api/models/{id}/edits/preview` | `{ tensor, mode, params }` | `{ beforeStats, afterStats, maxAbsDelta, affectedCount, hasNonFinite, affectedIndices[] }` |
| `POST /api/models/{id}/edits` | `{ tensor, mode, params }` | `201 { entryId, seq, summary }` |
| `POST /api/models/{id}/undo` / `/redo` | — | `{ seq, activeCount }` |
| `POST /api/models/{id}/record-wmap` | `{ outPath, resolution: 64\|128\|256, includeGradients: bool }` | `202 { jobId }` (SSE stream at `/api/jobs/{jobId}/events`) |
| `POST /api/models/{id}/export-3d` | `{ outPath, format: "glb"\|"ply", scope: "full_model"\|"tensor", tensor?, draco?: bool }` | `202 { jobId }` |
| `POST /api/models/{id}/export` | `{ outPath, format, allowNonFinite?: false, verifySha256?: true }` | `202 { jobId }` |

### 5.6 Security Architecture
- **Localhost Isolation & DNS-Rebinding Defense:** FastAPI binds strictly to `127.0.0.1`, generates a 256-bit random `X-WeightLab-Token` per launch, and rejects any request whose `Origin`/`Host` is not `localhost`/`127.0.0.1`.
- **Path Jail & Bounds Hardening:** Canonicalize all paths (`os.path.realpath`), reject `..` traversal in shard `index.json` files, bounds-check every tensor `data_start + offset + nbytes <= file_size` before reading, and enforce a per-request decode budget (≤ 2M elements).
- **Concurrency & Data Safety:** Per-model `asyncio.Lock` prevents torn writes; source checkpoints open `O_RDONLY`; exports write to `<outPath>.weightlab.tmp`, verify structure + SHA-256, then `os.replace()` atomically; `.pt` files load strictly with `weights_only=True`.

### 5.7 Monorepo Directory Structure

```
weightlab/
├─ apps/web/                         # Next.js 15 + React 19 + TypeScript + Tailwind 4
│  ├─ app/                           # Routes: /, /model/[id], /compare, /export
│  ├─ components/
│  │  ├─ scene3d/                    # ModelStack3D.tsx (InstancedMesh), TensorTerrain3D.tsx (GPU shader), RaycastPicker.ts
│  │  ├─ editors/                    # BinaryBitEditor.tsx (IEEE-754 + GGUF block), GradientStepPanel.tsx, BulkOpsPanel.tsx
│  │  ├─ overview/                   # ByteMapCanvas.tsx, LayerGridCanvas.tsx, MetadataTable.tsx
│  │  └─ workbench/                  # TensorTree.tsx, JournalDrawer.tsx, WmapRecorderModal.tsx, ExportWizard.tsx
│  └─ lib/                           # apiClient.ts (token + binary ArrayBuffer), colormaps.ts, state.ts (Zustand)
├─ engine/                           # Python 3.11+ FastAPI Local Engine
│  ├─ native/ggml/                   # CMakeLists.txt building CPU-only libggml-base shared lib
│  ├─ weightlab/
│  │  ├─ formats/                    # gguf.py, safetensors.py, npy.py, pt_grads.py, wmap.py, logical_shape.py
│  │  ├─ codecs/                     # libggml_bridge.py (ctypes), ieee754_bits.py, block_inspector.py
│  │  ├─ services/                   # tiles.py, stats.py, journal.py, gradient_ops.py, exporter.py, verifier.py, mesh_export.py
│  │  ├─ db/                         # schema.sql, store.py (SQLite + per-model locks)
│  │  └─ api/                        # main.py, routes_models.py, routes_edits.py, routes_export.py, auth_middleware.py
│  └─ tests/                         # fixtures/, unit/, property/, fuzz/, golden_libggml/
└─ docs/                             # WEIGHTLAB_MASTER_PLAN.md, wmap-spec.md
```

---

## 6. Phased Implementation Plan (`ALEX_PLAN_v1.0`)

### Critical Path
`1.1 CPU-only libggml build & ctypes bridge` → `1.2 GGUF/SafeTensors mmap parsers + LogicalShape` → `2.1 Abs-max LOD tile service & Binary Block Inspector` → `3.1 Overlay Journal + Copy-and-Patch / Atomic Exporter` → `4.1 Full 3D Model View & GPU-Displaced Heightmap` → `5.1 .wmap Recorder & trimesh .glb/.ply Exporter` → `6.1 Offline Gradient Editor (W - ηG) & End-to-End QA`

### Milestones (Relative Effort Sizing)

| Milestone | Scope & Shippable Demo | Effort |
|---|---|---|
| **M0: Foundations & `libggml` Bridge** | Repo scaffold, CPU-only `libggml` build, `ctypes` bridge passing golden-vector tests across F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q6_K/MXFP4/NVFP4, demo fixture generator, security middleware. | **M** |
| **M1: Lazy Inspector + ByteMap & LayerGrid** | Zero-duplication `mmap` readers (GGUF v2/v3, SafeTensors single/sharded, `.npy`), `LogicalShape` reversal, unknown-type fallback, ByteMap, `blk.N × role` LayerGrid, Metadata KV table. | **M** |
| **M2: Full 3D Model View & 3D Heightmap** | Abs-max LOD tile service (`Float32` binary API), Three.js `InstancedMesh` full-model stack, GPU `DataTexture` 512×512 heightmap shader, raycast picking, 2D synchronized heatmap toggle. | **L** |
| **M3: Binary Bit Editor & 3-Mode Quantized Editing** | IEEE-754 bitfield toggles + GGUF block inspector (`d`, `dmin`, `scales`, `qh`, `qs`) with 3D blast-radius highlighting, `libggml` float re-encode, promote-to-F16/Q8_0, SQLite journal, undo/redo. | **L** |
| **M4: Atomic Export & Verification Pipeline** | Copy-and-patch + streaming rewrite, `NaN`/`±Inf` safety gate, GGUF C-reader invariant checks (no nested arrays, power-of-two alignment, ≤ 64 B names), per-tensor SHA-256 verification. | **M** |
| **M5: `.wmap` Pattern Recorder & `.glb`/`.ply` 3D Export** | Streaming `.wmap` Zstd writer (< 500 MB RSS), standalone `.wmap` 3D loader (no GGUF required), server-side `trimesh` `.glb`/`.ply` exporter for full model & single tensors. | **M** |
| **M6: Offline Gradient Editing & Polish** | Attach `.safetensors`/`.npy`/`weights_only=True` `.pt` gradients & AdamW states, 3D gradient view, clip/mask/scale/bit-edit, `W' = W - η·G` step preview/apply, Model/Gradient/`.wmap` Diff view. | **M** |

### Granular Micro-Task Checklist (with Binary DoDs)

**Layer: Native Codec & Data (`M0–M1`)**
- `[ ] 1.1` Build CPU-only `libggml` shared library & `libggml_bridge.py` — **DoD:** `pytest tests/golden_libggml/` passes round-trip dequant/quant for `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `MXFP4`, and `NVFP4`. — `[HIGH]`
- `[ ] 1.2` Implement `gguf.py` `mmap` reader + `LogicalShape` reversal + unknown-type offset-delta fallback — **DoD:** Opens a 4+ GB GGUF in < 5 s with < 500 MB RSS, reverses `ne[]`, and flags big-endian/permuted layouts. — `[MED]`
- `[ ] 1.3` Implement `safetensors.py` (all modern dtypes + `index.json` shard resolver) & `npy.py` — **DoD:** Parses sharded FP8/BF16 SafeTensors and rejects path-escaping shard names or > 100 MB headers. — `[MED] [SEC]`
- `[ ] 1.4` Create SQLite schema (`models`, `journal_entries`, `stats_cache`) + per-model `asyncio.Lock` — **DoD:** Concurrent edit requests serialize cleanly with zero lost updates or SQLite lock errors. — `[LOW]`
- `[ ] 1.5` Build demo fixture generator (< 5 MB GGUF + SafeTensors + gradient `.npy` + `.wmap`) — **DoD:** App boots and loads a working multi-dtype demo with zero external files. — `[LOW]`

**Layer: Core Logic — Tiles, Binary Editor, Exporter, `.wmap`, Gradients (`M2–M6`)**
- `[ ] 2.1` Implement `tiles.py` (abs-max, signed-mean, std-dev LOD pyramid + overlay application) — **DoD:** Returns a `512×512` `Float32` binary tile of a 4096×11008 tensor in < 250 ms with < 2M element decode cap. — `[MED]`
- `[ ] 2.2` Implement `ieee754_bits.py` & `block_inspector.py` (bitfield decoder, nibble/scale patcher, blast-radius calculator) — **DoD:** Editing a `Q4_0` nibble returns `affectedCount == 1`; editing `d` returns all 32 `[r, c]` indices and updated floats. — `[HIGH]`
- `[ ] 2.3` Implement `exporter.py` (copy-and-patch + streaming rewrite) & `verifier.py` — **DoD:** Exported GGUF passes header re-parse, enforces no nested arrays and power-of-two alignment, and matches SHA-256 on 100% of untouched tensors. — `[HIGH] [SEC]`
- `[ ] 2.4` Implement `wmap.py` streaming recorder & standalone reader — **DoD:** Streams a 7B GGUF with < 500 MB RSS into a < 25 MB `.wmap` file containing zero raw weight blocks. — `[MED]`
- `[ ] 2.5` Implement `mesh_export.py` via `trimesh` (`.glb` vertex-colored mesh + `.ply` point cloud) — **DoD:** Exports a valid `.glb` that loads cleanly in Three.js and Blender with non-zero vertex colors. — `[MED]`
- `[ ] 2.6` Implement `pt_grads.py` (`weights_only=True`) & `gradient_ops.py` (clip/mask/scale/bit-edit/`W' = W - η·G`) — **DoD:** Applying `η = 1e-3` on matched tensors previews exact `ΔW` stats and writes cleanly to the overlay journal. — `[MED] [SEC]`

**Layer: API & Security (`M0–M4`)**
- `[ ] 3.1` Implement `auth_middleware.py` (`127.0.0.1` bind, `X-WeightLab-Token`, strict `Origin` check) — **DoD:** Requests missing the token or from a non-localhost `Origin` receive HTTP 403. — `[MED] [SEC]`
- `[ ] 3.2` Expose all REST, binary tile, and SSE job endpoints per §5.5 — **DoD:** OpenAPI contract matches frontend client types and passes automated smoke suite. — `[MED]`

**Layer: 3D & Workbench UI (`M1–M6`)**
- `[ ] 4.1` Build `ByteMapCanvas.tsx` and `LayerGridCanvas.tsx` — **DoD:** Clicking any segment or `blk.N × role` cell selects the exact tensor and updates the inspector. — `[MED]`
- `[ ] 4.2` Build `ModelStack3D.tsx` (`InstancedMesh`) & `TensorTerrain3D.tsx` (GPU `DataTexture` vertex displacement) — **DoD:** Renders 32-layer stack and 512×512 displaced terrain at ≥ 30 fps with accurate raycast `[row, col]` picking. — `[HIGH]`
- `[ ] 4.3` Build `BinaryBitEditor.tsx` (Sign/Exp/Mantissa toggles + GGUF block byte/nibble editor + `NaN`/`Inf` badge) — **DoD:** Toggling any bit updates the 3D heightmap and highlights affected block neighbors before commit. — `[MED]`
- `[ ] 4.4` Build `GradientStepPanel.tsx`, `WmapRecorderModal.tsx`, `JournalDrawer.tsx`, and `ExportWizard.tsx` — **DoD:** User can record `.wmap`, export `.glb`, edit gradients, undo/redo, and export verified GGUF end-to-end. — `[MED]`

---

## 7. QA & Verification Strategy (`QUINN_TEST_PLAN`)

- **Golden-Vector Codec Tests:** Compare `libggml_bridge` decode/re-encode outputs on 100 random blocks per quant type (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `TQ1_0`, `TQ2_0`) against `ggml` reference vectors.
- **Property-Based Round-Trip Tests:** Random binary bit-flips, nibble edits, and float/gradient edits → export → re-read → confirm touched bytes match the journal and untouched tensor SHA-256 hashes are 100% identical.
- **Fuzzing & Security Tests:** Truncated GGUF/SafeTensors headers, `tensor_count = 2^62`, out-of-bounds offsets (`CVE-2026-133610` regression), nested GGUF arrays, non-power-of-two `general.alignment`, `..` paths in shard `index.json`, malicious pickle `.pt` payloads (must be rejected by `weights_only=True`), and cross-origin CSRF/DNS-rebinding requests (must return 403).
- **3D & `.wmap`/`.glb` Integrity Tests:** Record `.wmap` from demo GGUF → delete demo GGUF → open `.wmap` standalone → assert 3D scene loads and `.glb` passes `trimesh.load()` validation.
- **Performance Benchmarks:** Open 8 GB synthetic GGUF in < 5 s (< 500 MB RSS); render `512×512` 3D tile in < 250 ms; stream `.wmap` recording with flat RSS.
- **UI End-to-End (Playwright):** Open demo → click layer in 3D Model View → pick spike in 3D Heightmap → flip bit in Binary Inspector → observe 3D update → undo → export → re-parse exported file.

---

## 8. Verified Primary Sources & References

1. [ggml-org/ggml — GGUF Format Specification (`docs/gguf.md`)](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
2. [ggml-org/ggml — `include/ggml.h` (`ggml_type_traits`, `ggml_type`)](https://github.com/ggml-org/ggml/blob/master/include/ggml.h)
3. [ggml-org/llama.cpp — `ggml/src/ggml.c` (`ggml_get_type_traits`)](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml.c)
4. [ggml-org/llama.cpp — `gguf-py/README.md` (`gguf_editor_gui.py` & CLI scripts)](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/README.md)
5. [Tensref — Empirical GGUF Container & Quantized Block Reference](https://tensref.org/formats/gguf)
6. [dwarez — GGUF Quantization, Bit by Bit (`Q4_K` / `Q5_K`)](https://dwarez.dev/blog/gguf-quantization-bit-by-bit)
7. [arXiv:2611.17526 — Quantized Tensor Programs (`Q4_0` signed-max scale `d = xm / -8`)](https://arxiv.org/html/2611.17526v1)
8. [ggml-org/llama.cpp #3957 — GGUF Endianness Detection](https://github.com/ggml-org/llama.cpp/issues/3957)
9. [ggml-org/llama.cpp #12617 — `llama-gguf` Example Binary Data-Check Abort](https://github.com/ggml-org/llama.cpp/issues/12617)
10. [ggml-org/llama.cpp #15095 — Native MXFP4 Support](https://github.com/ggml-org/llama.cpp/discussions/15095)
11. [ggml-org/llama.cpp #26989 — `GGML_TYPE_NVFP4` Definition](https://github.com/ggml-org/llama.cpp/issues/26989)
12. [ggml-org/llama.cpp #24477 — `TQ2_0` Quantization Support](https://github.com/ggml-org/llama.cpp/issues/24477)
13. [Hugging Face SafeTensors — Core Rust Library Validation & 100 MB Header Cap](https://deepwiki.com/huggingface/safetensors/2.2-core-rust-library)
14. [`@huggingface/hub` — SafeTensors Modern Dtype List & `@huggingface/gguf`](https://huggingface.co/docs/huggingface.js/hub/modules)
15. [PyTorch Docs — Serialization Semantics (`weights_only=True` Default)](https://docs.pytorch.org/docs/stable/notes/serialization.html)
16. [ONNX Runtime — 2 GB Protobuf Limit & External Data](https://onnxruntime.ai/docs/tutorials/web/large-models.html)
17. [trimesh Documentation — glTF / GLB Binary Mesh & Vertex Color Export](https://trimesh.org/trimesh.exchange.gltf.html)
18. [lutzroeder/netron — Neural Network Visualizer (Experimental GGUF)](https://github.com/lutzroeder/netron)
19. [Justin Chu — Weights Viz (GGUF, SafeTensors, ONNX Layout Viewer)](https://www.justinchuby.com/weights-viz/)
20. [VS Code Marketplace — WeightScope (Safetensors, GGUF & Checkpoint Inspector)](https://marketplace.visualstudio.com/items?itemName=MariaRajabzadeh.weightscope)
21. [JetBrains Marketplace — GGUF Editor Plugin](https://plugins.jetbrains.com/plugin/31505-gguf-editor)
22. [antirez/gguf-tools — C GGUF Library & CLI](https://github.com/antirez/gguf-tools) & [NVD CVE-2026-133610](https://nvd.nist.gov/vuln/detail/CVE-2026-133610)
23. [kabachuha/abliterate.cpp — Quantized GGUF Abliteration](https://github.com/kabachuha/abliterate.cpp)
24. [Arditi et al. (2024) — Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)
