import { encodeNodeProto, encodeTensorProto, parseNpy, parseONNX, parseSafetensors, serializeNpy, serializeSafetensors } from './formatsCodec';
import { buildGGUFHeaderBytes, parseGGUF, parseGGUFStreaming, SerializableTensor, serializeGGUF } from './ggufCodec';
import { HF_LIVE_PRESETS } from './hfLivePresets';
import { loadHfLiveLoader, loadWmapCodec } from './lazyEngines';
import { decodeTensorBytesToFloat32, encodeFloat32ToTensorBytes, quantizeBlock } from './quantCodecs';
import { resolveBaseTensorFloats } from './tensorFloatHelpers';
import { ByteSliceSource, GGMLType, GGUFValueType, MetadataEntry, UnifiedModel } from './types';
import { mulberry32 } from './weightMath';

export type DemoModelId =
  | 'inkling_26b_nvfp4'
  | 'qwen4_35b_a3b_nvfp4'
  | 'qwen4_35b_a3b_coder_nvfp4'
  | 'deepseek_v4_1_flash_nvfp4'
  | 'kimi_k3_1_pro_nvfp4'
  | 'glm_5_3_nvfp4'
  | 'qwen4_nvfp4'
  | 'ergo_1_nvfp4'
  | 'bigllm_26b_stream'
  | 'bigllm_2b_stream'
  | 'microllama_gguf'
  | 'visionpatch_safetensors'
  | 'nanoclassifier_onnx'
  | 'grad_dump_npy'
  | 'microllama_wmap';

export const DEFAULT_STARTUP_DEMO_ID: DemoModelId = 'visionpatch_safetensors';

export type DemoFixtureGroup = 'compact' | 'large' | 'live_hf';

export interface DemoFixtureInfo {
  id: DemoModelId;
  fileName: string;
  label: string;
  format: string;
  summary: string;
  group: DemoFixtureGroup;
  isMoE?: boolean;
  isLiveHf?: boolean;
  hfRepoId?: string;
  moeSummaryBadge?: string;
  moeExpertCount?: number;
  moeArchTag?: string;
}

const LIVE_HF_FIXTURES: DemoFixtureInfo[] = HF_LIVE_PRESETS.map((p) => ({
  id: p.demoId,
  fileName: `${p.repoId} (Live HF)`,
  label: p.label,
  format: 'Live HF',
  summary: p.summary,
  group: 'live_hf',
  isMoE: true,
  isLiveHf: true,
  hfRepoId: p.repoId,
  moeSummaryBadge: p.moeSummaryBadge,
  moeExpertCount: p.moeExpertCount,
  moeArchTag: p.moeArchTag,
}));

export const DEMO_FIXTURES: DemoFixtureInfo[] = [
  // Compact offline fixtures (fast local editing & export)
  {
    id: 'visionpatch_safetensors',
    fileName: 'VisionPatch-Tiny.safetensors',
    label: 'VisionPatch-Tiny (SafeTensors)',
    format: 'SafeTensors',
    summary: 'Compact ViT/MLP checkpoint with F16, BF16, and F32 tensors',
    group: 'compact',
  },
  {
    id: 'microllama_gguf',
    fileName: 'MicroLlama-4L.gguf',
    label: 'MicroLlama-4L (GGUF v3)',
    format: 'GGUF',
    summary: '4-layer Transformer mixing Q4_K, Q4_0, Q8_0, and F16 tensors',
    group: 'compact',
  },
  {
    id: 'nanoclassifier_onnx',
    fileName: 'NanoClassifier-MLP.onnx',
    label: 'NanoClassifier-MLP (ONNX)',
    format: 'ONNX',
    summary: 'Computation DAG (MatMul → Add → Relu → Softmax) with F32 initializers',
    group: 'compact',
  },
  {
    id: 'grad_dump_npy',
    fileName: 'attn_q_grad_step42.npy',
    label: 'Saved Gradient Array (.npy)',
    format: 'NPY',
    summary: 'Standalone 64×64 NumPy F32 gradient snapshot with structured spikes',
    group: 'compact',
  },
  {
    id: 'microllama_wmap',
    fileName: 'MicroLlama-4L.wmap',
    label: 'MicroLlama-4L Pattern (.wmap)',
    format: 'WMAP',
    summary: 'Standalone 3D topography snapshot with zero runnable weights',
    group: 'compact',
  },
  // Large virtual & MoE offline fixtures
  {
    id: 'qwen4_35b_a3b_nvfp4',
    fileName: 'Qwen4-35B-A3B-NVFP4.gguf',
    label: 'Qwen4-35B-A3B · NVFP4 (Offline Fixture)',
    format: 'GGUF',
    summary: 'Offline synthetic 48-layer 128-expert Top-8 MoE demo fixture in NVFP4 for offline editing & cross-arch testing (579 tensors)',
    group: 'large',
    isMoE: true,
    moeSummaryBadge: '48L × 128E · Offline Demo',
    moeExpertCount: 128,
    moeArchTag: '48L MoE 128E · 896×2048',
  },
  {
    id: 'qwen4_35b_a3b_coder_nvfp4',
    fileName: 'Qwen4-35B-A3B-Coder-NVFP4.gguf',
    label: 'Qwen4-35B-A3B-Coder · NVFP4 (Offline Fixture)',
    format: 'GGUF',
    summary: 'Offline synthetic 48-layer 128-expert Top-8 NVFP4 MoE demo fixture with distinct expert binaries for offline transplant tests',
    group: 'large',
    isMoE: true,
    moeSummaryBadge: '48L × 128E · Offline Demo',
    moeExpertCount: 128,
    moeArchTag: '48L MoE 128E · 896×2048',
  },
  {
    id: 'inkling_26b_nvfp4',
    fileName: 'Inkling-2-Mini-26B-NVFP4.gguf',
    label: 'Inkling-2-Mini 26B · NVFP4 (Offline Fixture)',
    format: 'GGUF',
    summary: 'Offline synthetic 48-layer 26.07B-param GQA demo fixture in NVIDIA NVFP4 (435 tensors · 13.98 GB virtual stream)',
    group: 'large',
  },
  {
    id: 'bigllm_26b_stream',
    fileName: 'Inkling-2-Mini-26B-Q4_K_M.gguf',
    label: 'Inkling-2-Mini 26B · Q4_K_M (Offline Fixture)',
    format: 'GGUF',
    summary: 'Offline synthetic 48-layer 26.07B-param GQA demo fixture in Q4_K_M (435 tensors · 15.72 GB virtual stream)',
    group: 'large',
  },
  {
    id: 'bigllm_2b_stream',
    fileName: 'Inkling-2-Mini-2B-Q4_K_M.gguf',
    label: 'Inkling-2-Mini 2B · Q4_K_M (Offline Fixture)',
    format: 'GGUF',
    summary: 'Offline synthetic 24-layer 1.73B-param GQA demo fixture (219 tensors · 1.07 GB virtual stream)',
    group: 'large',
  },
  // Optional Live Hugging Face presets (requires WEIGHTLAB_ENABLE_HF=1 on local server)
  ...LIVE_HF_FIXTURES,
];

function generateStructuredMatrix(rows: number, cols: number, seed: number, scale: number, spikeAmp = 0.0): Float32Array {
  const rng = mulberry32(seed);
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const rowWave = Math.sin((r / Math.max(1, rows)) * Math.PI * 3.5 + seed * 0.13);
    for (let c = 0; c < cols; c++) {
      const colWave = Math.cos((c / Math.max(1, cols)) * Math.PI * 4.2 + seed * 0.27);
      const u1 = Math.max(1e-6, rng());
      const u2 = rng();
      const gauss = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      // Realistic transformer weight structure: subtle head bands + Gaussian bulk + occasional outlier channels
      const headBand = ((r % 16 === 0 || c % 16 === 0) ? 0.35 : 0) * rowWave * colWave;
      const outlier = spikeAmp > 0 && r === Math.floor(rows * 0.32) && c === Math.floor(cols * 0.68) ? spikeAmp : 0;
      const outlier2 = spikeAmp > 0 && r === Math.floor(rows * 0.74) && c === Math.floor(cols * 0.22) ? -spikeAmp * 0.85 : 0;
      out[r * cols + c] = (gauss * 0.55 + rowWave * colWave * 0.45 + headBand) * scale + outlier + outlier2;
    }
  }
  return out;
}

export function buildMicroLlamaGGUFBytes(variant: 'base' | 'instruct' = 'base'): Uint8Array {
  const seedShift = variant === 'instruct' ? 900 : 0;
  const hidden = 64; // ne[0]=64 (divisible by 32)
  const ffnDim = 256; // ne[0]=256 (divisible by 256 for Q4_K)
  const vocab = 96;
  const nLayers = 4;

  const metadata: MetadataEntry[] = [
    { key: 'general.architecture', valueType: 'STRING', ggufTypeId: GGUFValueType.STRING, value: 'llama' },
    {
      key: 'general.name',
      valueType: 'STRING',
      ggufTypeId: GGUFValueType.STRING,
      value: variant === 'instruct' ? 'MicroLlama-4L-Instruct' : 'MicroLlama-4L-Base',
    },
    { key: 'general.alignment', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: 32 },
    { key: 'general.file_type', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: 15 },
    { key: 'llama.block_count', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: nLayers },
    { key: 'llama.context_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: 4096 },
    { key: 'llama.embedding_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: hidden },
    { key: 'llama.feed_forward_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: ffnDim },
    { key: 'llama.attention.head_count', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: 4 },
    { key: 'llama.attention.head_count_kv', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: 4 },
    { key: 'llama.attention.layer_norm_rms_epsilon', valueType: 'FLOAT32', ggufTypeId: GGUFValueType.FLOAT32, value: 1e-5 },
    { key: 'llama.rope.freq_base', valueType: 'FLOAT32', ggufTypeId: GGUFValueType.FLOAT32, value: 500000.0 },
    { key: 'tokenizer.ggml.model', valueType: 'STRING', ggufTypeId: GGUFValueType.STRING, value: 'gpt2' },
    {
      key: 'tokenizer.ggml.tokens',
      valueType: 'ARRAY',
      ggufTypeId: GGUFValueType.ARRAY,
      arrayElemTypeId: GGUFValueType.STRING,
      value: ['<bos>', '<eos>', '<pad>', 'the', 'model', 'weight', 'tensor', 'layer'],
    },
  ];

  const tensors: SerializableTensor[] = [];
  const makeTensor = (name: string, shape: number[], dtype: string, ggmlTypeId: number, seed: number, scale: number, spike = 0) => {
    const rows = shape.length === 1 ? 1 : shape[0];
    const cols = shape.length === 1 ? shape[0] : shape[1];
    const baseFloats = generateStructuredMatrix(rows, cols, seed, scale, spike);
    if (variant === 'instruct') {
      // Controlled fine-tuning drift from base so Diff & Merge shows realistic cosine similarities (0.88..0.99)
      const drift = generateStructuredMatrix(rows, cols, seed + seedShift, scale * 0.24, spike * 0.3);
      for (let i = 0; i < baseFloats.length; i++) {
        baseFloats[i] = baseFloats[i] * 0.96 + drift[i];
      }
    }
    const rawBytes = encodeFloat32ToTensorBytes(baseFloats, dtype);
    tensors.push({ name, dtype, ggmlTypeId, logicalShape: shape, rawBytes });
  };

  makeTensor('token_embd.weight', [vocab, hidden], 'F16', GGMLType.F16, 11, 0.22, 0.85);

  for (let l = 0; l < nLayers; l++) {
    const s = 100 + l * 31;
    makeTensor(`blk.${l}.attn_norm.weight`, [hidden], 'F32', GGMLType.F32, s + 1, 0.35, 0);
    makeTensor(`blk.${l}.attn_q.weight`, [hidden, hidden], 'Q8_0', GGMLType.Q8_0, s + 2, 0.28, 1.35);
    makeTensor(`blk.${l}.attn_k.weight`, [hidden, hidden], 'Q4_0', GGMLType.Q4_0, s + 3, 0.25, 1.1);
    makeTensor(`blk.${l}.attn_v.weight`, [hidden, hidden], 'Q4_0', GGMLType.Q4_0, s + 4, 0.26, 0.9);
    makeTensor(`blk.${l}.attn_output.weight`, [hidden, hidden], 'Q8_0', GGMLType.Q8_0, s + 5, 0.24, 1.15);
    makeTensor(`blk.${l}.ffn_norm.weight`, [hidden], 'F32', GGMLType.F32, s + 6, 0.32, 0);
    makeTensor(`blk.${l}.ffn_gate.weight`, [hidden, ffnDim], 'Q4_K', GGMLType.Q4_K, s + 7, 0.21, 1.45);
    makeTensor(`blk.${l}.ffn_up.weight`, [hidden, ffnDim], 'Q4_K', GGMLType.Q4_K, s + 8, 0.20, 1.25);
    makeTensor(`blk.${l}.ffn_down.weight`, [ffnDim, hidden], 'Q8_0', GGMLType.Q8_0, s + 9, 0.19, 1.6);
  }

  makeTensor('output_norm.weight', [hidden], 'F32', GGMLType.F32, 801, 0.4, 0);
  makeTensor('output.weight', [vocab, hidden], 'F16', GGMLType.F16, 802, 0.24, 1.2);

  return serializeGGUF(metadata, tensors, 32);
}

/**
 * Generates a matching saved gradient checkpoint (.safetensors) for MicroLlama-4L
 * so Offline Gradient Editing & W' = W - eta*G work in 1 click.
 */
export function buildMicroLlamaGradientsSafetensorsBytes(): Uint8Array {
  const hidden = 64;
  const ffnDim = 256;
  const nLayers = 4;

  const metadata: MetadataEntry[] = [
    { key: 'format', valueType: 'STRING', value: 'pt_grad_dump' },
    { key: 'optimizer', valueType: 'STRING', value: 'AdamW' },
    { key: 'step', valueType: 'STRING', value: '1420' },
    { key: 'source_checkpoint', valueType: 'STRING', value: 'MicroLlama-4L.gguf' },
  ];

  const tensors: SerializableTensor[] = [];
  for (let l = 0; l < nLayers; l++) {
    const s = 5000 + l * 19;
    const addGrad = (name: string, shape: number[], seed: number, amp: number) => {
      const f = generateStructuredMatrix(shape[0], shape[1], seed, amp, amp * 4.5);
      tensors.push({
        name,
        dtype: 'F32',
        logicalShape: shape,
        rawBytes: encodeFloat32ToTensorBytes(f, 'F32'),
      });
    };
    addGrad(`blk.${l}.attn_q.weight`, [hidden, hidden], s + 1, 0.08);
    addGrad(`blk.${l}.attn_k.weight`, [hidden, hidden], s + 2, 0.06);
    addGrad(`blk.${l}.attn_v.weight`, [hidden, hidden], s + 3, 0.07);
    addGrad(`blk.${l}.attn_output.weight`, [hidden, hidden], s + 4, 0.09);
    addGrad(`blk.${l}.ffn_gate.weight`, [hidden, ffnDim], s + 5, 0.05);
    addGrad(`blk.${l}.ffn_up.weight`, [hidden, ffnDim], s + 6, 0.05);
    addGrad(`blk.${l}.ffn_down.weight`, [ffnDim, hidden], s + 7, 0.11);
  }

  return serializeSafetensors(metadata, tensors);
}

export function buildVisionPatchSafetensorsBytes(): Uint8Array {
  const metadata: MetadataEntry[] = [
    { key: 'format', valueType: 'STRING', value: 'pt' },
    { key: 'architecture', valueType: 'STRING', value: 'vit-tiny-patch16' },
    { key: 'license', valueType: 'STRING', value: 'apache-2.0' },
    { key: 'precision', valueType: 'STRING', value: 'mixed-bf16-f16-f32' },
  ];

  const tensors: SerializableTensor[] = [];
  const push = (name: string, shape: number[], dtype: string, seed: number, scale: number, spike = 0.8) => {
    const r = shape.length === 1 ? 1 : shape[0];
    const c = shape.length === 1 ? shape[0] : shape[1];
    const f = generateStructuredMatrix(r, c, seed, scale, spike);
    tensors.push({ name, dtype, logicalShape: shape, rawBytes: encodeFloat32ToTensorBytes(f, dtype) });
  };

  push('patch_embed.proj.weight', [64, 48], 'F32', 201, 0.25, 0.9);
  for (let l = 0; l < 3; l++) {
    const s = 300 + l * 17;
    push(`layers.${l}.self_attn.q_proj.weight`, [64, 64], 'BF16', s + 1, 0.22, 1.1);
    push(`layers.${l}.self_attn.k_proj.weight`, [64, 64], 'BF16', s + 2, 0.22, 0.95);
    push(`layers.${l}.self_attn.v_proj.weight`, [64, 64], 'F16', s + 3, 0.24, 1.0);
    push(`layers.${l}.self_attn.o_proj.weight`, [64, 64], 'F16', s + 4, 0.21, 1.2);
    push(`layers.${l}.mlp.fc1.weight`, [128, 64], 'BF16', s + 5, 0.19, 1.3);
    push(`layers.${l}.mlp.fc2.weight`, [64, 128], 'F16', s + 6, 0.18, 1.15);
  }
  push('head.classifier.weight', [16, 64], 'F32', 499, 0.3, 0.7);
  return serializeSafetensors(metadata, tensors);
}

export function buildNanoClassifierONNXBytes(): Uint8Array {
  const concat = (parts: Uint8Array[]) => {
    const total = parts.reduce((a, b) => a + b.byteLength, 0);
    const out = new Uint8Array(total);
    let off = 0;
    for (const p of parts) {
      out.set(p, off);
      off += p.byteLength;
    }
    return out;
  };
  const encVarint = (v: bigint) => {
    const out: number[] = [];
    let n = v;
    do {
      let b = Number(n & 0x7fn);
      n >>= 7n;
      if (n !== 0n) b |= 0x80;
      out.push(b);
    } while (n !== 0n);
    return new Uint8Array(out);
  };
  const pVar = (tag: number, v: number) => concat([encVarint(BigInt((tag << 3) | 0)), encVarint(BigInt(v))]);
  const pBytes = (tag: number, b: Uint8Array) => concat([encVarint(BigInt((tag << 3) | 2)), encVarint(BigInt(b.byteLength)), b]);
  const pStr = (tag: number, s: string) => pBytes(tag, new TextEncoder().encode(s));

  const w1 = generateStructuredMatrix(64, 48, 701, 0.3, 1.1);
  const b1 = generateStructuredMatrix(1, 48, 702, 0.08, 0);
  const w2 = generateStructuredMatrix(48, 32, 703, 0.28, 1.25);
  const b2 = generateStructuredMatrix(1, 32, 704, 0.06, 0);
  const w3 = generateStructuredMatrix(32, 16, 705, 0.32, 0.9);

  const initializers: SerializableTensor[] = [
    { name: 'fc1.weight', dtype: 'F32', logicalShape: [64, 48], rawBytes: encodeFloat32ToTensorBytes(w1, 'F32') },
    { name: 'fc1.bias', dtype: 'F32', logicalShape: [48], rawBytes: encodeFloat32ToTensorBytes(b1, 'F32') },
    { name: 'fc2.weight', dtype: 'F32', logicalShape: [48, 32], rawBytes: encodeFloat32ToTensorBytes(w2, 'F32') },
    { name: 'fc2.bias', dtype: 'F32', logicalShape: [32], rawBytes: encodeFloat32ToTensorBytes(b2, 'F32') },
    { name: 'head.weight', dtype: 'F32', logicalShape: [32, 16], rawBytes: encodeFloat32ToTensorBytes(w3, 'F32') },
  ];

  const nodes = [
    { name: 'MatMul_FC1', opType: 'MatMul', inputs: ['input', 'fc1.weight'], outputs: ['fc1_mm'] },
    { name: 'Add_Bias1', opType: 'Add', inputs: ['fc1_mm', 'fc1.bias'], outputs: ['fc1_add'] },
    { name: 'Relu_1', opType: 'Relu', inputs: ['fc1_add'], outputs: ['h1'] },
    { name: 'MatMul_FC2', opType: 'MatMul', inputs: ['h1', 'fc2.weight'], outputs: ['fc2_mm'] },
    { name: 'Add_Bias2', opType: 'Add', inputs: ['fc2_mm', 'fc2.bias'], outputs: ['fc2_add'] },
    { name: 'Relu_2', opType: 'Relu', inputs: ['fc2_add'], outputs: ['h2'] },
    { name: 'MatMul_Head', opType: 'MatMul', inputs: ['h2', 'head.weight'], outputs: ['logits'] },
    { name: 'Softmax_Out', opType: 'Softmax', inputs: ['logits'], outputs: ['probs'] },
  ];

  const graphParts: Uint8Array[] = [];
  for (const n of nodes) graphParts.push(pBytes(1, encodeNodeProto(n)));
  graphParts.push(pStr(2, 'NanoClassifier-MLP'));
  for (const t of initializers) graphParts.push(pBytes(5, encodeTensorProto(t)));
  const graphPayload = concat(graphParts);

  const modelParts = [
    pVar(1, 9), // ir_version
    pStr(2, 'WeightLab-FixtureGen'), // producer_name
    pStr(3, '1.0.0'), // producer_version
    pStr(4, 'ai.weightlab.demo'), // domain
    pVar(5, 1), // model_version
    pStr(6, 'Deterministic 3-layer MLP ONNX demo graph with editable F32 initializers.'), // doc_string
    pBytes(7, graphPayload),
  ];

  return concat(modelParts);
}

export function buildStandaloneGradNpyBytes(): Uint8Array {
  const grads = generateStructuredMatrix(64, 64, 919, 0.14, 0.95);
  return serializeNpy({
    name: 'attn_q_grad_step42',
    dtype: 'F32',
    logicalShape: [64, 64],
    rawBytes: encodeFloat32ToTensorBytes(grads, 'F32'),
  });
}

interface CachedInklingBanks {
  q4kBank: Uint8Array[];
  q6kBank: Uint8Array[];
  nvfp4Bank: Uint8Array[];
  f32Bank: Uint8Array;
  q4kRms: number;
  q6kRms: number;
  nvfp4Rms: number;
  f32Rms: number;
}

let _cachedInklingBanks: CachedInklingBanks | null = null;

function getCachedInklingBanks(): CachedInklingBanks {
  if (_cachedInklingBanks) return _cachedInklingBanks;
  const BANK_SIZE = 16;
  const computeRms = (arr: Float32Array): number => {
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
    return arr.length > 0 ? Math.sqrt(s / arr.length) : 0.16;
  };
  const makeBank = (dtype: string, blockElems: number, scale: number, seedBase: number): { bank: Uint8Array[]; rms: number } => {
    const bank: Uint8Array[] = [];
    let rmsSum = 0;
    for (let k = 0; k < BANK_SIZE; k++) {
      const f = generateStructuredMatrix(1, blockElems, seedBase + k * 29, scale, k % 5 === 0 ? scale * 3.2 : 0);
      rmsSum += computeRms(f);
      bank.push(blockElems === 1 ? encodeFloat32ToTensorBytes(f, dtype) : quantizeBlock(f, dtype));
    }
    return { bank, rms: rmsSum / BANK_SIZE };
  };
  const q4k = makeBank('Q4_K', 256, 0.16, 401);
  const q6k = makeBank('Q6_K', 256, 0.18, 701);
  const nvfp4 = makeBank('NVFP4', 64, 0.165, 551);
  const f32Floats = generateStructuredMatrix(1, 256, 901, 0.42, 0);
  const f32Bank = encodeFloat32ToTensorBytes(f32Floats, 'F32');
  _cachedInklingBanks = {
    q4kBank: q4k.bank,
    q6kBank: q6k.bank,
    nvfp4Bank: nvfp4.bank,
    f32Bank,
    q4kRms: q4k.rms,
    q6kRms: q6k.rms,
    nvfp4Rms: nvfp4.rms,
    f32Rms: computeRms(f32Floats),
  };
  return _cachedInklingBanks;
}

interface VirtualTensorDesc {
  name: string;
  dtype: string;
  ggmlTypeId: number;
  logicalShape: number[];
  byteLength: number;
  blockBytes: number;
  seed: number;
  fineTuneShift?: number;
  blocksPerExpert?: number;
}

function buildVirtualGGUFByteSourceFromDescs(
  fileName: string,
  metadata: MetadataEntry[],
  descs: VirtualTensorDesc[],
  alignment = 32,
): ByteSliceSource {
  const { headerBytes, tensorRelOffsets, dataSectionOffset, totalBytes } = buildGGUFHeaderBytes(
    metadata,
    descs,
    alignment,
  );

  const { q4kBank, q6kBank, nvfp4Bank, f32Bank } = getCachedInklingBanks();
  const BANK_SIZE = q4kBank.length;

  const tensorStarts = tensorRelOffsets.map((rel) => dataSectionOffset + rel);

  const fillRange = (start: number, end: number): Uint8Array => {
    const s = Math.max(0, Math.min(totalBytes, start));
    const e = Math.max(s, Math.min(totalBytes, end));
    const out = new Uint8Array(e - s);
    if (e <= s) return out;

    let cursor = s;
    let writePos = 0;

    // 1. Copy overlapping header bytes
    if (cursor < headerBytes.byteLength) {
      const take = Math.min(e, headerBytes.byteLength) - cursor;
      out.set(headerBytes.subarray(cursor, cursor + take), writePos);
      cursor += take;
      writePos += take;
    }

    if (cursor >= e) return out;

    // 2. Binary search first tensor overlapping cursor
    let lo = 0;
    let hi = descs.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (tensorStarts[mid] <= cursor) lo = mid;
      else hi = mid - 1;
    }

    for (let i = lo; i < descs.length && cursor < e; i++) {
      const tStart = tensorStarts[i];
      const tEnd = tStart + descs[i].byteLength;
      if (tEnd <= cursor) continue;
      if (tStart > cursor) {
        const pad = Math.min(tStart, e) - cursor;
        cursor += pad;
        writePos += pad;
        if (cursor >= e) break;
      }

      const desc = descs[i];
      const overlapEnd = Math.min(e, tEnd);
      const bank =
        desc.dtype === 'NVFP4'
          ? nvfp4Bank
          : desc.dtype === 'Q4_K'
            ? q4kBank
            : desc.dtype === 'Q6_K'
              ? q6kBank
              : null;
      const bBytes = desc.blockBytes;

      while (cursor < overlapEnd) {
        const localOff = cursor - tStart;
        if (bank) {
          const blkIdx = Math.floor(localOff / bBytes);
          const inBlk = localOff % bBytes;
          let effSeed = desc.seed;
          if (desc.fineTuneShift) {
            if (desc.blocksPerExpert && desc.blocksPerExpert > 0) {
              const slotIdx = Math.floor(blkIdx / desc.blocksPerExpert);
              const localBlk = blkIdx % desc.blocksPerExpert;
              const slotHash =
                ((Math.imul(slotIdx + 17, 2654435761) ^ Math.imul(desc.seed + 3, 2246822519)) >>> 0) % 100;
              // Realistic MoE fine-tuning: ~25% near-base experts, ~55% moderate adaptation, ~20% heavy drift
              const driftThreshold = slotHash < 25 ? 2 : slotHash < 78 ? 6 : 14;
              if (localBlk === 0 || (localBlk % 16) < driftThreshold) {
                effSeed = desc.seed + desc.fineTuneShift;
              }
            } else {
              effSeed = desc.seed + desc.fineTuneShift;
            }
          }
          const h = Math.imul((blkIdx + 1) ^ Math.imul(effSeed + 1, 2246822519), 2654435761);
          const variant = ((h ^ (h >>> 15)) >>> 0) % BANK_SIZE;
          const blkData = bank[variant];
          const take = Math.min(overlapEnd - cursor, bBytes - inBlk);
          out.set(blkData.subarray(inBlk, inBlk + take), writePos);
          cursor += take;
          writePos += take;
        } else {
          // F32 norm or router vector
          const inBank = (localOff + (desc.seed % 64) * 4) % f32Bank.byteLength;
          const take = Math.min(overlapEnd - cursor, f32Bank.byteLength - inBank);
          out.set(f32Bank.subarray(inBank, inBank + take), writePos);
          cursor += take;
          writePos += take;
        }
      }
    }
    return out;
  };

  return {
    name: fileName,
    size: totalBytes,
    async readSlice(start: number, end: number): Promise<Uint8Array> {
      return fillRange(start, end);
    },
  };
}

interface VirtualInklingConfig {
  fileName: string;
  generalName: string;
  nLayers: number;
  hidden: number;
  kvDim: number;
  headCount: number;
  headCountKv: number;
  ffnDim: number;
  vocab: number;
  contextLength: number;
  quantScheme: 'Q4_K_M' | 'NVFP4';
}

function createVirtualInklingByteSource(cfg: VirtualInklingConfig): ByteSliceSource {
  const {
    fileName,
    generalName,
    nLayers,
    hidden,
    kvDim,
    headCount,
    headCountKv,
    ffnDim,
    vocab,
    contextLength,
    quantScheme,
  } = cfg;
  const alignment = 32;
  const isNvfp4 = quantScheme === 'NVFP4';

  const metadata: MetadataEntry[] = [
    { key: 'general.architecture', valueType: 'STRING', ggufTypeId: GGUFValueType.STRING, value: 'llama' },
    { key: 'general.name', valueType: 'STRING', ggufTypeId: GGUFValueType.STRING, value: generalName },
    { key: 'general.alignment', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: alignment },
    { key: 'general.file_type', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: isNvfp4 ? 40 : 15 },
    ...(isNvfp4
      ? [
          {
            key: 'general.quantization_format',
            valueType: 'STRING',
            ggufTypeId: GGUFValueType.STRING,
            value: 'NVFP4 (E2M1 + UE4M3 16-elem micro-scales)',
          },
        ]
      : []),
    { key: 'llama.block_count', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: nLayers },
    { key: 'llama.context_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: contextLength },
    { key: 'llama.embedding_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: hidden },
    { key: 'llama.feed_forward_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: ffnDim },
    { key: 'llama.attention.head_count', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: headCount },
    { key: 'llama.attention.head_count_kv', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: headCountKv },
    { key: 'llama.attention.layer_norm_rms_epsilon', valueType: 'FLOAT32', ggufTypeId: GGUFValueType.FLOAT32, value: 1e-6 },
    { key: 'llama.rope.freq_base', valueType: 'FLOAT32', ggufTypeId: GGUFValueType.FLOAT32, value: 1000000.0 },
    { key: 'tokenizer.ggml.model', valueType: 'STRING', ggufTypeId: GGUFValueType.STRING, value: 'gpt2' },
  ];

  const descs: VirtualTensorDesc[] = [];
  const pushDesc = (
    name: string,
    shape: number[],
    dtype: string,
    ggmlTypeId: number,
    blockElems: number,
    blockBytes: number,
    seed: number,
  ) => {
    const elems = shape.reduce((a, b) => a * b, 1);
    const byteLength = Math.ceil(elems / blockElems) * blockBytes;
    descs.push({ name, dtype, ggmlTypeId, logicalShape: shape, byteLength, blockBytes, seed });
  };

  const linDtype = isNvfp4 ? 'NVFP4' : 'Q4_K';
  const linTypeId = isNvfp4 ? GGMLType.NVFP4 : GGMLType.Q4_K;
  const linBlockElems = isNvfp4 ? 64 : 256;
  const linBlockBytes = isNvfp4 ? 36 : 144;

  const downDtype = isNvfp4 ? 'NVFP4' : 'Q6_K';
  const downTypeId = isNvfp4 ? GGMLType.NVFP4 : GGMLType.Q6_K;
  const downBlockElems = isNvfp4 ? 64 : 256;
  const downBlockBytes = isNvfp4 ? 36 : 210;

  pushDesc('token_embd.weight', [vocab, hidden], 'Q6_K', GGMLType.Q6_K, 256, 210, 17);
  for (let l = 0; l < nLayers; l++) {
    const s = 1000 + l * 47;
    pushDesc(`blk.${l}.attn_norm.weight`, [hidden], 'F32', GGMLType.F32, 1, 4, s + 1);
    pushDesc(`blk.${l}.attn_q.weight`, [hidden, hidden], linDtype, linTypeId, linBlockElems, linBlockBytes, s + 2);
    pushDesc(`blk.${l}.attn_k.weight`, [kvDim, hidden], linDtype, linTypeId, linBlockElems, linBlockBytes, s + 3);
    pushDesc(`blk.${l}.attn_v.weight`, [kvDim, hidden], linDtype, linTypeId, linBlockElems, linBlockBytes, s + 4);
    pushDesc(`blk.${l}.attn_output.weight`, [hidden, hidden], linDtype, linTypeId, linBlockElems, linBlockBytes, s + 5);
    pushDesc(`blk.${l}.ffn_norm.weight`, [hidden], 'F32', GGMLType.F32, 1, 4, s + 6);
    pushDesc(`blk.${l}.ffn_gate.weight`, [ffnDim, hidden], linDtype, linTypeId, linBlockElems, linBlockBytes, s + 7);
    pushDesc(`blk.${l}.ffn_up.weight`, [ffnDim, hidden], linDtype, linTypeId, linBlockElems, linBlockBytes, s + 8);
    pushDesc(`blk.${l}.ffn_down.weight`, [hidden, ffnDim], downDtype, downTypeId, downBlockElems, downBlockBytes, s + 9);
  }
  pushDesc('output_norm.weight', [hidden], 'F32', GGMLType.F32, 1, 4, 9001);
  pushDesc('output.weight', [vocab, hidden], 'Q6_K', GGMLType.Q6_K, 256, 210, 9002);

  return buildVirtualGGUFByteSourceFromDescs(fileName, metadata, descs, alignment);
}

/**
 * Deterministic zero-RAM virtual disk-backed ByteSliceSource for Inkling-2-Mini 2B (Q4_K_M)
 * (24 layers, 1.73B params, 219 tensors, ~1.07 GB GGUF v3).
 */
export function createVirtualBigLLMByteSource(fileName = 'Inkling-2-Mini-2B-Q4_K_M.gguf'): ByteSliceSource {
  return createVirtualInklingByteSource({
    fileName,
    generalName: 'Inkling-2-Mini-2B-Q4_K_M',
    nLayers: 24,
    hidden: 2048,
    kvDim: 512,
    headCount: 16,
    headCountKv: 4,
    ffnDim: 8192,
    vocab: 65536,
    contextLength: 32768,
    quantScheme: 'Q4_K_M',
  });
}

/**
 * Deterministic zero-RAM virtual disk-backed ByteSliceSource for Inkling-2-Mini 26B (Q4_K_M)
 * (48 layers, 26.07B exact params, 435 tensors, ~15.72 GB GGUF v3 with 64-bit offsets).
 */
export function createVirtualInkling26BByteSource(fileName = 'Inkling-2-Mini-26B-Q4_K_M.gguf'): ByteSliceSource {
  return createVirtualInklingByteSource({
    fileName,
    generalName: 'Inkling-2-Mini-26B-Q4_K_M',
    nLayers: 48,
    hidden: 5120,
    kvDim: 1024, // GQA 40Q / 8KV heads (head_dim = 128)
    headCount: 40,
    headCountKv: 8,
    ffnDim: 29440,
    vocab: 131072,
    contextLength: 65536,
    quantScheme: 'Q4_K_M',
  });
}

/**
 * Deterministic zero-RAM virtual disk-backed ByteSliceSource for Inkling-2-Mini 26B NVFP4
 * (48 layers, 26.07B exact params, 435 tensors, ~13.98 GB GGUF v3, Blackwell NVFP4 4.5 bpw).
 */
export function createVirtualInkling26BNVFP4ByteSource(fileName = 'Inkling-2-Mini-26B-NVFP4.gguf'): ByteSliceSource {
  return createVirtualInklingByteSource({
    fileName,
    generalName: 'Inkling-2-Mini-26B-NVFP4',
    nLayers: 48,
    hidden: 5120,
    kvDim: 1024, // GQA 40Q / 8KV heads (head_dim = 128)
    headCount: 40,
    headCountKv: 8,
    ffnDim: 29440,
    vocab: 131072,
    contextLength: 65536,
    quantScheme: 'NVFP4',
  });
}

/**
 * Deterministic zero-RAM virtual disk-backed ByteSliceSource for Qwen4-35B-A3B NVFP4
 * (48 MoE layers, 128 routed experts Top-8, 35.36B exact total params / 3.03B active per token,
 * QK-Norm, GQA 32Q/4KV head_dim=128, 151,936 vocab, 579 tensors, ~18.71 GB GGUF v3 with 64-bit offsets).
 */
export function createVirtualQwen4MoENVFP4ByteSource(
  fileName = 'Qwen4-35B-A3B-NVFP4.gguf',
  opts?: { generalName?: string; seedOffset?: number },
): ByteSliceSource {
  const alignment = 32;
  const nLayers = 48;
  const hidden = 2048;
  const headDim = 128;
  const headCount = 32; // qDim = 4096
  const headCountKv = 4; // kvDim = 512
  const qDim = headCount * headDim; // 4096
  const kvDim = headCountKv * headDim; // 512
  const nExperts = 128;
  const nExpertsUsed = 8;
  const expertFfnDim = 896; // 14 * 64 (exact NVFP4 multiple); 8 active * 896 = 7168 active FFN width
  const activeFfnDim = nExpertsUsed * expertFfnDim; // 7168
  const vocab = 151936;
  const contextLength = 262144;
  const generalName = opts?.generalName ?? 'Qwen4-35B-A3B-NVFP4';
  const seedOffset = opts?.seedOffset ?? 0;

  const metadata: MetadataEntry[] = [
    { key: 'general.architecture', valueType: 'STRING', ggufTypeId: GGUFValueType.STRING, value: 'qwen4moe' },
    { key: 'general.name', valueType: 'STRING', ggufTypeId: GGUFValueType.STRING, value: generalName },
    { key: 'general.alignment', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: alignment },
    { key: 'general.file_type', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: 40 },
    {
      key: 'general.quantization_format',
      valueType: 'STRING',
      ggufTypeId: GGUFValueType.STRING,
      value: 'NVFP4 (E2M1 + UE4M3 16-elem micro-scales)',
    },
    { key: 'qwen4moe.block_count', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: nLayers },
    { key: 'qwen4moe.context_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: contextLength },
    { key: 'qwen4moe.embedding_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: hidden },
    { key: 'qwen4moe.feed_forward_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: activeFfnDim },
    { key: 'qwen4moe.expert_feed_forward_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: expertFfnDim },
    { key: 'qwen4moe.expert_count', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: nExperts },
    { key: 'qwen4moe.expert_used_count', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: nExpertsUsed },
    { key: 'qwen4moe.attention.head_count', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: headCount },
    { key: 'qwen4moe.attention.head_count_kv', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: headCountKv },
    { key: 'qwen4moe.attention.key_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: headDim },
    { key: 'qwen4moe.attention.value_length', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: headDim },
    { key: 'qwen4moe.attention.layer_norm_rms_epsilon', valueType: 'FLOAT32', ggufTypeId: GGUFValueType.FLOAT32, value: 1e-6 },
    { key: 'qwen4moe.rope.freq_base', valueType: 'FLOAT32', ggufTypeId: GGUFValueType.FLOAT32, value: 1000000.0 },
    { key: 'tokenizer.ggml.model', valueType: 'STRING', ggufTypeId: GGUFValueType.STRING, value: 'gpt2' },
  ];

  const descs: VirtualTensorDesc[] = [];
  const pushDesc = (
    name: string,
    shape: number[],
    dtype: string,
    ggmlTypeId: number,
    blockElems: number,
    blockBytes: number,
    seed: number,
  ) => {
    const elems = shape.reduce((a, b) => a * b, 1);
    const byteLength = Math.ceil(elems / blockElems) * blockBytes;
    const isPackedMoE = shape.length === 3 && shape[0] === nExperts;
    const blocksPerExpert = isPackedMoE
      ? Math.max(1, Math.ceil((shape[1] * shape[2]) / blockElems))
      : undefined;
    descs.push({
      name,
      dtype,
      ggmlTypeId,
      logicalShape: shape,
      byteLength,
      blockBytes,
      seed,
      fineTuneShift: seedOffset !== 0 ? seedOffset : undefined,
      blocksPerExpert,
    });
  };

  pushDesc('token_embd.weight', [vocab, hidden], 'Q6_K', GGMLType.Q6_K, 256, 210, 29);
  for (let l = 0; l < nLayers; l++) {
    const s = 3000 + l * 53;
    pushDesc(`blk.${l}.attn_norm.weight`, [hidden], 'F32', GGMLType.F32, 1, 4, s + 1);
    pushDesc(`blk.${l}.attn_q_norm.weight`, [headDim], 'F32', GGMLType.F32, 1, 4, s + 2);
    pushDesc(`blk.${l}.attn_k_norm.weight`, [headDim], 'F32', GGMLType.F32, 1, 4, s + 3);
    pushDesc(`blk.${l}.attn_q.weight`, [qDim, hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 4);
    pushDesc(`blk.${l}.attn_k.weight`, [kvDim, hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 5);
    pushDesc(`blk.${l}.attn_v.weight`, [kvDim, hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 6);
    pushDesc(`blk.${l}.attn_output.weight`, [hidden, qDim], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 7);
    pushDesc(`blk.${l}.ffn_norm.weight`, [hidden], 'F32', GGMLType.F32, 1, 4, s + 8);
    pushDesc(`blk.${l}.ffn_gate_inp.weight`, [nExperts, hidden], 'F32', GGMLType.F32, 1, 4, s + 9);
    pushDesc(`blk.${l}.ffn_gate_exps.weight`, [nExperts, expertFfnDim, hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 10);
    pushDesc(`blk.${l}.ffn_up_exps.weight`, [nExperts, expertFfnDim, hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 11);
    pushDesc(`blk.${l}.ffn_down_exps.weight`, [nExperts, hidden, expertFfnDim], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 12);
  }
  pushDesc('output_norm.weight', [hidden], 'F32', GGMLType.F32, 1, 4, 9501);
  pushDesc('output.weight', [vocab, hidden], 'Q6_K', GGMLType.Q6_K, 256, 210, 9502);

  return buildVirtualGGUFByteSourceFromDescs(fileName, metadata, descs, alignment);
}

export interface VirtualMoENVFP4Config {
  fileName: string;
  arch: string;
  generalName: string;
  nLayers: number;
  hidden: number;
  headDim: number;
  headCount: number;
  headCountKv: number;
  nExperts: number;
  nExpertsUsed: number;
  expertFfnDim: number;
  sharedFfnDim?: number;
  vocab: number;
  contextLength: number;
  ropeFreqBase: number;
  useQkNorm: boolean;
  useRouterBias: boolean;
  seedBase: number;
  seedOffset?: number;
}

/**
 * Generalized deterministic zero-RAM virtual disk-backed GGUF v3 NVFP4 MoE ByteSliceSource
 * supporting fine-grained routed experts (packed 3D *_exps), optional shared experts (*_shexp),
 * optional noaux router bias (exp_probs_b.bias), and optional QK-Norm.
 */
export function createVirtualMoENVFP4ByteSource(cfg: VirtualMoENVFP4Config): ByteSliceSource {
  const alignment = 32;
  const qDim = cfg.headCount * cfg.headDim;
  const kvDim = cfg.headCountKv * cfg.headDim;
  const sharedFfnDim = cfg.sharedFfnDim ?? 0;
  const activeFfnDim = cfg.nExpertsUsed * cfg.expertFfnDim + sharedFfnDim;
  const arch = cfg.arch;

  const metadata: MetadataEntry[] = [
    { key: 'general.architecture', valueType: 'STRING', ggufTypeId: GGUFValueType.STRING, value: arch },
    { key: 'general.name', valueType: 'STRING', ggufTypeId: GGUFValueType.STRING, value: cfg.generalName },
    { key: 'general.alignment', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: alignment },
    { key: 'general.file_type', valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: 40 },
    {
      key: 'general.quantization_format',
      valueType: 'STRING',
      ggufTypeId: GGUFValueType.STRING,
      value: 'NVFP4 (E2M1 + UE4M3 16-elem micro-scales)',
    },
    { key: `${arch}.block_count`, valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: cfg.nLayers },
    { key: `${arch}.context_length`, valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: cfg.contextLength },
    { key: `${arch}.embedding_length`, valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: cfg.hidden },
    { key: `${arch}.feed_forward_length`, valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: activeFfnDim },
    { key: `${arch}.expert_feed_forward_length`, valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: cfg.expertFfnDim },
    { key: `${arch}.expert_count`, valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: cfg.nExperts },
    { key: `${arch}.expert_used_count`, valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: cfg.nExpertsUsed },
    ...(sharedFfnDim > 0
      ? [
          {
            key: `${arch}.expert_shared_count`,
            valueType: 'UINT32' as const,
            ggufTypeId: GGUFValueType.UINT32,
            value: 1,
          },
          {
            key: `${arch}.expert_shared_feed_forward_length`,
            valueType: 'UINT32' as const,
            ggufTypeId: GGUFValueType.UINT32,
            value: sharedFfnDim,
          },
        ]
      : []),
    { key: `${arch}.attention.head_count`, valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: cfg.headCount },
    { key: `${arch}.attention.head_count_kv`, valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: cfg.headCountKv },
    { key: `${arch}.attention.key_length`, valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: cfg.headDim },
    { key: `${arch}.attention.value_length`, valueType: 'UINT32', ggufTypeId: GGUFValueType.UINT32, value: cfg.headDim },
    { key: `${arch}.attention.layer_norm_rms_epsilon`, valueType: 'FLOAT32', ggufTypeId: GGUFValueType.FLOAT32, value: 1e-6 },
    { key: `${arch}.rope.freq_base`, valueType: 'FLOAT32', ggufTypeId: GGUFValueType.FLOAT32, value: cfg.ropeFreqBase },
    { key: 'tokenizer.ggml.model', valueType: 'STRING', ggufTypeId: GGUFValueType.STRING, value: 'gpt2' },
  ];

  const descs: VirtualTensorDesc[] = [];
  const pushDesc = (
    name: string,
    shape: number[],
    dtype: string,
    ggmlTypeId: number,
    blockElems: number,
    blockBytes: number,
    seed: number,
  ) => {
    const elems = shape.reduce((a, b) => a * b, 1);
    const byteLength = Math.ceil(elems / blockElems) * blockBytes;
    const isPackedMoE = shape.length === 3 && shape[0] === cfg.nExperts;
    const blocksPerExpert = isPackedMoE
      ? Math.max(1, Math.ceil((shape[1] * shape[2]) / blockElems))
      : undefined;
    descs.push({
      name,
      dtype,
      ggmlTypeId,
      logicalShape: shape,
      byteLength,
      blockBytes,
      seed,
      fineTuneShift: cfg.seedOffset && cfg.seedOffset !== 0 ? cfg.seedOffset : undefined,
      blocksPerExpert,
    });
  };

  pushDesc('token_embd.weight', [cfg.vocab, cfg.hidden], 'Q6_K', GGMLType.Q6_K, 256, 210, cfg.seedBase + 11);
  for (let l = 0; l < cfg.nLayers; l++) {
    const s = cfg.seedBase + 1000 + l * 67;
    pushDesc(`blk.${l}.attn_norm.weight`, [cfg.hidden], 'F32', GGMLType.F32, 1, 4, s + 1);
    if (cfg.useQkNorm) {
      pushDesc(`blk.${l}.attn_q_norm.weight`, [cfg.headDim], 'F32', GGMLType.F32, 1, 4, s + 2);
      pushDesc(`blk.${l}.attn_k_norm.weight`, [cfg.headDim], 'F32', GGMLType.F32, 1, 4, s + 3);
    }
    pushDesc(`blk.${l}.attn_q.weight`, [qDim, cfg.hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 4);
    pushDesc(`blk.${l}.attn_k.weight`, [kvDim, cfg.hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 5);
    pushDesc(`blk.${l}.attn_v.weight`, [kvDim, cfg.hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 6);
    pushDesc(`blk.${l}.attn_output.weight`, [cfg.hidden, qDim], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 7);
    pushDesc(`blk.${l}.ffn_norm.weight`, [cfg.hidden], 'F32', GGMLType.F32, 1, 4, s + 8);
    pushDesc(`blk.${l}.ffn_gate_inp.weight`, [cfg.nExperts, cfg.hidden], 'F32', GGMLType.F32, 1, 4, s + 9);
    if (cfg.useRouterBias) {
      pushDesc(`blk.${l}.exp_probs_b.bias`, [cfg.nExperts], 'F32', GGMLType.F32, 1, 4, s + 10);
    }
    pushDesc(`blk.${l}.ffn_gate_exps.weight`, [cfg.nExperts, cfg.expertFfnDim, cfg.hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 11);
    pushDesc(`blk.${l}.ffn_up_exps.weight`, [cfg.nExperts, cfg.expertFfnDim, cfg.hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 12);
    pushDesc(`blk.${l}.ffn_down_exps.weight`, [cfg.nExperts, cfg.hidden, cfg.expertFfnDim], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 13);
    if (sharedFfnDim > 0) {
      pushDesc(`blk.${l}.ffn_gate_shexp.weight`, [sharedFfnDim, cfg.hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 14);
      pushDesc(`blk.${l}.ffn_up_shexp.weight`, [sharedFfnDim, cfg.hidden], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 15);
      pushDesc(`blk.${l}.ffn_down_shexp.weight`, [cfg.hidden, sharedFfnDim], 'NVFP4', GGMLType.NVFP4, 64, 36, s + 16);
    }
  }
  pushDesc('output_norm.weight', [cfg.hidden], 'F32', GGMLType.F32, 1, 4, cfg.seedBase + 9501);
  pushDesc('output.weight', [cfg.vocab, cfg.hidden], 'Q6_K', GGMLType.Q6_K, 256, 210, cfg.seedBase + 9502);

  return buildVirtualGGUFByteSourceFromDescs(cfg.fileName, metadata, descs, alignment);
}

async function populateFastInklingPreviews(source: ByteSliceSource, parsed: UnifiedModel): Promise<UnifiedModel> {
  await Promise.all(
    parsed.tensors.map(async (t) => {
      const blockBytes = t.dtype === 'NVFP4' ? 36 : t.dtype === 'Q4_K' ? 144 : t.dtype === 'Q6_K' ? 210 : 4;
      const blockElems = t.dtype === 'NVFP4' ? 64 : t.dtype === 'Q4_K' || t.dtype === 'Q6_K' ? 256 : 1;
      const previewLen = Math.min(t.byteLength, blockBytes === 4 ? 1024 : blockBytes * 4);
      if (previewLen > 0) {
        const bytes = await source.readSlice(t.byteOffset, t.byteOffset + previewLen);
        t.previewBytes = bytes;
        const sampleElems = Math.min(t.elementCount, Math.floor(bytes.byteLength / blockBytes) * blockElems);
        if (sampleElems > 0) {
          const decoded = decodeTensorBytesToFloat32(bytes, t.dtype, sampleElems, sampleElems);
          let sumSq = 0;
          let count = 0;
          for (let i = 0; i < decoded.length; i++) {
            const v = decoded[i];
            if (Number.isFinite(v)) {
              sumSq += v * v;
              count++;
            }
          }
          t.previewRms = count > 0 ? Math.sqrt(sumSq / count) : undefined;
        }
      }
    }),
  );
  return parsed;
}

export async function loadDemoModel(
  id: DemoModelId,
  options?: {
    signal?: AbortSignal;
    onProgress?: (message: string, percent?: number | null) => void;
    forceRetry?: boolean;
  },
): Promise<UnifiedModel> {
  const fixture = DEMO_FIXTURES.find((f) => f.id === id);
  if (fixture?.hfRepoId) {
    const { loadHuggingFaceLiveModel } = await loadHfLiveLoader();
    return loadHuggingFaceLiveModel(fixture.hfRepoId, options);
  }
  if (id === 'microllama_gguf') {
    return parseGGUF(buildMicroLlamaGGUFBytes('base'), 'MicroLlama-4L.gguf');
  }
  if (id === 'inkling_26b_nvfp4') {
    const source = createVirtualInkling26BNVFP4ByteSource('Inkling-2-Mini-26B-NVFP4.gguf');
    const parsed = await parseGGUFStreaming(source, source.name);
    return populateFastInklingPreviews(source, parsed);
  }
  if (id === 'qwen4_35b_a3b_nvfp4') {
    const source = createVirtualQwen4MoENVFP4ByteSource('Qwen4-35B-A3B-NVFP4.gguf');
    const parsed = await parseGGUFStreaming(source, source.name);
    return populateFastInklingPreviews(source, parsed);
  }
  if (id === 'qwen4_35b_a3b_coder_nvfp4') {
    const source = createVirtualQwen4MoENVFP4ByteSource('Qwen4-35B-A3B-Coder-NVFP4.gguf', {
      generalName: 'Qwen4-35B-A3B-Coder-NVFP4',
      seedOffset: 77713,
    });
    const parsed = await parseGGUFStreaming(source, source.name);
    return populateFastInklingPreviews(source, parsed);
  }
  if (id === 'bigllm_26b_stream') {
    const source = createVirtualInkling26BByteSource('Inkling-2-Mini-26B-Q4_K_M.gguf');
    const parsed = await parseGGUFStreaming(source, source.name);
    return populateFastInklingPreviews(source, parsed);
  }
  if (id === 'bigllm_2b_stream') {
    const source = createVirtualBigLLMByteSource('Inkling-2-Mini-2B-Q4_K_M.gguf');
    const parsed = await parseGGUFStreaming(source, source.name);
    return populateFastInklingPreviews(source, parsed);
  }
  if (id === 'visionpatch_safetensors') {
    return parseSafetensors(buildVisionPatchSafetensorsBytes(), 'VisionPatch-Tiny.safetensors');
  }
  if (id === 'nanoclassifier_onnx') {
    return parseONNX(buildNanoClassifierONNXBytes(), 'NanoClassifier-MLP.onnx');
  }
  if (id === 'grad_dump_npy') {
    return parseNpy(buildStandaloneGradNpyBytes(), 'attn_q_grad_step42.npy');
  }
  // Pre-recorded standalone .wmap snapshot
  const base = parseGGUF(buildMicroLlamaGGUFBytes('base'), 'MicroLlama-4L.gguf');
  const { recordWmap, parseWmap } = await loadWmapCodec();
  const { bytes } = await recordWmap(
    base,
    (name) => {
      const t = base.tensors.find((x) => x.name === name)!;
      return resolveBaseTensorFloats(t);
    },
    { resolution: 64 },
  );
  return parseWmap(bytes, 'MicroLlama-4L.wmap');
}

export function loadDemoVariantB(): UnifiedModel {
  return parseGGUF(buildMicroLlamaGGUFBytes('instruct'), 'MicroLlama-4L-Instruct.gguf');
}

export function loadDemoGradientModel(): UnifiedModel {
  return parseSafetensors(buildMicroLlamaGradientsSafetensorsBytes(), 'MicroLlama-4L.grad.safetensors');
}
