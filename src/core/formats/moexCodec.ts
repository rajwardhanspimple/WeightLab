import {
  getExpertSliceByteRange,
  inspectCrossArchDonorModel,
  MoEArchitectureInfo,
  MoEExpertStatus,
  readExpertProjectionBytes,
  resolveMoEProjectionTensor,
} from '../../engines/moe/moeEngine';
import {
  layoutDigest as computeLayoutDigestHex,
  computeLogicalFingerprint,
  LogicalTensorFingerprint,
} from '../storage/layoutFingerprint';
import { getDtypeSpecForName } from './quantCodecs';
import { MAX_COLUMN_SLAB_BYTES, readTensorByteRange, readTensorColumnBands } from '../storage/tensorIO';
import {
  ByteMapSegment,
  ByteSliceSource,
  CompositeByteSegment,
  computeElementCount,
  ggufNeToLogicalShape,
  inferTensorLayerAndRole,
  logicalShapeToGgufNe,
  MetadataEntry,
  TensorRecord,
  UnifiedModel,
} from '../types';
import { sha256Bytes, sha256Hex } from '../weightMath';

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder('utf-8');

/** Magic header bytes: "MOEX" + version 1.0 + reserved (8 bytes) */
export const MOEX_MAGIC = new Uint8Array([0x4d, 0x4f, 0x45, 0x58, 0x01, 0x00, 0x00, 0x00]);
export const MOEX_HEADER_BYTES = 64;
export const MOEX_ALIGNMENT = 64;
export const MOEX_FILE_EXTENSION = '.moex';

export const MOEX_FLAG_BIT_EXACT_RAW = 1 << 0;
export const MOEX_FLAG_INCLUDES_ROUTER = 1 << 1;
export const MOEX_FLAG_INCLUDES_SIDECARS = 1 << 2;
export const MOEX_FLAG_ALIGNED_64B = 1 << 3;

/**
 * Complete 8-family universal Mixture-of-Experts taxonomy covering every major
 * routing & structural paradigm in the literature.
 */
export type MoEFamilyId =
  | 'dense_classical'
  | 'topk_token_choice'
  | 'expert_choice'
  | 'soft_differentiable'
  | 'fine_grained_shared'
  | 'mixture_of_depths'
  | 'hierarchical_multilevel'
  | 'multimodal_structured';

export type MoEXRoutingMechanism =
  | 'softmax_all'
  | 'topk_softmax'
  | 'topk_sigmoid'
  | 'expert_choice_topk'
  | 'soft_slot_ot'
  | 'dirichlet_gumbel'
  | 'fine_grained_shared'
  | 'mod_token_skip'
  | 'hierarchical_task_token'
  | 'modality_aware';

export const MOEX_EXPX_SCHEMA_ID = 'https://weightlab.dev/schemas/expx-to-moex-v1.schema.json';
export const MOEX_EXPX_SCHEMA_PROFILE = 'expx-1.0-to-moex-v1';

export type MoESourceLayoutStandard =
  | 'gguf_packed_3d'
  | 'gguf_fused_gate_up_3d'
  | 'safetensors_unstacked_mixtral'
  | 'safetensors_unstacked_deepseek'
  | 'safetensors_unstacked_qwen'
  | 'safetensors_fused_3d'
  | 'dense_virtual_cluster';

export interface CanonicalMoELayoutStandard {
  id: MoESourceLayoutStandard;
  ecosystem: 'GGUF v3 (llama.cpp)' | 'SafeTensors (Hugging Face)' | 'Dense Virtual Partition';
  architectures: string[];
  gateTensorPattern: string;
  routerBiasPattern: string;
  routedExpertPattern: string;
  sharedExpertPattern: string;
  indexingRule: string;
  losslessSlicingNote: string;
}

export const CANONICAL_MOE_LAYOUT_STANDARDS: CanonicalMoELayoutStandard[] = [
  {
    id: 'gguf_packed_3d',
    ecosystem: 'GGUF v3 (llama.cpp)',
    architectures: ['Qwen3/4-MoE', 'Mixtral (GGUF)', 'DeepSeek-V2/V3 (GGUF)', 'OLMoE'],
    gateTensorPattern: 'blk.{N}.ffn_gate_inp.weight  [ne: n_embd, n_expert] (F32/F16)',
    routerBiasPattern: 'blk.{N}.exp_probs_b.bias  [ne: n_expert] (F32, noaux_tc)',
    routedExpertPattern: 'blk.{N}.ffn_{gate,up,down}_exps.weight  [ne: d_in, d_out, n_expert]',
    sharedExpertPattern: 'blk.{N}.ffn_{gate,up,down}_shexp.weight + ffn_gate_inp_shexp.weight',
    indexingRule: 'Outermost axis ne[2] = expert index E; each 2D plane E is a contiguous byte slice at base + E * planeBytes.',
    losslessSlicingNote: 'Zero cross-expert quant block bleed when (ne[0]*ne[1]) % blockElements === 0 (NVFP4=64, MXFP4=32, Q4_K=256).',
  },
  {
    id: 'gguf_fused_gate_up_3d',
    ecosystem: 'GGUF v3 (llama.cpp)',
    architectures: ['Llama-4 MoE', 'Gemma MoE', 'Fused Qwen/Phi MoE'],
    gateTensorPattern: 'blk.{N}.ffn_gate_inp.weight  [ne: n_embd, n_expert]',
    routerBiasPattern: 'blk.{N}.exp_probs_b.bias (optional)',
    routedExpertPattern: 'blk.{N}.ffn_gate_up_exps.weight [ne: n_embd, 2*n_ff, n_expert] + ffn_down_exps.weight',
    sharedExpertPattern: 'blk.{N}.ffn_{gate,up,down}_shexp.weight',
    indexingRule: 'Gate (w1) and Up (w3) are fused along ne[1] per expert plane E along ne[2].',
    losslessSlicingNote: 'Preserved verbatim under role ffn_gate_up_fused without splitting interleaved quantized super-blocks.',
  },
  {
    id: 'safetensors_unstacked_mixtral',
    ecosystem: 'SafeTensors (Hugging Face)',
    architectures: ['Mixtral 8x7B', 'Mixtral 8x22B', 'Mistral MoE'],
    gateTensorPattern: 'model.layers.{i}.block_sparse_moe.gate.weight  [n_expert, hidden]',
    routerBiasPattern: 'None (auxiliary load-balancing loss during training)',
    routedExpertPattern: 'model.layers.{i}.block_sparse_moe.experts.{j}.{w1,w3,w2}.weight',
    sharedExpertPattern: 'None (all experts routed top-2)',
    indexingRule: 'Flat JSON header maps each expert {j} to explicit data_offsets: [begin, end] (w1=gate, w3=up, w2=down).',
    losslessSlicingNote: 'Zero-copy mmap / File.slice() extracts exact BF16/FP8/F16 expert blobs directly via data_offsets.',
  },
  {
    id: 'safetensors_unstacked_deepseek',
    ecosystem: 'SafeTensors (Hugging Face)',
    architectures: ['DeepSeekMoE 16B', 'DeepSeek-V2', 'DeepSeek-V3 / R1'],
    gateTensorPattern: 'model.layers.{i}.mlp.gate.weight  [n_routed_experts, hidden]',
    routerBiasPattern: 'model.layers.{i}.mlp.gate.e_score_correction_bias  [n_routed_experts]',
    routedExpertPattern: 'model.layers.{i}.mlp.experts.{j}.{gate_proj,up_proj,down_proj}.weight (+ *.weight_scale_inv)',
    sharedExpertPattern: 'model.layers.{i}.mlp.shared_experts.{gate_proj,up_proj,down_proj}.weight',
    indexingRule: 'Fine-grained experts (64–256) indexed by {j} with paired FP8 weight_scale_inv tiles and always-active shared_experts.',
    losslessSlicingNote: 'Captures routed expert, exact router row, e_score_correction_bias scalar, FP8 scale sidecar, and shared_experts.',
  },
  {
    id: 'safetensors_unstacked_qwen',
    ecosystem: 'SafeTensors (Hugging Face)',
    architectures: ['Qwen1.5-MoE', 'Qwen2-MoE', 'Qwen3-MoE', 'Qwen4-35B-A3B'],
    gateTensorPattern: 'model.layers.{i}.mlp.gate.weight  [n_expert, hidden]',
    routerBiasPattern: 'Optional model.layers.{i}.mlp.gate.e_score_correction_bias',
    routedExpertPattern: 'model.layers.{i}.mlp.experts.{j}.{gate_proj,up_proj,down_proj}.weight',
    sharedExpertPattern: 'model.layers.{i}.mlp.shared_expert.* + model.layers.{i}.mlp.shared_expert_gate.weight',
    indexingRule: 'Row-major [out, in] per expert {j}; Qwen2-MoE adds a sigmoid shared_expert_gate scalar projection.',
    losslessSlicingNote: 'Maps 1-to-1 to canonical roles ffn_gate/ffn_up/ffn_down + shared_* sidecars inside .moex.',
  },
  {
    id: 'safetensors_fused_3d',
    ecosystem: 'SafeTensors (Hugging Face)',
    architectures: ['Llama-4 Scout/Maverick', 'Batched Fused MoE SafeTensors'],
    gateTensorPattern: 'model.layers.{i}.feed_forward.router.weight  [n_expert, hidden]',
    routerBiasPattern: 'Optional router bias',
    routedExpertPattern: 'model.layers.{i}.feed_forward.experts.{gate_up_proj,down_proj}  [n_expert, ...]',
    sharedExpertPattern: 'model.layers.{i}.feed_forward.shared_expert.*',
    indexingRule: 'Leading row-major axis shape[0] = n_expert; expert E is contiguous at data_offsets[0] + E * expertPlaneBytes.',
    losslessSlicingNote: 'Exact reverse axis order of GGUF ne[2]; sliced verbatim with zero transpose or re-quantization.',
  },
];

export const MOEX_EXPX_JSON_SCHEMA = {
  $schema: 'https://json-schema.org/draft/2020-12/schema',
  $id: MOEX_EXPX_SCHEMA_ID,
  title: 'EXPX Expert Exchange Manifest Schema for MOEX v1 (.moex)',
  description:
    'Canonical JSON Schema (Draft 2020-12) drafted for .expx (Expert Exchange) and bound exclusively to the final standalone .moex (MOEX v1) binary container format.',
  type: 'object',
  additionalProperties: false,
  required: [
    'format',
    'specVersion',
    'expxSchemaProfile',
    'fileExtension',
    'losslessGuarantee',
    'alignmentBytes',
    'createdAt',
    'sourceModel',
    'moeFamily',
    'familyConfig',
    'experts',
    'integrity',
  ],
  properties: {
    format: { type: 'string', const: 'MOEX' },
    specVersion: { type: 'string', const: '1.0' },
    expxSchemaProfile: { type: 'string', const: MOEX_EXPX_SCHEMA_PROFILE },
    fileExtension: { type: 'string', const: '.moex' },
    losslessGuarantee: { type: 'string', const: 'bit_exact_raw_bytes' },
    alignmentBytes: { type: 'integer', const: 64 },
    createdAt: { type: 'string', format: 'date-time' },
    sourceModel: {
      type: 'object',
      required: [
        'fileName',
        'format',
        'arch',
        'totalParams',
        'layerCount',
        'hiddenDim',
        'ffnDim',
        'sourceLayoutStandard',
        'gateTensorPattern',
        'expertTensorPattern',
      ],
    },
    moeFamily: {
      type: 'string',
      enum: [
        'dense_classical',
        'topk_token_choice',
        'expert_choice',
        'soft_differentiable',
        'fine_grained_shared',
        'mixture_of_depths',
        'hierarchical_multilevel',
        'multimodal_structured',
      ],
    },
    familyConfig: {
      type: 'object',
      required: ['routingMechanism', 'topK', 'totalExpertsPerLayer'],
    },
    experts: {
      type: 'array',
      minItems: 1,
      items: {
        type: 'object',
        required: [
          'layerIndex',
          'expertIndex',
          'label',
          'isSharedExpert',
          'isDenseVirtualCluster',
          'modifiedFromBase',
          'sourceDtype',
          'tensors',
        ],
      },
    },
    integrity: {
      type: 'object',
      required: [
        'algorithm',
        'expertCount',
        'tensorSliceCount',
        'totalRawTensorBytes',
        'alignedPayloadBytes',
        'payloadSha256',
        'zeroBitLossVerified',
      ],
    },
  },
} as const;

export type MoEXTensorRole =
  | 'ffn_gate'
  | 'ffn_up'
  | 'ffn_down'
  | 'ffn_gate_up_fused'
  | 'router_row'
  | 'router_bias'
  | 'shared_gate'
  | 'shared_up'
  | 'shared_down'
  | 'shared_router_gate'
  | 'lora_a'
  | 'lora_b'
  | 'mod_router_row'
  | 'modality_proj'
  | 'bias'
  | 'scale';

export interface MoEResearchCitation {
  title: string;
  authors: string;
  venue: string;
  reference: string;
}

export interface MoEFamilySpec {
  id: MoEFamilyId;
  name: string;
  shortLabel: string;
  definingCombination: string;
  representativeExamples: string[];
  defaultRouting: MoEXRoutingMechanism;
  extractedTensorRoles: MoEXTensorRole[];
  losslessNotes: string;
  citations: MoEResearchCitation[];
}

export const MOE_FAMILY_TAXONOMY: MoEFamilySpec[] = [
  {
    id: 'dense_classical',
    name: 'Dense Classical MoE',
    shortLabel: 'Dense MoE',
    definingCombination: 'Softmax gating over all experts with no hard sparsity; every expert contributes proportionally per input.',
    representativeExamples: ['Jacobs et al. Adaptive Local Experts (1991)', 'Shazeer et al. Sparsely-Gated Precursor (2017)'],
    defaultRouting: 'softmax_all',
    extractedTensorRoles: ['ffn_gate', 'ffn_up', 'ffn_down', 'router_row'],
    losslessNotes: 'Preserves full-ensemble softmax gate row alongside raw untouched expert projection blocks.',
    citations: [
      {
        title: 'Adaptive Mixtures of Local Experts',
        authors: 'Jacobs, Jordan, Nowlan & Hinton',
        venue: 'Neural Computation 1991',
        reference: 'Neural Comp. 3(1):79-87',
      },
      {
        title: 'Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer',
        authors: 'Shazeer et al.',
        venue: 'ICLR 2017',
        reference: 'arXiv:1701.06538',
      },
    ],
  },
  {
    id: 'topk_token_choice',
    name: 'Top-k Sparse MoE (Token-Choice)',
    shortLabel: 'Top-k Token',
    definingCombination: 'Softmax or sigmoid gating where each token selects top-k experts; uses capacity factor and auxiliary load-balancing loss.',
    representativeExamples: ['GShard (Top-2, 600B)', 'Switch Transformer (Top-1, 1.6T)', 'GLaM', 'Mixtral', 'Qwen4-35B-A3B'],
    defaultRouting: 'topk_softmax',
    extractedTensorRoles: ['ffn_gate', 'ffn_up', 'ffn_down', 'router_row'],
    losslessNotes: 'Slices raw packed 3D GGUF ffn_*_exps blocks or SafeTensors per-expert matrices bit-for-bit plus the exact F32/F16 router gate row.',
    citations: [
      {
        title: 'GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding',
        authors: 'Lepikhin et al.',
        venue: 'ICLR 2021',
        reference: 'arXiv:2006.16668',
      },
      {
        title: 'Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity',
        authors: 'Fedus, Zoph & Shazeer',
        venue: 'JMLR 2022',
        reference: 'arXiv:2101.03961',
      },
      {
        title: 'Mixtral of Experts',
        authors: 'Jiang et al. (Mistral AI)',
        venue: 'arXiv 2024',
        reference: 'arXiv:2401.04088',
      },
    ],
  },
  {
    id: 'expert_choice',
    name: 'Expert-Choice MoE',
    shortLabel: 'Expert-Choice',
    definingCombination: 'Experts select their top-k tokens rather than tokens choosing experts; guarantees perfect load balance with zero auxiliary loss.',
    representativeExamples: ['Google Expert Choice Routing (NeurIPS 2022)'],
    defaultRouting: 'expert_choice_topk',
    extractedTensorRoles: ['ffn_gate', 'ffn_up', 'ffn_down', 'router_row'],
    losslessNotes: 'Preserves expert-indexed capacity metadata and exact router column/row affinity vector without dequantizing expert weights.',
    citations: [
      {
        title: 'Mixture-of-Experts with Expert Choice Routing',
        authors: 'Zhou et al. (Google Research)',
        venue: 'NeurIPS 2022',
        reference: 'arXiv:2202.09368',
      },
    ],
  },
  {
    id: 'soft_differentiable',
    name: 'Soft / Differentiable Routing MoE',
    shortLabel: 'Soft / OT MoE',
    definingCombination: 'Relaxed top-k, slot-weighted combinations, Sinkhorn optimal-transport assignment, or Dirichlet-Bernoulli disentangled routing instead of hard argmax.',
    representativeExamples: ['Soft MoE (Puigcerver et al.)', 'DOT-MoE (ICML 2026)', 'DirMoE / Dirichlet-Routed MoE (ICLR 2026)'],
    defaultRouting: 'soft_slot_ot',
    extractedTensorRoles: ['ffn_gate', 'ffn_up', 'ffn_down', 'router_row', 'scale'],
    losslessNotes: 'Records slot count, Sinkhorn optimal-transport iterations, and Dirichlet concentration parameters alongside exact binary expert tensors.',
    citations: [
      {
        title: 'From Sparse to Soft Mixtures of Experts',
        authors: 'Puigcerver, Riquelme, Mustafa & Houlsby (Google DeepMind)',
        venue: 'ICLR 2024',
        reference: 'arXiv:2308.00951',
      },
      {
        title: 'DOT-MoE: Differentiable Optimal Transport for MoEfication',
        authors: 'DOT-MoE Authors',
        venue: 'ICML 2026',
        reference: 'ICML 2026 Optimal Transport MoEfication',
      },
      {
        title: 'DirMoE: Dirichlet-routed Mixture of Experts',
        authors: 'DirMoE Authors',
        venue: 'ICLR 2026',
        reference: 'ICLR 2026 Dirichlet-Gumbel Routing',
      },
    ],
  },
  {
    id: 'fine_grained_shared',
    name: 'Fine-Grained / Shared-Expert MoE',
    shortLabel: 'Fine + Shared',
    definingCombination: 'Partitions FFN capacity into many smaller fine-grained routed experts paired with isolated always-active shared experts for common knowledge.',
    representativeExamples: ['DeepSeekMoE', 'DeepSeek-V2', 'DeepSeek-V3'],
    defaultRouting: 'fine_grained_shared',
    extractedTensorRoles: ['ffn_gate', 'ffn_up', 'ffn_down', 'router_row', 'shared_gate', 'shared_up', 'shared_down'],
    losslessNotes: 'Explicitly separates routed vs. shared expert provenance and preserves fine-grained segmentation ratios bit-for-bit.',
    citations: [
      {
        title: 'DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models',
        authors: 'Dai et al. (DeepSeek-AI)',
        venue: 'ACL 2024',
        reference: 'arXiv:2401.06066',
      },
    ],
  },
  {
    id: 'mixture_of_depths',
    name: 'Mixture-of-Depths (MoD)',
    shortLabel: 'MoD (Depth)',
    definingCombination: 'Token-level router decides which tokens bypass an entire transformer block via residual skip versus executing attention/FFN; composable with MoE.',
    representativeExamples: ['Mixture-of-Depths (Google DeepMind)', 'p-MoD', 'CNN MoD', 'RankMoD'],
    defaultRouting: 'mod_token_skip',
    extractedTensorRoles: ['ffn_gate', 'ffn_up', 'ffn_down', 'mod_router_row', 'router_row'],
    losslessNotes: 'Captures depth-capacity skip ratio and MoD scalar router projection vector alongside optional nested MoE expert binaries.',
    citations: [
      {
        title: 'Mixture-of-Depths: Dynamically Allocating Compute in Transformer-Based Language Models',
        authors: 'Raposo et al. (Google DeepMind)',
        venue: 'arXiv 2024',
        reference: 'arXiv:2404.02258',
      },
    ],
  },
  {
    id: 'hierarchical_multilevel',
    name: 'Hierarchical / Multi-Level MoE',
    shortLabel: 'Hierarchical',
    definingCombination: 'Routes at multiple granularities—combining task-level, layer-wise, and token-level routing or low-rank LoRA sub-experts.',
    representativeExamples: ['HMoRA (ICLR 2025)', 'LayerMoE (ACL 2025)', 'Hybrid LoRA-Expert Routing'],
    defaultRouting: 'hierarchical_task_token',
    extractedTensorRoles: ['ffn_gate', 'ffn_up', 'ffn_down', 'lora_a', 'lora_b', 'router_row'],
    losslessNotes: 'Encodes hierarchy tier, parent cluster ID, and LoRA rank/alpha metadata alongside exact binary weights or low-rank A/B adapters.',
    citations: [
      {
        title: 'HMoRA: Making LLMs More Effective with Hierarchical Mixture of LoRA Experts',
        authors: 'HMoRA Authors',
        venue: 'ICLR 2025',
        reference: 'OpenReview / ICLR 2025',
      },
      {
        title: 'Less, but Better: Efficient Multilingual Expansion for LLMs via Layer-wise Mixture-of-Experts (LayerMoE)',
        authors: 'LayerMoE Authors',
        venue: 'ACL 2025',
        reference: 'ACL 2025 Anthology',
      },
    ],
  },
  {
    id: 'multimodal_structured',
    name: 'Multimodal / Structured MoE',
    shortLabel: 'Multimodal',
    definingCombination: 'Uses MoE as an efficient multimodal engine (mixture-of-width or mixture-of-depth), cross-modal representation learner, or modality adapter.',
    representativeExamples: ['LIMoE (NeurIPS 2022)', 'MoE-LLaVA', 'CuMo', 'Uni-MoE'],
    defaultRouting: 'modality_aware',
    extractedTensorRoles: ['ffn_gate', 'ffn_up', 'ffn_down', 'modality_proj', 'router_row'],
    losslessNotes: 'Tags modality affinity (vision, text, audio, cross-modal) and structured width/depth routing mode without altering quantized tensor bytes.',
    citations: [
      {
        title: 'Multimodal Contrastive Learning with LIMoE: the Language-Image Mixture of Experts',
        authors: 'Mustafa et al. (Google Research)',
        venue: 'NeurIPS 2022',
        reference: 'arXiv:2206.02770',
      },
      {
        title: 'MoE-LLaVA: Mixture of Experts for Large Vision-Language Models',
        authors: 'Lin et al.',
        venue: 'arXiv 2024',
        reference: 'arXiv:2401.15947',
      },
      {
        title: 'Tackling Multimodal Learning Challenges with Mixture-of-Expert: A Survey',
        authors: 'Multimodal MoE Survey Authors',
        venue: 'arXiv Survey',
        reference: 'Taxonomy: Engine / Representation / Adapter',
      },
    ],
  },
];

export function getMoEFamilySpec(id: MoEFamilyId): MoEFamilySpec {
  return MOE_FAMILY_TAXONOMY.find((f) => f.id === id) ?? MOE_FAMILY_TAXONOMY[1];
}

export interface MoEXFamilyRoutingConfig {
  routingMechanism: MoEXRoutingMechanism;
  topK: number;
  totalExpertsPerLayer: number;
  capacityFactor?: number;
  auxLoadBalanceLoss?: string;
  routerActivation?: 'softmax' | 'sigmoid' | 'sinkhorn' | 'dirichlet';
  renormalizeTopK?: boolean;
  // Fine-grained / shared
  sharedExpertCount?: number;
  fineGrainedSegmentation?: number;
  // Soft / differentiable
  slotsPerExpert?: number;
  sinkhornIterations?: number;
  dirichletAlpha?: number;
  // Mixture-of-Depths
  depthCapacityRatio?: number;
  modCombinedWithMoE?: boolean;
  // Hierarchical / multi-level
  hierarchyLevel?: 'task' | 'layer' | 'token' | 'lora_subexpert';
  parentClusterId?: number;
  loraRank?: number;
  loraAlpha?: number;
  // Multimodal / structured
  modalityTag?: 'text' | 'vision' | 'audio' | 'cross_modal';
  modalityRole?: 'efficient_engine' | 'representation_learner' | 'multimodal_adapter';
}

export interface MoEXTensorEntry {
  id: string;
  role: MoEXTensorRole;
  sourceTensorName: string;
  dtype: string;
  ggmlTypeId?: number;
  logicalShape: number[];
  ggufNe: number[];
  blockElements: number;
  bytesPerBlock: number;
  sourceByteOffset: number;
  payloadOffset: number; // 64-byte aligned offset inside .moex binary payload
  byteLength: number;
  sha256: string;
  encoding: 'raw_quantized_exact';
  /** Layout digest (hex SHA-256 over the logical fingerprint + byteLength only; recomputable without payload). */
  fingerprint?: string;
  /** Logical layout fingerprint stored for payload-free validator recomputation of `fingerprint`. */
  layoutFingerprint?: LogicalTensorFingerprint;
}

export interface MoEXExtractedExpertRecord {
  layerIndex: number;
  expertIndex: number;
  label: string;
  isSharedExpert: boolean;
  isDenseVirtualCluster: boolean;
  modifiedFromBase: boolean;
  statusNote?: string;
  routerSaliency?: number;
  sourceDtype: string;
  tensors: MoEXTensorEntry[];
}

export interface NativeMoEXMetadata {
  version: 2 | 3 | 4 | 5 | 6 | 7;
  schema: string;
  profile: string;
  manifestSha256: string;
  readOnly: true;
  rawManifest?: Record<string, unknown>;
}

export interface MoEXManifest {
  format: 'MOEX';
  specVersion: '1.0' | '2.0' | '3.0' | '4.0' | '5.0' | '6.0' | '7.0';
  expxSchemaProfile: typeof MOEX_EXPX_SCHEMA_PROFILE;
  fileExtension: '.moex';
  losslessGuarantee: 'bit_exact_raw_bytes';
  alignmentBytes: number;
  createdAt: string;
  sourceModel: {
    fileName: string;
    format: string;
    arch: string;
    totalParams: number;
    layerCount: number;
    hiddenDim: number;
    ffnDim: number;
    sourceLayoutStandard: MoESourceLayoutStandard;
    gateTensorPattern: string;
    expertTensorPattern: string;
  };
  moeFamily: MoEFamilyId;
  familyConfig: MoEXFamilyRoutingConfig;
  experts: MoEXExtractedExpertRecord[];
  integrity: {
    algorithm: 'SHA-256';
    expertCount: number;
    tensorSliceCount: number;
    totalRawTensorBytes: number;
    alignedPayloadBytes: number;
    payloadSha256: string;
    zeroBitLossVerified: boolean;
  };
  researchCitations: MoEResearchCitation[];
}

export interface MoEXSchemaValidationResult {
  valid: boolean;
  schemaId: string;
  profile: string;
  checkedFields: number;
  errors: string[];
}

export interface MoEXExtractionOptions {
  layerIndex: number;
  expertIndices: number[];
  moeFamily?: MoEFamilyId;
  familyConfigOverrides?: Partial<MoEXFamilyRoutingConfig>;
  includeRouterRow?: boolean;
  includeSharedSidecar?: boolean;
  isDenseClusterFallback?: boolean;
}

export interface MoEXExtractionResult {
  bytes: Uint8Array;
  fileName: string;
  manifest: MoEXManifest;
  rawByteLength: number;
}

export interface MoEXVerificationCheck {
  id: string;
  label: string;
  passed: boolean;
  detail: string;
}

export interface MoEXVerificationReport {
  valid: boolean;
  bitExactVerified: boolean;
  schemaValid: boolean;
  schemaErrors: string[];
  expxSchemaProfile: string;
  corruptedTensors: string[];
  checkedTensors: number;
  totalVerifiedBytes: number;
  payloadSha256Match: boolean;
  alignmentValid: boolean;
  checks: MoEXVerificationCheck[];
}

export interface ParsedMoEXArchive {
  fileName: string;
  fileSize: number;
  flags: number;
  manifest: MoEXManifest;
  payloadOffsetInFile: number;
  payloadBytes: Uint8Array;
  verification: MoEXVerificationReport;
  nativeFormat?: NativeMoEXMetadata;
  getTensorBytes: (tensorEntry: MoEXTensorEntry) => Uint8Array;
}

export type MoEXTransferPreflightCheckId =
  | 'native_read_only_guard'
  | 'archive_integrity'
  | 'target_layer_witness'
  | 'source_identity'
  | 'tensor_axes_and_fingerprints'
  | 'topology_witness'
  | 'router_policy_witness';

export interface MoEXTransferPreflightCheck {
  id: MoEXTransferPreflightCheckId;
  label: string;
  passed: boolean;
  detail: string;
}

export interface MoEXTransferPreflightReport {
  verified: boolean;
  checks: MoEXTransferPreflightCheck[];
  missingEvidence: string[];
}

export interface MoEXInjectionCompatibility {
  mode:
    | 'lossless_direct_splice'
    | 'layout_match_unverified'
    | 'cross_arch_subspace_required'
    | 'read_only_native'
    | 'incompatible';
  bitExactPossible: boolean;
  reason: string;
  matchedTensorCount: number;
  sourceHiddenDim: number;
  targetHiddenDim: number;
  sourceDtype: string;
  targetDtype: string;
  preflight: MoEXTransferPreflightReport;
}

export function alignUp64(n: number): number {
  const rem = n % MOEX_ALIGNMENT;
  return rem === 0 ? n : n + (MOEX_ALIGNMENT - rem);
}

const VALID_MOE_FAMILIES = new Set<string>(MOE_FAMILY_TAXONOMY.map((f) => f.id));
const VALID_LAYOUT_STANDARDS = new Set<string>([
  'gguf_packed_3d',
  'gguf_fused_gate_up_3d',
  'safetensors_unstacked_mixtral',
  'safetensors_unstacked_deepseek',
  'safetensors_unstacked_qwen',
  'safetensors_fused_3d',
  'dense_virtual_cluster',
]);
const SHA256_HEX_RE = /^[0-9a-f]{64}$/;
const isSha = (v: unknown): v is string => typeof v === 'string' && SHA256_HEX_RE.test(v);
const moexErr = (msg: string): never => {
  throw new Error(`Invalid .moex file: ${msg}`);
};

/**
 * Detects the canonical GGUF or SafeTensors MoE tensor layout & indexing convention
 * of a loaded model for lossless extraction provenance.
 */
const bytesToHex = (u: Uint8Array) => Array.from(u, (b) => b.toString(16).padStart(2, '0')).join('');

export function detectSourceTensorLayoutStandard(
  model: UnifiedModel,
  moeArch?: MoEArchitectureInfo | null,
): {
  standard: MoESourceLayoutStandard;
  gateTensorPattern: string;
  expertTensorPattern: string;
} {
  const names = model.tensors.map((t) => t.name.toLowerCase());
  const isGguf = model.format === 'gguf';
  const has = (sub: string) => names.some((n) => n.includes(sub));
  const mk = (standard: MoESourceLayoutStandard, gateTensorPattern: string, expertTensorPattern: string) => ({
    standard,
    gateTensorPattern,
    expertTensorPattern,
  });

  if (isGguf && has('ffn_gate_up_exps')) {
    return mk('gguf_fused_gate_up_3d', 'blk.{N}.ffn_gate_inp.weight', 'blk.{N}.ffn_gate_up_exps.weight + blk.{N}.ffn_down_exps.weight');
  }
  if (isGguf && (moeArch?.layers.length || has('ffn_gate_exps'))) {
    return mk('gguf_packed_3d', 'blk.{N}.ffn_gate_inp.weight', 'blk.{N}.ffn_{gate,up,down}_exps.weight');
  }
  if (has('block_sparse_moe.experts.')) {
    return mk('safetensors_unstacked_mixtral', 'model.layers.{i}.block_sparse_moe.gate.weight', 'model.layers.{i}.block_sparse_moe.experts.{j}.{w1,w3,w2}.weight');
  }
  if (has('shared_experts.') || has('e_score_correction_bias')) {
    return mk('safetensors_unstacked_deepseek', 'model.layers.{i}.mlp.gate.weight (+ e_score_correction_bias)', 'model.layers.{i}.mlp.experts.{j}.{gate_proj,up_proj,down_proj}.weight');
  }
  if (names.some((n) => n.includes('mlp.experts.') && n.includes('gate_proj'))) {
    return mk('safetensors_unstacked_qwen', 'model.layers.{i}.mlp.gate.weight', 'model.layers.{i}.mlp.experts.{j}.{gate_proj,up_proj,down_proj}.weight');
  }
  if (has('experts.gate_up_proj')) {
    return mk('safetensors_fused_3d', 'model.layers.{i}.feed_forward.router.weight', 'model.layers.{i}.feed_forward.experts.{gate_up_proj,down_proj}');
  }
  return mk(
    'dense_virtual_cluster',
    'virtual_swiglu_cluster_partition',
    isGguf
      ? 'blk.{N}.ffn_{gate,up,down}.weight (virtual cluster slices)'
      : 'model.layers.{i}.mlp.{gate_proj,up_proj,down_proj}.weight (virtual cluster slices)',
  );
}

const VALID_SOURCE_FORMATS = new Set(['gguf', 'safetensors', 'onnx', 'npy', 'wmap', 'moex']);
const VALID_ROUTING_MECHANISMS = new Set([
  'softmax_all', 'topk_softmax', 'topk_sigmoid', 'expert_choice_topk', 'soft_slot_ot',
  'dirichlet_gumbel', 'fine_grained_shared', 'mod_token_skip', 'hierarchical_task_token', 'modality_aware',
]);
const VALID_TENSOR_ROLES = new Set([
  'ffn_gate', 'ffn_up', 'ffn_down', 'ffn_gate_up_fused', 'router_row', 'router_bias',
  'shared_gate', 'shared_up', 'shared_down', 'shared_router_gate', 'lora_a', 'lora_b',
  'mod_router_row', 'modality_proj', 'bias', 'scale', 'quant_scale_sidecar', 'soft_slot_phi', 'hierarchical_coarse_router',
]);
const ROOT_ALLOWED_KEYS = new Set<string>([...MOEX_EXPX_JSON_SCHEMA.required, 'researchCitations']);
const SOURCE_MODEL_ALLOWED_KEYS = new Set<string>(MOEX_EXPX_JSON_SCHEMA.properties.sourceModel.required);
const EXPERT_ALLOWED_KEYS = new Set<string>([
  ...MOEX_EXPX_JSON_SCHEMA.properties.experts.items.required,
  'statusNote',
  'routerSaliency',
]);
const TENSOR_ALLOWED_KEYS = new Set([
  'id', 'role', 'sourceTensorName', 'dtype', 'ggmlTypeId', 'encoding', 'scaleTensorId',
  'logicalShape', 'ggufNe', 'blockElements', 'bytesPerBlock', 'payloadOffset', 'byteLength',
  'sourceByteOffset', 'sha256', 'fingerprint', 'layoutFingerprint',
]);
const LAYOUT_FINGERPRINT_ALLOWED_KEYS = new Set([
  'tensorName', 'archRole', 'logicalShape', 'storageOrder', 'dtype', 'quantizationScheme',
  'blockShape', 'scaleLayout', 'transposeState', 'byteLength',
]);
const LAYOUT_FINGERPRINT_BLOCK_ALLOWED_KEYS = new Set(['blockElements', 'bytesPerBlock']);
const VALID_STORAGE_ORDERS = new Set(['row-major', 'gguf-ne', 'column-major']);
const VALID_TRANSPOSE_STATES = new Set(['none', 'transposed-router', 'gguf-ne-reversed']);
const INTEGRITY_ALLOWED_KEYS = new Set<string>(MOEX_EXPX_JSON_SCHEMA.properties.integrity.required);
const CITATION_ALLOWED_KEYS = new Set(['title', 'authors', 'venue', 'reference']);

/**
 * Validates any `.moex` manifest object against the canonical Draft 2020-12
 * `.expx` (Expert Exchange) -> `.moex` JSON Schema (`schemas/moex.schema.json`).
 * Strictly enforces `.moex` as the sole final file extension, `additionalProperties: false`,
 * enums, encoding/scale sidecar constraints, 64-byte payload alignment, tensor byte-length math,
 * and SHA-256 checksums.
 */
export function validateMoexManifestAgainstExpxSchema(manifest: unknown): MoEXSchemaValidationResult {
  const errors: string[] = [];
  let checkedFields = 0;
  const isObj = (v: unknown): v is Record<string, unknown> => Boolean(v && typeof v === 'object' && !Array.isArray(v));
  const isInt = (v: unknown, min: number): v is number => typeof v === 'number' && Number.isInteger(v) && v >= min;
  const isPosIntArr = (v: unknown): v is number[] => Array.isArray(v) && v.length >= 1 && v.every((d) => isInt(d, 1));

  if (!isObj(manifest)) {
    return {
      valid: false,
      schemaId: MOEX_EXPX_SCHEMA_ID,
      profile: MOEX_EXPX_SCHEMA_PROFILE,
      checkedFields: 1,
      errors: ['Manifest must be a JSON object.'],
    };
  }

  const m = manifest;
  const check = (cond: boolean, msg: string) => {
    checkedFields++;
    if (!cond) errors.push(msg);
  };
  const reqStr = (o: Record<string, unknown>, k: string, p: string) =>
    check(typeof o[k] === 'string' && (o[k] as string).length > 0, `${p}.${k} is required.`);
  const reqInt = (o: Record<string, unknown>, k: string, min: number, p: string) =>
    check(isInt(o[k], min), `${p}.${k} must be an integer >= ${min}.`);
  const reqMin = (o: Record<string, unknown>, k: string, min: number, p: string) => {
    const ok = isInt(o[k], min);
    check(ok, `${p}.${k} must be >= ${min}.`);
    return ok;
  };
  const reqEnum = (o: Record<string, unknown>, k: string, set: Set<string>, p: string) =>
    check(typeof o[k] === 'string' && set.has(o[k] as string), `${p}.${k} is invalid ("${String(o[k])}").`);
  const reqShape = (o: Record<string, unknown>, k: string, p: string) => {
    const ok = isPosIntArr(o[k]);
    check(ok, `${p}.${k} must be a non-empty array of positive integers.`);
    return ok;
  };
  const checkNoExtraKeys = (obj: Record<string, unknown>, allowed: Set<string>, pathLabel: string) => {
    for (const key of Object.keys(obj)) {
      check(allowed.has(key), `${pathLabel} contains disallowed additional property "${key}".`);
    }
  };

  checkNoExtraKeys(m, ROOT_ALLOWED_KEYS, 'manifest');
  check(m.format === 'MOEX', `format must equal "MOEX" (got ${String(m.format)}).`);
  check(m.specVersion === '1.0', `specVersion must equal "1.0" (got ${String(m.specVersion)}).`);
  check(m.expxSchemaProfile === MOEX_EXPX_SCHEMA_PROFILE, `expxSchemaProfile must equal "${MOEX_EXPX_SCHEMA_PROFILE}" (got ${String(m.expxSchemaProfile)}).`);
  check(m.fileExtension === '.moex', `fileExtension must equal ".moex" only — standalone .expx containers are disallowed (got ${String(m.fileExtension)}).`);
  check(m.losslessGuarantee === 'bit_exact_raw_bytes', `losslessGuarantee must equal "bit_exact_raw_bytes" (got ${String(m.losslessGuarantee)}).`);
  check(m.alignmentBytes === MOEX_ALIGNMENT, `alignmentBytes must equal ${MOEX_ALIGNMENT}.`);
  check(typeof m.createdAt === 'string' && !Number.isNaN(Date.parse(m.createdAt)), 'createdAt must be an ISO-8601 timestamp.');
  check(typeof m.moeFamily === 'string' && VALID_MOE_FAMILIES.has(m.moeFamily), `Invalid moeFamily "${String(m.moeFamily)}".`);

  const sm = m.sourceModel;
  check(isObj(sm), 'sourceModel header is required.');
  if (isObj(sm)) {
    checkNoExtraKeys(sm, SOURCE_MODEL_ALLOWED_KEYS, 'sourceModel');
    reqStr(sm, 'fileName', 'sourceModel');
    reqEnum(sm, 'format', VALID_SOURCE_FORMATS, 'sourceModel');
    reqStr(sm, 'arch', 'sourceModel');
    reqInt(sm, 'totalParams', 0, 'sourceModel');
    for (const k of ['layerCount', 'hiddenDim', 'ffnDim']) reqInt(sm, k, 1, 'sourceModel');
    reqEnum(sm, 'sourceLayoutStandard', VALID_LAYOUT_STANDARDS, 'sourceModel');
    reqStr(sm, 'gateTensorPattern', 'sourceModel');
    reqStr(sm, 'expertTensorPattern', 'sourceModel');
  }

  const fc = m.familyConfig;
  check(isObj(fc), 'familyConfig is required.');
  if (isObj(fc)) {
    reqEnum(fc, 'routingMechanism', VALID_ROUTING_MECHANISMS, 'familyConfig');
    reqInt(fc, 'topK', 1, 'familyConfig');
    reqInt(fc, 'totalExpertsPerLayer', 1, 'familyConfig');
  }

  if (m.researchCitations !== undefined) {
    check(Array.isArray(m.researchCitations), 'researchCitations must be an array.');
    if (Array.isArray(m.researchCitations)) {
      for (let c = 0; c < m.researchCitations.length; c++) {
        const cit = m.researchCitations[c];
        const cp = `researchCitations[${c}]`;
        check(isObj(cit), `${cp} must be an object.`);
        if (isObj(cit)) {
          checkNoExtraKeys(cit, CITATION_ALLOWED_KEYS, cp);
          for (const k of ['title', 'authors', 'venue', 'reference']) reqStr(cit, k, cp);
        }
      }
    }
  }

  const experts = m.experts;
  check(Array.isArray(experts) && experts.length >= 1, 'experts array must contain at least 1 extracted expert.');
  let countedTensors = 0;
  if (Array.isArray(experts)) {
    for (let i = 0; i < experts.length; i++) {
      const exp = experts[i];
      const ep = `experts[${i}]`;
      check(isObj(exp), `${ep} must be an object.`);
      if (!isObj(exp)) continue;
      checkNoExtraKeys(exp, EXPERT_ALLOWED_KEYS, ep);
      reqInt(exp, 'layerIndex', 0, ep);
      reqInt(exp, 'expertIndex', 0, ep);
      reqStr(exp, 'label', ep);
      for (const k of ['isSharedExpert', 'isDenseVirtualCluster', 'modifiedFromBase']) {
        check(typeof exp[k] === 'boolean', `${ep}.${k} must be boolean.`);
      }
      if (exp.statusNote !== undefined) check(typeof exp.statusNote === 'string', `${ep}.statusNote must be a string.`);
      if (exp.routerSaliency !== undefined) check(typeof exp.routerSaliency === 'number' && Number.isFinite(exp.routerSaliency), `${ep}.routerSaliency must be a finite number.`);
      reqStr(exp, 'sourceDtype', ep);
      const tensors = exp.tensors;
      check(Array.isArray(tensors) && tensors.length >= 1, `${ep}.tensors must have >= 1 tensor blob.`);
      if (Array.isArray(tensors)) {
        for (let j = 0; j < tensors.length; j++) {
          const t = tensors[j];
          const tp = `${ep}.tensors[${j}]`;
          countedTensors++;
          check(isObj(t), `${tp} must be an object.`);
          if (!isObj(t)) continue;
          checkNoExtraKeys(t, TENSOR_ALLOWED_KEYS, tp);
          reqStr(t, 'id', tp);
          check(typeof t.role === 'string' && VALID_TENSOR_ROLES.has(t.role), `${tp}.role "${String(t.role)}" is not in the MOEX schema enum.`);
          reqStr(t, 'sourceTensorName', tp);
          reqStr(t, 'dtype', tp);
          if (t.ggmlTypeId !== undefined) reqInt(t, 'ggmlTypeId', 0, tp);
          if (t.encoding !== undefined) check(t.encoding === 'raw_quantized_exact', `${tp}.encoding must equal "raw_quantized_exact" (got "${String(t.encoding)}").`);
          if (t.scaleTensorId !== undefined) check(typeof t.scaleTensorId === 'string' && t.scaleTensorId.length >= 1, `${tp}.scaleTensorId must be a non-empty string.`);
          const shapeValid = reqShape(t, 'logicalShape', tp);
          const ggufNeValid = reqShape(t, 'ggufNe', tp);
          if (shapeValid && ggufNeValid) {
            const ls = t.logicalShape as number[];
            const gn = t.ggufNe as number[];
            check(ls.length === gn.length && ls.every((d, idx) => d === gn[gn.length - 1 - idx]), `${tp}.ggufNe must be the reverse of logicalShape.`);
          }
          const blockElemsValid = reqMin(t, 'blockElements', 1, tp);
          const bytesPerBlockValid = reqMin(t, 'bytesPerBlock', 1, tp);
          reqMin(t, 'sourceByteOffset', 0, tp);
          check(isInt(t.payloadOffset, 0) && (t.payloadOffset as number) % MOEX_ALIGNMENT === 0, `${tp}.payloadOffset must be 64-byte aligned.`);
          reqMin(t, 'byteLength', 1, tp);
          if (shapeValid && blockElemsValid && bytesPerBlockValid && typeof t.byteLength === 'number') {
            const expectedBytes = Math.ceil(computeElementCount(t.logicalShape as number[]) / (t.blockElements as number)) * (t.bytesPerBlock as number);
            check(t.byteLength === expectedBytes, `${tp}.byteLength (${t.byteLength}) does not match shape/block byte length (${expectedBytes}).`);
          }
          check(isSha(t.sha256), `${tp}.sha256 must be a 64-hex SHA-256 digest.`);
          if (t.fingerprint !== undefined) {
            check(isSha(t.fingerprint), `${tp}.fingerprint must be a 64-hex layout digest.`);
          }
          if (t.layoutFingerprint !== undefined) {
            const lf = t.layoutFingerprint;
            const lfPath = `${tp}.layoutFingerprint`;
            check(isObj(lf), `${lfPath} must be an object.`);
            if (isObj(lf)) {
              checkNoExtraKeys(lf, LAYOUT_FINGERPRINT_ALLOWED_KEYS, lfPath);
              reqStr(lf, 'tensorName', lfPath);
              reqStr(lf, 'archRole', lfPath);
              const lfShapeValid = reqShape(lf, 'logicalShape', lfPath);
              reqEnum(lf, 'storageOrder', VALID_STORAGE_ORDERS, lfPath);
              reqStr(lf, 'dtype', lfPath);
              reqStr(lf, 'quantizationScheme', lfPath);
              const lfBlock = lf.blockShape;
              check(isObj(lfBlock), `${lfPath}.blockShape is required.`);
              if (isObj(lfBlock)) {
                const lfBlockPath = `${lfPath}.blockShape`;
                checkNoExtraKeys(lfBlock, LAYOUT_FINGERPRINT_BLOCK_ALLOWED_KEYS, lfBlockPath);
                reqMin(lfBlock, 'blockElements', 1, lfBlockPath);
                reqMin(lfBlock, 'bytesPerBlock', 1, lfBlockPath);
              }
              check(lf.scaleLayout === null || (typeof lf.scaleLayout === 'string' && lf.scaleLayout.length > 0), `${lfPath}.scaleLayout must be a non-empty string or null.`);
              reqEnum(lf, 'transposeState', VALID_TRANSPOSE_STATES, lfPath);
              reqMin(lf, 'byteLength', 1, lfPath);
              if (lfShapeValid && shapeValid) {
                check(JSON.stringify(lf.logicalShape) === JSON.stringify(t.logicalShape), `${lfPath}.logicalShape must match the tensor logicalShape.`);
              }
              if (typeof lf.dtype === 'string' && typeof t.dtype === 'string') {
                check(lf.dtype.toUpperCase() === t.dtype.toUpperCase(), `${lfPath}.dtype must match the tensor dtype.`);
              }
              if (blockElemsValid && bytesPerBlockValid && isObj(lfBlock)) {
                check(lfBlock.blockElements === t.blockElements && lfBlock.bytesPerBlock === t.bytesPerBlock, `${lfPath}.blockShape must match the tensor blockElements/bytesPerBlock.`);
              }
              if (typeof lf.byteLength === 'number' && typeof t.byteLength === 'number') {
                check(lf.byteLength === t.byteLength, `${lfPath}.byteLength must match the tensor byteLength.`);
              }
              if (isSha(t.fingerprint)) {
                let recomputed = '';
                try {
                  recomputed = computeLayoutDigestHex(lf as unknown as LogicalTensorFingerprint);
                } catch {
                  recomputed = '';
                }
                check(recomputed === t.fingerprint, `${tp}.fingerprint (${t.fingerprint}) does not match recomputed layoutDigest (${recomputed || 'uncomputable'}).`);
              }
            }
          }
        }
      }
    }
  }

  const integ = m.integrity;
  check(isObj(integ), 'integrity header is required.');
  if (isObj(integ)) {
    checkNoExtraKeys(integ, INTEGRITY_ALLOWED_KEYS, 'integrity');
    check(integ.algorithm === 'SHA-256', `integrity.algorithm must be "SHA-256" (got ${String(integ.algorithm)}).`);
    check(isInt(integ.expertCount, 0) && Array.isArray(experts) && integ.expertCount === experts.length, `integrity.expertCount (${String(integ.expertCount)}) must match actual expert count.`);
    reqInt(integ, 'totalRawTensorBytes', 1, 'integrity');
    check(isSha(integ.payloadSha256), 'integrity.payloadSha256 must be a valid 64-hex SHA-256.');
    check(integ.zeroBitLossVerified === true, 'integrity.zeroBitLossVerified must be true.');
    check(isInt(integ.alignedPayloadBytes, 64) && (integ.alignedPayloadBytes as number) % MOEX_ALIGNMENT === 0, 'integrity.alignedPayloadBytes must be a positive multiple of 64.');
    check(integ.tensorSliceCount === countedTensors, `integrity.tensorSliceCount (${String(integ.tensorSliceCount)}) must match actual tensor count (${countedTensors}).`);
  }

  return {
    valid: errors.length === 0,
    schemaId: MOEX_EXPX_SCHEMA_ID,
    profile: MOEX_EXPX_SCHEMA_PROFILE,
    checkedFields,
    errors,
  };
}

/**
 * Automatically detects which of the 8 MoE taxonomy families best matches any loaded model
 * based on its architecture keys, metadata, and tensor naming structure.
 */
export function detectModelMoEFamily(
  model: UnifiedModel,
  moeArch?: MoEArchitectureInfo | null,
): { family: MoEFamilyId; confidence: 'exact' | 'inferred'; config: MoEXFamilyRoutingConfig; reason: string } {
  const archLower = (model.arch || '').toLowerCase();
  const nameLower = (model.fileName || '').toLowerCase();
  const tensorNames = model.tensors.map((t) => t.name.toLowerCase());
  const anyName = (...subs: string[]) => tensorNames.some((n) => subs.some((s) => n.includes(s)));
  const totalExperts = moeArch?.expertsPerLayer ?? 32;
  const topK = moeArch?.expertsUsed ?? 8;
  const res = (
    family: MoEFamilyId,
    confidence: 'exact' | 'inferred',
    reason: string,
    routingMechanism: MoEXRoutingMechanism,
    extra: Partial<MoEXFamilyRoutingConfig> = {},
  ) => ({
    family,
    confidence,
    reason,
    config: { routingMechanism, topK, totalExpertsPerLayer: totalExperts, ...extra },
  });

  if (anyName('shexp', 'shared_expert') || archLower.includes('deepseek')) {
    return res(
      'fine_grained_shared',
      'exact',
      'Detected isolated shared expert tensors alongside fine-grained routed experts.',
      'fine_grained_shared',
      {
        routerActivation: 'sigmoid',
        renormalizeTopK: true,
        sharedExpertCount: 2,
        fineGrainedSegmentation: Math.max(2, Math.round(totalExperts / 16)),
      },
    );
  }
  if (anyName('lora_a', 'lora_b', 'hmora') || archLower.includes('hmora') || nameLower.includes('hmora')) {
    return res(
      'hierarchical_multilevel',
      'exact',
      'Detected hierarchical LoRA/adapter expert weights.',
      'hierarchical_task_token',
      { topK: Math.min(4, topK), hierarchyLevel: 'lora_subexpert', parentClusterId: 0, loraRank: 16, loraAlpha: 32 },
    );
  }
  if (anyName('mod_router', 'depth_router') || archLower.includes('mod') || nameLower.includes('mixture-of-depths')) {
    return res(
      'mixture_of_depths',
      'exact',
      'Detected token-skip depth routing weights.',
      'mod_token_skip',
      { depthCapacityRatio: 0.5, modCombinedWithMoE: Boolean(moeArch) },
    );
  }
  if (anyName('vision', 'patch_embed', 'mm_projector', 'audio') || /llava|limoe|vit/.test(archLower)) {
    return res(
      'multimodal_structured',
      'inferred',
      'Detected vision/multimodal projection tensors alongside feed-forward experts.',
      'modality_aware',
      { topK: Math.min(2, topK), modalityTag: 'cross_modal', modalityRole: 'efficient_engine' },
    );
  }
  if (archLower.includes('softmoe') || /soft|dot-moe|dirmoe/.test(nameLower)) {
    return res(
      'soft_differentiable',
      'exact',
      'Detected soft/differentiable or optimal-transport routing configuration.',
      'soft_slot_ot',
      { routerActivation: 'sinkhorn', slotsPerExpert: 4, sinkhornIterations: 10, dirichletAlpha: 0.5 },
    );
  }
  if (archLower.includes('expert_choice') || nameLower.includes('expert-choice')) {
    return res(
      'expert_choice',
      'exact',
      'Detected expert-choice token-selection routing configuration.',
      'expert_choice_topk',
      { capacityFactor: 2.0, auxLoadBalanceLoss: 'none' },
    );
  }
  if (moeArch && moeArch.expertsPerLayer > 1) {
    return res(
      'topk_token_choice',
      'exact',
      `Detected ${moeArch.layerCount}-layer ${moeArch.expertsPerLayer}-expert Top-${moeArch.expertsUsed} token-choice MoE architecture (${model.arch}).`,
      'topk_softmax',
      {
        topK: moeArch.expertsUsed,
        totalExpertsPerLayer: moeArch.expertsPerLayer,
        capacityFactor: 1.25,
        auxLoadBalanceLoss: 'load_balance_z_loss',
        routerActivation: 'softmax',
        renormalizeTopK: true,
      },
    );
  }
  return res(
    'dense_classical',
    'inferred',
    `Dense transformer (${model.arch}); virtual SwiGLU neuron clusters can be extracted losslessly into any .moex family.`,
    'softmax_all',
    { topK: 1, totalExpertsPerLayer: 32, routerActivation: 'softmax' },
  );
}

/**
 * Extracts raw, untouched bytes for one exact router row `blk.L.ffn_gate_inp.weight[expertIndex]`
 * without casting or quantizing.
 */
async function readExactRouterRowBytes(
  routerTensor: TensorRecord,
  expertIndex: number,
  expertCount: number,
  rawOverlays?: Map<string, Uint8Array>,
): Promise<{ rawBytes: Uint8Array; sourceByteOffset: number; logicalShape: number[]; ggufNe: number[] } | null> {
  if (expertIndex < 0 || expertIndex >= Math.max(1, expertCount)) return null;
  const spec = getDtypeSpecForName(routerTensor.dtype);
  const blockElems = Math.max(1, spec.blockElements);
  const blockBytes = Math.max(1, spec.bytesPerBlock);

  const isTransposedColumnRouter =
    routerTensor.logicalShape.length === 2 &&
    routerTensor.logicalShape[1] === expertCount &&
    routerTensor.logicalShape[0] !== expertCount;

  if (isTransposedColumnRouter) {
    // Column-oriented router [hiddenDim, expertCount] (e.g. ERGO gate_kernel) — gather column expertIndex losslessly
    if (blockElems !== 1) return null;
    const rows = routerTensor.logicalShape[0];
    const rowStrideBytes = expertCount * blockBytes;
    const fullOverlay = rawOverlays?.get(routerTensor.name);
    const fullBytes =
      fullOverlay ??
      routerTensor.rawBytes ??
      (routerTensor.source
        ? await routerTensor.source.readSlice(routerTensor.byteOffset, routerTensor.byteOffset + routerTensor.byteLength)
        : null);
    if (!fullBytes || fullBytes.byteLength < rows * rowStrideBytes) return null;
    const gathered = new Uint8Array(rows * blockBytes);
    for (let r = 0; r < rows; r++) {
      const srcOff = r * rowStrideBytes + expertIndex * blockBytes;
      gathered.set(fullBytes.subarray(srcOff, srcOff + blockBytes), r * blockBytes);
    }
    return {
      rawBytes: gathered,
      sourceByteOffset: routerTensor.byteOffset + expertIndex * blockBytes,
      logicalShape: [1, rows],
      ggufNe: [rows, 1],
    };
  }

  const totalElems = computeElementCount(routerTensor.logicalShape);
  const rowElems = Math.max(1, Math.floor(totalElems / Math.max(1, expertCount)));
  const rowBytes = Math.ceil(rowElems / blockElems) * blockBytes;
  const relOffset = expertIndex * rowBytes;

  if (relOffset < 0 || relOffset + rowBytes > routerTensor.byteLength) return null;

  const fullOverlay = rawOverlays?.get(routerTensor.name);
  let slice: Uint8Array;
  if (fullOverlay && relOffset + rowBytes <= fullOverlay.byteLength) {
    slice = fullOverlay.slice(relOffset, relOffset + rowBytes);
  } else if (routerTensor.rawBytes && relOffset + rowBytes <= routerTensor.rawBytes.byteLength) {
    slice = routerTensor.rawBytes.slice(relOffset, relOffset + rowBytes);
  } else if (routerTensor.source) {
    const absStart = routerTensor.byteOffset + relOffset;
    slice = await routerTensor.source.readSlice(absStart, absStart + rowBytes);
  } else {
    return null;
  }

  return {
    rawBytes: slice,
    sourceByteOffset: routerTensor.byteOffset + relOffset,
    logicalShape: [1, rowElems],
    ggufNe: [rowElems, 1],
  };
}

/**
 * Extracts one or more MoE experts (or dense virtual SwiGLU clusters) from ANY MoE model
 * into a standalone, 64-byte-aligned, cryptographically verified, 100% bit-exact lossless `.moex` file.
 *
 * ZERO re-quantization and ZERO float conversion occur on tensor payloads — raw bytes are copied
 * verbatim from the model (honoring active Copy-on-Write overlays) and verified with per-tensor
 * and full-archive SHA-256 checksums.
 */
export async function extractExpertsToMoex(params: {
  model: UnifiedModel;
  moeArch: MoEArchitectureInfo | null;
  options: MoEXExtractionOptions;
  expertSliceOverlays?: Map<string, Uint8Array>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
  modifiedExperts?: Map<string, MoEExpertStatus>;
}): Promise<MoEXExtractionResult> {
  const {
    model,
    moeArch,
    options,
    expertSliceOverlays,
    layerBinaryOverrides,
    rawOverlays,
    modifiedExperts,
  } = params;

  const detected = detectModelMoEFamily(model, moeArch);
  const moeFamily: MoEFamilyId = options.moeFamily ?? detected.family;
  const familySpec = getMoEFamilySpec(moeFamily);
  const familyConfig: MoEXFamilyRoutingConfig = {
    ...detected.config,
    routingMechanism: options.familyConfigOverrides?.routingMechanism ?? familySpec.defaultRouting,
    ...options.familyConfigOverrides,
  };

  const includeRouterRow = options.includeRouterRow !== false;
  const includeSharedSidecar = Boolean(options.includeSharedSidecar);

  const uniqueIndices = Array.from(new Set(options.expertIndices))
    .filter((n) => Number.isInteger(n) && n >= 0)
    .sort((a, b) => a - b);
  if (uniqueIndices.length === 0) {
    throw new Error('At least one valid expert index is required for .moex extraction.');
  }

  const payloadParts: { offset: number; bytes: Uint8Array }[] = [];
  let payloadCursor = 0;
  let totalRawTensorBytes = 0;
  const extractedExperts: MoEXExtractedExpertRecord[] = [];

  const pushRawTensor = async (args: {
    id: string;
    role: MoEXTensorRole;
    sourceTensorName: string;
    dtype: string;
    ggmlTypeId?: number;
    logicalShape: number[];
    sourceByteOffset: number;
    rawBytes: Uint8Array;
  }): Promise<MoEXTensorEntry> => {
    const alignedOffset = alignUp64(payloadCursor);
    const spec = getDtypeSpecForName(args.dtype);
    const digest = await sha256Hex(args.rawBytes);
    payloadParts.push({ offset: alignedOffset, bytes: args.rawBytes });
    payloadCursor = alignedOffset + args.rawBytes.byteLength;
    totalRawTensorBytes += args.rawBytes.byteLength;

    // Phase 2 Lane A follow-up: non-GGML dtypes (U8 packed FP4 etc.) have spec.id -1;
    // omitting ggmlTypeId is valid (optional field) — emitting -1 fails EXPX validation.
    const resolvedGgmlTypeId = args.ggmlTypeId ?? (spec.id >= 0 ? spec.id : undefined);
    const layoutFingerprint = computeLogicalFingerprint({
      name: args.sourceTensorName,
      dtype: args.dtype,
      logicalShape: [...args.logicalShape],
      role: args.role,
      ggmlTypeId: resolvedGgmlTypeId,
      byteLength: args.rawBytes.byteLength,
      storageOrder: model.format === 'gguf' ? 'gguf-ne' : 'row-major',
    });
    const fingerprint = computeLayoutDigestHex(layoutFingerprint);

    return {
      id: args.id,
      role: args.role,
      sourceTensorName: args.sourceTensorName,
      dtype: args.dtype,
      ggmlTypeId: resolvedGgmlTypeId,
      logicalShape: args.logicalShape,
      ggufNe: logicalShapeToGgufNe(args.logicalShape),
      blockElements: Math.max(1, spec.blockElements),
      bytesPerBlock: Math.max(1, spec.bytesPerBlock),
      sourceByteOffset: args.sourceByteOffset,
      payloadOffset: alignedOffset,
      byteLength: args.rawBytes.byteLength,
      sha256: digest,
      encoding: 'raw_quantized_exact',
      fingerprint,
      layoutFingerprint,
    };
  };

  let hiddenDim = 0;
  let ffnDim = 0;
  let layerCount = 0;

  if (moeArch && !options.isDenseClusterFallback) {
    layerCount = moeArch.layerCount;
    const layer =
      moeArch.layers.find((l) => l.layerIndex === options.layerIndex) ?? moeArch.layers[0];
    if (!layer) {
      throw new Error(`MoE layer blk.${options.layerIndex} was not found in ${model.fileName}.`);
    }
    hiddenDim = layer.expertGateShape[1] ?? 2048;
    ffnDim = layer.expertGateShape[0] ?? 896;

    const findShared = (re: RegExp) =>
      includeSharedSidecar ? model.tensors.find((t) => t.layerIndex === layer.layerIndex && re.test(t.name)) : undefined;
    const sharedGateTensor = findShared(/ffn_gate_shexp|shared_expert.*gate/i);
    const sharedUpTensor = findShared(/ffn_up_shexp|shared_expert.*up/i);
    const sharedDownTensor = findShared(/ffn_down_shexp|shared_expert.*down/i);

    for (const expIdx of uniqueIndices) {
      if (expIdx >= layer.expertCount) continue;
      const tensors: MoEXTensorEntry[] = [];

      const [gateRes, upRes, downRes] = await Promise.all([
        readExpertProjectionBytes(layer, 'gate', expIdx, expertSliceOverlays, layerBinaryOverrides, rawOverlays),
        readExpertProjectionBytes(layer, 'up', expIdx, expertSliceOverlays, layerBinaryOverrides, rawOverlays),
        readExpertProjectionBytes(layer, 'down', expIdx, expertSliceOverlays, layerBinaryOverrides, rawOverlays),
      ]);

      for (const [role, res, shape] of [
        ['ffn_gate', gateRes, layer.expertGateShape],
        ['ffn_up', upRes, layer.expertUpShape],
        ['ffn_down', downRes, layer.expertDownShape],
      ] as const) {
        if (!res) continue;
        tensors.push(
          await pushRawTensor({
            id: `blk.${layer.layerIndex}.E${expIdx}.${role}`,
            role,
            sourceTensorName: res.tensor.name,
            dtype: res.tensor.dtype,
            ggmlTypeId: res.tensor.ggmlTypeId,
            logicalShape: [...shape],
            sourceByteOffset: res.tensor.byteOffset + res.relativeByteOffset,
            rawBytes: res.rawBytes,
          }),
        );
      }

      if (includeRouterRow && layer.routerTensor) {
        const routerRow = await readExactRouterRowBytes(
          layer.routerTensor,
          expIdx,
          layer.expertCount,
          rawOverlays,
        );
        if (routerRow) {
          const routerRole: MoEXTensorRole =
            moeFamily === 'mixture_of_depths' ? 'mod_router_row' : 'router_row';
          tensors.push(
            await pushRawTensor({
              id: `blk.${layer.layerIndex}.E${expIdx}.${routerRole}`,
              role: routerRole,
              sourceTensorName: layer.routerTensor.name,
              dtype: layer.routerTensor.dtype,
              ggmlTypeId: layer.routerTensor.ggmlTypeId,
              logicalShape: routerRow.logicalShape,
              sourceByteOffset: routerRow.sourceByteOffset,
              rawBytes: routerRow.rawBytes,
            }),
          );
        }
      }

      // Attach shared expert sidecar if present on the model
      const sharedPairs: [MoEXTensorRole, TensorRecord | undefined][] = [
        ['shared_gate', sharedGateTensor],
        ['shared_up', sharedUpTensor],
        ['shared_down', sharedDownTensor],
      ];
      for (const [sRole, sTensor] of sharedPairs) {
        if (!sTensor) continue;
        const sBytes =
          rawOverlays?.get(sTensor.name) ??
          sTensor.rawBytes ??
          (sTensor.source
            ? await sTensor.source.readSlice(sTensor.byteOffset, sTensor.byteOffset + sTensor.byteLength)
            : null);
        if (sBytes) {
          tensors.push(
            await pushRawTensor({
              id: `blk.${layer.layerIndex}.E${expIdx}.${sRole}`,
              role: sRole,
              sourceTensorName: sTensor.name,
              dtype: sTensor.dtype,
              ggmlTypeId: sTensor.ggmlTypeId,
              logicalShape: [...sTensor.logicalShape],
              sourceByteOffset: sTensor.byteOffset,
              rawBytes: sBytes,
            }),
          );
        }
      }

      const canonicalModKey = `L${layer.layerIndex}:E${expIdx}`;
      const modStatus =
        modifiedExperts?.get(canonicalModKey) ?? modifiedExperts?.get(`${layer.layerIndex}:${expIdx}`);

      extractedExperts.push({
        layerIndex: layer.layerIndex,
        expertIndex: expIdx,
        label: `blk.${layer.layerIndex} · E${expIdx}`,
        isSharedExpert: false,
        isDenseVirtualCluster: false,
        modifiedFromBase: Boolean(modStatus),
        statusNote: modStatus,
        sourceDtype: layer.dtype,
        tensors,
      });
    }
  } else {
    // Universal fallback for dense transformer models (e.g., Inkling-2-Mini 26B NVFP4 -> 32 virtual clusters)
    const donorSummary = inspectCrossArchDonorModel(model);
    if (!donorSummary || donorSummary.layers.length === 0) {
      throw new Error(`Model ${model.fileName} contains no extractable MoE or SwiGLU feed-forward expert layers.`);
    }
    layerCount = donorSummary.layers.length;
    hiddenDim = donorSummary.hiddenDim;
    ffnDim = donorSummary.ffnDim;
    const dLayer =
      donorSummary.layers.find((l) => l.layerIndex === options.layerIndex) ??
      donorSummary.layers[Math.min(Math.max(0, options.layerIndex), donorSummary.layers.length - 1)];

    const downRows = dLayer.downTensor.logicalShape[0] ?? hiddenDim;
    const downCols = dLayer.downTensor.logicalShape[1] ?? ffnDim;
    const downSpec = getDtypeSpecForName(dLayer.downTensor.dtype);
    const downBlockElems = Math.max(1, downSpec.blockElements);
    const downBlockBytes = Math.max(1, downSpec.bytesPerBlock);
    const rawRowsPerSlot = Math.max(1, Math.floor(ffnDim / Math.max(1, dLayer.slotCount)));
    const clusterFfnRows =
      dLayer.slotCount === 1 && downCols === ffnDim
        ? ffnDim
        : rawRowsPerSlot >= downBlockElems
          ? Math.floor(rawRowsPerSlot / downBlockElems) * downBlockElems
          : Math.min(ffnDim, rawRowsPerSlot);

    const validSlotIndices = uniqueIndices.filter((slotIdx) => slotIdx < dLayer.slotCount);
    const downWindows = validSlotIndices.map((slotIdx) => ({
      colStart: Math.min(Math.max(0, downCols - clusterFfnRows), slotIdx * clusterFfnRows),
      colCount: clusterFfnRows,
    }));

    const downRowAligned = downCols % downBlockElems === 0;
    const expectedDownSliceBytes =
      Math.ceil((downRows * clusterFfnRows) / downBlockElems) * downBlockBytes;
    const allFullDownWidth =
      downWindows.length > 0 &&
      downWindows.every((w) => w.colStart === 0 && w.colCount === downCols);

    for (const w of downWindows) {
      const isFullWidth = w.colStart === 0 && w.colCount === downCols;
      if (
        !isFullWidth &&
        (!downRowAligned || w.colStart % downBlockElems !== 0 || w.colCount % downBlockElems !== 0)
      ) {
        throw new Error(
          `Cannot extract down_proj [${w.colStart},${w.colStart + w.colCount}) from [${downRows}x${downCols}] ${dLayer.downTensor.dtype} (block=${downBlockElems}): not block-aligned.`,
        );
      }
    }

    // UB-011: ffn_down is [hiddenDim, ffnDim] — column-slice all requested SwiGLU neuron bands
    // in a single bounded row-slab pass across hiddenDim output rows. For a full-width
    // unaligned-row tensor (e.g. [64, 96] NVFP4 where cols % 64 !== 0), read the exact
    // contiguous packed tensor bytes directly instead of a padded per-row buffer.
    let fullDownBytes: Uint8Array | null = null;
    let downBands: Awaited<ReturnType<typeof readTensorColumnBands>> = [];
    if (downWindows.length > 0) {
      if (allFullDownWidth && !downRowAligned) {
        fullDownBytes = await readTensorByteRange(dLayer.downTensor, 0, expectedDownSliceBytes, {
          rawOverlay: rawOverlays?.get(dLayer.downTensor.name),
          maxChunkBytes: MAX_COLUMN_SLAB_BYTES,
        });
      } else {
        downBands = await readTensorColumnBands(dLayer.downTensor, downWindows, {
          rawOverlay: rawOverlays?.get(dLayer.downTensor.name),
          rows: downRows,
          cols: downCols,
        });
      }
    }

    const readRowClusterSlice = async (tensor: TensorRecord, slotIdx: number) => {
      const spec = getDtypeSpecForName(tensor.dtype);
      const blockElems = Math.max(1, spec.blockElements);
      const blockBytes = Math.max(1, spec.bytesPerBlock);
      const overlay = rawOverlays?.get(tensor.name);

      // gate / up are [ffnDim, hiddenDim] — slice complete neuron rows [rowStart .. rowStart + clusterFfnRows)
      const totalRows = tensor.logicalShape[0] ?? ffnDim;
      const totalCols = tensor.logicalShape[1] ?? hiddenDim;
      const rowStart = Math.min(Math.max(0, totalRows - clusterFfnRows), slotIdx * clusterFfnRows);
      const isFullRows = rowStart === 0 && clusterFfnRows === totalRows;

      let relByteOffset: number;
      let byteLength: number;
      if (isFullRows) {
        relByteOffset = 0;
        byteLength = Math.ceil((totalRows * totalCols) / blockElems) * blockBytes;
      } else {
        const startElem = rowStart * totalCols;
        const sliceElems = clusterFfnRows * totalCols;
        if (startElem % blockElems !== 0 || sliceElems % blockElems !== 0) {
          throw new Error(
            `Cannot extract row [${rowStart},${rowStart + clusterFfnRows}) from [${totalRows}x${totalCols}] ${tensor.dtype} (block=${blockElems}): not block-aligned.`,
          );
        }
        relByteOffset = (startElem / blockElems) * blockBytes;
        byteLength = (sliceElems / blockElems) * blockBytes;
      }

      const rawBytes = await readTensorByteRange(tensor, relByteOffset, relByteOffset + byteLength, {
        rawOverlay: overlay,
        maxChunkBytes: MAX_COLUMN_SLAB_BYTES,
      });

      return {
        rawBytes,
        sourceByteOffset: tensor.byteOffset + relByteOffset,
        logicalShape: [clusterFfnRows, totalCols],
      };
    };

    for (let idx = 0; idx < validSlotIndices.length; idx++) {
      const slotIdx = validSlotIndices[idx];
      const [gSlice, uSlice] = await Promise.all([
        readRowClusterSlice(dLayer.gateTensor, slotIdx),
        readRowClusterSlice(dLayer.upTensor, slotIdx),
      ]);

      let dSlice: { rawBytes: Uint8Array; sourceByteOffset: number; logicalShape: number[] };
      if (fullDownBytes) {
        dSlice = {
          rawBytes: fullDownBytes,
          sourceByteOffset: dLayer.downTensor.byteOffset,
          logicalShape: [downRows, clusterFfnRows],
        };
      } else {
        const dBand = downBands[idx];
        if (
          !dBand.rowAligned ||
          dBand.localElementOffset !== 0 ||
          dBand.rawBytes.byteLength !== expectedDownSliceBytes
        ) {
          throw new Error(
            `down_proj band [${downRows}x${clusterFfnRows}] ${dLayer.downTensor.dtype} not block-aligned (${dBand.rawBytes.byteLength}B vs ${expectedDownSliceBytes}B).`,
          );
        }
        dSlice = {
          rawBytes: dBand.rawBytes,
          sourceByteOffset: dLayer.downTensor.byteOffset + dBand.colByteOffset,
          logicalShape: [downRows, clusterFfnRows],
        };
      }

      const tensors: MoEXTensorEntry[] = [];
      for (const [role, tensor, sl] of [
        ['ffn_gate', dLayer.gateTensor, gSlice],
        ['ffn_up', dLayer.upTensor, uSlice],
        ['ffn_down', dLayer.downTensor, dSlice],
      ] as const) {
        tensors.push(
          await pushRawTensor({
            id: `blk.${dLayer.layerIndex}.C${slotIdx}.${role}`,
            role,
            sourceTensorName: tensor.name,
            dtype: tensor.dtype,
            ggmlTypeId: tensor.ggmlTypeId,
            logicalShape: sl.logicalShape,
            sourceByteOffset: sl.sourceByteOffset,
            rawBytes: sl.rawBytes,
          }),
        );
      }

      extractedExperts.push({
        layerIndex: dLayer.layerIndex,
        expertIndex: slotIdx,
        label: `blk.${dLayer.layerIndex} · Cluster C${slotIdx}`,
        isSharedExpert: false,
        isDenseVirtualCluster: true,
        modifiedFromBase: false,
        sourceDtype: dLayer.gateTensor.dtype,
        tensors,
      });
    }
  }

  if (extractedExperts.length === 0) {
    throw new Error('No expert slices matched the requested indices.');
  }

  // Assemble 64-byte-aligned contiguous binary payload
  const alignedPayloadBytes = alignUp64(payloadCursor);
  const payload = new Uint8Array(alignedPayloadBytes);
  for (const part of payloadParts) {
    payload.set(part.bytes, part.offset);
  }

  const payloadShaRaw = await sha256Bytes(payload);
  const payloadShaHex = bytesToHex(payloadShaRaw);

  const tensorSliceCount = extractedExperts.reduce((acc, e) => acc + e.tensors.length, 0);

  const layoutInfo = detectSourceTensorLayoutStandard(model, moeArch);

  const manifest: MoEXManifest = {
    format: 'MOEX',
    specVersion: '1.0',
    expxSchemaProfile: MOEX_EXPX_SCHEMA_PROFILE,
    fileExtension: '.moex',
    losslessGuarantee: 'bit_exact_raw_bytes',
    alignmentBytes: MOEX_ALIGNMENT,
    createdAt: new Date().toISOString(),
    sourceModel: {
      fileName: model.fileName,
      format: model.format,
      arch: model.arch,
      totalParams: model.totalParams,
      layerCount,
      hiddenDim,
      ffnDim,
      sourceLayoutStandard: layoutInfo.standard,
      gateTensorPattern: layoutInfo.gateTensorPattern,
      expertTensorPattern: layoutInfo.expertTensorPattern,
    },
    moeFamily,
    familyConfig,
    experts: extractedExperts,
    integrity: {
      algorithm: 'SHA-256',
      expertCount: extractedExperts.length,
      tensorSliceCount,
      totalRawTensorBytes,
      alignedPayloadBytes,
      payloadSha256: payloadShaHex,
      zeroBitLossVerified: true,
    },
    researchCitations: familySpec.citations,
  };

  const preflightSchema = validateMoexManifestAgainstExpxSchema(manifest);
  if (!preflightSchema.valid) {
    throw new Error(`MOEX manifest failed EXPX-to-MOEX schema validation: ${preflightSchema.errors.join('; ')}`);
  }

  const manifestJsonBytes = TEXT_ENCODER.encode(JSON.stringify(manifest));
  const paddedHeaderAndManifest = alignUp64(MOEX_HEADER_BYTES + manifestJsonBytes.byteLength);
  const totalFileBytes = paddedHeaderAndManifest + alignedPayloadBytes;

  const out = new Uint8Array(totalFileBytes);
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);

  // Header bytes 0..7: Magic + version
  out.set(MOEX_MAGIC, 0);

  // Header bytes 8..11: Flags
  let flags = MOEX_FLAG_BIT_EXACT_RAW | MOEX_FLAG_ALIGNED_64B;
  if (extractedExperts.some((e) => e.tensors.some((t) => t.role === 'router_row' || t.role === 'mod_router_row'))) {
    flags |= MOEX_FLAG_INCLUDES_ROUTER;
  }
  if (extractedExperts.some((e) => e.tensors.some((t) => t.role.startsWith('shared_') || t.role.startsWith('lora_')))) {
    flags |= MOEX_FLAG_INCLUDES_SIDECARS;
  }
  dv.setUint32(8, flags, true);

  // Header bytes 12..15: Manifest JSON byte length
  dv.setUint32(12, manifestJsonBytes.byteLength, true);

  // Header bytes 16..23: Aligned payload byte length (uint64 LE)
  dv.setBigUint64(16, BigInt(alignedPayloadBytes), true);

  // Header bytes 24..31: Expert count + Tensor slice count
  dv.setUint32(24, extractedExperts.length, true);
  dv.setUint32(28, tensorSliceCount, true);

  // Header bytes 32..63: Raw 32-byte SHA-256 of the entire binary payload
  out.set(payloadShaRaw, 32);

  // Manifest JSON starting at byte 64, zero-padded to 64-byte alignment
  out.set(manifestJsonBytes, MOEX_HEADER_BYTES);

  // 64-byte aligned raw binary tensor payload
  out.set(payload, paddedHeaderAndManifest);

  const baseStem = model.fileName.replace(/\.[^.]+$/, '');
  const resolvedLayerIndex = extractedExperts[0].layerIndex;
  const expTag =
    extractedExperts.length === 1
      ? `L${resolvedLayerIndex}_E${extractedExperts[0].expertIndex}`
      : `L${resolvedLayerIndex}_${extractedExperts.length}E`;
  const fileName = `${baseStem}.${expTag}.${moeFamily}${MOEX_FILE_EXTENSION}`;

  return {
    bytes: out,
    fileName,
    manifest,
    rawByteLength: totalRawTensorBytes,
  };
}

function mapNativeChunkRole(chunk: Record<string, unknown>, chunkName: string): MoEXTensorRole {
  const l = chunkName.toLowerCase();
  const s = (k: string) => (typeof chunk[k] === 'string' ? (chunk[k] as string).toLowerCase() : '');
  const sem = s('semanticRole'), raw = s('role');
  if (s('kind') === 'scale' || raw === 'scale' || l.includes('scale')) return 'scale';
  if (sem === 'gate' || /^gate\.|\.w1\.|^w1\.weight_packed$/.test(l)) return 'ffn_gate';
  if (sem === 'up' || /^up\.|\.w3\.|^w3\.weight_packed$/.test(l)) return 'ffn_up';
  if (sem === 'down' || /^down\.|\.w2\.|^w2\.weight_packed$/.test(l)) return 'ffn_down';
  return raw === 'norm' || l.includes('norm') ? 'bias' : 'modality_proj';
}

async function parseNativeMoexV2Plus(
  bytes: Uint8Array,
  fileName: string,
  majorVer: 2 | 3 | 4 | 5 | 6 | 7,
): Promise<ParsedMoEXArchive> {
  const str = (v: unknown) => (typeof v === 'string' ? v : '');
  const obj = (v: unknown): Record<string, unknown> =>
    v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
  const intOr = (v: unknown, fallback: number) => (Number.isInteger(Number(v)) ? Number(v) : fallback);

  if (bytes.byteLength < MOEX_HEADER_BYTES + 1 || (bytes[5] | bytes[6] | bytes[7])) {
    moexErr(`invalid MOEX v${majorVer} header.`);
  }
  for (let i = 44; i < MOEX_HEADER_BYTES; i++) {
    if (bytes[i] !== 0) moexErr(`unsupported MOEX v${majorVer} header flags.`);
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const manifestLen = dv.getUint32(8, true);
  if (manifestLen === 0 || MOEX_HEADER_BYTES + manifestLen > bytes.byteLength) {
    moexErr(`MOEX v${majorVer} manifest length exceeds file size.`);
  }

  const headerManifestSha = bytesToHex(bytes.subarray(12, 44));

  const manifestSlice = bytes.subarray(MOEX_HEADER_BYTES, MOEX_HEADER_BYTES + manifestLen);
  const actualManifestSha = await sha256Hex(manifestSlice);

  let rawManifest: Record<string, unknown>;
  try {
    const parsed = JSON.parse(TEXT_DECODER.decode(manifestSlice)) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('object expected');
    rawManifest = parsed as Record<string, unknown>;
  } catch (err) {
    moexErr(`malformed MOEX v${majorVer} manifest (${err instanceof Error ? err.message : String(err)}).`);
  }

  const expectedSchema = `weightlab.moex/${majorVer}`;
  const declaredSchema = str(rawManifest!.schema);
  if (declaredSchema !== expectedSchema) moexErr(`expected "${expectedSchema}", got "${declaredSchema}".`);

  const rawChunks = rawManifest!.chunks;
  if (!Array.isArray(rawChunks) || rawChunks.length === 0) moexErr(`MOEX v${majorVer} has no chunks.`);

  const payloadOffsetInFile = MOEX_HEADER_BYTES + manifestLen;
  const payloadBytes = bytes.subarray(payloadOffsetInFile);

  const tensorEntries: MoEXTensorEntry[] = [];
  const corruptedTensors: string[] = [];
  let checkedTensors = 0, totalVerifiedBytes = 0, totalDeclaredBytes = 0, expectedCursor = 0;
  let contiguous = true;

  for (let i = 0; i < (rawChunks as unknown[]).length; i++) {
    const c = (rawChunks as unknown[])[i];
    if (!c || typeof c !== 'object' || Array.isArray(c)) moexErr(`malformed chunk ${i}.`);
    const rec = c as Record<string, unknown>;
    const roleStr = str(rec.role);
    const chunkName = roleStr.includes('.') ? roleStr : str(rec.name) || roleStr || `chunk_${i}`;
    const dtype = str(rec.dtype) || 'U8';
    const rawShape = rec.shape ?? rec.storedShape ?? rec.logicalShape;
    const logicalShape = Array.isArray(rawShape) ? rawShape.map(Number) : [];
    const offset = Number(rec.offset);
    const length = Number(rec.length);
    const declaredSha = str(rec.sha256).toLowerCase();

    checkedTensors++;
    if (
      !Number.isInteger(offset) ||
      !Number.isInteger(length) ||
      offset < 0 ||
      length <= 0 ||
      offset + length > payloadBytes.byteLength
    ) {
      corruptedTensors.push(chunkName);
      contiguous = false;
    } else {
      if (offset !== expectedCursor) contiguous = false;
      expectedCursor = offset + length;
      totalDeclaredBytes += length;
      const actualChunkSha = await sha256Hex(payloadBytes.subarray(offset, offset + length));
      if (!SHA256_HEX_RE.test(declaredSha) || actualChunkSha !== declaredSha) {
        corruptedTensors.push(chunkName);
      } else {
        totalVerifiedBytes += length;
      }
    }

    const spec = getDtypeSpecForName(dtype);
    const safeOffset = Number.isFinite(offset) ? offset : 0;
    tensorEntries.push({
      id: chunkName,
      role: mapNativeChunkRole(rec, chunkName),
      sourceTensorName: chunkName,
      dtype,
      logicalShape,
      ggufNe: logicalShapeToGgufNe(logicalShape),
      blockElements: spec?.blockElements ?? 1,
      bytesPerBlock: spec?.bytesPerBlock ?? 1,
      sourceByteOffset: safeOffset,
      payloadOffset: safeOffset,
      byteLength: Number.isFinite(length) ? length : 0,
      sha256: declaredSha,
      encoding: 'raw_quantized_exact',
    });
  }

  const payloadLengthExact = contiguous && totalDeclaredBytes === payloadBytes.byteLength;
  const manifestShaMatch = actualManifestSha === headerManifestSha;
  const actualPayloadSha = await sha256Hex(payloadBytes);

  const srcObj = obj(rawManifest!.source);
  const receiverObj = obj(rawManifest!.receiver);
  const operatorObj = obj(rawManifest!.operator);
  const profile = str(rawManifest!.profile) || str(srcObj.profile) || `native-moex-v${majorVer}`;
  const layerIndex = intOr(srcObj.layer, 0);
  const expertIndex = intOr(rawManifest!.slot, intOr(srcObj.slot, 0));
    const raw = (k: string) => Number(receiverObj[k]) || Number(srcObj[k]);
    const hiddenDim = raw('hidden') || Number(operatorObj.latentWidth) || Number(operatorObj.externalResidualWidth) || 0;
    const ffnDim = raw('intermediate') || Number(operatorObj.intermediateWidth) || 0;
  const topK = Number(srcObj.topK) || 1;
  const totalExpertsPerLayer =
    (Array.isArray(srcObj.expertIds) ? srcObj.expertIds.length : 0) ||
    (Array.isArray(srcObj.slots) ? srcObj.slots.length : 1);
  const sourceDtype = str(srcObj.precision) || str(srcObj.dtype) || tensorEntries[0]?.dtype || 'U8';
  const sourceModelFile = str(srcObj.checkpoint) || str(srcObj.repository) || fileName;

  const bitExactVerified = manifestShaMatch && corruptedTensors.length === 0 && checkedTensors > 0 && payloadLengthExact;
  const manifest: MoEXManifest = {
    format: 'MOEX',
    specVersion: `${majorVer}.0` as MoEXManifest['specVersion'],
    expxSchemaProfile: MOEX_EXPX_SCHEMA_PROFILE,
    fileExtension: MOEX_FILE_EXTENSION,
    losslessGuarantee: 'bit_exact_raw_bytes',
    alignmentBytes: 1,
    createdAt: '',
    sourceModel: {
      fileName: sourceModelFile,
      format: `MOEX v${majorVer}`,
      arch: profile,
      totalParams: tensorEntries.reduce((acc, t) => acc + computeElementCount(t.logicalShape), 0),
      layerCount: 1,
      hiddenDim,
      ffnDim,
      sourceLayoutStandard: 'safetensors_unstacked_qwen',
      gateTensorPattern: `model.layers.${layerIndex}.mlp.gate.weight`,
      expertTensorPattern: `native.moex.v${majorVer}`,
    },
    moeFamily: 'topk_token_choice',
    familyConfig: { routingMechanism: 'topk_softmax', topK, totalExpertsPerLayer },
    experts: [
      {
        layerIndex,
        expertIndex,
        label: `Native MOEX v${majorVer} · L${layerIndex} E${expertIndex}`,
        isSharedExpert: false,
        isDenseVirtualCluster: false,
        modifiedFromBase: false,
        statusNote: `Read-only MOEX v${majorVer} (${profile})`,
        sourceDtype,
        tensors: tensorEntries,
      },
    ],
    integrity: {
      algorithm: 'SHA-256',
      expertCount: 1,
      tensorSliceCount: tensorEntries.length,
      totalRawTensorBytes: totalDeclaredBytes,
      alignedPayloadBytes: payloadBytes.byteLength,
      payloadSha256: actualPayloadSha,
      zeroBitLossVerified: manifestShaMatch && corruptedTensors.length === 0 && payloadLengthExact,
    },
    researchCitations: [],
  };

  const checks: MoEXVerificationCheck[] = [
    { id: 'header_magic', label: `MOEX v${majorVer} Header`, passed: true, detail: `${manifestLen}B manifest, offset ${payloadOffsetInFile}B (read-only)` },
    { id: 'manifest_sha256', label: 'Manifest SHA-256', passed: manifestShaMatch, detail: manifestShaMatch ? actualManifestSha.slice(0, 16) : `${headerManifestSha.slice(0, 12)} != ${actualManifestSha.slice(0, 12)}` },
    { id: 'per_tensor_sha256', label: 'Chunk SHA-256', passed: corruptedTensors.length === 0 && checkedTensors > 0 && payloadLengthExact, detail: `${checkedTensors - corruptedTensors.length}/${checkedTensors} ok (${totalVerifiedBytes}B)` },
    { id: 'native_schema_contract', label: `MOEX v${majorVer} Schema`, passed: declaredSchema === expectedSchema, detail: `${declaredSchema} · ${profile}` },
  ];

  return {
    fileName,
    fileSize: bytes.byteLength,
    flags: 0,
    manifest,
    payloadOffsetInFile,
    payloadBytes,
    verification: {
      valid: bitExactVerified && declaredSchema === expectedSchema,
      bitExactVerified,
      schemaValid: declaredSchema === expectedSchema,
      schemaErrors: [],
      expxSchemaProfile: declaredSchema,
      corruptedTensors,
      checkedTensors,
      totalVerifiedBytes,
      payloadSha256Match: manifestShaMatch,
      alignmentValid: payloadLengthExact,
      checks,
    },
    nativeFormat: {
      version: majorVer,
      schema: declaredSchema,
      profile,
      manifestSha256: actualManifestSha,
      readOnly: true,
      rawManifest: rawManifest!,
    },
    getTensorBytes: (entry: MoEXTensorEntry) =>
      payloadBytes.slice(entry.payloadOffset, entry.payloadOffset + entry.byteLength),
  };
}

/**
 * Parses and cryptographically verifies any `.moex` archive, checking magic header,
 * 64-byte alignment (v1) or native 64-byte manifest SHA-256 (v2-v7), full payload SHA-256,
 * and every single extracted tensor's SHA-256 to guarantee 100% bit-exact lossless integrity.
 */
export async function parseMoex(bytes: Uint8Array, fileName = 'extracted.moex'): Promise<ParsedMoEXArchive> {
  if (bytes.byteLength < MOEX_HEADER_BYTES) moexErr('truncated header (< 64 bytes).');
  for (let i = 0; i < 4; i++) {
    if (bytes[i] !== MOEX_MAGIC[i]) moexErr('magic signature mismatch (expected "MOEX").');
  }
  const majorVer = bytes[4];
  if (majorVer >= 2 && majorVer <= 7) {
    return parseNativeMoexV2Plus(bytes, fileName, majorVer as 2 | 3 | 4 | 5 | 6 | 7);
  }
  if (majorVer !== 1) {
    throw new Error(`Unsupported .moex specification version ${majorVer}.`);
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const flags = dv.getUint32(8, true);
  const manifestLen = dv.getUint32(12, true);
  const declaredPayloadLen = Number(dv.getBigUint64(16, true));
  const headerExpertCount = dv.getUint32(24, true);
  const headerTensorCount = dv.getUint32(28, true);
  const headerPayloadSha = bytesToHex(bytes.subarray(32, 64));

  if (manifestLen === 0 || MOEX_HEADER_BYTES + manifestLen > bytes.byteLength) {
    moexErr('manifest byte length exceeds file size.');
  }

  const payloadOffsetInFile = alignUp64(MOEX_HEADER_BYTES + manifestLen);
  if (declaredPayloadLen < 0 || payloadOffsetInFile + declaredPayloadLen > bytes.byteLength) {
    moexErr('payload length exceeds file size.');
  }

  let manifest!: MoEXManifest;
  try {
    const manifestRaw = TEXT_DECODER.decode(bytes.subarray(MOEX_HEADER_BYTES, MOEX_HEADER_BYTES + manifestLen));
    manifest = JSON.parse(manifestRaw) as MoEXManifest;
  } catch (err) {
    moexErr(`malformed JSON manifest (${err instanceof Error ? err.message : String(err)}).`);
  }

  if (!manifest! || typeof manifest! !== 'object' || !Array.isArray(manifest!.experts) || !manifest!.integrity) {
    moexErr('manifest missing required experts or integrity fields.');
  }

  const payloadBytes = bytes.subarray(payloadOffsetInFile, payloadOffsetInFile + declaredPayloadLen);

  // Full cryptographic verification
  const checks: MoEXVerificationCheck[] = [];
  const actualPayloadSha = await sha256Hex(payloadBytes);
  const payloadSha256Match =
    actualPayloadSha === headerPayloadSha &&
    actualPayloadSha === manifest.integrity.payloadSha256 &&
    manifest.integrity.alignedPayloadBytes === payloadBytes.byteLength;

  checks.push({
    id: 'header_magic',
    label: 'MOEX v1 Header & Alignment',
    passed: payloadOffsetInFile % MOEX_ALIGNMENT === 0,
    detail: `Magic MOEX v1 · payload offset ${payloadOffsetInFile}B (64B aligned)`,
  });

  checks.push({
    id: 'payload_sha256',
    label: 'Full Binary Payload SHA-256',
    passed: payloadSha256Match,
    detail: payloadSha256Match
      ? `Verified ${actualPayloadSha.slice(0, 16)}… (${payloadBytes.byteLength.toLocaleString()} B)`
      : `Mismatch: header ${headerPayloadSha.slice(0, 12)}… vs computed ${actualPayloadSha.slice(0, 12)}…`,
  });

  let alignmentValid = payloadOffsetInFile % MOEX_ALIGNMENT === 0;
  let checkedTensors = 0;
  let totalVerifiedBytes = 0;
  const corruptedTensors: string[] = [];

  for (const exp of manifest.experts) {
    if (!Array.isArray(exp.tensors)) continue;
    for (const t of exp.tensors) {
      checkedTensors++;
      if (t.payloadOffset % MOEX_ALIGNMENT !== 0) {
        alignmentValid = false;
      }
      if (t.payloadOffset < 0 || t.byteLength <= 0 || t.payloadOffset + t.byteLength > payloadBytes.byteLength) {
        corruptedTensors.push(t.id);
        continue;
      }
      const slice = payloadBytes.subarray(t.payloadOffset, t.payloadOffset + t.byteLength);
      const tSha = await sha256Hex(slice);
      if (tSha !== t.sha256) {
        corruptedTensors.push(t.id);
      } else {
        totalVerifiedBytes += slice.byteLength;
      }
    }
  }

  const headerCountsMatch =
    headerExpertCount === manifest.experts.length && headerTensorCount === checkedTensors;

  checks.push({
    id: 'per_tensor_sha256',
    label: 'Per-Tensor Bit-Exact SHA-256',
    passed: corruptedTensors.length === 0 && checkedTensors > 0 && headerCountsMatch,
    detail:
      corruptedTensors.length === 0 && headerCountsMatch
        ? `${checkedTensors}/${checkedTensors} tensors verified · 0 bits lost`
        : !headerCountsMatch
          ? `Header count mismatch (${headerExpertCount}E/${headerTensorCount}T vs manifest ${manifest.experts.length}E/${checkedTensors}T)`
          : `${corruptedTensors.length} corrupted tensor(s): ${corruptedTensors.slice(0, 3).join(', ')}`,
  });

  const schemaValidation = validateMoexManifestAgainstExpxSchema(manifest);
  checks.push({
    id: 'expx_schema_conformance',
    label: 'EXPX→MOEX JSON Schema (Draft 2020-12)',
    passed: schemaValidation.valid,
    detail: schemaValidation.valid
      ? `${schemaValidation.profile} · ${schemaValidation.checkedFields} fields verified (.moex only)`
      : `Schema violation: ${schemaValidation.errors.slice(0, 2).join('; ')}`,
  });

  const bitExactVerified =
    payloadSha256Match && corruptedTensors.length === 0 && alignmentValid && headerCountsMatch;
  const verification: MoEXVerificationReport = {
    valid: bitExactVerified && schemaValidation.valid,
    bitExactVerified,
    schemaValid: schemaValidation.valid,
    schemaErrors: schemaValidation.errors,
    expxSchemaProfile: manifest.expxSchemaProfile ?? MOEX_EXPX_SCHEMA_PROFILE,
    corruptedTensors,
    checkedTensors,
    totalVerifiedBytes,
    payloadSha256Match,
    alignmentValid,
    checks,
  };

  return {
    fileName,
    fileSize: bytes.byteLength,
    flags,
    manifest,
    payloadOffsetInFile,
    payloadBytes,
    verification,
    getTensorBytes: (entry: MoEXTensorEntry) =>
      payloadBytes.slice(entry.payloadOffset, entry.payloadOffset + entry.byteLength),
  };
}

function shapeEquals(a: readonly number[] | undefined, b: readonly number[] | undefined): boolean {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function hasValidTensorLayoutFingerprint(entry: MoEXTensorEntry): boolean {
  if (!isSha(entry.fingerprint)) {
    return false;
  }
  const lf = entry.layoutFingerprint;
  if (!lf) return false;
  if (lf.dtype !== entry.dtype || lf.byteLength !== entry.byteLength) return false;
  if (!shapeEquals(lf.logicalShape, entry.logicalShape)) return false;
  return computeLayoutDigestHex(lf) === entry.fingerprint;
}

/**
 * Evaluates whether an extracted `.moex` expert satisfies verified transfer preflight
 * evidence for 0-bit-loss staging into a target MoE layer slot.
 *
 * - Native MOEX v2–v7 archives are strictly read-only in the browser and never stageable.
 * - MOEX v1 archives require cryptographic integrity, manifest membership, exact target layer
 *   presence, Gate/Up/Down dtype/byte-length/axis parity, layout fingerprint verification,
 *   source checkpoint/architecture identity, topology parity, and router witness parity.
 * - Archives with matching byte layout that lack transfer preflight evidence return
 *   `layout_match_unverified` with `bitExactPossible: false` and the exact missing evidence.
 */
export function checkMoexInjectionCompatibility(
  archive: ParsedMoEXArchive,
  expertRecord: MoEXExtractedExpertRecord,
  targetMoE: MoEArchitectureInfo | null,
  targetLayerIndex: number,
): MoEXInjectionCompatibility {
  const sourceHiddenDim = archive.manifest.sourceModel.hiddenDim;
  const sourceDtype = expertRecord.sourceDtype;
  const reject = (
    mode: MoEXInjectionCompatibility['mode'],
    reason: string,
    id: MoEXInjectionCompatibility['preflight']['checks'][number]['id'],
    label: string,
    missing: string,
    targetHiddenDim = 0,
    targetDtype = 'N/A',
    matchedTensorCount = 0,
  ): MoEXInjectionCompatibility => ({
    mode,
    bitExactPossible: false,
    reason,
    matchedTensorCount,
    sourceHiddenDim,
    targetHiddenDim,
    sourceDtype,
    targetDtype,
    preflight: {
      verified: false,
      checks: [{ id, label, passed: false, detail: missing }],
      missingEvidence: [missing],
    },
  });

  const nativeVersion =
    archive.nativeFormat?.version ??
    (archive.manifest.specVersion !== '1.0'
      ? Number.parseInt(String(archive.manifest.specVersion), 10)
      : null);
  if (
    archive.nativeFormat?.readOnly ||
    archive.nativeFormat?.rawManifest?.canStage === false ||
    archive.manifest.specVersion !== '1.0'
  ) {
    const versionLabel =
      nativeVersion !== null && Number.isFinite(nativeVersion)
        ? `v${nativeVersion}`
        : String(archive.manifest.specVersion);
    return reject(
      'read_only_native',
      `Native MOEX ${versionLabel} archives are strictly read-only in the browser and cannot be staged into a target model.`,
      'native_read_only_guard',
      'Browser MOEX v1 Contract',
      `Native MOEX ${versionLabel} archives are read-only in the browser`,
    );
  }

  const archiveVerified =
    archive.verification.valid &&
    archive.verification.bitExactVerified &&
    archive.verification.schemaValid &&
    archive.manifest.experts.includes(expertRecord);
  if (!archiveVerified) {
    return reject(
      'incompatible',
      'Archive verification failed or the selected expert is not in its verified manifest.',
      'archive_integrity',
      'Archive Integrity & Manifest Membership',
      'Verified MOEX v1 SHA-256 / EXPX manifest integrity and listed expert membership',
    );
  }
  if (!targetMoE || targetMoE.layers.length === 0) {
    return reject(
      'incompatible',
      'Active model is not a routed MoE model; load a MoE checkpoint (e.g., Qwen4-35B-A3B NVFP4) to inject.',
      'target_layer_witness',
      'Target MoE Layer Witness',
      'Routed MoE target checkpoint',
    );
  }

  const targetLayer = targetMoE.layers.find((l) => l.layerIndex === targetLayerIndex);
  if (!targetLayer) {
    return reject(
      'incompatible',
      `Target layer blk.${targetLayerIndex} is not present in the active model; no fallback layer is selected.`,
      'target_layer_witness',
      'Target MoE Layer Witness',
      `Target layer blk.${targetLayerIndex} in active model`,
    );
  }

  const targetHiddenDim = targetLayer.expertGateShape[1] ?? 0;
  const targetDtype = targetLayer.dtype;

  const gateEntry = expertRecord.tensors.find((t) => t.role === 'ffn_gate');
  const upEntry = expertRecord.tensors.find((t) => t.role === 'ffn_up');
  const downEntry = expertRecord.tensors.find((t) => t.role === 'ffn_down');
  const routerEntry = expertRecord.tensors.find(
    (t) => t.role === 'router_row' || t.role === 'mod_router_row',
  );

  if (!gateEntry || !upEntry || !downEntry) {
    return reject(
      'incompatible',
      'Archive does not contain a complete Gate/Up/Down expert triplet.',
      'tensor_axes_and_fingerprints',
      'Projection Triplet & Fingerprints',
      'Complete Gate/Up/Down expert projection triplet',
      targetHiddenDim,
      targetDtype,
    );
  }

  let matched = 0;
  for (const [proj, entry] of [
    ['gate', gateEntry],
    ['up', upEntry],
    ['down', downEntry],
  ] as const) {
    const res = resolveMoEProjectionTensor(targetLayer, proj, 0);
    if (!res) continue;
    const byteLen = res.isPacked
      ? getExpertSliceByteRange(res.tensor, 0, targetLayer.expertCount).byteLength
      : res.tensor.byteLength;
    if (entry.dtype === res.tensor.dtype && entry.byteLength === byteLen) matched++;
  }

  if (matched < 3 || sourceHiddenDim !== targetHiddenDim) {
    return reject(
      'cross_arch_subspace_required',
      `Width or byte-layout differs (${sourceHiddenDim}d ${sourceDtype} → ${targetHiddenDim}d ${targetDtype}); direct raw splice is blocked without a verified transfer map.`,
      'tensor_axes_and_fingerprints',
      'Projection Layout & Width Parity',
      `Matching hidden width & projection byte layout (${sourceHiddenDim}d ${sourceDtype} → ${targetHiddenDim}d ${targetDtype})`,
      targetHiddenDim,
      targetDtype,
      matched,
    );
  }

  const checks: MoEXTransferPreflightCheck[] = [];
  const missingEvidence: string[] = [];
  const addCheck = (
    id: MoEXTransferPreflightCheck['id'],
    label: string,
    passed: boolean,
    detail: string,
    miss?: string,
  ) => {
    checks.push({ id, label, passed, detail });
    if (!passed && miss) missingEvidence.push(miss);
  };

  addCheck('archive_integrity', 'Archive Integrity & Manifest', true, `SHA-256 bit-exact · ${archive.verification.checkedTensors} tensor(s) · EXPX v1 valid`);

  const sourceIdentityPassed =
    archive.manifest.sourceModel.fileName === targetMoE.modelFileName &&
    archive.manifest.sourceModel.arch === targetMoE.arch &&
    !expertRecord.isDenseVirtualCluster;
  const sourceIdentityDetail = sourceIdentityPassed
    ? `Matched ${targetMoE.modelFileName} (${targetMoE.arch})`
    : expertRecord.isDenseVirtualCluster
      ? 'Dense virtual cluster has no native MoE source identity witness'
      : `Source "${archive.manifest.sourceModel.fileName}" (${archive.manifest.sourceModel.arch}) ≠ target "${targetMoE.modelFileName}" (${targetMoE.arch})`;
  addCheck('source_identity', 'Source Checkpoint Identity', sourceIdentityPassed, sourceIdentityDetail, `source identity (${sourceIdentityDetail})`);

  const axesMatch =
    shapeEquals(gateEntry.logicalShape, targetLayer.expertGateShape) &&
    shapeEquals(upEntry.logicalShape, targetLayer.expertUpShape) &&
    shapeEquals(downEntry.logicalShape, targetLayer.expertDownShape);
  const axesAndFpPassed =
    axesMatch &&
    hasValidTensorLayoutFingerprint(gateEntry) &&
    hasValidTensorLayoutFingerprint(upEntry) &&
    hasValidTensorLayoutFingerprint(downEntry);
  const axesAndFpDetail = axesAndFpPassed
    ? `Gate/Up/Down axes & layout fingerprints verified (${targetDtype})`
    : !axesMatch
      ? 'Gate/Up/Down logical tensor axes do not match target layer shapes'
      : 'Missing or unverified Gate/Up/Down layout fingerprints';
  addCheck('tensor_axes_and_fingerprints', 'Tensor Axes & Layout Fingerprints', axesAndFpPassed, axesAndFpDetail, axesAndFpDetail.toLowerCase());

  const topologyPassed =
    archive.manifest.sourceModel.layerCount === targetMoE.layerCount &&
    archive.manifest.familyConfig.totalExpertsPerLayer === targetLayer.expertCount &&
    archive.manifest.familyConfig.topK === targetLayer.expertsUsed;
  const topologyDetail = topologyPassed
    ? `${targetMoE.layerCount} layers · ${targetLayer.expertCount} experts/layer · top-${targetLayer.expertsUsed}`
    : `Archive (${archive.manifest.sourceModel.layerCount}L, ${archive.manifest.familyConfig.totalExpertsPerLayer}E, top-${archive.manifest.familyConfig.topK}) ≠ target (${targetMoE.layerCount}L, ${targetLayer.expertCount}E, top-${targetLayer.expertsUsed})`;
  addCheck('topology_witness', 'MoE Topology Witness', topologyPassed, topologyDetail, `topology parity (${topologyDetail})`);

  let routerPassed = true;
  let routerDetail = 'Target layer has no router tensor to bind';
  if (targetLayer.routerTensor) {
    const expectedRouterRowBytes = Math.floor(
      targetLayer.routerTensor.byteLength / Math.max(1, targetLayer.expertCount),
    );
    if (!routerEntry) {
      routerPassed = false;
      routerDetail = 'Archive omits router row witness for routed target layer';
    } else if (
      routerEntry.dtype !== targetLayer.routerTensor.dtype ||
      routerEntry.byteLength !== expectedRouterRowBytes
    ) {
      routerPassed = false;
      routerDetail = `Router row (${routerEntry.dtype}, ${routerEntry.byteLength}B) ≠ target (${targetLayer.routerTensor.dtype}, ${expectedRouterRowBytes}B)`;
    } else if (!hasValidTensorLayoutFingerprint(routerEntry)) {
      routerPassed = false;
      routerDetail = 'Router row is missing a valid layout fingerprint';
    } else {
      routerDetail = `Router row verified (${routerEntry.dtype}, ${routerEntry.byteLength}B)`;
    }
  }
  addCheck('router_policy_witness', 'Router Policy Witness', routerPassed, routerDetail, `router witness (${routerDetail})`);

  const verified = missingEvidence.length === 0;
  return {
    mode: verified ? 'lossless_direct_splice' : 'layout_match_unverified',
    bitExactPossible: verified,
    reason: verified
      ? `Verified MOEX v1 transfer preflight passed (${targetDtype} Gate/Up/Down, source identity, axes/fingerprints, topology & router witness) — ready for 0-bit-loss binary staging.`
      : `Gate/Up/Down byte-length and dtype match (${targetDtype}), but transfer preflight is unverified — missing: ${missingEvidence.join('; ')}. Staging blocked.`,
    matchedTensorCount: 3,
    sourceHiddenDim,
    targetHiddenDim,
    sourceDtype,
    targetDtype,
    preflight: { verified, checks, missingEvidence: verified ? [] : missingEvidence },
  };
}

/**
 * Wraps a parsed `.moex` archive as a first-class inspectable `UnifiedModel` so users can open
 * any `.moex` file directly inside WeightLab Studio (3D view, Heatmap, Bit/Block Inspector, Distribution).
 */
export function moexArchiveToUnifiedModel(archive: ParsedMoEXArchive): UnifiedModel {
  const { manifest, payloadBytes, payloadOffsetInFile, fileName, fileSize } = archive;
  const familySpec = getMoEFamilySpec(manifest.moeFamily);

  const sliceSource: ByteSliceSource = {
    name: fileName,
    size: fileSize,
    async readSlice(start: number, end: number): Promise<Uint8Array> {
      const relS = Math.max(0, start - payloadOffsetInFile);
      const relE = Math.min(payloadBytes.byteLength, Math.max(relS, end - payloadOffsetInFile));
      return payloadBytes.slice(relS, relE);
    },
  };

  const isNativeReadOnly = Boolean(archive.nativeFormat?.readOnly);
  const nativeVer = archive.nativeFormat?.version;
  const md = (
    k: string,
    value: string | number | boolean,
    valueType: MetadataEntry['valueType'] = 'STRING',
  ): MetadataEntry => ({ key: `moex.${k}`, valueType, value });
  const metadata: MetadataEntry[] = [
    md('spec_version', manifest.specVersion),
    md('lossless_guarantee', manifest.losslessGuarantee),
    md('family', `${familySpec.name} (${manifest.moeFamily})`),
    md('routing_mechanism', manifest.familyConfig.routingMechanism),
    md('source_model', manifest.sourceModel.fileName),
    md('source_arch', manifest.sourceModel.arch),
    md('extracted_experts', manifest.integrity.expertCount, 'UINT32'),
    md('top_k', manifest.familyConfig.topK, 'UINT32'),
    md('experts_per_layer', manifest.familyConfig.totalExpertsPerLayer, 'UINT32'),
    md('payload_sha256', manifest.integrity.payloadSha256),
    md('verified_bit_exact', archive.verification.bitExactVerified, 'BOOL'),
    ...(archive.nativeFormat
      ? [
          md('native_schema', archive.nativeFormat.schema),
          md('native_profile', archive.nativeFormat.profile),
          md('manifest_sha256', archive.nativeFormat.manifestSha256),
          md('read_only', true, 'BOOL'),
        ]
      : []),
  ];

  const tensors: TensorRecord[] = [];
  const byteMapSegments: ByteMapSegment[] = [
    {
      id: 'moex-header',
      label: nativeVer ? `MOEX v${nativeVer} Native Header (64B)` : 'MOEX v1 Header (64B)',
      kind: 'header',
      byteOffset: 0,
      byteLength: MOEX_HEADER_BYTES,
    },
    {
      id: 'moex-manifest',
      label: `MOEX Manifest JSON (${manifest.experts.length}E)`,
      kind: 'metadata',
      byteOffset: MOEX_HEADER_BYTES,
      byteLength: Math.max(0, payloadOffsetInFile - MOEX_HEADER_BYTES),
    },
  ];

  let totalParams = 0;
  for (const exp of manifest.experts) {
    for (const entry of exp.tensors) {
      const elemCount = computeElementCount(entry.logicalShape);
      totalParams += elemCount;
      const rawSlice = archive.getTensorBytes(entry);
      const inferred = inferTensorLayerAndRole(entry.sourceTensorName);

      tensors.push({
        name: entry.id,
        dtype: entry.dtype,
        ggmlTypeId: entry.ggmlTypeId,
        physicalShape: entry.ggufNe.length ? entry.ggufNe : ggufNeToLogicalShape(entry.logicalShape),
        logicalShape: entry.logicalShape,
        elementCount: elemCount,
        byteOffset: payloadOffsetInFile + entry.payloadOffset,
        relativeOffset: entry.payloadOffset,
        byteLength: entry.byteLength,
        layerIndex: exp.layerIndex,
        role: entry.role || inferred.role,
        group: `blk.${exp.layerIndex} · E${exp.expertIndex}`,
        isRawOnly: false,
        rawBytes: rawSlice,
        source: sliceSource,
        previewBytes: rawSlice.subarray(0, Math.min(rawSlice.byteLength, 256)),
      });

      byteMapSegments.push({
        id: `moex-tensor-${entry.id}`,
        label: entry.id,
        kind: 'tensor',
        byteOffset: payloadOffsetInFile + entry.payloadOffset,
        byteLength: entry.byteLength,
        tensorName: entry.id,
        dtype: entry.dtype,
      });
    }
  }

  return {
    id: `moex_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    fileName,
    format: 'moex',
    formatVersion: nativeVer
      ? `MOEX v${nativeVer} (Native Read-Only)`
      : `MOEX v${manifest.specVersion} (${familySpec.shortLabel})`,
    byteSize: fileSize,
    arch: `${manifest.sourceModel.arch} · ${manifest.moeFamily}`,
    alignment: isNativeReadOnly ? 1 : MOEX_ALIGNMENT,
    endianness: 'le',
    isReadOnly: isNativeReadOnly,
    warnings: archive.verification.bitExactVerified
      ? []
      : ['MOEX SHA-256 verification detected payload corruption.'],
    layoutFlags: nativeVer
      ? [`MOEX_V${nativeVer}`, 'NATIVE_READ_ONLY', '0_BIT_LOSS']
      : ['MOEX_V1', '64B_ALIGNED', '0_BIT_LOSS', manifest.moeFamily.toUpperCase()],
    metadata,
    tensors,
    byteMapSegments,
    graph: {
      nodes: [],
      edges: [],
    },
    totalParams,
    isDiskBacked: false,
    dataSectionOffset: payloadOffsetInFile,
  };
}
