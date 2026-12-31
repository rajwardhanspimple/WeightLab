import {
  gatherTransposedRouterColumn,
  getExpertSliceByteRange,
  inspectCrossArchDonorModel,
  MoEArchitectureInfo,
  MoEExpertStatus,
  readExpertProjectionBytes,
  readFullTensorBytes,
  resolveMoEProjectionTensor,
  runWithConcurrency,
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

/**
 * Detects the canonical GGUF or SafeTensors MoE tensor layout & indexing convention
 * of a loaded model for lossless extraction provenance.
 */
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

  if (isGguf && names.some((n) => n.includes('ffn_gate_up_exps'))) {
    return {
      standard: 'gguf_fused_gate_up_3d',
      gateTensorPattern: 'blk.{N}.ffn_gate_inp.weight',
      expertTensorPattern: 'blk.{N}.ffn_gate_up_exps.weight + blk.{N}.ffn_down_exps.weight',
    };
  }
  if (isGguf && (moeArch?.layers.length || names.some((n) => n.includes('ffn_gate_exps')))) {
    return {
      standard: 'gguf_packed_3d',
      gateTensorPattern: 'blk.{N}.ffn_gate_inp.weight',
      expertTensorPattern: 'blk.{N}.ffn_{gate,up,down}_exps.weight',
    };
  }
  if (names.some((n) => n.includes('block_sparse_moe.experts.'))) {
    return {
      standard: 'safetensors_unstacked_mixtral',
      gateTensorPattern: 'model.layers.{i}.block_sparse_moe.gate.weight',
      expertTensorPattern: 'model.layers.{i}.block_sparse_moe.experts.{j}.{w1,w3,w2}.weight',
    };
  }
  if (
    names.some((n) => n.includes('shared_experts.') || n.includes('e_score_correction_bias'))
  ) {
    return {
      standard: 'safetensors_unstacked_deepseek',
      gateTensorPattern: 'model.layers.{i}.mlp.gate.weight (+ e_score_correction_bias)',
      expertTensorPattern: 'model.layers.{i}.mlp.experts.{j}.{gate_proj,up_proj,down_proj}.weight',
    };
  }
  if (names.some((n) => n.includes('mlp.experts.') && n.includes('gate_proj'))) {
    return {
      standard: 'safetensors_unstacked_qwen',
      gateTensorPattern: 'model.layers.{i}.mlp.gate.weight',
      expertTensorPattern: 'model.layers.{i}.mlp.experts.{j}.{gate_proj,up_proj,down_proj}.weight',
    };
  }
  if (names.some((n) => n.includes('experts.gate_up_proj'))) {
    return {
      standard: 'safetensors_fused_3d',
      gateTensorPattern: 'model.layers.{i}.feed_forward.router.weight',
      expertTensorPattern: 'model.layers.{i}.feed_forward.experts.{gate_up_proj,down_proj}',
    };
  }
  return {
    standard: 'dense_virtual_cluster',
    gateTensorPattern: 'virtual_swiglu_cluster_partition',
    expertTensorPattern: isGguf
      ? 'blk.{N}.ffn_{gate,up,down}.weight (virtual cluster slices)'
      : 'model.layers.{i}.mlp.{gate_proj,up_proj,down_proj}.weight (virtual cluster slices)',
  };
}

const VALID_SOURCE_FORMATS = new Set(['gguf', 'safetensors', 'onnx', 'npy', 'wmap', 'moex']);
const VALID_ROUTING_MECHANISMS = new Set([
  'softmax_all',
  'topk_softmax',
  'topk_sigmoid',
  'expert_choice_topk',
  'soft_slot_ot',
  'dirichlet_gumbel',
  'fine_grained_shared',
  'mod_token_skip',
  'hierarchical_task_token',
  'modality_aware',
]);
const VALID_TENSOR_ROLES = new Set([
  'ffn_gate',
  'ffn_up',
  'ffn_down',
  'ffn_gate_up_fused',
  'router_row',
  'router_bias',
  'shared_gate',
  'shared_up',
  'shared_down',
  'shared_router_gate',
  'lora_a',
  'lora_b',
  'mod_router_row',
  'modality_proj',
  'bias',
  'scale',
  'quant_scale_sidecar',
  'soft_slot_phi',
  'hierarchical_coarse_router',
]);

const ROOT_ALLOWED_KEYS = new Set<string>([...MOEX_EXPX_JSON_SCHEMA.required, 'researchCitations']);
const SOURCE_MODEL_ALLOWED_KEYS = new Set<string>(MOEX_EXPX_JSON_SCHEMA.properties.sourceModel.required);
const EXPERT_ALLOWED_KEYS = new Set<string>([
  ...MOEX_EXPX_JSON_SCHEMA.properties.experts.items.required,
  'statusNote',
  'routerSaliency',
]);
const TENSOR_ALLOWED_KEYS = new Set([
  'id',
  'role',
  'sourceTensorName',
  'dtype',
  'ggmlTypeId',
  'encoding',
  'scaleTensorId',
  'logicalShape',
  'ggufNe',
  'blockElements',
  'bytesPerBlock',
  'payloadOffset',
  'byteLength',
  'sourceByteOffset',
  'sha256',
  'fingerprint',
  'layoutFingerprint',
]);
const LAYOUT_FINGERPRINT_ALLOWED_KEYS = new Set([
  'tensorName',
  'archRole',
  'logicalShape',
  'storageOrder',
  'dtype',
  'quantizationScheme',
  'blockShape',
  'scaleLayout',
  'transposeState',
  'byteLength',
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

  const isRec = (v: unknown): v is Record<string, unknown> => Boolean(v && typeof v === 'object' && !Array.isArray(v));
  const isStr = (v: unknown): v is string => typeof v === 'string' && v.length > 0;
  const isInt = (v: unknown, min: number): v is number => typeof v === 'number' && Number.isInteger(v) && v >= min;
  const isPosIntArr = (v: unknown): v is number[] => Array.isArray(v) && v.length >= 1 && v.every((d) => isInt(d, 1));

  if (!isRec(manifest)) {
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
  const checkNoExtraKeys = (obj: Record<string, unknown>, allowed: Set<string>, pathLabel: string) => {
    for (const key of Object.keys(obj)) {
      check(allowed.has(key), `${pathLabel} contains disallowed additional property "${key}".`);
    }
  };
  const reqStr = (obj: Record<string, unknown>, k: string, p: string) => check(isStr(obj[k]), `${p}.${k} is required.`);
  const reqInt = (obj: Record<string, unknown>, k: string, min: number, p: string) =>
    check(isInt(obj[k], min), `${p}.${k} must be an integer >= ${min}.`);
  const reqMin = (obj: Record<string, unknown>, k: string, min: number, p: string) => {
    const ok = isInt(obj[k], min);
    check(ok, `${p}.${k} must be >= ${min}.`);
    return ok;
  };
  const reqBool = (obj: Record<string, unknown>, k: string, p: string) =>
    check(typeof obj[k] === 'boolean', `${p}.${k} must be boolean.`);

  checkNoExtraKeys(m, ROOT_ALLOWED_KEYS, 'manifest');
  check(m.format === 'MOEX', `format must equal "MOEX" (got ${String(m.format)}).`);
  check(m.specVersion === '1.0', `specVersion must equal "1.0" (got ${String(m.specVersion)}).`);
  check(
    m.expxSchemaProfile === MOEX_EXPX_SCHEMA_PROFILE,
    `expxSchemaProfile must equal "${MOEX_EXPX_SCHEMA_PROFILE}" (got ${String(m.expxSchemaProfile)}).`,
  );
  check(
    m.fileExtension === '.moex',
    `fileExtension must equal ".moex" only — standalone .expx containers are disallowed (got ${String(m.fileExtension)}).`,
  );
  check(
    m.losslessGuarantee === 'bit_exact_raw_bytes',
    `losslessGuarantee must equal "bit_exact_raw_bytes" (got ${String(m.losslessGuarantee)}).`,
  );
  check(m.alignmentBytes === MOEX_ALIGNMENT, `alignmentBytes must equal ${MOEX_ALIGNMENT}.`);
  check(typeof m.createdAt === 'string' && !Number.isNaN(Date.parse(m.createdAt)), 'createdAt must be an ISO-8601 timestamp.');
  check(typeof m.moeFamily === 'string' && VALID_MOE_FAMILIES.has(m.moeFamily), `Invalid moeFamily "${String(m.moeFamily)}".`);

  // SourceModelHeader
  const sm = m.sourceModel;
  check(isRec(sm), 'sourceModel header is required.');
  if (isRec(sm)) {
    checkNoExtraKeys(sm, SOURCE_MODEL_ALLOWED_KEYS, 'sourceModel');
    reqStr(sm, 'fileName', 'sourceModel');
    check(
      typeof sm.format === 'string' && VALID_SOURCE_FORMATS.has(sm.format),
      `sourceModel.format must be a valid format enum (got "${String(sm.format)}").`,
    );
    reqStr(sm, 'arch', 'sourceModel');
    reqInt(sm, 'totalParams', 0, 'sourceModel');
    reqInt(sm, 'layerCount', 1, 'sourceModel');
    reqInt(sm, 'hiddenDim', 1, 'sourceModel');
    reqInt(sm, 'ffnDim', 1, 'sourceModel');
    check(
      typeof sm.sourceLayoutStandard === 'string' && VALID_LAYOUT_STANDARDS.has(sm.sourceLayoutStandard),
      `sourceModel.sourceLayoutStandard is invalid ("${String(sm.sourceLayoutStandard)}").`,
    );
    reqStr(sm, 'gateTensorPattern', 'sourceModel');
    reqStr(sm, 'expertTensorPattern', 'sourceModel');
  }

  // FamilyConfig (additionalProperties: true per schema, but required fields + enum validated)
  const fc = m.familyConfig;
  check(isRec(fc), 'familyConfig is required.');
  if (isRec(fc)) {
    check(
      typeof fc.routingMechanism === 'string' && VALID_ROUTING_MECHANISMS.has(fc.routingMechanism),
      `familyConfig.routingMechanism is invalid ("${String(fc.routingMechanism)}").`,
    );
    reqInt(fc, 'topK', 1, 'familyConfig');
    reqInt(fc, 'totalExpertsPerLayer', 1, 'familyConfig');
  }

  // Optional researchCitations
  if (m.researchCitations !== undefined) {
    check(Array.isArray(m.researchCitations), 'researchCitations must be an array.');
    if (Array.isArray(m.researchCitations)) {
      for (let c = 0; c < m.researchCitations.length; c++) {
        const cit = m.researchCitations[c];
        const cp = `researchCitations[${c}]`;
        check(isRec(cit), `${cp} must be an object.`);
        if (isRec(cit)) {
          checkNoExtraKeys(cit, CITATION_ALLOWED_KEYS, cp);
          for (const k of CITATION_ALLOWED_KEYS) reqStr(cit, k, cp);
        }
      }
    }
  }

  // Experts & Tensor Blobs
  const experts = m.experts;
  check(Array.isArray(experts) && experts.length >= 1, 'experts array must contain at least 1 extracted expert.');
  let countedTensors = 0;
  if (Array.isArray(experts)) {
    for (let i = 0; i < experts.length; i++) {
      const exp = experts[i];
      const ep = `experts[${i}]`;
      check(isRec(exp), `${ep} must be an object.`);
      if (!isRec(exp)) continue;
      checkNoExtraKeys(exp, EXPERT_ALLOWED_KEYS, ep);
      reqInt(exp, 'layerIndex', 0, ep);
      reqInt(exp, 'expertIndex', 0, ep);
      reqStr(exp, 'label', ep);
      reqBool(exp, 'isSharedExpert', ep);
      reqBool(exp, 'isDenseVirtualCluster', ep);
      reqBool(exp, 'modifiedFromBase', ep);
      if (exp.statusNote !== undefined) check(typeof exp.statusNote === 'string', `${ep}.statusNote must be a string.`);
      if (exp.routerSaliency !== undefined) {
        check(typeof exp.routerSaliency === 'number' && Number.isFinite(exp.routerSaliency), `${ep}.routerSaliency must be a finite number.`);
      }
      reqStr(exp, 'sourceDtype', ep);
      const tensors = exp.tensors;
      check(Array.isArray(tensors) && tensors.length >= 1, `${ep}.tensors must have >= 1 tensor blob.`);
      if (Array.isArray(tensors)) {
        for (let j = 0; j < tensors.length; j++) {
          const t = tensors[j];
          const tp = `${ep}.tensors[${j}]`;
          countedTensors++;
          check(isRec(t), `${tp} must be an object.`);
          if (!isRec(t)) continue;
          checkNoExtraKeys(t, TENSOR_ALLOWED_KEYS, tp);
          reqStr(t, 'id', tp);
          check(typeof t.role === 'string' && VALID_TENSOR_ROLES.has(t.role), `${tp}.role "${String(t.role)}" is not in the MOEX schema enum.`);
          reqStr(t, 'sourceTensorName', tp);
          reqStr(t, 'dtype', tp);
          if (t.ggmlTypeId !== undefined) reqInt(t, 'ggmlTypeId', 0, tp);
          if (t.encoding !== undefined) {
            check(t.encoding === 'raw_quantized_exact', `${tp}.encoding must equal "raw_quantized_exact" (got "${String(t.encoding)}").`);
          }
          if (t.scaleTensorId !== undefined) check(isStr(t.scaleTensorId), `${tp}.scaleTensorId must be a non-empty string.`);
          const shapeValid = isPosIntArr(t.logicalShape);
          check(shapeValid, `${tp}.logicalShape must be a non-empty array of positive integers.`);
          const ggufNeValid = isPosIntArr(t.ggufNe);
          check(ggufNeValid, `${tp}.ggufNe must be a non-empty array of positive integers.`);
          if (shapeValid && ggufNeValid) {
            const ls = t.logicalShape as number[];
            const gn = t.ggufNe as number[];
            check(ls.length === gn.length && ls.every((d, idx) => d === gn[gn.length - 1 - idx]), `${tp}.ggufNe must be the reverse of logicalShape.`);
          }
          const blockElemsValid = reqMin(t, 'blockElements', 1, tp);
          const bytesPerBlockValid = reqMin(t, 'bytesPerBlock', 1, tp);
          reqMin(t, 'sourceByteOffset', 0, tp);
          check(isInt(t.payloadOffset, 0) && t.payloadOffset % MOEX_ALIGNMENT === 0, `${tp}.payloadOffset must be 64-byte aligned.`);
          reqMin(t, 'byteLength', 1, tp);
          if (shapeValid && blockElemsValid && bytesPerBlockValid && typeof t.byteLength === 'number') {
            const expectedBytes =
              Math.ceil(computeElementCount(t.logicalShape as number[]) / (t.blockElements as number)) *
              (t.bytesPerBlock as number);
            check(t.byteLength === expectedBytes, `${tp}.byteLength (${t.byteLength}) does not match shape/block byte length (${expectedBytes}).`);
          }
          check(typeof t.sha256 === 'string' && SHA256_HEX_RE.test(t.sha256), `${tp}.sha256 must be a 64-hex SHA-256 digest.`);
          if (t.fingerprint !== undefined) {
            check(typeof t.fingerprint === 'string' && SHA256_HEX_RE.test(t.fingerprint), `${tp}.fingerprint must be a 64-hex layout digest.`);
          }
          if (t.layoutFingerprint !== undefined) {
            const lf = t.layoutFingerprint;
            const lfPath = `${tp}.layoutFingerprint`;
            check(isRec(lf), `${lfPath} must be an object.`);
            if (isRec(lf)) {
              checkNoExtraKeys(lf, LAYOUT_FINGERPRINT_ALLOWED_KEYS, lfPath);
              reqStr(lf, 'tensorName', lfPath);
              reqStr(lf, 'archRole', lfPath);
              const lfShapeValid = isPosIntArr(lf.logicalShape);
              check(lfShapeValid, `${lfPath}.logicalShape must be a non-empty array of positive integers.`);
              check(typeof lf.storageOrder === 'string' && VALID_STORAGE_ORDERS.has(lf.storageOrder), `${lfPath}.storageOrder is invalid ("${String(lf.storageOrder)}").`);
              reqStr(lf, 'dtype', lfPath);
              reqStr(lf, 'quantizationScheme', lfPath);
              const lfBlock = lf.blockShape;
              check(isRec(lfBlock), `${lfPath}.blockShape is required.`);
              if (isRec(lfBlock)) {
                checkNoExtraKeys(lfBlock, LAYOUT_FINGERPRINT_BLOCK_ALLOWED_KEYS, `${lfPath}.blockShape`);
                reqMin(lfBlock, 'blockElements', 1, `${lfPath}.blockShape`);
                reqMin(lfBlock, 'bytesPerBlock', 1, `${lfPath}.blockShape`);
              }
              check(lf.scaleLayout === null || isStr(lf.scaleLayout), `${lfPath}.scaleLayout must be a non-empty string or null.`);
              check(typeof lf.transposeState === 'string' && VALID_TRANSPOSE_STATES.has(lf.transposeState), `${lfPath}.transposeState is invalid ("${String(lf.transposeState)}").`);
              reqMin(lf, 'byteLength', 1, lfPath);
              if (lfShapeValid && shapeValid) {
                check(JSON.stringify(lf.logicalShape) === JSON.stringify(t.logicalShape), `${lfPath}.logicalShape must match the tensor logicalShape.`);
              }
              if (typeof lf.dtype === 'string' && typeof t.dtype === 'string') {
                check(lf.dtype.toUpperCase() === t.dtype.toUpperCase(), `${lfPath}.dtype must match the tensor dtype.`);
              }
              if (blockElemsValid && bytesPerBlockValid && isRec(lfBlock)) {
                check(lfBlock.blockElements === t.blockElements && lfBlock.bytesPerBlock === t.bytesPerBlock, `${lfPath}.blockShape must match the tensor blockElements/bytesPerBlock.`);
              }
              if (typeof lf.byteLength === 'number' && typeof t.byteLength === 'number') {
                check(lf.byteLength === t.byteLength, `${lfPath}.byteLength must match the tensor byteLength.`);
              }
              if (typeof t.fingerprint === 'string' && SHA256_HEX_RE.test(t.fingerprint)) {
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

  // Integrity Checksum Header
  const integ = m.integrity;
  check(isRec(integ), 'integrity header is required.');
  if (isRec(integ)) {
    checkNoExtraKeys(integ, INTEGRITY_ALLOWED_KEYS, 'integrity');
    check(integ.algorithm === 'SHA-256', `integrity.algorithm must be "SHA-256" (got ${String(integ.algorithm)}).`);
    check(isInt(integ.expertCount, 0) && Array.isArray(experts) && integ.expertCount === experts.length, `integrity.expertCount (${String(integ.expertCount)}) must match actual expert count.`);
    reqInt(integ, 'totalRawTensorBytes', 1, 'integrity');
    check(typeof integ.payloadSha256 === 'string' && SHA256_HEX_RE.test(integ.payloadSha256), 'integrity.payloadSha256 must be a valid 64-hex SHA-256.');
    check(integ.zeroBitLossVerified === true, 'integrity.zeroBitLossVerified must be true.');
    check(isInt(integ.alignedPayloadBytes, 64) && integ.alignedPayloadBytes % MOEX_ALIGNMENT === 0, 'integrity.alignedPayloadBytes must be a positive multiple of 64.');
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
  const metaMap = new Map<string, string | number | boolean>();
  for (const m of model.metadata) {
    if (!m.isDeleted && !Array.isArray(m.value)) {
      metaMap.set(m.key.toLowerCase(), m.value);
    }
  }

  const hasSharedExps = tensorNames.some((n) => n.includes('shexp') || n.includes('shared_expert'));
  const hasLora = tensorNames.some((n) => n.includes('lora_a') || n.includes('lora_b') || n.includes('hmora'));
  const hasVision = tensorNames.some(
    (n) => n.includes('vision') || n.includes('patch_embed') || n.includes('mm_projector') || n.includes('audio'),
  );
  const hasMoD = tensorNames.some((n) => n.includes('mod_router') || n.includes('depth_router'));

  const totalExperts = moeArch?.expertsPerLayer ?? 32;
  const topK = moeArch?.expertsUsed ?? 8;

  if (hasSharedExps || archLower.includes('deepseek')) {
    return {
      family: 'fine_grained_shared',
      confidence: 'exact',
      reason: 'Detected isolated shared expert tensors alongside fine-grained routed experts.',
      config: {
        routingMechanism: 'fine_grained_shared',
        topK,
        totalExpertsPerLayer: totalExperts,
        routerActivation: 'sigmoid',
        renormalizeTopK: true,
        sharedExpertCount: 2,
        fineGrainedSegmentation: Math.max(2, Math.round(totalExperts / 16)),
      },
    };
  }

  if (hasLora || archLower.includes('hmora') || nameLower.includes('hmora')) {
    return {
      family: 'hierarchical_multilevel',
      confidence: 'exact',
      reason: 'Detected hierarchical LoRA/adapter expert weights.',
      config: {
        routingMechanism: 'hierarchical_task_token',
        topK: Math.min(4, topK),
        totalExpertsPerLayer: totalExperts,
        hierarchyLevel: 'lora_subexpert',
        parentClusterId: 0,
        loraRank: 16,
        loraAlpha: 32,
      },
    };
  }

  if (hasMoD || archLower.includes('mod') || nameLower.includes('mixture-of-depths')) {
    return {
      family: 'mixture_of_depths',
      confidence: 'exact',
      reason: 'Detected token-skip depth routing weights.',
      config: {
        routingMechanism: 'mod_token_skip',
        topK,
        totalExpertsPerLayer: totalExperts,
        depthCapacityRatio: 0.5,
        modCombinedWithMoE: Boolean(moeArch),
      },
    };
  }

  if (hasVision || archLower.includes('llava') || archLower.includes('limoe') || archLower.includes('vit')) {
    return {
      family: 'multimodal_structured',
      confidence: 'inferred',
      reason: 'Detected vision/multimodal projection tensors alongside feed-forward experts.',
      config: {
        routingMechanism: 'modality_aware',
        topK: Math.min(2, topK),
        totalExpertsPerLayer: totalExperts,
        modalityTag: 'cross_modal',
        modalityRole: 'efficient_engine',
      },
    };
  }

  if (archLower.includes('softmoe') || nameLower.includes('soft') || nameLower.includes('dot-moe') || nameLower.includes('dirmoe')) {
    return {
      family: 'soft_differentiable',
      confidence: 'exact',
      reason: 'Detected soft/differentiable or optimal-transport routing configuration.',
      config: {
        routingMechanism: 'soft_slot_ot',
        topK,
        totalExpertsPerLayer: totalExperts,
        routerActivation: 'sinkhorn',
        slotsPerExpert: 4,
        sinkhornIterations: 10,
        dirichletAlpha: 0.5,
      },
    };
  }

  if (archLower.includes('expert_choice') || nameLower.includes('expert-choice')) {
    return {
      family: 'expert_choice',
      confidence: 'exact',
      reason: 'Detected expert-choice token-selection routing configuration.',
      config: {
        routingMechanism: 'expert_choice_topk',
        topK,
        totalExpertsPerLayer: totalExperts,
        capacityFactor: 2.0,
        auxLoadBalanceLoss: 'none',
      },
    };
  }

  if (moeArch && moeArch.expertsPerLayer > 1) {
    return {
      family: 'topk_token_choice',
      confidence: 'exact',
      reason: `Detected ${moeArch.layerCount}-layer ${moeArch.expertsPerLayer}-expert Top-${moeArch.expertsUsed} token-choice MoE architecture (${model.arch}).`,
      config: {
        routingMechanism: 'topk_softmax',
        topK: moeArch.expertsUsed,
        totalExpertsPerLayer: moeArch.expertsPerLayer,
        capacityFactor: 1.25,
        auxLoadBalanceLoss: 'load_balance_z_loss',
        routerActivation: 'softmax',
        renormalizeTopK: true,
      },
    };
  }

  return {
    family: 'dense_classical',
    confidence: 'inferred',
    reason: `Dense transformer (${model.arch}); virtual SwiGLU neuron clusters can be extracted losslessly into any .moex family.`,
    config: {
      routingMechanism: 'softmax_all',
      topK: 1,
      totalExpertsPerLayer: 32,
      routerActivation: 'softmax',
    },
  };
}

const MOEX_EXTRACT_CONCURRENCY = 6;
const MOEX_VERIFY_CONCURRENCY = 8;
const MOEX_SHA256_PLACEHOLDER = '0'.repeat(64);

function sliceExactRouterRowFromFull(
  routerTensor: TensorRecord,
  fullBytes: Uint8Array,
  expertIndex: number,
  expertCount: number,
): { rawBytes: Uint8Array; sourceByteOffset: number; logicalShape: number[]; ggufNe: number[] } | null {
  if (expertIndex < 0 || expertIndex >= Math.max(1, expertCount)) return null;
  const spec = getDtypeSpecForName(routerTensor.dtype);
  const blockElems = Math.max(1, spec.blockElements);
  const blockBytes = Math.max(1, spec.bytesPerBlock);

  const isTransposedColumnRouter =
    routerTensor.logicalShape.length === 2 &&
    routerTensor.logicalShape[1] === expertCount &&
    routerTensor.logicalShape[0] !== expertCount;

  if (isTransposedColumnRouter) {
    if (blockElems !== 1) return null;
    const rows = routerTensor.logicalShape[0];
    if (fullBytes.byteLength < rows * expertCount * blockBytes) return null;
    return {
      rawBytes: gatherTransposedRouterColumn(fullBytes, rows, expertCount, blockBytes, expertIndex),
      sourceByteOffset: routerTensor.byteOffset + expertIndex * blockBytes,
      logicalShape: [1, rows],
      ggufNe: [rows, 1],
    };
  }

  const totalElems = computeElementCount(routerTensor.logicalShape);
  const rowElems = Math.max(1, Math.floor(totalElems / Math.max(1, expertCount)));
  const rowBytes = Math.ceil(rowElems / blockElems) * blockBytes;
  const relOffset = expertIndex * rowBytes;

  if (relOffset < 0 || relOffset + rowBytes > routerTensor.byteLength || relOffset + rowBytes > fullBytes.byteLength) {
    return null;
  }

  return {
    rawBytes: fullBytes.subarray(relOffset, relOffset + rowBytes),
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

  interface PendingRawTensor {
    id: string;
    role: MoEXTensorRole;
    sourceTensorName: string;
    dtype: string;
    ggmlTypeId?: number;
    logicalShape: number[];
    sourceByteOffset: number;
    rawBytes: Uint8Array;
    precomputedSha256?: string;
  }

  interface PreparedRawTensor extends PendingRawTensor {
    digest: string;
  }

  const makePending = (
    id: string,
    role: MoEXTensorRole,
    tensor: TensorRecord,
    logicalShape: number[],
    sourceByteOffset: number,
    rawBytes: Uint8Array,
    precomputedSha256?: string,
  ): PendingRawTensor => ({
    id,
    role,
    sourceTensorName: tensor.name,
    dtype: tensor.dtype,
    ggmlTypeId: tensor.ggmlTypeId,
    logicalShape,
    sourceByteOffset,
    rawBytes,
    precomputedSha256,
  });

  const prepareRawTensorsConcurrently = async (
    items: PendingRawTensor[],
  ): Promise<PreparedRawTensor[]> =>
    Promise.all(
      items.map(async (item) => ({
        ...item,
        digest: item.precomputedSha256 ?? (await sha256Hex(item.rawBytes)),
      })),
    );

  const commitPreparedTensor = (args: PreparedRawTensor): MoEXTensorEntry => {
    const alignedOffset = alignUp64(payloadCursor);
    const spec = getDtypeSpecForName(args.dtype);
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
      sha256: args.digest,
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

    const validIndices = uniqueIndices.filter((expIdx) => expIdx < layer.expertCount);

    // Optional shared-expert tensors (e.g., DeepSeekMoE ffn_gate_shexp / shared_expert)
    const sharedGateTensor = includeSharedSidecar
      ? model.tensors.find((t) => t.layerIndex === layer.layerIndex && /ffn_gate_shexp|shared_expert.*gate/i.test(t.name))
      : undefined;
    const sharedUpTensor = includeSharedSidecar
      ? model.tensors.find((t) => t.layerIndex === layer.layerIndex && /ffn_up_shexp|shared_expert.*up/i.test(t.name))
      : undefined;
    const sharedDownTensor = includeSharedSidecar
      ? model.tensors.find((t) => t.layerIndex === layer.layerIndex && /ffn_down_shexp|shared_expert.*down/i.test(t.name))
      : undefined;

    const sharedPairs: [MoEXTensorRole, TensorRecord | undefined][] = [
      ['shared_gate', sharedGateTensor],
      ['shared_up', sharedUpTensor],
      ['shared_down', sharedDownTensor],
    ];

    // Read layer router tensor and shared-expert tensors ONCE per layer concurrently
    const [fullRouterBytes, preloadedSharedRaw] =
      validIndices.length > 0
        ? await Promise.all([
            includeRouterRow && layer.routerTensor
              ? readFullTensorBytes(layer.routerTensor, undefined, rawOverlays)
              : Promise.resolve(null),
            Promise.all(
              sharedPairs.map(async ([sRole, sTensor]) => {
                if (!sTensor) return null;
                const sBytes =
                  rawOverlays?.get(sTensor.name) ??
                  sTensor.rawBytes ??
                  (sTensor.source
                    ? await sTensor.source.readSlice(sTensor.byteOffset, sTensor.byteOffset + sTensor.byteLength)
                    : null);
                if (!sBytes) return null;
                const sha256 = await sha256Hex(sBytes);
                return { sRole, sTensor, sBytes, sha256 };
              }),
            ),
          ])
        : [null, []];

    const preloadedShared = preloadedSharedRaw.filter(
      (x): x is NonNullable<typeof x> => x !== null,
    );

    // Process uniqueIndices with bounded concurrency and concurrent per-tensor SHA-256 digests
    const preparedExperts = await runWithConcurrency(
      validIndices,
      MOEX_EXTRACT_CONCURRENCY,
      async (expIdx) => {
        const [gateRes, upRes, downRes] = await Promise.all([
          readExpertProjectionBytes(layer, 'gate', expIdx, expertSliceOverlays, layerBinaryOverrides, rawOverlays),
          readExpertProjectionBytes(layer, 'up', expIdx, expertSliceOverlays, layerBinaryOverrides, rawOverlays),
          readExpertProjectionBytes(layer, 'down', expIdx, expertSliceOverlays, layerBinaryOverrides, rawOverlays),
        ]);

        const pending: PendingRawTensor[] = [];
        const projSpecs: [typeof gateRes, MoEXTensorRole, number[]][] = [
          [gateRes, 'ffn_gate', [...layer.expertGateShape]],
          [upRes, 'ffn_up', [...layer.expertUpShape]],
          [downRes, 'ffn_down', [...layer.expertDownShape]],
        ];
        for (const [res, role, shape] of projSpecs) {
          if (res) {
            pending.push(
              makePending(
                `blk.${layer.layerIndex}.E${expIdx}.${role}`,
                role,
                res.tensor,
                shape,
                res.tensor.byteOffset + res.relativeByteOffset,
                res.rawBytes,
              ),
            );
          }
        }

        if (includeRouterRow && layer.routerTensor && fullRouterBytes) {
          const routerRow = sliceExactRouterRowFromFull(
            layer.routerTensor,
            fullRouterBytes,
            expIdx,
            layer.expertCount,
          );
          if (routerRow) {
            const routerRole: MoEXTensorRole =
              moeFamily === 'mixture_of_depths' ? 'mod_router_row' : 'router_row';
            pending.push(
              makePending(
                `blk.${layer.layerIndex}.E${expIdx}.${routerRole}`,
                routerRole,
                layer.routerTensor,
                routerRow.logicalShape,
                routerRow.sourceByteOffset,
                routerRow.rawBytes,
              ),
            );
          }
        }

        for (const { sRole, sTensor, sBytes, sha256 } of preloadedShared) {
          pending.push(
            makePending(
              `blk.${layer.layerIndex}.E${expIdx}.${sRole}`,
              sRole,
              sTensor,
              [...sTensor.logicalShape],
              sTensor.byteOffset,
              sBytes,
              sha256,
            ),
          );
        }

        const preparedTensors = await prepareRawTensorsConcurrently(pending);
        return { expIdx, preparedTensors };
      },
    );

    // Commit in deterministic sorted uniqueIndices order so manifest & payload offsets are exact
    for (const { expIdx, preparedTensors } of preparedExperts) {
      const tensors = preparedTensors.map(commitPreparedTensor);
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
          `Cannot losslessly extract raw_quantized_exact down_proj column slice [${w.colStart}, ${w.colStart + w.colCount}) from [${downRows}x${downCols}] ${dLayer.downTensor.dtype} tensor (blockElements=${downBlockElems}): slice boundaries are not block-aligned.`,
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
            `Cannot losslessly extract raw_quantized_exact row slice [${rowStart}, ${rowStart + clusterFfnRows}) from [${totalRows}x${totalCols}] ${tensor.dtype} tensor (blockElements=${blockElems}): slice boundaries are not block-aligned.`,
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

    const preparedDenseSlots = await runWithConcurrency(
      validSlotIndices,
      MOEX_EXTRACT_CONCURRENCY,
      async (slotIdx, idx) => {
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
              `Extracted down_proj column band for [${downRows}x${clusterFfnRows}] ${dLayer.downTensor.dtype} is not tightly block-aligned (got ${dBand.rawBytes.byteLength} bytes, expected ${expectedDownSliceBytes}, rowAligned=${dBand.rowAligned}, localElementOffset=${dBand.localElementOffset}).`,
            );
          }
          dSlice = {
            rawBytes: dBand.rawBytes,
            sourceByteOffset: dLayer.downTensor.byteOffset + dBand.colByteOffset,
            logicalShape: [downRows, clusterFfnRows],
          };
        }

        const preparedTensors = await prepareRawTensorsConcurrently([
          makePending(`blk.${dLayer.layerIndex}.C${slotIdx}.ffn_gate`, 'ffn_gate', dLayer.gateTensor, gSlice.logicalShape, gSlice.sourceByteOffset, gSlice.rawBytes),
          makePending(`blk.${dLayer.layerIndex}.C${slotIdx}.ffn_up`, 'ffn_up', dLayer.upTensor, uSlice.logicalShape, uSlice.sourceByteOffset, uSlice.rawBytes),
          makePending(`blk.${dLayer.layerIndex}.C${slotIdx}.ffn_down`, 'ffn_down', dLayer.downTensor, dSlice.logicalShape, dSlice.sourceByteOffset, dSlice.rawBytes),
        ]);

        return { slotIdx, preparedTensors };
      },
    );

    for (const { slotIdx, preparedTensors } of preparedDenseSlots) {
      const tensors = preparedTensors.map(commitPreparedTensor);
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

  // Single-buffer .moex assembly: size manifest using a 64-char SHA-256 placeholder,
  // allocate `out` once, copy payloadParts directly into `out`, hash payload in place,
  // and write the final header + manifest JSON into `out`.
  const alignedPayloadBytes = alignUp64(payloadCursor);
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
      payloadSha256: MOEX_SHA256_PLACEHOLDER,
      zeroBitLossVerified: true,
    },
    researchCitations: familySpec.citations,
  };

  const preflightSchema = validateMoexManifestAgainstExpxSchema(manifest);
  if (!preflightSchema.valid) {
    throw new Error(`MOEX manifest failed EXPX-to-MOEX schema validation: ${preflightSchema.errors.join('; ')}`);
  }

  const placeholderManifestBytes = TEXT_ENCODER.encode(JSON.stringify(manifest));
  const paddedHeaderAndManifest = alignUp64(MOEX_HEADER_BYTES + placeholderManifestBytes.byteLength);
  const totalFileBytes = paddedHeaderAndManifest + alignedPayloadBytes;

  const out = new Uint8Array(totalFileBytes);

  // Copy 64-byte aligned raw binary tensor payload directly into `out` (zero intermediate payload buffer)
  for (const part of payloadParts) {
    out.set(part.bytes, paddedHeaderAndManifest + part.offset);
  }

  // Hash assembled payload in place (zero extra buffer copy for non-shared ArrayBuffer)
  const payloadShaRaw = await sha256Bytes(out.subarray(paddedHeaderAndManifest));
  const payloadShaHex = Array.from(payloadShaRaw)
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');

  manifest.integrity.payloadSha256 = payloadShaHex;
  const manifestJsonBytes = TEXT_ENCODER.encode(JSON.stringify(manifest));
  if (manifestJsonBytes.byteLength !== placeholderManifestBytes.byteLength) {
    throw new Error(
      `MOEX manifest byte length changed after SHA-256 substitution (${placeholderManifestBytes.byteLength} -> ${manifestJsonBytes.byteLength}).`,
    );
  }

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

/**
 * Parses and cryptographically verifies any `.moex` archive, checking magic header,
 * 64-byte alignment, full payload SHA-256, and every single extracted tensor's SHA-256
 * to guarantee 100% bit-exact lossless integrity.
 */
export async function parseMoex(bytes: Uint8Array, fileName = 'extracted.moex'): Promise<ParsedMoEXArchive> {
  if (bytes.byteLength < MOEX_HEADER_BYTES) {
    throw new Error('Invalid .moex file: truncated header (< 64 bytes).');
  }
  for (let i = 0; i < 4; i++) {
    if (bytes[i] !== MOEX_MAGIC[i]) {
      throw new Error('Invalid .moex file: magic signature mismatch (expected "MOEX").');
    }
  }
  const majorVer = bytes[4];
  if (majorVer !== 1) {
    throw new Error(`Unsupported .moex specification version ${majorVer}.`);
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const flags = dv.getUint32(8, true);
  const manifestLen = dv.getUint32(12, true);
  const declaredPayloadLen = Number(dv.getBigUint64(16, true));
  const headerExpertCount = dv.getUint32(24, true);
  const headerTensorCount = dv.getUint32(28, true);
  const headerPayloadSha = Array.from(bytes.subarray(32, 64))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');

  if (manifestLen === 0 || MOEX_HEADER_BYTES + manifestLen > bytes.byteLength) {
    throw new Error('Invalid .moex file: manifest byte length exceeds file size.');
  }

  const payloadOffsetInFile = alignUp64(MOEX_HEADER_BYTES + manifestLen);
  if (declaredPayloadLen < 0 || payloadOffsetInFile + declaredPayloadLen > bytes.byteLength) {
    throw new Error('Invalid .moex file: payload length exceeds file size.');
  }

  let manifest: MoEXManifest;
  try {
    const manifestRaw = TEXT_DECODER.decode(bytes.subarray(MOEX_HEADER_BYTES, MOEX_HEADER_BYTES + manifestLen));
    manifest = JSON.parse(manifestRaw) as MoEXManifest;
  } catch (err) {
    throw new Error(`Invalid .moex file: malformed JSON manifest (${err instanceof Error ? err.message : String(err)}).`);
  }

  if (!manifest || typeof manifest !== 'object' || !Array.isArray(manifest.experts) || !manifest.integrity) {
    throw new Error('Invalid .moex file: manifest missing required experts or integrity fields.');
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
  let totalVerifiedBytes = 0;
  const corruptedTensors: string[] = [];

  const allTensors: MoEXTensorEntry[] = [];
  for (const exp of manifest.experts) {
    if (!Array.isArray(exp.tensors)) continue;
    for (const t of exp.tensors) {
      allTensors.push(t);
    }
  }
  const checkedTensors = allTensors.length;

  const verifyResults = await runWithConcurrency(
    allTensors,
    MOEX_VERIFY_CONCURRENCY,
    async (t) => {
      const aligned = t.payloadOffset % MOEX_ALIGNMENT === 0;
      if (t.payloadOffset < 0 || t.byteLength <= 0 || t.payloadOffset + t.byteLength > payloadBytes.byteLength) {
        return { id: t.id, aligned, corrupted: true, verifiedBytes: 0 };
      }
      const slice = payloadBytes.subarray(t.payloadOffset, t.payloadOffset + t.byteLength);
      const tSha = await sha256Hex(slice);
      if (tSha !== t.sha256) {
        return { id: t.id, aligned, corrupted: true, verifiedBytes: 0 };
      }
      return { id: t.id, aligned, corrupted: false, verifiedBytes: slice.byteLength };
    },
  );

  for (const res of verifyResults) {
    if (!res.aligned) alignmentValid = false;
    if (res.corrupted) {
      corruptedTensors.push(res.id);
    } else {
      totalVerifiedBytes += res.verifiedBytes;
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
  if (typeof entry.fingerprint !== 'string' || !SHA256_HEX_RE.test(entry.fingerprint)) {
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

  const nativeVersion =
    archive.nativeFormat?.version ??
    (archive.manifest.specVersion !== '1.0'
      ? Number.parseInt(String(archive.manifest.specVersion), 10)
      : null);
  if (archive.nativeFormat?.readOnly || archive.manifest.specVersion !== '1.0') {
    const versionLabel =
      nativeVersion !== null && Number.isFinite(nativeVersion)
        ? `v${nativeVersion}`
        : String(archive.manifest.specVersion);
    const missing = `Native MOEX ${versionLabel} archives are read-only in the browser`;
    return {
      mode: 'read_only_native',
      bitExactPossible: false,
      reason: `Native MOEX ${versionLabel} archives are strictly read-only in the browser and cannot be staged into a target model.`,
      matchedTensorCount: 0,
      sourceHiddenDim,
      targetHiddenDim: 0,
      sourceDtype,
      targetDtype: 'N/A',
      preflight: {
        verified: false,
        checks: [
          {
            id: 'native_read_only_guard',
            label: 'Browser MOEX v1 Contract',
            passed: false,
            detail: missing,
          },
        ],
        missingEvidence: [missing],
      },
    };
  }

  const archiveVerified =
    archive.verification.valid &&
    archive.verification.bitExactVerified &&
    archive.verification.schemaValid &&
    archive.manifest.experts.includes(expertRecord);
  if (!archiveVerified) {
    const missing = 'Verified MOEX v1 SHA-256 / EXPX manifest integrity and listed expert membership';
    return {
      mode: 'incompatible',
      bitExactPossible: false,
      reason: 'Archive verification failed or the selected expert is not in its verified manifest.',
      matchedTensorCount: 0,
      sourceHiddenDim,
      targetHiddenDim: 0,
      sourceDtype,
      targetDtype: 'N/A',
      preflight: {
        verified: false,
        checks: [
          {
            id: 'archive_integrity',
            label: 'Archive Integrity & Manifest Membership',
            passed: false,
            detail: missing,
          },
        ],
        missingEvidence: [missing],
      },
    };
  }

  if (!targetMoE || targetMoE.layers.length === 0) {
    const missing = 'Routed MoE target checkpoint';
    return {
      mode: 'incompatible',
      bitExactPossible: false,
      reason: 'Active model is not a routed MoE model; load a MoE checkpoint (e.g., Qwen4-35B-A3B NVFP4) to inject.',
      matchedTensorCount: 0,
      sourceHiddenDim,
      targetHiddenDim: 0,
      sourceDtype,
      targetDtype: 'N/A',
      preflight: {
        verified: false,
        checks: [
          {
            id: 'target_layer_witness',
            label: 'Target MoE Layer Witness',
            passed: false,
            detail: missing,
          },
        ],
        missingEvidence: [missing],
      },
    };
  }

  const targetLayer = targetMoE.layers.find((l) => l.layerIndex === targetLayerIndex);
  if (!targetLayer) {
    const missing = `Target layer blk.${targetLayerIndex} in active model`;
    return {
      mode: 'incompatible',
      bitExactPossible: false,
      reason: `Target layer blk.${targetLayerIndex} is not present in the active model; no fallback layer is selected.`,
      matchedTensorCount: 0,
      sourceHiddenDim,
      targetHiddenDim: 0,
      sourceDtype,
      targetDtype: 'N/A',
      preflight: {
        verified: false,
        checks: [
          {
            id: 'target_layer_witness',
            label: 'Target MoE Layer Witness',
            passed: false,
            detail: missing,
          },
        ],
        missingEvidence: [missing],
      },
    };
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
    const missing = 'Complete Gate/Up/Down expert projection triplet';
    return {
      mode: 'incompatible',
      bitExactPossible: false,
      reason: 'Archive does not contain a complete Gate/Up/Down expert triplet.',
      matchedTensorCount: 0,
      sourceHiddenDim,
      targetHiddenDim,
      sourceDtype,
      targetDtype,
      preflight: {
        verified: false,
        checks: [
          {
            id: 'tensor_axes_and_fingerprints',
            label: 'Projection Triplet & Fingerprints',
            passed: false,
            detail: missing,
          },
        ],
        missingEvidence: [missing],
      },
    };
  }

  const gateRes = resolveMoEProjectionTensor(targetLayer, 'gate', 0);
  const upRes = resolveMoEProjectionTensor(targetLayer, 'up', 0);
  const downRes = resolveMoEProjectionTensor(targetLayer, 'down', 0);

  const gateRange = gateRes
    ? gateRes.isPacked
      ? getExpertSliceByteRange(gateRes.tensor, 0, targetLayer.expertCount)
      : { byteLength: gateRes.tensor.byteLength }
    : null;
  const upRange = upRes
    ? upRes.isPacked
      ? getExpertSliceByteRange(upRes.tensor, 0, targetLayer.expertCount)
      : { byteLength: upRes.tensor.byteLength }
    : null;
  const downRange = downRes
    ? downRes.isPacked
      ? getExpertSliceByteRange(downRes.tensor, 0, targetLayer.expertCount)
      : { byteLength: downRes.tensor.byteLength }
    : null;

  let matched = 0;
  if (gateRes && gateRange && gateEntry.dtype === gateRes.tensor.dtype && gateEntry.byteLength === gateRange.byteLength) {
    matched++;
  }
  if (upRes && upRange && upEntry.dtype === upRes.tensor.dtype && upEntry.byteLength === upRange.byteLength) {
    matched++;
  }
  if (downRes && downRange && downEntry.dtype === downRes.tensor.dtype && downEntry.byteLength === downRange.byteLength) {
    matched++;
  }

  if (matched < 3 || sourceHiddenDim !== targetHiddenDim) {
    const missing = `Matching hidden width & projection byte layout (${sourceHiddenDim}d ${sourceDtype} → ${targetHiddenDim}d ${targetDtype})`;
    return {
      mode: 'cross_arch_subspace_required',
      bitExactPossible: false,
      reason: `Width or byte-layout differs (${sourceHiddenDim}d ${sourceDtype} → ${targetHiddenDim}d ${targetDtype}); direct raw splice is blocked without a verified transfer map.`,
      matchedTensorCount: matched,
      sourceHiddenDim,
      targetHiddenDim,
      sourceDtype,
      targetDtype,
      preflight: {
        verified: false,
        checks: [
          {
            id: 'tensor_axes_and_fingerprints',
            label: 'Projection Layout & Width Parity',
            passed: false,
            detail: missing,
          },
        ],
        missingEvidence: [missing],
      },
    };
  }

  // Evaluate transfer preflight evidence for layout-matching MOEX v1 archives
  const checks: MoEXTransferPreflightCheck[] = [];
  const missingEvidence: string[] = [];

  checks.push({
    id: 'archive_integrity',
    label: 'Archive Integrity & Manifest',
    passed: true,
    detail: `SHA-256 bit-exact · ${archive.verification.checkedTensors} tensor(s) · EXPX v1 valid`,
  });

  // 1. Source checkpoint & architecture identity witness
  const sourceFileMatch = archive.manifest.sourceModel.fileName === targetMoE.modelFileName;
  const sourceArchMatch = archive.manifest.sourceModel.arch === targetMoE.arch;
  const sourceIdentityPassed = sourceFileMatch && sourceArchMatch && !expertRecord.isDenseVirtualCluster;
  const sourceIdentityDetail = sourceIdentityPassed
    ? `Matched ${targetMoE.modelFileName} (${targetMoE.arch})`
    : expertRecord.isDenseVirtualCluster
      ? 'Dense virtual cluster has no native MoE source identity witness'
      : `Source "${archive.manifest.sourceModel.fileName}" (${archive.manifest.sourceModel.arch}) ≠ target "${targetMoE.modelFileName}" (${targetMoE.arch})`;
  checks.push({
    id: 'source_identity',
    label: 'Source Checkpoint Identity',
    passed: sourceIdentityPassed,
    detail: sourceIdentityDetail,
  });
  if (!sourceIdentityPassed) missingEvidence.push(`source identity (${sourceIdentityDetail})`);

  // 2. Tensor axes & cryptographic layout fingerprints
  const axesMatch =
    shapeEquals(gateEntry.logicalShape, targetLayer.expertGateShape) &&
    shapeEquals(upEntry.logicalShape, targetLayer.expertUpShape) &&
    shapeEquals(downEntry.logicalShape, targetLayer.expertDownShape);
  const fingerprintsValid =
    hasValidTensorLayoutFingerprint(gateEntry) &&
    hasValidTensorLayoutFingerprint(upEntry) &&
    hasValidTensorLayoutFingerprint(downEntry);
  const axesAndFpPassed = axesMatch && fingerprintsValid;
  const axesAndFpDetail = axesAndFpPassed
    ? `Gate/Up/Down axes & layout fingerprints verified (${targetDtype})`
    : !axesMatch
      ? 'Gate/Up/Down logical tensor axes do not match target layer shapes'
      : 'Missing or unverified Gate/Up/Down layout fingerprints';
  checks.push({
    id: 'tensor_axes_and_fingerprints',
    label: 'Tensor Axes & Layout Fingerprints',
    passed: axesAndFpPassed,
    detail: axesAndFpDetail,
  });
  if (!axesAndFpPassed) missingEvidence.push(axesAndFpDetail.toLowerCase());

  // 3. Layer count & MoE routing topology witness
  const topologyPassed =
    archive.manifest.sourceModel.layerCount === targetMoE.layerCount &&
    archive.manifest.familyConfig.totalExpertsPerLayer === targetLayer.expertCount &&
    archive.manifest.familyConfig.topK === targetLayer.expertsUsed;
  const topologyDetail = topologyPassed
    ? `${targetMoE.layerCount} layers · ${targetLayer.expertCount} experts/layer · top-${targetLayer.expertsUsed}`
    : `Archive (${archive.manifest.sourceModel.layerCount}L, ${archive.manifest.familyConfig.totalExpertsPerLayer}E, top-${archive.manifest.familyConfig.topK}) ≠ target (${targetMoE.layerCount}L, ${targetLayer.expertCount}E, top-${targetLayer.expertsUsed})`;
  checks.push({
    id: 'topology_witness',
    label: 'MoE Topology Witness',
    passed: topologyPassed,
    detail: topologyDetail,
  });
  if (!topologyPassed) missingEvidence.push(`topology parity (${topologyDetail})`);

  // 4. Router policy witness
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
  checks.push({
    id: 'router_policy_witness',
    label: 'Router Policy Witness',
    passed: routerPassed,
    detail: routerDetail,
  });
  if (!routerPassed) missingEvidence.push(`router witness (${routerDetail})`);

  if (missingEvidence.length === 0) {
    return {
      mode: 'lossless_direct_splice',
      bitExactPossible: true,
      reason: `Verified MOEX v1 transfer preflight passed (${targetDtype} Gate/Up/Down, source identity, axes/fingerprints, topology & router witness) — ready for 0-bit-loss binary staging.`,
      matchedTensorCount: 3,
      sourceHiddenDim,
      targetHiddenDim,
      sourceDtype,
      targetDtype,
      preflight: {
        verified: true,
        checks,
        missingEvidence: [],
      },
    };
  }

  return {
    mode: 'layout_match_unverified',
    bitExactPossible: false,
    reason: `Gate/Up/Down byte-length and dtype match (${targetDtype}), but transfer preflight is unverified — missing: ${missingEvidence.join('; ')}. Staging blocked.`,
    matchedTensorCount: 3,
    sourceHiddenDim,
    targetHiddenDim,
    sourceDtype,
    targetDtype,
    preflight: {
      verified: false,
      checks,
      missingEvidence,
    },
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

  const metadata: MetadataEntry[] = [
    { key: 'moex.spec_version', valueType: 'STRING', value: manifest.specVersion },
    { key: 'moex.lossless_guarantee', valueType: 'STRING', value: manifest.losslessGuarantee },
    { key: 'moex.family', valueType: 'STRING', value: `${familySpec.name} (${manifest.moeFamily})` },
    { key: 'moex.routing_mechanism', valueType: 'STRING', value: manifest.familyConfig.routingMechanism },
    { key: 'moex.source_model', valueType: 'STRING', value: manifest.sourceModel.fileName },
    { key: 'moex.source_arch', valueType: 'STRING', value: manifest.sourceModel.arch },
    { key: 'moex.extracted_experts', valueType: 'UINT32', value: manifest.integrity.expertCount },
    { key: 'moex.top_k', valueType: 'UINT32', value: manifest.familyConfig.topK },
    { key: 'moex.experts_per_layer', valueType: 'UINT32', value: manifest.familyConfig.totalExpertsPerLayer },
    { key: 'moex.payload_sha256', valueType: 'STRING', value: manifest.integrity.payloadSha256 },
    { key: 'moex.verified_bit_exact', valueType: 'BOOL', value: archive.verification.bitExactVerified },
  ];

  const tensors: TensorRecord[] = [];
  const byteMapSegments: ByteMapSegment[] = [
    {
      id: 'moex-header',
      label: 'MOEX v1 Header (64B)',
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
    formatVersion: `MOEX v${manifest.specVersion} (${familySpec.shortLabel})`,
    byteSize: fileSize,
    arch: `${manifest.sourceModel.arch} · ${manifest.moeFamily}`,
    alignment: MOEX_ALIGNMENT,
    endianness: 'le',
    isReadOnly: false,
    warnings: archive.verification.bitExactVerified
      ? []
      : ['MOEX SHA-256 verification detected payload corruption.'],
    layoutFlags: ['MOEX_V1', '64B_ALIGNED', '0_BIT_LOSS', manifest.moeFamily.toUpperCase()],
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
