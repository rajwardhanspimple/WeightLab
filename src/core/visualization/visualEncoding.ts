export type VisualEncodingGroup =
  | 'matrix_state'
  | 'neuron_edge'
  | 'moe_health'
  | 'moe_state'
  | 'kl_series'
  | 'kl_marker'
  | 'alignment_suitability'
  | 'alignment_verdict'
  | 'distribution_series'
  | 'bit_field';

export type VisualEncodingKey =
  | 'unavailable'
  | 'nonfinite'
  | 'blast_radius'
  | 'modified'
  | 'nonnegative_edge'
  | 'negative_edge'
  | 'health_best'
  | 'health_healthy'
  | 'health_redundant'
  | 'health_degrading'
  | 'health_na'
  | 'moe_selected'
  | 'moe_topk'
  | 'moe_edited'
  | 'moe_pasted'
  | 'moe_cross_arch'
  | 'moe_ablated'
  | 'moe_binary_delta'
  | 'kl_mean'
  | 'kl_max'
  | 'kl_threshold'
  | 'kl_hotspot'
  | 'kl_modified'
  | 'kl_swapped'
  | 'suitability_prime_swap'
  | 'suitability_compatible'
  | 'suitability_caution'
  | 'suitability_protected'
  | 'verdict_direct_swap'
  | 'verdict_safe_interpolate'
  | 'verdict_subspace_bridge'
  | 'verdict_incompatible'
  | 'dist_baseline'
  | 'dist_active'
  | 'dist_active_modified'
  | 'bit_sign'
  | 'bit_exponent'
  | 'bit_mantissa'
  | 'bit_scale'
  | 'bit_nibble';

export type VisualPatternKind =
  | 'diagonal-hatch'
  | 'crosshatch'
  | 'dotted-bracket'
  | 'corner-tick'
  | 'solid-line'
  | 'dashed-line'
  | 'dotted-line'
  | 'dot-grid'
  | 'horizontal-stripe'
  | 'diagonal-stripe'
  | 'solid-top-stroke'
  | 'solid-fill'
  | 'shape-star'
  | 'shape-circle'
  | 'shape-triangle'
  | 'shape-cross'
  | 'shape-diamond'
  | 'shape-square'
  | 'wireframe-frame'
  | 'double-ring'
  | 'double-band';

export type MarkerShape =
  | 'none'
  | 'star'
  | 'circle'
  | 'triangle'
  | 'cross'
  | 'diamond'
  | 'square'
  | 'ring'
  | 'line-solid'
  | 'line-dashed'
  | 'line-dotted'
  | 'hatch'
  | 'crosshatch'
  | 'bracket'
  | 'stripe'
  | 'solid-cap';

export type ThreeDCueKind =
  | 'none'
  | 'flat-hatch'
  | 'pyramid-marker'
  | 'ring-beacon'
  | 'bevel-collar'
  | 'solid-line'
  | 'dashed-line'
  | 'crown-cap'
  | 'dome-cap'
  | 'wedge-cap'
  | 'spike-collar'
  | 'flat-cap'
  | 'wireframe-halo'
  | 'tall-crown'
  | 'double-collar'
  | 'diamond-cap'
  | 'cross-collar'
  | 'octahedron-beacon';

export interface VisualEncodingToken {
  key: VisualEncodingKey;
  group: VisualEncodingGroup;
  label: string;
  shortCode: string;
  color: string;
  rgb: readonly [number, number, number];
  svgPatternIdBase: string;
  patternKind: VisualPatternKind;
  dashArray: readonly number[];
  glyph: string;
  markerShape: MarkerShape;
  cue3D: ThreeDCueKind;
  cueDescription: string;
}

export const VISUAL_ENCODING_TOKENS: Record<VisualEncodingKey, VisualEncodingToken> = {
  // Matrix / cell diagnostic states
  unavailable: {
    key: 'unavailable',
    group: 'matrix_state',
    label: 'Unavailable',
    shortCode: 'N/A',
    color: '#475569',
    rgb: [47, 57, 73],
    svgPatternIdBase: 'wl-pat-unavailable',
    patternKind: 'diagonal-hatch',
    dashArray: [4, 4],
    glyph: '∅',
    markerShape: 'hatch',
    cue3D: 'flat-hatch',
    cueDescription: 'Diagonal hatch',
  },
  nonfinite: {
    key: 'nonfinite',
    group: 'matrix_state',
    label: 'Non-finite (NaN/Inf)',
    shortCode: 'NaN',
    color: '#F43F5E',
    rgb: [244, 63, 94],
    svgPatternIdBase: 'wl-pat-nonfinite',
    patternKind: 'crosshatch',
    dashArray: [2, 2],
    glyph: '×',
    markerShape: 'crosshatch',
    cue3D: 'pyramid-marker',
    cueDescription: 'Crosshatch',
  },
  blast_radius: {
    key: 'blast_radius',
    group: 'matrix_state',
    label: 'Blast radius',
    shortCode: 'BR',
    color: '#F59E0B',
    rgb: [245, 158, 11],
    svgPatternIdBase: 'wl-pat-blast-radius',
    patternKind: 'dotted-bracket',
    dashArray: [2, 2],
    glyph: '◈',
    markerShape: 'bracket',
    cue3D: 'ring-beacon',
    cueDescription: 'Dotted brackets',
  },
  modified: {
    key: 'modified',
    group: 'matrix_state',
    label: 'Modified',
    shortCode: 'MOD',
    color: '#F59E0B',
    rgb: [245, 158, 11],
    svgPatternIdBase: 'wl-pat-modified',
    patternKind: 'corner-tick',
    dashArray: [5, 3],
    glyph: 'Δ',
    markerShape: 'diamond',
    cue3D: 'bevel-collar',
    cueDescription: 'Delta badge',
  },

  // Neuron / synapse edge signs
  nonnegative_edge: {
    key: 'nonnegative_edge',
    group: 'neuron_edge',
    label: 'Nonnegative stored coefficient (solid)',
    shortCode: '>=0',
    color: '#22D3EE',
    rgb: [34, 211, 238],
    svgPatternIdBase: 'wl-pat-nonneg-edge',
    patternKind: 'solid-line',
    dashArray: [],
    glyph: '+',
    markerShape: 'line-solid',
    cue3D: 'solid-line',
    cueDescription: 'Solid line',
  },
  negative_edge: {
    key: 'negative_edge',
    group: 'neuron_edge',
    label: 'Negative stored coefficient (dashed)',
    shortCode: '<0',
    color: '#F59E0B',
    rgb: [245, 158, 11],
    svgPatternIdBase: 'wl-pat-neg-edge',
    patternKind: 'dashed-line',
    dashArray: [6, 4],
    glyph: '−',
    markerShape: 'line-dashed',
    cue3D: 'dashed-line',
    cueDescription: 'Dashed line',
  },

  // MoE expert health grades
  health_best: {
    key: 'health_best',
    group: 'moe_health',
    label: 'Best Core',
    shortCode: 'BEST',
    color: '#10B981',
    rgb: [16, 185, 129],
    svgPatternIdBase: 'wl-pat-health-best',
    patternKind: 'shape-star',
    dashArray: [],
    glyph: '★',
    markerShape: 'star',
    cue3D: 'crown-cap',
    cueDescription: 'Crown cap',
  },
  health_healthy: {
    key: 'health_healthy',
    group: 'moe_health',
    label: 'Healthy',
    shortCode: 'HLTH',
    color: '#38BDF8',
    rgb: [56, 189, 248],
    svgPatternIdBase: 'wl-pat-health-healthy',
    patternKind: 'shape-circle',
    dashArray: [],
    glyph: '●',
    markerShape: 'circle',
    cue3D: 'dome-cap',
    cueDescription: 'Dome cap',
  },
  health_redundant: {
    key: 'health_redundant',
    group: 'moe_health',
    label: 'Redundant',
    shortCode: 'REDN',
    color: '#F59E0B',
    rgb: [245, 158, 11],
    svgPatternIdBase: 'wl-pat-health-redundant',
    patternKind: 'shape-triangle',
    dashArray: [4, 2],
    glyph: '▲',
    markerShape: 'triangle',
    cue3D: 'wedge-cap',
    cueDescription: 'Wedge cap',
  },
  health_degrading: {
    key: 'health_degrading',
    group: 'moe_health',
    label: 'Degrading',
    shortCode: 'DEGR',
    color: '#F43F5E',
    rgb: [244, 63, 94],
    svgPatternIdBase: 'wl-pat-health-degrading',
    patternKind: 'shape-cross',
    dashArray: [2, 2],
    glyph: '✕',
    markerShape: 'cross',
    cue3D: 'spike-collar',
    cueDescription: 'Spike collar',
  },
  health_na: {
    key: 'health_na',
    group: 'moe_health',
    label: 'Unmeasured',
    shortCode: 'N/A',
    color: '#64748B',
    rgb: [100, 116, 139],
    svgPatternIdBase: 'wl-pat-health-na',
    patternKind: 'diagonal-hatch',
    dashArray: [3, 3],
    glyph: '—',
    markerShape: 'hatch',
    cue3D: 'flat-cap',
    cueDescription: 'Flat cap',
  },

  // MoE operational states
  moe_selected: {
    key: 'moe_selected',
    group: 'moe_state',
    label: 'Selected',
    shortCode: 'SEL',
    color: '#22D3EE',
    rgb: [34, 211, 238],
    svgPatternIdBase: 'wl-pat-moe-selected',
    patternKind: 'wireframe-frame',
    dashArray: [],
    glyph: '◎',
    markerShape: 'ring',
    cue3D: 'wireframe-halo',
    cueDescription: 'Wireframe halo',
  },
  moe_topk: {
    key: 'moe_topk',
    group: 'moe_state',
    label: 'Top-K',
    shortCode: 'TOPK',
    color: '#34D399',
    rgb: [52, 211, 153],
    svgPatternIdBase: 'wl-pat-moe-topk',
    patternKind: 'double-ring',
    dashArray: [],
    glyph: '▲',
    markerShape: 'triangle',
    cue3D: 'tall-crown',
    cueDescription: 'Crown peak',
  },
  moe_edited: {
    key: 'moe_edited',
    group: 'moe_state',
    label: 'Edited',
    shortCode: 'EDIT',
    color: '#F59E0B',
    rgb: [245, 158, 11],
    svgPatternIdBase: 'wl-pat-moe-edited',
    patternKind: 'corner-tick',
    dashArray: [5, 3],
    glyph: 'Δ',
    markerShape: 'square',
    cue3D: 'bevel-collar',
    cueDescription: 'Bevel collar',
  },
  moe_pasted: {
    key: 'moe_pasted',
    group: 'moe_state',
    label: 'Pasted',
    shortCode: 'PAST',
    color: '#E879F9',
    rgb: [232, 121, 249],
    svgPatternIdBase: 'wl-pat-moe-pasted',
    patternKind: 'double-band',
    dashArray: [4, 2],
    glyph: '⊞',
    markerShape: 'circle',
    cue3D: 'double-collar',
    cueDescription: 'Double collar',
  },
  moe_cross_arch: {
    key: 'moe_cross_arch',
    group: 'moe_state',
    label: 'Cross-Arch',
    shortCode: 'XARC',
    color: '#A855F7',
    rgb: [168, 85, 247],
    svgPatternIdBase: 'wl-pat-moe-xarch',
    patternKind: 'shape-diamond',
    dashArray: [6, 2],
    glyph: '❖',
    markerShape: 'diamond',
    cue3D: 'diamond-cap',
    cueDescription: 'Diamond cap',
  },
  moe_ablated: {
    key: 'moe_ablated',
    group: 'moe_state',
    label: 'Ablated',
    shortCode: 'ABLT',
    color: '#F43F5E',
    rgb: [244, 63, 94],
    svgPatternIdBase: 'wl-pat-moe-ablated',
    patternKind: 'crosshatch',
    dashArray: [2, 2],
    glyph: '✕',
    markerShape: 'cross',
    cue3D: 'cross-collar',
    cueDescription: 'Cross collar',
  },
  moe_binary_delta: {
    key: 'moe_binary_delta',
    group: 'moe_state',
    label: 'Binary Δ',
    shortCode: 'ΔB',
    color: '#A855F7',
    rgb: [168, 85, 247],
    svgPatternIdBase: 'wl-pat-moe-delta',
    patternKind: 'shape-star',
    dashArray: [3, 2],
    glyph: '◇',
    markerShape: 'star',
    cue3D: 'octahedron-beacon',
    cueDescription: 'Floating beacon',
  },

  // KL trend chart series
  kl_mean: {
    key: 'kl_mean',
    group: 'kl_series',
    label: 'Mean-KL (solid)',
    shortCode: 'MEAN',
    color: '#22D3EE',
    rgb: [34, 211, 238],
    svgPatternIdBase: 'wl-pat-kl-mean',
    patternKind: 'solid-line',
    dashArray: [],
    glyph: '—',
    markerShape: 'line-solid',
    cue3D: 'solid-line',
    cueDescription: 'Solid line',
  },
  kl_max: {
    key: 'kl_max',
    group: 'kl_series',
    label: 'Max-KL (dashed)',
    shortCode: 'MAX',
    color: '#F59E0B',
    rgb: [245, 158, 11],
    svgPatternIdBase: 'wl-pat-kl-max',
    patternKind: 'dashed-line',
    dashArray: [6, 4],
    glyph: '┄',
    markerShape: 'line-dashed',
    cue3D: 'dashed-line',
    cueDescription: 'Dashed line',
  },
  kl_threshold: {
    key: 'kl_threshold',
    group: 'kl_series',
    label: 'Threshold (dotted)',
    shortCode: 'THR',
    color: '#F43F5E',
    rgb: [244, 63, 94],
    svgPatternIdBase: 'wl-pat-kl-threshold',
    patternKind: 'dotted-line',
    dashArray: [2, 3],
    glyph: '⋯',
    markerShape: 'line-dotted',
    cue3D: 'none',
    cueDescription: 'Dotted line',
  },

  // KL trend chart point markers
  kl_hotspot: {
    key: 'kl_hotspot',
    group: 'kl_marker',
    label: 'Hotspot layer',
    shortCode: 'HOT',
    color: '#F43F5E',
    rgb: [244, 63, 94],
    svgPatternIdBase: 'wl-pat-kl-hotspot',
    patternKind: 'shape-triangle',
    dashArray: [],
    glyph: '▲',
    markerShape: 'triangle',
    cue3D: 'none',
    cueDescription: 'Triangle marker',
  },
  kl_modified: {
    key: 'kl_modified',
    group: 'kl_marker',
    label: 'Modified layer',
    shortCode: 'MOD',
    color: '#F59E0B',
    rgb: [245, 158, 11],
    svgPatternIdBase: 'wl-pat-kl-modified',
    patternKind: 'shape-diamond',
    dashArray: [],
    glyph: '◆',
    markerShape: 'diamond',
    cue3D: 'none',
    cueDescription: 'Diamond marker',
  },
  kl_swapped: {
    key: 'kl_swapped',
    group: 'kl_marker',
    label: 'Swapped layer',
    shortCode: 'SWP',
    color: '#C084FC',
    rgb: [192, 132, 252],
    svgPatternIdBase: 'wl-pat-kl-swapped',
    patternKind: 'shape-square',
    dashArray: [],
    glyph: '■',
    markerShape: 'square',
    cue3D: 'none',
    cueDescription: 'Square marker',
  },

  // Expert swap suitability categories (LayerAlignmentMapView)
  suitability_prime_swap: {
    key: 'suitability_prime_swap',
    group: 'alignment_suitability',
    label: 'Prime Swap',
    shortCode: 'PR',
    color: '#10B981',
    rgb: [16, 185, 129],
    svgPatternIdBase: 'wl-pat-suit-prime',
    patternKind: 'diagonal-hatch',
    dashArray: [],
    glyph: '✓',
    markerShape: 'hatch',
    cue3D: 'none',
    cueDescription: 'Diagonal hatch',
  },
  suitability_compatible: {
    key: 'suitability_compatible',
    group: 'alignment_suitability',
    label: 'Compatible',
    shortCode: 'CP',
    color: '#0284C7',
    rgb: [2, 132, 199],
    svgPatternIdBase: 'wl-pat-suit-compat',
    patternKind: 'dot-grid',
    dashArray: [2, 2],
    glyph: '○',
    markerShape: 'circle',
    cue3D: 'none',
    cueDescription: 'Dot pattern',
  },
  suitability_caution: {
    key: 'suitability_caution',
    group: 'alignment_suitability',
    label: 'Caution',
    shortCode: 'CA',
    color: '#F59E0B',
    rgb: [245, 158, 11],
    svgPatternIdBase: 'wl-pat-suit-caution',
    patternKind: 'horizontal-stripe',
    dashArray: [4, 2],
    glyph: '!',
    markerShape: 'stripe',
    cue3D: 'none',
    cueDescription: 'Horizontal stripe',
  },
  suitability_protected: {
    key: 'suitability_protected',
    group: 'alignment_suitability',
    label: 'Protected',
    shortCode: 'PT',
    color: '#475569',
    rgb: [71, 85, 105],
    svgPatternIdBase: 'wl-pat-suit-protected',
    patternKind: 'crosshatch',
    dashArray: [2, 2],
    glyph: '✕',
    markerShape: 'crosshatch',
    cue3D: 'none',
    cueDescription: 'Crosshatch',
  },

  // Depth alignment verdicts (LayerAlignmentMapView)
  verdict_direct_swap: {
    key: 'verdict_direct_swap',
    group: 'alignment_verdict',
    label: 'Direct swap',
    shortCode: '1:1',
    color: '#10B981',
    rgb: [16, 185, 129],
    svgPatternIdBase: 'wl-pat-verd-direct',
    patternKind: 'solid-fill',
    dashArray: [],
    glyph: '✓',
    markerShape: 'solid-cap',
    cue3D: 'none',
    cueDescription: '1:1 code',
  },
  verdict_safe_interpolate: {
    key: 'verdict_safe_interpolate',
    group: 'alignment_verdict',
    label: 'Safe interpolate',
    shortCode: 'INT',
    color: '#0EA5E9',
    rgb: [14, 165, 233],
    svgPatternIdBase: 'wl-pat-verd-interp',
    patternKind: 'dot-grid',
    dashArray: [3, 2],
    glyph: '≈',
    markerShape: 'circle',
    cue3D: 'none',
    cueDescription: 'INT code',
  },
  verdict_subspace_bridge: {
    key: 'verdict_subspace_bridge',
    group: 'alignment_verdict',
    label: 'Subspace bridge',
    shortCode: 'BRG',
    color: '#A855F7',
    rgb: [168, 85, 247],
    svgPatternIdBase: 'wl-pat-verd-bridge',
    patternKind: 'diagonal-hatch',
    dashArray: [5, 2],
    glyph: '⇄',
    markerShape: 'hatch',
    cue3D: 'none',
    cueDescription: 'BRG code',
  },
  verdict_incompatible: {
    key: 'verdict_incompatible',
    group: 'alignment_verdict',
    label: 'Incompatible',
    shortCode: 'INC',
    color: '#F43F5E',
    rgb: [244, 63, 94],
    svgPatternIdBase: 'wl-pat-verd-incompat',
    patternKind: 'crosshatch',
    dashArray: [2, 2],
    glyph: '✕',
    markerShape: 'crosshatch',
    cue3D: 'none',
    cueDescription: 'INC code',
  },

  // Distribution histogram series
  dist_baseline: {
    key: 'dist_baseline',
    group: 'distribution_series',
    label: 'Baseline (striped)',
    shortCode: 'BASE',
    color: '#64748B',
    rgb: [100, 116, 139],
    svgPatternIdBase: 'wl-pat-dist-baseline',
    patternKind: 'diagonal-stripe',
    dashArray: [4, 2],
    glyph: '▨',
    markerShape: 'stripe',
    cue3D: 'none',
    cueDescription: 'Diagonal stripe fill',
  },
  dist_active: {
    key: 'dist_active',
    group: 'distribution_series',
    label: 'Active weights (solid)',
    shortCode: 'ACT',
    color: '#06B6D4',
    rgb: [6, 182, 212],
    svgPatternIdBase: 'wl-pat-dist-active',
    patternKind: 'solid-top-stroke',
    dashArray: [],
    glyph: '■',
    markerShape: 'solid-cap',
    cue3D: 'none',
    cueDescription: 'Solid fill with top cap',
  },
  dist_active_modified: {
    key: 'dist_active_modified',
    group: 'distribution_series',
    label: 'Modified weights (solid + cap)',
    shortCode: 'MOD',
    color: '#F59E0B',
    rgb: [245, 158, 11],
    svgPatternIdBase: 'wl-pat-dist-active-mod',
    patternKind: 'solid-top-stroke',
    dashArray: [5, 2],
    glyph: '▲',
    markerShape: 'square',
    cue3D: 'none',
    cueDescription: 'Solid fill with top cap',
  },

  // BinaryStack bit-field groups (WCAG 2.2 SC 1.4.1 non-color cues)
  bit_sign: {
    key: 'bit_sign',
    group: 'bit_field',
    label: 'Sign',
    shortCode: 'S',
    color: '#FFBE82',
    rgb: [255, 190, 130],
    svgPatternIdBase: 'wl-pat-bit-sign',
    patternKind: 'solid-top-stroke',
    dashArray: [],
    glyph: '±',
    markerShape: 'diamond',
    cue3D: 'none',
    cueDescription: 'Solid border and diamond swatch',
  },
  bit_exponent: {
    key: 'bit_exponent',
    group: 'bit_field',
    label: 'Exponent',
    shortCode: 'E',
    color: '#BCABFF',
    rgb: [188, 171, 255],
    svgPatternIdBase: 'wl-pat-bit-exponent',
    patternKind: 'dashed-line',
    dashArray: [5, 3],
    glyph: '×2',
    markerShape: 'triangle',
    cue3D: 'none',
    cueDescription: 'Dashed border and triangle swatch',
  },
  bit_mantissa: {
    key: 'bit_mantissa',
    group: 'bit_field',
    label: 'Fraction',
    shortCode: 'F',
    color: '#6AEFCF',
    rgb: [106, 239, 207],
    svgPatternIdBase: 'wl-pat-bit-mantissa',
    patternKind: 'dotted-line',
    dashArray: [2, 2],
    glyph: '.f',
    markerShape: 'circle',
    cue3D: 'none',
    cueDescription: 'Dotted border and circle swatch',
  },
  bit_scale: {
    key: 'bit_scale',
    group: 'bit_field',
    label: 'Scale',
    shortCode: 'SC',
    color: '#FBBF24',
    rgb: [251, 191, 36],
    svgPatternIdBase: 'wl-pat-bit-scale',
    patternKind: 'horizontal-stripe',
    dashArray: [4, 2],
    glyph: '×s',
    markerShape: 'square',
    cue3D: 'none',
    cueDescription: 'Double border and square swatch',
  },
  bit_nibble: {
    key: 'bit_nibble',
    group: 'bit_field',
    label: 'Nibble',
    shortCode: 'Q4',
    color: '#38BDF8',
    rgb: [56, 189, 248],
    svgPatternIdBase: 'wl-pat-bit-nibble',
    patternKind: 'dot-grid',
    dashArray: [3, 2],
    glyph: '4b',
    markerShape: 'bracket',
    cue3D: 'none',
    cueDescription: 'Split nibble pair and bracket swatch',
  },
};

export function getEncodingToken(key: VisualEncodingKey): VisualEncodingToken {
  return VISUAL_ENCODING_TOKENS[key];
}

export function getGroupTokens(group: VisualEncodingGroup): VisualEncodingToken[] {
  return Object.values(VISUAL_ENCODING_TOKENS).filter((t) => t.group === group);
}

/**
 * Generates a collision-free SVG <pattern> ID namespaced per component instance.
 */
export function getNamespacedPatternId(namespace: string, key: VisualEncodingKey): string {
  const safeNs = namespace.replace(/[^a-zA-Z0-9_-]/g, '') || 'default';
  return `${VISUAL_ENCODING_TOKENS[key].svgPatternIdBase}-${safeNs}`;
}

/**
 * Concise, consistent accessible state suffix for screen readers (WCAG 2.2 SC 1.3.1 / G117 / G205).
 */
export function formatAccessibleStateSuffix(state: {
  isModified?: boolean;
  isBlastRadius?: boolean;
  isUnavailable?: boolean;
  isNonFinite?: boolean;
  verdictLabel?: string;
}): string {
  const parts: string[] = [];
  if (state.isUnavailable) parts.push('unavailable');
  if (state.isNonFinite) parts.push('non-finite');
  if (state.isModified) parts.push('modified');
  if (state.isBlastRadius) parts.push('blast radius');
  if (state.verdictLabel) parts.push(state.verdictLabel.toLowerCase());
  return parts.join(', ');
}

const canvasTileCache = new Map<string, HTMLCanvasElement>();

/**
 * Draws a deterministic 2D canvas pattern tile for a given encoding token.
 * Designed to read clearly in both full color and grayscale.
 */
export function getCanvasPatternTile(
  key: VisualEncodingKey,
  size = 10,
): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;
  const cacheKey = `${key}:${size}`;
  const cached = canvasTileCache.get(cacheKey);
  if (cached) return cached;

  const tile = document.createElement('canvas');
  tile.width = size;
  tile.height = size;
  const ctx = tile.getContext('2d');
  if (!ctx) return null;

  const token = VISUAL_ENCODING_TOKENS[key];
  ctx.clearRect(0, 0, size, size);

  if (token.patternKind === 'diagonal-hatch' || token.patternKind === 'diagonal-stripe') {
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.72)';
    ctx.lineWidth = Math.max(1, size * 0.14);
    ctx.beginPath();
    ctx.moveTo(-size * 0.25, size * 0.75);
    ctx.lineTo(size * 0.75, -size * 0.25);
    ctx.moveTo(size * 0.25, size * 1.25);
    ctx.lineTo(size * 1.25, size * 0.25);
    ctx.stroke();
  } else if (token.patternKind === 'crosshatch') {
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.88)';
    ctx.lineWidth = Math.max(1, size * 0.14);
    ctx.beginPath();
    ctx.moveTo(0, size);
    ctx.lineTo(size, 0);
    ctx.moveTo(0, 0);
    ctx.lineTo(size, size);
    ctx.stroke();
  } else if (token.patternKind === 'dotted-bracket') {
    ctx.fillStyle = 'rgba(254, 243, 199, 0.9)';
    const dot = Math.max(1.2, size * 0.18);
    ctx.fillRect(1, 1, dot, dot);
    ctx.fillRect(size - dot - 1, size - dot - 1, dot, dot);
  } else if (token.patternKind === 'dot-grid') {
    ctx.fillStyle = 'rgba(248, 250, 252, 0.75)';
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.5, Math.max(1, size * 0.16), 0, Math.PI * 2);
    ctx.fill();
  } else if (token.patternKind === 'horizontal-stripe') {
    ctx.strokeStyle = 'rgba(248, 250, 252, 0.72)';
    ctx.lineWidth = Math.max(1, size * 0.16);
    ctx.beginPath();
    ctx.moveTo(0, size * 0.5);
    ctx.lineTo(size, size * 0.5);
    ctx.stroke();
  } else {
    ctx.strokeStyle = token.color;
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, size - 1, size - 1);
  }

  canvasTileCache.set(cacheKey, tile);
  return tile;
}

/**
 * Returns a cached CanvasPattern bound to the provided 2D rendering context.
 */
export function createCachedCanvasPattern(
  ctx: CanvasRenderingContext2D,
  key: VisualEncodingKey,
  size = 10,
): CanvasPattern | null {
  const tile = getCanvasPatternTile(key, size);
  if (!tile) return null;
  return ctx.createPattern(tile, 'repeat');
}
