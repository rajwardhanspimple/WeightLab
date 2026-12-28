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
  | 'provenance'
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
  | 'provenance_loaded_real_bytes'
  | 'provenance_sampled_bytes'
  | 'provenance_synthetic_demo'
  | 'provenance_structural_inference'
  | 'provenance_measured_runtime_telemetry'
  | 'provenance_unavailable_bytes'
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

type TokenTuple = readonly [
  VisualEncodingGroup,
  string,
  string,
  string,
  string,
  VisualPatternKind,
  readonly number[],
  string,
  MarkerShape,
  ThreeDCueKind,
  string,
  (readonly [number, number, number])?,
];

const hexRgb = (hex: string): readonly [number, number, number] => [
  parseInt(hex.slice(1, 3), 16),
  parseInt(hex.slice(3, 5), 16),
  parseInt(hex.slice(5, 7), 16),
];

const TOKEN_TABLE: Record<VisualEncodingKey, TokenTuple> = {
  // Matrix / cell diagnostic states
  unavailable: ['matrix_state', 'Unavailable', 'N/A', '#475569', 'unavailable', 'diagonal-hatch', [4, 4], '∅', 'hatch', 'flat-hatch', 'Diagonal hatch', [47, 57, 73]],
  nonfinite: ['matrix_state', 'Non-finite (NaN/Inf)', 'NaN', '#F43F5E', 'nonfinite', 'crosshatch', [2, 2], '×', 'crosshatch', 'pyramid-marker', 'Crosshatch'],
  blast_radius: ['matrix_state', 'Blast radius', 'BR', '#F59E0B', 'blast-radius', 'dotted-bracket', [2, 2], '◈', 'bracket', 'ring-beacon', 'Dotted brackets'],
  modified: ['matrix_state', 'Modified', 'MOD', '#F59E0B', 'modified', 'corner-tick', [5, 3], 'Δ', 'diamond', 'bevel-collar', 'Delta badge'],
  // Neuron / synapse edge signs
  nonnegative_edge: ['neuron_edge', 'Nonnegative stored coefficient (solid)', '>=0', '#22D3EE', 'nonneg-edge', 'solid-line', [], '+', 'line-solid', 'solid-line', 'Solid line'],
  negative_edge: ['neuron_edge', 'Negative stored coefficient (dashed)', '<0', '#F59E0B', 'neg-edge', 'dashed-line', [6, 4], '−', 'line-dashed', 'dashed-line', 'Dashed line'],
  // MoE expert health grades
  health_best: ['moe_health', 'Best Core', 'BEST', '#10B981', 'health-best', 'shape-star', [], '★', 'star', 'crown-cap', 'Crown cap'],
  health_healthy: ['moe_health', 'Healthy', 'HLTH', '#38BDF8', 'health-healthy', 'shape-circle', [], '●', 'circle', 'dome-cap', 'Dome cap'],
  health_redundant: ['moe_health', 'Redundant', 'REDN', '#F59E0B', 'health-redundant', 'shape-triangle', [4, 2], '▲', 'triangle', 'wedge-cap', 'Wedge cap'],
  health_degrading: ['moe_health', 'Degrading', 'DEGR', '#F43F5E', 'health-degrading', 'shape-cross', [2, 2], '✕', 'cross', 'spike-collar', 'Spike collar'],
  health_na: ['moe_health', 'Unmeasured', 'N/A', '#64748B', 'health-na', 'diagonal-hatch', [3, 3], '—', 'hatch', 'flat-cap', 'Flat cap'],
  // MoE operational states
  moe_selected: ['moe_state', 'Selected', 'SEL', '#22D3EE', 'moe-selected', 'wireframe-frame', [], '◎', 'ring', 'wireframe-halo', 'Wireframe halo'],
  moe_topk: ['moe_state', 'Top-K', 'TOPK', '#34D399', 'moe-topk', 'double-ring', [], '▲', 'triangle', 'tall-crown', 'Crown peak'],
  moe_edited: ['moe_state', 'Edited', 'EDIT', '#F59E0B', 'moe-edited', 'corner-tick', [5, 3], 'Δ', 'square', 'bevel-collar', 'Bevel collar'],
  moe_pasted: ['moe_state', 'Pasted', 'PAST', '#E879F9', 'moe-pasted', 'double-band', [4, 2], '⊞', 'circle', 'double-collar', 'Double collar'],
  moe_cross_arch: ['moe_state', 'Cross-Arch', 'XARC', '#A855F7', 'moe-xarch', 'shape-diamond', [6, 2], '❖', 'diamond', 'diamond-cap', 'Diamond cap'],
  moe_ablated: ['moe_state', 'Ablated', 'ABLT', '#F43F5E', 'moe-ablated', 'crosshatch', [2, 2], '✕', 'cross', 'cross-collar', 'Cross collar'],
  moe_binary_delta: ['moe_state', 'Binary Δ', 'ΔB', '#A855F7', 'moe-delta', 'shape-star', [3, 2], '◇', 'star', 'octahedron-beacon', 'Floating beacon'],
  // KL trend chart series
  kl_mean: ['kl_series', 'Mean-KL (solid)', 'MEAN', '#22D3EE', 'kl-mean', 'solid-line', [], '—', 'line-solid', 'solid-line', 'Solid line'],
  kl_max: ['kl_series', 'Max-KL (dashed)', 'MAX', '#F59E0B', 'kl-max', 'dashed-line', [6, 4], '┄', 'line-dashed', 'dashed-line', 'Dashed line'],
  kl_threshold: ['kl_series', 'Threshold (dotted)', 'THR', '#F43F5E', 'kl-threshold', 'dotted-line', [2, 3], '⋯', 'line-dotted', 'none', 'Dotted line'],
  // KL trend chart point markers
  kl_hotspot: ['kl_marker', 'Hotspot layer', 'HOT', '#F43F5E', 'kl-hotspot', 'shape-triangle', [], '▲', 'triangle', 'none', 'Triangle marker'],
  kl_modified: ['kl_marker', 'Modified layer', 'MOD', '#F59E0B', 'kl-modified', 'shape-diamond', [], '◆', 'diamond', 'none', 'Diamond marker'],
  kl_swapped: ['kl_marker', 'Swapped layer', 'SWP', '#C084FC', 'kl-swapped', 'shape-square', [], '■', 'square', 'none', 'Square marker'],
  // Expert swap suitability categories (LayerAlignmentMapView)
  suitability_prime_swap: ['alignment_suitability', 'Prime Swap', 'PR', '#10B981', 'suit-prime', 'diagonal-hatch', [], '✓', 'hatch', 'none', 'Diagonal hatch'],
  suitability_compatible: ['alignment_suitability', 'Compatible', 'CP', '#0284C7', 'suit-compat', 'dot-grid', [2, 2], '○', 'circle', 'none', 'Dot pattern'],
  suitability_caution: ['alignment_suitability', 'Caution', 'CA', '#F59E0B', 'suit-caution', 'horizontal-stripe', [4, 2], '!', 'stripe', 'none', 'Horizontal stripe'],
  suitability_protected: ['alignment_suitability', 'Protected', 'PT', '#475569', 'suit-protected', 'crosshatch', [2, 2], '✕', 'crosshatch', 'none', 'Crosshatch'],
  // Depth alignment verdicts (LayerAlignmentMapView)
  verdict_direct_swap: ['alignment_verdict', 'Direct swap', '1:1', '#10B981', 'verd-direct', 'solid-fill', [], '✓', 'solid-cap', 'none', '1:1 code'],
  verdict_safe_interpolate: ['alignment_verdict', 'Safe interpolate', 'INT', '#0EA5E9', 'verd-interp', 'dot-grid', [3, 2], '≈', 'circle', 'none', 'INT code'],
  verdict_subspace_bridge: ['alignment_verdict', 'Subspace bridge', 'BRG', '#A855F7', 'verd-bridge', 'diagonal-hatch', [5, 2], '⇄', 'hatch', 'none', 'BRG code'],
  verdict_incompatible: ['alignment_verdict', 'Incompatible', 'INC', '#F43F5E', 'verd-incompat', 'crosshatch', [2, 2], '✕', 'crosshatch', 'none', 'INC code'],
  // Distribution histogram series
  dist_baseline: ['distribution_series', 'Baseline (striped)', 'BASE', '#64748B', 'dist-baseline', 'diagonal-stripe', [4, 2], '▨', 'stripe', 'none', 'Diagonal stripe fill'],
  dist_active: ['distribution_series', 'Active weights (solid)', 'ACT', '#06B6D4', 'dist-active', 'solid-top-stroke', [], '■', 'solid-cap', 'none', 'Solid fill with top cap'],
  dist_active_modified: ['distribution_series', 'Modified weights (solid + cap)', 'MOD', '#F59E0B', 'dist-active-mod', 'solid-top-stroke', [5, 2], '▲', 'square', 'none', 'Solid fill with top cap'],
  // Unified data provenance taxonomy (6 states)
  provenance_loaded_real_bytes: ['provenance', 'Loaded real bytes', 'REAL', '#10B981', 'prov-loaded', 'solid-fill', [], '■', 'solid-cap', 'solid-line', 'Solid border · full bytes'],
  provenance_sampled_bytes: ['provenance', 'Sampled bytes', 'SMPL', '#38BDF8', 'prov-sampled', 'dot-grid', [2, 3], '◔', 'line-dotted', 'ring-beacon', 'Dotted border · windowed/preview slice'],
  provenance_synthetic_demo: ['provenance', 'Synthetic demo', 'SYNT', '#F59E0B', 'prov-synthetic', 'diagonal-stripe', [2, 4], '◇', 'stripe', 'wireframe-halo', 'Amber hatch · dotted arcs · wireframe crown'],
  provenance_structural_inference: ['provenance', 'Structural prior', 'STRC', '#22D3EE', 'prov-structural', 'dashed-line', [6, 4], '◎', 'line-dashed', 'dashed-line', 'Dashed arcs · ringed crown'],
  provenance_measured_runtime_telemetry: ['provenance', 'Measured runtime', 'LIVE', '#34D399', 'prov-runtime', 'solid-line', [], '▲', 'line-solid', 'tall-crown', 'Solid arcs · solid crown'],
  provenance_unavailable_bytes: ['provenance', 'Unavailable', 'NONE', '#64748B', 'prov-unavailable', 'diagonal-hatch', [4, 4], '∅', 'hatch', 'flat-hatch', 'Hatched border · unmeasured / no arcs'],
  // BinaryStack bit-field groups (WCAG 2.2 SC 1.4.1 non-color cues)
  bit_sign: ['bit_field', 'Sign', 'S', '#FFBE82', 'bit-sign', 'solid-top-stroke', [], '±', 'diamond', 'none', 'Solid border and diamond swatch'],
  bit_exponent: ['bit_field', 'Exponent', 'E', '#BCABFF', 'bit-exponent', 'dashed-line', [5, 3], '×2', 'triangle', 'none', 'Dashed border and triangle swatch'],
  bit_mantissa: ['bit_field', 'Fraction', 'F', '#6AEFCF', 'bit-mantissa', 'dotted-line', [2, 2], '.f', 'circle', 'none', 'Dotted border and circle swatch'],
  bit_scale: ['bit_field', 'Scale', 'SC', '#FBBF24', 'bit-scale', 'horizontal-stripe', [4, 2], '×s', 'square', 'none', 'Double border and square swatch'],
  bit_nibble: ['bit_field', 'Nibble', 'Q4', '#38BDF8', 'bit-nibble', 'dot-grid', [3, 2], '4b', 'bracket', 'none', 'Split nibble pair and bracket swatch'],
};

export const VISUAL_ENCODING_TOKENS = Object.fromEntries(
  (Object.entries(TOKEN_TABLE) as [VisualEncodingKey, TokenTuple][]).map(([key, t]) => [
    key,
    {
      key,
      group: t[0],
      label: t[1],
      shortCode: t[2],
      color: t[3],
      rgb: t[11] ?? hexRgb(t[3]),
      svgPatternIdBase: `wl-pat-${t[4]}`,
      patternKind: t[5],
      dashArray: t[6],
      glyph: t[7],
      markerShape: t[8],
      cue3D: t[9],
      cueDescription: t[10],
    } satisfies VisualEncodingToken,
  ]),
) as Record<VisualEncodingKey, VisualEncodingToken>;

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
