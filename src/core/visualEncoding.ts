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
  string,
  string,
  string,
  VisualPatternKind,
  readonly number[] | 0,
  string,
  MarkerShape,
  ThreeDCueKind | 0,
  string,
  (readonly [number, number, number])?,
];

const hexRgb = (hex: string): readonly [number, number, number] => [
  parseInt(hex.slice(1, 3), 16),
  parseInt(hex.slice(3, 5), 16),
  parseInt(hex.slice(5, 7), 16),
];

const TOKEN_GROUPS: readonly (readonly [VisualEncodingGroup, Partial<Record<VisualEncodingKey, TokenTuple>>])[] = [
  ['matrix_state', {
    unavailable: ['Unavailable', 'N/A', '#475569', 'diagonal-hatch', [4, 4], '∅', 'hatch', 'flat-hatch', 'Diagonal hatch', [47, 57, 73]],
    nonfinite: ['Non-finite (NaN/Inf)', 'NaN', '#F43F5E', 'crosshatch', [2, 2], '×', 'crosshatch', 'pyramid-marker', 'Crosshatch'],
    blast_radius: ['Blast radius', 'BR', '#F59E0B', 'dotted-bracket', [2, 2], '◈', 'bracket', 'ring-beacon', 'Dotted brackets'],
    modified: ['Modified', 'MOD', '#F59E0B', 'corner-tick', [5, 3], 'Δ', 'diamond', 'bevel-collar', 'Delta badge'],
  }],
  ['neuron_edge', {
    nonnegative_edge: ['Nonnegative stored coefficient (solid)', '>=0', '#22D3EE', 'solid-line', 0, '+', 'line-solid', 'solid-line', 'Solid line'],
    negative_edge: ['Negative stored coefficient (dashed)', '<0', '#F59E0B', 'dashed-line', [6, 4], '−', 'line-dashed', 'dashed-line', 'Dashed line'],
  }],
  ['moe_health', {
    health_best: ['Best Core', 'BEST', '#10B981', 'shape-star', 0, '★', 'star', 'crown-cap', 'Crown cap'],
    health_healthy: ['Healthy', 'HLTH', '#38BDF8', 'shape-circle', 0, '●', 'circle', 'dome-cap', 'Dome cap'],
    health_redundant: ['Redundant', 'REDN', '#F59E0B', 'shape-triangle', [4, 2], '▲', 'triangle', 'wedge-cap', 'Wedge cap'],
    health_degrading: ['Degrading', 'DEGR', '#F43F5E', 'shape-cross', [2, 2], '✕', 'cross', 'spike-collar', 'Spike collar'],
    health_na: ['Unmeasured', 'N/A', '#64748B', 'diagonal-hatch', [3, 3], '—', 'hatch', 'flat-cap', 'Flat cap'],
  }],
  ['moe_state', {
    moe_selected: ['Selected', 'SEL', '#22D3EE', 'wireframe-frame', 0, '◎', 'ring', 'wireframe-halo', 'Wireframe halo'],
    moe_topk: ['Top-K', 'TOPK', '#34D399', 'double-ring', 0, '▲', 'triangle', 'tall-crown', 'Crown peak'],
    moe_edited: ['Edited', 'EDIT', '#F59E0B', 'corner-tick', [5, 3], 'Δ', 'square', 'bevel-collar', 'Bevel collar'],
    moe_pasted: ['Pasted', 'PAST', '#E879F9', 'double-band', [4, 2], '⊞', 'circle', 'double-collar', 'Double collar'],
    moe_cross_arch: ['Cross-Arch', 'XARC', '#A855F7', 'shape-diamond', [6, 2], '❖', 'diamond', 'diamond-cap', 'Diamond cap'],
    moe_ablated: ['Ablated', 'ABLT', '#F43F5E', 'crosshatch', [2, 2], '✕', 'cross', 'cross-collar', 'Cross collar'],
    moe_binary_delta: ['Binary Δ', 'ΔB', '#A855F7', 'shape-star', [3, 2], '◇', 'star', 'octahedron-beacon', 'Floating beacon'],
  }],
  ['kl_series', {
    kl_mean: ['Mean-KL (solid)', 'MEAN', '#22D3EE', 'solid-line', 0, '—', 'line-solid', 'solid-line', 'Solid line'],
    kl_max: ['Max-KL (dashed)', 'MAX', '#F59E0B', 'dashed-line', [6, 4], '┄', 'line-dashed', 'dashed-line', 'Dashed line'],
    kl_threshold: ['Threshold (dotted)', 'THR', '#F43F5E', 'dotted-line', [2, 3], '⋯', 'line-dotted', 0, 'Dotted line'],
  }],
  ['kl_marker', {
    kl_hotspot: ['Hotspot layer', 'HOT', '#F43F5E', 'shape-triangle', 0, '▲', 'triangle', 0, 'Triangle marker'],
    kl_modified: ['Modified layer', 'MOD', '#F59E0B', 'shape-diamond', 0, '◆', 'diamond', 0, 'Diamond marker'],
    kl_swapped: ['Swapped layer', 'SWP', '#C084FC', 'shape-square', 0, '■', 'square', 0, 'Square marker'],
  }],
  ['alignment_suitability', {
    suitability_prime_swap: ['Prime Swap', 'PR', '#10B981', 'diagonal-hatch', 0, '✓', 'hatch', 0, 'Diagonal hatch'],
    suitability_compatible: ['Compatible', 'CP', '#0284C7', 'dot-grid', [2, 2], '○', 'circle', 0, 'Dot pattern'],
    suitability_caution: ['Caution', 'CA', '#F59E0B', 'horizontal-stripe', [4, 2], '!', 'stripe', 0, 'Horizontal stripe'],
    suitability_protected: ['Protected', 'PT', '#475569', 'crosshatch', [2, 2], '✕', 'crosshatch', 0, 'Crosshatch'],
  }],
  ['alignment_verdict', {
    verdict_direct_swap: ['Direct swap', '1:1', '#10B981', 'solid-fill', 0, '✓', 'solid-cap', 0, '1:1 code'],
    verdict_safe_interpolate: ['Safe interpolate', 'INT', '#0EA5E9', 'dot-grid', [3, 2], '≈', 'circle', 0, 'INT code'],
    verdict_subspace_bridge: ['Subspace bridge', 'BRG', '#A855F7', 'diagonal-hatch', [5, 2], '⇄', 'hatch', 0, 'BRG code'],
    verdict_incompatible: ['Incompatible', 'INC', '#F43F5E', 'crosshatch', [2, 2], '✕', 'crosshatch', 0, 'INC code'],
  }],
  ['distribution_series', {
    dist_baseline: ['Baseline (striped)', 'BASE', '#64748B', 'diagonal-stripe', [4, 2], '▨', 'stripe', 0, 'Diagonal stripe fill'],
    dist_active: ['Active weights (solid)', 'ACT', '#06B6D4', 'solid-top-stroke', 0, '■', 'solid-cap', 0, 'Solid fill with top cap'],
    dist_active_modified: ['Modified weights (solid + cap)', 'MOD', '#F59E0B', 'solid-top-stroke', [5, 2], '▲', 'square', 0, 'Solid fill with top cap'],
  }],
  ['provenance', {
    provenance_loaded_real_bytes: ['Loaded real bytes', 'REAL', '#10B981', 'solid-fill', 0, '■', 'solid-cap', 'solid-line', 'Solid · full bytes'],
    provenance_sampled_bytes: ['Sampled bytes', 'SMPL', '#38BDF8', 'dot-grid', [2, 3], '◔', 'line-dotted', 'ring-beacon', 'Dotted · slice'],
    provenance_synthetic_demo: ['Synthetic demo', 'SYNT', '#F59E0B', 'diagonal-stripe', [2, 4], '◇', 'stripe', 'wireframe-halo', 'Hatch · dotted · wireframe'],
    provenance_structural_inference: ['Structural prior', 'STRC', '#22D3EE', 'dashed-line', [6, 4], '◎', 'line-dashed', 'dashed-line', 'Dashed · ringed'],
    provenance_measured_runtime_telemetry: ['Measured runtime', 'LIVE', '#34D399', 'solid-line', 0, '▲', 'line-solid', 'tall-crown', 'Solid · crown'],
    provenance_unavailable_bytes: ['Unavailable', 'NONE', '#64748B', 'diagonal-hatch', [4, 4], '∅', 'hatch', 'flat-hatch', 'Hatched · unmeasured'],
  }],
  ['bit_field', {
    bit_sign: ['Sign', 'S', '#FFBE82', 'solid-top-stroke', 0, '±', 'diamond', 0, 'Solid · diamond'],
    bit_exponent: ['Exponent', 'E', '#BCABFF', 'dashed-line', [5, 3], '×2', 'triangle', 0, 'Dashed · triangle'],
    bit_mantissa: ['Fraction', 'F', '#6AEFCF', 'dotted-line', [2, 2], '.f', 'circle', 0, 'Dotted · circle'],
    bit_scale: ['Scale', 'SC', '#FBBF24', 'horizontal-stripe', [4, 2], '×s', 'square', 0, 'Double · square'],
    bit_nibble: ['Nibble', 'Q4', '#38BDF8', 'dot-grid', [3, 2], '4b', 'bracket', 0, 'Split nibble · bracket'],
  }],
];

export const VISUAL_ENCODING_TOKENS = Object.fromEntries(
  TOKEN_GROUPS.flatMap(([group, entries]) =>
    (Object.entries(entries) as [VisualEncodingKey, TokenTuple][]).map(([key, t]) => [
      key,
      {
        key,
        group,
        label: t[0],
        shortCode: t[1],
        color: t[2],
        rgb: t[9] ?? hexRgb(t[2]),
        svgPatternIdBase: `wl-pat-${key.replace(/_/g, '-')}`,
        patternKind: t[3],
        dashArray: t[4] || [],
        glyph: t[5],
        markerShape: t[6],
        cue3D: t[7] || 'none',
        cueDescription: t[8],
      } satisfies VisualEncodingToken,
    ]),
  ),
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

  const k = VISUAL_ENCODING_TOKENS[key].patternKind;
  ctx.clearRect(0, 0, size, size);
  const seg = (color: string, w: number, pts: number[]) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(1, size * w);
    ctx.beginPath();
    for (let i = 0; i < pts.length; i += 4) { ctx.moveTo(pts[i], pts[i + 1]); ctx.lineTo(pts[i + 2], pts[i + 3]); }
    ctx.stroke();
  };
  if (k === 'diagonal-hatch' || k === 'diagonal-stripe') {
    seg('rgba(226, 232, 240, 0.72)', 0.14, [-size * 0.25, size * 0.75, size * 0.75, -size * 0.25, size * 0.25, size * 1.25, size * 1.25, size * 0.25]);
  } else if (k === 'crosshatch') {
    seg('rgba(255, 255, 255, 0.88)', 0.14, [0, size, size, 0, 0, 0, size, size]);
  } else if (k === 'dotted-bracket') {
    ctx.fillStyle = 'rgba(254, 243, 199, 0.9)';
    const dot = Math.max(1.2, size * 0.18);
    ctx.fillRect(1, 1, dot, dot);
    ctx.fillRect(size - dot - 1, size - dot - 1, dot, dot);
  } else if (k === 'dot-grid') {
    ctx.fillStyle = 'rgba(248, 250, 252, 0.75)';
    ctx.beginPath();
    ctx.arc(size * 0.5, size * 0.5, Math.max(1, size * 0.16), 0, Math.PI * 2);
    ctx.fill();
  } else if (k === 'horizontal-stripe') {
    seg('rgba(248, 250, 252, 0.72)', 0.16, [0, size * 0.5, size, size * 0.5]);
  } else {
    ctx.strokeStyle = VISUAL_ENCODING_TOKENS[key].color;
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
