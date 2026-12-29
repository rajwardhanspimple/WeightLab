import type { VisualEncodingKey } from './visualEncoding';

/**
 * Shared six-state data provenance taxonomy across WeightLab views.
 */
export type ProvenanceState =
  | 'loaded_real_bytes'
  | 'sampled_bytes'
  | 'synthetic_demo'
  | 'structural_inference'
  | 'measured_runtime_telemetry'
  | 'unavailable_bytes';

const REAL = 'loaded_real_bytes' as const;
const SMPL = 'sampled_bytes' as const;
const SYNT = 'synthetic_demo' as const;
const STRC = 'structural_inference' as const;
const LIVE = 'measured_runtime_telemetry' as const;
const NONE = 'unavailable_bytes' as const;

export const PROVENANCE_STATES: readonly ProvenanceState[] = [REAL, SMPL, SYNT, STRC, LIVE, NONE];

export type LoadingSourceKind = 'synthetic_fixture' | 'local_file' | 'remote_hf';

export interface BootSplashCopy {
  heading: string;
  progressLabel: string;
  defaultMessage: string;
  helperText: string;
  provenance: ProvenanceState;
  badgeLabel: string;
  badgeGlyph: string;
}

export function provenanceToEncodingKey(state: ProvenanceState): VisualEncodingKey {
  return `provenance_${state}` as VisualEncodingKey;
}

export function resolveLoadingSourceForDemo(fixture?: {
  id?: string;
  isLiveHf?: boolean;
  hfRepoId?: string;
}): LoadingSourceKind {
  return fixture?.isLiveHf || fixture?.hfRepoId ? 'remote_hf' : fixture?.id === 'qwen25_excerpt' ? 'local_file' : 'synthetic_fixture';
}

const BOOT_COPY: Record<LoadingSourceKind, readonly [string, string, ProvenanceState, string, string]> = {
  synthetic_fixture: ['Initializing Synthetic Offline Fixture', 'Generated locally in memory (zero downloaded weights).', SYNT, 'Synthetic demo', '◇'],
  local_file: ['Loading Local Model Weights', 'Reading local checkpoint bytes on-device.', REAL, 'Loaded real bytes', '■'],
  remote_hf: ['Streaming Remote Model Weights', 'Streaming remote checkpoint shards via HTTP Range.', SMPL, 'Sampled bytes', '◔'],
};

export function getBootSplashCopy(
  source: LoadingSourceKind,
  loadingMessage: string | null,
): BootSplashCopy {
  const [heading, helperText, provenance, badgeLabel, badgeGlyph] = BOOT_COPY[source];
  const progressLabel = heading[0] + heading.slice(1).toLowerCase();
  return {
    heading,
    progressLabel,
    defaultMessage: source === 'synthetic_fixture' ? `${progressLabel}...` : (loadingMessage ?? `${progressLabel}...`),
    helperText,
    provenance,
    badgeLabel,
    badgeGlyph,
  };
}

export function resolveTensorByteProvenance(input: {
  synthetic: boolean;
  rawLength: number;
  expectedByteLength: number;
  hasPreviewBytes: boolean;
  isWindowed: boolean;
  allowPreviewAsSample?: boolean;
}): ProvenanceState {
  if (input.rawLength <= 0) {
    return (input.allowPreviewAsSample ?? true) && input.hasPreviewBytes
      ? (input.synthetic ? SYNT : SMPL)
      : NONE;
  }
  if (input.synthetic) return SYNT;
  return input.isWindowed || (input.expectedByteLength > 0 && input.rawLength < input.expectedByteLength) ? SMPL : REAL;
}

export interface MoELayerProvenanceInput {
  isMeasured?: boolean;
  isSyntheticDemo?: boolean;
  hasMeasuredRoutingSidecar?: boolean;
  realMetricKind?: 'hf_router_bias' | 'hf_router_weight_l2' | 'measured_routing_sidecar' | string;
  provenance?: ProvenanceState;
}

export function resolveMoELayerProvenance(layer?: MoELayerProvenanceInput | null): ProvenanceState {
  if (!layer) return NONE;
  if (layer.provenance) return layer.provenance;
  if (layer.isSyntheticDemo) return SYNT;
  if (layer.hasMeasuredRoutingSidecar || layer.realMetricKind === 'measured_routing_sidecar') return LIVE;
  return layer.isMeasured ? STRC : NONE;
}

export function resolveMoEArchitectureProvenance(
  layers: readonly MoELayerProvenanceInput[],
): ProvenanceState {
  let best: ProvenanceState = NONE;
  for (const layer of layers) {
    const p = resolveMoELayerProvenance(layer);
    if (p === LIVE) return p;
    if (p === STRC || (p === SYNT && best === NONE)) best = p;
  }
  return best;
}
