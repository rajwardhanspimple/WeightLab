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

export const PROVENANCE_STATES: readonly ProvenanceState[] = [
  'loaded_real_bytes',
  'sampled_bytes',
  'synthetic_demo',
  'structural_inference',
  'measured_runtime_telemetry',
  'unavailable_bytes',
] as const;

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
  isLiveHf?: boolean;
  hfRepoId?: string;
}): LoadingSourceKind {
  return fixture?.isLiveHf || fixture?.hfRepoId ? 'remote_hf' : 'synthetic_fixture';
}

const BOOT_COPY: Record<LoadingSourceKind, readonly [string, string, string, ProvenanceState, string, string]> = {
  synthetic_fixture: [
    'Initializing Synthetic Offline Fixture',
    'Initializing synthetic offline fixture (no downloaded weights)...',
    'Generated locally in browser memory with zero downloaded weights.',
    'synthetic_demo',
    'Synthetic demo',
    '◇',
  ],
  local_file: [
    'Loading Local Model Weights',
    'Reading local checkpoint weights...',
    'Reading local checkpoint bytes on-device.',
    'loaded_real_bytes',
    'Loaded real bytes',
    '■',
  ],
  remote_hf: [
    'Streaming Remote Model Weights',
    'Streaming remote checkpoint headers...',
    'Streaming remote checkpoint shards via HTTP Range requests.',
    'sampled_bytes',
    'Sampled bytes',
    '◔',
  ],
};

export function getBootSplashCopy(
  source: LoadingSourceKind,
  loadingMessage: string | null,
): BootSplashCopy {
  const [heading, fallbackMsg, helperText, provenance, badgeLabel, badgeGlyph] = BOOT_COPY[source];
  return {
    heading,
    progressLabel: heading[0] + heading.slice(1).toLowerCase(),
    defaultMessage: source === 'synthetic_fixture' ? fallbackMsg : (loadingMessage ?? fallbackMsg),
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
      ? (input.synthetic ? 'synthetic_demo' : 'sampled_bytes')
      : 'unavailable_bytes';
  }
  if (input.synthetic) return 'synthetic_demo';
  return input.isWindowed || (input.expectedByteLength > 0 && input.rawLength < input.expectedByteLength)
    ? 'sampled_bytes'
    : 'loaded_real_bytes';
}

export interface MoELayerProvenanceInput {
  isMeasured?: boolean;
  isSyntheticDemo?: boolean;
  hasMeasuredRoutingSidecar?: boolean;
  realMetricKind?: 'hf_router_bias' | 'hf_router_weight_l2' | 'measured_routing_sidecar' | string;
  provenance?: ProvenanceState;
}

export function resolveMoELayerProvenance(layer?: MoELayerProvenanceInput | null): ProvenanceState {
  if (!layer) return 'unavailable_bytes';
  if (layer.provenance) return layer.provenance;
  if (layer.isSyntheticDemo) return 'synthetic_demo';
  if (layer.hasMeasuredRoutingSidecar || layer.realMetricKind === 'measured_routing_sidecar') {
    return 'measured_runtime_telemetry';
  }
  return layer.isMeasured ? 'structural_inference' : 'unavailable_bytes';
}

export function resolveMoEArchitectureProvenance(
  layers: readonly MoELayerProvenanceInput[],
): ProvenanceState {
  let best: ProvenanceState = 'unavailable_bytes';
  for (const layer of layers) {
    const p = resolveMoELayerProvenance(layer);
    if (p === 'measured_runtime_telemetry') return p;
    if (p === 'structural_inference' || (p === 'synthetic_demo' && best === 'unavailable_bytes')) best = p;
  }
  return best;
}
