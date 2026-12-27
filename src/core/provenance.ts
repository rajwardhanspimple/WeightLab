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

const PROVENANCE_ENCODING_KEY_MAP: Record<ProvenanceState, VisualEncodingKey> = {
  loaded_real_bytes: 'provenance_loaded_real_bytes',
  sampled_bytes: 'provenance_sampled_bytes',
  synthetic_demo: 'provenance_synthetic_demo',
  structural_inference: 'provenance_structural_inference',
  measured_runtime_telemetry: 'provenance_measured_runtime_telemetry',
  unavailable_bytes: 'provenance_unavailable_bytes',
};

export function provenanceToEncodingKey(state: ProvenanceState): VisualEncodingKey {
  return PROVENANCE_ENCODING_KEY_MAP[state];
}

export function resolveLoadingSourceForDemo(fixture?: {
  isLiveHf?: boolean;
  hfRepoId?: string;
}): LoadingSourceKind {
  return fixture?.isLiveHf || fixture?.hfRepoId ? 'remote_hf' : 'synthetic_fixture';
}

export function getBootSplashCopy(
  source: LoadingSourceKind,
  loadingMessage: string | null,
): BootSplashCopy {
  if (source === 'synthetic_fixture') {
    return {
      heading: 'Initializing Synthetic Offline Fixture',
      progressLabel: 'Initializing synthetic offline fixture',
      defaultMessage: 'Initializing offline synthetic demo fixture (no downloaded weights)...',
      helperText:
        'Offline synthetic demo fixture — generated locally in browser memory with zero downloaded weights.',
      provenance: 'synthetic_demo',
      badgeLabel: 'Synthetic demo',
      badgeGlyph: '◇',
    };
  }
  if (source === 'local_file') {
    return {
      heading: 'Loading Local Model Weights',
      progressLabel: 'Loading local model weights',
      defaultMessage: loadingMessage ?? 'Reading local checkpoint weights...',
      helperText:
        'Reading local checkpoint bytes directly on-device with zero-RAM streaming for large files.',
      provenance: 'loaded_real_bytes',
      badgeLabel: 'Loaded real bytes',
      badgeGlyph: '■',
    };
  }
  return {
    heading: 'Streaming Remote Model Weights',
    progressLabel: 'Streaming remote model weights',
    defaultMessage: loadingMessage ?? 'Streaming remote checkpoint headers...',
    helperText:
      'Ultra-scale remote repositories (100+ MB shard indexes) stream asynchronously via HTTP Range requests.',
    provenance: 'sampled_bytes',
    badgeLabel: 'Sampled bytes',
    badgeGlyph: '◔',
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
  const allowPreview = input.allowPreviewAsSample ?? true;
  if (input.rawLength <= 0) {
    if (allowPreview && input.hasPreviewBytes) {
      return input.synthetic ? 'synthetic_demo' : 'sampled_bytes';
    }
    return 'unavailable_bytes';
  }
  if (input.synthetic) {
    return 'synthetic_demo';
  }
  if (input.isWindowed || (input.expectedByteLength > 0 && input.rawLength < input.expectedByteLength)) {
    return 'sampled_bytes';
  }
  return 'loaded_real_bytes';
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
  if (layer.isMeasured) {
    return 'structural_inference';
  }
  return 'unavailable_bytes';
}

export function resolveMoEArchitectureProvenance(
  layers: readonly MoELayerProvenanceInput[],
): ProvenanceState {
  let hasStructural = false;
  let hasSynthetic = false;
  for (const layer of layers) {
    const p = resolveMoELayerProvenance(layer);
    if (p === 'measured_runtime_telemetry') return 'measured_runtime_telemetry';
    if (p === 'structural_inference') hasStructural = true;
    else if (p === 'synthetic_demo') hasSynthetic = true;
  }
  if (hasStructural) return 'structural_inference';
  if (hasSynthetic) return 'synthetic_demo';
  return 'unavailable_bytes';
}
