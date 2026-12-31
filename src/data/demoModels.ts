import { parseSafetensors } from '../core/formats/formatsCodec';
import { HF_LIVE_PRESETS } from '../core/huggingface/hfLivePresets';
import { loadHfLiveLoader } from '../engines/lazyEngines';
import { readQwenWeights } from './qwenWeights';
import type { UnifiedModel } from '../core/types';

export const DEFAULT_STARTUP_DEMO_ID = 'qwen25_excerpt';
export type DemoModelId = typeof DEFAULT_STARTUP_DEMO_ID | (typeof HF_LIVE_PRESETS)[number]['demoId'];

export type DemoFixtureGroup = 'compact' | 'live_hf';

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
  {
    id: DEFAULT_STARTUP_DEMO_ID,
    fileName: 'Qwen2.5-0.5B-excerpt.safetensors',
    label: 'Qwen2.5-0.5B excerpt',
    format: 'SafeTensors',
    summary: 'Three 64 × 64 slices of trained BF16 attention weights from layer 0',
    group: 'compact',
  },
  ...LIVE_HF_FIXTURES,
];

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
  if (!fixture || id !== DEFAULT_STARTUP_DEMO_ID) {
    throw new Error('This sample is unavailable. Open a local checkpoint instead.');
  }
  return parseSafetensors(await readQwenWeights(), fixture.fileName);
}
