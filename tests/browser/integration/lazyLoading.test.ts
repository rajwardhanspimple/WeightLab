import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { HF_LIVE_PRESETS as presetsDirect } from '../../../src/core/huggingface/hfLivePresets';
import { HF_LIVE_PRESETS as presetsReexport } from '../../../src/core/huggingface/hfLiveLoader';
import {
  makeExpertIdKey as idKeyDirect,
  makeExpertSliceKey as sliceKeyDirect,
  parseExpertSliceKey as parseSliceKeyDirect,
} from '../../../src/engines/moe/moeKeys';
import {
  makeExpertIdKey as idKeyReexport,
  makeExpertSliceKey as sliceKeyReexport,
  parseExpertSliceKey as parseSliceKeyReexport,
} from '../../../src/engines/moe/moeEngine';
import { resolveBaseTensorFloats as resolveFloatsDirect } from '../../../src/core/storage/tensorValues';
import { resolveBaseTensorFloats as resolveFloatsReexport } from '../../../src/core/formats/wmapCodec';
import {
  loadByotTelemetry,
  loadExpertEvaluator,
  loadExpertProfile,
  loadExpertStrategy,
  loadHfLiveLoader,
  loadHopeSolver,
  loadMoeEngine,
  loadMoeHealthEngine,
  loadMoexCodec,
  loadPatchAlgebra,
  loadStructureVerifier,
  loadWmapCodec,
} from '../../../src/engines/lazyEngines';
import { loadDemoModel } from '../fixtures/testModelFixtures';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');

/**
 * Match static runtime (non-type-only) ES imports from a given module suffix.
 * Allows `import type { ... } from '...'` and dynamic `import('...')`.
 */
function hasStaticRuntimeImport(source: string, modulePathFragment: string): boolean {
  const escaped = modulePathFragment.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp(
    `^\\s*import\\s+(?!type\\b)[^;]*from\\s+['"][^'"]*${escaped}['"]`,
    'gm',
  );
  return re.test(source);
}

test('useWeightLabStore.ts has zero eager static runtime imports of secondary engines', () => {
  const storeSource = fs.readFileSync(path.join(ROOT_DIR, 'src/state/useWeightLabStore.ts'), 'utf8');
  const forbiddenEngines = [
    'hfLiveLoader',
    'expertEvaluator',
    'expertStrategy',
    'expertProfile',
    'moeHealthEngine',
    'moexCodec',
    'moeEngine',
    'wmapCodec',
    'patchAlgebra',
    'structureVerifier',
    'byotTelemetry',
    'hopeSolver',
  ];

  for (const mod of forbiddenEngines) {
    assert.equal(
      hasStaticRuntimeImport(storeSource, mod),
      false,
      `useWeightLabStore.ts must not eagerly import runtime symbols from ${mod}`,
    );
  }
});

test('demoModels.ts has zero eager static runtime imports of hfLiveLoader or wmapCodec', () => {
  const demoSource = fs.readFileSync(path.join(ROOT_DIR, 'src/data/demoModels.ts'), 'utf8');
  assert.equal(hasStaticRuntimeImport(demoSource, 'hfLiveLoader'), false);
  assert.equal(hasStaticRuntimeImport(demoSource, 'wmapCodec'), false);
});

test('App.tsx lazy-loads DistributionView, HeatmapCanvas, and NumericGrid', () => {
  const appSource = fs.readFileSync(path.join(ROOT_DIR, 'src/App.tsx'), 'utf8');
  for (const lens of ['DistributionView', 'HeatmapCanvas', 'NumericGrid']) {
    assert.equal(
      hasStaticRuntimeImport(appSource, lens),
      false,
      `App.tsx must lazy-load ${lens} instead of eagerly importing it`,
    );
    assert.match(
      appSource,
      new RegExp(`const\\s+${lens}\\s*=\\s*lazy\\(`),
      `App.tsx should declare ${lens} with React.lazy()`,
    );
  }
});

test('useWeightLabStore.ts gates MoE architecture/health hydration on workspaceTab === moe', () => {
  const storeSource = fs.readFileSync(path.join(ROOT_DIR, 'src/state/useWeightLabStore.ts'), 'utf8');
  assert.match(storeSource, /workspaceTab !== 'moe' && !moeHydrationRequested/);
  assert.match(storeSource, /loadStructureVerifier\(\)/);
});

test('patchEditGuard.ts has zero eager static runtime imports of patchAlgebra and useWeightLabStore has no deferred bypass', () => {
  const guardSource = fs.readFileSync(path.join(ROOT_DIR, 'src/core/editing/patchEditGuard.ts'), 'utf8');
  assert.equal(
    hasStaticRuntimeImport(guardSource, 'patchAlgebra'),
    false,
    'patchEditGuard.ts must only use import type for patchAlgebra',
  );

  const storeSource = fs.readFileSync(path.join(ROOT_DIR, 'src/state/useWeightLabStore.ts'), 'utf8');
  assert.equal(
    storeSource.includes('pendingPatchSpec'),
    false,
    'useWeightLabStore.ts must not defer patch registration after writing overlays/journal',
  );
  assert.match(storeSource, /executePatchGuardedEdit\(/);
  assert.match(storeSource, /registerPatchRecords\(/);
  assert.match(storeSource, /createTensorRevisionTracker\(/);
  assert.match(storeSource, /tensorRevisionsRef\.current\.bump\(/);
  assert.match(storeSource, /tensorRevisionsRef\.current\.bumpAll\(/);
});

test('re-exports from hfLiveLoader, moeEngine, and wmapCodec remain backward-compatible', () => {
  assert.equal(presetsReexport, presetsDirect);
  assert.ok(presetsReexport.length >= 5);

  assert.equal(sliceKeyReexport, sliceKeyDirect);
  assert.equal(parseSliceKeyReexport, parseSliceKeyDirect);
  assert.equal(idKeyReexport, idKeyDirect);

  const key = sliceKeyReexport('blk.0.ffn_gate_exps.weight', 7);
  assert.equal(key, 'blk.0.ffn_gate_exps.weight::expert::7');
  assert.deepEqual(parseSliceKeyReexport(key), { tensorName: 'blk.0.ffn_gate_exps.weight', expertIndex: 7 });
  assert.equal(idKeyReexport(3, 12), 'L3:E12');

  assert.equal(resolveFloatsReexport, resolveFloatsDirect);
});

test('cached dynamic loaders reuse a single module Promise per engine', async () => {
  const loaders = [
    loadHfLiveLoader,
    loadExpertEvaluator,
    loadExpertStrategy,
    loadExpertProfile,
    loadMoeHealthEngine,
    loadMoexCodec,
    loadMoeEngine,
    loadWmapCodec,
    loadPatchAlgebra,
    loadStructureVerifier,
    loadByotTelemetry,
    loadHopeSolver,
  ];

  for (const loader of loaders) {
    const p1 = loader();
    const p2 = loader();
    assert.strictEqual(p1, p2, 'repeated loader calls must return the same cached Promise');
    const mod = await p1;
    assert.ok(mod && typeof mod === 'object');
  }
});

test('loadDemoModel loads inkling_26b_nvfp4 and qwen4_35b_a3b_nvfp4 cleanly', async () => {
  const dense = await loadDemoModel('inkling_26b_nvfp4');
  assert.ok(dense.tensors.length > 100);

  const moe = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  assert.ok(moe.tensors.length > 100);
});
