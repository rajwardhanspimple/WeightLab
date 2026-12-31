import assert from 'node:assert/strict';
import test from 'node:test';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import { extractMoEArchitecture } from '../../../src/engines/moe/moeEngine';
import { summarizeStructureFailures, verifyModelStructure, type StructureReport } from '../../../src/engines/structureVerifier';
import type { UnifiedModel } from '../../../src/core/types';

// Load the Qwen demo once and reuse it read-only; sabotage cases build
// fresh model/tensor copies instead of mutating the shared fixture.
let qwenPromise: Promise<UnifiedModel> | null = null;
function getQwen(): Promise<UnifiedModel> {
  qwenPromise ??= loadDemoModel('qwen4_35b_a3b_nvfp4');
  return qwenPromise;
}

function checkById(report: StructureReport, id: string) {
  const check = report.checks.find((c) => c.id === id);
  assert.ok(check, `expected a '${id}' structure check, got [${report.checks.map((c) => c.id).join(', ')}]`);
  return check;
}

test('(a) demo qwen4_35b_a3b_nvfp4 verifies ok with no error-severity failures', async () => {
  const model = await getQwen();
  const report = verifyModelStructure(model);

  assert.equal(report.ok, true, `expected ok, failures: ${summarizeStructureFailures(report).join(' | ')}`);
  assert.equal(report.expertsPerLayer, 128);
  assert.equal(report.layerCount, 48);
  assert.equal(
    report.checks.filter((c) => !c.passed && c.severity === 'error').length,
    0,
    `error failures: ${report.checks.filter((c) => !c.passed && c.severity === 'error').map((c) => c.detail).join(' | ')}`,
  );
  for (const id of [
    'router-expert-count',
    'topk-sane',
    'projection-shape-triple',
    'packed-vs-split',
    'shared-expert-sidecars',
    'router-bias',
    'scale-sidecars',
    'dtype-consistency',
  ]) {
    checkById(report, id);
  }
  assert.equal(checkById(report, 'router-expert-count').passed, true);
  assert.equal(checkById(report, 'topk-sane').passed, true);
  assert.equal(checkById(report, 'projection-shape-triple').passed, true);
  assert.equal(checkById(report, 'packed-vs-split').passed, true);
  assert.equal(checkById(report, 'shared-expert-sidecars').passed, true);
  assert.equal(checkById(report, 'dtype-consistency').passed, true);
});

test('(b) dense inkling_26b_nvfp4 is a single info-only not-an-moe-model note', async () => {
  const model = await loadDemoModel('inkling_26b_nvfp4');
  const report = verifyModelStructure(model);

  assert.equal(report.ok, true);
  assert.equal(report.expertsPerLayer, 0);
  assert.equal(report.layerCount, 0);
  assert.equal(report.checks.length, 1);
  const note = checkById(report, 'not-an-moe-model');
  assert.equal(note.severity, 'info');
  assert.equal(note.passed, true);
  assert.deepEqual(summarizeStructureFailures(report), []);
});

test('(c) sabotage: removing layer 0 packed down tensor fails projection-shape-triple', async () => {
  const model = await getQwen();
  const arch = extractMoEArchitecture(model);
  assert.ok(arch, 'expected MoE architecture for Qwen demo');
  const downName = arch.layers[0].downTensor?.name;
  assert.ok(downName, 'expected a packed down tensor on layer 0');

  const sabotaged: UnifiedModel = {
    ...model,
    tensors: model.tensors.filter((t) => t.name !== downName),
  };
  const report = verifyModelStructure(sabotaged);

  const check = checkById(report, 'projection-shape-triple');
  assert.equal(check.passed, false, `expected projection check to fail, got: ${check.detail}`);
  assert.match(check.detail, /down/);
  assert.ok(
    summarizeStructureFailures(report).includes(check.detail),
    'failed projection check should surface in summarizeStructureFailures',
  );
});

test('(d) sabotage: router shape with neither dim == expertsPerLayer fails router-expert-count as error', async () => {
  const model = await getQwen();
  const arch = extractMoEArchitecture(model);
  assert.ok(arch, 'expected MoE architecture for Qwen demo');
  const router = arch.layers[0].routerTensor;
  assert.ok(router, 'expected a router tensor on layer 0');
  const experts = arch.expertsPerLayer;

  const badShape = router.logicalShape.map((d) => (d === experts ? experts + 1 : d));
  assert.ok(!badShape.includes(experts), `test setup: sabotaged shape ${badShape} must not contain ${experts}`);

  const sabotagedRouter = { ...router, logicalShape: badShape };
  const sabotaged: UnifiedModel = {
    ...model,
    tensors: model.tensors.map((t) => (t.name === router.name ? sabotagedRouter : t)),
  };
  const report = verifyModelStructure(sabotaged);

  const check = checkById(report, 'router-expert-count');
  assert.equal(check.passed, false, `expected router check to fail, got: ${check.detail}`);
  assert.equal(check.severity, 'error');
  assert.equal(report.ok, false, 'an error-severity failure must flip ok to false');
});

test('(e) fabricated arch override expertsUsed=999 fails topk-sane as error', async () => {
  const model = await getQwen();
  const arch = extractMoEArchitecture(model);
  assert.ok(arch, 'expected MoE architecture for Qwen demo');

  const report = verifyModelStructure(model, { ...arch, expertsUsed: 999 });

  const check = checkById(report, 'topk-sane');
  assert.equal(check.passed, false, `expected topk check to fail, got: ${check.detail}`);
  assert.equal(check.severity, 'error');
  assert.match(check.detail, /999/);
  assert.equal(report.ok, false);
  assert.equal(report.expertsPerLayer, arch.expertsPerLayer);
  assert.equal(report.layerCount, arch.layerCount);
});
