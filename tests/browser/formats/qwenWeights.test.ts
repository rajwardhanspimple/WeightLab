import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { DEFAULT_STARTUP_DEMO_ID, DEMO_FIXTURES, loadDemoModel } from '../../../src/data/demoModels';

test('offline selection contains only byte-exact Qwen layer 0 excerpts', async () => {
  assert.deepEqual(DEMO_FIXTURES.filter((entry) => !entry.isLiveHf).map((entry) => entry.id), ['qwen25_excerpt']);
  const model = await loadDemoModel(DEFAULT_STARTUP_DEMO_ID);
  assert.equal(model.tensors.length, 3);
  assert.ok(model.byteSize < 32 * 1024);
  const hashes = [
    '457644fb5068a1aa9979d2e8926efa4baacde1f08390241efe856c1ffd5e57ca',
    'f5947d0d49fe7274f61b27f47e1c92d67351845cbda037ee054439c4ea4448b4',
    'c584561cefac293b4f0464ab2388bae7e1857f24cdb18930d3ae338c439631b8',
  ];
  for (const [i, role] of ['q', 'k', 'v'].entries()) {
    const tensor = model.tensors.find((t) => t.name === `model.layers.0.self_attn.${role}_proj.weight`);
    assert.ok(tensor?.rawBytes);
    assert.equal(tensor.dtype, 'BF16');
    assert.deepEqual(tensor.logicalShape, [64, 64]);
    assert.equal(createHash('sha256').update(tensor.rawBytes).digest('hex'), hashes[i]);
  }
});
