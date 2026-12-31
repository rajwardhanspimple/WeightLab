import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { readExpertPatch, stageExpertPatch } from '../../../src/engines/translation/expertPatch';

test('expert patch reader refuses a regular checkpoint', async () => {
  const excerpt = await readFile(new URL('../../../src/data/Qwen2.5-0.5B-excerpt.safetensors', import.meta.url));
  await assert.rejects(readExpertPatch(new Blob([excerpt])), /Invalid or damaged/);
});

const artifact = process.env.WEIGHTLAB_TEST_PATCH;
test('browser verifies the worker’s candidate and all 12 tensors', {skip: !artifact}, async () => {
  const bytes = await readFile(artifact!);
  const patch = await readExpertPatch(new Blob([bytes]));
  assert.equal(patch.changes.length, 12);
  await assert.rejects(stageExpertPatch(patch,new Blob([bytes]),false), /matching/);
  bytes[bytes.length-1] ^= 1;
  await assert.rejects(readExpertPatch(new Blob([bytes])), /Invalid or damaged/);
  const shard = process.env.WEIGHTLAB_TEST_SHARD;
  if (shard) {
    const { openAsBlob } = await import('node:fs');
    const original = await openAsBlob(shard);
    const copy = await stageExpertPatch(patch, original, false);
    await assert.rejects(stageExpertPatch(patch, copy, false), /different bytes/);
    const restored = await stageExpertPatch(patch, copy, true);
    for (let i=0; i<original.size; i+=1024*1024) {
      assert.deepEqual(await restored.slice(i,i+1024*1024).arrayBuffer(),
                       await original.slice(i,i+1024*1024).arrayBuffer());
    }
  }
});
