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

test('cross-model pairing distinguishes explicit local CLI paths from public worker identifiers',async()=>{
  const {models,format,pairArgs,hub}=await import('../../../src/engines/translation/endpoints');
  const {isTranslationModel}=await import('../../../src/server/translationServer');
  assert.equal(format('granite'),format('olmoe'));
  assert.notEqual(format('granite'),format('inkling'));
  const spec='hf://'+models.granite.repo+'@'+models.granite.rev;
  assert.ok(hub(spec)&&isTranslationModel(spec));
  for(const invalid of ['custom','/tmp/checkpoint','hf://owner/model@main','../../file','https://huggingface.co',[]])
    assert.equal(isTranslationModel(invalid),false);
  assert.equal(pairArgs('local donor.moex','granite',0,0,0,12),
    '--source "local donor.moex" --target granite --target-layer 0 --slot 12');
  assert.equal(pairArgs('qwen4','deepseek',0,58,6,0),
    '--source qwen4 --layer 0 --expert 58 --target deepseek --target-layer 6 --slot 0');
});

test('real routed-prefix reports cover both Granite and OLMoE as receivers',async()=>{
  const {readExpertReport}=await import('../../../src/engines/experts/reportChecks');
  for(const name of ['granite','olmoe']){
    const r=readExpertReport(JSON.parse(await readFile(new URL('../../../src/data/expert-zero/'+name+'.json',import.meta.url),'utf8')));
    assert.equal(r.kind,'routed-prefix');
    assert.equal(r.routerChanged,false);
    assert.ok(r.holdoutRows>=32 && r.comparison.expertZero.relativeL2<r.comparison.refit.relativeL2);
  }
});
