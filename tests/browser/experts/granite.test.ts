import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {parseSafetensorsStreaming} from '../../../src/core/formats/formatsCodec';
import {buildPhysicalMoEIndex} from '../../../src/core/storage/physicalMoEInventory';
import {extractMoEArchitecture,buildMoE3DSceneData,getExpertSliceByteRange} from '../../../src/engines/moe/moeEngine';

// Original header only, ibm-granite/granite-3.1-1b-a400m-instruct at 0da7a48b0276d500ce5922fd2b33944091fc6c09.
async function granite(){
  const h=readFileSync(new URL('../../fixtures/granite-3.1.header',import.meta.url));
  assert.equal(createHash('sha256').update(h).digest('hex'),'89333ff7788534362bf2c05258c8d2f714d2e079c480281362c86cf042dd04fb');
  return parseSafetensorsStreaming({name:'model.safetensors',size:2669283096,
    async readSlice(a,b){ assert.ok(b<=h.length); return h.subarray(a,b); }
  },'model.safetensors');
}

test('Granite MoE 3D resolves every layer and packed slot from the publisher header',async()=>{
  const m=await granite();
  const index=buildPhysicalMoEIndex(m)!;
  const arch=extractMoEArchitecture(m)!;
  assert.equal(arch.layerCount,24);
  assert.equal(arch.totalExperts,768);
  for(const layer of arch.layers){
    const physical=index.getLayerRows(layer.layerIndex);
    assert.equal(physical.length,128);
    assert.equal(layer.routerTensor?.role,'ffn_router');
    assert.equal(layer.totalBytesPerExpert,3147776);
    const input=layer.gateTensor!;
    const range=getExpertSliceByteRange(input,31);
    const last=physical.filter(r=>r.slot===31);
    assert.equal(input.byteOffset+range.relativeByteOffset,last.find(r=>r.role==='gate')!.byteStart);
    assert.equal(input.byteOffset+range.relativeByteOffset+range.byteLength/2,last.find(r=>r.role==='up')!.byteStart);
    assert.deepEqual(layer.topKIndices,[]);
  }
  const scene=buildMoE3DSceneData(arch,{layoutMode:'stack',colorMode:'router',modifiedExperts:new Map()});
  assert.equal(scene.positions.length,768*3);
  assert.equal(scene.routerHubLayers.length,24);
  assert.ok(scene.positions.every(Number.isFinite));
  const bad=m.tensors.find(t=>t.name.endsWith('.input_linear.weight'))!;
  bad.logicalShape[1]--;
  assert.equal(extractMoEArchitecture(m)?.layerCount,23);
});
