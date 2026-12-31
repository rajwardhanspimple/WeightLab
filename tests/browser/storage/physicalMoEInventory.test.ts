import {test} from 'node:test';
import assert from 'node:assert/strict';
import {buildPhysicalMoEIndex,buildPhysicalMoEInventory,physicalExpertAddress} from '../../../src/core/storage/physicalMoEInventory';
import {parseSafetensors} from '../../../src/core/formats/formatsCodec';
import type {TensorRecord,UnifiedModel} from '../../../src/core/types';
function local(specs:[string,number[]][]) {
 const h:Record<string,unknown>={};let n=0;
 for(const [name,shape] of specs){const bytes=shape.reduce((a,b)=>a*b,1)*4;h[name]={dtype:'F32',shape,data_offsets:[n,n+bytes]};n+=bytes;}
 const raw=new TextEncoder().encode(JSON.stringify(h)),hlen=Math.ceil(raw.length/8)*8,b=new Uint8Array(8+hlen+n);new DataView(b.buffer).setBigUint64(0,BigInt(hlen),true);b.fill(32,8,8+hlen);b.set(raw,8);return parseSafetensors(b,'authored-header.safetensors');
}
test('fused descriptor maps gate/up exact physical halves, with shared gate separate and read-only',()=>{
 const p='model.language_model.layers.0.mlp.',m=local([[p+'experts.gate_up_proj',[3,4,2]],[p+'experts.down_proj',[3,2,2]],[p+'gate.weight',[3,2]],[p+'shared_expert.gate_proj.weight',[2,2]],[p+'shared_expert.up_proj.weight',[2,2]],[p+'shared_expert.down_proj.weight',[2,2]],[p+'shared_expert_gate.weight',[1,2]]]),r=buildPhysicalMoEInventory(m)!;
 assert.equal(r.topK,null);assert.equal(r.canEdit,false);assert.equal(r.requiresReadOnly,true);assert.equal(r.rows.length,16);
 const t=m.tensors.find(t=>t.name.endsWith('gate_up_proj'))!;
 assert.deepEqual(r.rows.filter(x=>x.name===t.name).map(x=>[x.slot,x.role,x.byteStart-t.byteOffset,x.byteLength]),[[0,'gate',0,16],[0,'up',16,16],[1,'gate',32,16],[1,'up',48,16],[2,'gate',64,16],[2,'up',80,16]]);
 assert.deepEqual(r.rows.filter(r=>r.slot===null).map(r=>r.role),['shared_gate_projection','shared_up','shared_down','shared_router_gate']);
});
test('split-only physical source reports an observed lower bound and no invented missing ranges',()=>{
 const p='model.layers.11.mlp.experts.',r=buildPhysicalMoEInventory(local([[p+'2.gate_proj.weight',[2,3]],[p+'2.up_proj.weight',[2,3]],[p+'2.down_proj.weight',[3,2]],[p+'5.down_proj.weight',[3,2]]]))!;
 assert.equal(r.layers[0].slots,6);assert.equal(r.layers[0].extent,'observed-lower-bound');assert.equal(r.rows.length,4);assert.equal(r.layers[0].completeProjectionSlots,1);assert.equal(r.layers[0].completeWithRouterSlots,0);
});
test('strided physical router address is a set of exact words; ambiguous square and invalid index are unestablished',()=>{
 const p='model.language_model.layers.2.mlp.',m=local([[p+'experts.gate_proj',[2,2,3]],[p+'experts.up_proj',[2,2,3]],[p+'experts.down_proj',[2,3,2]],[p+'gate.weight',[3,2]]]),r=buildPhysicalMoEInventory(m)!;
 const t=m.tensors.find(t=>t.name===p+'gate.weight')!,row=r.rows.find(r=>r.slot===1&&r.role==='router')!;
 assert.deepEqual(row.address,{kind:'strided',firstByte:4,byteLength:12,shape:[3],strideBytes:8,wordBytes:4,wordCount:3});assert.equal(row.byteStart,t.byteOffset+4);assert.equal(physicalExpertAddress(t,2,2,1),null);
 const sq=buildPhysicalMoEInventory(local([[p+'experts.gate_proj',[2,1,2]],[p+'experts.up_proj',[2,1,2]],[p+'experts.down_proj',[2,2,1]],[p+'gate.weight',[2,2]]]))!;
 assert.equal(sq.rows.filter(r=>r.role==='router').length,0);assert.equal(sq.layers[0].conflicting,true);
});
test('Granite known names, shared-only and unsupported/fused malformed shape stay source-specific',()=>{
 const p='model.layers.2.block_sparse_moe.',m=local([[p+'input_linear.weight',[2,4,3]],[p+'output_linear.weight',[2,3,2]],[p+'router.layer.weight',[2,3]]]),r=buildPhysicalMoEInventory(m)!;
 const t=m.tensors.find(t=>t.name===p+'input_linear.weight')!,g=r.rows.find(r=>r.slot===1&&r.role==='up')!;
 assert.equal(r.rows.length,8);assert.equal(g.byteStart-t.byteOffset,72);assert.equal(g.byteLength,24);
 assert.equal(buildPhysicalMoEInventory(local([['model.language_model.layers.4.mlp.shared_expert_gate.weight',[1,2]]])),null);
 assert.equal(buildPhysicalMoEInventory({...m,formatVersion:'SafeTensors · Live HF'}),null);
});
test('lazy PhysicalMoEIndex matches full buildPhysicalMoEInventory across layers and slots',()=>{
 const p0='model.language_model.layers.0.mlp.';
 const p1='model.layers.1.mlp.experts.';
 const m=local([
  [p0+'experts.gate_up_proj',[3,4,2]],
  [p0+'experts.down_proj',[3,2,2]],
  [p0+'gate.weight',[3,2]],
  [p0+'shared_expert.gate_proj.weight',[2,2]],
  [p0+'shared_expert.up_proj.weight',[2,2]],
  [p0+'shared_expert.down_proj.weight',[2,2]],
  [p0+'shared_expert_gate.weight',[1,2]],
  [p1+'0.gate_proj.weight',[2,3]],
  [p1+'0.up_proj.weight',[2,3]],
  [p1+'0.down_proj.weight',[3,2]],
  ['model.layers.1.mlp.gate.weight',[2,3]],
 ]);
 const idx=buildPhysicalMoEIndex(m)!;
 const full=buildPhysicalMoEInventory(m)!;
 assert.equal(idx.schema,'weightlab.browser-physical-moe/1');
 assert.equal(idx.layers.length,full.layers.length);
 assert.equal(idx.totalRows,full.rows.length);
 assert.equal(idx.completeProjectionSlots,full.layers.reduce((s,l)=>s+l.completeProjectionSlots,0));
 assert.deepEqual(idx.limitations,full.limitations);
 // Memoized per-layer rows match full inventory exactly
 const l0First=idx.getLayerRows(0);
 const l0Second=idx.getLayerRows(0);
 assert.equal(l0First,l0Second);
 assert.deepEqual(l0First,full.layers[0].rows);
 // Slot rows include routed slot + shared rows in exact order
 assert.deepEqual(idx.getSlotRows(0,1),full.layers[0].rows.filter(r=>r.slot===1||r.slot===null));
 assert.deepEqual(idx.getSlotRows(1,0),full.layers[1].rows.filter(r=>r.slot===0||r.slot===null));
 assert.deepEqual(idx.getSlotRows(1,1),full.layers[1].rows.filter(r=>r.slot===1||r.slot===null));
 assert.deepEqual(idx.getLayerRows(999),[]);
 assert.deepEqual(idx.getSlotRows(999,0),[]);
 // Full materialization via toInventory() matches buildPhysicalMoEInventory()
 assert.deepEqual(idx.toInventory(),full);
});
test('integer-key conflict detection drops duplicate routed and shared roles consistently',()=>{
 const makeTensor=(name:string,shape:number[],byteOffset:number):TensorRecord=>{
  const elementCount=shape.reduce((a,b)=>a*b,1);
  return {
   name,
   dtype:'F32',
   logicalShape:shape,
   storageShape:shape,
   byteOffset,
   byteLength:elementCount*4,
   elementCount,
   sourceShardName:'shard-0.safetensors',
  } as unknown as TensorRecord;
 };
 const tensors:TensorRecord[]=[
  // Duplicate routed (slot 0, gate) via gate_proj and w1 aliases
  makeTensor('model.layers.0.mlp.experts.0.gate_proj.weight',[2,3],0),
  makeTensor('model.layers.0.mlp.experts.0.w1.weight',[2,3],24),
  makeTensor('model.layers.0.mlp.experts.0.up_proj.weight',[2,3],48),
  makeTensor('model.layers.0.mlp.experts.0.down_proj.weight',[3,2],72),
  // Duplicate shared_router_gate (slot null)
  makeTensor('model.language_model.layers.0.mlp.shared_expert_gate.weight',[1,3],96),
  makeTensor('model.language_model.layers.0.mlp.shared_expert_gate.weight',[1,3],108),
  // Non-duplicate shared_up
  makeTensor('model.language_model.layers.0.mlp.shared_expert.up_proj.weight',[2,3],120),
 ];
 const model:Pick<UnifiedModel,'tensors'|'fileName'|'formatVersion'|'format'>={
  tensors,
  fileName:'conflict.safetensors',
  formatVersion:'SafeTensors',
  format:'safetensors',
 };
 const idx=buildPhysicalMoEIndex(model)!;
 const full=buildPhysicalMoEInventory(model)!;
 assert.equal(idx.layers[0].conflicting,true);
 assert.equal(idx.layers[0].extent,'conflicting-descriptors');
 assert.equal(idx.layers[0].completeProjectionSlots,0);
 // Only up, down, and shared_up survive (both duplicate gate and duplicate shared_router_gate omitted)
 assert.equal(idx.layers[0].rowCount,3);
 assert.deepEqual(idx.getLayerRows(0).map(r=>[r.slot,r.role]),[[0,'up'],[0,'down'],[null,'shared_up']]);
 assert.deepEqual(idx.toInventory(),full);
});

test('split GGUF expert identifiers cannot wrap onto another slot during packing', () => {
 const valid = 'blk.0.ffn_gate.0.weight';
 const model = local([[valid, [2, 2]], ['blk.0.ffn_gate.8192.weight', [2, 2]], ['blk.0.ffn_up.4096.weight', [2, 2]]]);
 const index = buildPhysicalMoEIndex({...model, format: 'gguf'})!;
 assert.deepEqual(index.getSlotRows(0, 0).map(row => row.name), [valid]);
 assert.equal(index.getLayerRows(0).length, 1);
 assert.equal(index.layers[0].conflicting, false);
});
