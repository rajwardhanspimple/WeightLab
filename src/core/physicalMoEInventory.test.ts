import {test} from 'node:test';
import assert from 'node:assert/strict';
import {buildPhysicalMoEInventory,physicalExpertAddress} from './physicalMoEInventory';
import {parseSafetensors} from './formatsCodec';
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
