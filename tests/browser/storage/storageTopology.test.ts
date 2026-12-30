import assert from 'node:assert/strict';
import test from 'node:test';
import { parseSafetensors, serializeSafetensors, parseONNX, serializeONNX } from '../../../src/core/formats/formatsCodec.js';
import { storedAtlasIdentities } from '../../../src/core/storage/storageTopology.js';
import { layoutGraph } from '../../../src/core/visualization/graphLayout.js';
import { declaredFixture } from '../fixtures/storageTopologyFixture.js';
const bytes=(shape:number[])=>new Uint8Array(shape.reduce((a,b)=>a*b,1)*4);
test('stored physical scope graph preserves every exact descriptor once; unknown never becomes FFN or an edge',()=>{
  const cases=[
    ['gpt_neox.layers.0.attention.query_key_value.weight','Language layer',0,'Attention'],
    ['gpt_neox.layers.0.mlp.dense_h_to_4h.weight','Language layer',0,'Feedforward'],
    ['gpt_neox.layers.0.input_layernorm.weight','Language layer',0,'Norm'],
    ['gpt_neox.embed_in.weight','Global',null,'Embedding'],
    ['embed_out.weight','Global',null,'Output'],
    ['encoder.block.0.layer.0.SelfAttention.q.weight','Encoder block',0,'Attention'],
    ['decoder.block.0.layer.1.EncDecAttention.k.weight','Decoder block',0,'Attention'],
    ['encoder.block.0.layer.1.DenseReluDense.wi_0.weight','Encoder block',0,'Feedforward'],
    ['decoder.block.0.layer.2.DenseReluDense.wo.weight','Decoder block',0,'Feedforward'],
    ['decoder.block.0.layer.1.layer_norm.weight','Decoder block',0,'Norm'],
    ['encoder.final_layer_norm.weight','Global',null,'Norm'],
    ['shared.weight','Global',null,'Embedding'],
    ['model.layers.0.audit.weight','Language layer',0,'Other'],
    ['model.layers.0.protected.weight','Language layer',0,'Other'],
    ['model.layers.0.mlp.experts.3.gate_proj.weight','Language layer',0,'Expert'],
    ['model.layers.0.mlp.experts.3.gate_proj.weight_scale','Language layer',0,'Scale'],
    ['model.layers.0.mlp.gate.weight','Language layer',0,'Router'],
    ['unknown_tower.blocks.0.abc.weight','Unknown scope',0,'Other'],
    ['vision.blocks.0.attn.q_proj.weight','Vision block',0,'Attention'],
  ] as const;
  const model=parseSafetensors(serializeSafetensors([],cases.map(([name],i)=>({name,dtype:'F32',logicalShape:[2,i%3+1],rawBytes:bytes([2,i%3+1])}))),'scope-fixture.safetensors');
  const ids=storedAtlasIdentities(model.tensors);
  const byName=new Map(ids.map(x=>[x.name,x]));
  for(const [name,scope,ordinal,role] of cases){const t=byName.get(name);assert.ok(t);assert.deepEqual([t.scope,t.ordinal,t.role],[scope,ordinal,role],name);}
  assert.equal(model.graph.evidence,'stored-name-scope');assert.equal(model.graph.edges.length,0);
  const members=model.graph.nodes.flatMap(n=>n.tensorNames);
  assert.equal(members.length,cases.length);assert.equal(new Set(members).size,cases.length);
  const layout=layoutGraph(model.graph.nodes,[],false);assert.equal(layout.edges.length,0);
  const banks=new Map<string,{lo:number;hi:number}>();
  for(const n of layout.nodes){const key=n.node.storageScope!;const span=banks.get(key)??{lo:n.x,hi:n.x+n.w};span.lo=Math.min(span.lo,n.x);span.hi=Math.max(span.hi,n.x+n.w);banks.set(key,span);}
  const spans=[...banks.values()].sort((a,b)=>a.lo-b.lo);assert.ok(spans.every((s,i)=>i===0||s.lo>spans[i-1].hi));
  assert.notEqual(banks.get("Encoder block")?.lo,banks.get("Decoder block")?.lo);
  const language0=layout.nodes.filter(p=>p.node.storageScope==="Language layer"&&p.node.layerIndex===0);assert.ok(new Set(language0.map(p=>p.x)).size>=2,"same physical layer role shelf");
  assert.ok(model.graph.nodes.find(n=>n.tensorNames.includes('model.layers.0.audit.weight'))?.opType.includes('Unclassified'));
  assert.equal(model.graph.nodes.reduce((a,n)=>a+(n.storedBytes??0),0),model.tensors.reduce((a,t)=>a+t.byteLength,0));
  assert.equal(model.graph.nodes.reduce((a,n)=>a+n.paramCount,0),model.tensors.reduce((a,t)=>a+t.elementCount,0));
});


test('ONNX declared diamond preserves four actual values, real branch ranks, independent branch, and raw initializer round trip',()=>{
  const model=parseONNX(declaredFixture(),'diamond.onnx');
  assert.equal(model.graph.evidence,'declared-onnx');
  const expected=[{from:'seed',to:'left',label:'A'},{from:'seed',to:'right',label:'A'},{from:'left',to:'join',label:'B'},{from:'right',to:'join',label:'C'}];
  assert.deepEqual(model.graph.edges,expected);
  const layout=layoutGraph(model.graph.nodes,model.graph.edges,true),at=new Map(layout.nodes.map(p=>[p.node.id,p]));
  assert.equal(at.get('left')!.rank,at.get('right')!.rank);
  assert.equal(at.get('left')!.y,at.get('right')!.y);
  assert.notEqual(at.get('left')!.x,at.get('right')!.x);
  assert.ok(at.get('seed')!.y<at.get('left')!.y&&at.get('join')!.y>at.get('left')!.y);
  assert.deepEqual(layout.edges.map(x=>x.edge),expected);
  assert.ok(!layout.edges.some(x=>x.edge.from==='independent'||x.edge.to==='independent'));
  assert.equal(model.tensors.length,1);const re=parseONNX(serializeONNX(model,model.metadata,model.tensors.map(t=>({name:t.name,dtype:t.dtype,logicalShape:t.logicalShape,rawBytes:t.rawBytes!}))),'re.onnx');assert.deepEqual(re.graph.edges,expected);assert.deepEqual(re.tensors[0].rawBytes,model.tensors[0].rawBytes);
  // Tensor-only ONNX fallback is still storage, not a declared computation graph.
  const tensorOnly=parseONNX(declaredFixture(false),'tensor-only.onnx');
  assert.equal(tensorOnly.graph.evidence,'stored-name-scope');
  assert.equal(tensorOnly.graph.edges.length,0);
});
