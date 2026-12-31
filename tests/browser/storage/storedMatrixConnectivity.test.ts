import test from 'node:test';import assert from 'node:assert/strict';
import {parseSafetensors,serializeSafetensors} from '../../../src/core/formats/formatsCodec';
import {buildNeuron3DSceneData,computeConnectedPath,getNeuronMeta,storedMatrixInventory,EDGE_KIND_RESIDUAL,BuildNeuron3DParams} from '../../../src/core/visualization/neuron3DLayout';
import {MODEL_3D_SHAPES} from '../../../src/core/visualization/shape3D';
const raw=(x:number[])=>new Uint8Array(new Float32Array(x).buffer);
const make=(ts:[string,number[],number[]][])=>parseSafetensors(serializeSafetensors([],ts.map(([name,logicalShape,v])=>({name,dtype:'F32',logicalShape,rawBytes:raw(v)}))),'known-matrix.safetensors');
const params=(model:ReturnType<typeof make>,name=model.tensors[0].name):BuildNeuron3DParams=>({model,layoutMode:'stack',selectedTensorName:name,modifiedTensorNames:new Set(),colormap:'cyan_amber',getResolvedFloats:()=>new Float32Array([999,999,999])});
function exactEdges(s:ReturnType<typeof buildNeuron3DSceneData>){return Array.from({length:s.edgeCount},(_,i)=>[s.edgeTensorNames[s.edgeTensorIdx[i]],s.edgeOuterIndex[i],s.edgeRow[i],s.edgeCol[i],s.edgeWeight[i]]);}
test('Unrelated physical [2,3] and [4,1] matrices emit only ten own independent coordinates, no fabricated cross-matrix or modulo edges',()=>{
 const m=make([['unrelated.alpha',[2,3],[1,2,3,4,5,6]],['unrelated.beta',[4,1],[101,202,303,404]]]);const sc=buildNeuron3DSceneData(params(m));assert.equal(m.graph.edges.length,0);
 assert.equal(sc.totalModelSynapses,10);assert.equal(sc.renderedNeuronCount,10);assert.equal(sc.edgeCount,10);assert.equal(sc.pageMissingCoefficients,0);assert.equal(sc.isExact100PercentSynapses,true);assert.equal(sc.edgeKind.includes(EDGE_KIND_RESIDUAL),false);
 assert.deepEqual(exactEdges(sc),[['unrelated.alpha',0,0,0,1],['unrelated.alpha',0,0,1,2],['unrelated.alpha',0,0,2,3],['unrelated.alpha',0,1,0,4],['unrelated.alpha',0,1,1,5],['unrelated.alpha',0,1,2,6],['unrelated.beta',0,0,0,101],['unrelated.beta',0,1,0,202],['unrelated.beta',0,2,0,303],['unrelated.beta',0,3,0,404]]);
 for(let i=0;i<sc.edgeCount;i++){const f=getNeuronMeta(sc,sc.edgeFrom[i])!,t=getNeuronMeta(sc,sc.edgeTo[i])!;assert.equal(f.tensorName,t.tensorName);assert.equal(f.outerIndex,t.outerIndex);assert.equal(f.axis,'column');assert.equal(t.axis,'row');assert.equal(f.neuronIndex,sc.edgeCol[i]);assert.equal(t.neuronIndex,sc.edgeRow[i]);}
 for(const opt of MODEL_3D_SHAPES){const s=buildNeuron3DSceneData({...params(m),modelShape:opt.id,layoutMode:'exploded'});assert.deepEqual(exactEdges(s),exactEdges(sc));assert.ok([...s.neuronPositions].every(Number.isFinite));}
});
test('Scoped equal encoder/decoder ordinals, singleton actual coefficient, and rank3 physical outer arrays never conflate',()=>{
 const a='encoder.block.0.layer.1.DenseReluDense.wi.weight',b='decoder.block.0.layer.2.DenseReluDense.wi.weight',c='model.layers.1.mlp.up_proj.weight';const m=make([[a,[2,3],[1,2,3,4,5,6]],[b,[2,3],[21,22,23,24,25,26]],[c,[2,2,3],[1,NaN,3,Infinity,5,6,100,200,300,400,500,600]],['one.weight',[1,1],[7]]]);
 const enc=buildNeuron3DSceneData({...params(m,a),synapseScope:'exact-layer'}),dec=buildNeuron3DSceneData({...params(m,b),synapseScope:'exact-layer'});
 assert.equal(enc.totalScopeSynapses,6);assert.equal(dec.totalScopeSynapses,6);assert.equal(enc.activeLayerTag,'Encoder block 0');assert.equal(dec.activeLayerTag,'Decoder block 0');assert.deepEqual([...dec.edgeWeight],[21,22,23,24,25,26]);
 const only=buildNeuron3DSceneData({...params(m,'one.weight'),synapseScope:'exact-matrix'});assert.equal(only.neuronCount,2);assert.equal(only.edgeCount,1);assert.equal(only.edgeWeight[0],7);
 const slice0=buildNeuron3DSceneData({...params(m,c),synapseScope:'exact-matrix',selectedOuterIndex:0});assert.equal(slice0.pageObservedCoefficients,6);assert.equal(slice0.pageNonfiniteCoefficients,2);assert.equal(slice0.edgeCount,4);assert.deepEqual([...slice0.edgeFlatIndex],[0,2,4,5]);
 const slice1=buildNeuron3DSceneData({...params(m,c),synapseScope:'exact-matrix',selectedOuterIndex:1});assert.deepEqual([...slice1.edgeWeight],[100,200,300,400,500,600]);assert.deepEqual([...slice1.edgeFlatIndex],[6,7,8,9,10,11]);
 const axis=buildNeuron3DSceneData({...params(m,c),synapseScope:'exact-neuron',selectedOuterIndex:1,focusedAxis:{tensorName:c,outerIndex:1,axis:'column',index:2}});assert.equal(axis.edgeCount,2);assert.deepEqual([...axis.edgeWeight],[300,600]);assert.deepEqual([...axis.edgeFlatIndex],[8,11]);const t=computeConnectedPath(axis,axis.focusedNeuronId)!;assert.equal(t.totalOutgoingCount,2);assert.equal(t.cascadeEdgeIndices.size,t.directEdgeIndices.size);
 assert.equal(storedMatrixInventory(m).declaredCoordinates,25);
});
test('Own raw availability and late-page guards ignore arbitrary resolved floats, omit missing/partial and preserve complete later page',()=>{
 const m=make([['large.weight',[1,200003],Array.from({length:200003},(_,i)=>i+1)]]),t=m.tensors[0],full=t.rawBytes!;
 const missing=buildNeuron3DSceneData({...params(m),synapseScope:'exact-matrix',synapsePage:1,getResolvedRawBytes:()=>full.subarray(0,12)});assert.equal(missing.pageDeclaredCoefficients,3);assert.equal(missing.edgeCount,0);assert.equal(missing.pageMissingCoefficients,3);assert.equal(missing.isExact100PercentSynapses,false);
 const actual=buildNeuron3DSceneData({...params(m),synapseScope:'exact-matrix',synapsePage:1,getResolvedRawBytes:()=>full});assert.deepEqual([...actual.edgeFlatIndex],[200000,200001,200002]);assert.deepEqual([...actual.edgeWeight],[200001,200002,200003]);assert.equal(actual.pageMissingCoefficients,0);
});

test('Finite F64 wide range and exact 64-bit integer words keep source labels; visual normalization does not change finite counts',()=>{
 const a=new Uint8Array(24),av=new DataView(a.buffer);[1+2**-30,1e100,1e-100].forEach((v,i)=>av.setFloat64(i*8,v,true));
 const b=new Uint8Array(16),bv=new DataView(b.buffer);bv.setBigInt64(0,9007199254740993n,true);bv.setBigInt64(8,-9223372036854775808n,true);
 const c=new Uint8Array(16),cv=new DataView(c.buffer);cv.setBigUint64(0,18446744073709551615n,true);cv.setBigUint64(8,4294967295n,true);
 const m=parseSafetensors(serializeSafetensors([],[{name:'wide',dtype:'F64',logicalShape:[1,3],rawBytes:a},{name:'signed',dtype:'I64',logicalShape:[1,2],rawBytes:b},{name:'unsigned',dtype:'U64',logicalShape:[1,2],rawBytes:c}]),'wide.safetensors');
 const s=buildNeuron3DSceneData({...params(m,'wide'),synapseScope:'exact-matrix'});assert.deepEqual([...s.edgeWeight],[1+2**-30,1e100,1e-100]);assert.equal(s.pageNonfiniteCoefficients,0);assert.equal(s.edgeCount,3);assert.ok([...s.neuronNorms].every(Number.isFinite));assert.deepEqual(s.edgeExactValue,['1.0000000009313226','1e+100','1e-100']);
 const i=buildNeuron3DSceneData({...params(m,'signed'),synapseScope:'exact-matrix'});assert.deepEqual(i.edgeExactValue,['9007199254740993','-9223372036854775808']);assert.deepEqual([...i.edgeNumericProjectionExact],[0,1]);
 const u=buildNeuron3DSceneData({...params(m,'unsigned'),synapseScope:'exact-matrix'});assert.deepEqual(u.edgeExactValue,['18446744073709551615','4294967295']);assert.deepEqual([...u.edgeNumericProjectionExact],[0,1]);assert.ok([...u.edgeAbsNorm].every(Number.isFinite));
});

test('External tensor/outer changes invalidate a previous incident axis rather than display another matrix as current',()=>{
 const a='encoder.block.0.layer.1.DenseReluDense.wi.weight',b='decoder.block.0.layer.2.DenseReluDense.wi.weight';const m=make([[a,[2,2,2],[1,2,3,4,100,200,300,400]],[b,[1,2],[7,8]]]);
 const prior={tensorName:a,outerIndex:1,axis:'column' as const,index:1};
 const ext=buildNeuron3DSceneData({...params(m,b),synapseScope:'exact-neuron',selectedOuterIndex:0,focusedAxis:prior});assert.equal(ext.activeLayerTag,'Decoder block 0');assert.deepEqual([...ext.edgeWeight],[7,8]);assert.ok(ext.edgeTensorNames.every(n=>n===b));
 const changedOuter=buildNeuron3DSceneData({...params(m,a),synapseScope:'exact-neuron',selectedOuterIndex:0,focusedAxis:prior});assert.deepEqual([...changedOuter.edgeWeight],[1,2]);assert.ok([...changedOuter.edgeOuterIndex].every(x=>x===0));
 const retained=buildNeuron3DSceneData({...params(m,a),synapseScope:'exact-neuron',selectedOuterIndex:1,focusedAxis:prior});assert.deepEqual([...retained.edgeWeight],[200,400]);
});

test('Stack-mode 3D label anchors clear the [-4.5, 4.5] neuron x span while non-stack shapes remain finite and near decks',()=>{
 const m=make([['blk.0.attn_q.weight',[4,4],Array.from({length:16},(_,i)=>i+1)],['blk.1.attn_q.weight',[4,4],Array.from({length:16},(_,i)=>-(i+1))]]);
 const stack=buildNeuron3DSceneData({...params(m),modelShape:'stack',layoutMode:'stack'});
 assert.ok(stack.labels.length>0);
 let minNeuronX=Infinity,maxNeuronX=-Infinity;
 for(let i=0;i<stack.neuronCount;i++){const x=stack.neuronPositions[i*3];minNeuronX=Math.min(minNeuronX,x);maxNeuronX=Math.max(maxNeuronX,x);}
 assert.ok(minNeuronX<=-4.4&&maxNeuronX>=4.4,'Expected multi-neuron stack bank to span [-4.5, 4.5]');
 for(const lb of stack.labels){assert.ok(lb.position[0]<minNeuronX,`Expected stack label x (${lb.position[0]}) to clear minNeuronX (${minNeuronX})`);}
 for(const shape of ['sphere','torus','cylinder'] as const){
  const nonStack=buildNeuron3DSceneData({...params(m),modelShape:shape,layoutMode:'stack'});
  assert.equal(nonStack.labels.length,stack.labels.length);
  for(const lb of nonStack.labels){assert.ok(lb.position.every(Number.isFinite),`Expected finite label coords for ${shape}`);}
 }
});
