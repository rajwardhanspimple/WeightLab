import test from 'node:test';
import assert from 'node:assert/strict';
import {parseSafetensors,serializeSafetensors} from '../../../src/core/formats/formatsCodec';
import {parseGGUF,serializeGGUF} from '../../../src/core/formats/ggufCodec';
import {buildBinary3DSceneData,storedGlyphFragment,BinaryGlyphMode,BinaryLayoutMode} from '../../../src/core/visualization/binary3DLayout';
import {decodeTensorBytesToFloat32,encodeFloat32ToTensorBytes} from '../../../src/core/formats/quantCodecs';
import {physicalStorageGroups,storedAtlasIdentities} from '../../../src/core/storage/storageTopology';
import {parseWmap,recordWmap} from '../../../src/core/formats/wmapCodec';
import {UnifiedModel} from '../../../src/core/types';

const enc='encoder.block.0.layer.1.DenseReluDense.wi.weight';
const dec='decoder.block.0.layer.2.DenseReluDense.wi.weight';
const lang='model.layers.1.mlp.up_proj.weight';
const floatBytes=(values:number[])=>new Uint8Array(new Float32Array(values).buffer);
function run(model:UnifiedModel,raw:Map<string,Uint8Array>,layoutMode:BinaryLayoutMode,glyphMode:BinaryGlyphMode,selectedTensorName=model.tensors[0].name,lodScope:'all'|'exact-layer'|'exact-tensor'='all',exactPage=0,resolvedDtype?:(name:string)=>string){return buildBinary3DSceneData({model,selectedTensorName,modifiedTensorNames:new Set(),glyphMode,layoutMode,lodScope,exactPage,colorMode:'role',colormap:'cyan_amber',getResolvedDtype:resolvedDtype,getResolvedRawBytes:n=>raw.get(n)??new Uint8Array(0),getResolvedFloats:n=>{const t=model.tensors.find(t=>t.name===n)!;return decodeTensorBytesToFloat32(raw.get(n)??new Uint8Array(0),resolvedDtype?.(n)??t.dtype,t.elementCount);}});}
function assertBuffers(s:ReturnType<typeof run>){assert.equal(s.positions.length,s.glyphCount*3);assert.equal(s.scaleChar.length,s.glyphCount*2);assert.equal(s.colorsU8.length,s.glyphCount*3);assert.equal(s.conduitPoints.length,0);}
function model3(){return parseSafetensors(serializeSafetensors([], [{name:enc,dtype:'F32',logicalShape:[2,2],rawBytes:floatBytes([1,2,3,4])},{name:dec,dtype:'F32',logicalShape:[2,2],rawBytes:floatBytes([40,50,60,70])},{name:lang,dtype:'F32',logicalShape:[2,3],rawBytes:floatBytes([11,12,13,14,15,16])}]),'three-scopes.safetensors');}

test('Physical grid preserves all descriptors in scoped rows and distinct members, including packed and shared expert roles',()=>{
  const names=[enc,enc.replace('wi.weight','wo.weight'),dec,'model.layers.0.block_sparse_moe.input_linear.weight','model.layers.0.block_sparse_moe.output_linear.weight','model.language_model.layers.0.mlp.experts.gate_up_proj','model.language_model.layers.0.mlp.experts.down_proj','model.language_model.layers.0.mlp.gate.weight','model.language_model.layers.0.mlp.shared_expert.gate_proj.weight','model.language_model.layers.0.mlp.shared_expert_gate.weight','gpt_neox.embed_in.weight','embed_out.weight','strange.blocks.0.unknown.weight'];
  const m=parseSafetensors(serializeSafetensors([],names.map(name=>({name,dtype:'F32',logicalShape:[2,2],rawBytes:floatBytes([1,2,3,4])}))),'grammar.safetensors');
  const g=physicalStorageGroups(m.tensors),all=g.flatMap(x=>[...x.byRole.values()].flat());assert.equal(all.length,names.length);assert.equal(new Set(all.map(t=>t.name)).size,names.length);
  assert.equal(g.find(x=>x.scope==='Encoder block'&&x.ordinal===0)?.byRole.get('Feedforward')?.length,2);assert.equal(g.find(x=>x.scope==='Decoder block'&&x.ordinal===0)?.members.length,1);
  const roles=new Map(storedAtlasIdentities(m.tensors).map(x=>[x.name,x]));assert.equal(roles.get(names[3])?.role,'Expert');assert.equal(roles.get(names[4])?.role,'Expert');assert.equal(roles.get(names[5])?.role,'Expert');assert.equal(roles.get(names[6])?.role,'Expert');assert.equal(roles.get(names[7])?.role,'Router');assert.equal(roles.get(names[8])?.role,'Shared expert projection');assert.equal(roles.get(names[9])?.role,'Shared gate');assert.equal(roles.get(names[5])?.scope,'Language layer');assert.equal(roles.get(names[12])?.scope,'Unknown scope');assert.equal(m.graph.edges.length,0);
});

test('3D own prefixes only: 6 actual coords/24 observed bytes vs 14 declared/56; scopes and missing tensor cube remain independent in all modes',()=>{
  const m=model3();const owned=new Map([[enc, m.tensors.find(t=>t.name===enc)!.rawBytes!],[lang, m.tensors.find(t=>t.name===lang)!.rawBytes!.subarray(0,8)]]);
  for(const t of m.tensors){t.rawBytes=undefined;t.previewBytes=undefined;t.isDiskBacked=true;}m.isDiskBacked=true;
  for(const layout of ['architecture','exploded','bytestream'] as const)for(const glyph of ['bits','hex','float'] as const){const s=run(m,owned,layout,glyph);assert.equal(s.glyphCount,6);assert.equal(s.totalScopeWeights,14);assert.equal(s.totalRepresentedBytes,56);assert.equal(s.observedSourceBytes,24);assert.equal(s.observedScalarPositions,6);assert.equal(s.unavailableTensors,1);assert.equal(s.partialTensors,1);assert.equal(s.isExact100Percent,false);assert.equal(s.volumes.length,3);assert.equal(s.volumes.find(v=>v.tensor.name===dec)?.glyphCount,0);assert.equal(s.volumes.find(v=>v.tensor.name===dec)?.byteLength,0);assert.equal(s.volumes.find(v=>v.tensor.name===lang)?.observedElements,2);assertBuffers(s);}
  const one=run(m,owned,'architecture','hex',enc,'exact-layer');assert.equal(one.totalScopeWeights,4);assert.equal(one.glyphCount,4);assert.equal(one.isExact100Percent,true);assert.equal(one.volumes[0].tensor.name,enc);
  const missing=run(m,owned,'architecture','hex',dec,'exact-layer');assert.equal(missing.totalScopeWeights,4);assert.equal(missing.volumes.length,1);assert.equal(missing.glyphCount,0);assert.equal(missing.isExact100Percent,false);assertBuffers(missing);
  const cube=run(m,owned,'tensor-cube','bits',dec,'exact-tensor');assert.equal(cube.glyphCount,0);assert.equal(cube.glyphDenominator,128);assert.equal(cube.isExact100Percent,false);assert.equal(cube.volumes[0].evidence,'unavailable');assertBuffers(cube);
  const lateTensor=m.tensors.find(t=>t.name===lang)!;lateTensor.logicalShape=[1500000];lateTensor.elementCount=1500000;lateTensor.byteLength=6000000;const page=run(m,owned,'architecture','hex',lang,'exact-tensor',2);assert.equal(page.exactWindowStart,524288);assert.equal(page.glyphCount,0);assert.equal(page.isExact100Percent,false);assertBuffers(page);
});

test('Q4_0 complete own block maps 32 actual lower/upper code lanes, partial incomplete next block has no synthetic lanes, cube retains all 19 own bytes',()=>{
  const bytes=new Uint8Array(36);bytes[0]=0;bytes[1]=0x3c;for(let i=0;i<16;i++)bytes[2+i]=(15-i)*16+i;bytes[18]=0xab;
  const m=parseGGUF(serializeGGUF([],[{name:'blk.0.attn_q.weight',dtype:'Q4_0',logicalShape:[64],rawBytes:bytes}]),'partial.gguf');const name=m.tensors[0].name;const prefix=bytes.subarray(0,19);const own=new Map([[name,prefix]]);m.tensors[0].rawBytes=undefined;
  const expected=[...Array.from({length:16},(_,i)=>i),...Array.from({length:16},(_,i)=>15-i)];
  for(let i=0;i<32;i++){const f=storedGlyphFragment('Q4_0',i,prefix);assert.equal(f?.value,expected[i]);assert.equal(f?.absoluteByteIndex,2+(i%16));}assert.equal(storedGlyphFragment('Q4_0',32,prefix),null);
  for(const layout of ['architecture','exploded','bytestream'] as const){const s=run(m,own,layout,'hex');assert.equal(s.glyphCount,32);assert.equal(s.observedSourceBytes,19);assert.equal(s.observedScalarPositions,32);assert.equal(s.totalRepresentedBytes,36);assert.equal(s.isExact100Percent,false);assert.deepEqual(Array.from(s.scaleChar.filter((_,i)=>i%2===1)),expected);assertBuffers(s);}
  const bits=run(m,own,'tensor-cube','bits');const expectedBits=Array.from(prefix).flatMap(b=>Array.from({length:8},(_,i)=>(b>>(7-i))&1));assert.equal(bits.glyphCount,152);assert.equal(bits.glyphDenominator,288);assert.deepEqual(Array.from(bits.scaleChar.filter((_,i)=>i%2===1)),expectedBits);assert.equal(bits.isExact100Percent,false);
  const hex=run(m,own,'tensor-cube','hex');assert.equal(hex.glyphCount,38);assert.deepEqual(Array.from(hex.scaleChar.filter((_,i)=>i%2===1)),Array.from(prefix).flatMap(b=>[b>>4,b&15]));
});

test('Derived WMAP pattern and raw-only U8 do not claim scalar raw coefficients, promoted dtype uses actual current overlay',async()=>{
  const source=model3();const w=await recordWmap(source,n=>decodeTensorBytesToFloat32(source.tensors.find(t=>t.name===n)!.rawBytes!,'F32',source.tensors.find(t=>t.name===n)!.elementCount),{resolution:32});const derived=await parseWmap(w.bytes,'derived.wmap');const s=run(derived,new Map(),'architecture','float');assert.equal(s.isWmapDerived,true);assert.equal(s.observedSourceBytes,0);assert.equal(s.isExact100Percent,false);assert.ok(s.volumes.every(v=>v.evidence==='derived-wmap'||v.evidence==='unavailable'));assertBuffers(s);
  const u=parseSafetensors(serializeSafetensors([],[{name:'opaque_u8',dtype:'U8',logicalShape:[4],rawBytes:new Uint8Array([0x01,0x2f,0xff,0x42])}]),'raw.safetensors');const ownRaw=new Map([[u.tensors[0].name,u.tensors[0].rawBytes!]]);assert.equal(run(u,ownRaw,'architecture','float').glyphCount,0);assert.equal(run(u,ownRaw,'architecture','hex').glyphCount,4);
  const m=model3();const overlay=encodeFloat32ToTensorBytes(new Float32Array([1,2,3,4]),'F16'),promoted=run(m,new Map([[enc,overlay]]),'architecture','hex',enc,'exact-tensor',0,n=>n===enc?'F16':m.tensors.find(t=>t.name===n)!.dtype);assert.equal(promoted.glyphCount,4);assert.equal(promoted.observedSourceBytes,8);assert.equal(promoted.volumes[0].tensor.dtype,'F16');assert.equal(m.tensors.find(t=>t.name===enc)?.dtype,'F32');assert.equal(promoted.isExact100Percent,true);
});

test('nonfinite magnitude controls omit NaN and infinities with counted omission, finite GPU arrays and truthful raw cube units',()=>{
  const raw=Buffer.from('000000003412c07f0000807f000080ff00000040000040c0','hex');const name='blk.0.attn_q.weight';const m=parseSafetensors(serializeSafetensors([],[{name,dtype:'F32',logicalShape:[6],rawBytes:raw}]),'nonfinite.safetensors');const own=new Map([[name,raw]]);
  for(const layout of ['architecture','exploded','bytestream','tensor-cube'] as const){const s=run(m,own,layout,'float');assert.equal(s.glyphCount,3);assert.equal(s.glyphDenominator,6);assert.equal(s.nonFiniteSampledOmitted,3);assert.equal(s.isExact100Percent,false);assert.ok(s.positions.every(Number.isFinite)&&s.scaleChar.every(Number.isFinite));assertBuffers(s);}
  const bits=run(m,own,'tensor-cube','bits');assert.equal(bits.glyphCount,192);assert.equal(bits.glyphDenominator,192);assert.equal(bits.nonFiniteSampledOmitted,0);assert.deepEqual(Array.from(bits.scaleChar.filter((_,i)=>i%2===1)),Array.from(raw).flatMap(b=>Array.from({length:8},(_,i)=>(b>>(7-i))&1)));assert.match(bits.labels[0].subtext,/24 sampled \/ 24 declared B/);
  const hex=run(m,own,'tensor-cube','hex');assert.equal(hex.glyphCount,48);assert.equal(hex.glyphDenominator,48);assert.equal(hex.nonFiniteSampledOmitted,0);assert.deepEqual(Array.from(hex.scaleChar.filter((_,i)=>i%2===1)),Array.from(raw).flatMap(b=>[b>>4,b&15]));assert.match(hex.labels[0].subtext,/24 sampled \/ 24 declared B/);
});
