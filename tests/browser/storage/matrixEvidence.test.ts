import test from 'node:test';import assert from 'node:assert/strict';
import {serializeSafetensors,parseSafetensors} from '../../../src/core/formats/formatsCodec';
import {createMemoryByteSource} from '../../../src/core/types';
import {recordWmap,parseWmap} from '../../../src/core/formats/wmapCodec';
import {computeLodChannels} from '../../../src/core/weightMath';
import {matrixEvidence,matrixEvidenceText,patternScopeLabel,valueAt} from '../../../src/core/storage/matrixEvidence';
const make=(shape:number[],vals:number[])=>{const raw=new Uint8Array(new Float32Array(vals).buffer);const file=serializeSafetensors([],[{name:'matrix',dtype:'F32',logicalShape:shape,rawBytes:raw}]);return {file,model:parseSafetensors(file,'matrix.safetensors')}};
test('Live matrix evidence separates true zero, nonfinite and unavailable; derived tile index is not original scalar',()=>{
 const {model}=make([2,3],[0,5,NaN,123,4,6]),t=model.tensors[0],partial=Float32Array.from([0,5,NaN]);
 const ev=matrixEvidence(t,partial,partial,0);assert.equal(ev.available,3);assert.equal(ev.declared,6);assert.equal(valueAt(ev.data,0),0);assert.equal(valueAt(ev.data,4),undefined);assert.equal(matrixEvidenceText(undefined,String),'Unavailable');assert.equal(matrixEvidenceText(NaN,String),'NaN');assert.equal(matrixEvidenceText(0,String),'0');
 const p=computeLodChannels(partial,t.logicalShape,2,3);assert.deepEqual([...p.observedCounts!],[1,1,1,0,0,0]);assert.deepEqual([...p.finiteCounts!],[1,1,0,0,0,0]);assert.deepEqual([...p.expectedCounts!],[1,1,1,1,1,1]);assert.equal(p.signedMean[0],0);assert.ok(Number.isNaN(p.signedMean[2])&&Number.isNaN(p.signedMean[4]));
});
test('Complete original source recovery verifies own prefix, records all outer slices, and preserves source',async()=>{
 const {file,model}=make([2,2,2],[1,2,3,4,100,200,300,400]);const t=model.tensors[0],original=Uint8Array.from(file);
 t.rawBytes=t.rawBytes!.slice(0,8);t.source=createMemoryByteSource(file,'complete-original');
 const out=await recordWmap(model,()=>Float32Array.from([1,2]),{resolution:32}),parsed=await parseWmap(out.bytes,'complete.wmap'),tile=parsed.tensors[0].wmapTile!;
 assert.deepEqual([...tile.signedMean],[50.5,101,151.5,202]);assert.deepEqual([...tile.absMax],[100,200,300,400]);assert.deepEqual([...tile.stdDev],[49.5,99,148.5,198]);assert.equal(parsed.tensors[0].wmapStats!.count,8);assert.deepEqual(tile.patternScope,{kind:'complete-all-outer',outerCount:2,observedScalarCount:8,declaredScalarCount:8});
 const derived=matrixEvidence(parsed.tensors[0],new Float32Array(0),new Float32Array(0),1);assert.equal(derived.rows,2);assert.equal(derived.cols,2);assert.equal(derived.offset,0);assert.equal(derived.derived,true);assert.equal(valueAt(derived.data,2),151.5);assert.ok(patternScopeLabel(tile).includes('all 2'));
 assert.deepEqual(file,original);const first=computeLodChannels(Float32Array.from([1,2,3,4,100,200,300,400]),[2,2,2],2,2,0),second=computeLodChannels(Float32Array.from([1,2,3,4,100,200,300,400]),[2,2,2],2,2,1);assert.deepEqual([...first.signedMean],[1,2,3,4]);assert.deepEqual([...second.signedMean],[100,200,300,400]);
 await assert.rejects(()=>recordWmap(model,()=>Float32Array.from([99,2]),{resolution:32}),/prefix differs/);
 await assert.rejects(()=>recordWmap(model,()=>Float32Array.from([1,2]),{resolution:32,modifiedTensorNames:new Set(['matrix'])}),/Partial edited window/);
 await assert.rejects(()=>recordWmap(model,()=>Float32Array.from([1,2,3,4,100,200,300,400]),{resolution:32,unresolvedComposedEdits:new Set(['matrix'])}),/Materialize current composed/);
 t.source=undefined;await assert.rejects(()=>recordWmap(model,()=>Float32Array.from([1,2]),{resolution:32}),/Short complete original source read/);
});
test('Nonfinite complete WMAP write refused instead of fabricated zeros; legacy derived pattern remains scope unknown',async()=>{
 const {model}=make([2,2],[0,1,NaN,2]);await assert.rejects(()=>recordWmap(model,()=>Float32Array.from([0,1,NaN,2]),{resolution:32}),/Nonfinite scalar pattern/);
 const valid=make([2,2],[0,1,3,2]);const first=await recordWmap(valid.model,()=>Float32Array.from([0,1,3,2]));const parsed=await parseWmap(first.bytes,'valid.wmap');parsed.tensors[0].wmapTile!.patternScope=undefined;const legacy=await recordWmap(parsed,()=>new Float32Array(0));const reread=await parseWmap(legacy.bytes,'legacy.wmap');assert.equal(reread.tensors[0].wmapTile!.patternScope?.kind,'legacy-unknown');assert.ok(patternScopeLabel(reread.tensors[0].wmapTile!).includes('unestablished'));
});

test('Exact selected block bounds refuse absent F32 and incomplete Q4 blocks without nearest-byte substitution',async()=>{
 const {storedBlockAddress,inspectTensorBlock}=await import('../../../src/core/formats/quantCodecs');
 const a=storedBlockAddress([2,2,2],'F32',0,0,1,32)!;assert.equal(a.flatIndex,4);assert.equal(a.blockStartByte,16);assert.equal(a.blockEndByte,20);
 assert.equal(storedBlockAddress([2,2,2],'F32',0,0,1,16),null);assert.equal(storedBlockAddress([2,2,2],'F32',0,2,0,32),null);assert.equal(storedBlockAddress([2,2,2],'F32',0,0,2,32),null);
 assert.throws(()=>inspectTensorBlock('absent',new Uint8Array(4*1024*1024),'F32',[2049,4096],1024,2048,0,0),/no complete own stored block/);
 assert.equal(storedBlockAddress([1,64],'Q4_0',0,31,0,19)?.blockEndByte,18);assert.equal(storedBlockAddress([1,64],'Q4_0',0,32,0,19),null);
 assert.throws(()=>inspectTensorBlock('partial',new Uint8Array(19),'Q4_0',[1,64],0,32,0,0),/no complete own stored block/);
 const x=new Uint8Array(new Float32Array([1,2,3,4,100,200,300,400]).buffer);assert.equal(inspectTensorBlock('valid',x,'F32',[2,2,2],0,0,1,0).decodedValue,100);
});

test('WMAP wire channels parse unaligned Uint8Array and Node Buffer views with explicit little endian values',async()=>{
 const {model}=make([2,3],[1,2,3,4,5,6]);const {bytes}=await recordWmap(model,()=>Float32Array.from([1,2,3,4,5,6]));const prefix=new Uint8Array(bytes.length+3);prefix.set(bytes,3);
 for(const view of [prefix.subarray(3),Buffer.from(prefix.buffer).subarray(3)]){const read=await parseWmap(view,'unaligned.wmap');assert.deepEqual([...read.tensors[0].wmapTile!.signedMean],[1,2,3,4,5,6]);assert.equal(read.tensors[0].wmapTile!.patternScope?.kind,'complete-all-outer');}
});
