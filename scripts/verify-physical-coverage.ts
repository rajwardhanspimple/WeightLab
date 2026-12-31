/** Actual original header inspection only: no publisher weights downloaded, inferred or executed. */
import assert from 'node:assert/strict';
import {open,readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {createHash} from 'node:crypto';
import {parseSafetensorsStreaming} from '../src/core/formats/formatsCodec';
import {physicalStorageGroups,storedAtlasIdentities} from '../src/core/storage/storageTopology';
import {ByteSliceSource,UnifiedModel} from '../src/core/types';
type D={name:string;scope:string;ordinal:number|null;role:string;dtype:string;shape:number[];byteOffset:number;byteLength:number};
type O={model:string;source:string;headerSHA256:string;descriptors:D[]};
const [root='.',qwenDir]=process.argv.slice(2);if(!qwenDir)throw Error('Usage: node --import tsx scripts/verify-physical-coverage.ts LOCAL_ORIGINAL_ROOT LOCAL_QWEN_HEADER_DIRECTORY');
const dense:{models:O[]}=JSON.parse(await readFile(new URL('../docs/QA-BROWSER-PHYSICAL-ATLAS-ORACLE.json',import.meta.url),'utf8'));const moe:{granite:O;qwenKnownHandleOnly:(D&{shard:string;headerSHA256:string})[]}=JSON.parse(await readFile(new URL('../docs/QA-BROWSER-MOE-STORAGE-ORACLE.json',import.meta.url),'utf8'));
const digest=(b:Uint8Array)=>createHash('sha256').update(b).digest('hex');
function verifyModel(model:UnifiedModel,rows:D[],all:boolean){
  const ids=new Map(storedAtlasIdentities(model.tensors).map(t=>[t.name,t]));const records=new Map(model.tensors.map(t=>[t.name,t]));const groups=physicalStorageGroups(model.tensors);const members=groups.flatMap(g=>[...g.byRole.values()].flat());assert.equal(members.length,model.tensors.length);assert.equal(new Set(members.map(t=>t.name)).size,members.length);assert.equal(model.graph.edges.length,0);
  if(all)assert.equal(records.size,rows.length);
  for(const expected of rows){const id=ids.get(expected.name),t=records.get(expected.name);assert.ok(id&&t,expected.name);assert.deepEqual([t.dtype,t.logicalShape,t.byteOffset,t.byteLength,id.scope,id.ordinal,id.role],[expected.dtype,expected.shape,expected.byteOffset,expected.byteLength,expected.scope,expected.ordinal,expected.role],expected.name);const g=groups.find(x=>x.key===id.groupKey);assert.ok(g?.byRole.get(id.role)?.some(x=>x.name===t.name));}
  if(all){assert.equal(groups.reduce((a,g)=>a+g.members.reduce((s,t)=>s+t.byteLength,0),0),rows.reduce((a,r)=>a+r.byteLength,0));}
  return {testedDescriptors:rows.length,actualHeaderDescriptors:model.tensors.length,physicalGroups:groups.length,roleCells:groups.reduce((a,g)=>a+g.byRole.size,0),graphRoleNodes:model.graph.nodes.length,dataEdges:0,allDescriptorsTested:all};
}
const full=[];for(const o of [...dense.models,{...moe.granite,model:'Granite Instruct'}]){
  const path=resolve(root,o.source),file=await open(path,'r');try{const stat=await file.stat();const prefix=Buffer.alloc(8);await file.read(prefix,0,8,0);const end=8+Number(prefix.readBigUInt64LE(0));const header=Buffer.alloc(end-8);await file.read(header,0,header.length,8);assert.equal(digest(header),o.headerSHA256);let bytesRead=0;
  const source:ByteSliceSource={size:stat.size,name:o.source,readSlice:async(start,endAt)=>{assert.ok(start>=0&&endAt<=end,'header-only guard');const out=Buffer.alloc(endAt-start);const r=await file.read(out,0,out.byteLength,start);assert.equal(r.bytesRead,out.byteLength);bytesRead+=out.byteLength;return new Uint8Array(out);}};const model=await parseSafetensorsStreaming(source,o.source);full.push({model:o.model,headerSHA256:o.headerSHA256,...verifyModel(model,o.descriptors,true),headerBytesRead:bytesRead});}finally{await file.close();}}
const partial=[];for(const shard of ['00001','00002']){const rows=moe.qwenKnownHandleOnly.filter(r=>r.shard===shard);const header=await readFile(resolve(qwenDir,shard+'-raw-header.json'));assert.equal(digest(header),rows[0].headerSHA256);const len=Buffer.alloc(8);len.writeBigUInt64LE(BigInt(header.length));const prefix=Buffer.concat([len,header]);const size=shard==='00001'?3996199712:1284907696;const source:ByteSliceSource={name:'original header '+shard,size,readSlice:async(start,end)=>{assert.ok(start>=0&&end<=prefix.length,'no Qwen payload read');return new Uint8Array(prefix.subarray(start,end));}};const model=await parseSafetensorsStreaming(source,source.name);partial.push({shard,headerSHA256:rows[0].headerSHA256,...verifyModel(model,rows,false)});}
console.log(JSON.stringify({schema:'weightlab.browser-physical-coverage-qa/1',fullHeaders:full,partialQwenKnownHandles:partial,verifiedFullDescriptorTuples:full.reduce((a,x)=>a+x.testedDescriptors,0),verifiedPartialHandleTuples:partial.reduce((a,x)=>a+x.testedDescriptors,0),payloadReads:false,training:false},null,2));
