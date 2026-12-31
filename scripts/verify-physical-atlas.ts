import assert from 'node:assert/strict';
import { open, readFile } from 'node:fs/promises';
import { resolve, isAbsolute } from 'node:path';
import { createHash } from 'node:crypto';
import { declaredFixture } from '../tests/browser/fixtures/storageTopologyFixture.js';
import { parseSafetensorsStreaming, parseONNX } from '../src/core/formats/formatsCodec.js';
import { storedAtlasIdentities } from '../src/core/storage/storageTopology.js';
import { layoutGraph } from '../src/core/visualization/graphLayout.js';
type Descriptor={name:string;scope:string;ordinal:number|null;role:string;dtype:string;shape:number[];byteOffset:number;byteLength:number};
type Oracle={models:{model:string;source:string;headerSHA256:string;expectedStorageEdges:number;descriptors:Descriptor[]}[]};
const [manifestPath,sourceRoot='.',onnxPath]=process.argv.slice(2);
if(!manifestPath)throw Error('Usage: node --import tsx scripts/verify-physical-atlas.ts LOCAL_RAW_HEADER_ORACLE SOURCE_ROOT [AUTHORED_ONNX]');
const oracle:Oracle=JSON.parse(await readFile(manifestPath,'utf8'));
const proof=[];
for(const a of oracle.models){
  const source=isAbsolute(a.source)?a.source:resolve(sourceRoot,a.source),h=await open(source,'r');
  try{
    const {size}=await h.stat();
    const prefix=new Uint8Array(8);assert.equal((await h.read(prefix,0,8,0)).bytesRead,8);const headerSize=Number(new DataView(prefix.buffer).getBigUint64(0,true));assert.ok(Number.isSafeInteger(headerSize)&&headerSize>0&&headerSize<100*1024*1024);const rawHeader=new Uint8Array(headerSize);assert.equal((await h.read(rawHeader,0,headerSize,8)).bytesRead,headerSize);assert.equal(createHash("sha256").update(rawHeader).digest("hex"),a.headerSHA256,"Exact raw pinned header");let readCalls=0,readBytes=0;
    const model=await parseSafetensorsStreaming({name:a.model,size,async readSlice(start,end){assert.ok(start>=0&&end<=8+headerSize,"No original payload read");readCalls++;readBytes+=end-start;const b=new Uint8Array(end-start);const {bytesRead}=await h.read(b,0,b.length,start);assert.equal(bytesRead,b.length);return b;}},a.model);
    const actual=new Map(storedAtlasIdentities(model.tensors).map(t=>[t.name,t]));
    const membership=new Map<string,typeof model.graph.nodes[number]>();
    for(const node of model.graph.nodes)for(const t of node.tensorNames){assert.ok(!membership.has(t),'duplicate '+t);membership.set(t,node);}
    assert.equal(model.graph.edges.length,a.expectedStorageEdges);assert.equal(model.graph.evidence,'stored-name-scope');
    assert.equal(model.tensors.length,a.descriptors.length);assert.equal(membership.size,a.descriptors.length);
    for(const d of a.descriptors){
      const t=model.tensors.find(t=>t.name===d.name),g=actual.get(d.name),n=membership.get(d.name);assert.ok(t&&g&&n,d.name);
      assert.equal(t.dtype,d.dtype,d.name);assert.deepEqual(t.logicalShape,d.shape,d.name);assert.equal(t.byteOffset,d.byteOffset,d.name);assert.equal(t.byteLength,d.byteLength,d.name);
      assert.deepEqual([g.scope,g.ordinal,g.role,n.storageScope,n.layerIndex,n.storageRole],[d.scope,d.ordinal,d.role,d.scope,d.ordinal,d.role],d.name);
    }
    const groupedBytes=model.graph.nodes.reduce((n,x)=>n+(x.storedBytes??0),0);
    const groupedElements=model.graph.nodes.reduce((n,x)=>n+x.paramCount,0);
    assert.equal(groupedBytes,a.descriptors.reduce((n,x)=>n+x.byteLength,0));assert.equal(groupedElements,model.totalParams);
    const layout=layoutGraph(model.graph.nodes,model.graph.edges,false);
    const scopes=new Map<string,{lo:number;hi:number}>();
    for(const p of layout.nodes){const scope=p.node.storageScope!;const bank=scopes.get(scope)??{lo:p.x,hi:p.x+p.w};bank.lo=Math.min(bank.lo,p.x);bank.hi=Math.max(bank.hi,p.x+p.w);scopes.set(scope,bank);}
    const spans=[...scopes.values()].sort((a,b)=>a.lo-b.lo);assert.ok(spans.every((s,i)=>i===0||s.lo>spans[i-1].hi),"No overlapping physical scope banks");
    for(let i=0;i<layout.nodes.length;i++)for(let j=0;j<i;j++){const a=layout.nodes[i],b=layout.nodes[j];assert.ok(a.x+a.w<=b.x||b.x+b.w<=a.x||a.y+a.h<=b.y||b.y+b.h<=a.y,"No overlapping stored node tiles");}
    proof.push({model:a.model,headerSHA256:a.headerSHA256,descriptors:a.descriptors.length,groups:model.graph.nodes.length,storedBytes:groupedBytes,elements:groupedElements,scopeBanks:scopes.size,executionEdges:0,headerReadCalls:readCalls,headerBytesRead:readBytes});
  }finally{await h.close();}
}
const onnx=parseONNX(onnxPath?new Uint8Array(await readFile(onnxPath)):declaredFixture(),'diamond.onnx');assert.equal(onnx.graph.evidence,'declared-onnx');
assert.deepEqual(onnx.graph.nodes.map(n=>[n.label,n.opType]),[['seed','Add'],['left','Relu'],['right','Neg'],['join','Add'],['independent','Identity']]);
assert.deepEqual(onnx.graph.edges,[{from:'seed',to:'left',label:'A'},{from:'seed',to:'right',label:'A'},{from:'left',to:'join',label:'B'},{from:'right',to:'join',label:'C'}]);
const layout=layoutGraph(onnx.graph.nodes,onnx.graph.edges,true),positions=new Map(layout.nodes.map(p=>[p.node.id,p]));
assert.equal(positions.get('left')!.y,positions.get('right')!.y);assert.notEqual(positions.get('left')!.x,positions.get('right')!.x);
assert.ok(positions.get('seed')!.y<positions.get('left')!.y&&positions.get('join')!.y>positions.get('left')!.y);
assert.equal(layout.edges.length,4);assert.ok(!layout.edges.some(e=>e.edge.from==='independent'||e.edge.to==='independent'));
console.log(JSON.stringify({schema:'weightlab.browser-physical-atlas-qa/1',originalSourceHeaders:proof,totalExactDescriptors:proof.reduce((n,x)=>n+x.descriptors,0),onnxDeclaredControl:{nodes:5,exactDeclaredEdges:4,branchSynchronizedRank:true,independentNodeNoEdge:true},training:false,payloadReads:false},null,2));
