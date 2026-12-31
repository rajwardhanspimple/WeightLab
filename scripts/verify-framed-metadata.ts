/** Optional original-source QA. No network, no persistent output, no model assets bundled. */
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {parseGGUF,serializeGGUF,parseGGUFStreaming,buildGGUFHeaderBytes} from '../src/core/formats/ggufCodec';
import {createMemoryByteSource,createCompositeByteSource,CompositeByteSegment} from '../src/core/types';
import {verifyExportIntegrity,verifyStreamingExportIntegrity} from '../src/core/weightMath';
const path=process.argv[2];if(!path)throw new Error('Usage: node --import tsx scripts/verify-framed-metadata.ts LOCAL_PINNED_TINYSTORIES_GGUF');
const pinned='6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04';
const sha=(b:Uint8Array)=>createHash('sha256').update(b).digest('hex');
const raw=readFileSync(path);assert.equal(sha(raw),pinned,'Publisher-pinned original file SHA');
const name='blk.0.attn_q.weight',m=parseGGUF(raw,'original.gguf'),target=m.tensors.find(t=>t.name===name);
assert.ok(target?.rawBytes);assert.equal(target.rawBytes[2],0x9c);assert.equal(target.byteOffset+2,15704290);
const tokens=m.metadata.find(m=>m.key==='tokenizer.ggml.tokens')?.value;assert.ok(Array.isArray(tokens));assert.equal(tokens[30143],'\ufeff');
const patched=Uint8Array.from(target.rawBytes);patched[2]=0x9d;
const out=serializeGGUF(m.metadata,m.tensors.map(t=>({name:t.name,dtype:t.dtype,ggmlTypeId:t.ggmlTypeId,logicalShape:t.logicalShape,rawBytes:t.name===name?patched:t.rawBytes!})),m.alignment);
const expected=Buffer.from(raw);expected[target.byteOffset+2]=0x9d;
assert.deepEqual(Buffer.from(out),expected,'Entire file must equal original except chosen nibble');
const memory=await verifyExportIntegrity(m,out,'gguf',new Set([name]),new Set(),false,false);assert.equal(memory.passed,true,JSON.stringify(memory.invariantChecks));
const disk=await parseGGUFStreaming(createMemoryByteSource(raw,'original.gguf'),'original.gguf');
const t=disk.tensors.map(t=>({name:t.name,dtype:t.dtype,ggmlTypeId:t.ggmlTypeId,logicalShape:t.logicalShape,byteLength:t.byteLength,rawBytes:t.name===name?patched:undefined,source:t.source!,sourceByteOffset:t.byteOffset}));
const head=buildGGUFHeaderBytes(disk.metadata,t,disk.alignment);const seg:CompositeByteSegment[]=[{kind:'bytes',bytes:head.headerBytes}];let cur=head.headerBytes.length;
for(let i=0;i<t.length;i++){const row=t[i],pos=head.dataSectionOffset+head.tensorRelOffsets[i];if(pos>cur)seg.push({kind:'zeros',length:pos-cur});seg.push(row.rawBytes?{kind:'bytes',bytes:row.rawBytes}:{kind:'slice',source:row.source,start:row.sourceByteOffset,length:row.byteLength});cur=pos+row.byteLength;}
const stream=createCompositeByteSource(seg,'stream.gguf');assert.deepEqual(Buffer.from(await stream.readSlice(0,stream.size)),expected);
const streamed=await verifyStreamingExportIntegrity(disk,stream,'gguf',new Set([name]),new Set(),false,false);assert.equal(streamed.passed,true,JSON.stringify(streamed.invariantChecks));
assert.equal(sha(readFileSync(path)),pinned,'Original unchanged');
console.log(JSON.stringify({schema:'weightlab.framed-metadata-qa/1',sourceSHA256:pinned,outputSHA256:sha(out),sourceBytes:raw.length,outputBytes:out.length,descriptors:m.tensors.length,metadataEntries:m.metadata.length,metadataValueCount:m.metadata.reduce((a,x)=>a+(Array.isArray(x.value)?x.value.length:1),0),metadataWireAllExact:true,fullFileOnlyOneByteChanged:true,absoluteByteOffset:target.byteOffset+2,byteBefore:0x9c,byteAfter:0x9d,originalSourceUnchanged:true,memoryReport:memory.invariantChecks,streamingReport:streamed.invariantChecks},null,2));
