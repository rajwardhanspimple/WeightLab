import test from 'node:test';
import assert from 'node:assert/strict';
import {parseGGUF,parseGGUFStreaming,serializeGGUF} from '../../../src/core/formats/ggufCodec';
import {parseONNX,serializeONNX} from '../../../src/core/formats/formatsCodec';
import {createMemoryByteSource,GGUFValueType,MetadataEntry} from '../../../src/core/types';
import {verifyExportIntegrity,verifyStreamingExportIntegrity} from '../../../src/core/weightMath';

// Independent wire author, not the application encoder under test.
const u32=(v:number)=>{const b=Buffer.alloc(4);b.writeUInt32LE(v);return b;};
const u64=(v:number|bigint)=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(v));return b;};
const i64=(v:bigint)=>{const b=Buffer.alloc(8);b.writeBigInt64LE(v);return b;};
const framed=(v:string|Buffer)=>{const b=typeof v==='string'?Buffer.from(v,'utf8'):v;return Buffer.concat([u64(b.length),b]);};
const entry=(name:string,kind:number,value:Buffer)=>Buffer.concat([framed(name),u32(kind),value]);
const T=GGUFValueType;
const makeGGUF=(entries:Buffer[])=>{
  const h=Buffer.concat([Buffer.from('GGUF'),u32(3),u64(1),u64(entries.length),...entries,framed('\uFEFFtensor'),u32(1),u64(2),u32(0),u64(0)]);
  return Buffer.concat([h,Buffer.alloc((32-h.length%32)%32),Buffer.from('0000803f000000c0','hex')]);
};
const originalEntries=[
  entry('tokenizer.ggml.tokens',T.ARRAY,Buffer.concat([u32(T.STRING),u64(4),framed('\uFEFF'),framed('\uFEFFword'),framed('normal'),framed('')])),
  entry('value',T.STRING,framed('\uFEFFvalue')),
  entry('\uFEFFvalue',T.STRING,framed('different key')),
  entry('exact.signed',T.INT64,i64(9007199254740993n)),
  entry('exact.neg',T.INT64,i64(-9007199254740993n)),
  entry('exact.max',T.INT64,i64(9223372036854775807n)),
  entry('exact.min',T.INT64,i64(-9223372036854775808n)),
  entry('exact.uint',T.UINT64,u64(18446744073709551615n)),
  entry('exact.i64.array',T.ARRAY,Buffer.concat([u32(T.INT64),u64(3),i64(0n),i64(9007199254740993n),i64(-9223372036854775808n)])),
  entry('float.payload',T.FLOAT32,Buffer.from('4523a17f','hex')),
  entry('double.payload',T.FLOAT64,Buffer.from('341200000000f87f','hex')),
  entry('negative.zero',T.FLOAT32,Buffer.from('00000080','hex')),
  entry('negative.zero64',T.FLOAT64,Buffer.from('0000000000000080','hex')),
  entry('general.alignment',T.UINT32,u32(32)),
];
function get(model:ReturnType<typeof parseGGUF>,name:string){const m=model.metadata.find(m=>m.key===name);assert.ok(m,name);return m;}
function tensorRows(model:ReturnType<typeof parseGGUF>){return model.tensors.map(t=>({name:t.name,dtype:t.dtype,ggmlTypeId:t.ggmlTypeId,logicalShape:t.logicalShape,rawBytes:t.rawBytes!}));}
const guard=async (original:ReturnType<typeof parseGGUF>,output:Uint8Array,intended?:MetadataEntry[],streaming=false)=>streaming
  ?verifyStreamingExportIntegrity(original,createMemoryByteSource(output,'verified.gguf'),'gguf',new Set(),new Set(),false,false,intended)
  :verifyExportIntegrity(original,output,'gguf',new Set(),new Set(),false,false,intended);

test('independently authored GGUF literal BOM, signed/unsigned 64-bit extremes, NaN payloads and negative zero preserve every original frame and tensor byte',async()=>{
  const raw=makeGGUF(originalEntries);const original=parseGGUF(raw,'framed.gguf');
  assert.deepEqual(get(original,'tokenizer.ggml.tokens').value,['\uFEFF','\uFEFFword','normal','']);
  assert.equal(get(original,'value').value,'\uFEFFvalue');assert.equal(get(original,'\uFEFFvalue').value,'different key');
  assert.equal(get(original,'exact.signed').value,'9007199254740993');assert.equal(get(original,'exact.neg').value,'-9007199254740993');
  assert.equal(get(original,'exact.max').value,'9223372036854775807');assert.equal(get(original,'exact.min').value,'-9223372036854775808');
  assert.equal(get(original,'exact.uint').value,'18446744073709551615');assert.deepEqual(get(original,'exact.i64.array').value,[0,'9007199254740993','-9223372036854775808']);
  assert.ok(Number.isNaN(get(original,'float.payload').value));assert.ok(Object.is(get(original,'negative.zero').value,-0));
  assert.equal(original.tensors[0].name,'\uFEFFtensor');
  const exported=serializeGGUF(original.metadata,tensorRows(original));assert.deepEqual(Buffer.from(exported),raw);
  for(const streaming of [false,true]){const checked=await guard(original,exported,undefined,streaming);assert.ok(checked.passed,JSON.stringify(checked.invariantChecks));assert.match(checked.invariantChecks.find(x=>x.name.startsWith('GGUF Metadata'))!.detail,/14 unchanged original value frames byte-identical/);}
  const streamed=await parseGGUFStreaming(createMemoryByteSource(raw,'source.gguf'),'source.gguf');assert.deepEqual(streamed.metadata.map(m=>m.value),original.metadata.map(m=>m.value));
  assert.deepEqual(streamed.metadata.map(m=>m.ggufOriginalWire?.bytes),original.metadata.map(m=>m.ggufOriginalWire?.bytes));
});

test('GGUF verification rejects changed untouched UTF8 or float wire payload, and recognizes explicit add/change/delete with exact integer range',async()=>{
  const raw=makeGGUF(originalEntries),source=parseGGUF(raw,'original.gguf');
  const tamper=Buffer.from(raw);const needle=Buffer.from('\uFEFFword');const p=tamper.indexOf(needle);assert.ok(p>=0);tamper.set(Buffer.from('abcword'),p);
  const nanTamper=Buffer.from(raw);const n=nanTamper.indexOf(Buffer.from('4523a17f','hex'));assert.ok(n>=0);nanTamper[n]=0x46;assert.ok(Number.isNaN(get(parseGGUF(nanTamper,'tampered.gguf'),'float.payload').value));
  for(const streaming of [false,true]){
    const invalid=await guard(source,tamper,undefined,streaming);assert.equal(invalid.passed,false);assert.match(invalid.invariantChecks.find(x=>x.name.startsWith('GGUF Metadata'))!.detail,/tokenizer.ggml.tokens/);
    const wrongWire=await guard(source,nanTamper,undefined,streaming);assert.equal(wrongWire.passed,false);assert.match(wrongWire.invariantChecks.find(x=>x.name.startsWith('GGUF Metadata'))!.detail,/original wire mismatch: float.payload/);
  }
  const desired=source.metadata.map(m=>m.key==='exact.signed'?{...m,value:'-9223372036854775807',isModified:true}:m.key==='value'?{...m,isDeleted:true,isModified:true}:m);
  desired.push({key:'new.BOM',valueType:'STRING',value:'\uFEFFnew',isAdded:true,isModified:true});
  desired.push({key:'new.f32',valueType:'FLOAT32',value:0.1,isAdded:true,isModified:true});
  const edited=serializeGGUF(desired,tensorRows(source));
  for(const streaming of [false,true]){
    assert.equal((await guard(source,edited,undefined,streaming)).passed,false,'unrequested metadata edits');
    const report=await guard(source,edited,desired,streaming);assert.equal(report.passed,true,JSON.stringify(report.invariantChecks));
    assert.match(report.invariantChecks.find(x=>x.name.startsWith('GGUF Metadata'))!.detail,/3 intentional added\/changed; 1 intentionally removed/);
  }
  const again=parseGGUF(edited,'edited.gguf');assert.equal(get(again,'exact.signed').value,'-9223372036854775807');assert.equal(get(again,'new.BOM').value,'\uFEFFnew');assert.equal(get(again,'new.f32').value,Math.fround(0.1));
  const rejected=source.metadata.map(m=>m.key==='exact.max'?{...m,value:'9223372036854775808',isModified:true}:m);
  assert.throws(()=>serializeGGUF(rejected,tensorRows(source)),/out of range/);
  assert.throws(()=>serializeGGUF([{key:'bad',valueType:'STRING',value:'\uD800'}],[]),/surrogate/);
  const invalidUTF8=makeGGUF([entry('bad',T.STRING,framed(Buffer.from('c0af','hex')))]);
  assert.throws(()=>parseGGUF(invalidUTF8,'bad.gguf'),/UTF-8|encoded data/i);
  await assert.rejects(()=>parseGGUFStreaming(createMemoryByteSource(invalidUTF8,'bad.gguf'),'bad.gguf'),/UTF-8|encoded data/i);
  assert.throws(()=>parseGGUF(makeGGUF([entry('same',T.STRING,framed('first')),entry('same',T.STRING,framed('second'))]),'duplicate.gguf'),/Duplicate GGUF metadata key/);
});

// Independently author the ONNX protobuf, including distinct BOM-prefixed identities and values.
const vr=(n:number)=>{const out:number[]=[];do{out.push((n&127)|(n>=128?128:0));n>>>=7;}while(n);return Buffer.from(out);};
const field=(id:number,b:string|Buffer)=>{const bytes=typeof b==='string'?Buffer.from(b,'utf8'):b;return Buffer.concat([vr(id*8+2),vr(bytes.length),bytes]);};
const node=(name:string,ins:string[],outs:string[])=>Buffer.concat([...ins.map(s=>field(1,s)),...outs.map(s=>field(2,s)),field(3,name),field(4,'Identity')]);
function onnx(producer:string|Buffer){return Buffer.concat([Buffer.from([8,8]),field(2,producer),field(7,Buffer.concat([field(1,node('\uFEFFseed',['input'],['\uFEFFA'])),field(1,node('seed',['input'],['A'])),field(1,node('join',['\uFEFFA','A'],['output'])),field(2,'\uFEFFgraph')])),field(14,Buffer.concat([field(1,'\uFEFFkey'),field(2,'\uFEFFvalue')]))]);}

test('ONNX framed BOM is literal name, graph, producer, metadata and declared value identity; malformed UTF8 refuses',async()=>{
  const source=onnx('\uFEFFproducer');const model=parseONNX(source,'framed.onnx');
  assert.equal(model.metadata.find(m=>m.key==='onnx.producer_name')?.value,'\uFEFFproducer');
  assert.equal(model.metadata.find(m=>m.key==='\uFEFFkey')?.value,'\uFEFFvalue');
  assert.equal(model.rawSource?.onnxGraphName,'\uFEFFgraph');
  assert.deepEqual(model.graph.nodes.map(n=>n.id),['\uFEFFseed','seed','join']);
  const edges=[{from:'\uFEFFseed',to:'join',label:'\uFEFFA'},{from:'seed',to:'join',label:'A'}];
  assert.deepEqual(model.graph.edges,edges);const reparsed=parseONNX(serializeONNX(model,model.metadata,[]),'out.onnx');
  assert.deepEqual(reparsed.graph.edges,edges);assert.deepEqual(reparsed.metadata,model.metadata);assert.equal(reparsed.rawSource?.onnxGraphName,'\uFEFFgraph');assert.deepEqual(reparsed.rawSource?.onnxNodesRaw,model.rawSource?.onnxNodesRaw);
  assert.throws(()=>parseONNX(onnx(Buffer.from('c0af','hex')),'bad.onnx'),/UTF-8|encoded data/i);
  const wanted=model.metadata.map(m=>m.key==='onnx.producer_name'?{...m,value:'new\uFEFFproducer'}:m);
  const output=serializeONNX(model,wanted,[]);
  const verify=async (bytes:Uint8Array,desired?:MetadataEntry[])=>verifyExportIntegrity(model,bytes,'onnx',new Set(),new Set(),false,false,desired);
  assert.equal((await verify(output)).passed,false);
  assert.equal((await verify(output,wanted)).passed,true);
  assert.equal((await verify(serializeONNX(model,model.metadata,[]))).passed,true);
  const withExactVersion=Buffer.concat([source,Buffer.from([0x28,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x7f])]);
  const version=parseONNX(withExactVersion,'version.onnx');assert.equal(version.metadata.find(m=>m.key==='onnx.model_version')?.value,'9223372036854775807');
  assert.equal(parseONNX(serializeONNX(version,version.metadata,[]),'version-round.onnx').metadata.find(m=>m.key==='onnx.model_version')?.value,'9223372036854775807');
  // An unknown custom property with an onnx. prefix must not be silently discarded.
  const custom=[...model.metadata,{key:'onnx.custom',valueType:'STRING',value:'custom'}];
  assert.equal(parseONNX(serializeONNX(model,custom,[]),'custom.onnx').metadata.find(m=>m.key==='onnx.custom')?.value,'custom');
  const ambiguous=Buffer.concat([source,field(14,Buffer.concat([field(1,'onnx.domain'),field(2,'must not become a different field')]))]);
  assert.throws(()=>parseONNX(ambiguous,'ambiguous.onnx'),/Ambiguous ONNX metadata/);
});
