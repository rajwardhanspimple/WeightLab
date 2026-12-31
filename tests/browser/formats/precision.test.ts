import assert from 'node:assert/strict';
import test from 'node:test';
import { createMemoryByteSource } from '../../../src/core/types';
import {
  encodeTensorProto, parseNpy, parseONNX, parseSafetensors, parseSafetensorsStreaming,
  parseShardedSafetensorsStreaming, serializeNpy, serializeONNX, serializeSafetensors,
  serializeSafetensorsStreamingParts,
} from '../../../src/core/formats/formatsCodec';
import {
  f32ToF8E4M3, f32ToF8E5M2, f8E4M3ToF32, f8E5M2ToF32,
} from '../../../src/core/formats/quantCodecs';
import { verifyExportIntegrity, verifyStreamingExportIntegrity } from '../../../src/core/weightMath';
import { parseGGUF, serializeGGUF } from '../../../src/core/formats/ggufCodec';
import { createTensorIO } from '../../../src/core/storage/tensorIO';

const tensor = {name:'w', dtype:'F32', logicalShape:[1], rawBytes:new Uint8Array([0,0,128,63])};

// Independent TensorProto encodings. All enclosing lengths fit one varint byte.
function onnx(type:number, fields:number[], dims=[8,1]) {
  const body = [...dims,16,type,66,1,119,...fields];
  return Uint8Array.of(58,body.length+2,42,body.length,...body);
}
function roundTrip(bytes:Uint8Array) {
  const model=parseONNX(bytes,'in.onnx');
  const out=serializeONNX(model,model.metadata,model.tensors.map(t=>({...t,rawBytes:t.rawBytes!})));
  return parseONNX(out,'out.onnx').tensors[0];
}

test('ONNX int32_data holds bit patterns for half, bfloat and FP8 types',()=>{
  for (const [type,code,dtype] of [[10,0x3c00,'F16'],[16,0x3f80,'BF16'],[17,56,'F8_E4M3'],[19,60,'F8_E5M2']] as const) {
    const varint=code<128?[code]:[128|(code&127),code>>7];
    for (const fields of [[40,...varint],[42,varint.length,...varint]]) {
      const t=roundTrip(onnx(type,fields));
      assert.equal(t.dtype,dtype);
      assert.deepEqual([...t.rawBytes!],code<128?[code]:[code&255,code>>8]);
    }
  }
});
test('ONNX preserves signed and unsigned integer limits and scalar rank',()=>{
  const max64=[...Array(9).fill(255),1];
  const negativeSeven=[249,...Array(8).fill(255),1];
  const signed=roundTrip(onnx(6,[40,129,128,128,8,40,...negativeSeven],[8,2]));
  assert.deepEqual([...signed.rawBytes!],[1,0,0,1,249,255,255,255]);
  assert.deepEqual([...roundTrip(onnx(12,[88,255,255,255,255,15])).rawBytes!],[255,255,255,255]);
  const scalar=roundTrip(onnx(13,[90,10,...max64],[]));
  assert.deepEqual(scalar.logicalShape,[]);
  assert.deepEqual([...scalar.rawBytes!],Array(8).fill(255));
});
test('ONNX retains opaque raw bytes, original type and per-tensor metadata',()=>{
  const original=onnx(22,[74,1,211,98,3,100,111,99],[8,2]);
  const model=parseONNX(original,'packed.onnx');
  const t=roundTrip(original);
  assert.equal(t.isRawOnly,true);
  assert.notEqual(t.dtype,'F32');
  assert.deepEqual([...t.rawBytes!],[211]);
  const out=serializeONNX(model,[],[{...t,rawBytes:t.rawBytes!}]);
  assert.ok(Buffer.from(out).includes(Buffer.from([98,3,100,111,99])));
  assert.ok(Buffer.from(out).includes(Buffer.from([16,22])));
});
test('ONNX rejects mislabeled, absent, mixed or truncated payloads',()=>{
  assert.throws(()=>encodeTensorProto({...tensor,dtype:'Q4_0',logicalShape:[32],rawBytes:new Uint8Array(18)}));
  assert.throws(()=>encodeTensorProto({...tensor,rawBytes:new Uint8Array(3)}));
  for (const bad of [onnx(1,[]),onnx(1,[74,1,0]),onnx(1,[34,5,0,0,0,0,1]),
    onnx(1,[74,4,0,0,0,0,37,0,0,0,0]),onnx(8,[50,1,65]),onnx(1,[112,1]),onnx(6,[40,1],[8,2])])
    assert.throws(()=>parseONNX(bad,'bad.onnx'));
});

function st(json:string, size=4) {
  const h=new TextEncoder().encode(json), data=new Uint8Array(8+h.length+size);
  new DataView(data.buffer).setBigUint64(0,BigInt(h.length),true);
  data.set(h,8);
  return data;
}
const entry='{"dtype":"F32","shape":[1],"data_offsets":[0,4]}';
test('SafeTensors rejects ambiguous keys, invalid shapes, holes and extra bytes in both readers',async()=>{
  const bad=[st('{"__metadata__":123}',0),st('{"w":'+entry+',"\\u0077":'+entry+'}'),
    st('{"w":'+entry.replace('[1]','[-1,-1]')+'}'),st('{"w":'+entry.replace('[1]','[0.5,2]')+'}'),
    st('{"w":'+entry.replace('[0,4]','[0,4,9]')+'}'),st('{"w":'+entry.replace('[0,4]','[1,5]')+'}',5),
    st('{"w":'+entry+'}',5),st('{"w":'+entry.replace('[0,4]','[0.5,4.5]')+'}',5)];
  for (const bytes of bad) {
    assert.throws(()=>parseSafetensors(bytes,'bad.safetensors'));
    await assert.rejects(parseSafetensorsStreaming(createMemoryByteSource(bytes,'bad.safetensors'),'bad.safetensors'));
  }
});
test('SafeTensors preserves reserved object keys and valid empty tensors at a shared offset',()=>{
  const empty={...tensor,name:'empty',logicalShape:[0],rawBytes:new Uint8Array()};
  const bytes=serializeSafetensors([{key:'__proto__',valueType:'STRING',value:'ok'}],[empty,{...tensor,name:'__proto__'}]);
  const m=parseSafetensors(bytes,'out.safetensors');
  assert.deepEqual(m.tensors.map(t=>t.name),['empty','__proto__']);
  assert.equal(m.metadata[0].value,'ok');
  assert.equal(parseSafetensors(st('{"w":'+entry+',"e":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}'),'ok').tensors.length,2);
});
test('both SafeTensors writers reject lost entries, mismatched sizes and reserved tensor names',()=>{
  for (const items of [[tensor,tensor],[{...tensor,name:'__metadata__'}],[{...tensor,logicalShape:[2]}]]) {
    assert.throws(()=>serializeSafetensors([],items));
    assert.throws(()=>serializeSafetensorsStreamingParts([],items.map(t=>({...t,byteLength:4}))));
  }
  assert.throws(()=>serializeSafetensorsStreamingParts([],[{...tensor,byteLength:4,rawBytes:new Uint8Array(1)}]));
});
test('split loading refuses duplicate names and inconsistent shard indexes',async()=>{
  const bytes=serializeSafetensors([],[tensor]);
  const a=createMemoryByteSource(bytes,'a.safetensors'), b=createMemoryByteSource(bytes,'b.safetensors');
  await assert.rejects(parseShardedSafetensorsStreaming([a,b]),/duplicate/i);
  await assert.rejects(parseShardedSafetensorsStreaming([a,a]),/duplicate/i);
  await assert.rejects(parseShardedSafetensorsStreaming([a],JSON.stringify({weight_map:{w:b.name}})));
  await assert.rejects(parseShardedSafetensorsStreaming([a],JSON.stringify({weight_map:{w:a.name,lost:a.name}})));
});

test('NumPy demands an intact versioned header, shape tuple and exact payload',()=>{
  const bytes=serializeNpy(tensor);
  const corrupt=(a:string,b:string)=>new TextEncoder().encode(new TextDecoder().decode(bytes.subarray(10,-4)).replace(a,b));
  for(const [a,b] of [['(1,)','(1x)'],['(1,)','(1 )'],['shape','other'],['False','Maybe'],['False','TrueX']]){
    const copy=bytes.slice();copy.set(corrupt(a,b),10);
    assert.throws(()=>parseNpy(copy,'bad.npy'));
  }
  const unknown=bytes.slice();unknown[6]=4;
  assert.throws(()=>parseNpy(unknown,'bad.npy'));
  assert.throws(()=>parseNpy(Uint8Array.of(...bytes,1),'bad.npy'));
  assert.throws(()=>serializeNpy({...tensor,logicalShape:[2]}));
  for (const shape of [[],[0],[1],[1,1]]) {
    const valid=serializeNpy({...tensor,logicalShape:shape,rawBytes:shape[0]===0?new Uint8Array():tensor.rawBytes});
    assert.deepEqual(parseNpy(valid,'ok.npy').tensors[0].logicalShape,shape);
  }
});
test('FP8 scalar encoders use ties-to-even at every finite midpoint, including subnormals',()=>{
  for (const [last,decode,encode] of [[126,f8E4M3ToF32,f32ToF8E4M3],[123,f8E5M2ToF32,f32ToF8E5M2]] as const) {
    for (const sign of [0,128]) for(let i=0;i<=last;i++) {
      assert.equal(encode(decode(i|sign)),i|sign);
      if(i<last) assert.equal(encode((decode(i|sign)+decode((i+1)|sign))/2),(i+(i&1))|sign);
    }
  }
});
test('packed FP4 ranges use global scale boundaries, even at odd nibble starts',async()=>{
  const name='p.weight';
  const bytes=serializeSafetensors([],[
    {name,dtype:'U8',logicalShape:[2,12],rawBytes:new Uint8Array(24).fill(0x22)},
    {name:name+'_scale',dtype:'F8_E4M3',logicalShape:[3],rawBytes:Uint8Array.of(56,64,72)},
  ]);
  const m=parseSafetensors(bytes,'fp4.safetensors'), io=createTensorIO(m);
  const expected=Float32Array.from({length:48},(_,i)=>2**Math.floor(i/16));
  for (let start=0;start<48;start++) assert.deepEqual(await io.readFloatsRange(name,start,20),expected.slice(start,start+20));
  assert.deepEqual(await io.readAllFloats(name),expected);
  assert.deepEqual(await io.readRowSlice(name,1,3,13),expected.slice(27,40));
});


test('NumPy verification binds the one exported tensor to its original selection', async () => {
  const bytes = serializeNpy(tensor);
  const original = parseNpy(bytes, 'weights.npy');
  const verify = (b:Uint8Array) => verifyExportIntegrity(original,b,'npy',new Set(),new Set(),false,false);
  assert.equal((await verify(bytes)).verifiedUntouchedCount, 1);
  const changed = bytes.slice();
  changed[changed.length-1] ^= 1;
  assert.equal((await verify(changed)).passed, false);
  const many = parseSafetensors(serializeSafetensors([], [{...tensor,name:'a'},tensor]),'file.safetensors');
  assert.equal((await verifyExportIntegrity(many,bytes,'npy',new Set(),new Set(),false,false)).passed, false);
  assert.equal((await verifyExportIntegrity(many,bytes,'npy',new Set(),new Set(),false,false,[],[tensor])).passed, true);
  assert.equal((await verifyExportIntegrity(many,changed,'npy',new Set(['w']),new Set(),false,false,[],[tensor])).passed, false);
});

test('both export checks reject equal-length shape, dtype and inventory changes outside the sample', async () => {
  const list = Array.from({length:18}, (_,i) => ({...tensor,name:String(i)}));
  const original = parseSafetensors(serializeSafetensors([],list),'file.safetensors');
  const last = list.at(-1)!;
  for (const tail of [[{...last,logicalShape:[1,1]}],[{...last,dtype:'I32'}],[{...last,name:'other'}],[last,tensor]]) {
    const bytes = serializeSafetensors([], [...list.slice(0,-1), ...tail]);
    const source = createMemoryByteSource(bytes,'out.safetensors');
    assert.equal((await verifyExportIntegrity(original,bytes,'safetensors',new Set(['17']),new Set(),false,false)).passed, false);
    assert.equal((await verifyStreamingExportIntegrity(original,source,'safetensors',new Set(),new Set(),false,false)).passed, false);
  }
});

test('GGUF cannot silently write U32 or conflicting type IDs as F32', () => {
  assert.throws(() => serializeGGUF([], [{...tensor,dtype:'U32'}]));
  assert.throws(() => serializeGGUF([], [{...tensor,dtype:'I32',ggmlTypeId:0}]));
  assert.throws(() => serializeGGUF([], [tensor,tensor]));
});

test('GGUF rejects duplicate names and overlapping payloads even when both spans fit the file', () => {
  const bytes = serializeGGUF([], [tensor,{...tensor,name:'x'}]);
  // GGUF v3, no metadata. Each of these two descriptors is 33 bytes long.
  const duplicate = bytes.slice();
  duplicate[24+33+8] = 'w'.charCodeAt(0);
  assert.throws(() => parseGGUF(duplicate,'duplicate.gguf'),/duplicate/i);
  const overlap = bytes.slice();
  new DataView(overlap.buffer).setBigUint64(24+33+25,0n,true);
  assert.throws(() => parseGGUF(overlap,'overlap.gguf'),/overlap/i);
});

test('streaming verification catches changed edit bytes between the sampled ends', async () => {
  const rawBytes = new Uint8Array(128*1024);
  const data = {...tensor, dtype:'U8',logicalShape:[rawBytes.length],rawBytes};
  const model = parseSafetensors(serializeSafetensors([],[data]),'source.safetensors');
  const edits = new Map([['w', [{offset:70000, bytes:Uint8Array.of(123)}]]]);
  const verify = () => verifyStreamingExportIntegrity(model,
    createMemoryByteSource(serializeSafetensors([],[data]),'out.safetensors'),
    'safetensors',new Set(['w']),new Set(),false,false,[],edits);
  assert.equal((await verify()).passed,false);
  rawBytes[70000]=123;
  assert.equal((await verify()).passed,true);
});

test('ONNX six-bit floats use one code per typed entry and contiguous little-endian raw bits', () => {
  for (const type of [27,28]) {
    const fields = [42,5,63,1,32,63,8];
    const t = roundTrip(onnx(type,fields,[8,5]));
    assert.equal(t.isRawOnly,true);
    assert.deepEqual([...t.rawBytes!],[127,0,254,8]);
    assert.throws(()=>parseONNX(onnx(type,[40,64]),'bad.onnx'));
    // Counts 3 and 4 have the same packed size, but different typed lengths.
    assert.throws(()=>parseONNX(onnx(type,[42,3,1,2,3],[8,4]),'short.onnx'));
  }
});
