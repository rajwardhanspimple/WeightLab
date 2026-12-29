import assert from 'node:assert/strict';
import test from 'node:test';
import { parseONNX, serializeONNX, parseNpy, parseSafetensors, serializeSafetensors,
  parseShardedSafetensorsStreaming, parseSafetensorsStreaming } from './formatsCodec';
import { TensorIO } from './tensorIO';
import { decodeTensorBytesToFloat32 } from './quantCodecs';

// Assemble wire fields independently of the writer. Every payload here fits a one-byte length.
function varint(n: bigint): number[] {
  const bytes: number[] = [];
  for (n = BigInt.asUintN(64, n); n > 127n; n >>= 7n) bytes.push(Number(n & 127n) | 128);
  return [...bytes, Number(n)];
}
const field = (id: number, data: number[]) => [id * 8 + 2, data.length, ...data];
function onnx(id: number, payload: number[], shape = [1]) {
  const tensor = [...field(1, shape), 16, id, ...field(8, [119]), ...payload];
  return parseONNX(Uint8Array.from([8, 10, ...field(7, field(5, tensor))]), 'w.onnx');
}
for (const [id, word] of [[10, 0x3c00], [16, 0x3f80]]) {
  test('ONNX int32_data preserves 1.0 bit pattern for type ' + id, () => {
    const t = onnx(id, field(5, varint(BigInt(word)))).tensors[0];
    assert.equal(decodeTensorBytesToFloat32(t.rawBytes!, t.dtype, 1)[0], 1);
  });
}
test('ONNX signed int32_data is exact for unpacked negatives and packed positives', () => {
  const t = onnx(6, [...field(5, varint(16777217n)), 40, ...varint(-2147483647n)], [2]).tensors[0];
  assert.deepEqual([...new Int32Array(t.rawBytes!.buffer)], [16777217, -2147483647]);
});
test('ONNX uint64_data supports both widths and both encodings', () => {
  const max = 2n ** 64n - 1n;
  const t = onnx(13, [88, ...varint(max), ...field(11, varint(9007199254740993n))], [2]).tensors[0];
  assert.deepEqual([...new BigUint64Array(t.rawBytes!.buffer)], [max, 9007199254740993n]);
  assert.deepEqual([...onnx(12, field(11, varint(4294967295n))).tensors[0].rawBytes!], [255,255,255,255]);
});
test('ONNX raw-only tensors keep type and bytes through export', () => {
  const model = onnx(18, field(9, [128]));
  const t = model.tensors[0];
  assert.ok(t.isRawOnly);
  const out = serializeONNX(model, [], [{...t, rawBytes: t.rawBytes!}]);
  assert.ok(Buffer.from(out).includes(Buffer.from([16, 18, 66, 1, 119, 74, 1, 128])));
  assert.throws(() => onnx(8, field(6, [97])));
  assert.throws(() => onnx(127, field(9, [1])));
  assert.throws(() => onnx(1, field(9, [1])));
});
test('ONNX refuses to export GGUF block bytes under an F32 type', () => {
  const model = onnx(1, field(9, [0,0,0,0]));
  assert.throws(() => serializeONNX(model, [], [
    {name:'w', dtype:'Q4_0', logicalShape:[32], rawBytes:new Uint8Array(18)}
  ]), /Q4_0/);
});
test('FP4 ranges across scale boundaries equal full decode at every offset', async () => {
  const bytes = serializeSafetensors([], [
    {name:'w.weight',dtype:'U8',logicalShape:[24],rawBytes:new Uint8Array(24).fill(34)},
    {name:'w.weight_scale',dtype:'F8_E4M3',logicalShape:[3],rawBytes:Uint8Array.of(56,64,72)}
  ]);
  const model = parseSafetensors(bytes, 'w.safetensors');
  const io = new TensorIO(model);
  const read = (s: number, n: number) => io.readPackedFp4Range(model.tensors[0], s, n);
  const all = await read(0, 48);
  assert.deepEqual([all[0], all[16], all[32]], [1,2,4]);
  for (let s=0; s<48; s++) assert.deepEqual(await read(s,19), all.slice(s,s+19));
});
const utf8 = (s:string) => new TextEncoder().encode(s);
function safe(header: string, length = 1) {
  const json = utf8(header);
  const bytes = new Uint8Array(8 + json.length + length);
  new DataView(bytes.buffer).setBigUint64(0,BigInt(json.length),true);
  bytes.set(json,8);
  return bytes;
}
const source = (bytes:Uint8Array, name:string) => ({
  name,size:bytes.length,readSlice:async (a:number,b:number) => bytes.slice(a,b)
});
const entry = '"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}';
test('SafeTensors rejects invalid shapes, offsets, metadata, duplicate keys and unclaimed bytes', async () => {
  for (const bytes of [
    safe('{' + entry.replace('[1]', '["1"]') + '}'), safe('{' + entry.replace('[0,1]', '[0,1,2]') + '}'),
    safe('{' + entry + ',"__metadata__":[]}'), safe('{' + entry + ',' + entry + '}'),
    safe('{' + entry + '}',2), safe('{' + entry.replace('[0,1]', '[1,2]') + '}',2)
  ]) {
    assert.throws(() => parseSafetensors(bytes,'w'));
    await assert.rejects(parseSafetensorsStreaming(source(bytes,'w'),'w'));
  }
});
test('Split SafeTensors reports duplicate names and both files', async () => {
  const bytes = safe('{' + entry + '}');
  await assert.rejects(parseShardedSafetensorsStreaming([source(bytes,'a.st'),source(bytes,'b.st')]), /duplicate.*w.*a\.st.*b\.st/i);
});
test('NumPy rejects invalid versions, dictionary fields, dimensions and extra data', () => {
  function npy(dict:string, version=1, size=1) {
    const header = utf8(dict.padEnd(69)+'\n');
    return Uint8Array.of(147,78,85,77,80,89,version,0,header.length,0,...header,...new Uint8Array(size));
  }
  const valid = "{'descr':'|u1','fortran_order':False,'shape':(1,),}";
  for (const bad of [npy(valid.replace('1,','1x,')),npy(valid.replace('shape','missing')),
    npy(valid.replace('False','false')),npy(valid,1,2),npy(valid,4),npy(valid.replace('(1,)','(1)'))]) {
    assert.throws(() => parseNpy(bad,'w.npy'));
  }
  assert.deepEqual(parseNpy(npy(valid),'w.npy').tensors[0].logicalShape,[1]);
});
