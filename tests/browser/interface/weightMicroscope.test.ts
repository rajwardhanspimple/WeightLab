import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';
import { parseSafetensors } from '../../../src/core/formats/formatsCodec';
import { bf16ToF32, f16ToF32, decodeIEEE754Bits } from '../../../src/core/formats/quantCodecs';

// Exercise the very same inline code a visitor downloads, without a DOM or
// third-party dependencies. Only the repository's own model script runs here.
const html = readFileSync(new URL('../../../docs/weight-microscope.html', import.meta.url), 'utf8');
const script = html.match(/<script id="model">([\s\S]*?)<\/script>/)?.[1];
assert.ok(script);
const lab = runInNewContext(script + '\n({ fixture, encode, decode, checkpoint })', { TextEncoder }) as {
  fixture: (dtype: string) => number[];
  encode: (value: number, dtype: string) => number;
  decode: (word: number, dtype: string) => number;
  checkpoint: (words: number[], dtype: string) => Uint8Array;
};

test('microscope agrees with workbench decoding for every half and bfloat word', () => {
  for (let word = 0; word <= 0xffff; word++) {
    for (const [type, expected] of [['F16', f16ToF32(word)], ['BF16', bf16ToF32(word)]] as const) {
      const x = lab.decode(word, type);
      assert.equal(x, expected);
      if (!Number.isNaN(x)) assert.equal(lab.encode(x, type), word);
    }
  }
  assert.equal(lab.encode(1 + 2 ** -11, 'F16'), 0x3c00);
  assert.equal(lab.encode(1 + 2 ** -8, 'BF16'), 0x3f80);
  assert.equal(lab.encode(-(2 ** -25), 'F16'), 0x8000);
  assert.equal(lab.encode(65520, 'F16'), 0x7c00);
});

test('saved microscope edits reopen in the workbench at the selected cell only', () => {
  const source = readFileSync(new URL('../../../src/data/Qwen2.5-0.5B-excerpt.safetensors', import.meta.url));
  const query = parseSafetensors(Uint8Array.from(source), 'qwen.safetensors').tensors[0];
  const view = new DataView(query.rawBytes!.buffer, query.rawBytes!.byteOffset, query.rawBytes!.length);
  const wordsBF16 = lab.fixture('BF16');
  for (let i = 0; i < wordsBF16.length; i++) {
    assert.equal(wordsBF16[i], view.getUint16((Math.floor(i / 20) * 64 + i % 20) * 2, true));
  }
  for (const type of ['F16', 'BF16', 'F32']) {
    const width = type === 'F32' ? 4 : 2;
    const words = lab.fixture(type);
    const i = 6 * 20 + 8;
    assert.equal(lab.decode(words[i], type), -0.04833984375);
    const before = Uint8Array.from(lab.checkpoint(words, type));
    words[i] = (words[i] ^ (1 << (8 * width - 1))) >>> 0;
    const after = Uint8Array.from(lab.checkpoint(words, type));
    const model = parseSafetensors(after, 'sample.safetensors');
    assert.equal(model.tensors.length, 1);
    const [tensor] = model.tensors;
    assert.equal(tensor.name, 'model.layers.0.self_attn.q_proj.weight');
    assert.equal(tensor.dtype, type);
    assert.deepEqual(tensor.physicalShape, [14, 20]);
    assert.ok(tensor.rawBytes);
    const bytes = tensor.rawBytes.subarray(i * width, (i + 1) * width);
    assert.equal(decodeIEEE754Bits(bytes, type).decodedValue, 0.04833984375);
    if (type === 'F16') assert.deepEqual([...bytes], [48, 42]);
    before[tensor.byteOffset + (i + 1) * width - 1] ^= 0x80;
    assert.deepEqual(after, before);
  }
});
