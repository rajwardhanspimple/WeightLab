// Optional independent QA, no network or model download. Supply the pinned file.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join, resolve } from 'node:path';

const [, , executable, checkpoint] = process.argv;
if (!executable || !checkpoint) throw Error('Usage: node tests/smollm2-inspection.mjs STUDIO PINNED_SMOLLM2_135M.safetensors');
const exe = resolve(executable), file = resolve(checkpoint);
const original = readFileSync(file);
const digest = createHash('sha256').update(original).digest('hex');
assert.equal(digest, '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1');
const start = 8 + Number(original.readBigUInt64LE());
const header = JSON.parse(original.subarray(8, start));
const tensors = Object.entries(header).filter(([name]) => name !== '__metadata__');
assert.equal(tensors.length, 272);
const role = name => {
  if (name === 'model.embed_tokens.weight') return 'Embedding';
  if (/norm\.weight$/.test(name)) return 'Norm';
  if (/\.self_attn\.(q|k|v|o)_proj\.weight$/.test(name)) return 'Attention';
  if (/\.mlp\.(down|gate|up)_proj\.weight$/.test(name)) return 'Feedforward';
  throw Error('Unexpected tensor for this fixed architecture: ' + name);
};
const shardFiles = ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'];
const temp = mkdtempSync(join(tmpdir(), 'weightlab-smollm2-qa-'));
try {
  const wm = {};
  shardFiles.forEach((shard, i) => {
    const desc = {}, chunks = []; let n = 0;
    tensors.filter((_, j) => j % 2 === i).forEach(([name, t]) => {
      const data = original.subarray(start+t.data_offsets[0], start+t.data_offsets[1]);
      wm[name] = shard; desc[name] = {dtype:t.dtype, shape:t.shape, data_offsets:[n, n+data.length]};
      chunks.push(data); n += data.length;
    });
    const json = Buffer.from(JSON.stringify(desc)), padded = Buffer.alloc(Math.ceil(json.length/8)*8, 32);
    json.copy(padded); const length = Buffer.alloc(8); length.writeBigUInt64LE(BigInt(padded.length));
    writeFileSync(join(temp, shard), Buffer.concat([length, padded, ...chunks]));
  });
  const index = join(temp, 'model.safetensors.index.json');
  writeFileSync(index, JSON.stringify({metadata:{total_size:269030016}, weight_map:wm}));
  let cases=0;
  for (const [name,t] of tensors) {
    assert.equal(t.dtype,'BF16');
    const prefix=Array.from({length:16},(_,i)=>{
      const scratch=Buffer.alloc(4);
      scratch.writeUInt16LE(original.readUInt16LE(start+t.data_offsets[0]+2*i),2);
      return scratch.readFloatLE();
    });
    for (const path of [file,index]) {
      const r=JSON.parse(execFileSync(exe,['--inspect',path,name],{encoding:'utf8'}));
      assert.equal(r.tensorCount,272); assert.equal(r.representedLayers,30);
      assert.equal(r.elements,'134515008'); assert.equal(r.tensorBytes,'269030016');
      assert.deepEqual(r.roles,{Embedding:1,Norm:61,Attention:120,Feedforward:90});
      const s=r.selection; assert.equal(s.name,name); assert.equal(s.file,path===file?basename(file):wm[name]);
      assert.equal(s.role,role(name)); assert.equal(s.dtype,t.dtype); assert.deepEqual(s.dimensions,t.shape.map(String));
      assert.deepEqual(s.prefix,prefix); assert.equal(s.rawBytes,false); cases++;
    }
  }
  console.log('PASS',cases,'native selections; 4352 original BF16 values verified per layout; no inference or behavior claim.');
} finally {
  rmSync(temp,{recursive:true,force:true}); // Only the private directory created by this process.
}
