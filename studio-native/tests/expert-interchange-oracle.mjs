// Standalone byte oracle. No external modules or application-format helper.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
const [, , app, archive, outdir]=process.argv;if(!outdir)throw Error("Usage: node .../expert-interchange-oracle.mjs APP INPUT.moex NEW_DIRECTORY");
fs.mkdirSync(outdir);const read=p=>fs.readFileSync(p),hash=b=>crypto.createHash('sha256').update(b).digest('hex'),run=(src,dst)=>JSON.parse(execFileSync(app,['--bridge-expert',src,dst],{encoding:'utf8'}));
const original=read(archive);assert.equal(original.subarray(0,8).toString('hex'),'4d4f455802000000');
const n=original.readUInt32LE(8),prefix=original.subarray(0,64+n),manifestBytes=prefix.subarray(64),manifest=JSON.parse(manifestBytes),raw=original.subarray(prefix.length);
assert.equal(hash(manifestBytes),original.subarray(12,44).toString('hex'));
const unpackPath=path.join(outdir,'original-expert.safetensors');const r=run(archive,unpackPath),safe=read(unpackPath),h=Number(safe.readBigUInt64LE(0)),header=JSON.parse(safe.subarray(8,8+h)),payload=safe.subarray(8+h);
assert.equal(header.__metadata__['weightlab.moex_v2_sha256'],hash(original));assert.deepEqual(Buffer.from(header.__metadata__['weightlab.moex_v2_prefix_b64'],'base64'),prefix);
assert.equal(r.dependencies.length,manifest.chunks.length);assert.equal(r.outputSHA256,hash(safe));assert.equal(Object.keys(header).length,manifest.chunks.length+1);
const swapped={__metadata__:{...header.__metadata__,independent_repack:'physical role order reversed'}};let off=0;const parts=[];
for(const c of [...manifest.chunks].reverse()){
  const d=header[c.role];assert.deepEqual(d.shape,c.shape);assert.equal(d.dtype,c.dtype);
  const bytes=payload.subarray(...d.data_offsets),old=raw.subarray(c.offset,c.offset+c.length);
  assert.equal(hash(bytes),c.sha256);assert.deepEqual(bytes,old);
  swapped[c.role]={...d,data_offsets:[off,off+bytes.length]};off+=bytes.length;parts.push(bytes);
}
function save(name,head,parts){const json=Buffer.from(JSON.stringify(head)),hdr=Buffer.concat([json,Buffer.alloc((8-json.length%8)%8,32)]),sz=Buffer.alloc(8);sz.writeBigUInt64LE(BigInt(hdr.length));const p=path.join(outdir,name);fs.writeFileSync(p,Buffer.concat([sz,hdr,...parts]),{flag:'wx'});return p;}
const reordered=save('independent-repack.safetensors',swapped,parts),restored=path.join(outdir,'restored.moex'),back=run(reordered,restored);assert.equal(back.outputSHA256,hash(original));assert.deepEqual(read(restored),original);
const changed=parts.map(b=>Buffer.from(b));changed[0][0]^=1;const b=save('changed-data.safetensors',swapped,changed),refused=path.join(outdir,'must-not-exist.moex');let status=0;try{execFileSync(app,['--bridge-expert',b,refused],{stdio:'pipe'});}catch(e){status=e.status;}assert.equal(status,1);assert.equal(fs.existsSync(refused),false);
console.log(JSON.stringify({archiveSHA256:hash(original),standaloneSHA256:hash(safe),restoredSHA256:hash(read(restored)),dependencies:manifest.chunks.length,verifiedPayloadBytes:off,changedRoleRejected:true,physicalReorderSupported:true,precision:manifest.source.precision,layer:manifest.source.layer,slot:manifest.slot}));
