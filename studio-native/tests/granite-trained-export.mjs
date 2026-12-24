// Optional independent acceptance oracle. No network, no remote model execution.
// Supply the exact locally materialized public weights. Outputs are not published.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {createReadStream,openSync,closeSync,readSync,statSync,writeFileSync,readFileSync,mkdtempSync,mkdirSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
const [ex,weights,keep]=process.argv.slice(2);
if(!ex||!weights)throw Error('Usage: node tests/granite-trained-export.mjs NATIVE_EXE PINNED_MODEL [NEW_PRIVATE_OUTPUT_DIRECTORY]');
const exe=resolve(ex),model=resolve(weights),sha=b=>createHash('sha256').update(b).digest('hex');
const pinned='ac02591061f1344027a7e7b11dbb4143f75f166c47dc09b742f5de3ab1dde1d1';
const hash=createHash('sha256');assert.equal(statSync(model).size,2669283096);
for await(const chunk of createReadStream(model))hash.update(chunk);assert.equal(hash.digest('hex'),pinned);
const work=keep?resolve(keep):mkdtempSync(join(tmpdir(),'weightlab-trained-moex-'));if(keep)mkdirSync(work);
const fd=openSync(model,'r');
function get(start,size){let b=Buffer.alloc(size),n=0;while(n<size){let got=readSync(fd,b,n,size-n,start+n);assert(got>0);n+=got;}return b;}
try{
  const hdrLen=Number(get(0,8).readBigUInt64LE()),start=8+hdrLen;
  const header=JSON.parse(get(8,hdrLen));assert.equal(hdrLen,26384);
  const results=[];
  for(const [layer,slot] of [[0,0],[23,31]]){
    const prefix='model.layers.'+layer+'.block_sparse_moe.';
    const input=header[prefix+'input_linear.weight'],output=header[prefix+'output_linear.weight'];
    assert.deepEqual(input.shape,[32,1024,1024]);assert.deepEqual(output.shape,[32,1024,512]);
    assert.equal(input.dtype,'BF16');assert.equal(output.dtype,'BF16');
    const width=1024*512*2;
    // Independent model header offsets, not a byte range from the producer receipt.
    const rawIn=get(start+input.data_offsets[0]+slot*2*width,2*width);
    const rawDown=get(start+output.data_offsets[0]+slot*width,width);
    if(!layer&&!slot){
      assert.equal(sha(rawIn),'ff37ace6d42cdc1fbf74bf5b8bf0ce4de9af5f445f791b9a0cff9fa9495f26e0');
      assert.equal(sha(rawDown),'ad684c865fc499b1f6bfec60cf98c119ca04849c3ed9fe89e546eb41f820ee38');
    }
    const expected={'gate.weight':rawIn.subarray(0,width),'up.weight':rawIn.subarray(width),'down.weight':rawDown};
    const binding=JSON.parse(execFileSync(exe,['--granite-binding',model,String(layer)]));
    assert.equal(binding.sha256,pinned);assert.equal(binding.layer,layer);assert.equal(binding.expertIds.length,32);
    const bfile=join(work,'layer-'+layer+'.binding.json'),out=join(work,'layer-'+layer+'-expert-'+slot+'.moex');
    writeFileSync(bfile,JSON.stringify(binding),{flag:'wx'});
    const receipt=JSON.parse(execFileSync(exe,['--export-expert',model,bfile,String(slot),out]));
    const blob=readFileSync(out);assert.equal(sha(blob),receipt.sha256);assert.equal(blob.subarray(0,8).toString('hex'),'4d4f455802000000');
    const size=blob.readUInt32LE(8),manifest=blob.subarray(64,64+size);assert.equal(sha(manifest),blob.subarray(12,44).toString('hex'));
    const m=JSON.parse(manifest);assert.equal(m.source.sha256,pinned);assert.equal(m.slot,slot);assert.equal(m.chunks.length,3);
    assert.equal(new Set(m.chunks.map(c=>c.role)).size,3);
    for(const c of m.chunks){assert(c.role in expected);const payload=blob.subarray(64+size+c.offset,64+size+c.offset+c.length);
      assert.equal(c.dtype,'BF16');assert.deepEqual(c.shape,c.role==='down.weight'?[1024,512]:[512,1024]);
      assert.equal(sha(payload),c.sha256);assert(payload.equals(expected[c.role]));}
    results.push({layer,slot,verifiedPayloadBytes:3*width,archiveBytes:blob.length,archiveSHA256:receipt.sha256,
      roles:Object.fromEntries(m.chunks.map(c=>[c.role,c.sha256]))});
  }
  const r={source:'ibm-granite/granite-3.1-1b-a400m-instruct',revision:'0da7a48b0276d500ce5922fd2b33944091fc6c09',sourceSHA256:pinned,wholeFileBytes:2669283096,results,
    scope:'Extracted trained BF16 weights and checked every output payload byte; no inference, quality, transplantation, or rewriting source.'};
  if(keep)writeFileSync(join(work,'receipt.json'),JSON.stringify(r,null,2)+'\n',{flag:'wx'});console.log(JSON.stringify(r,null,2));
}finally{closeSync(fd);if(!keep)rmSync(work,{recursive:true,force:true});}
