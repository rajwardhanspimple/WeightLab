// Optional local integrity controls on authenticated V6 and original source; no weights distributed.
import fs from 'node:fs';import os from 'node:os';import path from 'node:path';import crypto from 'node:crypto';import assert from 'node:assert/strict';import {spawnSync} from 'node:child_process';
const [app,v6,v5,v4,index,config,header,adapter,e1,inputs,oldApp]=process.argv.slice(2);assert(oldApp,'Usage: app v6 v5 v4 index config header adapter e1 inputs old-app');
const sha=b=>crypto.createHash('sha256').update(b).digest('hex'),hash=p=>sha(fs.readFileSync(p));const original=[v6,v5,v4,index,config,header,adapter,e1,inputs],pins=original.map(hash),tmp=fs.mkdtempSync(path.join(os.tmpdir(),'wl-mixture-guards-')),controls=[];
const refuse=(label,args,bin=app)=>{const r=spawnSync(bin,args,{encoding:'utf8',maxBuffer:4e6,timeout:180000});assert.equal(r.status,1,label+': '+r.stderr);assert.equal(r.stdout,'',label+' wrote stdout');controls.push({label,refused:true,error:r.stderr.trim()});};
try{
 for(const [a,b] of [['-1','1'],['8','1'],['nan','1'],['inf','0'],['0','9'],['oops','0']])refuse('coefficients '+a+' '+b,['--probe-kimi-mixture',v6,a,b,inputs]);
 refuse('legacy v5 probe refuses v6',['--probe-kimi-wrapper',v6]);refuse('legacy v4 probe refuses v6',['--probe-kimi-capsule',v6]);refuse('older executable refuses v6',['--inspect',v6],oldApp);
 refuse('legacy interchange refuses v6',['--bridge-expert',v6,path.join(tmp,'bridge.safetensors')]);assert(!fs.existsSync(path.join(tmp,'bridge.safetensors')));
 const existing=path.join(tmp,'existing.moex');fs.writeFileSync(existing,'sentinel');refuse('existing destination refused before overwrite',['--export-kimi-mixture',v5,v4,index,config,header,adapter,e1,existing]);assert.equal(fs.readFileSync(existing,'utf8'),'sentinel');fs.unlinkSync(existing);
 const source=fs.readFileSync(v6),n=source.readUInt32LE(8),meta=JSON.parse(source.subarray(64,64+n)),payload=source.subarray(64+n); 
 const canonical=o=>Array.isArray(o)?o.map(canonical):o!==null&&typeof o==='object'?Object.fromEntries(Object.keys(o).sort().map(k=>[k,canonical(o[k])])):o;
 const forge=(label,o,body=payload)=>{const b=Buffer.from(JSON.stringify(canonical(o)));const p=Buffer.from(source.subarray(0,64));p.writeUInt32LE(b.length,8);crypto.createHash('sha256').update(b).digest().copy(p,12);let f=path.join(tmp,'counterfeit.moex');fs.writeFileSync(f,Buffer.concat([p,b,body]));refuse(label,['--inspect-kimi-mixture',f]);fs.unlinkSync(f);};
 let m=structuredClone(meta);m.canStage=true;forge('forged stage flag and rehashed manifest',m);
 m=structuredClone(meta);m.source.slot1RangeSHA256='0'.repeat(64);forge('forged original E1 pin',m);
 m=structuredClone(meta);m.operator.normDenominator=1024;forge('forged postmix denominator',m);
 m=structuredClone(meta);m.source.v5ParentFileSHA256='1'.repeat(64);forge('forged embedded v5 file identity',m);
 const damaged=Buffer.from(payload);damaged[meta.chunks[9].offset]^=1;forge('mutated E1 source payload',meta,damaged);
 const wrong=path.join(tmp,'changed-e1.bin'),e=fs.readFileSync(e1);e[0]^=1;fs.writeFileSync(wrong,e);
 refuse('same-size changed original E1 replay',['--verify-kimi-mixture',v6,v5,v4,index,config,header,adapter,wrong]);fs.unlinkSync(wrong);
 assert.deepEqual(original.map(hash),pins);assert.deepEqual(fs.readdirSync(tmp),[]);console.log(JSON.stringify({schema:'weightlab.kimi-mixture-refusals/1',controls,pinsUnchanged:true,training:false},null,2));
}finally{fs.rmSync(tmp,{recursive:true,force:true});}
