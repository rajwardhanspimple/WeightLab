/** Exact synthetic cross-entry witness. No model weights, downloads or training. */
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseSafetensors, serializeSafetensors } from '../src/core/formatsCodec.js';
import { checkMoexInjectionCompatibility, extractExpertsToMoex, parseMoex } from '../src/core/moexCodec.js';
import { extractMoEArchitecture } from '../src/core/moeEngine.js';
import type { SerializableTensor } from '../src/core/ggufCodec.js';
const [binaryArg,fixturesArg]=process.argv.slice(2);
if(!binaryArg || !fixturesArg)throw Error('Usage: bun run verify:exchange NATIVE_CONSOLE_EXECUTABLE SYNTHETIC_FIXTURE_DIRECTORY');
const binary=resolve(binaryArg),fixtures=resolve(fixturesArg);
assert.ok(existsSync(binary));
const temp=mkdtempSync(join(tmpdir(),'weightlab-cross-entry-'));
const sha=(x:Uint8Array)=>createHash('sha256').update(x).digest('hex');
const native=(...args:string[])=>JSON.parse(execFileSync(binary,args,{encoding:'utf8',env:{...process.env,QT_QPA_PLATFORM:'offscreen'}}));
const bytes=(a:number[])=>{const b=new Uint8Array(a.length*4),v=new DataView(b.buffer);a.forEach((x,i)=>v.setFloat32(i*4,x,true));return b;};
const names=['model.layers.5.mlp.gate_proj.weight','model.layers.5.input_layernorm.weight'];
const orig:SerializableTensor[]=[{name:names[0],dtype:'F32',logicalShape:[2,3],rawBytes:bytes([1,-2,3.125,4,5,-6])},{name:names[1],dtype:'F32',logicalShape:[3],rawBytes:bytes([.5,.75,1.5])}];
const meta=[{key:'purpose',valueType:'STRING',value:'synthetic cross-runtime exact exchange'}];
const origFile=join(temp,'original.safetensors'), editedFile=join(temp,'edited.safetensors');
const originalBytes=serializeSafetensors(meta,orig);
writeFileSync(origFile,originalBytes,{flag:'wx'});
const originalSha=sha(originalBytes);
const browserParsed=parseSafetensors(readFileSync(origFile),origFile);
assert.equal(browserParsed.tensors.length,2);
const edited=browserParsed.tensors.map(t=>({name:t.name,dtype:t.dtype,logicalShape:t.logicalShape,rawBytes:new Uint8Array(t.rawBytes!)}));
new DataView(edited[0].rawBytes.buffer).setFloat32(4,-3.25,true);
writeFileSync(editedFile,serializeSafetensors(browserParsed.metadata,edited),{flag:'wx'});
try{
  const o=native('--inspect',origFile,names[0]);const n=native('--inspect',editedFile,names[0]);
  assert.equal(o.tensorCount,2);assert.deepEqual(o.selection.prefix,[1,-2,3.125,4,5,-6]);
  assert.deepEqual(n.selection.prefix,[1,-3.25,3.125,4,5,-6]);assert.equal(n.selection.dtype,'F32');assert.deepEqual(n.selection.dimensions,['2','3']);
  const keep=native('--inspect',editedFile,names[1]);assert.deepEqual(keep.selection.prefix,[.5,.75,1.5]);
  assert.deepEqual(new Uint8Array(parseSafetensors(readFileSync(editedFile),editedFile).tensors[1].rawBytes!),orig[1].rawBytes);
  assert.equal(sha(readFileSync(origFile)),originalSha);
  // Reverse direction: browser-produced two local shards -> native new-file materialization -> browser exact parser.
  const filenames=['one.safetensors','two.safetensors'];orig.forEach((t,i)=>writeFileSync(join(temp,filenames[i]),serializeSafetensors(meta,[t]),{flag:'wx'}));
  const sourceDigests=filenames.map(n=>sha(readFileSync(join(temp,n))));
  const index=join(temp,'model.safetensors.index.json'), combined=join(temp,'native-combined.safetensors');
  writeFileSync(index,JSON.stringify({metadata:{total_size:36},weight_map:Object.fromEntries(names.map((k,i)=>[k,filenames[i]]))}),{flag:'wx'});
  const receipt=native('--materialize-set',index,combined);
  assert.equal(receipt.schema,'weightlab.materialized-set/1');
  const output=parseSafetensors(readFileSync(combined),combined);
  assert.equal(output.tensors.length,2);
  for(const t of orig){const t2=output.tensors.find(x=>x.name===t.name);assert.ok(t2);assert.deepEqual(t2.logicalShape,t.logicalShape);assert.deepEqual(new Uint8Array(t2.rawBytes!),t.rawBytes);}
  assert.deepEqual(filenames.map(n=>sha(readFileSync(join(temp,n)))),sourceDigests);
  // Both actual MOEX versions must fail closed across unsupported version boundaries.
  const fixture=join(fixtures,'small.safetensors');
  const model=parseSafetensors(readFileSync(fixture),fixture);
  const arch=extractMoEArchitecture(model);assert.ok(arch,'synthetic split fixture must expose expert architecture');
  const v1=await extractExpertsToMoex({model,moeArch:arch,options:{layerIndex:0,expertIndices:[0],includeRouterRow:true}});
  const v1file=join(temp,'browser-v1.moex');writeFileSync(v1file,v1.bytes,{flag:'wx'});
  assert.ok((await parseMoex(v1.bytes)).verification.bitExactVerified);
  const nativeV1=spawnSync(binary,['--inspect',v1file],{encoding:'utf8',env:{...process.env,QT_QPA_PLATFORM:'offscreen'}});
  assert.notEqual(nativeV1.status,0);assert.ok(nativeV1.stderr?.trim());
  const v2=join(fixtures,'small-e0.moex');const v2Bytes=new Uint8Array(readFileSync(v2));const parsedV2=await parseMoex(v2Bytes,v2);assert.equal(parsedV2.majorVersion,2);assert.equal(parsedV2.readOnly,true);assert.equal(parsedV2.canStage,false);const v2Compat=checkMoexInjectionCompatibility(parsedV2,parsedV2.manifest.experts[0]!,arch,0);assert.equal(v2Compat.bitExactPossible,false);assert.equal(v2Compat.mode,'incompatible');const v8Bytes=new Uint8Array(v2Bytes);v8Bytes[4]=8;await assert.rejects(()=>parseMoex(v8Bytes,'unsupported-v8.moex'),/Unsupported \.moex specification version 8/);
  console.log(JSON.stringify({schema:'weightlab.cross-entry-exchange/1',browserToNative:{descriptors:2,exactF32Values:9,changedCoordinates:1,originalUnchanged:true},nativeToBrowser:{descriptors:2,exactPayloadBytes:36,originalShardsUnchanged:true},differentMoexContractsRefused:true,training:false},null,2));
}finally{rmSync(temp,{recursive:true,force:true});}
