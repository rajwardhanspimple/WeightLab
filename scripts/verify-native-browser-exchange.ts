/** Exact synthetic cross-entry witness. No model weights, downloads or training. */
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseSafetensors, serializeSafetensors } from '../src/core/formats/formatsCodec.js';
import { checkMoexInjectionCompatibility, extractExpertsToMoex, parseMoex } from '../src/core/formats/moexCodec.js';
import {
  extractMoEArchitecture,
  readExpertProjectionBytes,
  transplantCrossArchExpert,
} from '../src/engines/moe/moeEngine.js';
import type { SerializableTensor } from '../src/core/formats/ggufCodec.js';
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
  const v2=join(fixtures,'small-e0.moex');const v2Bytes=new Uint8Array(readFileSync(v2));const parsedV2=await parseMoex(v2Bytes,v2);assert.equal(parsedV2.majorVersion,2);assert.equal(parsedV2.readOnly,true);assert.equal(parsedV2.canStage,false);const v2Compat=checkMoexInjectionCompatibility(parsedV2,parsedV2.manifest.experts[0]!,arch,0);assert.equal(v2Compat.bitExactPossible,false);assert.equal(v2Compat.mode,'read_only_native');const v8Bytes=new Uint8Array(v2Bytes);v8Bytes[4]=8;await assert.rejects(()=>parseMoex(v8Bytes,'unsupported-v8.moex'),/Unsupported \.moex specification version 8/);

  // Browser-produced router calibration receipt -> native stageCalibratedRouterRow exact contract & wrong-checkpoint rejection.
  const smallRaw=readFileSync(fixture);
  const smallSha=sha(smallRaw);
  const smallBinding=join(fixtures,'small.binding.json');
  const targetLayer=arch.layers[0];
  assert.ok(targetLayer,'synthetic split fixture must have layer 0');
  const targetFfn=targetLayer.expertGateShape[0];
  const targetHidden=targetLayer.expertGateShape[1];
  const makeDonorTensor=(name:string,role:'ffn_gate'|'ffn_up'|'ffn_down',shape:number[],seed:number)=>{
    const count=shape.reduce((a,b)=>a*b,1);
    const vals=Array.from({length:count},(_,i)=>Math.sin((i+1)*0.31+seed)*0.2);
    const raw=bytes(vals);
    return {name,dtype:'F32',logicalShape:shape,physicalShape:shape,elementCount:count,relativeOffset:0,byteOffset:0,byteLength:raw.byteLength,role,group:'blk.0',isRawOnly:false,layerIndex:0,rawBytes:raw};
  };
  const donorTensors=[
    makeDonorTensor('blk.0.ffn_gate.weight','ffn_gate',[targetFfn,targetHidden],1),
    makeDonorTensor('blk.0.ffn_up.weight','ffn_up',[targetFfn,targetHidden],2),
    makeDonorTensor('blk.0.ffn_down.weight','ffn_down',[targetHidden,targetFfn],3),
  ];
  const donorModel={
    id:'synthetic-donor.safetensors',fileName:'synthetic-donor.safetensors',format:'safetensors' as const,formatVersion:'SafeTensors v1',
    byteSize:donorTensors.reduce((a,t)=>a+t.byteLength,0),arch:'llama',alignment:1,endianness:'le' as const,isReadOnly:false,
    warnings:[],layoutFlags:[],metadata:[],tensors:donorTensors,byteMapSegments:[],graph:{nodes:[],edges:[]},
    totalParams:donorTensors.reduce((a,t)=>a+t.elementCount,0),
  };
  const makeSamples=(tokens:number,dim:number,phase:number)=>{
    const rows:number[][]=[];
    for(let t=0;t<tokens;t++){
      const row:number[]=[];
      for(let j=0;j<dim;j++)row.push(Math.cos((t+1)*0.41+(j+1)*0.27+phase)*0.75+Math.sin((t*2+j)*0.19)*0.25);
      rows.push(row);
    }
    return rows;
  };
  const browserCal=await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex:0,
    donorSlotIndex:0,
    targetLayer,
    targetExpertIndex:2,
    alignmentMethod:'coupled_svd_procrustes',
    blendAlpha:0.75,
    routerCalibration:{
      targetActivations:{tensorName:'model.layers.0.mlp.gate.weight',samples:makeSamples(24,targetHidden,0.1)},
      activationProvenance:'cross-entry-synthetic-authentic/v1',
      ridgeLambda:1e-2,
      sourceSHA256:smallSha,
    },
  });
  assert.equal(browserCal.routerCalibration.schema,'weightlab.router-calibration-receipt/1');
  assert.equal(browserCal.routerCalibration.status,'calibrated');
  assert.equal(browserCal.routerCalibration.routerUpdated,true);
  assert.equal(browserCal.routerCalibration.sourceSHA256,smallSha);
  assert.ok(browserCal.nextProjectionBytes.router,'expected calibrated router row bytes from browser producer');
  const calRowFile=join(temp,'browser-calibrated-row.bin');
  const calReceiptFile=join(temp,'browser-calibration-receipt.json');
  const stagedRouterFile=join(temp,'native-calibrated-router.safetensors');
  writeFileSync(calRowFile,browserCal.nextProjectionBytes.router,{flag:'wx'});
  writeFileSync(calReceiptFile,JSON.stringify(browserCal.routerCalibration,null,2),{flag:'wx'});

  const stagePlan=native('--plan-calibrated-router',fixture,smallBinding,'2',calRowFile,calReceiptFile);
  assert.equal(stagePlan.schema,'weightlab.router-row-stage/1');
  assert.equal(stagePlan.sourceSHA256,smallSha);
  assert.equal(stagePlan.beforeRowSHA256,browserCal.routerCalibration.beforeRowSha256);
  assert.equal(stagePlan.afterRowSHA256,browserCal.routerCalibration.afterRowSha256);
  assert.equal(stagePlan.calibrationReceipt.sourceSHA256,smallSha);

  const stageApplied=native('--apply-calibrated-router',fixture,smallBinding,'2',calRowFile,calReceiptFile,stagePlan.reviewSHA256,stagedRouterFile);
  assert.equal(stageApplied.outputSHA256,sha(readFileSync(stagedRouterFile)));
  assert.equal(sha(readFileSync(fixture)),smallSha,'source fixture must stay byte-identical');
  const stagedModel=parseSafetensors(readFileSync(stagedRouterFile),stagedRouterFile);
  const stagedArch=extractMoEArchitecture(stagedModel);
  assert.ok(stagedArch?.layers[0]);
  const stagedRow2=await readExpertProjectionBytes(stagedArch.layers[0],'router',2);
  assert.ok(stagedRow2);
  assert.deepEqual(new Uint8Array(stagedRow2.rawBytes),new Uint8Array(browserCal.nextProjectionBytes.router),'native staged slot 2 router row must match browser calibrated bytes');
  for(let slot=0;slot<targetLayer.expertCount;slot++){
    if(slot===2)continue;
    const origRow=await readExpertProjectionBytes(targetLayer,'router',slot);
    const nextRow=await readExpertProjectionBytes(stagedArch.layers[0],'router',slot);
    assert.ok(origRow&&nextRow);
    assert.deepEqual(new Uint8Array(nextRow.rawBytes),new Uint8Array(origRow.rawBytes),`unselected router slot ${slot} must stay byte-identical`);
  }

  // Wrong-checkpoint (sourceSHA256 mismatch) rejection #1: exact small.safetensors receipt passed against repacked.safetensors.
  const repackedFixture=join(fixtures,'repacked.safetensors');
  const repackedBinding=join(fixtures,'repacked.binding.json');
  const wrongCheckpointRun=spawnSync(binary,['--plan-calibrated-router',repackedFixture,repackedBinding,'2',calRowFile,calReceiptFile],{encoding:'utf8',env:{...process.env,QT_QPA_PLATFORM:'offscreen'}});
  assert.notEqual(wrongCheckpointRun.status,0,'native staging must reject browser receipt bound to a different checkpoint');
  assert.match(wrongCheckpointRun.stderr,/sourceSHA256/i);

  // Wrong-checkpoint (sourceSHA256 mismatch) rejection #2: browser receipt bound to wrong SHA-256 against small.safetensors.
  const wrongShaCal=await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex:0,
    donorSlotIndex:0,
    targetLayer,
    targetExpertIndex:2,
    alignmentMethod:'coupled_svd_procrustes',
    blendAlpha:0.75,
    routerCalibration:{
      targetActivations:{tensorName:'model.layers.0.mlp.gate.weight',samples:makeSamples(24,targetHidden,0.1)},
      activationProvenance:'cross-entry-synthetic-authentic/v1',
      ridgeLambda:1e-2,
      sourceSHA256:'0'.repeat(64),
    },
  });
  const wrongShaReceiptFile=join(temp,'browser-wrong-sha-receipt.json');
  writeFileSync(wrongShaReceiptFile,JSON.stringify(wrongShaCal.routerCalibration,null,2),{flag:'wx'});
  const wrongShaRun=spawnSync(binary,['--plan-calibrated-router',fixture,smallBinding,'2',calRowFile,wrongShaReceiptFile],{encoding:'utf8',env:{...process.env,QT_QPA_PLATFORM:'offscreen'}});
  assert.notEqual(wrongShaRun.status,0,'native staging must reject receipt with mismatched sourceSHA256');
  assert.match(wrongShaRun.stderr,/sourceSHA256/i);

  // Unbound receipt (sourceSHA256: null) rejection: browser receipt without sourceSHA256 must fail closed natively.
  const unboundCal=await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex:0,
    donorSlotIndex:0,
    targetLayer,
    targetExpertIndex:2,
    alignmentMethod:'coupled_svd_procrustes',
    blendAlpha:0.75,
    routerCalibration:{
      targetActivations:{tensorName:'model.layers.0.mlp.gate.weight',samples:makeSamples(24,targetHidden,0.1)},
      activationProvenance:'cross-entry-synthetic-authentic/v1',
      ridgeLambda:1e-2,
    },
  });
  assert.equal(unboundCal.routerCalibration.sourceSHA256,null);
  const unboundReceiptFile=join(temp,'browser-unbound-receipt.json');
  writeFileSync(unboundReceiptFile,JSON.stringify(unboundCal.routerCalibration,null,2),{flag:'wx'});
  const unboundRun=spawnSync(binary,['--plan-calibrated-router',fixture,smallBinding,'2',calRowFile,unboundReceiptFile],{encoding:'utf8',env:{...process.env,QT_QPA_PLATFORM:'offscreen'}});
  assert.notEqual(unboundRun.status,0,'native staging must reject receipt with null sourceSHA256');
  assert.match(unboundRun.stderr,/sourceSHA256/i);

  console.log(JSON.stringify({schema:'weightlab.cross-entry-exchange/1',browserToNative:{descriptors:2,exactF32Values:9,changedCoordinates:1,originalUnchanged:true},nativeToBrowser:{descriptors:2,exactPayloadBytes:36,originalShardsUnchanged:true},differentMoexContractsRefused:true,browserReceiptToNativeRouterStage:{acceptedBoundReceipt:true,wrongCheckpointRefused:true,wrongSourceShaRefused:true,unboundReceiptRefused:true},training:false},null,2));
}finally{rmSync(temp,{recursive:true,force:true});}
