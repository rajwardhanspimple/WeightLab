import assert from 'node:assert/strict';
import test from 'node:test';
import {readFileSync} from 'node:fs';
import {activationWeights, alignedTransport, quantizationAudit} from '../../../src/engines/neural/calibration';
import {readProfile, compareProfiles, protectedHope, assertLayer} from '../../../src/engines/neural/routeAdvice';
import {hopeObjective} from '../../../src/engines/experts/hopeSolver';
import {readEvidence} from '../../../src/engines/factuality';
import report from '../../fixtures/qwen4-sensitivity.json' with {type:'json'};
import fixture from '../../fixtures/qwen4-routes.json' with {type:'json'};
import facts from '../../../src/data/qwen-factuality.json' with {type:'json'};

const cases=fixture.rows.map(row=>({id:String(row[0]),label:String(row[1]),routes:[row[2] as number[]]}));
const profile=readProfile(report);
const weights=activationWeights(profile,cases);
const bytes=readFileSync(new URL('../../fixtures/qwen4-prefix.f32',import.meta.url));
const samples=new Float32Array(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength));
const inputs=samples.slice(0,-64), block=samples.slice(-64);

test('neural profiles bind matching, routing, activation weights and label order to the measured rows',()=>{
  assert.equal(weights.length,fixture.split);
  assert.ok(weights.every(x=>x>=1&&x<=2));
  assert.ok(compareProfiles(profile,profile).every(p=>p.distance<1e-5));
  assert.throws(()=>activationWeights(profile,cases.slice().reverse()));
  const changed=structuredClone(cases);
  changed[0].routes=cases[1].routes;
  assert.throws(()=>activationWeights(profile,changed));
  assert.throws(()=>assertLayer(report,1,256,8));
  assert.throws(()=>readProfile({...report,sensitivity:{...report.sensitivity,traffic:[]}}));
  assert.throws(()=>readProfile({...report,sensitivity:{...report.sensitivity,neuralCorrect:[33,31]}}));
  assert.throws(()=>compareProfiles(profile,readProfile({...report,sampleSha256:report.ratesSha256})));
});

test('activation weighting preserves identity transport and audits both NVFP4 bases on unseen inputs',()=>{
  const x=inputs.slice(0,64*64);
  const result=alignedTransport(x,x,weights,64,64);
  assert.ok(result.plain.residual<.001&&result.focused.residual<.001);
  const before=inputs.slice(), bytes=block.slice();
  const audit=quantizationAudit(block,inputs,weights);
  assert.equal(audit.holdout,64);
  assert.ok(Object.values(audit).every(n=>Number.isFinite(n)&&n>0));
  assert.deepEqual(inputs,before);
  assert.deepEqual(block,bytes);
  assert.throws(()=>quantizationAudit(block,x,weights));
  assert.throws(()=>alignedTransport(inputs,x,weights,64,64));
});

test('restricted HOPE objective uses original indices and cannot prune a protected slot',()=>{
  const n=profile.report.width, F=new Float64Array(n*n);
  // Empirical co-selection Gram for a solver invariant, not production HOPE telemetry.
  for(const row of cases.slice(0,64)) for(const i of row.routes[0]) for(const j of row.routes[0]) F[n*i+j]++;
  const result=protectedHope(profile,F,4);
  assert.ok(profile.protectedSlots.size>0);
  assert.equal(result.prunedIndices.length,4);
  assert.ok(result.prunedIndices.every(i=>!profile.protectedSlots.has(i)));
  assert.equal(hopeObjective(F,n,result.prunedIndices),result.objective);
  assert.throws(()=>protectedHope(profile,F,n));
});

test('malformed factuality risk evidence cannot be displayed',()=>{
  assert.throws(()=>readEvidence({...facts,errorRisk:{selectedHits:999} as never}));
});

test('neural strategy review cannot clear structural errors or byte conflicts',async()=>{
  const {reviewStrategy}=await import('../../../src/engines/neural/routeAdvice');
  const plan={activeModelFileName:fixture.model,operations:[],overwrittenConflicts:0};
  const structure={ok:true,checks:[],expertsPerLayer:256,layerCount:1};
  const {makePatchRecord}=await import('../../../src/engines/patchAlgebra');
  const view=new Uint8Array(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const record=(index:number)=>makePatchRecord('patch'+index,'router',0,view.slice(index,index+64),view.slice(0,64));
  assert.ok(reviewStrategy(profile,plan,{...structure,ok:false},[],[]).blocked);
  assert.ok(reviewStrategy(profile,plan,structure,[record(64)],[record(128)]).blocked);
});
