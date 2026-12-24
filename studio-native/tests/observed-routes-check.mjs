// Independent arithmetic check over archived measurements; no model loaded.
import assert from 'node:assert/strict';
import {readFileSync,mkdtempSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {resolve,join} from 'node:path';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
const [binary,file]=process.argv.slice(2);if(!binary||!file)throw Error('node tests/observed-routes-check.mjs STUDIO ARCHIVED_GRANITE_REPORT');
const raw=readFileSync(file),report=JSON.parse(raw),exe=resolve(binary),route=(path,mode='--inspect-routing')=>spawnSync(exe,[mode,resolve(path)],{encoding:'utf8'}),good=route(file);
assert.equal(good.status,0,good.stderr);const out=JSON.parse(good.stdout),source=report.internalDiagnostics,tmp=mkdtempSync(join(tmpdir(),'weightlab-route-controls-'));
const same=(a,b)=>assert.deepEqual(a,b),hash=b=>createHash('sha256').update(b).digest('hex');
same(out.reportFileSHA256,hash(raw));same(out.reportedInputSHA256,report.experiment.inputSha256);same([out.layer,out.targetSlot,out.topK,out.expertCount],[source.layer,source.targetSlot,source.topK,source.expertCount]);same(out.slices.length,1+source.domains.length);
let comparisons=0,matchedHistograms=0,missing=0;
for(const [i,s] of out.slices.entries()){
 const original=i?source.domains.find(x=>x.domain===s.scope):source.overall,q=i?report.quality.domains.find(x=>x.domain===s.scope):report.quality.overall;
 same([s.routePositions,s.groups,s.scoredTokensPerArm],[original.routePositions,original.independentGroups,q.scoredTokens]);same(Object.keys(s.arms).sort(),Object.keys(original.arms).sort());
 for(const [name,a] of Object.entries(s.arms)){const o=original.arms[name];same([a.assignments,a.occupiedExperts,a.targetCount,a.unfilledSlots,a.unfilledPositions],[o.assignments,o.occupiedExperts,o.targetPositions,o.unfilledSlots,o.unfilledPositions]);same(a.perExpertAvailable,Array.isArray(o.assignmentsByExpert));comparisons++;
   if(!a.perExpertAvailable){assert(!('counts' in a));missing++;continue;}same(a.counts,o.assignmentsByExpert);same(a.counts.reduce((v,x)=>v+x,0),a.assignments);same(a.counts.filter(x=>x>0).length,a.occupiedExperts);same(a.counts[out.targetSlot]/s.routePositions,o.targetTokenOccupancy);same(a.counts[out.targetSlot]/a.assignments,o.targetAssignmentShare);matchedHistograms+=a.counts.length;
 }
}
const runControl=(name,change,ok)=>{let r=structuredClone(report);change(r);const p=join(tmp,name+'.json');writeFileSync(p,JSON.stringify(r));const result=route(p);ok?assert.equal(result.status,0,result.stderr):assert.notEqual(result.status,0,'accepted '+name);assert.equal(route(p,'--inspect-report').status,0,'valid quality should remain separately readable');return ok?JSON.parse(result.stdout):result.stderr.trim();};
const bad={
 'traded-slots-with-changed-target':r=>{let v=r.internalDiagnostics.overall.arms.candidate.assignmentsByExpert;[v[0],v[1]]=[v[1],v[0]];},
 'fabricated-full-domain-histogram':r=>{let a=r.internalDiagnostics.domains[0].arms.candidate; a.assignmentsByExpert=Array(32).fill(0);},
 'domain-token-vs-assignment-denominator':r=>r.internalDiagnostics.domains[0].arms.baseline.targetTokenOccupancy=r.internalDiagnostics.domains[0].arms.baseline.targetAssignmentShare,
 'wrong-domain-count':r=>r.internalDiagnostics.domains[0].routePositions+=1,
 'inconsistent-passed-route-identity':r=>{let a=r.internalDiagnostics.overall.arms.identity.assignmentsByExpert;[a[1],a[2]]=[a[2],a[1]];},
 'oversized-route-count':r=>r.internalDiagnostics.overall.arms.baseline.assignmentsByExpert[0]=2**53,
 'missing-overall-histogram':r=>delete r.internalDiagnostics.overall.arms.baseline.assignmentsByExpert,
 'target-layer-mismatch':r=>r.internalDiagnostics.layer+=1,
 'wrong-diagnostics-type':r=>r.internalDiagnostics=[],
 'domain-support-cannot-cover-overall':r=>r.internalDiagnostics.domains[0].arms.candidate.occupiedExperts=31,
 'impossible-domain-occupied':r=>{let a=r.internalDiagnostics.domains[0].arms.candidate;a.occupiedExperts=1;}
};for(const [key,change] of Object.entries(bad))runControl(key,change,false);
const failed=runControl('failed-identity',r=>{r.identityControl.passed=false;r.identityControl.mismatchingGroups=1;},true);for(const s of failed.slices)same(Object.keys(s.arms),['baseline']);
const a=out.slices[0].arms.baseline,last=a.counts.length-1;console.log(JSON.stringify({scope:'Imported archived aggregate observations, no fresh inference',reportFileSHA256:hash(raw),dataset:out.dataset,layer:out.layer,topK:out.topK,experts:out.expertCount,groups:out.slices[0].groups,routePositions:out.slices[0].routePositions,assignmentsPerCondition:a.assignments,scoredTokensPerCondition:out.slices[0].scoredTokensPerArm,verifiedArmSummaries:comparisons,verifiedPerExpertCounters:matchedHistograms,absentDomainHistograms:missing,refusedContradictions:Object.keys(bad).length,failedControl:'baseline only',lastExpert:{slot:last,count:a.counts[last],fractionOfPositions:a.counts[last]/out.slices[0].routePositions,fractionOfAssignments:a.counts[last]/a.assignments}},null,2));
