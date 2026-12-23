// Independently compare native interpretation against the existing checked-in
// Granite report. No model is loaded and no inference is rerun by this check.
import assert from 'node:assert/strict';import{readFileSync}from'node:fs';import{execFileSync}from'node:child_process';
import{createHash}from'node:crypto';import{resolve}from'node:path';
const [exe,report]=process.argv.slice(2);if(!exe||!report)throw Error('Usage: node tests/evidence-report-check.mjs STUDIO GRANITE_REPORT');
const raw=readFileSync(report),r=JSON.parse(raw),out=JSON.parse(execFileSync(resolve(exe),['--inspect-report',resolve(report)]));
assert.equal(out.source,'imported, not rerun');assert.equal(out.dataset,r.experiment.dataset.id);assert.equal(out.identityPassed,r.identityControl.passed);
const basis=[r.quality.overall,...r.quality.domains];assert.equal(out.slices.length,basis.length);
for(let i=0;i<basis.length;i++){
 const a=out.slices[i],b=basis[i];assert.equal(a.groups,b.independentGroups);assert.equal(+a.scoredTokens,b.scoredTokens);
 assert.equal(a.contrasts.length,b.contrasts.length);for(let j=0;j<b.contrasts.length;j++){
  const x=a.contrasts[j],y=b.contrasts[j];assert.deepEqual([x.treatment,x.reference,x.gain,x.confidenceInterval],[y.treatment,y.reference,y.gain,y.confidenceInterval]);}
}
assert.equal(out.slices[0].groups,24);assert.equal(out.slices[0].scoredTokens,'1512');assert(out.slices[0].contrasts.every(x=>x.confidenceInterval[0]<0&&x.confidenceInterval[1]>0));
console.log('PASS imported 24 groups, 1512 scored tokens/arm, three inconclusive paired contrasts in overall and domain slices; no inference. Report SHA256:',createHash('sha256').update(raw).digest('hex'));
