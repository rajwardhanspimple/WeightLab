/** Verify the exact reviewed per-file integration map. No external services needed. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
const root=fileURLToPath(new URL('../',import.meta.url));
const map=JSON.parse(readFileSync(resolve(root,'docs/FILE-INTEGRATION-MAP.json'),'utf8'));
assert.equal(map.schema,'weightlab.full-source-integration/1');
const digest=b=>createHash('sha1').update('blob '+b.length+'\0').update(b).digest('hex');
let modes=null;
if(existsSync(resolve(root,'.git'))){
  const raw=execFileSync('git',['ls-files','--stage','-z'],{cwd:root,encoding:'utf8'});
  modes=new Map(raw.split('\0').filter(Boolean).map(row=>{const [meta,p]=row.split('\t');return [p,meta.split(' ')[0]]}));
}
const checked=new Map();
function verify(row){
  assert.ok(row.path&&!row.path.startsWith('/')&&!row.path.split('/').includes('..'),row.path);
  const f=resolve(root,row.path);assert.ok(f.startsWith(resolve(root)+sep)&&existsSync(f),'Missing '+row.path);
  const b=readFileSync(f);
  assert.equal(b.length,row.size,'Size '+row.path);
  assert.equal(digest(b),row.sha,'Git blob '+row.path);
  if(modes)assert.equal(modes.get(row.path),row.mode,'Git mode '+row.path);
  if(checked.has(row.path))assert.deepEqual(checked.get(row.path),row);
  checked.set(row.path,row);
}
assert.equal(map.baseline.length,594);
const currentOf=r=>r.current??{path:r.path,sha:r.sha,mode:r.mode,size:r.size};
for(const r of map.baseline){const cur=currentOf(r);verify(cur);assert.equal(r.path,cur.path);if(r.decision==='preserve-exact')assert.equal(r.sha,cur.sha,'Historical blob changed '+r.path);}
const old=map.baseline.filter(r=>r.path.startsWith('weightsmith/'));
const uploaded=map.baseline.filter(r=>r.path.startsWith('imports/W8SMITH2-/'));
assert.equal(old.length,66);assert.equal(uploaded.length,217);
assert.ok([...old,...uploaded].every(r=>{const cur=currentOf(r);return r.sha===cur.sha&&r.mode===cur.mode&&r.size===cur.size;}));
assert.equal(map.nativeAccepted.length,367);
for(const r of map.nativeAccepted){const cur=currentOf(r);verify(cur);assert.equal(r.path,cur.path);if(r.decision==='exact-accepted-native')assert.equal(r.sha,cur.sha);}
assert.equal(map.olderOverlaps.length,66);
assert.equal(map.olderOverlaps.filter(x=>x.sameSourceBlob).length,14);
assert.equal(map.olderOverlaps.filter(x=>!x.sameSourceBlob).length,52);
for(const r of map.uploadedMappings){assert.ok(uploaded.some(x=>x.path===r.source.path&&x.sha===r.source.sha));for(const target of r.activeTargets)verify(target);}
assert.equal(map.uploadedMappings.length,217);
for(const r of map.newIntegrationFiles)verify(r);
if(modes){
  const expected=new Set([...checked.keys(),'docs/FILE-INTEGRATION-MAP.json']);
  for(const path of modes.keys())assert.ok(expected.has(path),'Unaccounted tracked file '+path);
  for(const path of expected)assert.ok(modes.has(path),'Expected tracked file missing '+path);
  for(const ref of [map.states.mainBefore,map.states.originalWeightSmith,map.states.nativeAcceptedHead])execFileSync('git',['merge-base','--is-ancestor',ref,'HEAD'],{cwd:root});
}
console.log(JSON.stringify({schema:'weightlab.full-source-integration-verification/1',baselineFiles:594,originalWeightSmith:66,uploadedSnapshot:217,acceptedNative:367,olderIdentical:14,olderCollisions:52,uniqueMappedCurrentFiles:checked.size,fileModesChecked:!!modes,ancestryChecked:!!modes},null,2));
