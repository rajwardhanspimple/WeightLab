/** Verify every current tracked file and the exact pinned Git provenance of explicitly retired paths. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root=fileURLToPath(new URL('../',import.meta.url));
const map=JSON.parse(readFileSync(resolve(root,'docs/FILE-INTEGRATION-MAP.json'),'utf8'));
assert.equal(map.schema,'weightlab.full-source-integration/2');
const digest=b=>createHash('sha1').update('blob '+b.length+'\0').update(b).digest('hex');
const git=(args,encoding)=>execFileSync('git',args,{cwd:root,encoding,maxBuffer:32*1024*1024});
function pinnedBlob(row){
  assert.match(row.sha,/^[0-9a-f]{40}$/);
  assert(Number.isSafeInteger(row.size)&&row.size>=0&&row.size<=32*1024*1024,'Unexpected historical blob size '+row.path);
  let b;
  try{
    assert.equal(git(['cat-file','-s',row.sha],'utf8').trim(),String(row.size),'Historical object length');
    b=execFileSync('git',['cat-file','blob',row.sha],{cwd:root,maxBuffer:Math.max(4096,row.size+1024),stdio:['ignore','pipe','pipe']});
  }catch{
    throw new Error('Unable to verify pinned historical object: '+row.path);
  }
  assert.equal(b.length,row.size,'Historical blob size '+row.path);
  assert.equal(digest(b),row.sha,'Historical blob digest '+row.path);
  return b;
}
const before='f9c2708392b0bb87b2ddbc4180305db6a2528b2a';
const promoted='dddc925c654ed84e6fb35e275010a23710029e8a';
assert.ok(existsSync(resolve(root,'.git')),'Full Git history is required to verify retired source paths; a source archive alone cannot establish the historical proof.');
assert.equal(git(['rev-parse','--is-shallow-repository'],'utf8').trim(),'false','Full Git history required');
for(const ref of [before,promoted,map.states.originalWeightSmith,map.states.nativeAcceptedHead])git(['merge-base','--is-ancestor',ref,'HEAD'],'utf8');
assert.equal(map.states.mainBefore,before);
assert.equal(git(['rev-parse',before+'^{tree}'],'utf8').trim(),'d2a98a3533a0f1740434498d50942cb433885a68');
assert.equal(git(['rev-parse',promoted+'^{tree}'],'utf8').trim(),'d24cd63925ad1ea2c51ef23224b3d77a4daab996');
assert.equal(git(['rev-parse',before+':imports'],'utf8').trim(),'dfe78c021388660dd6b632fdec61bae136f6682e');
assert.equal(git(['rev-parse',before+':imports/W8SMITH2-'],'utf8').trim(),'73d966559cc7adab56b966a9ed680553a4f3f228');

const raw=git(['ls-files','--stage','-z'],'utf8');
const modes=new Map(raw.split('\0').filter(Boolean).map(line=>{const [meta,path]=line.split('\t');return [path,meta.split(' ')[0]]}));
const checked=new Map(), historicalChecked=new Map();
const validPath=path=>typeof path==='string'&&path.length>0&&!path.startsWith('/')&&!path.split('/').includes('..');
const identity=row=>({path:row.path,sha:row.sha,mode:row.mode,size:row.size});
const currentOf=r=>r.current??identity(r);
const controlsRef='33530f185f80a80d6980f55b48e0b59c0b004e12';
const controlsDir='studio-native/tests/fixtures/checkpoint-format';
git(['merge-base','--is-ancestor',controlsRef,'HEAD'],'utf8');
assert.equal(git(['rev-parse',controlsRef+':'+controlsDir],'utf8').trim(),'19fcc53b6e73b2e234b84e0046deddbdde7ca8bb');
const controls=map.newIntegrationFiles.filter(r=>r.path.startsWith(controlsDir+'/'));
assert.equal(controls.length,21);
const retired=new Map();
assert.equal(map.retiredCurrentPaths.length,259);
for(const row of map.retiredCurrentPaths){
  assert.ok(validPath(row.path),row.path);
  assert.ok(!retired.has(row.path),'Duplicate retired path '+row.path);
  assert.ok(row.verifiedAt===before||row.verifiedAt===promoted||row.verifiedAt===controlsRef,'Unknown historical parent '+row.path);
  assert.ok(!modes.has(row.path)&&!existsSync(resolve(root,row.path)),'Retired path still present '+row.path);
  retired.set(row.path,row);
}
const assets=[
  'public/assets/aistudio/49059_40ff0529.jpg',
  'public/assets/aistudio/weightlab_master_plan_6569df18.md'
];
const uploaded=map.baseline.filter(r=>r.path.startsWith('imports/W8SMITH2-/'));
const notebook=map.baseline.find(r=>r.path==='notebooks/WeightLab-Basalt.ipynb');
const retiredResearch=map.baseline.filter(r=>r.path.startsWith('archives/')||r.path.startsWith('docs/research/')||r.path.startsWith('scripts/research/basalt/'));
assert.equal(retiredResearch.length,18);
assert.equal(uploaded.length,217);assert.ok(notebook);
const expectedRetired=new Set([...uploaded.map(x=>x.path),notebook.path,...assets,...controls.map(x=>x.path),...retiredResearch.map(x=>x.path)]);
assert.deepEqual([...retired.keys()].sort(),[...expectedRetired].sort(),'Retirement scope must be exactly the individually reviewed files');
const ledger=rows=>rows.sort((a,b)=>a.path<b.path?-1:a.path>b.path?1:0).map(r=>[r.path,r.sha,r.mode,r.size].join('\t')).join('\n')+'\n';
const retiredTSV=ledger([...retired.values()].filter(r=>!r.path.startsWith(controlsDir+'/')&&!retiredResearch.some(x=>x.path===r.path)));
const researchTSV=ledger([...retiredResearch]);
assert.equal(createHash('sha256').update(researchTSV).digest('hex'),'d8ce3b6a02e659595716ae9ccfa8e5ba19470d596a196e4f4afe13f2015357e3','Retired research identity ledger');
assert.equal(createHash('sha256').update(retiredTSV).digest('hex'),'5d082e756820efe7ccebbb59b00f22bb377e81c369b615c519c965e0a3af7e8a','Retired identity ledger');

function treeEntries(ref,paths){
  const entries=new Map();
  for(const line of git(['ls-tree','-r','-z',ref,'--',...paths],'utf8').split('\0').filter(Boolean)){
    const tab=line.indexOf('\t');assert.ok(tab>0,'Malformed history tree');
    const [mode,type,sha]=line.slice(0,tab).split(' '),path=line.slice(tab+1);
    assert.equal(type,'blob');assert.ok(!entries.has(path));
    entries.set(path,{mode,sha});
  }
  return entries;
}
const historicalTrees=new Map([
  [before,treeEntries(before,['imports/W8SMITH2-','notebooks/WeightLab-Basalt.ipynb',...retiredResearch.map(r=>r.path)])],
  [controlsRef,treeEntries(controlsRef,[controlsDir])],
  [promoted,treeEntries(promoted,assets)]
]);
assert.equal(historicalTrees.get(before).size,236);
assert.equal(historicalTrees.get(promoted).size,2);
for(const row of retired.values()){
  const expectedRef=row.path.startsWith(controlsDir+'/')?controlsRef:assets.includes(row.path)?promoted:before;
  assert.equal(row.verifiedAt,expectedRef,'Incorrect pinned ancestor for '+row.path);
  assert.deepEqual(historicalTrees.get(expectedRef).get(row.path),{mode:row.mode,sha:row.sha},'Historical tree mismatch '+row.path);
  const blob=pinnedBlob(row);
  assert.equal(blob.length,row.size,'Historical byte length '+row.path);
  assert.equal(digest(blob),row.sha,'Historical Git blob '+row.path);
}
function verify(row){
  assert.ok(validPath(row.path),row.path);
  if(retired.has(row.path)){
    assert.deepEqual(identity(row),identity(retired.get(row.path)),'Retired map identity mismatch '+row.path);
    if(historicalChecked.has(row.path))assert.deepEqual(historicalChecked.get(row.path),identity(row));
    historicalChecked.set(row.path,identity(row));
    return;
  }
  const f=resolve(root,row.path);assert.ok(f.startsWith(resolve(root)+sep)&&existsSync(f),'Missing '+row.path);
  const b=readFileSync(f);
  assert.equal(b.length,row.size,'Size '+row.path);
  assert.equal(digest(b),row.sha,'Git blob '+row.path);
  assert.equal(modes.get(row.path),row.mode,'Git mode '+row.path);
  if(checked.has(row.path))assert.deepEqual(checked.get(row.path),identity(row));
  checked.set(row.path,identity(row));
}

// Keep both historical path ledgers intact. Only native fragments and headers
// can move into subdirectories, with one destination per original filename.
const nativeLocations = new Map();
function verifyCurrent(row) {
  const cur = currentOf(row);
  verify(cur);
  if (row.path.startsWith('studio-native/src/')) {
    if (nativeLocations.has(row.path)) assert.equal(nativeLocations.get(row.path), cur.path);
    nativeLocations.set(row.path, cur.path);
  }
  if (row.path !== cur.path) {
    assert.match(row.path, /^studio-native\/src\/[\w-]+\.(?:inc|hpp)$/);
    assert.match(cur.path, /^studio-native\/src\/(?:[\w-]+\/)+[\w-]+\.(?:inc|hpp)$/);
    assert.equal(cur.path.split('/').at(-1), row.path.split('/').at(-1));
    assert.ok(!modes.has(row.path) && !existsSync(resolve(root, row.path)), 'Duplicate source ' + row.path);
  }
  if (row.decision === 'rebase-native-includes') {
    assert.ok(row.path.startsWith('studio-native/'));
    const stripDirs = bytes => bytes.toString('utf8').replace(
      /^(\s*#\s*include\s*")(?:[.\w-]+\/)+/gm, '$1',
    );
    assert.equal(stripDirs(readFileSync(resolve(root, cur.path))), stripDirs(pinnedBlob(row)), cur.path);
  }
  return cur;
}

assert.equal(map.baseline.length,594);
for(const r of map.baseline){
  const cur=verifyCurrent(r);
  if(retiredResearch.some(x=>x.path===r.path))assert.equal(r.sha,cur.sha,'Retired research original identity '+r.path);
  else if(r.decision==='preserve-exact')assert.equal(r.sha,cur.sha,'Historical blob changed '+r.path);
}
const old=map.baseline.filter(r=>r.path.startsWith('weightsmith/'));
assert.equal(old.length,66);
assert.ok([...old,...uploaded].every(r=>{const cur=currentOf(r);return r.sha===cur.sha&&r.mode===cur.mode&&r.size===cur.size;}));
assert.equal(map.nativeAccepted.length,367);
for(const r of map.nativeAccepted){const cur=verifyCurrent(r);if(r.decision==='exact-accepted-native')assert.equal(r.sha,cur.sha);}
assert.equal(map.olderOverlaps.length,66);
assert.equal(map.olderOverlaps.filter(x=>x.sameSourceBlob).length,14);
assert.equal(map.olderOverlaps.filter(x=>!x.sameSourceBlob).length,52);
assert.equal(map.uploadedMappings.length,217);
const runtime=map.uploadedMappings.filter(r=>r.source.path.startsWith('imports/W8SMITH2-/src/'));
assert.equal(runtime.length,99);
assert.ok(runtime.every(r=>r.activeTargets.length>0&&r.activeTargets.every(t=>!retired.has(t.path))),'All uploaded runtime source files must have current mapped targets');
const retiredAssetTargets=[];
for(const r of map.uploadedMappings){
  assert.ok(uploaded.some(x=>x.path===r.source.path&&x.sha===r.source.sha&&x.mode===r.source.mode&&x.size===r.source.size));
  for(const target of r.activeTargets){
    assert.ok(!retired.has(target.path),'Active target is retired '+target.path);
    verify(target);
  }
  for(const target of r.retiredTargets??[]){
    assert.ok(assets.includes(target.path),'Unexpected retired promoted target '+target.path);
    assert.equal(r.source.path,'imports/W8SMITH2-/'+target.path);
    assert.equal(r.source.sha,target.sha);assert.equal(r.source.mode,target.mode);assert.equal(r.source.size,target.size);
    verify(target);retiredAssetTargets.push(target.path);
  }
}
assert.deepEqual(retiredAssetTargets.sort(),[...assets].sort());
for(const r of map.newIntegrationFiles)verify(r);
const expected=new Set([...checked.keys(),'docs/FILE-INTEGRATION-MAP.json']);
for(const path of modes.keys())assert.ok(expected.has(path),'Unaccounted tracked file '+path);
for(const path of expected)assert.ok(modes.has(path),'Expected tracked file missing '+path);
for(const r of map.olderOverlaps){
  for(const path of r.activeTargets)assert.ok(checked.has(path),'Missing current overlap target '+path);
  for(const path of r.retiredTargets??[])assert.ok(assets.includes(path)&&historicalChecked.has(path),'Missing explicit historical overlap target '+path);
}
assert.equal(historicalChecked.size,259);
console.log(JSON.stringify({schema:'weightlab.full-source-integration-verification/2',baselineFiles:594,originalWeightSmith:66,uploadedSnapshot:217,acceptedNative:367,olderIdentical:14,olderCollisions:52,uploadedRuntimeActiveTargets:99,retiredHistoricalFiles:historicalChecked.size,retiredHistoricalBytes:[...retired.values()].reduce((n,r)=>n+r.size,0),uniqueMappedCurrentFiles:checked.size,fileModesChecked:true,ancestryChecked:true},null,2));
