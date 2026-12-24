// Local real-data replay, not part of the application. All arguments are read-only.
// node tests/verify-article-cohort.mjs MANIFEST GROUPED.json STANDALONE_DIR [ACTUAL_GUI_COPY.json]
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
const [manifestFile,groupedFile,dir,gui]=process.argv.slice(2);
if(!manifestFile||!groupedFile||!dir)throw Error('Expected MANIFEST GROUPED.json STANDALONE_DIR [ACTUAL_GUI_COPY.json]');
const read=p=>JSON.parse(fs.readFileSync(p,'utf8')),sha=p=>createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const input=read(manifestFile),v=read(groupedFile), rows=[], mean=x=>x.reduce((a,b)=>a+b,0)/x.length;
const close=(x,y)=>assert.ok(Number.isFinite(x)&&Number.isFinite(y)&&Math.abs(x-y)<1e-12,`${x} != ${y}`);
assert.equal(v.canonicalInputSHA256,'ec9c8af8d068fa0a67164aae590fa04722354061bfc06aafd7cafb0070d12a95');
assert.equal(v.actualInputFileSHA256,sha(manifestFile));assert.equal(v.articleCount,24); assert.equal(v.targetCount,72);
assert.equal(v.articles.length,24);assert.equal(input.groups.length,24);assert.equal(v.noExposureChecksExact,true);assert.equal(v.identityAllExact,true);assert.equal(v.canStage,false);
let nDirect=0,nCausal=0,nExposed=0,unexposedChecks=0;
for(let k=0;k<24;k++){
 const g=input.groups[k],a=v.articles[k],ord=k+25,t=read(path.join(dir,ord+'.json'));
 assert.equal(g.eligibleOrdinal,ord);assert.equal(a.eligibleOrdinal,ord);assert.equal(a.articleSHA256,g.articleSHA256);assert.deepEqual(t.tokenIds,g.tokenIds);assert.deepEqual(a.trial,t);
 assert.deepEqual(t.arms.map(x=>x.arm),['original','identity','even-crop','odd-crop']);
 assert.deepEqual(t.arms[0].scores,t.arms[1].scores);assert.deepEqual(t.arms[0].layerTrace,t.arms[1].layerTrace);
 const losses=t.arms.map(x=>x.scores.map(y=>y.nll));assert.ok(losses.every(x=>x.length===3&&x.every(Number.isFinite)));
 let seen=false,direct=0,causal=0;
 for(let i=0;i<3;i++){
  const used=t.receiverLayer0Mixtures[i].slots.includes(0);seen||=used;direct+=Number(used);causal+=Number(seen);
  if(!seen)for(const arm of t.arms.slice(2)){assert.deepEqual(arm.scores[i],t.arms[0].scores[i]);assert.equal(arm.positions[i].maxAbsVocabularyShift,0);unexposedChecks++;}
 }
 assert.equal(a.directTargetUses,direct);assert.equal(a.causallyExposedPositions,causal);
 nDirect+=direct;nCausal+=causal;nExposed+=Number(direct>0);
 rows.push(losses.map(mean));close(a.evenArticleMeanDeltaNLL,rows[k][2]-rows[k][0]);close(a.oddArticleMeanDeltaNLL,rows[k][3]-rows[k][0]);
}
assert.deepEqual([nDirect,nCausal,nExposed],[v.directlyExposedPositions,v.causallyExposedPositions,v.exposedArticles]);
const d=rows.map(r=>[r[2]-r[0],r[3]-r[0]]); for(let arm=0;arm<4;arm++)close(v.meanArticleNLL[arm],mean(rows.map(r=>r[arm])));
let state=20261223n;const u=n=>BigInt.asUintN(32,n), sample=()=>{do{state=u(state^state<<13n);state=u(state^state>>17n);state=u(state^state<<5n);}while(state>4294967280n);return Number(state%24n);};
const dist=[[],[]];for(let b=0;b<20000;b++){const freq=new Uint8Array(24);for(let i=0;i<24;i++)freq[sample()]++;for(let j=0;j<2;j++)dist[j].push(mean(d.map((r,i)=>r[j]*freq[i])));}
for(const [j,label] of ['even','odd'].entries()){const sorted=dist[j].sort((a,b)=>a-b);close(mean(d.map(r=>r[j])),v[label].meanDeltaNLL);for(const [i,q] of [.025,.975].entries()){let pos=q*19999,lo=Math.floor(pos);close(sorted[lo]+(pos-lo)*(sorted[lo+1]-sorted[lo]),v[label].pairedArticlePercentile95[i]);}}
if(gui)assert.deepEqual(read(gui),v);
console.log(JSON.stringify({schema:'weightlab-local-cohort-replay-v1',preregisteredInputSHA256:v.canonicalInputSHA256,articleSetSHA256:v.selectedArticleSetSHA256,fourArmStandaloneReceiptsCompared:24,targetsPerArm:72,knownTargetScoresCompared:288,unexposedMapPositionComparisons:unexposedChecks,meanNatsByArm:v.meanArticleNLL,even:v.even,odd:v.odd,articleBootstrapDraws:20000,exposedArticles:nExposed,directPositions:nDirect,causallyExposedPositions:nCausal,nativeGUIReceiptMatched:!!gui,interpretation:'Both preregistered paired article intervals span zero. No reliable benefit demonstrated on this short-opening cohort; no basis correspondence, skill transfer, checkpoint edit or wider model-quality conclusion.'},null,2));
