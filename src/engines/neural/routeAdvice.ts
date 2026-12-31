import {readExpertMap, routingPlan, type ExpertMap} from '../experts/expertMap';
import {matchExpertsBySignature} from '../experts/expertMatching';
import {solveHopePruning} from '../experts/hopeSolver';
import type {AimerLayerReport} from '../experts/aimerScorer';
import type {CompiledExpertStrategyPlan} from '../experts/expertStrategy';
import type {RouterGeometryReport} from '../moe/routerGeometry';
import {mergePatchSets, findSemanticConflicts, detectOrderHazards, type PatchRecord} from '../patchAlgebra';
import type {StructureReport} from '../structureVerifier';

export function readProfile(input:unknown) {
  const report=readExpertMap(input);
  const plan=routingPlan(report);
  if(!plan) throw Error('Run identification again to include neural sensitivity.');
  return {...plan,report};
}
export type Profile=ReturnType<typeof readProfile>;

// Compare only the same examples and class ordering. This finds similar routing roles,
// never permission to transfer a tensor or a hidden-space coordinate map.
export function compareProfiles(left:Profile,right:Profile) {
  const a=left.report, b=right.report;
  if(a.sampleSha256!==b.sampleSha256 || a.scope!==b.scope || a.train!==b.train ||
    a.holdout!==b.holdout || a.groups.length!==b.groups.length ||
    a.groups.some((g,i)=>g.label!==b.groups[i].label||g.train!==b.groups[i].train||g.holdout!==b.groups[i].holdout))
    throw Error('Match input IDs, labels, scope and training split before comparing roles.');
  const active=(p:Profile)=>p.slots.filter(s=>s.influence>0&&s.traffic>0);
  const l=active(left),r=active(right);
  if(!l.length||!r.length) throw Error('No observed roles to compare.');
  const matches=matchExpertsBySignature(l.map(s=>Float32Array.from(s.signature)),
    r.map(s=>Float32Array.from(s.signature)),{maxExactSize:256});
  return matches.pairs.map(p=>({left:l[p.a].slot,right:r[p.b].slot,distance:p.distance}));
}

export function reviewGeometry(profile:Profile,g:RouterGeometryReport) {
  if(g.layerIndex!==profile.report.layer||g.expertCount!==profile.slots.length)
    throw Error('Router dimensions differ from the routing report.');
  return {
    activeWithZeroNorm:g.deadExperts.filter(i=>profile.slots[i].traffic>0),
    sensitivePairs:g.redundantPairs.filter(p=>profile.protectedSlots.has(p.a)||profile.protectedSlots.has(p.b))
  };
}

export function reviewAimer(profile:Profile,report:AimerLayerReport) {
  if(report.layerIndex!==profile.report.layer || report.scores.length!==profile.report.width ||
    report.rankedPruneOrder.some(i=>!profile.slots[i])) throw Error('AIMER layer mismatch.');
  return report.rankedPruneOrder.filter(slot=>!profile.protectedSlots.has(slot));
}

export function protectedHope(profile:Profile, matrix:ArrayLike<number>, count:number) {
  const n=profile.slots.length;
  const free=profile.slots.map(s=>s.slot).filter(i=>!profile.protectedSlots.has(i));
  if(matrix.length!==n*n||!free.length||free.length<count)
    throw Error('Check the interaction matrix and reduce the requested prune count.');
  // Solve the restricted quadratic problem, preserving all pair interactions.
  const m=free.length;
  const sub=Float64Array.from({length:m*m},(_,k)=>matrix[free[Math.floor(k/m)]*n+free[k%m]]);
  const result=solveHopePruning(sub,m,count);
  return {...result,prunedIndices:result.prunedIndices.map(i=>free[i])};
}

/** An advisory preflight. Neural evidence can raise a review flag, never clear a conflict. */
export function reviewStrategy(profile:Profile, plan:Pick<CompiledExpertStrategyPlan,"activeModelFileName"|"overwrittenConflicts"|"operations">, structure:StructureReport,
                               base:PatchRecord[], incoming:PatchRecord[]) {
  const {report,protectedSlots}=profile;
  const merge=mergePatchSets(base,incoming);
  const conflicts=findSemanticConflicts(merge.merged);
  const hazards=detectOrderHazards([...base,...incoming]);
  const blocked=!plan.activeModelFileName||!structure.ok||structure.checks.some(c=>c.severity==='error'&&!c.passed)||
    structure.expertsPerLayer!==report.width||report.layer>=structure.layerCount||
    !!(merge.conflicts.length||conflicts.length||hazards.length||plan.overwrittenConflicts);
  const review=plan.operations.filter(op=>op.targetLayerIndex!==report.layer||
    !profile.slots[op.targetExpertIndex]||protectedSlots.has(op.targetExpertIndex));
  return {blocked,review,conflicts,byteConflicts:merge.conflicts,hazards};
}

export function assertLayer(report:ExpertMap,layer:number,width:number,top:number) {
  if(report.width!==width||report.layer!==layer||report.top!==top)
    throw Error('Select the matching layer, expert count and router top-k.');
}
