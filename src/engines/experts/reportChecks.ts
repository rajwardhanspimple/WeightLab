// Keep these invariants in sync with simulation.py and benchmark.py. A report
// can be checked for consistency here, but only the original runs establish provenance.
type Routing = {
  beforeHits:number; hits:number; dropped:number; newlyRouted:number; churn:number;
  meanTV:number; rate:number; beforeRate:number; retention:number|null; controlGain?:number;
};
type Output = {relativeDrift:number; rmsRatio:number; peakRatio:number};
type ReplayFields = {
  router:Routing; routerChanged:boolean; holdoutRows:number; replayScore:number|null;
  stabilized:Output|null; status:string; blocks:string[]; implantId:string|null;
};
type Replay = ReplayFields & {
  schema:'weightlab.simulation/1'; layer:number; slot:number; source:string; mode:string;
  teacherError?:{original:number; student:number; final:number|null};
  alternatives:Array<{slot:number}>; kind:string;
};
type Rates = {hallucinated:number; failed:number};
type Task = {
  count:number; before:number; after:number; beforeRates:Rates; afterRates:Rates;
  beforeScore:number; afterScore:number; gain:number; wins:number; losses:number;
};
type Benchmark = {
  schema:'weightlab.benchmark/1'; baselineScore:number; modelScore:number; alarms:string[];
  tasks:Record<string,Task>;
  reviewRisk?:{heldOut:number;train:number;errors:number;reviewCount:number;selectedHits:number;
    baselineHits:number;neuralWeight:number;baselineBrier:number;neuralBrier:number;selectedBrier:number}|null;
};
export type SimulationReport = Replay|Benchmark;
const natural=(n:number)=>Number.isSafeInteger(n)&&n>=0;
const positiveOrZero=(n:number)=>Number.isFinite(n)&&n>=0;
const unit=(n:number)=>positiveOrZero(n)&&n<=1;
const strings=(v:string[])=>Array.isArray(v)&&v.length<=64&&v.every(x=>typeof x==='string');
const near=(a:number,b:number)=>Number.isFinite(a)&&Math.abs(a-b)<1e-8;
const rounded=(a:number,b:number)=>Number.isFinite(a)&&a>=0&&a<=100&&Math.abs(a-b)<=.00500001;

function validReplay(r:ReplayFields):boolean {
  const {router:t,holdoutRows:n,stabilized:out,replayScore:score,routerChanged:changed} = r;
  if (!strings(r.blocks) || !natural(n) || !n || typeof changed!=='boolean' || !t ||
      ![t.hits,t.beforeHits,t.dropped,t.newlyRouted].every(k=>natural(k)&&k<=n) ||
      t.dropped>t.beforeHits || t.newlyRouted>n-t.beforeHits || t.hits!==t.beforeHits-t.dropped+t.newlyRouted ||
      !near(t.rate,t.hits/n) || !near(t.beforeRate,t.beforeHits/n) || !near(t.churn,(t.dropped+t.newlyRouted)/n) ||
      (t.beforeHits ? t.retention===null || !near(t.retention,1-t.dropped/t.beforeHits) : t.retention!==null) ||
      !unit(t.meanTV) || (!changed && (t.churn!==0 || t.meanTV!==0)) ||
      (out!==null && ![out?.rmsRatio,out?.relativeDrift,out?.peakRatio].every(positiveOrZero))) return false;

  if (r.blocks.length) {
    if (r.status!=='blocked' || r.implantId!==null) return false;
  } else if (r.status!=='experimental' || typeof r.implantId!=='string' || !r.implantId ||
      t.hits<8 || t.churn>.05 || t.meanTV>.02 || t.rate-t.beforeRate>.03 || (t.controlGain??0)>.01 ||
      (t.retention??1)<.8 || !out || out.rmsRatio<.7 || out.rmsRatio>1.35 ||
      out.relativeDrift>.65 || out.peakRatio>3) return false;

  if (!out || t.hits<8) return score===null;
  return score!==null && rounded(score,25*((1-t.churn)+(1-t.meanTV)+
    Math.max(0,1-Math.abs(out.rmsRatio-1))+Math.max(0,1-out.relativeDrift)));
}

function validBenchmark(r:Benchmark):boolean {
  if (!strings(r.alarms) || !r.tasks) return false;
  const keys = Object.keys(r.tasks).sort();
  if (!['general,scene','general,retry,solve'].includes(keys.join(','))) return false;
  let baseline=0, model=0;
  const alarms:string[]=[];
  for (const key of keys) {
    const t=r.tasks[key], n=t?.count;
    if (!natural(n) || n<100 || n>4096 || !natural(t.wins) || !natural(t.losses) ||
        !near(t.gain,(t.wins-t.losses)/n) || !near(t.gain,t.after-t.before) ||
        t.wins>Math.round(n*(1-t.before)) || t.losses>Math.round(n*t.before)) return false;
    for (const side of ['before','after'] as const) {
      const pass=t[side], rates=side==='before'?t.beforeRates:t.afterRates;
      if (!rates) return false;
      const {failed,hallucinated}=rates;
      if (![pass,failed,hallucinated].every(v=>unit(v)&&near(v*n,Math.round(v*n))) ||
          pass+Math.max(failed,hallucinated)>1+1e-8) return false;
      // A runtime failure and hallucination may overlap. Infer the count
      // with neither flag from the reported score and check its possible range.
      const score=side==='before'?t.beforeScore:t.afterScore;
      const clean=(score-60*pass-15*(1-failed))/25;
      if (!near(clean*n,Math.round(clean*n)) || clean+1e-8<Math.max(pass,1-failed-hallucinated) ||
          clean>1-Math.max(failed,hallucinated)+1e-8) return false;
    }
    if (t.afterRates.hallucinated>t.beforeRates.hallucinated) alarms.push(key+' / hallucinated');
    if (t.afterRates.failed) alarms.push(key+' / failed');
    if (t.gain<-.01) alarms.push(key+' / accuracy regression');
    baseline+=t.beforeScore;
    model+=t.afterScore;
  }
  const review=r.reviewRisk;
  if(review!=null){
    const n=keys.reduce((s,k)=>s+r.tasks[k].count,0);
    if(review.heldOut!==n||!natural(review.train)||review.train<88||review.train>8192||
      review.reviewCount!==Math.floor(n/4)||!natural(review.errors)||review.errors>n||
      ![review.neuralWeight,review.selectedBrier,review.neuralBrier,review.baselineBrier].every(unit)||
      ![review.baselineHits,review.selectedHits].every(h=>natural(h)&&h<=Math.min(review.reviewCount,review.errors)
        &&review.reviewCount-h<=n-review.errors)) return false;
  }
  return rounded(r.baselineScore,baseline/keys.length) && rounded(r.modelScore,model/keys.length) &&
    alarms.length===r.alarms.length && alarms.every(a=>r.alarms.includes(a));
}

export function readSimulationReport(r:SimulationReport): SimulationReport {
  const fail = new Error('Choose a consistent simulation.json or benchmark report produced by WeightLab.');
  if (r?.schema==='weightlab.simulation/1') {
    if (!validReplay(r) || typeof r.source!=='string' || typeof r.mode!=='string' ||
        !natural(r.layer) || !natural(r.slot) || (r.teacherError &&
          ![r.teacherError.original,r.teacherError.student,r.teacherError.final??0].every(positiveOrZero)) ||
        !Array.isArray(r.alternatives) || !r.alternatives.every(v=>natural(v?.slot))) throw fail;
  } else if (r?.schema!=='weightlab.benchmark/1' || !validBenchmark(r)) throw fail;
  return r;
}

export type Slot = {inner?:number,hidden?:number,profile:string,repo?:string,layer:number,slot:number};
export type Metric = {cosine:number,relativeL2:number,outputRms:number,p95RowRmse:number};
type MeasuredOutput = {error:number;drift?:number;routedError?:number};
type ChannelComparison = {channels:number;width:number;hits:number;previous:MeasuredOutput;candidate:MeasuredOutput};
export type ExpertReport = {
  channelComparison?:ChannelComparison;
  projections?:{gate:{packingError:number,initialization?:string},down:{packingError:number,anchor?:{seedError:number,gradientError:number,keptSeed:boolean}}};
  schema:string,source:Slot,target:Slot,trainRows:number,holdoutRows:number,steps:number,
  comparison:Record<string,Metric>,blocks:string[],router?:Routing,
  replayScore?:number|null,stabilized?:Output|null,implantId?:string|null,
  status:string,routerChanged:boolean,kind:string,
  blends?:{blend:number,channels?:number,allTrainingError?:number,previousTrainingError?:number,relativeDrift:number,refinement?:{changedRows:number},donorShare?:number,trainingError?:number,selected?:boolean,blocks?:string[]}[]
};
export function readExpertReport(r:ExpertReport):ExpertReport {
  const validSlot=(s:Slot)=>s && typeof s.profile==='string' && (!s.repo||typeof s.repo==='string')
    && natural(s.layer) && natural(s.slot);
  if (r?.schema!=='weightlab.expert-zero/1' || !validSlot(r.source) || !validSlot(r.target)
    || ![r.trainRows,r.holdoutRows,r.steps].every(n=>natural(n)&&n>0)
    || !Array.isArray(r.blocks) || !r.blocks.every(b=>typeof b==='string')
    || r.status!==(r.blocks.length?'blocked':'experimental') || typeof r.routerChanged!=='boolean'
    || (r.router!==undefined ? !validReplay(r as ExpertReport & ReplayFields) : r.routerChanged || r.target.profile==='qwen4')
    || (r.blends!==undefined && (!Array.isArray(r.blends)||r.blends.length>16||!r.blends.every(b=>
      unit(b?.blend)&&positiveOrZero(b.relativeDrift)&&
      (b.channels===undefined||(natural(b.channels)&&b.channels>0&&r.target.inner!==undefined&&
        (r.target.profile==='qwen4' ? [1,2,3,4] : [1,2]).some(n=>Math.floor(n*r.target.inner!/8)===b.channels)&&
        near(b.blend,b.channels/r.target.inner)&&positiveOrZero(b.allTrainingError!)&&
        positiveOrZero(b.previousTrainingError!)&&(!b.selected||b.allTrainingError!<b.previousTrainingError!)))&&
      (b.selected===undefined||typeof b.selected==='boolean')&&
      (!b.selected||b.blocks?.length===0)&&
      (b.trainingError===undefined||positiveOrZero(b.trainingError))&&
      (b.donorShare===undefined||unit(b.donorShare))&&
      (b.blocks===undefined||Array.isArray(b.blocks)&&b.blocks.every(x=>typeof x==='string')))))
    || !['donor','original','refit','beforeRefinement','expertZero','stabilized'].every(key=>{
      const v=r.comparison?.[key];
      if((key==='refit'||key==='beforeRefinement')&&v===undefined) return true;
      if(key==='stabilized' && !v && r.blocks.length) return true;
      return v && Number.isFinite(v.cosine) && Math.abs(v.cosine)<=1 &&
        [v.relativeL2,v.outputRms,v.p95RowRmse].every(n=>Number.isFinite(n)&&n>=0);
    })) throw Error('Select a complete Expert Zero comparison.json report.');
  const anchor=r.projections?.down?.anchor;
  if(anchor!==undefined||r.projections?.gate?.initialization==='direct') {
    if(!anchor||r.projections?.gate?.initialization!=='direct'||![r.source,r.target].every(s=>['qwen4','split-swiglu','stacked-swiglu','gguf-swiglu'].includes(s.profile)&&
         natural(s.inner!)&&s.inner!>0&&natural(s.hidden!)&&s.hidden!>0)||
       r.source.hidden!>r.target.hidden!||r.source.inner!>r.target.inner!||
       r.kind==='paired'||!positiveOrZero(anchor.seedError)||!positiveOrZero(anchor.gradientError)||
       anchor.keptSeed!==(anchor.seedError<=anchor.gradientError))
      throw Error('Inconsistent Expert Zero starting weights.');
  }
  const candidates = r.blends?.filter(b=>b.selected!==undefined) ?? [];
  const chosen = candidates.filter(b=>b.selected);
  const c=r.channelComparison;
  if(c!==undefined || chosen[0]?.channels!==undefined) {
    if(!c||!natural(c.width)||c.width!==r.target.inner||!natural(c.channels)||
      c.channels!==chosen[0]?.channels||!natural(c.hits)||c.hits!==(r.router?.hits??r.holdoutRows)||
      ![c.previous,c.candidate].every(p=>p&&positiveOrZero(p.error)&&(!c.hits||positiveOrZero(p.drift!))&&
        (p.routedError===undefined||positiveOrZero(p.routedError)))||
      !near(c.candidate.error,r.comparison.stabilized?.relativeL2)||
      (c.hits&&(!r.stabilized||!near(c.candidate.drift!,r.stabilized.relativeDrift)))||
      (!r.blocks.length&&c.candidate.error>=c.previous.error))
      throw Error('The selected channel mix conflicts with its held-out comparison.');
  }
  if (chosen.length>1 || (!r.blocks.length && ((candidates.length && !chosen.length) ||
      ['expertZero','stabilized'].some(k=>r.comparison[k].relativeL2>=r.comparison.original.relativeL2)))) {
    throw Error('The Expert Zero decision conflicts with its reported measurements.');
  }
  return r;
}

type LegacyTrial = typeof import('../../data/full-model.json');
type Placement = {meanTV:number,p95TV:number,energyShare:number,topChanges:number};
type Outcome = Pick<LegacyTrial,'editId'|'restored'|'fixed'|'broken'|'before'|'after'|'blocks'|
  'changed'|'generations'|'generationStats'>;
export type FullTrial = Omit<LegacyTrial,"selected"> & Partial<Placement> & {placement?:string,fixedControl?:Outcome & Placement};
export function readFullTrial(r:FullTrial):FullTrial {
  const fail = new Error('Choose a consistent full-model trial report.');
  const digest=(s:string)=>typeof s==='string'&&/^[a-f0-9]{64}$/.test(s);
  if(r?.schema!=='weightlab.full-model-trial/1'||r.modelScore!==null||
     ![r.modelSha256,r.datasetSha256,r.donorId].every(digest)||
     !['qwen2','llama','mistral'].includes(r.modelType)||!natural(r.layer)||!natural(r.layers)||r.layer>=r.layers||
     r.width!==512||!natural(r.calibration)||r.calibration<32||r.calibration>1024) throw fail;
  const count=r.calibration;
  function checkOutcome(r:Outcome) {
    if(!digest(r.editId)||r.restored!==true||!strings(r.blocks)||!natural(r.fixed)||!natural(r.broken)||r.generations!==12||
       !natural(r.changed)||r.changed>r.generations||!Array.isArray(r.generationStats)||r.generationStats.length!==2||
       !r.generationStats.every(g=>g&&digest(g.digest)&&natural(g.empty)&&natural(g.loops)&&g.empty+g.loops<=12)) throw fail;
    const {before:a,after:b}=r;
    for(const m of [a,b]) {
      if(!m||m.count!==count||!natural(m.correct)||m.correct>m.count||
         !natural(m.confidentErrors)||m.confidentErrors>m.count-m.correct||!unit(m.brier)) throw fail;
    }
    const [old,next]=r.generationStats;
    const flags=[
      b.correct<a.correct&&'fewer correct answers',
      b.confidentErrors>a.confidentErrors&&'more confident errors',
      b.brier>a.brier&&'higher probability error',
      (next.empty>0||next.loops>old.loops)&&'empty or more repetitive continuations'
    ].filter(Boolean);
    if(r.fixed>a.count-a.correct||r.broken>a.correct||a.correct+r.fixed-r.broken!==b.correct||
       (r.changed===0)!==(old.digest===next.digest)||JSON.stringify(flags)!==JSON.stringify(r.blocks)) throw fail;
  }
  checkOutcome(r);
  if(['placement','fixedControl','meanTV','p95TV','energyShare','topChanges'].some(k=>k in r)) {
    const c=r.fixedControl;
    if(r.placement!=='low-energy'||!c) throw fail;
    checkOutcome(c);
    const [first]=c.generationStats, [original]=r.generationStats;
    if(![r,c].every(v=>unit(v.meanTV!)&&unit(v.p95TV!)&&unit(v.energyShare!)&&
         natural(v.topChanges!)&&v.topChanges!<=count)||r.energyShare!>c.energyShare+1e-9||
       first.digest!==original.digest||first.empty!==original.empty||first.loops!==original.loops||
       (Object.keys(r.before) as (keyof typeof r.before)[]).some(k=>c.before[k]!==r.before[k])) throw fail;
  }
  return r;
}
