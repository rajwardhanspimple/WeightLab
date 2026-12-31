type Association = {
  slot:number; support:number; trainGap:number; rate:number; control:number;
  readoutDrop:number; adjustedP:number; supported:boolean;
};
export type ExpertMap = {
  schema:string; model:string; revision:string; scope:string; width:number; top:number; layer:number;
  train:number; holdout:number; balancedAccuracy:number; baselineAccuracy:number; nullAccuracy:number;
  sensitivity?:{
    schema:string; masked:number; neuralCorrect:number[]; trafficCorrect:number[];
    traffic:number[]; signatures:number[][];
  };
  sampleSha256:string; ratesSha256:string;
  groups:{label:string;train:number;holdout:number;correct:number;baselineCorrect:number;nullCorrect:number;slots:Association[]}[];
};

function check(ok:unknown): asserts ok {
  if (!ok) throw Error('Choose a consistent WeightLab expert map or a labelled simulation report.');
}
const count=(v:number,max:number,min=0)=>Number.isSafeInteger(v)&&v>=min&&v<=max;
const unit=(v:number)=>Number.isFinite(v)&&v>=0&&v<=1;
const text=(v:string,max:number)=>typeof v==='string'&&v.trim()&&v.length<=max;

export function readExpertMap(input:unknown):ExpertMap {
  const value=input as {schema?:string;expertMap?:unknown};
  const r=(value?.schema==='weightlab.expert-map/1'?value:value?.expertMap) as ExpertMap;
  check(r?.schema==='weightlab.expert-map/1' && text(r.model,160) && text(r.revision,160) &&
    ['single-token','question','forward'].includes(r.scope) && count(r.width,1024,2) &&
    count(r.layer,65535) && count(r.top,r.width-1,1) && count(r.train,8192,64) && count(r.holdout,8192-r.train,64) &&
    [r.sampleSha256,r.ratesSha256].every(h=>typeof h==='string'&&/^[a-f0-9]{64}$/.test(h)) &&
    Array.isArray(r.groups) && count(r.groups.length,16,2));
  const n=r.groups.length;
  const labels=new Set<string>();
  for (const g of r.groups) {
    check(text(g?.label,80) && !labels.has(g.label) && count(g.train,r.train,32) && count(g.holdout,r.holdout,32) &&
      Array.isArray(g.slots) && g.slots.length<=3);
    labels.add(g.label);
    const seen=new Set<number>();
    for (const s of g.slots) {
      check(count(s?.slot,r.width-1) && !seen.has(s.slot) && count(s.support,g.holdout) &&
        [s.trainGap,s.rate,s.control,s.adjustedP].every(unit) && s.trainGap>0 && s.adjustedP>0 &&
        s.rate*g.holdout<=s.support+1e-7 && (s.support===0)===(s.rate===0) &&
        Number.isFinite(s.readoutDrop) && Math.abs(s.readoutDrop)<=1);
      seen.add(s.slot);
      check(s.supported===(r.balancedAccuracy>Math.max(1/n,r.nullAccuracy) &&
        s.support>=8 && s.rate>s.control && s.adjustedP<=.05 && s.readoutDrop>0));
    }
  }
  for (const field of ['train','holdout'] as const) check(r.groups.reduce((a,g)=>a+g[field],0)===r[field]);
  for (const [key,score] of [['correct',r.balancedAccuracy],['baselineCorrect',r.baselineAccuracy],['nullCorrect',r.nullAccuracy]] as const) {
    check(unit(score)&&r.groups.every(g=>count(g[key],g.holdout))&&
      Math.abs(score-r.groups.reduce((a,g)=>a+g[key]/g.holdout,0)/n)<1e-8);
  }
  const p=r.sensitivity;
  if(p!==undefined) {
    check(p?.schema==='weightlab.route-sensitivity/1' && p.masked===Math.floor(r.width/2) &&
      Array.isArray(p.traffic) && p.traffic.length===r.width && p.traffic.every(unit) &&
      Math.abs(p.traffic.reduce((s,t)=>s+t,0)-r.top)<=1e-5 &&
      Array.isArray(p.signatures) && p.signatures.length===n && p.signatures.every(row=>
        Array.isArray(row) && row.length===r.width && row.every(x=>Number.isFinite(x)&&Math.abs(x)<1e6)) &&
      [p.neuralCorrect,p.trafficCorrect].every(row=>Array.isArray(row)&&row.length===n&&
        row.every((x,i)=>count(x,r.groups[i].holdout))));
  }
  return r;
}

/** Class margins are averaged within each group, giving rare labels equal influence. */
export function routingPlan(report:ExpertMap) {
  const p=report.sensitivity;
  if(!p) return null;
  const slots=p.traffic.map((traffic,slot)=>{
    const signature=p.signatures.map(row=>row[slot]);
    const influence=signature.reduce((s,v)=>s+Math.abs(v),0)/signature.length;
    return {slot,traffic,influence,signature};
  });
  const accuracy=(hits:number[])=>hits.reduce((a,h,i)=>a+h/report.groups[i].holdout,0)/hits.length;
  const neural=accuracy(p.neuralCorrect), traffic=accuracy(p.trafficCorrect);
  const supported=report.balancedAccuracy>Math.max(report.nullAccuracy,1/report.groups.length)
    && neural>traffic;
  const priority=slots.slice().sort((a,b)=>b.influence-a.influence||b.slot-a.slot);
  const protectedSlots=new Set(report.groups.flatMap(g=>g.slots.filter(s=>s.supported).map(s=>s.slot)));
  if(supported) for(const row of priority.slice(0,report.width-p.masked)) protectedSlots.add(row.slot);
  return {slots,priority,protectedSlots,neural,traffic,supported};
}
