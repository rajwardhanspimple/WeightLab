import {useRef, useState, type RefObject} from 'react';
import deepseek from '../../data/expert-zero/deepseek.json';
import kimi from '../../data/expert-zero/kimi.json';
import inkling from '../../data/expert-zero/inkling.json';
import qwen4 from '../../data/expert-zero/qwen4.json';
import slot0 from '../../data/expert-zero/slot0.json';

const tile = 'rounded-xl border border-slate-700 bg-slate-900 p-4';
const button = 'rounded-lg border border-slate-600 px-3 py-2 text-sm text-slate-100 hover:bg-slate-800';
const primary = 'rounded-lg bg-teal-400 px-4 py-2 font-semibold text-sm text-[#07090E] hover:brightness-125 disabled:opacity-50';
const rows = [
  ['donor','Mapped donor','#93c5fd'], ['original','Original receiver','#b7a9ff'],
  ['refit','Fast refit','#93c5fd'], ['expertZero','Expert Zero','#5eead4'], ['stabilized','Stabilized blend','#facc87']
] as const;
type Slot = {profile:string,repo?:string,layer:number,slot:number};
type Metric = {cosine:number,relativeL2:number,outputRms:number,p95RowRmse:number};
type Report = {
  schema:string,source:Slot,target:Slot,trainRows:number,holdoutRows:number,steps:number,
  comparison:Record<string,Metric>,blocks:string[],router?:{beforeHits:number,hits:number},
  status:string,routerChanged:boolean,kind:string,
  blends?:{blend:number,relativeDrift:number,donorShare?:number,trainingError?:number,selected?:boolean,blocks?:string[]}[]
};
type Props = {
  source:string,layer:number,expert:number,slot:number,worker:boolean,valid:boolean,
  run:(label:string,action:()=>Promise<void>)=>Promise<void>,cancel:RefObject<AbortController|null>
};

function validate(r:Report):Report {
  const natural=(n:number)=>Number.isSafeInteger(n)&&n>=0;
  const validSlot=(s:Slot)=>s && typeof s.profile==='string' && (!s.repo||typeof s.repo==='string')
    && natural(s.layer) && natural(s.slot);
  if (r?.schema!=='weightlab.expert-zero/1' || !validSlot(r.source) || !validSlot(r.target)
    || ![r.trainRows,r.holdoutRows,r.steps].every(n=>natural(n)&&n>0)
    || !Array.isArray(r.blocks) || !r.blocks.every(b=>typeof b==='string')
    || r.status!==(r.blocks.length?'blocked':'experimental') || typeof r.routerChanged!=='boolean'
    || (r.router && ![r.router.hits,r.router.beforeHits].every(natural))
    || (r.blends!==undefined && (!Array.isArray(r.blends)||r.blends.length>16||!r.blends.every(b=>
      Number.isFinite(b?.blend)&&Number.isFinite(b.relativeDrift)&&
      (b.trainingError===undefined||Number.isFinite(b.trainingError))&&
      (b.donorShare===undefined||Number.isFinite(b.donorShare))&&
      (b.blocks===undefined||Array.isArray(b.blocks)&&b.blocks.every(x=>typeof x==='string')))))
    || !rows.every(([key])=>{
      const v=r.comparison?.[key];
      if(key==='refit'&&v===undefined) return true;
      if(key==='stabilized' && !v && r.blocks.length) return true;
      return v && Number.isFinite(v.cosine) && Math.abs(v.cosine)<=1 &&
        [v.relativeL2,v.outputRms,v.p95RowRmse].every(n=>Number.isFinite(n)&&n>=0);
    })) throw Error('Select a complete Expert Zero comparison.json report.');
  return r;
}

function Comparison({report:r,label}:{report:Report,label:string}) {
  const [metric,setMetric] = useState<keyof Metric>('relativeL2');
  const options = {relativeL2:'Output error · lower is closer',cosine:'Cosine · higher is closer',
    outputRms:'Output RMS · compare scale',p95RowRmse:'95th percentile error · lower is closer'};
  const max=Math.max(1e-12,...rows.map(([key])=>r.comparison[key]?.[metric]??0));
  const name=(s:Slot)=>(s.repo?.split('/').pop()||s.profile)+' · L'+s.layer+' / E'+s.slot;
  return <section className={tile} aria-label="Expert comparison" aria-live="polite">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <strong className="text-teal-300">{label}</strong>
      <select aria-label="Comparison metric" className="bg-slate-950 text-xs rounded-md px-3 py-2 max-w-full"
        value={metric} onChange={e=>setMetric(e.target.value as keyof Metric)}>
        {Object.entries(options).map(([key,value])=><option key={key} value={key}>{value}</option>)}
      </select>
    </div>
    <p className="text-xs my-2 break-words">{name(r.source)} → {name(r.target)}<br/>
      {r.trainRows.toLocaleString()} training · {r.holdoutRows.toLocaleString()} held out · {r.steps} steps</p>
    {rows.map(([key,title,color])=>{
      const v=r.comparison[key]?.[metric];
      if(v===undefined) return null;
      const width=metric==='cosine'?50*(1+v):100*v/max;
      return <div key={key} className="mt-2">
        <div className="flex justify-between gap-2 text-xs"><span>{title}</span>
          <strong style={{color,fontVariantNumeric:'tabular-nums'}}>{v.toFixed(4)}</strong></div>
        <div style={{marginTop:4,borderRadius:6,background:'#303b51',height:6}}>
          <div style={{width:width+'%',height:6,borderRadius:6,background:color}}/>
        </div>
      </div>;
    })}
    <p className="text-xs mt-3">{r.kind==='paired'?'Paired activations':'Mapped donor proxy'} · {metric==='cosine'?'Scale −1 to +1. ':''}
      {r.router?`Router hits ${r.router.beforeHits} → ${r.router.hits}. ${r.routerChanged?'One row adjusted.':'Router unchanged.'}`:'Router untested.'}</p>
    {r.blocks.length?<p className="text-amber-300 mt-2">Implant blocked · {r.blocks.join(' · ')}</p>:
      <p className="text-teal-200 mt-2">Experimental implant passed local checks.</p>}
    {!!r.blends?.length&&<details className="mt-2 text-xs">
      <summary className="cursor-pointer text-white">Training trials · {r.blends.length} blends</summary>
      <p className="my-2">Each trial mixes the original and trained weights. Lower drift preserves more of the receiver’s response. Training error measures donor agreement.</p>
      {r.blends.map((b,index)=><p className="mt-1" key={index}>
        {Math.round(b.blend*1000)/10}% blend · {(b.relativeDrift*100).toFixed(1)}% drift
        {b.donorShare!==undefined&&<> · {Math.round(b.donorShare*100)}% donor target · {b.trainingError?.toFixed(3)} error</>}
        {b.selected&&<strong className="text-teal-300"> · selected for replay</strong>}
        {!!b.blocks?.length&&<span className="text-amber-300"> · {b.blocks.join(', ')}</span>}</p>)}
    </details>}
    <p className="text-xs mt-1">These results measure expert outputs. Whole-model accuracy and skill transfer are untested.</p>
  </section>;
}

export default function ExpertZero({source,layer,expert,slot,worker,valid,run,cancel}:Props) {
  const [steps,setSteps]=useState('32');
  const [search,setSearch]=useState(false);
  const [tune,setTune]=useState(false);
  const [show,setShow]=useState<{report:Report,label:string,job?:string}>({report:deepseek,label:'Recorded run · DeepSeek'});
  const latest=useRef<typeof show|null>(null);
  const file=useRef<HTMLInputElement>(null);
  const ok=valid && /^\d+$/.test(steps) && +steps>=1 && +steps<=128;
  const skill=source==='kimi'?'three-d':'reasoning';
  const command=`expert-zero --source ${source} --layer ${layer} --expert ${expert} --slot ${slot} --steps ${+steps} --skill ${skill} --compare-refit${search?' --search-blends':''}${tune?' --tune-router':''} --out zero-${source}-${layer}-${expert}-${slot}`;
  async function train(){
    const controller=new AbortController();
    cancel.current=controller;
    const res=await fetch('/api/translation',{method:'POST',signal:controller.signal,
      headers:{'Content-Type':'application/json','X-WeightLab':'translate'},
      body:JSON.stringify({source,layer,expert,slot,skill,targetLayer:0,steps:+steps,tuneRouter:tune,search,method:'expert-zero'})});
    const result=await res.json();
    if(!res.ok) throw Error(result.error);
    latest.current={report:validate(result.report),label:'Your run',job:'/api/translation/'+result.id+'/'};
    setShow(latest.current);
  }
  return <>
    <div className="flex items-center gap-3 flex-wrap">
      <label>Steps <input className="bg-slate-900 border border-slate-600 rounded-lg px-3 py-2"
        type="number" min="1" max="128" value={steps} onChange={e=>setSteps(e.target.value)}/></label>
      <label><input type="checkbox" checked={tune} onChange={e=>setTune(e.target.checked)}/> Try adjusting one router row</label>
    </div>
    <label className="block"><input type="checkbox" checked={search} onChange={e=>setSearch(e.target.checked)}/> Search six blends on training inputs
      <span className="block text-xs mt-1">Tries two weight mixes and three donor targets. Closer donor agreement can increase drift. Held-out inputs can still block export.</span>
    </label>
    {!ok && <p role="alert" className="text-amber-300">Check the donor layer, expert, receiver slot and step count (1–128).</p>}
    <p className="text-xs">Automatic training streams the selected weights and Qwen4 layer 0 inputs. Other layers need a local capture. The slot is yours to choose.</p>
    {worker?<button disabled={!ok} className={primary} onClick={()=>run('Streaming, training and replaying 6,144 inputs…',train)}>Train Expert Zero</button>:
      <div className={tile}>
        <a className="text-white underline" href="https://github.com/rajwardhanspimple/WeightLab/blob/main/docs/EXPERT-ZERO.md" target="_blank" rel="noreferrer">Install the local CPU trainer</a>
        <p className="my-2 text-xs">Run this command, then open comparison.json. The hosted app only reads reports.</p>
        {ok && <code className="block text-xs text-teal-200 break-all">{command}</code>}
      </div>}
    <div className="flex gap-2 flex-wrap">
      {latest.current && !show.job && <button className={button} onClick={()=>setShow(latest.current!)}>Your run</button>}
      <button className={button} onClick={()=>file.current?.click()}>Open comparison</button>
      <input type="file" hidden accept=".json" ref={file} onChange={e=>{
        const selected=e.target.files?.[0]; e.target.value='';
        if(selected) void run('Checking report…',async()=>{
          if(selected.size>1024*1024) throw Error('Report must be smaller than 1 MiB.');
          setShow({report:validate(JSON.parse(await selected.text())),label:'Local report'});
        });
      }}/>
      {([['DeepSeek',deepseek],['Kimi',kimi],['Inkling',inkling],['Qwen4',qwen4],['Blocked slot',slot0]] as const).map(([name,report])=>
        <button className={button} key={name} onClick={()=>setShow({report,label:'Recorded run · '+name})}>{name}</button>)}
    </div>
    <Comparison {...show}/>
    {show.job && <>
      <p className="text-xs">Save files within 15 minutes. Only a .moeimplant can be applied to a checkpoint copy.</p>
      <div className="flex gap-2 flex-wrap">{['comparison.json','expert-zero.safetensors','expert-zero.moex','simulation.json','source.moex',
        ...(show.report.blocks.length?[]:['candidate.moeimplant'])].map(f=>
        <a key={f} className={button} href={show.job+f} download>{f}</a>)}</div>
    </>}
  </>;
}
