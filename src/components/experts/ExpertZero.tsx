import fullTrial from '../../data/placement.json';
import granite from '../../data/expert-zero/granite.json?url';
import olmoe from '../../data/expert-zero/olmoe.json?url';
import energy from '../../data/expert-zero/energy.json?url';
import anchored from '../../data/expert-zero/anchored.json?url';
import {type FullTrial, readFullTrial, readExpertReport as validate, type ExpertReport as Report, type Metric, type Slot} from '../../engines/experts/reportChecks';
import {useEffect, useRef, useState, type RefObject} from 'react';
import channelMix from '../../data/expert-zero/channel-mix.json?url';
import deepseek from '../../data/expert-zero/deepseek.json?url';
import kimi from '../../data/expert-zero/kimi.json?url';
import inkling from '../../data/expert-zero/inkling.json?url';
import qwen4 from '../../data/expert-zero/qwen4.json?url';
import slot0 from '../../data/expert-zero/slot0.json?url';

const tile = 'rounded-xl border border-slate-700 bg-slate-900 p-4';
const button = 'rounded-lg border border-slate-600 px-3 py-2 text-sm text-slate-100 hover:bg-slate-800';
const primary = 'rounded-lg bg-teal-400 px-4 py-2 font-semibold text-sm text-text-inverse hover:brightness-125 disabled:opacity-50';
const percentDrift=(x:number)=>(100*x).toFixed(1)+"%";
const rows = [
  ['donor','Mapped donor','#93c5fd'], ['original','Original receiver','#b7a9ff'],
  ['refit','Fast refit','#93c5fd'], ['beforeRefinement','Before output refit','#94a3b8'], ['expertZero','Expert Zero','#5eead4'], ['stabilized','Stabilized blend','#facc87']
] as const;
type Props = {
  source:string,target:string,args:string,targetLayer:number,layer:number,expert:number,slot:number,worker:boolean,valid:boolean,
  run:(label:string,action:()=>Promise<void>)=>Promise<void>,cancel:RefObject<AbortController|null>
};

function Comparison({report:r,label}:{report:Report,label:string}) {
  const anchor=r.projections?.down?.anchor;
  const mix=r.channelComparison;
  const regression=mix&&((mix.candidate.drift??0)>(mix.previous.drift??0)||
    (mix.candidate.routedError??0)>(mix.previous.routedError??0));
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
      {r.router?`Router hits ${r.router.beforeHits} → ${r.router.hits}. ${r.routerChanged?'One row adjusted.':'Router unchanged.'}`:r.kind==='routed-prefix'?'First router measured and frozen.':'Router untested.'}</p>
    {anchor&&<p className="mt-2 text-xs">Training error · donor start {anchor.seedError.toFixed(4)} · after gradients {anchor.gradientError.toFixed(4)}.
      Kept {anchor.keptSeed?'the donor start':'the gradient fit'} for output refinement.</p>}
    {mix&&<div className={tile+' mt-3'}>
      <strong className="text-teal-300">Channel mix · {mix.channels} of {mix.width} from Expert Zero</strong>
      {regression&&<p className="text-amber-300">This result fails the current drift or routed error check.</p>}
      <p className="text-xs my-2">Compared with the best weight blend on the same held-out inputs. Lower is better.</p>
      <p>Donor error · {mix.previous.error.toFixed(4)} → {mix.candidate.error.toFixed(4)}</p>
      {mix.hits>0&&<p>Receiver drift · {percentDrift(mix.previous.drift!)} → {percentDrift(mix.candidate.drift!)} on {mix.hits} routed inputs</p>}
      {mix.previous.routedError!==undefined&&mix.candidate.routedError!==undefined&&<p>Routed donor error · {mix.previous.routedError.toFixed(4)} → {mix.candidate.routedError.toFixed(4)}</p>}
    </div>}
    {r.blocks.length?<p className="text-amber-300 mt-2">Implant blocked · {r.blocks.join(' · ')}</p>:
      !regression&&<p className="text-teal-200 mt-2">Experimental implant passed local checks.</p>}
    {!!r.blends?.length&&<details className="mt-2 text-xs">
      <summary className="cursor-pointer text-white">Training trials · {r.blends.length} candidates</summary>
      <p className="my-2">Each trial mixes the original and trained weights. Lower drift preserves more of the receiver’s response. Training error measures donor agreement.</p>
      {r.blends.map((b,index)=><p className="mt-1" key={index}>
        {b.channels?b.channels+' student channels':Math.round(b.blend*1000)/10+'% blend'}{b.refinement?' + output refit':''} · {(b.relativeDrift*100).toFixed(1)}% drift
        {b.donorShare!==undefined&&<> · {Math.round(b.donorShare*100)}% donor target · {b.trainingError?.toFixed(3)} error</>}
        {b.selected&&<strong className="text-teal-300"> · selected for replay</strong>}
        {!!b.blocks?.length&&<span className="text-amber-300"> · {b.blocks.join(', ')}</span>}</p>)}
    </details>}
    <p className="text-xs mt-1">These results measure expert outputs. Whole-model accuracy and skill transfer are untested.</p>
  </section>;
}

export default function ExpertZero({source,target,args,targetLayer,layer,expert,slot,worker,valid,run,cancel}:Props) {
  const automatic=['qwen4','granite','olmoe'].includes(target)&&targetLayer===0;
  const routed=target==='qwen4';
  const [trial,setTrial]=useState<FullTrial>(fullTrial);
  const [steps,setSteps]=useState('32');
  const [expanded,setExpanded]=useState(false);
  const [search,setSearch]=useState(false);
  const [tune,setTune]=useState(false);
  const [show,setShow]=useState<{report:Report,label:string,job?:string}|null>(null);
  const [exampleFailed,setExampleFailed]=useState(false);
  useEffect(()=>{
    const controller=new AbortController();
    fetch(energy,{signal:controller.signal}).then(res=>res.json()).then(validate).then(report=>{
      setShow(current=>current??{report,label:'Energy-ranked DeepSeek'});
    }).catch(()=>{if(!controller.signal.aborted) setExampleFailed(true);});
    return ()=>controller.abort();
  },[]);
  const latest=useRef<typeof show|null>(null);
  const file=useRef<HTMLInputElement>(null);
  const ok=valid && /^\d+$/.test(steps) && +steps>=1 && +steps<=128;
  const skill=source==='kimi'?'three-d':'reasoning';
  const command=`expert-zero ${args} --steps ${+steps} --skill ${skill} --compare-refit${routed&&automatic&&expanded?' --expanded':''}${search?' --search-blends':''}${routed&&tune?' --tune-router':''}${automatic?'':routed?' --inputs inputs':' --traces traces'} --out zero-${layer}-${expert}-${slot}`;
  async function example(name:string,url:string){
    const response=await fetch(url);
    if(!response.ok) throw Error('Could not load the saved comparison.');
    setShow({report:validate(await response.json()),label:'Recorded run · '+name});
  }
  async function train(){
    const controller=new AbortController();
    cancel.current=controller;
    const res=await fetch('/api/translation',{method:'POST',signal:controller.signal,
      headers:{'Content-Type':'application/json','X-WeightLab':'translate'},
      body:JSON.stringify({source,target,layer,expert,slot,skill,targetLayer,steps:+steps,tuneRouter:routed&&tune,expanded:routed&&expanded,search,method:'expert-zero'})});
    const result=await res.json();
    if(!res.ok) throw Error(result.error);
    latest.current={report:validate(result.report),label:'Your run',job:'/api/translation/'+result.id+'/'};
    setShow(latest.current);
  }
  return <>
    <div className="flex items-center gap-3 flex-wrap">
      <label>Steps <input className="bg-slate-900 border border-slate-600 rounded-lg px-3 py-2"
        type="number" min="1" max="128" value={steps} onChange={e=>setSteps(e.target.value)}/></label>
      {routed&&<label><input type="checkbox" checked={tune} onChange={e=>setTune(e.target.checked)}/> Try adjusting one router row</label>}
    </div>
    {routed&&automatic&&<label className="block"><input type="checkbox" checked={expanded} onChange={e=>setExpanded(e.target.checked)}/> Train on 6,144 inputs
      <span className="block text-xs mt-1">Adds 2,048 training tokens and keeps the same 2,048 test tokens. Uses more memory and time.</span>
    </label>}
    <label className="block"><input type="checkbox" checked={search} onChange={e=>setSearch(e.target.checked)}/> Compare weight blends and channel mixes
      <span className="block text-xs mt-1">Tests six blends, then tries replacing the least active receiver channels. Held-out inputs can still block export.</span>
    </label>
    {!ok && <p role="alert" className="text-amber-300">Check the donor layer, expert, receiver slot and step count (1–128).</p>}
    <p className="text-xs">{automatic?routed?'Training streams the selected weights and Qwen4 layer 0 inputs.':'The worker runs the first router on 8,192 individual tokens and trains on inputs routed to this slot. The router stays frozen.':routed?'Provide the router capture from this layer in inputs/.':'Record paired forward traces in traces/ with the local worker. The receiver router stays frozen.'}</p>
    {worker&&automatic?<button disabled={!ok} className={primary} onClick={()=>run(`Streaming, training and replaying ${!routed||expanded?'8,192':'6,144'} inputs…`,train)}>Train Expert Zero</button>:
      <div className={tile}>
        <a className="text-white underline" href="https://github.com/rajwardhanspimple/WeightLab/blob/main/docs/EXPERT-ZERO.md" target="_blank" rel="noreferrer">Install the local CPU trainer</a>
        <p className="my-2 text-xs">Run this command, then open comparison.json. The hosted app only reads reports.</p>
        {!automatic&&!routed&&ok&&<code className="block text-xs text-teal-200 break-all">expert-zero {args} --prepare --out selection</code>}
        {ok && <code className="block text-xs text-teal-200 break-all">{command}</code>}
      </div>}
    <div className="flex gap-2 flex-wrap">
      {latest.current && !show?.job && <button className={button} onClick={()=>setShow(latest.current!)}>Your run</button>}
      <button className={button} onClick={()=>file.current?.click()}>Open comparison</button>
      <input type="file" hidden accept=".json" ref={file} onChange={e=>{
        const selected=e.target.files?.[0]; e.target.value='';
        if(selected) void run('Checking report…',async()=>{
          if(selected.size>1024*1024) throw Error('Report must be smaller than 1 MiB.');
          setShow({report:validate(JSON.parse(await selected.text())),label:'Local report'});
        });
      }}/>
      {([['Energy-ranked DeepSeek',energy],['Qwen4 anchor',anchored],['OLMoE → Granite',granite],['Granite → OLMoE',olmoe],['Earlier channel mix',channelMix],['DeepSeek',deepseek],['Kimi',kimi],['Inkling',inkling],['Qwen4',qwen4],['Blocked slot',slot0]] as const).map(([name,url])=>
        <button className={button} key={name} onClick={()=>run('Checking saved report…',()=>example(name,url))}>{name}</button>)}
    </div>
    {show?<Comparison {...show}/>:<p role="status">{exampleFailed?'Could not load the example. Open a local comparison or choose another run.':'Loading comparison…'}</p>}
    <details className={tile}>
      <summary className="cursor-pointer text-white">Full-model trial · separate BF16 experiment</summary>
      <p className="mt-2 text-xs">{trial===fullTrial?'Qwen2.5-0.5B with OLMoE expert 0':trial.modelType+' · imported trial'} · {trial.layers} layers</p>
      <p className="text-xs">Temporarily edited 512 dense channels in layer {trial.layer}. This test has no MoE router and does not validate the Qwen4 implant above.</p>
      {trial.fixedControl&&<section className="my-2 text-xs">
        <strong className="text-teal-300">First 512 vs low-activity channels</strong>
        <p>Channel selection used calibration inputs only. Both edits were tested on the same questions.</p>
        <p className="mt-2">Average next-token probability mass moved · {percentDrift(trial.fixedControl.meanTV)} → {percentDrift(trial.meanTV!)}</p>
        <p>95th percentile · {percentDrift(trial.fixedControl.p95TV)} → {percentDrift(trial.p95TV!)}</p>
        <p>Top token changed · {trial.fixedControl.topChanges} → {trial.topChanges} of {trial.after.count}</p>
        <p>First 512 · {trial.fixedControl.after.correct} correct · Brier {trial.fixedControl.after.brier.toFixed(5)} · {trial.fixedControl.changed} continuations changed</p>
        <p className="mt-3 text-teal-300">Original vs low-activity edit</p>
      </section>}
      <p className="mt-2">Correct · {trial.before.correct} → {trial.after.correct} of {trial.after.count}</p>
      <p>Confident errors · {trial.before.confidentErrors} → {trial.after.confidentErrors}</p>
      <p>Brier loss · {trial.before.brier.toFixed(5)} → {trial.after.brier.toFixed(5)} (lower is better)</p>
      <p>{trial.changed} of {trial.generations} continuations changed. Their quality is ungraded.</p>
      <p className="my-2 text-amber-300">{trial.blocks.length?'Flagged · '+trial.blocks.join(' · '):'No regression detected on this sample.'} Original weights restored.</p>
      <label className="text-xs">Open full-model.json
        <input type="file" className="block w-full" accept="application/json" onChange={e=>{
          const f=e.target.files?.[0]; e.target.value='';
          if(f) void run('Checking full-model trial…',async()=>{
            if(f.size>1024*1024) throw Error('Report must be smaller than 1 MiB.');
            setTrial(readFullTrial(JSON.parse(await f.text())));
          });
        }}/>
      </label>
    </details>
    {show?.job && <>
      <p className="text-xs">Save files within 15 minutes. Use the guarded patch or implant on a separate checkpoint copy.</p>
      <div className="flex gap-2 flex-wrap">{['comparison.json','expert-zero.safetensors','expert-zero.moex','source.moex',...(show.report.router?['simulation.json']:[]),
        ...(show.report.blocks.length?[]:[show.report.router?'candidate.moeimplant':'candidate.moepatch'])].map(f=>
        <a key={f} className={button} href={show.job+f} download>{f}</a>)}</div>
    </>}
  </>;
}
