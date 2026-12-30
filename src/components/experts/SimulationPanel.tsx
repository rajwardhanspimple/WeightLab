import { useEffect, useRef, useState } from 'react';

type Routing = {beforeHits:number; hits:number; dropped:number; newlyRouted:number; churn:number};
type Replay = {
  schema:'weightlab.simulation/1'; layer:number; slot:number; holdoutRows:number; source:string;
  router:Routing; routerChanged:boolean; mode:string; replayScore:number|null; blocks:string[];
  stabilized:null|{relativeDrift:number; rmsRatio:number};
  teacherError?:{original:number; student:number; final:number|null};
  alternatives:Array<{slot:number}>; kind:string;
};
type Benchmark = {
  schema:'weightlab.benchmark/1'; baselineScore:number; modelScore:number; alarms:string[];
  tasks:Record<string,{count:number; before:number; after:number; afterRates:{hallucinated:number;failed:number}}>;
};
type Report = Replay|Benchmark;
const button='rounded-lg border border-slate-600 px-3 py-2 text-sm text-slate-100 hover:bg-slate-800 disabled:opacity-50';
const percent=(n:number)=>(n*100).toFixed(2)+'%';
const validScore=(n:number)=>Number.isFinite(n)&&n>=0&&n<=100;
const strings=(v:string[])=>Array.isArray(v)&&v.length<=64&&v.every(x=>typeof x==='string');

function validate(r:Report): Report {
  const fail = new Error('Choose a simulation.json or benchmark report produced by WeightLab.');
  if (r?.schema==='weightlab.simulation/1') {
    if (!strings(r.blocks)||typeof r.source!=='string'||typeof r.mode!=='string'||
      ![r.layer,r.slot,r.holdoutRows,r.router?.beforeHits,r.router?.hits,r.router?.dropped,r.router?.newlyRouted]
        .every(n=>Number.isSafeInteger(n)&&n>=0)||!Number.isFinite(r.router.churn)||
      (r.replayScore!==null&&!validScore(r.replayScore))||
      (r.stabilized && ![r.stabilized.rmsRatio,r.stabilized.relativeDrift].every(Number.isFinite))||
      (r.teacherError && ![r.teacherError.original,r.teacherError.student,r.teacherError.final??0].every(Number.isFinite))||
      !Array.isArray(r.alternatives)||!r.alternatives.every(v=>Number.isInteger(v.slot))) throw fail;
  } else if (r?.schema==='weightlab.benchmark/1') {
    if (!strings(r.alarms)||!validScore(r.modelScore)||!validScore(r.baselineScore)||
        !r.tasks||!Object.keys(r.tasks).includes('general')||Object.keys(r.tasks).length>3||
        !Object.values(r.tasks).every(t=>Number.isInteger(t.count)&&t.count>=100&&
          [t.before,t.after,t.afterRates?.hallucinated,t.afterRates?.failed].every(x=>Number.isFinite(x)&&x>=0&&x<=1))) throw fail;
  } else throw fail;
  return r;
}

function Results({data:r}:{data:Report}) {
  if (r.schema==='weightlab.benchmark/1') return <>
    <h3 className="text-white font-semibold">Whole model · {r.baselineScore} → {r.modelScore} / 100</h3>
    <p>From supplied, externally reviewed runs. Sorted by final pass rate.</p>
    {Object.entries(r.tasks).sort((a,b)=>b[1].after-a[1].after).map(([name,t])=>
      <div key={name}><strong>{name} · {t.count} pairs</strong>
        <p>Passed {percent(t.before)} → {percent(t.after)}</p>
        <p>Hallucinations {percent(t.afterRates.hallucinated)} · Failures {percent(t.afterRates.failed)}</p></div>)}
    {r.alarms.length>0&&<p className="text-amber-300">{r.alarms.join(' · ')}</p>}
  </>;
  return <>
    <div className="flex gap-2 flex-wrap justify-between">
      <strong className={r.blocks.length?'text-amber-300':'text-teal-200'}>{r.blocks.length?'Blocked':'Experimental'} · L{r.layer} / E{r.slot}</strong>
      <strong className="text-white">Replay stability {r.replayScore===null?'unscored':r.replayScore+' / 100'}</strong>
    </div>
    <p>{r.source} · {r.mode} · {r.routerChanged?'Adjusted router row':'Original router'}</p>
    {r.replayScore!==null&&<progress aria-label="Replay stability" className="w-full" max={100} value={r.replayScore}/>}
    <p>Selected {r.router.beforeHits} → {r.router.hits} times in {r.holdoutRows} held-out {r.kind==='single-token'?'single tokens':'inputs'}.
      Added {r.router.newlyRouted}, lost {r.router.dropped}. Routing changed on {percent(r.router.churn)}.</p>
    {r.stabilized&&<p>Output scale {r.stabilized.rmsRatio.toFixed(3)}× · Relative drift {percent(r.stabilized.relativeDrift)}</p>}
    {r.teacherError&&<p>Projected teacher error, lower is better. Original {r.teacherError.original.toFixed(3)} · Student {r.teacherError.student.toFixed(3)} · Final {r.teacherError.final?.toFixed(3)??'unavailable'}</p>}
    {r.blocks.length>0&&<p className="text-amber-300">{r.blocks.join(' · ')}. No implant saved.
      Slots near average training traffic include {r.alternatives.slice(0,3).map(x=>x.slot).join(', ')}.</p>}
    <p>Whole model unscored. Quality and hallucinations need paired model answers.</p>
  </>;
}

export function SimulationPanel({job,layer,busy}:{job:string;layer?:number;busy:boolean}) {
  const [data,setData]=useState<Report>();
  const [url,setUrl]=useState('');
  const [student,setStudent]=useState(true);
  const [tune,setTune]=useState(false);
  const [running,setRunning]=useState(false);
  const [error,setError]=useState('');
  const picker=useRef<HTMLInputElement>(null);
  const controller=useRef<AbortController|null>(null);
  useEffect(()=>()=>controller.current?.abort(),[]);
  const local=job&&layer===0;
  async function read(file?:File) {
    setError(''); setData(undefined); setUrl('');
    try {
      if(file) {
        if(file.size>1024*1024)throw new Error('Report exceeds 1 MiB.');
        setData(validate(JSON.parse(await file.text())));
        return;
      }
      setRunning(true);
      controller.current=new AbortController();
      const response=await fetch('/api/translation',{method:'POST',signal:controller.current.signal,
        headers:{'Content-Type':'application/json','X-WeightLab':'translate'},
        body:JSON.stringify({parent:job.split('/')[3],student,tuneRouter:tune})});
      const result=await response.json();
      if(!response.ok)throw new Error(result.error);
      setData(validate(result.report)); setUrl('/api/translation/'+result.id+'/');
    } catch(e){setError(e instanceof Error?e.message:'Check the report file.');}
    finally{setRunning(false);controller.current=null;}
  }
  return <details className="text-xs rounded-xl bg-slate-900 p-4 space-y-2">
    <summary className="cursor-pointer font-semibold text-sm text-teal-200">Simulate routing &amp; review scores</summary>
    {layer!==undefined&&layer!==0?<p>For layers above zero, supply real router inputs to the Python worker.</p>:<>
      <p>Replay 6,144 one-token inputs at Qwen4 layer 0. Streams about 110 MiB of prefix weights from Hugging Face.</p>
      <div className="flex flex-wrap gap-3">
        <label><input type="checkbox" checked={student} disabled={running} onChange={e=>setStudent(e.target.checked)}/> Train a new student</label>
        <label><input type="checkbox" checked={tune} disabled={running} onChange={e=>setTune(e.target.checked)}/> Try adjusting one router row</label>
      </div>
      {local?<button className={button} disabled={busy} onClick={()=>running?controller.current?.abort():void read()}>
        {running?'Cancel simulation':'Run simulation'}</button>:<>
        <p>Run in your translation output folder with the installed worker.</p>
        <code className="block break-all text-teal-200">python -m weightlab_translation simulate candidate.moepatch --stream{student?' --student source.moex':''}{tune?' --tune-router':''} --out replay</code>
      </>}
    </>}
    <button className={button} disabled={running||busy} onClick={()=>picker.current?.click()}>Open simulation or benchmark</button>
    <input ref={picker} hidden type="file" accept=".json" onChange={e=>{
      const file=e.target.files?.[0];e.target.value='';if(file)void read(file);
    }}/>
    {running&&<p role="status">Streaming and replaying the router…</p>}
    {error&&<p role="alert" className="text-amber-300">{error}</p>}
    {data&&<Results data={data}/>}
    {url&&data?.schema==='weightlab.simulation/1'&&<div className="flex flex-wrap gap-2">
      {['simulation.json',...(!data.blocks.length?['candidate.moeimplant',...(data.teacherError?['student.safetensors']:[])]:[])].map(f=>
        <a key={f} className={button} href={url+f} download>{f}</a>)}
      <p>Use the worker or Native Studio to apply a .moeimplant. The shard controls below use the original .moepatch.</p>
    </div>}
    <a className="inline-block underline" target="_blank" rel="noreferrer" href="https://github.com/rajwardhanspimple/WeightLab/blob/main/docs/SIMULATION.md">How to run and interpret these tests</a>
  </details>;
}
