import {models,format,checkpoint,hub,pairArgs,type ModelKey} from '../../engines/translation/endpoints';
import ExpertMapPanel from './ExpertMapPanel';
import ExpertZero from './ExpertZero';
import {SimulationPanel} from './SimulationPanel';
import {useEffect, useRef, useState} from 'react';
import {ArrowRight, ArrowDownToLine, X} from 'lucide-react';
import {type ExpertPatch,readExpertPatch,stageExpertPatch} from '../../engines/translation/expertPatch';
import {ModalDialog} from '../ui/ModalDialog';

const mib = (bytes:number) => (bytes/1048576).toFixed(1)+' MiB';
const tile = 'rounded-xl border border-slate-700 bg-slate-900 p-4';
const secondary = 'inline-flex items-center justify-center gap-2 rounded-lg border border-slate-600 px-3 py-2 text-sm text-slate-100 hover:bg-slate-800 disabled:opacity-50';
const primary = 'rounded-lg bg-teal-400 px-4 py-2 font-semibold text-sm text-text-inverse hover:brightness-125 disabled:opacity-50';
const field = 'block w-full mt-1 rounded-lg bg-slate-950 border border-slate-600 text-slate-100 px-3 py-2 text-sm';
const guide = 'https://github.com/rajwardhanspimple/WeightLab/blob/main/docs/EXPERT-TRANSLATION.md';

function Distribution({patch}:{patch:ExpertPatch}) {
  const [role, setRole] = useState('gate');
  const data = patch.report.projections[role];
  if (!data || !Array.isArray(data.before) || !Array.isArray(data.after) ||
    data.before.length !== 32 || data.after.length !== 32) return null;
  const peak = Math.max(...data.before,...data.after,1);
  return <div className={tile}>
    <div className="flex items-center justify-between flex-wrap gap-2 mb-2">
      <h3 className="font-semibold text-white">Weight distribution</h3>
      <div className="flex gap-1">{['gate','up','down'].map(k=>
        <button key={k} onClick={()=>setRole(k)} aria-pressed={role===k}
          className={'rounded-md px-3 py-1 '+(role===k?'bg-teal-950 text-teal-200':'')}>{k[0].toUpperCase()+k.slice(1)}</button>)}</div>
    </div>
    <svg viewBox="0 0 448 87" role="img" aria-label={role+' weight histogram before and after refitting'} className="w-full">
      {[data.before,data.after].map((bins,j)=>bins.map((v,i)=>{
        const h=80*v/peak;
        return <rect key={j+'-'+i} x={i*14+j*6} y={84-h} width="5" height={h} rx="1" fill={j?'#6de9d0':'#9a96ff'}>
          <title>{j?'Candidate':'Original'} · {v.toLocaleString()} weights</title>
        </rect>;
      }))}
    </svg>
    <div className="flex flex-wrap gap-3 text-xs mt-2"><span className="text-purple-300">● Original</span>
      <span className="text-teal-300">● Candidate</span>
      <span>Relative packing error {(100*data.packingRelativeL2).toFixed(2)}%</span></div>
  </div>;
}

export default function ExpertTranslation({onClose}:{onClose:()=>void}) {
  const [source,setSource] = useState<ModelKey>('deepseek');
  const [target,setTarget] = useState<ModelKey>('qwen4');
  const [custom,setCustom] = useState(['','']);
  const [zero,setZero] = useState(false);
  const [method,setMethod] = useState('auto');
  const [skill,setSkill] = useState('reasoning');
  const [coords,setCoords] = useState(['6','0','0','0']);
  const [worker,setWorker] = useState(false);
  const [busy,setBusy] = useState('');
  const [error,setError] = useState('');
  const [patch,setPatch] = useState<ExpertPatch>();
  const [job,setJob] = useState('');
  const [undo,setUndo] = useState(false);
  const [saved,setSaved] = useState('');
  const cancel = useRef<AbortController|null>(null);
  const input = useRef<HTMLInputElement>(null);
  const file = useRef<HTMLInputElement>(null);
  const d=models[source],r=models[target];
  const from=source==='custom'?custom[0].trim():source;
  const to=target==='custom'?custom[1].trim():target;
  const [layer,expert,targetLayer,slot] = coords.map(Number);
  const mismatch=format(source)&&format(target)&&format(source)!==format(target);
  const valid = !mismatch && checkpoint(from) && checkpoint(to) &&
    coords.every((s,i)=>/^\d+$/.test(s) && +s<[d.layers,d.experts,r.layers,r.experts][i]) &&
    (source!=='kimi'||layer>0) && (target!=='kimi'||targetLayer>0);
  const online=worker&&(source!=='custom'||hub(from))&&(target!=='custom'||hub(to));
  const args=pairArgs(from,to,layer,expert,targetLayer,slot);
  const command = `python -m weightlab_translation translate ${args} --method ${method} --skill ${skill} --out translation-${source}-${target}-${slot}`;
  useEffect(()=>{
    if (['localhost','127.0.0.1'].includes(location.hostname) && location.port)
      fetch('/api/translation').then(r=>r.json()).then(x=>setWorker(x.enabled===true)).catch(()=>{});
    return ()=>cancel.current?.abort();
  },[]);
  async function run(label:string, action:()=>Promise<void>) {
    setError(''); setSaved(''); setBusy(label);
    try { await action(); }
    catch (e) {setError(e instanceof Error?e.message:'Cannot complete this operation.');}
    finally {setBusy(''); cancel.current=null;}
  }
  async function translate(){
    const controller = new AbortController();
    cancel.current=controller;
    const res = await fetch('/api/translation',{method:'POST',signal:controller.signal,
      headers:{'Content-Type':'application/json','X-WeightLab':'translate'},
      body:JSON.stringify({source:from,target:to,layer,expert,targetLayer,slot,method,skill})});
    const result = await res.json();
    if(!res.ok) throw new Error(result.error);
    const url='/api/translation/'+result.id+'/';
    if(target!=='qwen4'||source==='custom'){
      setPatch({report:result.report,changes:[]});
      setJob(url);
      return;
    }
    const data=await fetch(url+'candidate.moepatch',{signal:controller.signal});
    if(!data.ok) throw new Error('Patch unavailable');
    setPatch(await readExpertPatch(await data.blob()));
    setJob(url);
  }
  async function apply(shard:File) {
    if(!patch) return;
    const copy=await stageExpertPatch(patch, shard, undo);
    const a=document.createElement('a');
    a.href=URL.createObjectURL(copy);
    a.download=(undo?'restored-':'candidate-')+patch.changes[0].entry.shard;
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),60000);
    setSaved('Checked all 12 tensors. Save the copy in a separate checkpoint directory under the original shard name.');
  }
  const coord=(i:number,name:string,max:number)=><label className="min-w-0 flex-1">{name}
    <input className={field} type="number" aria-label={name} value={coords[i]} min={i===0&&source==='kimi'||i===2&&target==='kimi'?1:0} max={max-1}
      onChange={e=>setCoords(coords.map((x,j)=>i===j?e.target.value:x))}/></label>;
  const rec=patch?.changes[0]?.entry;
  function picker(i:number,k:ModelKey) {
    const model=models[k], title=i?'Receiver':'Donor expert';
    return <div className={tile+' min-w-0'}>
      <label>{title}<select aria-label={title} className={field} value={k} onChange={e=>{
        const next=e.target.value as ModelKey;
        if(i) setTarget(next);
        else {setSource(next);setSkill(next==='kimi'?'three-d':'reasoning');}
        const l=next==='kimi'?'1':next==='deepseek'?'6':'0';
        setCoords(i?[coords[0],coords[1],l,next==='granite'?'12':next==='qwen4'&&zero?'174':'0']:
          [l,next==='qwen4'?'58':'0',coords[2],coords[3]]);
        setError('');
      }}>{Object.entries(models).map(([id,m])=><option key={id} value={id}>{m.name}</option>)}</select></label>
      {k==='custom'&&<label className="text-xs">Pinned Hub model or local path
        <input className={field} aria-label={title+' checkpoint'} placeholder="hf://owner/repo@commit" value={custom[i]}
          onChange={e=>setCustom(custom.map((v,j)=>i===j?e.target.value:v))}/>
      </label>}
      <div className="flex gap-3 mt-3 mb-3">
        {coord(2*i,i?'Target layer':'Donor layer',model.layers)}
        {coord(2*i+1,i?'Replace slot':'Expert',model.experts)}
      </div>
      {model.repo?<a href={'https://huggingface.co/'+model.repo+'/tree/'+model.rev} target="_blank" rel="noreferrer" className="text-xs text-teal-300 underline">{model.hidden} × {model.inner} · {format(k)}</a>:
        <p className="text-xs">Use a full 40-character commit ID or a SafeTensors, GGUF or .moex path. Local files stay on your computer.</p>}
    </div>;
  }
  return <ModalDialog isOpen onClose={onClose} ariaLabel="Expert translation" className="w-[min(42rem,calc(100vw-2rem))]">
    <div className="bg-slate-950 border border-slate-700 rounded-xl p-5 text-sm text-slate-300 max-h-[calc(100vh-2rem)] overflow-auto leading-relaxed">
      <div className="flex justify-between items-start gap-4 mb-3">
        <div><p className="text-[11px] font-bold text-teal-300 uppercase">WeightLab / Experimental</p>
          <h2 className="text-2xl font-semibold text-white mt-1">Expert translation</h2></div>
        <button onClick={onClose} aria-label="Close translation" className={secondary}><X size={17}/></button>
      </div>
      {!patch ? <fieldset disabled={!!busy} className="min-w-0 space-y-4">
        <div className="flex gap-2" aria-label="Workflow">
          {['Translate','Expert Zero'].map((name,i)=><button key={name} aria-pressed={zero===!!i}
            className={zero===!!i?primary:secondary} onClick={()=>{
              if(zero!==!!i) { setZero(!!i); setError(''); if(target==='qwen4') setCoords([coords[0],coords[1],'0',i?'174':'0']); }
            }}>{name}</button>)}
        </div>
        {zero ? <p>Train a new expert from every donor channel. Compare it with both originals before saving a separate implant.</p> : <p>Choose a donor and receiver with the same file format and encoding. The router, other experts and original files stay unchanged.</p>}
        <ExpertMapPanel useDonor={(slot,model)=>{
          setSource(model); setCoords(['0',String(slot),coords[2],coords[3]]); setError('');
        }}/>
        <div className="grid sm:grid-cols-2 gap-3">{picker(0,source)}{picker(1,target)}</div>
        {mismatch?<p role="alert" className="text-amber-300">Encoding mismatch. Select two BF16 or two NVFP4 models. Translation keeps the receiver format.</p>:
          d.inner&&r.inner?<div className="flex items-center gap-3 flex-wrap text-xs">
            <span>{(3*d.hidden*d.inner/1e6).toFixed(2)}M weights</span><ArrowRight size={16}/>
            <span className="text-teal-300">{(3*r.hidden*r.inner/1e6).toFixed(2)}M weights</span>
            <span>{d.inner===r.inner?'Same channel count':d.inner<r.inner?'Expand coupled channels':'Reduce coupled channels'}</span>
          </div>:<p className="text-xs">The CPU worker checks the selected projections before fitting. Keep the same container and encoding.</p>}
        {zero ? <ExpertZero source={from} target={to} args={args} {...{layer,expert,targetLayer,slot,valid,run,cancel}} worker={online}/> : <>
        <div className="grid sm:grid-cols-2 gap-3">
          <label>Method<select className={field} value={method} onChange={e=>setMethod(e.target.value)}>
            <option value="auto">Automatic refit</option><option value="learn">Whole-expert learning</option></select></label>
          <label>Evaluation goal<select className={field} value={skill} onChange={e=>setSkill(e.target.value)}>
            <option value="reasoning">Reasoning and retry</option><option value="three-d">3D creation code</option></select></label>
        </div>
        <p className="text-xs">{method==='learn'?'Learns a common subspace from all three weight matrices. Add paired traces in the worker for distillation.':'Keeps coupled gate, up and down channels together and matches the receiver’s weight scale.'} The goal labels a future benchmark. It does not establish a specialty.</p>
        {!valid && !mismatch && <p role="alert" className="text-amber-300">Check both checkpoints, layers and slots. Kimi starts at layer 1.</p>}
        {online ? <>
          <p className="text-xs">Streams the selected weights and checkpoint metadata. Downloads expire after 15 minutes.</p>
          <button className={primary+" mr-2"} disabled={!valid} onClick={()=>run('Streaming, fitting and checking the patch…',translate)}>Translate expert</button>
        </> : <div className={tile}>
          <h3 className="text-white font-medium">Create with the local worker</h3>
          <p className="my-2 text-xs">Run from the WeightLab repository with Python 3.11+ and NumPy. Use the apply command below to save a separate copy.</p>
          {valid && <code className="block text-xs text-teal-200 break-all">{command}</code>}
        </div>}
        {target==='qwen4'&&<SimulationPanel job="" busy={!!busy}/>}
        <button className={secondary} onClick={()=>input.current?.click()}>Open .moepatch</button>
        <input hidden ref={input} type="file" accept=".moepatch" onChange={e=>{
          const selected=e.target.files?.[0];e.target.value='';
          if(selected) void run('Checking patch…', async()=>setPatch(await readExpertPatch(selected)));
        }}/>
        </>}
      </fieldset> : <div className="space-y-4">
        <div className="rounded-xl bg-teal-950 p-4 text-teal-200">
          <strong>{patch.report.target.repo||patch.report.target.profile} · Layer {patch.report.target.layer} · Slot {patch.report.target.slot}</strong>
          <p className="text-xs mt-1">{patch.report.source.repo||patch.report.source.profile} · L{patch.report.source.layer} / E{patch.report.source.slot} · {patch.report.method==='learn'?'Whole-expert learning':'Automatic refit'}</p>
        </div>
        <Distribution patch={patch}/>
        {rec&&<SimulationPanel job={job} layer={patch.report.target.layer} busy={!!busy}/>}
        <p className="text-xs">Packing error measures how much the refitted weights changed when encoded. {patch.report.calibrated?'This run used paired activation traces.':'No paired activation traces were used.'} No skill gain is verified.</p>
        {job && <div className="flex flex-wrap gap-2">{['candidate.moepatch','report.json','source.moex'].map(f=>
          <a key={f} className={secondary} href={job+f} download><ArrowDownToLine size={15}/>{f}</a>)}</div>}
        {rec?<div className={tile}>
          <h3 className="text-white font-medium">Save a separate shard</h3>
          <p className="text-xs mt-2 break-all">{rec.shard} · {mib(rec.size)} · 12 patch tensors checked</p>
          <div className="flex gap-2 mt-3 flex-wrap">{[false,true].map(flag=>
            <button key={String(flag)} disabled={!!busy} className={flag?secondary:primary}
              onClick={()=>{setUndo(flag);file.current?.click();}}>{flag?'Restore from patched shard':'Select original shard'}</button>)}</div>
          <input ref={file} hidden type="file" accept=".safetensors" onChange={e=>{
            const selected=e.target.files?.[0];e.target.value='';
            if(selected) void run('Checking the shard…',()=>apply(selected));
          }}/>
          {saved && <p role="status" className="mt-3 text-teal-200">{saved}</p>}
        </div>:<div className={tile}>
          <strong>Apply with the CPU worker</strong>
          <p className="my-2 text-xs">Download the patch and use the exact receiver shard. The worker verifies the header and original bytes before writing a new copy.</p>
          <code className="block text-xs break-all">python -m weightlab_translation apply candidate.moepatch {patch.report.target.shards?.length===1&&/^[a-zA-Z0-9_][\w.-]*$/.test(patch.report.target.shards[0])?patch.report.target.shards[0]:'RECEIVER_FILE'} NEW_COPY</code>
        </div>}
        <button className={secondary} disabled={!!busy} onClick={()=>{setPatch(undefined);setJob('');setSaved('');setError('');}}>New translation</button>
      </div>}
      {busy && <p className="mt-3 text-teal-200" role="status">{busy}</p>}
      {error && <p className="text-amber-300 mt-3 break-words" role="alert">{error}</p>}
      <a href={zero?guide.replace('EXPERT-TRANSLATION','EXPERT-ZERO'):guide} target="_blank" rel="noreferrer" className="inline-block mt-4 text-xs underline text-slate-300">Setup, supported formats and verification</a>
    </div>
  </ModalDialog>;
}
