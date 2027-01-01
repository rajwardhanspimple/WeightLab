import {useState} from 'react';
import olmo from '../../data/expert-maps/olmoe.json';
import qwen from '../../data/expert-maps/qwen4.json';
import {readExpertMap, routingPlan, type ExpertMap} from '../../engines/experts/expertMap';
import {models} from '../../engines/translation/endpoints';

const percent=(x:number)=>(x*100).toFixed(1)+'%';
const tile='rounded-lg border border-slate-700 bg-slate-900 p-3';
const action='rounded-lg border border-slate-600 px-3 py-2 text-slate-100 hover:bg-slate-800';

export default function ExpertMapPanel({useDonor}:{useDonor:(slot:number,model:"qwen4"|"olmoe")=>void}) {
  const [local,setLocal]=useState<ExpertMap>();
  const [index,setIndex]=useState(0);
  const [group,setGroup]=useState(0);
  const [error,setError]=useState('');
  const report:ExpertMap=[olmo,qwen,local][index]!;
  const match=(['olmoe','qwen4'] as const).find(k=>report.model===models[k].repo&&
    report.revision===models[k].rev&&report.width===models[k].experts&&report.layer===0&&report.top===8);
  const current=report.groups[group];
  const plan=index===0?olmo.masking:index===1?qwen.masking:routingPlan(report);
  function select(i:number) { setError(''); setIndex(i); setGroup(0); }
  return <details className={tile}>
    <summary className="cursor-pointer font-semibold text-teal-300">Expert map · Explore routing by subject</summary>
    <div className="mt-3 space-y-3 text-sm">
      <label className="block">Experiment
        <select className="block w-full mt-1 rounded-lg bg-slate-950 p-2 text-white" value={index} onChange={e=>select(+e.target.value)}>
          <option value={0}>OLMoE · Question subjects</option>
          <option value={1}>Qwen4 · Token patterns</option>
          {local&&<option value={2}>Imported report</option>}
        </select>
      </label>
      <p style={{overflowWrap:"anywhere"}}>{report.model} · {report.revision.slice(0,8)} · Layer {report.layer} · Top {report.top} of {report.width}</p>
      <p>{report.train} training inputs · {report.holdout} held out. {index===0?'MMLU question text only.':index===1?'One ASCII token per input.':'Check the source of imported data independently.'}</p>
      <p>Balanced accuracy predicting labels from routes</p>
      {([['Neural',report.balancedAccuracy],['Nearest mean',report.baselineAccuracy],['Shuffled labels',report.nullAccuracy]] as const).map(([name,x])=>
        <div className="flex items-center gap-2 text-xs" key={name}>
          <span className="w-24">{name}</span>
          <div className="flex-1 rounded bg-slate-950"><div className="rounded" style={{height:8,backgroundColor:name==="Neural"?"#2dd4bf":"#94a3b8",width:percent(x)}}/></div>
          <span className="text-white">{percent(x)}</span>
        </div>)}
      {plan&&<details className={tile}>
        <summary className="cursor-pointer text-teal-300">Which slots matter most?</summary>
        <p className="mt-2">We hid half the slots from the classifier. Keeping the most influential
          slots gave {percent(plan.neural)} balanced accuracy. Keeping the busiest gave {percent(plan.traffic)}.</p>
        <p className="my-2 text-xs">{plan.supported?'Neural ranking retained more label information.':'No clear advantage for neural ranking.'} This tests the classifier only. No model weights were pruned.</p>
        <p>Top slots by average contribution to label scores</p>
        {plan.priority.slice(0,5).map(s=><p key={s.slot} className="text-xs mt-1">
          Expert {s.slot} · {s.influence.toFixed(3)} logit units · {percent(s.traffic)} traffic
        </p>)}
      </details>}
      <label className="block">Routing label
        <select className="block w-full mt-1 rounded-lg bg-slate-950 p-2 text-white" value={group} onChange={e=>setGroup(+e.target.value)}>
          {report.groups.map((g,i)=><option key={g.label} value={i}>{g.label.replaceAll('_',' ')}</option>)}
        </select>
      </label>
      <p>{current.correct} of {current.holdout} labels identified. Each rate shows how often a token selects a slot, averaged per input.</p>
      {current.slots.map(s=><div key={s.slot} className={tile}>
        <strong className={s.supported?'text-teal-300':'text-slate-300'}>Expert {s.slot} · {s.supported?'Association supported':'Inconclusive'}</strong>
        <p>{percent(s.rate)} in this group vs {percent(s.control)} in others</p>
        <p className="text-xs">{s.support}/{current.holdout} inputs used it · Adjusted p {s.adjustedP.toFixed(3)} · Classifier drop {(100*s.readoutDrop).toFixed(1)} pp</p>
        {s.supported && match &&
          <button className={action+' mt-2'} onClick={e=>{useDonor(s.slot,match);e.currentTarget.closest('details')!.open=false;}}>Use expert {s.slot} as donor</button>}
      </div>)}
      {!current.slots.length&&<p>Too few observations to shortlist an expert.</p>}
      <p className="text-xs">The drop measures what the classifier loses when this slot’s signal is replaced by its training average. Routing can reflect wording or length. A skill claim needs independent answer tests.</p>
      <label className="block">Import an expert map or labelled replay
        <input type="file" accept="application/json,.json" className="block w-full mt-1" onChange={async e=>{
          const file=e.target.files?.[0]; e.target.value='';
          if(!file) return;
          try {
            if(file.size>1024*1024) throw Error('Report exceeds 1 MiB.');
            setLocal(readExpertMap(JSON.parse(await file.text()))); select(2);
          } catch (err) {setError(err instanceof Error?err.message:'Cannot read report.');}
        }}/>
      </label>
      {error&&<p role="alert" className="text-amber-300">{error}</p>}
      <a className="underline text-teal-300" href="https://github.com/rajwardhanspimple/WeightLab/blob/main/docs/EXPERT-MAP.md" target="_blank" rel="noreferrer">Run a probe and extract native experts</a>
    </div>
  </details>;
}
