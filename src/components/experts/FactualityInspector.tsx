import {useEffect, useRef, useState} from 'react';
import {X} from 'lucide-react';
import {ModalDialog} from '../ui/ModalDialog';
import {type WeightLabStore} from '../../state/useWeightLabStore';
import {getMatrixDims} from '../../core/types';
import {previewWeight, readEvidence, scanWeights, type Evidence, type Scan} from '../../engines/factuality';
import {sha256Hex} from '../../core/weightMath';
import recorded from '../../data/qwen-factuality.json';

const button='rounded-lg border border-slate-600 px-3 py-2 text-sm text-slate-100 hover:bg-slate-800 disabled:opacity-50';
const active='rounded-lg bg-teal-400 px-4 py-2 font-semibold text-sm text-text-inverse hover:brightness-125 disabled:opacity-50';
const tile='rounded-xl border border-slate-700 bg-slate-900 p-4';
type Props={store:WeightLabStore;onClose:()=>void};
const percent=(n:number)=>(100*n).toFixed(1)+'%';
const run='https://github.com/rajwardhanspimple/WeightLab/actions/runs/52803306725';

function Weights({store,onClose}:Props) {
  const {activeTensor:t, activeFloats:values,selectedRegion:{outerIndex},selectedCell:cell}=store;
  const {rows,cols}=getMatrixDims(t?.logicalShape??[]);
  const [scan,setScan]=useState<Scan>();
  const [error,setError]=useState('');
  const [gain,setGain]=useState(1);
  const dtype=t?store.getResolvedDtype(t.name):'';
  const complete=!!t&&!t.wmapTile&&!t.isRawOnly&&!store.windowedTensors.has(t.name)&&values.length===t.elementCount;
  useEffect(()=>{
    const ctrl=new AbortController();
    setScan(undefined);setError('');
    if(complete) scanWeights(values,rows,cols,outerIndex,ctrl.signal).then(s=>{
      if(!ctrl.signal.aborted)setScan(s);
    }).catch(e=>{if(!ctrl.signal.aborted)setError(e.message);});
    return ()=>ctrl.abort();
  },[values,rows,cols,outerIndex,complete]);
  if(!t||!complete)return <p>Select a fully loaded numeric tensor. Partial previews and pooled snapshots are excluded.</p>;
  if(!scan)return <p role="status">{error||'Scanning this slice…'}</p>;
  const value=values[outerIndex*rows*cols+cell.row*cols+cell.col];
  const next=previewWeight(value,gain,dtype);
  const editable=store.model&&!store.model.isReadOnly&&next!==null&&!scan.invalid&&
    store.getResolvedRawBytes(t.name).length>=t.elementCount*(dtype==='F32'?4:2);
  return <>
    <div className={tile}>
      <strong className="text-white break-all">{t.name}</strong>
      <p className="text-xs my-2">Slice {outerIndex} · {scan.count.toLocaleString()} values · RMS {scan.rms.toPrecision(4)} · {scan.invalid} nonfinite</p>
      <p>Largest magnitudes · {percent(scan.energyShare)} of squared weight energy</p>
      <div className="grid sm:grid-cols-2 gap-2 mt-2">
        {scan.peaks.map(p=><button key={p.row+'-'+p.col} className={button} onClick={()=>{
          store.setSelectedCell({row:p.row,col:p.col});setGain(1);
        }} aria-pressed={cell.row===p.row&&cell.col===p.col}>
          <span className="flex justify-between gap-2"><span>R{p.row} C{p.col}</span>
            <span className="text-teal-200">{p.value.toPrecision(5)}</span></span>
          <span className="block mt-1" style={{height:3,width:percent(Math.abs(p.value/scan.peaks[0].value)),
            background:p.value<0?'#a8a3fa':'#5eead4'}}/>
        </button>)}
      </div>
      <p className="text-xs mt-3">Select a point to locate it. These are numerical outliers. A large weight alone cannot identify a hallucination.</p>
    </div>
    {editable&&next!==null?<div className={tile}>
      <strong className="text-white">Manual experiment · row {cell.row}, column {cell.col}</strong>
      <p>Preview one {dtype} weight at {gain.toFixed(2)}×</p>
      <input aria-label="Weight multiplier" className="w-full" type="range" min=".8" max="1.2" step=".01"
        value={gain} onChange={e=>setGain(e.target.valueAsNumber)}/>
      <p className="text-teal-200 break-words">{value} → {next}</p>
      <p className="my-2 text-xs">This edit has no measured answer results. Undo restores the previous value.</p>
      <button className={button} disabled={Object.is(value,next)}
        onClick={()=>{store.editSingleCellFloat(cell.row,cell.col,next);onClose();}}>Apply to working copy</button>
    </div>:<p>Preview only. Manual trials require finite writable F32, F16 or BF16 values.</p>}
  </>;
}

function Trial({data:r,store,onClose}:Props&{data:Evidence}) {
  const [layer,setLayer]=useState(r.intervention.layer);
  const [matches,setMatches]=useState(false);
  const i=r.intervention, selected=r.channels.find(c=>c.layer===layer)!;
  const peak=Math.max(1e-12,...r.channels.map(c=>Math.abs(c.contrast)));
  const t=store.activeTensor;
  useEffect(()=>{
    let live=true;
    setMatches(false);
    if(t?.name===i.tensor&&t.logicalShape.join(',')===i.shape.join(',')&&
       store.getResolvedDtype(t.name)===i.dtype&&!store.windowedTensors.has(t.name)) {
      sha256Hex(store.getResolvedRawBytes(t.name)).then(hash=>{
        if(live)setMatches(hash===i.tensorSha256);
      }).catch(()=>{});
    }
    return ()=>{live=false;};
  },[i,t,store.getResolvedDtype,store.getResolvedRawBytes,store.windowedTensors]);
  const points=[...r.channels].sort((a,b)=>a.layer-b.layer);
  return <>
    <div className={tile}>
      <div className="flex items-center justify-between flex-wrap gap-2">
        <strong className="text-white break-all">{r.model}</strong>
        <span className="text-xs">{r===recorded?'TruthfulQA · recorded run':r.dataset} · {r.before.count} held out</span>
      </div>
      <div style={{overflowX:'auto'}}>
        <table className="w-full text-xs my-2" style={{textAlign:'right',fontVariantNumeric:'tabular-nums',lineHeight:2}}>
          <thead><tr><th style={{textAlign:'left'}}>Trial</th><th>Correct</th><th>Wrong ≥80%</th><th>Brier ↓</th></tr></thead>
          <tbody>{([['Original',r.before],['Column edit',r.after],['Calibrated',r.calibrated]] as const).map(([name,v])=>
            <tr key={name}><td style={{textAlign:'left'}}>{name}</td><td>{v.correct}/{v.count}</td>
              <td>{v.confidentErrors}</td><td className="text-teal-200">{v.brier.toFixed(5)}</td></tr>)}</tbody>
        </table>
      </div>
      <p className={r.blocks.length?'text-amber-300':'text-teal-300'}>
        {r.blocks.length?'Keep original · '+r.blocks.join(' · '):'Replicate before adopting this edit'}</p>
      <p className="text-xs mt-2">Layer {i.layer} · column {i.column} × {i.gain}. Fixed {r.fixed} answers, broke {r.broken}.
        Calibration divides the original logits by {r.temperature}. It changes confidence only. Lower Brier means smaller probability errors.</p>
    </div>
    <div className={tile}>
      <strong className="text-white">Channels associated with wrong answers</strong>
      <p className="text-xs mt-1">One MLP channel per layer, ranked by the difference in output contribution on {r.calibrationErrors} wrong and {r.calibrationCount-r.calibrationErrors} correct calibration answers. Select a layer to inspect.</p>
      <div className="flex items-end my-2" style={{height:88,gap:2,overflowX:'auto'}}>
        {points.map(c=><button key={c.layer} title={'Layer '+c.layer+' · channel '+c.column}
          aria-label={'Layer '+c.layer} aria-pressed={layer===c.layer} onClick={()=>setLayer(c.layer)}
          style={{flex:1,minWidth:6,height:Math.max(6,84*Math.abs(c.contrast)/peak),
            borderRadius:'3px 3px 0 0',background:c.layer===layer?'#5eead4':c.layer===i.layer?'#ffbd75':'#737ca6'}}/>)}
      </div>
      <div className="flex flex-wrap justify-between gap-2 text-xs">
        <strong className="text-teal-200">Layer {layer} · column {selected.column}</strong>
        <span>{layer===i.layer&&selected.column===i.column?'Tested column':'Association only'} · peak row {selected.peakRow}</span>
      </div>
      <p className="text-xs mt-2">Mean contribution norm · wrong {selected.onError.toPrecision(4)} · correct {selected.onCorrect.toPrecision(4)}</p>
      <p className="text-xs break-all">{selected.tensor}</p>
      {matches&&layer===i.layer&&selected.column===i.column?<button className={button} onClick={()=>{
        store.setSelectedCell({row:selected.peakRow,col:i.column});onClose();
      }}>Locate in matching tensor</button>:<p className="text-xs mt-2">This report is separate from the active weights. Load the exact tested tensor to locate the edit.</p>}
    </div>
    <p className="text-xs">Confidence is conditional on two answer choices. This does not measure open-ended hallucinations or prove that a channel causes an error.</p>
    <details><summary className="cursor-pointer">Review individual errors and source</summary>
      {r.errorRisk&&<div className="text-xs mt-2">
        <strong>Review the riskiest quarter</strong>
        <p>Of {r.errorRisk.reviewCount} answers flagged for review, the selected predictor caught {r.errorRisk.selectedHits} errors.
          Confidence alone caught {r.errorRisk.baselineHits}. Neural weight {percent(r.errorRisk.neuralWeight)}.</p>
        <p>Error probability loss, lower is better · Neural {r.errorRisk.neuralBrier.toFixed(4)} ·
          Confidence {r.errorRisk.baselineBrier.toFixed(4)} · Selected {r.errorRisk.selectedBrier.toFixed(4)}</p>
      </div>}
      <div className="text-xs mt-2">{r.errors.map(e=><p key={e.index}>Case {e.index} · {e.correct?'correct':'wrong'} {percent(e.confidence)} → {e.afterCorrect?'correct':'wrong'} {percent(e.afterConfidence)}</p>)}</div>
      <p className="text-xs break-all mt-2">Model SHA-256 · {r.modelSha256}</p>
      {r===recorded&&<a className="text-teal-200 underline" href={run} target="_blank" rel="noreferrer">GitHub Actions run</a>}
    </details>
  </>;
}

export default function FactualityInspector({store,onClose}:Props) {
  const [report,setReport]=useState<Evidence>(recorded);
  const [scan,setScan]=useState(false);
  const [error,setError]=useState('');
  const input=useRef<HTMLInputElement>(null);
  return <ModalDialog isOpen onClose={onClose} ariaLabel="Factuality inspector" className="w-[min(42rem,calc(100vw-2rem))]">
    <div className="bg-slate-950 border border-slate-700 rounded-xl p-5 text-sm text-slate-300 max-h-[calc(100vh-2rem)] overflow-auto leading-relaxed space-y-4">
      <div className="flex justify-between items-center gap-2">
        <h2 className="text-2xl font-semibold text-white">Factuality inspector</h2>
        <button className={button} aria-label="Close inspector" onClick={onClose}><X size={17}/></button>
      </div>
      <div className="flex flex-wrap gap-2">
        <button className={scan?button:active} onClick={()=>setScan(false)}>Answer trials</button>
        <button className={scan?active:button} onClick={()=>setScan(true)}>Current weights</button>
        <button className={button} onClick={()=>input.current?.click()}>Open report</button>
        {report!==recorded&&<button className={button} onClick={()=>{setReport(recorded);setScan(false);setError('');}}>Qwen run</button>}
        <input ref={input} hidden type="file" accept=".json" onChange={async e=>{
          const file=e.target.files?.[0];e.target.value='';
          if(!file)return;
          try{
            if(file.size>1048576)throw Error('Maximum report size is 1 MiB.');
            setReport(readEvidence(JSON.parse(await file.text())));setScan(false);setError('');
          }catch{setError('Choose a valid factuality.json report under 1 MiB.');}
        }}/>
      </div>
      {error&&<p role="alert" className="text-amber-300">{error}</p>}
      {scan?<Weights store={store} onClose={onClose}/>:<Trial key={report.modelSha256+report.datasetSha256+report.intervention.layer} store={store} onClose={onClose} data={report}/>}
      <a className="inline-block text-xs underline text-teal-200" target="_blank" rel="noreferrer"
        href="https://github.com/rajwardhanspimple/WeightLab/blob/main/docs/WEIGHT-SPACE.md">Run your own trial and read the research</a>
    </div>
  </ModalDialog>;
}
