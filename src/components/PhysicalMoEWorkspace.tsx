import {useMemo,useState,useRef} from 'react';
import {buildPhysicalMoEIndex,type PhysicalMoEIndex,type PhysicalMoERow} from '../core/physicalMoEInventory';
import type {UnifiedModel} from '../core/types';
import {formatBytes} from '../core/colormaps';
const ROLE=['gate','up','down','router'] as const;
const fmt=(x:number)=>x.toLocaleString('en-US');
const roleLabel=(r:string)=>({shared_gate_projection:'Shared gate projection',shared_up:'Shared up projection',shared_down:'Shared down projection',shared_router_gate:'Shared mixing gate'}[r]??r);
function PhysicalMoEWorkspace({index:moeIndex,name,openOther}:{index:PhysicalMoEIndex;name:string;openOther:()=>void}){
 const [layer,setLayer]=useState(moeIndex.layers[0].ordinal),[slot,setSlot]=useState(0),[picked,pick]=useState<string>('gate'),[copyStatus,setCopyStatus]=useState('');
 const current=moeIndex.getLayerSummary(layer)??moeIndex.layers[0],slotIndex=Math.min(slot,current.slots-1);
 const layerRows=useMemo(()=>moeIndex.getLayerRows(current.ordinal),[moeIndex,current.ordinal]);
 const slotMap=useMemo(()=>{const result=new Map<number,Set<string>>();for(let i=0;i<layerRows.length;i++){const r=layerRows[i];if(r.slot===null)continue;let k=result.get(r.slot);if(!k){k=new Set<string>();result.set(r.slot,k);}k.add(r.role);}return result;},[layerRows]);
 const rows=useMemo(()=>moeIndex.getSlotRows(current.ordinal,slotIndex),[moeIndex,current.ordinal,slotIndex]);
 const selected=rows.find(r=>r.role===picked)??rows.find(r=>r.slot===slotIndex);
 const from=Math.floor(slotIndex/64)*64,to=Math.min(current.slots,from+64),allLayers=moeIndex.layers;
 async function copy(){
  setCopyStatus('Preparing descriptor receipt…');
  await new Promise<void>(resolve=>setTimeout(resolve,0));
  const inventory=moeIndex.toInventory();
  const value={...inventory,sourceFile:name,selectedLayer:current.ordinal,selectedSlot:slotIndex};
  try{await navigator.clipboard.writeText(JSON.stringify(value,null,2));setCopyStatus('Descriptor receipt copied');}catch{setCopyStatus('Clipboard not available');}
 }
 const selectRow=(r:PhysicalMoERow)=>pick(r.role);
 return <div role="region" aria-label="Physical MoE Atlas" className="flex-1 min-w-0 overflow-y-auto bg-[#07090e] text-slate-200 p-4" data-testid="physical-moe-inventory">
  <div className="max-w-5xl mx-auto grid gap-4">
   <header className="border border-[#223745] rounded-xl bg-[#101823] p-4">
    <div className="flex flex-wrap items-start justify-between gap-3"><div className="min-w-0"><p className="text-[11px] uppercase tracking-[.2em] text-teal-300 font-semibold">Physical expert storage atlas</p><h1 className="text-xl font-semibold break-all mt-1">{name}</h1></div><button type="button" onClick={openOther} className="px-3 py-2 border rounded-md border-slate-600 text-xs">Open other file</button></div>
    <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mt-4 font-mono text-xs">
     <div className="bg-slate-900 rounded p-2"><span className="text-slate-400">Layer descriptors</span><b className="block text-lg">{allLayers.length}</b></div>
     <div className="bg-slate-900 rounded p-2"><span className="text-slate-400">Exact ranges</span><b className="block text-lg">{fmt(moeIndex.totalRows)}</b></div>
     <div className="bg-slate-900 rounded p-2"><span className="text-slate-400">Gate/up/down sets</span><b className="block text-lg">{fmt(moeIndex.completeProjectionSlots)}</b></div>
     <div className="bg-slate-900 rounded p-2"><span className="text-slate-400">Runtime top-K</span><b className="block text-base text-amber-300">Unknown</b></div>
    </div>
    <p className="text-xs leading-relaxed text-slate-300 mt-3">Original descriptor ranges only. Payload verification, token routing, expert scores, model completeness and edit compatibility are not established by this atlas.</p>
    <p className="text-xs mt-2 border-l-2 border-amber-400 pl-3 text-amber-200">Read-only original descriptor inventory. No whole-slot edits, target binding, or export authority is granted here.</p>
    <div className="flex flex-wrap gap-2 mt-3"><button type="button" onClick={()=>void copy()} className="px-3 py-2 border border-teal-700 rounded-md text-teal-300 text-xs">Copy descriptor receipt</button><span role="status" className="self-center text-xs text-teal-200">{copyStatus}</span></div>
   </header>
   <section className="border border-slate-700 rounded-xl p-4 bg-[#0d1520]">
    <div className="flex flex-wrap justify-between gap-3 items-end"><label className="text-xs text-slate-300">Physical layer<select aria-label="Physical MoE layer" value={current.ordinal} onChange={e=>{setLayer(+e.target.value);setSlot(0);pick('gate');}} className="block bg-slate-900 border border-slate-600 rounded p-2 mt-1 text-white min-w-24">{allLayers.map(l=><option key={l.ordinal} value={l.ordinal}>Layer {l.ordinal}</option>)}</select></label>
    <div className="text-xs text-slate-300">Slots: {current.extent==='observed-lower-bound'?'at least ':current.extent==='conflicting-descriptors'?'conflicting extent, observed ':''}<b>{current.slots}</b><br/>Complete gate/up/down: {current.completeProjectionSlots} · with router: {current.completeWithRouterSlots}</div>
    <label className="text-xs text-slate-300">Expert slot<input aria-label="Physical expert slot" type="number" min={0} max={current.slots-1} value={slotIndex} onChange={e=>{const n=e.target.valueAsNumber;if(Number.isInteger(n)&&n>=0&&n<current.slots){setSlot(n);pick('gate')}}} className="block w-24 bg-slate-900 border border-slate-600 rounded p-2 mt-1 text-white"/></label></div>
    <div className="mt-3 flex flex-wrap items-center gap-2 text-[11px]"><button type="button" disabled={from===0} onClick={()=>setSlot(from-64)} className="border border-slate-600 rounded py-1 px-2 disabled:opacity-30">Previous 64</button><span>{from}–{to-1}</span><button type="button" disabled={to===current.slots} onClick={()=>setSlot(to)} className="border border-slate-600 rounded py-1 px-2 disabled:opacity-30">Next 64</button><span className="ml-auto">4 stripes: gate · up · down · router</span></div>
    <div className="grid grid-cols-8 sm:grid-cols-16 gap-1.5 mt-3" aria-label="Physical slot role coverage">
      {Array.from({length:to-from},(_,i)=>{const e=i+from,present=slotMap.get(e)??new Set<string>(),title='Expert '+e+': '+ROLE.map(r=>r+' '+(present.has(r)?'descriptor present':'unestablished')).join(', ');return <button type="button" key={e} title={title} aria-label={title} aria-pressed={e===slotIndex} onClick={()=>{setSlot(e);pick('gate')}} className={'min-w-0 rounded border p-1.5 text-[10px] font-mono '+(e===slotIndex?'border-teal-200 ring-1 ring-teal-400 bg-slate-700':'border-slate-700 bg-slate-900')}><span className="block">{e}</span><span className="grid grid-cols-4 gap-px mt-1">{ROLE.map(r=><span key={r} className={'h-2 rounded-sm '+(present.has(r)?'bg-teal-400':'bg-[#293546] border border-[#66788b]')}/>)}</span></button>})}
    </div>
   </section>
   <section className="border border-slate-700 rounded-xl p-4 bg-[#101823]">
    <h2 className="font-semibold text-base">Layer {current.ordinal} · Expert {slotIndex}</h2>
    <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mt-3">{ROLE.map(role=>{const r=rows.find(x=>x.role===role);return <button type="button" key={role} aria-label={role+' physical range'+(r?'':' unavailable')} aria-pressed={selected?.role===role} disabled={!r} onClick={()=>r&&selectRow(r)} className={'text-left p-3 border rounded-lg '+(selected?.role===role?'border-teal-400 bg-teal-950':r?'border-slate-600 bg-slate-900':'border-slate-800 bg-slate-900/40 text-text-muted')}><span className="uppercase text-[11px] font-mono">{role}</span><span className="block text-sm mt-1">{r?formatBytes(r.byteLength):'Unestablished'}</span><span className="text-[10px]">{r?r.shape.join(' × '):'No local descriptor range'}</span></button>})}</div>
    {rows.some(r=>r.slot===null)&&<div className="mt-3 flex flex-wrap gap-2">{rows.filter(r=>r.slot===null).map(r=><button type="button" key={r.role} aria-pressed={selected?.role===r.role} onClick={()=>selectRow(r)} className="border border-purple-500/60 rounded px-2 py-1.5 text-purple-200 text-xs">{roleLabel(r.role)}</button>)}</div>}
    {selected&&<dl className="text-xs mt-3 space-y-2 border-t border-slate-700 pt-3 font-mono" data-testid="physical-expert-range-detail">
      <dt className="text-slate-400">Original tensor descriptor</dt><dd className="select-text break-all" data-testid="physical-expert-tensor-name">{selected.name}</dd>
      <dt className="text-slate-400">Source file</dt><dd className="select-text break-all">{selected.source}</dd>
      <dt className="text-slate-400">Physical shape / storage dtype</dt><dd>{selected.shape.join(' × ')} · {selected.dtype}</dd>
      <dt className="text-slate-400">Absolute file byte address</dt><dd className="break-all" data-testid="physical-expert-byte-address">{selected.address.kind==='contiguous'?'['+fmt(selected.byteStart)+', '+fmt(selected.byteStart+selected.byteLength)+')':fmt(selected.byteStart)+' + j × '+fmt(selected.address.strideBytes)+'; j=0…'+fmt(selected.address.wordCount-1)+'; '+selected.address.wordBytes+' bytes each (strided)'}</dd>
      <dd className="text-slate-400">Read-only original tensor identity and descriptor range.</dd>
    </dl>}
    {!selected&&<p className="text-xs text-amber-300 mt-3">No local stored range for this expert. Other shards and missing descriptors are unknown here.</p>}
   </section>
   <details className="text-xs text-slate-300 p-3 border border-slate-700 rounded-lg"><summary className="cursor-pointer">Evidence limits and supported workflows</summary><ul className="list-disc ml-4 mt-2 space-y-1">{moeIndex.limitations.map(v=><li key={v}>{v}</li>)}</ul></details>
  </div>
 </div>;
}

/** Fresh read-only local entry. No model operation, patch, writer, legacy export or activation metric is invoked here. */
export function LocalPhysicalMoEEntry({model,onOpenFiles,onReturn}:{model:UnifiedModel;onOpenFiles:(files:FileList)=>void;onReturn:()=>void}){
 const input=useRef<HTMLInputElement>(null),moeIndex=useMemo(()=>buildPhysicalMoEIndex(model),[model]);
 return <div className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
  <input ref={input} type="file" multiple accept=".safetensors,.gguf" className="hidden" onChange={e=>{if(e.target.files?.length)onOpenFiles(e.target.files);e.target.value='';}}/>
  {moeIndex?<PhysicalMoEWorkspace key={model.id} name={model.fileName} index={moeIndex} openOther={()=>input.current?.click()}/>:<section className="flex-1 min-w-0 overflow-auto bg-[#07090e] p-5 text-slate-200"><div className="max-w-2xl mx-auto border border-slate-700 rounded-xl p-5 bg-slate-900"><p className="text-teal-300 uppercase tracking-[.14em] text-xs">Read-only local source</p><h1 className="font-semibold text-xl mt-2 break-all">{model.fileName}</h1><p className="mt-3 text-sm text-slate-300">No recognized routed expert descriptor inventory for this source. This does not establish that the model is dense. Unknown layouts and absent ranges remain unknown. No model execution, synthetic router score, or edit authority is inferred.</p><div className="flex flex-wrap gap-2 mt-4"><button type="button" onClick={()=>input.current?.click()} className="border border-teal-600 rounded px-3 py-2 text-xs text-teal-200">Open local model</button><button type="button" onClick={onReturn} className="border border-slate-600 rounded px-3 py-2 text-xs">Return to Studio</button></div></div></section>}
 </div>;
}
