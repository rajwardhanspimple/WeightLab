import React,{useEffect,useMemo,useState} from 'react';
import {ChevronDown,ChevronLeft,ChevronRight,X} from 'lucide-react';
import {physicalStorageGroups,shortPhysicalGroupLabel,STORED_ROLE_CAPTIONS,STORED_ROLE_ORDER,StoredRole} from '../../core/storage/storageTopology';
import {TensorRecord} from '../../core/types';
import {formatBytes} from '../../core/visualization/colormaps';
import {IconButton} from '../ui';

const SHORT:Record<StoredRole,string>={Embedding:'Emb',Attention:'Att',Norm:'Nrm',Router:'Rtr',Expert:'Exp','Shared expert projection':'ShE','Shared gate':'ShG',Feedforward:'FFN',Scale:'Sc',Output:'Out',Other:'?'};
const PAGE=24;
export function PhysicalLayerGrid({modelId,tensors,selectedTensorName,selectTensor,modifiedTensorNames}:{modelId:string;tensors:TensorRecord[];selectedTensorName:string;selectTensor:(name:string)=>void;modifiedTensorNames:Set<string>}){
  const groups=useMemo(()=>physicalStorageGroups(tensors),[tensors]);
  const roles=useMemo(()=>STORED_ROLE_ORDER.filter(r=>groups.some(g=>g.byRole.has(r))),[groups]);
  const [open,setOpen]=useState(false),[active,setActive]=useState<{key:string;role:StoredRole}|null>(null),[filter,setFilter]=useState(''),[page,setPage]=useState(0);
  useEffect(()=>{setActive(null);setFilter('');setPage(0);},[modelId]);
  const activeGroup=active?groups.find(g=>g.key===active.key):undefined;
  const activeMembers=active&&activeGroup?(activeGroup.byRole.get(active.role)??[]):[];
  const matches=activeMembers.filter(t=>t.name.toLowerCase().includes(filter.trim().toLowerCase()));const pages=Math.max(1,Math.ceil(matches.length/PAGE)),safePage=Math.min(page,pages-1);
  if(!groups.length)return null;
  return <section className="shrink-0 border-b border-border-subtle" aria-label="Physical LayerGrid" data-testid="physical-layer-grid">
    <h3 className="m-0">
      <button type="button" aria-expanded={open} onClick={()=>setOpen(v=>!v)} className="w-full px-3.5 py-2 flex items-center justify-between text-xs font-medium text-[#CBD5E1] hover:bg-[#141B29] cursor-pointer">
        <span>LayerGrid · physical storage</span><span className="flex items-center gap-1 text-[10px] text-[#94A3B8]">{groups.length} groups {open?<ChevronDown className="w-3.5 h-3.5"/>:<ChevronRight className="w-3.5 h-3.5"/>}</span>
      </button>
    </h3>
    {open&&<div className="px-3 pb-2">
      <div className="text-[10px] text-[#94A3B8] pb-1" data-testid="layergrid-census">{tensors.length.toLocaleString()} stored descriptors · cells show member counts</div>
      <div className={(active?"max-h-[90px]":"max-h-[150px]")+" overflow-auto"} tabIndex={0} aria-label="Physical scope by stored role matrix">
        <div className="grid gap-[2px] min-w-full" style={{gridTemplateColumns:`42px repeat(${roles.length},minmax(24px,1fr))`}}>
          <div className="sticky top-0 bg-[#0E131D] text-[10px] text-[#94A3B8] z-10">Scope</div>
          {roles.map(r=><div key={r} title={STORED_ROLE_CAPTIONS[r]} className="sticky top-0 bg-[#0E131D] text-[9px] text-center text-[#94A3B8] z-10">{SHORT[r]}</div>)}
          {groups.map(g=><React.Fragment key={g.key}>
            <span data-testid="layergrid-row" data-group-key={g.key} title={g.label} className="text-[10px] font-mono text-[#AAB8CA] flex items-center truncate">{shortPhysicalGroupLabel(g)}</span>
            {roles.map(r=>{const list=g.byRole.get(r)??[];if(!list.length)return <span key={r} className="min-h-6 bg-[#07090E] rounded-sm"/>;
              const selected=list.some(t=>t.name===selectedTensorName),modified=list.some(t=>modifiedTensorNames.has(t.name));const expanded=active?.key===g.key&&active.role===r;
              return <button key={r} type="button" data-testid="layergrid-cell" data-group-key={g.key} data-role={r} data-member-count={list.length} aria-label={`${g.label} · ${r} · ${list.length} stored tensor${list.length===1?'':'s'}`} aria-pressed={selected} aria-expanded={list.length>1?expanded:undefined} title={`${g.label} · ${STORED_ROLE_CAPTIONS[r]} · ${list.length} tensor(s)${list.length===1?' · '+list[0].name:''}`} onClick={()=>{setFilter('');setPage(0);if(list.length===1){selectTensor(list[0].name);setActive(null);}else setActive({key:g.key,role:r});}} className={`min-h-6 min-w-6 rounded-sm text-[9px] tabular-nums text-center font-mono focus-visible:outline-2 focus-visible:outline-[#F8FAFC] cursor-pointer ${selected?'bg-[#0E7490] text-white ring-1 ring-[#22D3EE]':modified?'bg-[#92400E] text-[#FEF3C7]':expanded?'bg-[#243C4F] text-[#E2E8F0]':'bg-[#203044] hover:bg-[#36516B] text-[#E2E8F0]'}`}>{list.length}</button>;})}
          </React.Fragment>)}
        </div>
      </div>
      {activeGroup&&active&&<div className="mt-2 rounded border border-[#35516A] bg-[#0A111B] p-2 space-y-1.5" data-testid="layergrid-members" aria-label="Exact cell members">
        <div className="flex justify-between items-center gap-2 text-[11px] font-medium text-[#E2E8F0]"><span>{activeGroup.label} · {active.role} · {activeMembers.length} tensors</span><IconButton onClick={()=>setActive(null)} title="Close cell members" aria-label="Close cell members" className="text-[#94A3B8] hover:text-white"><X className="w-3.5 h-3.5" aria-hidden="true"/></IconButton></div>
        {activeMembers.length>PAGE&&<input aria-label="Filter cell members" value={filter} onChange={e=>{setFilter(e.target.value);setPage(0);}} placeholder="Filter exact member name" className="px-1.5 py-1 w-full bg-[#07090E] border border-control-border hover:border-control-border-hover rounded text-[10px] text-[#E2E8F0]"/>}
        <div className="max-h-[100px] overflow-y-auto" aria-label="Exact stored member names">
          {!matches.length&&<p className="text-[10px] text-[#94A3B8]">No matching members.</p>}
          {matches.slice(safePage*PAGE,(safePage+1)*PAGE).map(t=><button key={t.name} type="button" data-testid="layergrid-member" data-tensor-name={t.name} aria-label={`Select exact tensor ${t.name}`} aria-pressed={t.name===selectedTensorName} title={`${t.name} · ${t.dtype} · [${t.logicalShape.join('×')}] · ${formatBytes(t.byteLength)}`} onClick={()=>selectTensor(t.name)} className={`w-full min-h-6 flex items-center text-left py-1 px-1 text-[10px] leading-tight font-mono break-all rounded cursor-pointer ${selectedTensorName===t.name?'bg-[#12334A] text-[#67E8F9]':'text-[#CBD5E1] hover:bg-[#17263A]'}`}>{t.name}</button>)}
        </div>
        {pages>1&&<div className="flex items-center justify-between text-[10px] text-[#CBD5E1]"><IconButton aria-label="Previous member page" disabled={safePage===0} onClick={()=>setPage(safePage-1)} className="text-[#67E8F9] hover:text-[#A5F3FC]"><ChevronLeft size={16} aria-hidden="true"/></IconButton><span>{safePage*PAGE+1}–{Math.min(matches.length,(safePage+1)*PAGE)} / {matches.length}</span><IconButton aria-label="Next member page" disabled={safePage+1>=pages} onClick={()=>setPage(safePage+1)} className="text-[#67E8F9] hover:text-[#A5F3FC]"><ChevronRight size={16} aria-hidden="true"/></IconButton></div>}
      </div>}
    </div>}
  </section>;
}
