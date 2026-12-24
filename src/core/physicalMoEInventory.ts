import type {TensorRecord, UnifiedModel} from './types';
import {getDtypeSpecForName} from './quantCodecs';

export type PhysicalMoERole='gate'|'up'|'down'|'router'|'shared_gate_projection'|'shared_up'|'shared_down'|'shared_router_gate';
export interface PhysicalExpertAddress {
  kind:'contiguous'|'strided';
  firstByte:number; // relative to the physical tensor, not a guessed contiguous extent
  byteLength:number; // total selected bytes; for strided rows not an interval length
  shape:number[];
  strideBytes:number;
  wordBytes:number;
  wordCount:number;
}
export interface PhysicalMoERow {
 layer:number;slot:number|null;role:PhysicalMoERole;
 source:string;name:string;dtype:string;shape:number[];
 byteStart:number;byteLength:number;address:PhysicalExpertAddress;
}
export interface PhysicalMoELayer {
 ordinal:number;slots:number;extent:'exact-descriptor-axis'|'observed-lower-bound'|'conflicting-descriptors';
 rows:PhysicalMoERow[];completeProjectionSlots:number;completeWithRouterSlots:number;
 conflicting:boolean;
}
export interface PhysicalMoEInventory {layers:PhysicalMoELayer[];rows:PhysicalMoERow[];requiresReadOnly:true;canEdit:false;limitations:string[];topK:null;schema:'weightlab.browser-physical-moe/1'}
const scalarDtypes=new Set(['F32','F16','BF16','F64','I8','U8','I16','U16','I32','U32','I64','U64','BOOL','F8_E4M3','F8_E5M2']);
function exactGeometry(t:TensorRecord):{block:number,bytes:number,elements:number}|null{
 const dt=t.dtype.toUpperCase(),s=getDtypeSpecForName(dt),d=t.logicalShape;
 if(!d.length||d.some(n=>!Number.isSafeInteger(n)||n<=0)||!Number.isSafeInteger(t.byteOffset)||t.byteOffset<0||!Number.isSafeInteger(t.byteLength)||t.byteLength<=0||!Number.isSafeInteger(t.byteOffset+t.byteLength)||s.blockElements<=0||s.bytesPerBlock<=0||(!scalarDtypes.has(dt)&&s.id<0))return null;
 const elements=d.reduce((a,b)=>a*b,1);
 if(!Number.isSafeInteger(elements)||elements!==t.elementCount||elements%s.blockElements!==0||elements/s.blockElements*s.bytesPerBlock!==t.byteLength)return null;
 return {block:s.blockElements,bytes:s.bytesPerBlock,elements};
}
function contiguous(t:TensorRecord,shape:number[],firstElem:number):PhysicalExpertAddress|null{
 const g=exactGeometry(t);if(!g)return null;
 const n=shape.reduce((a,b)=>a*b,1);
 if(!Number.isSafeInteger(n)||n<=0||!Number.isSafeInteger(firstElem)||firstElem<0||firstElem+n>g.elements||firstElem%g.block!==0||n%g.block!==0)return null;
 return {kind:'contiguous',firstByte:firstElem/g.block*g.bytes,byteLength:n/g.block*g.bytes,shape,strideBytes:g.bytes,wordBytes:g.bytes,wordCount:n/g.block};
}
/** Explicit expert axis. Square routers default to rows only for a declared known layout; generic unknown orientation must not call this. */
export function physicalExpertAddress(t:TensorRecord,slot:number,expertCount:number,axis:0|1=0):PhysicalExpertAddress|null{
 const g=exactGeometry(t),d=t.logicalShape;
 if(!g||!Number.isSafeInteger(slot)||!Number.isSafeInteger(expertCount)||slot<0||slot>=expertCount||expertCount<1||d[axis]!==expertCount||d.length<2||d.length>3||axis===1&&d.length!==2)return null;
 if(axis===0){const n=g.elements/expertCount;return contiguous(t,d.slice(1),slot*n);}
 if(g.block!==1)return null;
 return {kind:'strided',firstByte:slot*g.bytes,byteLength:d[0]*g.bytes,shape:[d[0]],strideBytes:d[1]*g.bytes,wordBytes:g.bytes,wordCount:d[0]};
}

type Parsed={layer:number;role:PhysicalMoERole|'fused';mode:'packed'|'split'|'router'|'shared';layout:'granite'|'qwen'|'split'|'gguf'|'generic';slot?:number;rowRouter?:boolean};
function parseName(t:TensorRecord):Parsed|null{
 let m=/^model\.layers\.(\d+)\.block_sparse_moe\.(input_linear|output_linear|router\.layer)\.weight$/.exec(t.name);
 if(m)return {layer:+m[1],role:m[2]==='input_linear'?'fused':m[2]==='output_linear'?'down':'router',mode:m[2]==='router.layer'?'router':'packed',layout:'granite',rowRouter:true};
 m=/^model\.language_model\.layers\.(\d+)\.mlp\.(experts\.gate_up_proj|experts\.gate_proj|experts\.up_proj|experts\.down_proj|gate\.weight|shared_expert\.(?:gate|up|down)_proj\.weight|shared_expert_gate\.weight)$/.exec(t.name);
 if(m){const n=m[2],role=n==='experts.gate_up_proj'?'fused':n==='experts.gate_proj'?'gate':n==='experts.up_proj'?'up':n==='experts.down_proj'?'down':n==='gate.weight'?'router':n==='shared_expert_gate.weight'?'shared_router_gate':n.includes('gate_proj')?'shared_gate_projection':n.includes('up_proj')?'shared_up':'shared_down';return {layer:+m[1],role,mode:role==='router'?'router':role.startsWith('shared_')?'shared':'packed',layout:'qwen',rowRouter:false};}
 m=/^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$/.exec(t.name);
 if(m)return {layer:+m[1],slot:+m[2],role:(['gate_proj','w1'].includes(m[3])?'gate':['up_proj','w3'].includes(m[3])?'up':'down'),mode:'split',layout:'split'};
 m=/^(?:model\.)?layers\.(\d+)\.(?:mlp|block_sparse_moe)\.(gate|router)\.weight$/.exec(t.name);
 if(m)return {layer:+m[1],role:'router',mode:'router',layout:'split',rowRouter:true};
 m=/^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$/.exec(t.name);
 if(m)return {layer:+m[1],role:m[2] as PhysicalMoERole,mode:'packed',layout:'gguf'};
 m=/^blk\.(\d+)\.ffn_(gate|up|down)\.(\d+)\.weight$/.exec(t.name);
 if(m)return {layer:+m[1],role:m[2] as PhysicalMoERole,slot:+m[3],mode:'split',layout:'gguf'};
 m=/^blk\.(\d+)\.ffn_gate_inp\.weight$/.exec(t.name);
 if(m)return {layer:+m[1],role:'router',mode:'router',layout:'gguf',rowRouter:true};
 m=/^(?:model\.)?layers\.(\d+)\.(?:mlp|feed_forward)\.(?:experts\.)?(gate_proj|up_proj|down_proj|gate_kernel|gate|router)(?:\.weight)?$/.exec(t.name);
 if(m){if(['gate_kernel','gate','router'].includes(m[2])&&t.logicalShape.length===2)return {layer:+m[1],role:'router',mode:'router',layout:'generic'};if(t.logicalShape.length===3)return {layer:+m[1],role:m[2].split('_')[0] as PhysicalMoERole,mode:'packed',layout:'generic'};}
 return null;
}

/** Local descriptor-backed bounds only. This never reads payload, assumes absent shards exist, or guesses token traffic. */
export function buildPhysicalMoEInventory(model:Pick<UnifiedModel,'tensors'|'fileName'|'formatVersion'|'format'>):PhysicalMoEInventory|null{
 if(model.formatVersion==='SafeTensors · Live HF'||(model.format!=='safetensors'&&model.format!=='gguf'))return null;
 const groups=new Map<number,{t:TensorRecord,p:Parsed}[]>();
 for(const t of model.tensors){const p=parseName(t);if(!p||!Number.isSafeInteger(p.layer)||p.layer<0||p.slot!==undefined&&(!Number.isSafeInteger(p.slot)||p.slot<0||p.slot>=4096))continue;const g=groups.get(p.layer)??[];g.push({t,p});groups.set(p.layer,g);}
 // A router alone is not evidence of an expert projection inventory.
 if(![...groups.values()].some(g=>g.some(x=>x.p.mode==='packed'||x.p.mode==='split')))return null;
 const limitations=new Set<string>(),all:PhysicalMoERow[]=[],layers:PhysicalMoELayer[]=[];
 let requiresReadOnly=false;
 for(const [ordinal,members] of [...groups.entries()].sort((a,b)=>a[0]-b[0])){
  const declared=new Set<number>(),layouts=new Set(members.filter(x=>x.p.mode==='packed'||x.p.mode==='split').map(x=>x.p.layout));
  const knownFused=members.some(x=>x.p.role==='fused');
  let lower=0;for(const {t,p} of members){
   if(p.mode==='packed'&&t.logicalShape.length===3&&exactGeometry(t)&&t.logicalShape[0]<=4096)declared.add(t.logicalShape[0]);
   if(p.mode==='router'&&(p.rowRouter||p.layout==='qwen'&&knownFused)&&t.logicalShape.length===2&&exactGeometry(t)&&t.logicalShape[0]<=4096)declared.add(t.logicalShape[0]);
   if(p.slot!==undefined)lower=Math.max(lower,p.slot+1);
  }
  const exact=declared.size===1?[...declared][0]:null;
  let conflicting=declared.size>1||(exact!==null&&lower>exact)||layouts.size>1;
  const slots=Math.max(lower,...declared,0),rows:PhysicalMoERow[]=[];
  if(!slots||!members.some(x=>x.p.mode==='packed'||x.p.mode==='split'))continue;
  const seen=new Set<string>(),invalid=new Set<string>();
  const add=(t:TensorRecord,_p:Parsed,role:PhysicalMoERole,slot:number|null,address:PhysicalExpertAddress|null)=>{
   const key=JSON.stringify([slot,role]);
   if(!address){conflicting=true;limitations.add('Invalid or unsupported physical geometry omitted; no guessed range.');return;}
   if(seen.has(key)){invalid.add(key);conflicting=true;return;}
   seen.add(key);rows.push({layer:ordinal,slot,role,source:t.sourceShardName??t.source?.name??model.fileName,name:t.name,dtype:t.dtype,shape:address.shape,byteStart:t.byteOffset+address.firstByte,byteLength:address.byteLength,address});
  };
  for(const {t,p} of members){
   if(p.mode==='shared'){if(t.logicalShape.length!==2){conflicting=true;continue;}add(t,p,p.role as PhysicalMoERole,null,contiguous(t,t.logicalShape,0));requiresReadOnly=true;continue;}
   if(p.mode==='split'){if(t.logicalShape.length!==2){conflicting=true;continue;}add(t,p,p.role as PhysicalMoERole,p.slot!,contiguous(t,t.logicalShape,0));continue;}
   if(p.mode==='packed'){
    if(t.logicalShape.length!==3||t.logicalShape[0]!==slots){conflicting=true;continue;}
    if(p.role==='fused'){
     requiresReadOnly=true;const [E,rr,cols]=t.logicalShape;
     if(rr%2!==0){conflicting=true;continue;}
     for(let e=0;e<E;e++){const n=rr/2*cols;add(t,p,'gate',e,contiguous(t,[rr/2,cols],e*2*n));add(t,p,'up',e,contiguous(t,[rr/2,cols],e*2*n+n));}
    }else for(let e=0;e<slots;e++)add(t,p,p.role as PhysicalMoERole,e,physicalExpertAddress(t,e,slots));
    continue;
   }
   const d=t.logicalShape;
   if(d.length!==2){conflicting=true;continue;}
   // Only known named row-router layout or a uniquely matching declared packed expert axis.
   const axis=p.rowRouter||p.layout==='qwen'&&knownFused?0:exact===null?null:d[0]===slots&&d[1]!==slots?0:d[1]===slots&&d[0]!==slots?1:null;
   if(axis===null){conflicting=true;limitations.add('Router orientation unestablished.');continue;}
   if(axis===1){requiresReadOnly=true;limitations.add('Strided router columns are physical address sets, not contiguous byte intervals.');}
   for(let e=0;e<slots;e++)add(t,p,'router',e,physicalExpertAddress(t,e,slots,axis));
  }
  const valid=rows.filter(r=>!invalid.has(JSON.stringify([r.slot,r.role])));
  valid.sort((a,b)=>(a.slot??Number.MAX_SAFE_INTEGER)-(b.slot??Number.MAX_SAFE_INTEGER)||['gate','up','down','router','shared_gate_projection','shared_up','shared_down','shared_router_gate'].indexOf(a.role)-['gate','up','down','router','shared_gate_projection','shared_up','shared_down','shared_router_gate'].indexOf(b.role));
  const roleMap=new Map<number,Set<PhysicalMoERole>>(),bySlot=new Map<number,PhysicalMoERow[]>();
  for(const r of valid){if(r.slot===null)continue;const s=roleMap.get(r.slot)??new Set();s.add(r.role);roleMap.set(r.slot,s);const a=bySlot.get(r.slot)??[];a.push(r);bySlot.set(r.slot,a);}
  const complete=[...roleMap.values()].filter(s=>['gate','up','down'].every(r=>s.has(r as PhysicalMoERole))),completeWithRouter=complete.filter(s=>s.has('router')).length;
  for(const rs of bySlot.values()){
   const ga=rs.find(r=>r.role==='gate'),up=rs.find(r=>r.role==='up'),dn=rs.find(r=>r.role==='down'),rt=rs.find(r=>r.role==='router');
   if(ga&&up&&dn&&rt&&(ga.shape.length!==2||up.shape.join(',')!==ga.shape.join(',')||dn.shape[0]!==ga.shape[1]||dn.shape[1]!==ga.shape[0]||rt.shape[0]!==ga.shape[1]||ga.dtype!==up.dtype||ga.dtype!==dn.dtype)) {requiresReadOnly=true;limitations.add('Projection dimensions or storage types do not establish a compatible legacy whole-slot operator.');}
  }
  if(completeWithRouter!==slots||exact===null||conflicting){requiresReadOnly=true;limitations.add('Incomplete or unresolved physical slot coverage; legacy whole-slot mutation not authorized.');}
  const extent=conflicting?'conflicting-descriptors':exact===null?'observed-lower-bound':'exact-descriptor-axis';
  layers.push({ordinal,slots,extent,rows:valid,completeProjectionSlots:complete.length,completeWithRouterSlots:completeWithRouter,conflicting});all.push(...valid);
 }
 if(!layers.length)return null;
 limitations.add('Descriptor-backed original storage geometry only; payload bytes not read or authenticated here. No active route, skill, runtime top-K, whole-checkpoint completeness or learned shared basis established.');
 if(requiresReadOnly)limitations.add('Use native authenticated source/capsule workflows where applicable; browser inventory has no whole-slot edit authority for these layouts.');
 return {schema:'weightlab.browser-physical-moe/1',layers,rows:all,requiresReadOnly:true,canEdit:false,limitations:[...limitations,'This local source atlas is read-only regardless of descriptor completeness. Existing write paths are not certified or modified.'],topK:null};
}
