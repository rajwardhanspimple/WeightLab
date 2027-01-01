import type {TensorRecord, UnifiedModel} from '../types';
import {getDtypeSpecForName} from '../formats/quantCodecs';

export type PhysicalMoERole='gate'|'up'|'down'|'router'|'shared_gate_projection'|'shared_up'|'shared_down'|'shared_router_gate';
export interface PhysicalExpertAddress {
  kind:'contiguous'|'strided';
  firstByte:number;
  byteLength:number;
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
export interface PhysicalMoELayerSummary {
 ordinal:number;slots:number;extent:'exact-descriptor-axis'|'observed-lower-bound'|'conflicting-descriptors';
 rowCount:number;completeProjectionSlots:number;completeWithRouterSlots:number;
 conflicting:boolean;
}
export interface PhysicalMoEIndex {
 schema:'weightlab.browser-physical-moe/1';
 layers:PhysicalMoELayerSummary[];
 totalRows:number;
 completeProjectionSlots:number;
 requiresReadOnly:true;
 canEdit:false;
 limitations:string[];
 topK:null;
 getLayerSummary(ordinal:number):PhysicalMoELayerSummary|undefined;
 getLayerRows(ordinal:number):PhysicalMoERow[];
 getSlotRows(ordinal:number,slot:number):PhysicalMoERow[];
 toInventory():PhysicalMoEInventory;
}
export interface PhysicalMoEInventory {layers:PhysicalMoELayer[];rows:PhysicalMoERow[];requiresReadOnly:true;canEdit:false;limitations:string[];topK:null;schema:'weightlab.browser-physical-moe/1'}

const ROLES:readonly PhysicalMoERole[]=['gate','up','down','router','shared_gate_projection','shared_up','shared_down','shared_router_gate'];
const ROLE_ORDER:Record<PhysicalMoERole,number>={gate:0,up:1,down:2,router:3,shared_gate_projection:4,shared_up:5,shared_down:6,shared_router_gate:7};
const POP4=new Uint8Array([0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4]);
const INV_GEOM='Invalid or unsupported physical geometry omitted; no guessed range.';
const rowKey=(slot:number|null,role:PhysicalMoERole)=>((slot??-1)+1)*8+ROLE_ORDER[role];
const scalarDtypes=new Set(['F32','F16','BF16','F64','I8','U8','I16','U16','I32','U32','I64','U64','BOOL','F8_E4M3','F8_E5M2']);

type DtypeInfo={block:number;bytes:number;valid:boolean};
const dtypeCache=new Map<string,DtypeInfo>();
let lastDt='',lastInfo:DtypeInfo|null=null;
function getDtypeInfo(raw:string):DtypeInfo{
 if(raw===lastDt&&lastInfo)return lastInfo;
 let info=dtypeCache.get(raw);
 if(!info){
  const dt=raw.toUpperCase(),s=getDtypeSpecForName(dt);
  info={block:s.blockElements,bytes:s.bytesPerBlock,valid:s.blockElements>0&&s.bytesPerBlock>0&&(scalarDtypes.has(dt)||s.id>=0)};
  dtypeCache.set(raw,info);
 }
 lastDt=raw;lastInfo=info;
 return info;
}

let gBlock=0,gBytes=0,gElems=0;
function checkGeom(t:TensorRecord):boolean{
 const info=getDtypeInfo(t.dtype),d=t.logicalShape,len=d.length,bo=t.byteOffset,bl=t.byteLength;
 if(!info.valid||!len||!Number.isSafeInteger(bo)||bo<0||!Number.isSafeInteger(bl)||bl<=0||!Number.isSafeInteger(bo+bl))return false;
 let el=1;
 for(let i=0;i<len;i++){const x=d[i];if(!Number.isSafeInteger(x)||x<=0)return false;el*=x;}
 if(!Number.isSafeInteger(el)||el!==t.elementCount||el%info.block!==0||el/info.block*info.bytes!==bl)return false;
 gBlock=info.block;gBytes=info.bytes;gElems=el;
 return true;
}
function mkContig(shape:number[],firstElem:number,blk:number,byt:number,el:number):PhysicalExpertAddress|null{
 let n=1;for(let i=0;i<shape.length;i++)n*=shape[i];
 if(!Number.isSafeInteger(n)||n<=0||!Number.isSafeInteger(firstElem)||firstElem<0||firstElem+n>el||firstElem%blk!==0||n%blk!==0)return null;
 return {kind:'contiguous',firstByte:firstElem/blk*byt,byteLength:n/blk*byt,shape,strideBytes:byt,wordBytes:byt,wordCount:n/blk};
}
function mkAddr(d:number[],slot:number,E:number,axis:0|1,blk:number,byt:number,el:number):PhysicalExpertAddress|null{
 if(!Number.isSafeInteger(slot)||!Number.isSafeInteger(E)||slot<0||slot>=E||E<1||d[axis]!==E||d.length<2||d.length>3||axis===1&&d.length!==2)return null;
 if(axis===0)return mkContig(d.slice(1),slot*(el/E),blk,byt,el);
 return blk===1?{kind:'strided',firstByte:slot*byt,byteLength:d[0]*byt,shape:[d[0]],strideBytes:d[1]*byt,wordBytes:byt,wordCount:d[0]}:null;
}
/** Explicit expert axis. Square routers default to rows only for a declared known layout; generic unknown orientation must not call this. */
export function physicalExpertAddress(t:TensorRecord,slot:number,expertCount:number,axis:0|1=0):PhysicalExpertAddress|null{
 return checkGeom(t)?mkAddr(t.logicalShape,slot,expertCount,axis,gBlock,gBytes,gElems):null;
}

// Bit-packed tensor metadata: role(0..3) | mode(4..5) | layout(6..8) | rowRouter(9) | validGeom(10) | slot(11..23)
const FUSED=8,PACKED=0,SPLIT=1,ROUTER=2,SHARED=3,L_GRANITE=0,L_QWEN=1,L_SPLIT=2,L_GGUF=3,L_GENERIC=4,NO_SLOT=4096;
const pack=(r:number,md:number,ly:number,rr:boolean,sl:number)=>(r&15)|((md&3)<<4)|((ly&7)<<6)|(rr?512:0)|((sl&8191)<<11);
const rAxis=(m:number,d:number[],slots:number,exact:number|null,fused:boolean):0|1|null=>
 (m&512)||((m>>6)&7)===L_QWEN&&fused?0:exact===null?null:d[0]===slots&&d[1]!==slots?0:d[1]===slots&&d[0]!==slots?1:null;

const RE_GR=/^(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.(\d+)\.block_sparse_moe\.(input_linear|output_linear|router\.layer)\.weight$/;
const RE_QW=/^model\.language_model\.layers\.(\d+)\.mlp\.(experts\.gate_up_proj|experts\.gate_proj|experts\.up_proj|experts\.down_proj|gate\.weight|shared_expert\.(?:gate|up|down)_proj\.weight|shared_expert_gate\.weight)$/;
const RE_SP=/^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$/;
const RE_SR=/^(?:model\.)?layers\.(\d+)\.(?:mlp|block_sparse_moe)\.(gate|router)\.weight$/;
const RE_GP=/^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$/;
const RE_GS=/^blk\.(\d+)\.ffn_(gate|up|down)\.(\d+)\.weight$/;
const RE_GRT=/^blk\.(\d+)\.ffn_gate_inp\.weight$/;
const RE_GN=/^(?:model\.)?layers\.(\d+)\.(?:mlp|feed_forward)\.(?:experts\.)?(gate_proj|up_proj|down_proj|gate_kernel|gate|router)(?:\.weight)?$/;

function digits(s:string,a:number,b:number):number{
 if(b<=a)return -1;
 let v=0;for(let i=a;i<b;i++){const c=s.charCodeAt(i)-48;if(c<0||c>9)return -1;v=v*10+c;}return v;
}

let pLayer=-1,pMeta=0;
function parseName(t:TensorRecord):boolean{
 const name=t.name,len=name.length,c0=name.charCodeAt(0);
 if(c0===98){
  if(!name.startsWith('blk.'))return false;
  let m=RE_GP.exec(name);if(m){pLayer=+m[1];pMeta=pack(ROLE_ORDER[m[2] as PhysicalMoERole],PACKED,L_GGUF,false,NO_SLOT);return true;}
  m=RE_GS.exec(name);
  if(m){
   // Validate before packing. The slot mask would alias 8192 to 0.
   const slot=+m[3];
   if(!Number.isSafeInteger(slot)||slot>=NO_SLOT)return false;
   pLayer=+m[1];
   pMeta=pack(ROLE_ORDER[m[2] as PhysicalMoERole],SPLIT,L_GGUF,false,slot);
   return true;
  }
  m=RE_GRT.exec(name);if(m){pLayer=+m[1];pMeta=pack(3,ROUTER,L_GGUF,true,NO_SLOT);return true;}
  return false;
 }
 // Fast path for model.layers.<L>.mlp.experts.<E>.<proj>.weight
 if(c0===109&&name.startsWith('model.layers.')){
  const d1=name.indexOf('.',13),l=digits(name,13,d1);
  if(l>=0&&name.startsWith('mlp.experts.',d1+1)){
   const s0=d1+13,d2=name.indexOf('.',s0),sl=digits(name,s0,d2);
   if(sl>=0&&sl<4096){
    const ts=d2+1,tl=len-ts;
    if(tl===16&&name.startsWith('gate_proj.weight',ts)||tl===9&&name.startsWith('w1.weight',ts)){pLayer=l;pMeta=pack(0,SPLIT,L_SPLIT,false,sl);return true;}
    if(tl===14&&name.startsWith('up_proj.weight',ts)||tl===9&&name.startsWith('w3.weight',ts)){pLayer=l;pMeta=pack(1,SPLIT,L_SPLIT,false,sl);return true;}
    if(tl===16&&name.startsWith('down_proj.weight',ts)||tl===9&&name.startsWith('w2.weight',ts)){pLayer=l;pMeta=pack(2,SPLIT,L_SPLIT,false,sl);return true;}
   }
  }
 }
 let m=RE_GR.exec(name);if(m){pLayer=+m[1];pMeta=pack(m[2]==='input_linear'?FUSED:m[2]==='output_linear'?2:3,m[2]==='router.layer'?ROUTER:PACKED,L_GRANITE,true,NO_SLOT);return true;}
 m=RE_QW.exec(name);if(m){const n=m[2],r=n==='experts.gate_up_proj'?FUSED:n==='experts.gate_proj'?0:n==='experts.up_proj'?1:n==='experts.down_proj'?2:n==='gate.weight'?3:n==='shared_expert_gate.weight'?7:n.includes('gate_proj')?4:n.includes('up_proj')?5:6;pLayer=+m[1];pMeta=pack(r,r===3?ROUTER:r>=4&&r<=7?SHARED:PACKED,L_QWEN,false,NO_SLOT);return true;}
 m=RE_SP.exec(name);if(m){const sl=+m[2];if(!Number.isSafeInteger(sl)||sl<0||sl>=4096)return false;pLayer=+m[1];pMeta=pack(m[3]==='gate_proj'||m[3]==='w1'?0:m[3]==='up_proj'||m[3]==='w3'?1:2,SPLIT,L_SPLIT,false,sl);return true;}
 m=RE_SR.exec(name);if(m){pLayer=+m[1];pMeta=pack(3,ROUTER,L_SPLIT,true,NO_SLOT);return true;}
 m=RE_GN.exec(name);if(m){if((m[2]==='gate_kernel'||m[2]==='gate'||m[2]==='router')&&t.logicalShape.length===2){pLayer=+m[1];pMeta=pack(3,ROUTER,L_GENERIC,false,NO_SLOT);return true;}if(t.logicalShape.length===3){pLayer=+m[1];pMeta=pack(ROLE_ORDER[m[2].split('_')[0] as PhysicalMoERole],PACKED,L_GENERIC,false,NO_SLOT);return true;}}
 return false;
}

interface LayerDesc {summary:PhysicalMoELayerSummary;tensors:TensorRecord[];metas:number[];exact:number|null;fused:boolean;}

function materializeLayer(desc:LayerDesc,fileName:string):PhysicalMoERow[]{
 const {summary:{ordinal,slots},tensors,metas,exact,fused}=desc,rows:PhysicalMoERow[]=[];
 const seen=new Set<number>(),invalid=new Set<number>();
 const add=(t:TensorRecord,role:PhysicalMoERole,slot:number|null,addr:PhysicalExpertAddress|null)=>{
  if(!addr)return;
  const k=rowKey(slot,role);
  if(seen.has(k)){invalid.add(k);return;}
  seen.add(k);
  rows.push({layer:ordinal,slot,role,source:t.sourceShardName??t.source?.name??fileName,name:t.name,dtype:t.dtype,shape:addr.shape,byteStart:t.byteOffset+addr.firstByte,byteLength:addr.byteLength,address:addr});
 };
 for(let i=0;i<tensors.length;i++){
  const t=tensors[i],m=metas[i],md=(m>>4)&3,r=m&15,d=t.logicalShape;
  if(!(m&1024)||!checkGeom(t))continue;
  const blk=gBlock,byt=gBytes,el=gElems;
  if(md===SHARED){if(d.length===2)add(t,ROLES[r],null,mkContig(d,0,blk,byt,el));continue;}
  if(md===SPLIT){if(d.length===2)add(t,ROLES[r],(m>>11)&8191,mkContig(d,0,blk,byt,el));continue;}
  if(md===PACKED){
   if(d.length!==3||d[0]!==slots)continue;
   if(r===FUSED){const [E,rr,c]=d;if(rr%2!==0)continue;const hr=rr/2,n=hr*c;for(let e=0;e<E;e++){add(t,'gate',e,mkContig([hr,c],e*2*n,blk,byt,el));add(t,'up',e,mkContig([hr,c],e*2*n+n,blk,byt,el));}}
   else{const role=ROLES[r];for(let e=0;e<slots;e++)add(t,role,e,mkAddr(d,e,slots,0,blk,byt,el));}
   continue;
  }
  const ax=d.length===2?rAxis(m,d,slots,exact,fused):null;
  if(ax!==null)for(let e=0;e<slots;e++)add(t,'router',e,mkAddr(d,e,slots,ax,blk,byt,el));
 }
 const valid=invalid.size?rows.filter(r=>!invalid.has(rowKey(r.slot,r.role))):rows;
 valid.sort((a,b)=>(a.slot??Number.MAX_SAFE_INTEGER)-(b.slot??Number.MAX_SAFE_INTEGER)||ROLE_ORDER[a.role]-ROLE_ORDER[b.role]);
 return valid;
}

/** Lazy per-layer local descriptor index. Scans model tensors once and materializes rows only for requested layers. */
export function buildPhysicalMoEIndex(model:Pick<UnifiedModel,'tensors'|'fileName'|'formatVersion'|'format'>):PhysicalMoEIndex|null{
 if(model.formatVersion==='SafeTensors · Live HF'||(model.format!=='safetensors'&&model.format!=='gguf'))return null;
 const groups=new Map<number,{tensors:TensorRecord[];metas:number[]}>();
 let hasExp=false,lastL=-1,lastG:{tensors:TensorRecord[];metas:number[]}|undefined;
 for(let i=0;i<model.tensors.length;i++){
  const t=model.tensors[i];
  if(!parseName(t))continue;
  const l=pLayer;if(!Number.isSafeInteger(l)||l<0)continue;
  let m=pMeta;const sl=(m>>11)&8191,md=(m>>4)&3;
  if(sl!==NO_SLOT&&sl>=4096)continue;
  if(md===PACKED||md===SPLIT)hasExp=true;
  if(checkGeom(t))m|=1024;
  let g=l===lastL?lastG:groups.get(l);
  if(!g){g={tensors:[],metas:[]};groups.set(l,g);}
  lastL=l;lastG=g;g.tensors.push(t);g.metas.push(m);
 }
 if(!hasExp)return null;

 const limitations=new Set<string>(),summaries:PhysicalMoELayerSummary[]=[],descs=new Map<number,LayerDesc>();
 let ro=false,totalRows=0,totalComp=0;

 for(const [ordinal,{tensors,metas}] of [...groups.entries()].sort((a,b)=>a[0]-b[0])){
  const len=tensors.length;
  let d1=-1,dc=0,dMax=0,lMask=0,fused=false,layerExp=false,lower=0;
  const addD=(v:number)=>{if(!dc){d1=v;dc=1;dMax=v;}else if(v!==d1){dc=2;if(v>dMax)dMax=v;}};
  for(let i=0;i<len;i++){
   const t=tensors[i],m=metas[i],md=(m>>4)&3,sl=(m>>11)&8191;
   if(md===PACKED||md===SPLIT){layerExp=true;lMask|=1<<((m>>6)&7);}
   if((m&15)===FUSED)fused=true;
   if(sl!==NO_SLOT&&sl+1>lower)lower=sl+1;
   if(md===PACKED&&t.logicalShape.length===3&&(m&1024)&&t.logicalShape[0]<=4096)addD(t.logicalShape[0]);
  }
  for(let i=0;i<len;i++){
   const t=tensors[i],m=metas[i];
   if(((m>>4)&3)===ROUTER&&((m&512)||((m>>6)&7)===L_QWEN&&fused)&&t.logicalShape.length===2&&(m&1024)&&t.logicalShape[0]<=4096)addD(t.logicalShape[0]);
  }
  const exact=dc===1?d1:null,slots=lower>dMax?lower:dMax;
  let conflicting=dc>1||(exact!==null&&lower>exact)||(lMask&(lMask-1))!==0;
  if(!slots||!layerExp)continue;

  const seen=new Uint8Array(slots),dup=new Uint8Array(slots),sIdx=new Int32Array(slots*4).fill(-1);
  const sh0=new Int32Array(len),sh1=new Int32Array(len);
  let sSeen=0,sDup=0;
  const mark=(sl:number,bit:number,r:number,idx:number)=>{if(seen[sl]&bit){dup[sl]|=bit;conflicting=true;}else{seen[sl]|=bit;sIdx[sl*4+r]=idx;}};

  for(let i=0;i<len;i++){
   const t=tensors[i],m=metas[i],md=(m>>4)&3,r=m&15,vg=(m&1024)!==0,d=t.logicalShape;
   if(md===SHARED){if(d.length!==2){conflicting=true;continue;}if(!vg){conflicting=true;limitations.add(INV_GEOM);}else{const b=1<<(r-4);if(sSeen&b){sDup|=b;conflicting=true;}else sSeen|=b;}ro=true;continue;}
   if(md===SPLIT){if(d.length!==2){conflicting=true;continue;}if(!vg){conflicting=true;limitations.add(INV_GEOM);continue;}sh0[i]=d[0];sh1[i]=d[1];mark((m>>11)&8191,1<<r,r,i);continue;}
   if(md===PACKED){
    if(d.length!==3||d[0]!==slots){conflicting=true;continue;}
    const blk=getDtypeInfo(t.dtype).block;
    if(r===FUSED){
     ro=true;const [E,rr,c]=d;if(rr%2!==0){conflicting=true;continue;}
     const hr=rr/2,n=hr*c;if(!vg||!Number.isSafeInteger(n)||n<=0||n%blk!==0){conflicting=true;limitations.add(INV_GEOM);continue;}
     sh0[i]=hr;sh1[i]=c;for(let e=0;e<E;e++){mark(e,1,0,i);mark(e,2,1,i);}
    }else{
     const n=t.elementCount/slots;if(!vg||!Number.isSafeInteger(n)||n<=0||n%blk!==0){conflicting=true;limitations.add(INV_GEOM);continue;}
     sh0[i]=d[1];sh1[i]=d[2];const b=1<<r;for(let e=0;e<slots;e++)mark(e,b,r,i);
    }
    continue;
   }
   if(d.length!==2){conflicting=true;continue;}
   const ax=rAxis(m,d,slots,exact,fused);
   if(ax===null){conflicting=true;limitations.add('Router orientation unestablished.');continue;}
   if(ax===1){ro=true;limitations.add('Strided router columns are physical address sets, not contiguous byte intervals.');}
   const blk=getDtypeInfo(t.dtype).block;
   if(!vg||d[ax]!==slots||(ax===0?(t.elementCount/slots)%blk!==0:blk!==1)){conflicting=true;limitations.add(INV_GEOM);continue;}
   sh0[i]=ax===0?d[1]:d[0];for(let e=0;e<slots;e++)mark(e,8,3,i);
  }

  let rowCount=POP4[sSeen&~sDup],comp=0,compRt=0,incompat=false;
  for(let e=0;e<slots;e++){
   const vm=seen[e]&~dup[e];if(!vm)continue;
   rowCount+=POP4[vm];
   if((vm&7)===7){
    comp++;
    if(vm===15){
     compRt++;
     if(!incompat){
      const b=e*4,ga=sIdx[b],up=sIdx[b+1],dn=sIdx[b+2],rt=sIdx[b+3],gt=tensors[ga].dtype;
      if(sh0[up]!==sh0[ga]||sh1[up]!==sh1[ga]||sh0[dn]!==sh1[ga]||sh1[dn]!==sh0[ga]||sh0[rt]!==sh1[ga]||gt!==tensors[up].dtype||gt!==tensors[dn].dtype)incompat=true;
     }
    }
   }
  }
  if(incompat){ro=true;limitations.add('Projection dimensions or storage types do not establish a compatible legacy whole-slot operator.');}
  if(compRt!==slots||exact===null||conflicting){ro=true;limitations.add('Incomplete or unresolved physical slot coverage; legacy whole-slot mutation not authorized.');}
  const summary:PhysicalMoELayerSummary={ordinal,slots,extent:conflicting?'conflicting-descriptors':exact===null?'observed-lower-bound':'exact-descriptor-axis',rowCount,completeProjectionSlots:comp,completeWithRouterSlots:compRt,conflicting};
  summaries.push(summary);descs.set(ordinal,{summary,tensors,metas,exact,fused});
  totalRows+=rowCount;totalComp+=comp;
 }
 if(!summaries.length)return null;
 limitations.add('Descriptor-backed original storage geometry only; payload bytes not read or authenticated here. No active route, skill, runtime top-K, whole-checkpoint completeness or learned shared basis established.');
 if(ro)limitations.add('Use native authenticated source/capsule workflows where applicable; browser inventory has no whole-slot edit authority for these layouts.');
 const finalLimitations=[...limitations,'This local source atlas is read-only regardless of descriptor completeness. Existing write paths are not certified or modified.'];

 const rowCache=new Map<number,PhysicalMoERow[]>();
 const slotCache=new Map<number,{bySlot:Map<number,PhysicalMoERow[]>;shared:PhysicalMoERow[]}>();
 const getLayerRows=(ordinal:number)=>{
  let rows=rowCache.get(ordinal);
  if(rows)return rows;
  const d=descs.get(ordinal);if(!d)return [];
  rows=materializeLayer(d,model.fileName);rowCache.set(ordinal,rows);return rows;
 };
 const getSlotRows=(ordinal:number,slot:number)=>{
  let sc=slotCache.get(ordinal);
  if(!sc){
   const rows=getLayerRows(ordinal),bySlot=new Map<number,PhysicalMoERow[]>(),shared:PhysicalMoERow[]=[];
   for(let i=0;i<rows.length;i++){const r=rows[i];if(r.slot===null){shared.push(r);continue;}let a=bySlot.get(r.slot);if(!a){a=[];bySlot.set(r.slot,a);}a.push(r);}
   sc={bySlot,shared};slotCache.set(ordinal,sc);
  }
  const routed=sc.bySlot.get(slot);
  return !routed?(sc.shared.length?sc.shared:[]):!sc.shared.length?routed:[...routed,...sc.shared];
 };
 const toInventory=():PhysicalMoEInventory=>{
  const layers:PhysicalMoELayer[]=[],all:PhysicalMoERow[]=[];
  for(const s of summaries){const rows=getLayerRows(s.ordinal);layers.push({ordinal:s.ordinal,slots:s.slots,extent:s.extent,rows,completeProjectionSlots:s.completeProjectionSlots,completeWithRouterSlots:s.completeWithRouterSlots,conflicting:s.conflicting});for(let j=0;j<rows.length;j++)all.push(rows[j]);}
  return {schema:'weightlab.browser-physical-moe/1',layers,rows:all,requiresReadOnly:true,canEdit:false,limitations:finalLimitations,topK:null};
 };
 return {schema:'weightlab.browser-physical-moe/1',layers:summaries,totalRows,completeProjectionSlots:totalComp,requiresReadOnly:true,canEdit:false,limitations:finalLimitations,topK:null,getLayerSummary:o=>descs.get(o)?.summary,getLayerRows,getSlotRows,toInventory};
}

/** Local descriptor-backed bounds only. This never reads payload, assumes absent shards exist, or guesses token traffic. */
export function buildPhysicalMoEInventory(model:Pick<UnifiedModel,'tensors'|'fileName'|'formatVersion'|'format'>):PhysicalMoEInventory|null{
 return buildPhysicalMoEIndex(model)?.toInventory()??null;
}
