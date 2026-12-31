import { ColormapName } from './colormaps';
import {storedAtlasIdentities} from '../storage/storageTopology';
import {decodeTensorBytesToFloat32,getDtypeSpecForName} from '../formats/quantCodecs';
import { Model3DShape, projectPointToShape, ShapeProjectionBounds } from './shape3D';
import { getMatrixDims, TensorRecord, UnifiedModel } from '../types';

export type NeuronLayoutMode = 'stack' | 'exploded';
export type NeuronConnectionFilter = 'all' | 'selected' | 'strongest';
export type NeuronSynapseScope = 'exact-all' | 'exact-layer' | 'exact-matrix' | 'exact-neuron';
export type NeuronBankKind = 'embedding' | 'residual' | 'attention' | 'ffn' | 'hidden' | 'output' | 'row' | 'column';
export type SynapseKind = 'excitatory' | 'inhibitory' | 'residual';

// Bound physical matrix-coefficient pages; never invent connections or absent values.
export const MAX_ALL_EXACT_SYNAPSES = 350_000;
// Zero-averaging contiguous exact page size when stepping through multi-million-synapse layers/models
export const EXACT_SYNAPSE_PAGE_SIZE = 200_000;

export const EDGE_KIND_EXCITATORY = 0;
export const EDGE_KIND_INHIBITORY = 1;
export const EDGE_KIND_RESIDUAL = 2;

export interface NeuronNode {
  id: number;
  layerTag: string;
  layerOrder: number;
  bank: NeuronBankKind;
  bankLabel: string;
  headIndex: number | null;
  neuronIndex: number;
  bankTotalNeurons: number;
  tensorName: string;
  rowIndex: number;
  colIndex:number;
  outerIndex:number;
  axis:"row"|"column";
  declaredIncidentCount:number;
  position: [number, number, number];
  radius: number;
  activationNorm: number;
  meanWeight: number;
  inDegree: number;
  outDegree: number;
  colorRgb: [number, number, number];
  isModified: boolean;
}

export interface NeuronBankDescriptor {
  bankIndex: number;
  startId: number;
  count: number;
  layerTag: string;
  layerOrder: number;
  bank: NeuronBankKind;
  bankLabel: string;
  headCount: number;
  tensorName: string;
  tensorRows: number;
  tensorCols:number;
  outerIndex:number;
  axis:"row"|"column";
  indices:Float64Array;
  isModified: boolean;
}

export interface SynapseEdge {
  index: number;
  fromId: number;
  toId: number;
  weight: number;
  absWeight: number;
  normalizedStrength: number; // 0..1 visual projection relative to max |w| in scene
  exactValue:string;
  numericProjectionExact:boolean;
  kind: SynapseKind;
  tensorName: string;
  outerIndex:number;
  row:number;
  col:number;
  flatIndex:number;
}

export interface NeuronLayerDeck {
  layerTag: string;
  layerOrder: number;
  y: number;
  width: number;
  depth: number;
  renderedNeurons: number;
  totalNeurons: number;
  accentHex: number;
  isHighlight: boolean;
  subtitle: string;
}

export interface NeuronLabelAnchor {
  text: string;
  subtext: string;
  position: [number, number, number];
  isHighlight: boolean;
}

export interface Neuron3DSceneData {
  // GPU-ready row and column coordinate positions within current bounded physical page
  neuronCount: number;
  neuronPositions: Float32Array; // length = neuronCount * 3
  neuronColors: Float32Array; // length = neuronCount * 3 (0..1 RGB)
  neuronRadii: Float32Array; // length = neuronCount
  neuronNorms: Float64Array; // finite page incident RMS, not activation
  neuronMeans: Float64Array; // length = neuronCount
  neuronInDegrees: Int32Array; // observed finite coefficient links on page
  neuronOutDegrees: Int32Array; // observed finite coefficient links on page
  banks: NeuronBankDescriptor[];

  // GPU-ready actual finite coefficient edges; no synthetic residual links
  edgeCount: number;
  edgeFrom: Int32Array; // length = edgeCount
  edgeTo: Int32Array; // length = edgeCount
  edgeWeight: Float64Array; // source scalar Number or explicit integer/decoded projection
  edgeExactValue:string[];
  edgeNumericProjectionExact:Uint8Array;
  edgeAbsNorm: Float32Array; // length = edgeCount (0..1 relative to maxAbsWeight)
  edgeKind: Uint8Array; // 0=excitatory, 1=inhibitory, 2=residual
  edgeTensorIdx: Uint32Array;
  edgeFlatIndex: Float64Array;
  edgeOuterIndex: Float64Array;
  edgeRow: Float64Array;
  edgeCol: Float64Array; // index into edgeTensorNames
  edgeTensorNames: string[];

  decks: NeuronLayerDeck[];
  labels: NeuronLabelAnchor[];

  // Exactness & Scope Readouts (Zero Truncation!)
  totalModelNeurons: number;
  totalModelSynapses: number; // declared stored matrix scalar positions
  totalScopeSynapses: number; // declared coefficient positions in active scope (not execution edges)
  renderedNeuronCount: number;
  renderedSynapseCount: number;
  hasExactWeightData: boolean;
  unhydratedTensorCount: number;
  isExact100PercentNeurons: boolean;
  isExact100PercentSynapses: boolean;
  synapseScope: NeuronSynapseScope;
  effectiveSynapseScope: NeuronSynapseScope;
  synapsePage: number;
  totalSynapsePages: number;
  synapseWindowStart: number;
  synapseWindowEnd: number;
  focusedNeuronId: number | null;
  activeLayerTag: string;
  modelShape: Model3DShape;
  architectureKind: 'stored-matrix';
  totalScopeNodes:number;
  pageDeclaredCoefficients:number;
  pageObservedCoefficients:number;
  pageNonfiniteCoefficients:number;
  pageMissingCoefficients:number;
  isStoredMatrixEvidence:true;
  maxAbsWeight: number;
  sceneBounds: {
    minY: number;
    maxY: number;
    radius: number;
    layerCount: number;
  };
}

export interface NeuronPathTrace {
  selectedId: number;
  directNeuronIds: Set<number>;
  directEdgeIndices: Set<number>;
  cascadeNeuronIds: Set<number>;
  cascadeEdgeIndices: Set<number>;
  incomingEdges: SynapseEdge[];
  outgoingEdges: SynapseEdge[];
  totalIncomingCount: number;
  totalOutgoingCount: number;
}

export interface BuildNeuron3DParams {
  model: UnifiedModel;
  layoutMode: NeuronLayoutMode;
  modelShape?: Model3DShape;
  synapseScope?: NeuronSynapseScope;
  synapsePage?: number;
  focusedNeuronId?: number | null;
  focusedAxis?:StoredAxisRef|null;
  selectedOuterIndex?:number;
  selectedTensorName: string;
  modifiedTensorNames: Set<string>;
  colormap: ColormapName;
  getResolvedFloats: (name: string) => Float32Array;
  getResolvedRawBytes?:(name:string)=>Uint8Array;
  getResolvedDtype?:(name:string)=>string;
}

export interface StoredAxisRef{tensorName:string;outerIndex:number;axis:"row"|"column";index:number}
interface MatrixDescriptor{tensor:TensorRecord;rows:number;cols:number;outer:number;plane:number;total:number;groupKey:string;groupLabel:string;}
interface Segment{m:MatrixDescriptor;outer:number;start:number;count:number;incident?:StoredAxisRef}
function descriptors(model:UnifiedModel):MatrixDescriptor[]{
 const ids=storedAtlasIdentities(model.tensors);return model.tensors.flatMap((t,i)=>{if(t.logicalShape.length<2)return [];const {rows,cols,outerDims}=getMatrixDims(t.logicalShape),outer=outerDims.reduce((a,b)=>a*b,1),plane=rows*cols,total=plane*outer;if(![rows,cols,outer,plane,total].every(x=>Number.isSafeInteger(x)&&x>0)||total!==t.elementCount)return [];const id=ids[i];return [{tensor:t,rows,cols,outer,plane,total,groupKey:id.groupKey,groupLabel:id.groupLabel}];});
}
export function storedMatrixInventory(model:UnifiedModel){const all=descriptors(model);return {matrixTensors:all.length,matrixSlices:all.reduce((s,m)=>s+m.outer,0),declaredCoordinates:all.reduce((s,m)=>s+m.total,0),declaredAxisPositions:all.reduce((s,m)=>s+(m.rows+m.cols)*m.outer,0),groups:[...new Set(all.map(x=>x.groupKey))].length,declaredExecutionEdges:0};}
const ownRaw=(p:BuildNeuron3DParams,m:MatrixDescriptor)=>p.getResolvedRawBytes?.(m.tensor.name)??m.tensor.rawBytes??new Uint8Array(0);
function observedCount(p:BuildNeuron3DParams,m:MatrixDescriptor){
 const t=m.tensor,dtype=p.getResolvedDtype?.(t.name)??t.dtype;
 if(t.wmapTile||t.isRawOnly||!new Set(["F32","F16","BF16","F64","F8_E4M3","F8_E5M2","I8","I16","I32","I64","U16","U32","U64","BOOL","Q4_0","Q4_1","Q5_0","Q5_1","Q8_0","Q2_K","Q3_K","Q4_K","Q5_K","Q6_K","MXFP4","NVFP4"]).has(dtype.toUpperCase()))return 0;
 const spec=getDtypeSpecForName(dtype);if(!spec.blockElements||!spec.bytesPerBlock)return 0;
 return Math.min(m.total,Math.floor(ownRaw(p,m).byteLength/spec.bytesPerBlock)*spec.blockElements);
}
function chooseScope(p:BuildNeuron3DParams,all:MatrixDescriptor[]){
 const selected=all.find(x=>x.tensor.name===p.selectedTensorName)??all[0],total=all.reduce((s,m)=>s+m.total,0);
 return {selected,scope:p.synapseScope??(total<=MAX_ALL_EXACT_SYNAPSES&&all.reduce((s,m)=>s+m.outer,0)<=32?"exact-all":"exact-matrix") as NeuronSynapseScope};
}
function clamp(n:number,l:number){return Math.max(0,Math.min(Math.max(0,l-1),Math.floor(Number.isFinite(n)?n:0)));}
function pageSegments(p:BuildNeuron3DParams,all:MatrixDescriptor[]){
 const {selected,scope}=chooseScope(p,all);const out:Segment[]=[];if(!selected)return {selected,scope,out,page:0,pages:1,total:0,nodes:0,start:0,end:0,focus:null as StoredAxisRef|null};
 const requested=Math.max(0,Math.floor(p.synapsePage??0));const outer=clamp(p.selectedOuterIndex??0,selected.outer);
 if(scope==="exact-neuron"){
   // Incident identity is valid only for the currently selected physical tensor and outer slice.
   const m=selected,focus=p.focusedAxis?.tensorName===m.tensor.name&&p.focusedAxis.outerIndex===outer?p.focusedAxis:null;
   const axis=focus?.axis??"row",f:StoredAxisRef={tensorName:m.tensor.name,outerIndex:outer,axis,index:clamp(focus?.index??0,axis==="row"?m.rows:m.cols)};
   const total=axis==="row"?m.cols:m.rows,pages=Math.max(1,Math.ceil(total/EXACT_SYNAPSE_PAGE_SIZE)),page=Math.min(requested,pages-1),start=page*EXACT_SYNAPSE_PAGE_SIZE,count=Math.min(EXACT_SYNAPSE_PAGE_SIZE,total-start);
   out.push({m,outer:f.outerIndex,start,count,incident:f});return {selected:m,scope,out,page,pages,total,nodes:total+1,start,end:start+count,focus:f};
 }
 if(scope==="exact-matrix"){
   const total=selected.plane,pages=Math.max(1,Math.ceil(total/EXACT_SYNAPSE_PAGE_SIZE)),page=Math.min(requested,pages-1),start=page*EXACT_SYNAPSE_PAGE_SIZE,count=Math.min(EXACT_SYNAPSE_PAGE_SIZE,total-start);
   out.push({m:selected,outer,start,count});return{selected,scope,out,page,pages,total,nodes:selected.rows+selected.cols,start,end:start+count,focus:null};
 }
 let targets=scope==="exact-layer"?all.filter(m=>m.groupKey===selected.groupKey):all;
 if(scope==="exact-layer")targets=[selected,...targets.filter(m=>m!==selected)];
 const total=targets.reduce((s,m)=>s+m.total,0),nodes=targets.reduce((s,m)=>s+(m.rows+m.cols)*m.outer,0),sliceCount=targets.reduce((s,m)=>s+m.outer,0);
 if(total<=MAX_ALL_EXACT_SYNAPSES&&sliceCount<=32){for(const m of targets)for(let o=0;o<m.outer;o++)out.push({m,outer:o,start:0,count:m.plane});return{selected,scope,out,page:0,pages:1,total,nodes,start:0,end:total,focus:null};}
 const pages=Math.max(1,targets.reduce((s,m)=>s+Math.ceil(m.plane/EXACT_SYNAPSE_PAGE_SIZE)*m.outer,0)),page=Math.min(requested,pages-1);
 let cur=page,offset=0;
 for(const m of targets){let per=Math.ceil(m.plane/EXACT_SYNAPSE_PAGE_SIZE),block=per*m.outer;if(cur>=block){cur-=block;offset+=m.total;continue;}let o=Math.floor(cur/per),start=(cur%per)*EXACT_SYNAPSE_PAGE_SIZE,count=Math.min(EXACT_SYNAPSE_PAGE_SIZE,m.plane-start);out.push({m,outer:o,start,count});let global=offset+o*m.plane+start;return{selected,scope,out,page,pages,total,nodes,start:global,end:global+count,focus:null};}
 return{selected,scope,out,page,pages,total,nodes,start:0,end:0,focus:null};
}
export function getNeuronMeta(sceneData:Neuron3DSceneData,id:number):NeuronNode|null{
 if(id<0||id>=sceneData.neuronCount||!Number.isInteger(id))return null;
 let lo=0,hi=sceneData.banks.length-1;while(lo<=hi){const mid=(lo+hi)>>1,b=sceneData.banks[mid];if(id<b.startId)hi=mid-1;else if(id>=b.startId+b.count)lo=mid+1;else{const i=b.indices[id-b.startId],p=id*3;return{id,layerTag:b.layerTag,layerOrder:b.layerOrder,bank:b.bank,bankLabel:b.bankLabel,headIndex:null,neuronIndex:i,bankTotalNeurons:b.axis==="row"?b.tensorRows:b.tensorCols,tensorName:b.tensorName,rowIndex:b.axis==="row"?i:0,colIndex:b.axis==="column"?i:0,outerIndex:b.outerIndex,axis:b.axis,declaredIncidentCount:b.axis==="row"?b.tensorCols:b.tensorRows,position:[sceneData.neuronPositions[p],sceneData.neuronPositions[p+1],sceneData.neuronPositions[p+2]],radius:sceneData.neuronRadii[id],activationNorm:sceneData.neuronNorms[id],meanWeight:sceneData.neuronMeans[id],inDegree:sceneData.neuronInDegrees[id],outDegree:sceneData.neuronOutDegrees[id],colorRgb:[sceneData.neuronColors[p],sceneData.neuronColors[p+1],sceneData.neuronColors[p+2]],isModified:b.isModified};}}
 return null;
}
export function buildNeuron3DSceneData(p:BuildNeuron3DParams):Neuron3DSceneData{
 const shape=p.modelShape??"stack",all=descriptors(p.model),inv=storedMatrixInventory(p.model),active=pageSegments(p,all),positions:number[]=[],colors:number[]=[],radii:number[]=[],norms:number[]=[],means:number[]=[],ins:number[]=[],outs:number[]=[],squares:number[]=[],squareScale:number[]=[],banks:NeuronBankDescriptor[]=[],decks:NeuronLayerDeck[]=[],labels:NeuronLabelAnchor[]=[];
 const from:number[]=[],to:number[]=[],weights:number[]=[],kinds:number[]=[],tensorIds:number[]=[],flatIds:number[]=[],edgeOuters:number[]=[],edgeRows:number[]=[],edgeCols:number[]=[],edgeNames:string[]=[],edgeNamesMap=new Map<string,number>(),exactValues:string[]=[],projectionFlags:number[]=[];
 let maxAbs=0,observed=0,nonfinite=0,focusId:number|null=null;
 const counts=new Map(all.map(m=>[m.tensor.name,observedCount(p,m)])),unhydrated=all.filter(m=>(counts.get(m.tensor.name)??0)<m.total).length;
 const gap=p.layoutMode==="exploded"?6.8:3.8;const graphCount=active.out.length;
 const bounds:ShapeProjectionBounds={minX:-5,maxX:5,minY:0,maxY:Math.max(2,graphCount*gap),minZ:-3,maxZ:3};
 let minY=Infinity,maxY=-Infinity,radius=0;
 const axisBank=(seg:Segment,indices:number[],axis:"row"|"column",order:number):Map<number,number>=>{
   const startId=radii.length,count=indices.length,map=new Map<number,number>(),name=seg.m.tensor.name;
   banks.push({bankIndex:banks.length,startId,count,layerTag:seg.m.groupLabel,layerOrder:order,bank:axis,bankLabel:axis==="row"?"Stored row":"Stored column",headCount:0,tensorName:name,tensorRows:seg.m.rows,tensorCols:seg.m.cols,outerIndex:seg.outer,axis,indices:Float64Array.from(indices),isModified:p.modifiedTensorNames.has(name)});
   const side=axis==="column"?-1:1,sideSize=Math.max(1,Math.ceil(Math.sqrt(count))),step=9/Math.max(1,sideSize-1);
   for(let j=0;j<count;j++){let id=startId+j,i=indices[j];map.set(i,id);const x=count===1?0:(j%sideSize-(sideSize-1)/2)*step,z=count===1?side*1.4:side*1.65+(Math.floor(j/sideSize)-(Math.ceil(count/sideSize)-1)/2)*Math.min(.7,step),y=order*gap+1.4+side*.52;const pos=projectPointToShape(x,y,z,bounds,shape,p.layoutMode==="exploded");positions.push(...pos);minY=Math.min(minY,pos[1]);maxY=Math.max(maxY,pos[1]);radius=Math.max(radius,Math.hypot(pos[0],pos[2]));colors.push(...(axis==="column"?[.27,.73,.9]:[.67,.6,1]));radii.push(Math.max(.025,Math.min(.23,step*.25)));norms.push(0);means.push(0);squares.push(0);squareScale.push(0);ins.push(0);outs.push(0);if(active.focus?.tensorName===name&&active.focus.outerIndex===seg.outer&&active.focus.axis===axis&&active.focus.index===i)focusId=id;}
   return map;
 };
 for(const [order,seg] of active.out.entries()){
   const {m}=seg,rowSet=new Set<number>(),colSet=new Set<number>();
   const coordinate=(i:number)=>seg.incident?(seg.incident.axis==="row"?[seg.incident.index,seg.start+i]:[seg.start+i,seg.incident.index]):[Math.floor((seg.start+i)/m.cols),(seg.start+i)%m.cols];
   for(let i=0;i<seg.count;i++){const [r,c]=coordinate(i);rowSet.add(r);colSet.add(c);}
   const rowMap=axisBank(seg,[...rowSet].sort((a,b)=>a-b),"row",order),colMap=axisBank(seg,[...colSet].sort((a,b)=>a-b),"column",order);
   const short=m.tensor.name.length>42?m.tensor.name.slice(0,18)+"…"+m.tensor.name.slice(-22):m.tensor.name;
   const center=projectPointToShape(0,order*gap+1.1,0,bounds,shape,p.layoutMode==="exploded");
   decks.push({layerTag:m.groupLabel,layerOrder:order,y:center[1],width:11,depth:6,renderedNeurons:rowMap.size+colMap.size,totalNeurons:m.rows+m.cols,accentHex:0x22d3ee,isHighlight:m.tensor.name===p.selectedTensorName,subtitle:short+" · outer "+seg.outer});
   const labelOffsetX=shape==="stack"?7.2:3.5;
   labels.push({text:m.groupLabel,subtext:short+" · outer "+seg.outer,position:[center[0]-labelOffsetX,center[1]+.85,center[2]+3.1],isHighlight:m.tensor.name===p.selectedTensorName});
   const cap=counts.get(m.tensor.name)??0,base=seg.outer*m.plane,dtype=p.getResolvedDtype?.(m.tensor.name)??m.tensor.dtype;
   // Decoding reads only enough own complete raw blocks for the last selected coordinate, never a foreign tensor or repeated prefix.
   const last=seg.incident?(seg.incident.axis==="row"?seg.incident.index*m.cols+seg.start+seg.count-1:(seg.start+seg.count-1)*m.cols+seg.incident.index):seg.start+seg.count-1;
   const raw=ownRaw(p,m),spec=getDtypeSpecForName(dtype),firstCoord=coordinate(0),first=base+firstCoord[0]*m.cols+firstCoord[1],end=Math.min(cap,base+last+1),blockSize=spec.blockElements||1,blockBytes=spec.bytesPerBlock||1;
   // Read exact own aligned blocks only. Contiguous slices decode one bounded interval; a column-incident page decodes only its selected physical blocks. No arbitrary float callback is evidence.
   const directWide=["F64","I32","U32","I64","U64"].includes(dtype.toUpperCase()),dv=new DataView(raw.buffer,raw.byteOffset,raw.byteLength);
   const contiguous=!seg.incident||seg.incident.axis==="row";let decodedStart=0,decoded:Float32Array=new Float32Array(0),lastBlock=-1,lastValues:Float32Array=new Float32Array(0);
   if(!directWide&&contiguous&&first<end){const startBlock=Math.floor(first/blockSize),endBlock=Math.ceil(end/blockSize);decodedStart=startBlock*blockSize;decoded=decodeTensorBytesToFloat32(raw.subarray(startBlock*blockBytes,endBlock*blockBytes),dtype,(endBlock-startBlock)*blockSize);}
   const coefficient=(flat:number):{v:number;exact:string;projectionExact:boolean}|undefined=>{
      if(flat>=cap)return undefined;let v:number|undefined,integer:bigint|undefined;
      if(directWide){const off=flat*blockBytes;switch(dtype.toUpperCase()){case "F64":v=dv.getFloat64(off,true);break;case "I32":v=dv.getInt32(off,true);break;case "U32":v=dv.getUint32(off,true);break;case "I64":integer=dv.getBigInt64(off,true);break;case "U64":integer=dv.getBigUint64(off,true);break;}if(integer!==undefined){v=Number(integer);return {v,exact:integer.toString(),projectionExact:BigInt(v)===integer};}}
      else if(contiguous)v=decoded[flat-decodedStart];
      else{const block=Math.floor(flat/blockSize);if(block!==lastBlock){lastBlock=block;lastValues=decodeTensorBytesToFloat32(raw.subarray(block*blockBytes,(block+1)*blockBytes),dtype,blockSize);}v=lastValues[flat%blockSize];}
      if(v===undefined)return undefined;return {v,exact:Object.is(v,-0)?"-0":String(v),projectionExact:true};
   };
   let ti=edgeNamesMap.get(m.tensor.name);if(ti===undefined){ti=edgeNames.length;edgeNamesMap.set(m.tensor.name,ti);edgeNames.push(m.tensor.name);}
   for(let i=0;i<seg.count;i++){const [r,c]=coordinate(i),flat=base+r*m.cols+c;const q=coefficient(flat);if(q===undefined)continue;observed++;const v=q.v;if(!Number.isFinite(v)){nonfinite++;continue;}
      const f=colMap.get(c)!,t=rowMap.get(r)!;from.push(f);to.push(t);weights.push(v);exactValues.push(q.exact);projectionFlags.push(q.projectionExact?1:0);kinds.push(v<0?EDGE_KIND_INHIBITORY:EDGE_KIND_EXCITATORY);tensorIds.push(ti);flatIds.push(flat);edgeOuters.push(seg.outer);edgeRows.push(r);edgeCols.push(c);maxAbs=Math.max(maxAbs,Math.abs(v));ins[t]++;outs[f]++;for(const id of [t,f]){const n=ins[id]+outs[id],a=Math.abs(v);means[id]=means[id]*((n-1)/n)+v/n;if(a>squareScale[id]){const r=squareScale[id]/a;squares[id]=1+squares[id]*r*r;squareScale[id]=a;}else if(squareScale[id]>0){const r=a/squareScale[id];squares[id]+=r*r;}}
   }
 }
 for(let i=0;i<radii.length;i++){const n=ins[i]+outs[i];if(n>0){norms[i]=squareScale[i]*Math.sqrt(squares[i]/n);}}
 const pageDeclared=active.out.reduce((s,x)=>s+x.count,0),missing=pageDeclared-observed;
 if(!Number.isFinite(minY)){minY=0;maxY=0;}
 return {neuronCount:radii.length,neuronPositions:Float32Array.from(positions),neuronColors:Float32Array.from(colors),neuronRadii:Float32Array.from(radii),neuronNorms:Float64Array.from(norms),neuronMeans:Float64Array.from(means),neuronInDegrees:Int32Array.from(ins),neuronOutDegrees:Int32Array.from(outs),banks,edgeCount:weights.length,edgeFrom:Int32Array.from(from),edgeTo:Int32Array.from(to),edgeWeight:Float64Array.from(weights),edgeExactValue:exactValues,edgeNumericProjectionExact:Uint8Array.from(projectionFlags),edgeAbsNorm:Float32Array.from(weights,w=>maxAbs>0?Math.abs(w)/maxAbs:0),edgeKind:Uint8Array.from(kinds),edgeTensorIdx:Uint32Array.from(tensorIds),edgeTensorNames:edgeNames,edgeFlatIndex:Float64Array.from(flatIds),edgeOuterIndex:Float64Array.from(edgeOuters),edgeRow:Float64Array.from(edgeRows),edgeCol:Float64Array.from(edgeCols),decks,labels,totalModelNeurons:inv.declaredAxisPositions,totalModelSynapses:inv.declaredCoordinates,totalScopeSynapses:active.total,totalScopeNodes:active.nodes,renderedNeuronCount:radii.length,renderedSynapseCount:weights.length,hasExactWeightData:weights.length>0,unhydratedTensorCount:unhydrated,isExact100PercentNeurons:radii.length===active.nodes&&active.nodes>0,isExact100PercentSynapses:weights.length===active.total&&active.total>0,synapseScope:active.scope,effectiveSynapseScope:active.scope,synapsePage:active.page,totalSynapsePages:active.pages,synapseWindowStart:active.start,synapseWindowEnd:active.end,focusedNeuronId:focusId,activeLayerTag:active.selected?.groupLabel??"No stored matrix",modelShape:shape,architectureKind:"stored-matrix",maxAbsWeight:maxAbs,pageDeclaredCoefficients:pageDeclared,pageObservedCoefficients:observed,pageNonfiniteCoefficients:nonfinite,pageMissingCoefficients:missing,isStoredMatrixEvidence:true,sceneBounds:{minY,maxY,radius:Math.max(radius,4),layerCount:graphCount}};
}
export function computeConnectedPath(s:Neuron3DSceneData,id:number|null):NeuronPathTrace|null{
 if(id===null||id<0||id>=s.neuronCount)return null;const directNeuronIds=new Set<number>([id]),directEdgeIndices=new Set<number>(),incomingEdges:SynapseEdge[]=[],outgoingEdges:SynapseEdge[]=[];
 for(let i=0;i<s.edgeCount;i++){const f=s.edgeFrom[i],t=s.edgeTo[i];if(f!==id&&t!==id)continue;const w=s.edgeWeight[i],e:SynapseEdge={index:i,fromId:f,toId:t,weight:w,absWeight:Math.abs(w),normalizedStrength:s.edgeAbsNorm[i],kind:w<0?"inhibitory":"excitatory",tensorName:s.edgeTensorNames[s.edgeTensorIdx[i]],outerIndex:s.edgeOuterIndex[i],row:s.edgeRow[i],col:s.edgeCol[i],flatIndex:s.edgeFlatIndex[i],exactValue:s.edgeExactValue[i],numericProjectionExact:!!s.edgeNumericProjectionExact[i]};directNeuronIds.add(f===id?t:f);directEdgeIndices.add(i);(t===id?incomingEdges:outgoingEdges).push(e);}
 const order=(a:SynapseEdge,b:SynapseEdge)=>{if((!a.numericProjectionExact||!b.numericProjectionExact)&&/^-?\d+$/.test(a.exactValue)&&/^-?\d+$/.test(b.exactValue)){const abs=(x:string)=>{const v=BigInt(x);return v<0n?-v:v;},x=abs(a.exactValue),y=abs(b.exactValue);return x>y?-1:x<y?1:a.flatIndex-b.flatIndex;}return b.absWeight-a.absWeight||a.flatIndex-b.flatIndex;};incomingEdges.sort(order);outgoingEdges.sort(order);
 return {selectedId:id,directNeuronIds,directEdgeIndices,cascadeNeuronIds:new Set(directNeuronIds),cascadeEdgeIndices:new Set(directEdgeIndices),incomingEdges,outgoingEdges,totalIncomingCount:incomingEdges.length,totalOutgoingCount:outgoingEdges.length};
}
