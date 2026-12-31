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
const OBSERVABLE_DTYPES=new Set(["F32","F16","BF16","F64","F8_E4M3","F8_E5M2","I8","I16","I32","I64","U16","U32","U64","BOOL","Q4_0","Q4_1","Q5_0","Q5_1","Q8_0","Q2_K","Q3_K","Q4_K","Q5_K","Q6_K","MXFP4","NVFP4"]);
const EXACT_VALUE_OVERRIDES=new WeakMap<Neuron3DSceneData,Map<number,string>>();
interface AxisRanges{count:number;r1Start:number;r1Len:number;r2Start:number;r2Len:number}
const EMPTY_RANGE:AxisRanges={count:0,r1Start:0,r1Len:0,r2Start:0,r2Len:0};
const singleRange=(s:number,l:number):AxisRanges=>({count:l,r1Start:s,r1Len:l,r2Start:0,r2Len:0});
function computeSegmentAxisRanges(seg:Segment):{rows:AxisRanges;cols:AxisRanges}{
 if(seg.count<=0)return{rows:EMPTY_RANGE,cols:EMPTY_RANGE};
 if(seg.incident)return seg.incident.axis==="row"?{rows:singleRange(seg.incident.index,1),cols:singleRange(seg.start,seg.count)}:{rows:singleRange(seg.start,seg.count),cols:singleRange(seg.incident.index,1)};
 const cols=seg.m.cols,endFlat=seg.start+seg.count-1,r0=Math.floor(seg.start/cols),r1=Math.floor(endFlat/cols),rows=singleRange(r0,r1-r0+1);
 if(r0===r1)return{rows,cols:singleRange(seg.start%cols,seg.count)};
 if(r1>=r0+2||seg.count>=cols)return{rows,cols:singleRange(0,cols)};
 const c0=seg.start%cols,l1=(endFlat%cols)+1,l2=cols-c0;
 return{rows,cols:{count:l1+l2,r1Start:0,r1Len:l1,r2Start:c0,r2Len:l2}};
}
const lookupAxisId=(r:AxisRanges,startId:number,idx:number)=>idx<r.r1Start+r.r1Len?startId+(idx-r.r1Start):startId+r.r1Len+(idx-r.r2Start);
export function getEdgeExactValue(s:Neuron3DSceneData,i:number):string{const ov=EXACT_VALUE_OVERRIDES.get(s)?.get(i);if(ov!==undefined)return ov;const w=s.edgeWeight[i];return Object.is(w,-0)?"-0":String(w);}

const ownRaw=(p:BuildNeuron3DParams,m:MatrixDescriptor)=>p.getResolvedRawBytes?.(m.tensor.name)??m.tensor.rawBytes??new Uint8Array(0);
function observedCount(p:BuildNeuron3DParams,m:MatrixDescriptor){
 const t=m.tensor,dtype=p.getResolvedDtype?.(t.name)??t.dtype;
 if(t.wmapTile||t.isRawOnly||!OBSERVABLE_DTYPES.has(dtype.toUpperCase()))return 0;
 const spec=getDtypeSpecForName(dtype);if(!spec.blockElements||!spec.bytesPerBlock)return 0;
 return Math.min(m.total,Math.floor(ownRaw(p,m).byteLength/spec.bytesPerBlock)*spec.blockElements);
}
function chooseScope(p:BuildNeuron3DParams,all:MatrixDescriptor[]){
 const selected=all.find(x=>x.tensor.name===p.selectedTensorName)??all[0],total=all.reduce((s,m)=>s+m.total,0);
 return {selected,scope:p.synapseScope??(total<=MAX_ALL_EXACT_SYNAPSES&&all.reduce((s,m)=>s+m.outer,0)<=32?"exact-all":"exact-matrix") as NeuronSynapseScope};
}
function clamp(n:number,l:number){return Math.max(0,Math.min(Math.max(0,l-1),Math.floor(Number.isFinite(n)?n:0)));}
function pageSegments(p:BuildNeuron3DParams,all:MatrixDescriptor[]){
 const {selected,scope}=chooseScope(p,all);const out:Segment[]=[];if(!selected)return {selected,scope,out,scopeDescriptors:[] as MatrixDescriptor[],page:0,pages:1,total:0,nodes:0,start:0,end:0,focus:null as StoredAxisRef|null};
 const requested=Math.max(0,Math.floor(p.synapsePage??0));const outer=clamp(p.selectedOuterIndex??0,selected.outer);
 if(scope==="exact-neuron"){
   // Incident identity is valid only for the currently selected physical tensor and outer slice.
   const m=selected,focus=p.focusedAxis?.tensorName===m.tensor.name&&p.focusedAxis.outerIndex===outer?p.focusedAxis:null;
   const axis=focus?.axis??"row",f:StoredAxisRef={tensorName:m.tensor.name,outerIndex:outer,axis,index:clamp(focus?.index??0,axis==="row"?m.rows:m.cols)};
   const total=axis==="row"?m.cols:m.rows,pages=Math.max(1,Math.ceil(total/EXACT_SYNAPSE_PAGE_SIZE)),page=Math.min(requested,pages-1),start=page*EXACT_SYNAPSE_PAGE_SIZE,count=Math.min(EXACT_SYNAPSE_PAGE_SIZE,total-start);
   out.push({m,outer:f.outerIndex,start,count,incident:f});return {selected:m,scope,out,scopeDescriptors:[m],page,pages,total,nodes:total+1,start,end:start+count,focus:f};
 }
 if(scope==="exact-matrix"){
   const total=selected.plane,pages=Math.max(1,Math.ceil(total/EXACT_SYNAPSE_PAGE_SIZE)),page=Math.min(requested,pages-1),start=page*EXACT_SYNAPSE_PAGE_SIZE,count=Math.min(EXACT_SYNAPSE_PAGE_SIZE,total-start);
   out.push({m:selected,outer,start,count});return{selected,scope,out,scopeDescriptors:[selected],page,pages,total,nodes:selected.rows+selected.cols,start,end:start+count,focus:null};
 }
 let targets=scope==="exact-layer"?all.filter(m=>m.groupKey===selected.groupKey):all;
 if(scope==="exact-layer")targets=[selected,...targets.filter(m=>m!==selected)];
 const total=targets.reduce((s,m)=>s+m.total,0),nodes=targets.reduce((s,m)=>s+(m.rows+m.cols)*m.outer,0),sliceCount=targets.reduce((s,m)=>s+m.outer,0);
 if(total<=MAX_ALL_EXACT_SYNAPSES&&sliceCount<=32){for(const m of targets)for(let o=0;o<m.outer;o++)out.push({m,outer:o,start:0,count:m.plane});return{selected,scope,out,scopeDescriptors:targets,page:0,pages:1,total,nodes,start:0,end:total,focus:null};}
 const pages=Math.max(1,targets.reduce((s,m)=>s+Math.ceil(m.plane/EXACT_SYNAPSE_PAGE_SIZE)*m.outer,0)),page=Math.min(requested,pages-1);
 let cur=page,offset=0;
 for(const m of targets){let per=Math.ceil(m.plane/EXACT_SYNAPSE_PAGE_SIZE),block=per*m.outer;if(cur>=block){cur-=block;offset+=m.total;continue;}let o=Math.floor(cur/per),start=(cur%per)*EXACT_SYNAPSE_PAGE_SIZE,count=Math.min(EXACT_SYNAPSE_PAGE_SIZE,m.plane-start);out.push({m,outer:o,start,count});let global=offset+o*m.plane+start;return{selected,scope,out,scopeDescriptors:targets,page,pages,total,nodes,start:global,end:global+count,focus:null};}
 return{selected,scope,out,scopeDescriptors:targets,page,pages,total,nodes,start:0,end:0,focus:null};
}
export function getNeuronMeta(sceneData:Neuron3DSceneData,id:number):NeuronNode|null{
 if(id<0||id>=sceneData.neuronCount||!Number.isInteger(id))return null;
 let lo=0,hi=sceneData.banks.length-1;while(lo<=hi){const mid=(lo+hi)>>1,b=sceneData.banks[mid];if(id<b.startId)hi=mid-1;else if(id>=b.startId+b.count)lo=mid+1;else{const i=b.indices[id-b.startId],p=id*3;return{id,layerTag:b.layerTag,layerOrder:b.layerOrder,bank:b.bank,bankLabel:b.bankLabel,headIndex:null,neuronIndex:i,bankTotalNeurons:b.axis==="row"?b.tensorRows:b.tensorCols,tensorName:b.tensorName,rowIndex:b.axis==="row"?i:0,colIndex:b.axis==="column"?i:0,outerIndex:b.outerIndex,axis:b.axis,declaredIncidentCount:b.axis==="row"?b.tensorCols:b.tensorRows,position:[sceneData.neuronPositions[p],sceneData.neuronPositions[p+1],sceneData.neuronPositions[p+2]],radius:sceneData.neuronRadii[id],activationNorm:sceneData.neuronNorms[id],meanWeight:sceneData.neuronMeans[id],inDegree:sceneData.neuronInDegrees[id],outDegree:sceneData.neuronOutDegrees[id],colorRgb:[sceneData.neuronColors[p],sceneData.neuronColors[p+1],sceneData.neuronColors[p+2]],isModified:b.isModified};}}
 return null;
}
export function buildNeuron3DSceneData(p:BuildNeuron3DParams):Neuron3DSceneData{
 const shape=p.modelShape??"stack",all=descriptors(p.model),inv=storedMatrixInventory(p.model),active=pageSegments(p,all);
 const banks:NeuronBankDescriptor[]=[],decks:NeuronLayerDeck[]=[],labels:NeuronLabelAnchor[]=[];
 const edgeNames:string[]=[],edgeNamesMap=new Map<string,number>();
 let exactOverrides:Map<number,string>|null=null;
 let maxAbs=0,observed=0,nonfinite=0,focusId:number|null=null;

 // Restrict observedCount to tensors in the active scope (never scan unrelated model tensors).
 const counts=new Map<string,number>();
 let unhydrated=0;
 for(const m of active.scopeDescriptors){
   const c=observedCount(p,m);
   counts.set(m.tensor.name,c);
   if(c<m.total)unhydrated++;
 }

 const gap=p.layoutMode==="exploded"?6.8:3.8;
 const graphCount=active.out.length;
 const bounds:ShapeProjectionBounds={minX:-5,maxX:5,minY:0,maxY:Math.max(2,graphCount*gap),minZ:-3,maxZ:3};
 let minY=Infinity,maxY=-Infinity,radius=0;

 // Pre-pass: compute exact neuron and max edge counts in O(segments) to preallocate TypedArrays directly.
 const segRanges=active.out.map(seg=>computeSegmentAxisRanges(seg));
 let totalNeurons=0;
 let pageDeclared=0;
 for(let sIdx=0;sIdx<active.out.length;sIdx++){
   totalNeurons+=segRanges[sIdx].rows.count+segRanges[sIdx].cols.count;
   pageDeclared+=active.out[sIdx].count;
 }

 const neuronPositions=new Float32Array(totalNeurons*3);
 const neuronColors=new Float32Array(totalNeurons*3);
 const neuronRadii=new Float32Array(totalNeurons);
 const neuronNorms=new Float64Array(totalNeurons);
 const neuronMeans=new Float64Array(totalNeurons);
 const neuronInDegrees=new Int32Array(totalNeurons);
 const neuronOutDegrees=new Int32Array(totalNeurons);
 const squares=new Float64Array(totalNeurons);
 const squareScale=new Float64Array(totalNeurons);

 const rawEdgeFrom=new Int32Array(pageDeclared);
 const rawEdgeTo=new Int32Array(pageDeclared);
 const rawEdgeWeight=new Float64Array(pageDeclared);
 const rawEdgeNumericProjectionExact=new Uint8Array(pageDeclared);
 const rawEdgeKind=new Uint8Array(pageDeclared);
 const rawEdgeTensorIdx=new Uint32Array(pageDeclared);
 const rawEdgeFlatIndex=new Float64Array(pageDeclared);
 const rawEdgeOuterIndex=new Float64Array(pageDeclared);
 const rawEdgeRow=new Float64Array(pageDeclared);
 const rawEdgeCol=new Float64Array(pageDeclared);

 let neuronCursor=0;
 let edgeCursor=0;
 const isExploded=p.layoutMode==="exploded";

 const writeAxisBank=(seg:Segment,range:AxisRanges,axis:"row"|"column",order:number):number=>{
   const startId=neuronCursor,count=range.count,name=seg.m.tensor.name;
   const indices=new Float64Array(count);
   for(let k=0;k<range.r1Len;k++)indices[k]=range.r1Start+k;
   for(let k=0;k<range.r2Len;k++)indices[range.r1Len+k]=range.r2Start+k;
   banks.push({bankIndex:banks.length,startId,count,layerTag:seg.m.groupLabel,layerOrder:order,bank:axis,bankLabel:axis==="row"?"Stored row":"Stored column",headCount:0,tensorName:name,tensorRows:seg.m.rows,tensorCols:seg.m.cols,outerIndex:seg.outer,axis,indices,isModified:p.modifiedTensorNames.has(name)});
   const side=axis==="column"?-1:1,sideSize=Math.max(1,Math.ceil(Math.sqrt(count))),step=9/Math.max(1,sideSize-1);
   const colR=axis==="column"?0.27:0.67,colG=axis==="column"?0.73:0.6,colB=axis==="column"?0.9:1.0;
   const rad=Math.max(0.025,Math.min(0.23,step*0.25));
   const y=order*gap+1.4+side*0.52;
   const zStep=Math.min(0.7,step);
   const rowsInGrid=Math.ceil(count/sideSize);
   const matchFocusBank=active.focus!==null&&active.focus.tensorName===name&&active.focus.outerIndex===seg.outer&&active.focus.axis===axis;
   const focusAxisIdx=matchFocusBank?active.focus!.index:-1;
   for(let j=0;j<count;j++){
     const id=startId+j,i=indices[j];
     const x=count===1?0:(j%sideSize-(sideSize-1)/2)*step;
     const z=count===1?side*1.4:side*1.65+(Math.floor(j/sideSize)-(rowsInGrid-1)/2)*zStep;
     const pos=projectPointToShape(x,y,z,bounds,shape,isExploded);
     const p3=id*3;
     neuronPositions[p3]=pos[0];
     neuronPositions[p3+1]=pos[1];
     neuronPositions[p3+2]=pos[2];
     if(pos[1]<minY)minY=pos[1];
     if(pos[1]>maxY)maxY=pos[1];
     const h=Math.hypot(pos[0],pos[2]);
     if(h>radius)radius=h;
     neuronColors[p3]=colR;
     neuronColors[p3+1]=colG;
     neuronColors[p3+2]=colB;
     neuronRadii[id]=rad;
     if(matchFocusBank&&i===focusAxisIdx)focusId=id;
   }
   neuronCursor+=count;
   return startId;
 };

 for(let order=0;order<active.out.length;order++){
   const seg=active.out[order],{m}=seg,ranges=segRanges[order];
   const rowStartId=writeAxisBank(seg,ranges.rows,"row",order);
   const colStartId=writeAxisBank(seg,ranges.cols,"column",order);
   const short=m.tensor.name.length>42?m.tensor.name.slice(0,18)+"…"+m.tensor.name.slice(-22):m.tensor.name;
   const center=projectPointToShape(0,order*gap+1.1,0,bounds,shape,isExploded);
   decks.push({layerTag:m.groupLabel,layerOrder:order,y:center[1],width:11,depth:6,renderedNeurons:ranges.rows.count+ranges.cols.count,totalNeurons:m.rows+m.cols,accentHex:0x22d3ee,isHighlight:m.tensor.name===p.selectedTensorName,subtitle:short+" · outer "+seg.outer});
   const labelOffsetX=shape==="stack"?7.2:3.5;
   labels.push({text:m.groupLabel,subtext:short+" · outer "+seg.outer,position:[center[0]-labelOffsetX,center[1]+0.85,center[2]+3.1],isHighlight:m.tensor.name===p.selectedTensorName});

   if(seg.count<=0)continue;
   const cap=counts.get(m.tensor.name)??0,base=seg.outer*m.plane,dtype=p.getResolvedDtype?.(m.tensor.name)??m.tensor.dtype,upper=dtype.toUpperCase();
   // Decoding reads only enough own complete raw blocks for the last selected coordinate, never a foreign tensor or repeated prefix.
   const last=seg.incident?(seg.incident.axis==="row"?seg.incident.index*m.cols+seg.start+seg.count-1:(seg.start+seg.count-1)*m.cols+seg.incident.index):seg.start+seg.count-1;
   const raw=ownRaw(p,m),spec=getDtypeSpecForName(dtype);
   const firstR=seg.incident?(seg.incident.axis==="row"?seg.incident.index:seg.start):Math.floor(seg.start/m.cols);
   const firstC=seg.incident?(seg.incident.axis==="row"?seg.start:seg.incident.index):seg.start%m.cols;
   const first=base+firstR*m.cols+firstC,end=Math.min(cap,base+last+1),blockSize=spec.blockElements||1,blockBytes=spec.bytesPerBlock||1;
   const directWide=upper==="F64"||upper==="I32"||upper==="U32"||upper==="I64"||upper==="U64";
   const dv=directWide?new DataView(raw.buffer,raw.byteOffset,raw.byteLength):null;
   const contiguous=!seg.incident||seg.incident.axis==="row";
   let decodedStart=0,decoded:Float32Array=new Float32Array(0),lastBlock=-1,lastValues:Float32Array=new Float32Array(0);
   if(!directWide&&contiguous&&first<end){
     const startBlock=Math.floor(first/blockSize),endBlock=Math.ceil(end/blockSize);
     decodedStart=startBlock*blockSize;
     decoded=decodeTensorBytesToFloat32(raw.subarray(startBlock*blockBytes,endBlock*blockBytes),dtype,(endBlock-startBlock)*blockSize);
   }
   let ti=edgeNamesMap.get(m.tensor.name);
   if(ti===undefined){ti=edgeNames.length;edgeNamesMap.set(m.tensor.name,ti);edgeNames.push(m.tensor.name);}

   const isIncidentRow=seg.incident?.axis==="row";
   const isIncidentCol=seg.incident?.axis==="column";
   const incIdx=seg.incident?.index??0;
   const mCols=m.cols;

   for(let i=0;i<seg.count;i++){
     let r:number,c:number;
     if(isIncidentRow){r=incIdx;c=seg.start+i;}
     else if(isIncidentCol){r=seg.start+i;c=incIdx;}
     else{const flatLocal=seg.start+i;r=Math.floor(flatLocal/mCols);c=flatLocal-r*mCols;}
     const flat=base+r*mCols+c;
     if(flat>=cap)continue;

     let v:number|undefined;
     let projExact=1;
     let exactInt:bigint|undefined;
     if(directWide){
       const off=flat*blockBytes;
       if(upper==="F64")v=dv!.getFloat64(off,true);
       else if(upper==="I32")v=dv!.getInt32(off,true);
       else if(upper==="U32")v=dv!.getUint32(off,true);
       else if(upper==="I64"){exactInt=dv!.getBigInt64(off,true);v=Number(exactInt);projExact=BigInt(v)===exactInt?1:0;}
       else if(upper==="U64"){exactInt=dv!.getBigUint64(off,true);v=Number(exactInt);projExact=BigInt(v)===exactInt?1:0;}
     }else if(contiguous){
       v=decoded[flat-decodedStart];
     }else{
       const block=Math.floor(flat/blockSize);
       if(block!==lastBlock){lastBlock=block;lastValues=decodeTensorBytesToFloat32(raw.subarray(block*blockBytes,(block+1)*blockBytes),dtype,blockSize);}
       v=lastValues[flat%blockSize];
     }
     if(v===undefined)continue;
     observed++;
     if(!Number.isFinite(v)){nonfinite++;continue;}

     const f=lookupAxisId(ranges.cols,colStartId,c);
     const t=lookupAxisId(ranges.rows,rowStartId,r);
     const eIdx=edgeCursor++;
     rawEdgeFrom[eIdx]=f;
     rawEdgeTo[eIdx]=t;
     rawEdgeWeight[eIdx]=v;
     if(exactInt!==undefined){
       if(!exactOverrides)exactOverrides=new Map<number,string>();
       exactOverrides.set(eIdx,exactInt.toString());
     }
     rawEdgeNumericProjectionExact[eIdx]=projExact;
     rawEdgeKind[eIdx]=v<0?EDGE_KIND_INHIBITORY:EDGE_KIND_EXCITATORY;
     rawEdgeTensorIdx[eIdx]=ti;
     rawEdgeFlatIndex[eIdx]=flat;
     rawEdgeOuterIndex[eIdx]=seg.outer;
     rawEdgeRow[eIdx]=r;
     rawEdgeCol[eIdx]=c;

     const absV=Math.abs(v);
     if(absV>maxAbs)maxAbs=absV;
     neuronInDegrees[t]++;neuronOutDegrees[f]++;
     for(let k=0;k<2;k++){
       const id=k===0?t:f,n=neuronInDegrees[id]+neuronOutDegrees[id];
       neuronMeans[id]=neuronMeans[id]*((n-1)/n)+v/n;
       if(absV>squareScale[id]){const ratio=squareScale[id]/absV;squares[id]=1+squares[id]*ratio*ratio;squareScale[id]=absV;}
       else if(squareScale[id]>0){const ratio=absV/squareScale[id];squares[id]+=ratio*ratio;}
     }
   }
 }

 for(let i=0;i<totalNeurons;i++){
   const n=neuronInDegrees[i]+neuronOutDegrees[i];
   if(n>0)neuronNorms[i]=squareScale[i]*Math.sqrt(squares[i]/n);
 }

 const trim=<T extends {subarray(s:number,e:number):T;slice(s:number,e:number):T}>(arr:T):T=>
   edgeCursor===pageDeclared?arr:edgeCursor*2<pageDeclared?arr.slice(0,edgeCursor):arr.subarray(0,edgeCursor);

 const edgeWeight=trim(rawEdgeWeight);
 const edgeAbsNorm=new Float32Array(edgeCursor);
 if(maxAbs>0)for(let i=0;i<edgeCursor;i++)edgeAbsNorm[i]=Math.abs(edgeWeight[i])/maxAbs;

 const missing=pageDeclared-observed;
 if(!Number.isFinite(minY)){minY=0;maxY=0;}

 let cachedExactValues:string[]|null=null;
 const result:Neuron3DSceneData={
   neuronCount:totalNeurons,neuronPositions,neuronColors,neuronRadii,neuronNorms,neuronMeans,neuronInDegrees,neuronOutDegrees,banks,
   edgeCount:edgeCursor,
   edgeFrom:trim(rawEdgeFrom),edgeTo:trim(rawEdgeTo),edgeWeight,
   get edgeExactValue():string[]{
     if(!cachedExactValues){cachedExactValues=new Array<string>(edgeCursor);for(let i=0;i<edgeCursor;i++)cachedExactValues[i]=getEdgeExactValue(result,i);}
     return cachedExactValues;
   },
   edgeNumericProjectionExact:trim(rawEdgeNumericProjectionExact),edgeAbsNorm,edgeKind:trim(rawEdgeKind),
   edgeTensorIdx:trim(rawEdgeTensorIdx),edgeTensorNames:edgeNames,edgeFlatIndex:trim(rawEdgeFlatIndex),
   edgeOuterIndex:trim(rawEdgeOuterIndex),edgeRow:trim(rawEdgeRow),edgeCol:trim(rawEdgeCol),
   decks,labels,
   totalModelNeurons:inv.declaredAxisPositions,totalModelSynapses:inv.declaredCoordinates,
   totalScopeSynapses:active.total,totalScopeNodes:active.nodes,
   renderedNeuronCount:totalNeurons,renderedSynapseCount:edgeCursor,
   hasExactWeightData:edgeCursor>0,unhydratedTensorCount:unhydrated,
   isExact100PercentNeurons:totalNeurons===active.nodes&&active.nodes>0,
   isExact100PercentSynapses:edgeCursor===active.total&&active.total>0,
   synapseScope:active.scope,effectiveSynapseScope:active.scope,
   synapsePage:active.page,totalSynapsePages:active.pages,
   synapseWindowStart:active.start,synapseWindowEnd:active.end,
   focusedNeuronId:focusId,activeLayerTag:active.selected?.groupLabel??"No stored matrix",
   modelShape:shape,architectureKind:"stored-matrix",maxAbsWeight:maxAbs,
   pageDeclaredCoefficients:pageDeclared,pageObservedCoefficients:observed,
   pageNonfiniteCoefficients:nonfinite,pageMissingCoefficients:missing,
   isStoredMatrixEvidence:true,
   sceneBounds:{minY,maxY,radius:Math.max(radius,4),layerCount:graphCount},
 };
 if(exactOverrides)EXACT_VALUE_OVERRIDES.set(result,exactOverrides);
 return result;
}
export function computeConnectedPath(s:Neuron3DSceneData,id:number|null):NeuronPathTrace|null{
 if(id===null||id<0||id>=s.neuronCount)return null;const directNeuronIds=new Set<number>([id]),directEdgeIndices=new Set<number>(),incomingEdges:SynapseEdge[]=[],outgoingEdges:SynapseEdge[]=[];
 for(let i=0;i<s.edgeCount;i++){const f=s.edgeFrom[i],t=s.edgeTo[i];if(f!==id&&t!==id)continue;const w=s.edgeWeight[i],e:SynapseEdge={index:i,fromId:f,toId:t,weight:w,absWeight:Math.abs(w),normalizedStrength:s.edgeAbsNorm[i],kind:w<0?"inhibitory":"excitatory",tensorName:s.edgeTensorNames[s.edgeTensorIdx[i]],outerIndex:s.edgeOuterIndex[i],row:s.edgeRow[i],col:s.edgeCol[i],flatIndex:s.edgeFlatIndex[i],exactValue:getEdgeExactValue(s,i),numericProjectionExact:!!s.edgeNumericProjectionExact[i]};directNeuronIds.add(f===id?t:f);directEdgeIndices.add(i);(t===id?incomingEdges:outgoingEdges).push(e);}
 const order=(a:SynapseEdge,b:SynapseEdge)=>{if((!a.numericProjectionExact||!b.numericProjectionExact)&&/^-?\d+$/.test(a.exactValue)&&/^-?\d+$/.test(b.exactValue)){const abs=(x:string)=>{const v=BigInt(x);return v<0n?-v:v;},x=abs(a.exactValue),y=abs(b.exactValue);return x>y?-1:x<y?1:a.flatIndex-b.flatIndex;}return b.absWeight-a.absWeight||a.flatIndex-b.flatIndex;};incomingEdges.sort(order);outgoingEdges.sort(order);
 return {selectedId:id,directNeuronIds,directEdgeIndices,cascadeNeuronIds:new Set(directNeuronIds),cascadeEdgeIndices:new Set(directEdgeIndices),incomingEdges,outgoingEdges,totalIncomingCount:incomingEdges.length,totalOutgoingCount:outgoingEdges.length};
}
