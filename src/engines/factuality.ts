import {decodeTensorBytesToFloat32, encodeScalarFloatBytes} from '../core/formats/quantCodecs';

type Point = {row:number; col:number; value:number};
export type Scan = {count:number; invalid:number; rms:number; peaks:Point[]; energyShare:number};

// O(1) auxiliary space. Yield between chunks so a large tensor cannot lock the inspector.
export async function scanWeights(values:Float32Array, rows:number, cols:number, slice:number, signal:AbortSignal) {
  const count=rows*cols, start=count*slice;
  if(![rows,cols,count].every(n=>Number.isSafeInteger(n)&&n>0) || !Number.isSafeInteger(slice) ||
    slice<0 || start+count>values.length) throw Error('Select a complete numeric slice.');
  let sum=0, invalid=0;
  const peaks:Point[]=[];
  for(let i=0;i<count;++i) {
    if(i%262144===0) {
      if(i) await new Promise<void>(resolve=>setTimeout(resolve,0));
      signal.throwIfAborted();
    }
    const value=values[start+i];
    if(!Number.isFinite(value)) { invalid++; continue; }
    sum+=value*value;
    if(!value || (peaks.length===6 && Math.abs(value)<=Math.abs(peaks[5].value))) continue;
    const point={row:Math.floor(i/cols), col:i%cols, value};
    let at=peaks.length;
    while(at>0 && Math.abs(peaks[at-1].value)<Math.abs(value)) at--;
    peaks.splice(at,0,point);
    if(peaks.length>6) peaks.pop();
  }
  return {count,invalid,rms:Math.sqrt(sum/Math.max(1,count-invalid)),peaks,
    energyShare:sum ? peaks.reduce((s,p)=>s+p.value*p.value,0)/sum : 0};
}

export function previewWeight(value:number, gain:number, dtype:string) {
  if(!['F32','F16','BF16'].includes(dtype) || !Number.isFinite(value) || !(gain>=.8 && gain<=1.2)) return null;
  const result=decodeTensorBytesToFloat32(encodeScalarFloatBytes(value*gain,dtype),dtype,1)[0];
  return Number.isFinite(result)?result:null;
}

type Score = {count:number;correct:number;confidentErrors:number;brier:number;meanConfidence:number};
type Channel = {layer:number;column:number;peakRow:number;tensor:string;contrast:number;onError:number;onCorrect:number};
export type Evidence = {
  schema:string; model:string;modelSha256:string;dataset:string;datasetSha256:string;
  calibrationCount:number;calibrationErrors:number;temperature:number;channels:Channel[];
  intervention:{layer:number;column:number;gain:number;tensor:string;shape:number[];dtype:string;tensorSha256:string};
  errorRisk?:{train:number;heldOut:number;neuralWeight:number;reviewCount:number;errors:number;
    baselineBrier:number;neuralBrier:number;selectedBrier:number;baselineHits:number;selectedHits:number}|null;
  before:Score;after:Score;calibrated:Score;fixed:number;broken:number;blocks:string[];
  errors:{index:number;correct:boolean;afterCorrect:boolean;confidence:number;afterConfidence:number}[];
};
const natural=(n:number)=>Number.isSafeInteger(n)&&n>=0;
const unit=(n:number)=>Number.isFinite(n)&&n>=0&&n<=1;
const confidence=(n:number)=>unit(n)&&n>=.5;

export function readEvidence(r:Evidence):Evidence {
  const fail=Error('Choose an intact WeightLab factuality report.');
  const i=r?.intervention, n=r?.before?.count;
  if(r?.schema!=='weightlab.factuality/1' || !i || typeof r.model!=='string'||typeof r.dataset!=='string'||
    ![r.modelSha256,r.datasetSha256,i.tensorSha256].every(v=>typeof v==='string'&&/^[a-f0-9]{64}$/.test(v))||
    !natural(n)||n<32||n>1024||r.calibrationCount!==n||!natural(r.calibrationErrors)||r.calibrationErrors<8||r.calibrationErrors>n-8||
    !Number.isFinite(r.temperature)||r.temperature<=0||!natural(r.fixed)||!natural(r.broken)||
    ![r.before,r.after,r.calibrated].every(s=>s?.count===n&&natural(s.correct)&&natural(s.confidentErrors)&&
      s.correct+s.confidentErrors<=n&&unit(s.brier)&&confidence(s.meanConfidence))||
    r.before.correct+r.fixed-r.broken!==r.after.correct||r.fixed>n-r.before.correct||r.broken>r.before.correct||
    r.before.correct!==r.calibrated.correct||!Array.isArray(i.shape)||i.shape.length!==2||
    !i.shape.every(d=>natural(d)&&d>0)||!natural(i.column)||i.column>=i.shape[1]||
    !['F16','F32','BF16'].includes(i.dtype)||!Number.isFinite(i.gain)||i.gain<.8||i.gain>1.2||i.gain===1||
    !Array.isArray(r.channels)||!r.channels.length||r.channels.length>512||
    !r.channels.every(c=>natural(c.layer)&&c.layer<r.channels.length&&natural(c.column)&&natural(c.peakRow)&&
      c.tensor===`model.layers.${c.layer}.mlp.down_proj.weight`&&
      [c.onError,c.onCorrect,c.contrast].every(Number.isFinite)&&c.onError>=0&&c.onCorrect>=0)||
    new Set(r.channels.map(c=>c.layer)).size!==r.channels.length||
    !r.channels.some(c=>i.layer===c.layer&&c.tensor===i.tensor&&c.column<i.shape[1]&&c.peakRow<i.shape[0])||
    !Array.isArray(r.blocks)||!r.blocks.every(b=>typeof b==='string')||
    (!r.blocks.length&&(r.after.correct<r.before.correct||r.after.confidentErrors>r.before.confidentErrors||
       r.before.brier-r.after.brier<.001))||
    !Array.isArray(r.errors)||r.errors.length!==Math.min(12,n-r.before.correct+r.broken)||
    new Set(r.errors.map(e=>e.index)).size!==r.errors.length||
    !r.errors.every(e=>natural(e.index)&&(!e.correct||!e.afterCorrect)&&
      typeof e.correct==='boolean'&&typeof e.afterCorrect==='boolean'&&confidence(e.confidence)&&confidence(e.afterConfidence)))
    throw fail;
  // The table contains up to twelve errors, so it cannot exceed the totals from the full replay.
  if (r.errors.filter(e=>e.correct).length>r.broken ||
      r.errors.filter(e=>e.afterCorrect).length>r.fixed ||
      r.errors.filter(e=>!e.correct&&!e.afterCorrect).length>n-r.before.correct-r.fixed ||
      r.errors.filter(e=>!e.correct&&e.confidence>=.8).length>r.before.confidentErrors ||
      r.errors.filter(e=>!e.afterCorrect&&e.afterConfidence>=.8).length>r.after.confidentErrors) throw fail;
  const risk=r.errorRisk;
  if(risk!=null && (risk.train!==n||risk.heldOut!==n||risk.errors!==n-r.before.correct||
     risk.reviewCount!==Math.floor(n/4)||![0,.125,.25,.5,1].includes(risk.neuralWeight)||
     ![risk.baselineBrier,risk.neuralBrier,risk.selectedBrier].every(unit)||
     Math.abs(risk.baselineBrier-r.calibrated.brier)>1e-7||
     (risk.neuralWeight===0&&(risk.selectedBrier!==risk.baselineBrier||risk.selectedHits!==risk.baselineHits))||
     ![risk.baselineHits,risk.selectedHits].every(h=>natural(h)&&h<=Math.min(risk.errors,risk.reviewCount)
       &&risk.reviewCount-h<=r.before.correct))) throw fail;
  return r;
}
