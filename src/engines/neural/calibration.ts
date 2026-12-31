/** Offline activation experiments. No mutation, patch generation, or model score. */
import {sha256BytesHex} from '../../core/sha256';
import {dequantizeBlock} from '../../core/formats/quantCodecs';
import {quantizeNvfp4BlockLocalHessian} from '../quantization/localHessianQuant';
import {fwhtNormalized, rotateRowsHadamard} from '../quantization/fwhtRotation';
import {rectangularProcrustes} from '../translation/procrustesTransport';
import type {Profile} from './routeAdvice';

export type Dispatch = {id:string; label:string; routes:number[][]};
function check(ok:boolean): asserts ok {
  if(!ok) throw Error('Provide finite, aligned observations from this exact routing experiment.');
}

/** Rebind the original training order and actual dispatch fractions to both report digests. */
export function activationWeights(profile:Profile, cases:Dispatch[]) {
  const r=profile.report;
  check(cases.length===r.train+r.holdout && new Set(cases.map(c=>c.id)).size===cases.length);
  const ids=JSON.stringify(cases.map(c=>[c.id,c.label])).replace(/[^\x20-\x7e]/g,
    ch=>'\\u'+ch.charCodeAt(0).toString(16).padStart(4,'0'));
  check(sha256BytesHex(new TextEncoder().encode(ids))===r.sampleSha256);
  const rates=new DataView(new ArrayBuffer(cases.length*r.width*8));
  const energy=new Float64Array(r.train);
  const counts=new Uint32Array(r.width);
  for(let i=0;i<cases.length;i++){
    const {routes,label}=cases[i];
    const group=r.groups.findIndex(g=>g.label===label);
    check(group>=0&&routes.length>0&&routes.length<=4096);
    counts.fill(0);
    for(const token of routes){
      check(token.length===r.top&&new Set(token).size===r.top);
      for(const j of token){
        check(Number.isInteger(j)&&j>=0&&j<r.width);
        counts[j]++;
      }
    }
    for(let j=0;j<r.width;j++){
      const rate=counts[j]/routes.length;
      rates.setFloat64((i*r.width+j)*8,rate,true);
      if(i<r.train) energy[i]+=Math.abs(profile.slots[j].signature[group])*rate;
    }
  }
  check(sha256BytesHex(new Uint8Array(rates.buffer))===r.ratesSha256);
  // At most 2x weight. Retain every calibration observation, even on a silent slot.
  const mean=energy.reduce((s,x)=>s+x,0)/r.train;
  return energy.map(x=>mean>0?1+x/(mean+x):1);
}

function weighted(values:Float32Array, weights:Float64Array) {
  const cols=values.length/weights.length;
  check(weights.length>=64&&weights.length<=8192&&Number.isInteger(cols)&&cols>0&&cols<=256&&
    weights.every(v=>v>=1&&v<=2)&&values.every(Number.isFinite));
  return values.map((v,i)=>v*Math.sqrt(weights[Math.floor(i/cols)]));
}

export function alignedTransport(src:Float32Array,tgt:Float32Array,weights:Float64Array,srcWidth:number,tgtWidth:number) {
  check(src.length===weights.length*srcWidth&&tgt.length===weights.length*tgtWidth);
  const a=weighted(src,weights), b=weighted(tgt,weights), n=weights.length;
  return {plain:rectangularProcrustes(src,tgt,n,a.length/n,b.length/n),
    focused:rectangularProcrustes(a,b,n,a.length/n,b.length/n)};
}

/** One real GGUF NVFP4 block. Rotate activations and weights together, then score
 * deployed dot products on a disjoint slice. Rotated bytes are never exported. */
export function quantizationAudit(block:Float32Array, inputs:Float32Array, weights:Float64Array) {
  const n=inputs.length/64, split=weights.length;
  check(block.length===64&&block.every(Number.isFinite)&&Number.isInteger(n)&&n>=split+32&&n<=8192);
  const train=inputs.subarray(0,split*64), test=inputs.subarray(split*64);
  check(test.every(Number.isFinite));
  function evaluate(calibration:Float32Array, rotated:boolean) {
    const x=rotated?rotateRowsHadamard(calibration,split,64):calibration;
    const grams=Array.from({length:4},()=>new Float64Array(256));
    for(let row=0;row<split;row++) for(let b=0;b<4;b++){
      const k=row*64+b*16;
      for(let i=0;i<16;i++) for(let j=0;j<16;j++) grams[b][16*i+j]+=x[k+i]*x[k+j];
    }
    const w=rotated?fwhtNormalized(block):block;
    const q=quantizeNvfp4BlockLocalHessian(w,grams,{exhaustive:true});
    const decoded=dequantizeBlock(q.bytes,'NVFP4');
    const restored=rotated?fwhtNormalized(decoded):decoded;
    let sum=0;
    for(let i=0;i<test.length;i+=64){
      let delta=0;
      for(let j=0;j<64;j++) delta+=test[i+j]*(restored[j]-block[j]);
      sum+=delta*delta;
    }
    check(Number.isFinite(sum));
    return sum/(n-split);
  }
  const focused=weighted(train,weights);
  return {holdout:n-split,plain:evaluate(train,false),focused:evaluate(focused,false),
    rotated:evaluate(train,true),rotatedFocused:evaluate(focused,true)};
}
