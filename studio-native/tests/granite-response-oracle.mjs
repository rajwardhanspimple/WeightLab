// Optional offline trained-weight assay. It does not run a whole model or train.
// The reference reads the original pinned fused tensors, never the MOEX matrices.
import fs from 'node:fs';import path from 'node:path';import crypto from 'node:crypto';import assert from 'node:assert/strict';import {execFileSync} from 'node:child_process';import {tmpdir} from 'node:os';
const [exe,model,archiveDir]=process.argv.slice(2);if(!archiveDir)throw Error('usage: node granite-response-oracle.mjs NATIVE_EXE PINNED_MODEL TWO_ARCHIVES_DIR');
const pin='ac02591061f1344027a7e7b11dbb4143f75f166c47dc09b742f5de3ab1dde1d1';let h=crypto.createHash('sha256');for await(const b of fs.createReadStream(model))h.update(b);assert.equal(h.digest('hex'),pin);
let fd=fs.openSync(model,'r');function get(off,n){let b=Buffer.alloc(n),i=0;while(i<n){let t=fs.readSync(fd,b,i,n-i,off+i);assert(t>0);i+=t}return b}
const len=Number(get(0,8).readBigUInt64LE()),base=8+len,header=JSON.parse(get(8,len));let H=1024,F=512;let maxAbsoluteError=0,coords=0,withNonzero=0;
function decode(b){let f=new DataView(new ArrayBuffer(4));let w=new Float64Array(b.length/2);for(let i=0;i<w.length;i++){f.setUint32(0,b.readUInt16LE(i*2)*65536);w[i]=f.getFloat32(0)}return w}
function matrixVec(weights,x,rows,cols,offset=0){let out=new Float64Array(rows);for(let j=0;j<cols;j++)for(let i=0;i<rows;i++)out[i]+=x[j]*weights[offset+i*cols+j];return out}
const fixed=Array.from({length:4},()=>Array(H).fill(0));fixed[1][0]=1;fixed[2][H-1]=1;fixed[3]=fixed[3].map((_,i)=>((i*7+3)%17-8)/8);
const custom=[Array.from({length:H},(_,i)=>(i%13-6)/16)];let work=fs.mkdtempSync(path.join(tmpdir(),'wl-native-probes-'));let cp=path.join(work,'vectors.json');fs.writeFileSync(cp,JSON.stringify({schema:'weightlab.probes/1',vectors:[{label:'independent signed sixteenths',values:custom[0]}]}));
const rms=a=>Math.sqrt(a.reduce((n,z)=>n+z*z,0)/a.length),peak=a=>Math.max(...a.map(Math.abs));function near(a,b){let e=Math.abs(a-b);assert(e<=1e-12+Math.abs(b)*2e-12,'numeric mismatch: '+a+' '+b);return e}
let results=[];for(let [layer,slot] of [[0,0],[23,31]]){let pre='model.layers.'+layer+'.block_sparse_moe.',a=header[pre+'input_linear.weight'],d=header[pre+'output_linear.weight'];assert.deepEqual(a.shape,[32,2*F,H]);assert.deepEqual(d.shape,[32,H,F]);const size=H*F*2;
  let input=decode(get(base+a.data_offsets[0]+slot*2*size,2*size)),down=decode(get(base+d.data_offsets[0]+slot*size,size));let ar=path.join(archiveDir,'layer-'+layer+'-expert-'+slot+'.moex');let pk=0;
  for(let [xs,args] of [[fixed,[]],[custom,[cp]]]){const r=JSON.parse(execFileSync(path.resolve(exe),['--probe-expert',ar,...args]));assert.equal(r.declaredSourceSHA256,pin);assert.equal(r.layer,layer);assert.equal(r.slot,slot);assert.equal(r.probes.length,xs.length);
    for(let k=0;k<xs.length;k++){let x=xs[k],g=matrixVec(input,x,F,H),u=matrixVec(input,x,F,H,F*H),z=g.map((v,i)=>v/(1+Math.exp(-v))*u[i]),y=matrixVec(down,z,H,F);let row=r.probes[k];assert.equal(row.outputCoordinates.length,H);for(let [name,values] of [['input',x],['gate',g],['up',u],['siluTimesUp',z],['output',y]]){near(row[name].rms,rms(values));near(row[name].maxAbs,peak(values))}
      for(let j=0;j<H;j++)maxAbsoluteError=Math.max(maxAbsoluteError,near(row.outputCoordinates[j],y[j]));if(peak(y)>0)withNonzero++;coords+=H;pk=Math.max(pk,peak(y));}}
  results.push({layer,slot,peakAbsoluteResponse:pk});}
assert.equal(coords,10240);assert.equal(withNonzero,8);console.log(JSON.stringify({publisherSHA256:pin,source:'complete pinned Granite raw fused BF16 weights',coordinatesCompared:coords,maxAbsoluteError,results,scope:'ten isolated expert responses on mathematical input vectors, no router or language-model quality test'},null,2));
