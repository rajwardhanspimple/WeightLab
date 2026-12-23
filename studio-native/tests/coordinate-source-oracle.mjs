// Reproduce from original, read-only publisher matrices. Never fetches weights.
// APP OLMOE_SHARD03 GRANITE_INSTRUCT_CHECKPOINT OLMOE_ARCHIVE_DIR GRANITE_ARCHIVE_DIR NEW_PRIVATE_DIR
import fs from 'node:fs';import path from 'node:path';import assert from 'node:assert/strict';import crypto from 'node:crypto';import {spawnSync} from 'node:child_process';
const [application,wideFile,narrowFile,wideDir,narrowDir,out]=process.argv.slice(2);if(!out)throw Error('APP OLMOE_SHARD03 GRANITE_INSTRUCT_CHECKPOINT OLMOE_ARCHIVE_DIR GRANITE_ARCHIVE_DIR NEW_PRIVATE_DIR');const app=path.resolve(application);fs.mkdirSync(out);
const sha=b=>crypto.createHash('sha256').update(b).digest('hex'),whole=async p=>{let h=crypto.createHash('sha256');for await(const b of fs.createReadStream(p))h.update(b);return h.digest('hex');};
assert.equal(await whole(wideFile),'a9abac4ac1b55c9adabac721a02fa39971f103eea9a65c310972b1246de76e04');assert.equal(await whole(narrowFile),'ac02591061f1344027a7e7b11dbb4143f75f166c47dc09b742f5de3ab1dde1d1');
function file(p){const fd=fs.openSync(p,'r'),read=(off,n)=>{let b=Buffer.alloc(n);assert.equal(fs.readSync(fd,b,0,n,off),n);return b;};let n=Number(read(0,8).readBigUInt64LE()),h=JSON.parse(read(8,n));return {tensor:(name,shape,off=0,len=0)=>{let q=h[name];assert.deepEqual(q.shape,shape);assert.equal(q.dtype,'BF16');let [a,b]=q.data_offsets;return read(8+n+a+off,len||b-a);}};}
const wide=file(wideFile),narrow=file(narrowFile),bits=new DataView(new ArrayBuffer(4)),decode=b=>{let v=new Float64Array(b.length/2);for(let i=0;i<v.length;i++){bits.setUint32(0,b.readUInt16LE(2*i)*65536);v[i]=bits.getFloat32(0);}return v;};
function weights(s,l,e){if(s){let p='model.layers.'+l+'.mlp.experts.'+e+'.';return ['gate','up','down'].map((n,i)=>wide.tensor(p+n+'_proj.weight',i===2?[2048,1024]:[1024,2048]));}
let p='model.layers.'+l+'.block_sparse_moe.',len=1024*512*2;return [0,1].map((_,i)=>narrow.tensor(p+'input_linear.weight',[32,1024,1024],(2*e+i)*len,len)).concat([narrow.tensor(p+'output_linear.weight',[32,1024,512],e*len,len)]);}
function independent(W,x,h,f,keep,parity){const [g,u,d]=W;let G=new Float64Array(f),U=new Float64Array(f);let source=new Float64Array(h);if(parity<0)source.set(x);else for(let i=0;i<x.length;i++)source[2*i+parity]=x[i];
 for(let j=h-1;j>=0;j--)if(source[j]!==0)for(let t=0;t<keep;t++){G[t]+=source[j]*g[t*h+j];U[t]+=source[j]*u[t*h+j];}
 let y=new Float64Array(h);for(let t=keep-1;t>=0;t--){let z=G[t]/(1+Math.exp(-G[t]))*U[t];for(let j=0;j<h;j++)y[j]+=d[j*f+t]*z;}
 return parity<0?[...y]:Array.from(x,(_,i)=>y[2*i+parity]);}
function hashedProjection(raw,p,f){let hashes=[];for(let role=0;role<3;role++){let b=Buffer.alloc(1024*f*2);for(let j=0;j<1024;j++)for(let k=0;k<f;k++){let s=role===2?(2*j+p)*1024+k:k*2048+2*j+p,d=role===2?j*f+k:k*1024+j;b.writeUInt16LE(raw[role].readUInt16LE(2*s),2*d);}hashes.push(sha(b));}return hashes;}
function ids(n,stride,delta){let b=Buffer.alloc(4*n);for(let i=0;i<n;i++)b.writeUInt32LE(i*stride+delta,4*i);return sha(b);}
const n=1024,rows=[['zero',Array(n).fill(0)],['opposed-endpoints',Array.from({length:n},(_,k)=>k===0?-.75:k===n-1?1.125:0)],['centered-grid',Array.from({length:n},(_,k)=>(((k*19+11)%31)-15)/32)]];
const vec=path.join(out,'inputs.json');fs.writeFileSync(vec,JSON.stringify({schema:'weightlab.probes/1',vectors:rows.map(([label,values])=>({label,values}))}));
const op=(args,status=0)=>{let z=spawnSync(app,args,{encoding:'utf8',timeout:240000,maxBuffer:12e6});if(z.error)throw z.error;assert.equal(z.status,status,z.stderr);return z.stdout;};
let values=0,hashes=0,mx=0,records=[],neg=0;
for(const [l,e,tl,te] of [[12,0,0,0],[15,63,23,31]]){
 let a=path.join(wideDir,'L'+l+'-E'+e+'.moex'),b=path.join(narrowDir,'layer-'+tl+'-expert-'+te+'.moex'),pinA=await whole(a),pinB=await whole(b);
 let wideRaw=weights(true,l,e),W=wideRaw.map(decode),R=weights(false,tl,te).map(decode),r=JSON.parse(op(['--coordinate-projection',a,b,vec]));assert.equal(r.source.archiveSHA256,pinA);assert.equal(r.receiver.archiveSHA256,pinB);assert.equal(r.basisCorrespondence,'unknown; not estimated');assert(!r.canStage&&!r.training&&!r.modifiedCheckpoint);
 const order=['evenFull','evenCrop','oddFull','oddCrop'];assert.deepEqual(r.mapOrder,order);
 for(let k=0;k<4;k++){let p=k>>1,f=k%2?512:1024;let m=r.maps[k];assert.deepEqual([m.gateSHA256,m.upSHA256,m.downSHA256],hashedProjection(wideRaw,p,f));assert.equal(m.inputSourceIndicesU32LESHA256,ids(1024,2,p));assert.equal(m.outputSourceIndicesU32LESHA256,ids(1024,2,p));assert.equal(m.intermediateSourceIndicesU32LESHA256,ids(f,1,0));hashes+=6;}
 for(let i=0;i<rows.length;i++){let [label,x]=rows[i],row=r.vectors[i];assert.equal(row.label,label);let expected={receiver:independent(R,x,1024,512,512,-1)};
  for(let k=0;k<4;k++)expected[order[k]]=independent(W,x,2048,1024,k%2?512:1024,k>>1);
  for(let [name,ys] of Object.entries(expected)){assert.equal(row.coordinates[name].length,n);for(let j=0;j<n;j++){let d=Math.abs(ys[j]-row.coordinates[name][j]);assert(d<2e-12);mx=Math.max(d,mx);values++;}}
  for(let [key,v] of Object.entries(row.deltas)){let [x,y]=key.split('Vs');y=(y==='Full'?x.slice(0,-4)+'Full':y[0].toLowerCase()+y.slice(1));let a=expected[x],b=expected[y],ss=0,ref=0,peak=0;for(let j=0;j<n;j++){let d=a[j]-b[j];ss+=d*d;ref+=b[j]*b[j];peak=Math.max(peak,Math.abs(d));}
    assert(Math.abs(Math.sqrt(ss/n)-v.rms)<2e-12&&Math.abs(peak-v.maxAbs)<2e-12);if(ref===0)assert.equal(v.relativeL2,null);else assert(Math.abs(Math.sqrt(ss/ref)-v.relativeL2)<2e-11);}
 }
 op(['--coordinate-projection',b,a],1);op(['--coordinate-projection',a,a],1);neg+=2;assert.equal(await whole(a),pinA);assert.equal(await whole(b),pinB);records.push({sourceLayer:l,sourceSlot:e,receiverLayer:tl,receiverSlot:te,sourceArchiveSHA256:pinA,receiverArchiveSHA256:pinB,centeredGrid:r.vectors[2].deltas});
}
console.log(JSON.stringify({scope:'Two trained OLMoE→Granite Instruct pairs; independent original BF16 matrix oracle on three synthetic receiver-width inputs. Isolated outputs, not token quality or skill transfer.',comparedOutputCoordinates:values,verifiedMatrixAndIndexHashes:hashes,maxCoordinateDifference:mx,negativeInvocations:neg,records},null,2));
