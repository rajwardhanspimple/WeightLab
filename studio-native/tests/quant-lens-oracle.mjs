// Authored synthetic shapes/codes, not an external trained quantized checkpoint.
// Usage: node tests/quant-lens-oracle.mjs APP EXISTING-FLOAT-CONTROL.moex EMPTY-OUTPUT-DIRECTORY
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import assert from 'node:assert/strict';
import {execFileSync,spawnSync} from 'node:child_process';
const [app,floating,dir]=process.argv.slice(2);if(!dir)throw Error("Need executable, original float fixture and a new output directory");
fs.mkdirSync(dir);const H=48,F=32,hash=b=>crypto.createHash('sha256').update(b).digest('hex'),dump=(n,b)=>{const p=path.join(dir,n);fs.writeFileSync(p,b,{flag:'wx'});return p;};
const planes=['gate','up','down'],fp32=x=>{const b=Buffer.alloc(4);b.writeFloatLE(x);return b;};
const chunks=[],parts=[];let length=0;
for(const [i,p] of planes.entries()){
 const r=p==='down'?H:F,c=p==='down'?F:H;
 const packed=Buffer.from(Array.from({length:r*c/2},(_,k)=>(k*149+37*i+128)%256));
 const scales=Buffer.from(Array.from({length:r*c/16},(_,k)=>[1,7,8,0x38,0x7e,0x11,0x6c][(k+i)%7]));
 for(const [suffix,dtype,shape,b] of [['weight','U8',[r,c/2],packed],['weight_scale','F8_E4M3',[r,c/16],scales],['weight_scale_2','F32',[1],fp32([.125,.375,1.25][i])],['input_scale','F32',[1],fp32([3,7,13][i])]]){
   chunks.push({role:p+'.'+suffix,dtype,shape,offset:length,length:b.length,sha256:hash(b)});length+=b.length;parts.push(b);
 }
}
const sourceDescriptor={};for(const [i,c] of chunks.entries())sourceDescriptor['model.layers.0.mlp.experts.0.'+c.role.replace(/^(gate|up|down)\./,'$1_proj.')]={dtype:c.dtype,shape:c.shape,data_offsets:[c.offset,c.offset+parts[i].length]};
let sh=Buffer.from(JSON.stringify(sourceDescriptor));sh=Buffer.concat([sh,Buffer.alloc((8-sh.length%8)%8,32)]);const shn=Buffer.alloc(8);shn.writeBigUInt64LE(BigInt(sh.length));const original=Buffer.concat([shn,sh,...parts]);dump('synthetic-role-source.safetensors',original);
const originalControl=fs.readFileSync(floating),manifest=JSON.parse(originalControl.subarray(64,64+originalControl.readUInt32LE(8)));
manifest.source={...manifest.source,checkpoint:'weightlab/authored-quant-lens-control',revision:'h48-f32-v1',sha256:hash(original),basisSha256:hash('synthetic offline test coordinates; no compatibility assertion'),hidden:H,intermediate:F,precision:'NVFP4'};
manifest.contract.quantization='e2m1-low-first+e4m3-block16+f32-weight-and-input-scales';manifest.chunks=chunks;
function wrap(m,pp){const h=Buffer.from(JSON.stringify(m)),z=Buffer.alloc(64);z.write('MOEX',0);z[4]=2;z.writeUInt32LE(h.length,8);Buffer.from(hash(h),'hex').copy(z,12);return {b:Buffer.concat([z,h,...pp]),base:64+h.length};}
const {b,base}=wrap(manifest,parts),file=dump('authored-nvfp4.moex',b);
const run=(f,p,r,j)=>JSON.parse(execFileSync(app,['--inspect-quant-block',f,p,String(r),String(j)],{encoding:'utf8'}));
const micro=n=>(n<8?n/512:2**((n>>3)-7)*(1+(n&7)/8));
const fp4=n=>{const e=(n>>1)&3,m=n&1;return (n&8?-1:1)*(e===0?m/2:2**(e-1)*(1+m/2));};
const nib=new Set, micros=new Set,roleStats={};let count=0,blocks=0,negZeros=0;
for(const [i,p] of planes.entries()){
 const rows=p==='down'?H:F,cols=p==='down'?F:H,j=i*4,global=parts[j+2].readFloatLE(),input=parts[j+3].readFloatLE(),upper=Math.max(...parts[j+1].map(x=>x));
 for(let r=0;r<rows;r++)for(let bi=0;bi<cols/16;bi++){
   const o=run(file,p,r,bi),si=r*(cols/16)+bi,code=parts[j+1][si],factor=micro(code);blocks++;micros.add(code);
   assert.deepEqual([o.schema,o.rows,o.columns,o.row,o.block,o.firstColumn,o.entries.length],['weightlab.nvfp4-block/1',rows,cols,r,bi,bi*16,16]);assert.equal(o.weightScaleByte,code);assert.equal(o.scaleArchiveOffset,String(base+chunks[j+1].offset+si));assert.equal(o.e4m3WeightScale,factor);assert.equal(o.f32WeightScale2,global);assert.equal(o.f32InputScaleNotApplied,input);assert.equal(o.projectionWeightAxisBound,6*micro(upper)*global);
   for(let k=0;k<16;k++){const col=bi*16+k,pi=r*(cols/2)+(col>>1),byte=parts[j][pi],raw=(byte>>(4*(col%2)))%16,v=fp4(raw),entry=o.entries[k];assert.deepEqual([entry.column,entry.packedByte,entry.archiveByteOffset,entry.nibble,entry.code,entry.negativeZeroCode],[col,byte,String(base+chunks[j].offset+pi),col%2?'high':'low',raw,raw===8]);assert.equal(entry.unscaledE2M1,v||0);assert.equal(entry.decodedWeight,(v*factor*global)||0);nib.add(raw);count++;negZeros+=Number(raw===8);}
 }
 roleStats[p]={rows,columns:cols,globalWeightScale:global,storedInputScale:input,checkedWeights:rows*cols};
}
const bad=(f,p,r,bl)=>{const proc=spawnSync(app,['--inspect-quant-block',f,p,''+r,''+bl],{encoding:'utf8'});assert.equal(proc.status,1);assert.equal(proc.stdout,'');};
bad(file,'down',H,0);bad(file,'gate',0,H/16);bad(file,'gate',-1,0);bad(file,'other',0,0);bad(floating,'gate',0,0);
const badBytes=Buffer.from(b);badBytes[base+3]^=128;bad(dump('changed-payload.moex',badBytes),'gate',0,0);
const omitted=structuredClone(manifest);omitted.chunks.pop();bad(dump('missing-role.moex',wrap(omitted,parts.slice(0,-1)).b),'up',0,0);
for(const q of [0,127,128]){const m=structuredClone(manifest),pp=parts.slice();pp[1]=Buffer.from(pp[1]);pp[1][0]=q;m.chunks[1].sha256=hash(pp[1]);bad(dump('invalid-scale-'+q+'.moex',wrap(m,pp).b),'gate',0,0);}
assert.equal(nib.size,16);assert.equal(count,4608);assert.equal(blocks,288);assert.equal(hash(fs.readFileSync(file)),hash(b));
console.log(JSON.stringify({scope:'Independent synthetic, row-major H48 F32-intermediate NVFP4 weight-storage oracle; no trained quantized model or runtime result.',sourceSHA256:hash(original),archiveSHA256:hash(b),checkedWeights:count,checkedBlocks:blocks,negativeZeroCodeCount:negZeros,quantizedCodeCount:nib.size,e4m3Bytes:[...micros].sort((a,b)=>a-b),roles:roleStats,negativeRefusals:10,baseSourceUnchanged:hash(fs.readFileSync(path.join(dir,'synthetic-role-source.safetensors')))===hash(original),quantizedInference:false},null,2));
