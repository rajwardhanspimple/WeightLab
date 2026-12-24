// Independent original-file range and MXFP4 reader; never fetches files or writes weights.
// node tests/kimi-source-words.mjs RAW_HEADER SLICE MAP_JSON BLOCK_JSON [...]
import fs from 'node:fs';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';
const [header,region,map,...cases]=process.argv.slice(2);if(!map||!cases.length)throw Error('Expected RAW_HEADER SLICE MAP_JSON BLOCK_JSON(s)');
const load=p=>fs.readFileSync(p),sha=b=>createHash('sha256').update(b).digest('hex'),hdr=load(header),h=JSON.parse(hdr),raw=load(region),out=JSON.parse(load(map)),first=1268562960;
assert.equal(sha(hdr),'b91d17c110908e42f20e36949c0267fa43248364201a81a6db57dace3bf29776');assert.equal(sha(raw),'627e8079e3ac133a93d922cae5813378a3c8b74dcf984efb3cfc22196453f684');assert.equal(out.regionSHA256,sha(raw));assert.equal(out.wholeShardVerified,false);
const nib=(b,j)=>j%2?b>>>4:b%16, fp4=x=>{let n=x&7,mag=n<2?n/2:(1+(n&1)/2)*2**((n>>1)-1);return x&8?-mag:mag;};
let compared=0,tiles=0,allNegativeZero=0,decodedGroupValues=0,planes=[];let refs=new Map;
for(const m of out.matrices){
 let name='language_model.model.layers.1.block_sparse_moe.experts.0.'+m.matrix,
    packed=h[name+'.weight_packed'],sc=h[name+'.weight_scale'],base=8+hdr.length,start=base+packed.data_offsets[0],sb=base+sc.data_offsets[0],width=2*packed.shape[1],rows=packed.shape[0],groups=sc.shape[1];
 assert.equal(width/32,groups);assert.equal(rows,m.rows);let hist=Array(16).fill(0),exp=Array(256).fill(0),z=Array.from({length:128},()=>({n:0,sum:0,bad:0}));for(let row=0;row<rows;row++)for(let g=0;g<groups;g++){
  let e=raw[sb-first+row*groups+g],factor=e===255?null:2**(e-127);exp[e]++;let tile=z[Math.floor(row*8/rows)*16+Math.floor(g*16/groups)];
  for(let j=0;j<32;j++){let q=nib(raw[start-first+(row*groups+g)*16+(j>>>1)],j);hist[q]++;if(factor===null)tile.bad++;else {tile.n++;tile.sum+=Math.abs(fp4(q))*factor;}compared++;}
 }
 assert.deepEqual(hist,m.nibbleHistogram);assert.deepEqual(exp,m.e8m0Histogram);allNegativeZero+=hist[8];for(let i=0;i<128;i++){let t=m.tiles[i],v=z[i];assert.equal(t.finiteWords,v.n);assert.equal(t.unavailableWords,v.bad);assert.equal(t.meanAbs,v.n?v.sum/v.n:null);tiles++;}
 refs.set(m.matrix,{width,rows,groups,start,sb});planes.push({matrix:m.matrix,totalWords:width*rows,signedZeroWords:hist[8],minimumExponentByte:exp.findIndex(x=>x>0),maximumExponentByte:exp.findLastIndex(x=>x>0)});
}
for(const file of cases){let b=JSON.parse(load(file)),{groups,start,sb}=refs.get(b.matrix),at=b.row*groups+b.group,scale=raw[sb-first+at];assert.equal(b.rawE8M0,scale);
 assert.equal(+b.scaleByteOffset,sb+at);assert.equal(+b.packedBegin,start+at*16);assert.equal(b.rawPackedHex,raw.subarray(start-first+at*16,start-first+(at+1)*16).toString('hex'));
 for(let j=0;j<32;j++){let byte=start+at*16+(j>>>1),code=nib(raw[byte-first],j),v=b.values[j];assert.equal(v.column,b.group*32+j);assert.equal(v.rawCode,code);assert.equal(+v.packedSourceByte,byte);assert.equal(v.nibble,j%2?'high':'low');assert.equal(v.signedZero,code===8);const expected=scale===255?null:(fp4(code)*2**(scale-127)||0);assert.equal(v.scaledValue,expected);decodedGroupValues++;}
}
console.log(JSON.stringify({scope:'Kimi L1/E0 original six-plane range and pinned metadata, no whole-file or model inference.',regionSHA256:sha(raw),physicalCoefficientsCompared:compared,independentTileMeansCompared:tiles,individualBlockCoefficientsCompared:decodedGroupValues,negativeZeroCodes:allNegativeZero,planes},null,2));
