import test from 'node:test';
import assert from 'node:assert/strict';
import {readEvidence, scanWeights, previewWeight} from '../../../src/engines/factuality';
import recorded from '../../../src/data/qwen-factuality.json' with {type:'json'};
import {readQwenWeights} from '../../../src/data/qwenWeights';
import {decodeTensorBytesToFloat32} from '../../../src/core/formats/quantCodecs';

test('an externally supplied run cannot hide a failed intervention or impossible counts',()=>{
  assert.equal(readEvidence(recorded).before.count,128);
  assert.throws(()=>readEvidence({...recorded,blocks:[]}));
  assert.throws(()=>readEvidence({...recorded,after:{...recorded.after,correct:129}}));
  assert.throws(()=>readEvidence({...recorded,intervention:{...recorded.intervention,column:4864}}));
  assert.throws(()=>readEvidence({...recorded,channels:recorded.channels.slice(2)}));
});

test('scan respects slice offsets and scans the real Qwen excerpt without modifying it',async()=>{
  const file=await readQwenWeights();
  const start=Number(new DataView(file.buffer,file.byteOffset).getBigUint64(0,true))+8;
  const data=decodeTensorBytesToFloat32(file.subarray(start),'BF16',12288);
  const backup=data.slice();
  const ctrl=new AbortController();
  const s=await scanWeights(data,64,64,1,ctrl.signal);
  assert.equal(s.invalid,0);
  assert.equal(s.peaks.length,6);
  assert.equal(Math.abs(s.peaks[0].value),Math.max(...data.slice(4096,8192).map(Math.abs)));
  for(const p of s.peaks)assert.equal(data[4096+p.row*64+p.col],p.value);
  assert.equal(previewWeight(s.peaks[0].value,1,'BF16'),s.peaks[0].value);
  assert.equal(previewWeight(s.peaks[0].value,1.3,'BF16'),null);
  assert.equal(previewWeight(s.peaks[0].value,1,'NVFP4'),null);
  await assert.rejects(scanWeights(data,64,64,3,ctrl.signal));
  ctrl.abort();
  await assert.rejects(scanWeights(data,64,64,0,ctrl.signal));
  assert.deepEqual(data,backup);
});

test('factuality reports require possible binary confidence, channel coordinates and error examples', () => {
  const {errors,channels,before} = recorded;
  assert.throws(()=>readEvidence({...recorded,before:{...before,meanConfidence:.25}}));
  assert.throws(()=>readEvidence({...recorded,channels:[{...channels[0],peakRow:recorded.intervention.shape[0]},...channels.slice(1)]}));
  assert.throws(()=>readEvidence({...recorded,errors:[errors[0],...errors.slice(0,-1)]}));
  assert.throws(()=>readEvidence({...recorded,errors:[{...errors[0],correct:true,afterCorrect:true},...errors.slice(1)]}));
  assert.throws(()=>readEvidence({...recorded,errors:[{...errors[0],afterCorrect:true},...errors.slice(1)]}));
});
