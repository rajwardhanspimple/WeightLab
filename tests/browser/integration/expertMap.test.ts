import assert from 'node:assert/strict';
import test from 'node:test';
import {readExpertMap} from '../../../src/engines/experts/expertMap';
import olmo from '../../../src/data/expert-maps/olmoe.json' with {type:'json'};
import qwen from '../../../src/data/expert-maps/qwen4.json' with {type:'json'};

test('recorded classifier scores agree with independent held-out denominators',()=>{
  assert.equal(readExpertMap(olmo).groups.reduce((n,g)=>n+g.correct,0),216);
  assert.equal(readExpertMap({expertMap:qwen}).holdout,4023);
  for (const r of [olmo,qwen]) {
    assert.ok(r.balancedAccuracy>r.baselineAccuracy && r.baselineAccuracy>r.nullAccuracy);
    assert.ok(r.groups.some(g=>g.slots.some(s=>!s.supported)));
  }
});

test('import refuses inflated scores, unsupported claims, bad slots and duplicate labels',()=>{
  for (const change of [
    (r:typeof qwen)=>{ r.balancedAccuracy=1; },
    (r:typeof qwen)=>{ r.groups[0].slots[0].supported=false; },
    (r:typeof qwen)=>{ r.groups[0].slots[0].readoutDrop=-1; },
    (r:typeof qwen)=>{ r.groups[0].slots[0].slot=r.width; },
    (r:typeof qwen)=>{ r.groups[0].label=r.groups[1].label; },
    (r:typeof qwen)=>{ r.groups[0].slots[0].support=0; },
  ]) {
    const report=structuredClone(qwen);
    change(report);
    assert.throws(()=>readExpertMap(report));
  }
});
