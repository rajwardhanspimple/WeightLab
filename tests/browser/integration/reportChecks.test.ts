import assert from 'node:assert/strict';
import test from 'node:test';
import {readExpertReport, readSimulationReport} from '../../../src/engines/experts/reportChecks';
import deepseek from '../../../src/data/expert-zero/deepseek.json' with {type:'json'};
import kimi from '../../../src/data/expert-zero/kimi.json' with {type:'json'};
import qwen from '../../../src/data/expert-zero/qwen4.json' with {type:'json'};
import inkling from '../../../src/data/expert-zero/inkling.json' with {type:'json'};
import blocked from '../../../src/data/expert-zero/slot0.json' with {type:'json'};

test('Expert Zero keeps the recorded decisions, rejects contradictory blends and failed improvements', () => {
  for (const r of [deepseek,kimi,qwen,inkling,blocked]) assert.equal(readExpertReport(r).status,r.status);
  const {comparison,blends,router} = deepseek;
  assert.throws(() => readExpertReport({...deepseek,comparison:{...comparison,expertZero:comparison.original}}));
  assert.throws(() => readExpertReport({...deepseek,router:{...router,hits:deepseek.holdoutRows+1}}));
  assert.throws(() => readExpertReport({...deepseek,blends:[{...blends[0],selected:true,blocks:['output spike']}]}));
  const broken = JSON.parse(JSON.stringify(deepseek));
  broken.blends[0].selected = 'false';
  assert.throws(() => readExpertReport(broken));
});

test('replay checks recompute score and routing arithmetic from the recorded holdout', () => {
  const replay = {...deepseek, schema:'weightlab.simulation/1' as const, layer:deepseek.target.layer,slot:deepseek.target.slot,
    source:deepseek.source.repo,mode:'projected donor student', alternatives:[]};
  assert.equal(readSimulationReport(replay),replay);
  assert.throws(() => readSimulationReport({...replay,replayScore:100}));
  assert.throws(() => readSimulationReport({...replay,router:{...replay.router,churn:.25}}));
  assert.throws(() => readSimulationReport({...replay,router:{...replay.router,newlyRouted:1}}));
  assert.throws(() => readSimulationReport({...replay,status:'blocked'}));
  assert.throws(() => readSimulationReport({...replay,routerChanged:false}));
});

test('whole-model scores cannot be awarded from general controls alone', () => {
  const partial = JSON.parse('{"schema":"weightlab.benchmark/1","baselineScore":0,"modelScore":100,"alarms":[],"tasks":{"general":{"count":100,"before":0,"after":0,"afterRates":{"hallucinated":1,"failed":1}}}}');
  assert.throws(() => readSimulationReport(partial));
});
