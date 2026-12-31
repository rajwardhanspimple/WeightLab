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

test('channel mixes require matching measured controls, slots and preserved decisions',async()=>{
  const {default:run}=await import('../../../src/data/expert-zero/channel-mix.json',{with:{type:'json'}});
  assert.equal(readExpertReport(run).channelComparison?.channels,128);
  const c=run.channelComparison;
  for(const change of [
    {...c,channels:c.channels+1}, {...c,hits:c.hits+1},
    {...c,previous:c.candidate},
    {...c,candidate:{...c.candidate,drift:0}},
    {...c,candidate:{...c.candidate,error:c.candidate.error/2}}
  ]) assert.throws(()=>readExpertReport({...run,channelComparison:change}));
  assert.throws(()=>readExpertReport({...run,channelComparison:undefined}));
});

test('full-model reports preserve regression flags and cannot issue a model score',async()=>{
  const {readFullTrial}=await import('../../../src/engines/experts/reportChecks');
  const {default:trial}=await import('../../../src/data/full-model.json',{with:{type:'json'}});
  assert.equal(readFullTrial(trial).fixed,1);
  for (const edit of [{blocks:[]},{changed:0},{broken:1},{restored:false},{modelScore:100}]) {
    assert.throws(()=>readFullTrial({...trial,...edit} as typeof trial));
  }
});
