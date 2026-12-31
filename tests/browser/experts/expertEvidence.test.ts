import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { ExpertEvidenceReadout, ExpertEvidenceWorkspace } from '../../../src/components/experts/ExpertEvidenceWorkspace';
import {
  EXPERT_EVIDENCE_MODELS, EXPERT_EVIDENCE_PAIRS, EXPERT_EVIDENCE_STUDIES, inspectExpertEvidence,
  matchesOriginalEvidenceReceipt, matchesRecordedEvidence, matchesReviewedProjection,
  type ExpertEvidenceId,
} from '../../../src/core/evidence/expertEvidence';
import { REVIEWED_EXPERT_RECEIPTS } from '../../../src/core/evidence/expertEvidenceReceipts';

const receipts = REVIEWED_EXPERT_RECEIPTS;
const bytesOf = (path: string) => readFileSync(new URL(`../../../${path}`, import.meta.url));
const gitBlob = (content: Buffer) => createHash('sha1')
  .update(`blob ${content.length}\0`).update(content).digest('hex');

test('six allowlisted historical receipt projections match exact original Git blob identities', () => {
  assert.equal(Object.keys(receipts).length, 6);
  for (const [id, saved] of Object.entries(receipts)) {
    const raw = bytesOf(saved.path);
    assert.equal(gitBlob(raw), saved.gitBlob, saved.path);
    assert.ok(matchesOriginalEvidenceReceipt(id as ExpertEvidenceId, JSON.parse(raw.toString('utf8'))), saved.path);
    assert.ok(matchesRecordedEvidence(id as ExpertEvidenceId, saved), saved.path);
  }
  assert.equal(new Set(EXPERT_EVIDENCE_STUDIES.map(row => row.id)).size, 6);
  assert.equal(EXPERT_EVIDENCE_PAIRS.length, 5);
});

test('all exact publisher model IDs and revisions have an existing cited source document', () => {
  assert.equal(EXPERT_EVIDENCE_MODELS.length, 5);
  for (const model of EXPERT_EVIDENCE_MODELS) {
    const doc = bytesOf(model.identityDoc).toString('utf8');
    assert.ok(doc.includes(model.id), model.id);
    assert.ok(doc.includes(model.revision), model.revision);
  }
});

test('every declared evidence pair is recorded without a compatibility claim or model-operation flag', () => {
  for (const pair of EXPERT_EVIDENCE_PAIRS) {
    const view = inspectExpertEvidence(pair.source, pair.receiver);
    assert.equal(view.state, 'recorded');
    assert.ok(view.studies.length > 0);
    assert.equal(view.source?.id, pair.source);
    assert.equal(view.receiver?.id ?? null, pair.receiver);
    assert.match(view.reason, /No implemented compatible target/);
    assert.equal(Object.hasOwn(view, 'canStage'), false);
    assert.equal(Object.hasOwn(view, 'compatible'), false);
  }
  const sourceOnly = inspectExpertEvidence('moonshotai/Kimi-K3.1-Pro', null);
  assert.equal(sourceOnly.studies.length, 1);
  assert.equal(sourceOnly.studies[0].scope, 'Source arithmetic only');
  assert.equal(sourceOnly.receiver, null);
});

test('unknown model names, case or unreviewed exact pair stay unknown', () => {
  for (const [source, target] of [
    ['Qwen 3.1 Pro', 'Qwen/Qwen3.6-35B-A3B'],
    ['moonshotai/kimi-k3.1-pro', 'Qwen/Qwen3.6-35B-A3B'],
    ['moonshotai/Kimi-K3.1-Pro', 'Qwen 3.1 Pro'],
    ['Qwen/Qwen3.6-35B-A3B', 'moonshotai/Kimi-K3.1-Pro'],
    ['', null],
    ['__proto__', null],
  ] as const) {
    const view = inspectExpertEvidence(source, target);
    assert.equal(view.state, 'unknown');
    assert.equal(view.studies.length, 0);
  }
});

test('missing receipts, mismatched path or hash, changed schema and changed source guard fail closed', () => {
  const x = receipts.kimiQwen2048;
  const source = 'moonshotai/Kimi-K3.1-Pro', target = 'Qwen/Qwen3.6-35B-A3B';
  const cases: unknown[] = [
    null, {}, [],
    {...receipts, kimiQwen2048: {...x, path:'different.json'}},
    {...receipts, kimiQwen2048: {...x, gitBlob: receipts.kimiBudget1024.gitBlob}},
    {...receipts, kimiQwen2048: {...x, summary:{...x.summary, schema:'other'}}},
    {...receipts, kimiQwen2048: {...x, summary:{...x.summary, canStage:true}}},
    {...receipts, kimiQwen2048: {...x, summary:{...x.summary,
      independentActualProbes: {...x.summary.independentActualProbes, relativeBudgetL2Range:[0,0]}}}},
  ];
  for (const records of cases) {
    const view = inspectExpertEvidence(source, target, records);
    assert.equal(view.state, 'unavailable');
    assert.deepEqual(view.studies, []);
  }
  assert.equal(matchesReviewedProjection({a: [1,2]}, {a:[1]}), false);
  assert.equal(matchesReviewedProjection({a: 1}, Object.create({a:1})), false);
  assert.equal(matchesReviewedProjection({a: 1}, {a:'1'}), false);
  assert.equal(matchesReviewedProjection({a: 1}, {a:1, other: true}), true);
  assert.equal(matchesOriginalEvidenceReceipt('kimiQwen2048', receipts.kimiBudget1024.summary), false);
});

test('recorded error ranges, scoped exact rejection, all paired contrasts and literal tuple order preserved', () => {
  assert.deepEqual(receipts.kimiBudget1024.summary.independentPrespecifiedControls.nonzeroRelativeL2, [0.99721193, 1.34781165]);
  assert.deepEqual(receipts.kimiQwen2048.summary.independentActualProbes.relativeBudgetL2Range, [0.97846968, 1.29451017]);
  assert.equal(receipts.kimiQwen2048.summary.originalRanges.checkpointVerified, false);
  assert.equal(receipts.kimiQwen2048.summary.exactGlobalSwiGLURayWitness.exactGlobalBiasFreeFiniteSwiGLURejected, true);
  const olmoe = inspectExpertEvidence('allenai/OLMoE-1B-7B-0924', 'ibm-granite/granite-3.1-1b-a400m-base');
  assert.deepEqual(olmoe.studies.map(s => s.contrasts?.length), [2, 7]);
  const primary = olmoe.studies[1].contrasts?.slice(0,2) ?? [];
  assert.equal(primary.length, 2);
  for (const row of primary) {
    assert.ok(row.delta > 0);
    assert.ok(row.interval && row.interval[0] < 0 && row.interval[1] > 0);
  }
  const literalStudy = inspectExpertEvidence('moonshotai/Kimi-K3.1-Pro','ibm-granite/granite-3.1-1b-a400m-base').studies[0];
  assert.equal(literalStudy.literals?.length, 13);
  for (const row of literalStudy.literals ?? []) {
    for (const values of [row.prefix, row.spread]) {
      assert.equal(values[2], values[1] - values[0]);
      if (row.label.startsWith('early-zero-score')) {
        assert.equal(values[0], values[1]);
        assert.equal(values[2], 0);
      }
    }
  }
  const doc = bytesOf('studio-native/docs/KIMI-WRAPPER-ROUTER.md').toString('utf8');
  assert.match(doc, /natural contrast, matched intervention contrast, interaction/);
  assert.match(doc, /−1\.156\/−1\.150/);
});

test('server-rendered evidence view distinguishes unknown, unavailable and recorded limitations', () => {
  const blank = renderToStaticMarkup(createElement(ExpertEvidenceWorkspace));
  assert.match(blank, /Expert translation evidence/);
  assert.match(blank, /Unknown \/ not established/);
  assert.match(blank, /Qwen 3\.1 Pro/);
  assert.match(blank, /Read-only/);
  const view = inspectExpertEvidence('moonshotai/Kimi-K3.1-Pro', 'Qwen/Qwen3.6-35B-A3B');
  const recorded = renderToStaticMarkup(createElement(ExpertEvidenceReadout, {view}));
  assert.match(recorded, /data-evidence-state="recorded"/);
  assert.match(recorded, /compatibility not established/);
  assert.match(recorded, /0\.97846968/);
  assert.match(recorded, /1\.29451017/);
  assert.match(recorded, /finite bias-free same-coordinate standard SwiGLU/);
  assert.match(recorded, /345d467b117d1fd5eda9b879a5988de9ae5f47a7/);
  const unavailable = renderToStaticMarkup(createElement(ExpertEvidenceReadout, {
    view: inspectExpertEvidence('moonshotai/Kimi-K3.1-Pro', 'Qwen/Qwen3.6-35B-A3B', {}),
  }));
  assert.match(unavailable, /data-evidence-state="unavailable"/);
  assert.doesNotMatch(unavailable, /expert-evidence-kimiQwen2048/);
});
