import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { MoexContractReadout, MoexContractReference } from '../../../src/components/experts/MoexContractReference';
import { MOEX_REPRESENTATION_REFERENCES, inspectMoexContractReference } from '../../../src/core/evidence/moexContractReference';
import { EXPERT_EVIDENCE_MODELS } from '../../../src/core/evidence/expertEvidence';

const KIMI = 'moonshotai/Kimi-K3.1-Pro';
const GRANITE_BASE = 'ibm-granite/granite-3.1-1b-a400m-base';
const OLMOE = 'allenai/OLMoE-1B-7B-0924';
const QWEN = 'Qwen/Qwen3.6-35B-A3B';
const gitBlob = (b: Buffer) => createHash('sha1').update(`blob ${b.length}\0`).update(b).digest('hex');

test('all six representation references are distinct and every cited documentation blob is exact', () => {
  assert.deepEqual(MOEX_REPRESENTATION_REFERENCES.map(x => x.version), [1,2,3,4,5,6]);
  assert.equal(new Set(MOEX_REPRESENTATION_REFERENCES.map(x => x.id)).size, 6);
  assert.deepEqual(MOEX_REPRESENTATION_REFERENCES.map(x => x.family), ['Browser','Native','Native','Native','Native','Native']);
  for (const ref of MOEX_REPRESENTATION_REFERENCES) {
    for (const cite of ref.citations) {
      assert.equal(gitBlob(readFileSync(new URL(`../../../${cite.path}`, import.meta.url))), cite.gitBlob, cite.path);
    }
    for (const id of ref.historicalSourceIds) assert.ok(EXPERT_EVIDENCE_MODELS.some(m => m.id === id), id);
  }
  const browser = JSON.parse(readFileSync(new URL('../../../schemas/moex.schema.json', import.meta.url), 'utf8'));
  assert.match(browser.$id, /expx-to-moex-v1/);
  assert.equal(MOEX_REPRESENTATION_REFERENCES[0].historicalSourceIds.length, 0);
});

test('unknown version and unresolved source stay unknown or not established without any evidence admission', () => {
  for (const id of ['', 'MOEX', 'v6', 'native-v7','NATIVE-V6','native-v6 ']) {
    const view = inspectMoexContractReference(id, KIMI, QWEN);
    assert.equal(view.representationState, 'unknown');
    assert.equal(view.representation, null);
    assert.equal(view.sourceState, 'not-established');
    assert.deepEqual(view.relatedEvidenceIds, []);
  }
  const unresolved = inspectMoexContractReference('native-v5','Qwen 3.1 Pro', GRANITE_BASE);
  assert.equal(unresolved.representationState, 'documented');
  assert.equal(unresolved.sourceState, 'not-established');
  assert.equal(unresolved.source, null);
  assert.equal(unresolved.receiverState, 'not-established');
  assert.deepEqual(unresolved.relatedEvidenceIds, []);
});

test('version-specific boundaries preserve archive integrity versus parent replay and operator differences', () => {
  const get = (id: string) => inspectMoexContractReference(id,KIMI,QWEN).representation;
  assert.match(get('browser-v1')?.compatibilityBoundary ?? '', /Distinct from native v2–v6/);
  assert.match(get('native-v2')?.compatibilityBoundary ?? '', /archive-only/);
  assert.match(get('native-v3')?.provenanceBoundary ?? '', /replay/);
  assert.match(get('native-v4')?.sourceInterface ?? '', /adapters and router are not contained/);
  assert.match(get('native-v5')?.sourceInterface ?? '', /All original latent and intermediate dimensions retained/);
  assert.match(get('native-v5')?.provenanceBoundary ?? '', /Standalone integrity and reconstructed source-parent replay/);
  assert.match(get('native-v6')?.sourceInterface ?? '', /common post-aggregate normalization/);
  assert.match(get('native-v6')?.compatibilityBoundary ?? '', /not actual token routing/);
});

test('related archive evidence is explicitly version- and pair-scoped rather than a compatibility result', () => {
  assert.deepEqual(inspectMoexContractReference('native-v2', OLMOE, GRANITE_BASE).relatedEvidenceIds, ['olmoeNatural','olmoeMatched']);
  assert.deepEqual(inspectMoexContractReference('native-v4', KIMI, QWEN).relatedEvidenceIds, ['kimiQwen2048']);
  assert.deepEqual(inspectMoexContractReference('native-v5', KIMI, GRANITE_BASE).relatedEvidenceIds, ['kimiMatchedLiteral']);
  const source = inspectMoexContractReference('native-v6', KIMI, null);
  assert.equal(source.receiverState, 'no-receiver');
  assert.deepEqual(source.relatedEvidenceIds, ['kimiV6']);
  assert.deepEqual(inspectMoexContractReference('native-v6', KIMI, QWEN).relatedEvidenceIds, []);
  assert.deepEqual(inspectMoexContractReference('browser-v1', KIMI, GRANITE_BASE).relatedEvidenceIds, []);
  assert.deepEqual(inspectMoexContractReference('native-v5', OLMOE, GRANITE_BASE).relatedEvidenceIds, []);
  assert.equal(inspectMoexContractReference('native-v6', QWEN, GRANITE_BASE).sourceState, 'not-established');
});

test('all 180 documented reference/model/reference combinations never verify payload, proof, target or rights', () => {
  let checked = 0;
  for (const ref of MOEX_REPRESENTATION_REFERENCES) {
    for (const source of EXPERT_EVIDENCE_MODELS) {
      for (const receiver of [null, ...EXPERT_EVIDENCE_MODELS.map(x => x.id)]) {
        const view = inspectMoexContractReference(ref.id, source.id, receiver);
        assert.equal(view.representationState, 'documented');
        assert.equal(view.receiverState, receiver === null ? 'no-receiver' : 'not-established');
        assert.equal(view.evidenceBoundaries.find(x => x.label === 'Physical payload integrity')?.status, 'Not checked');
        assert.equal(view.evidenceBoundaries.find(x => x.label === 'Source provenance or derivation replay')?.status, 'Not checked');
        assert.equal(view.evidenceBoundaries.find(x => x.label === 'Operator and interface correspondence')?.status, 'Not established');
        assert.equal(view.evidenceBoundaries.find(x => x.label === 'Source and distribution rights')?.status, 'Not established');
        assert.equal(Object.hasOwn(view, 'canStage'), false);
        assert.equal(Object.hasOwn(view, 'compatible'), false);
        checked++;
      }
    }
  }
  assert.equal(checked, 180);
});

test('static readout shows distinct unknown and documented states and no file selection or operation', () => {
  const blank = renderToStaticMarkup(createElement(MoexContractReference, {sourceId:'',receiverId:''}));
  assert.match(blank, /Unknown representation/);
  assert.match(blank, /No file is opened or written/);
  assert.doesNotMatch(blank, /type="file"/);
  const view = inspectMoexContractReference('native-v5', KIMI, GRANITE_BASE);
  const markup = renderToStaticMarkup(createElement(MoexContractReadout,{view}));
  assert.match(markup,/data-representation-state="documented"/);
  assert.match(markup,/data-receiver-state="not-established"/);
  assert.match(markup,/Compatibility not established/);
  assert.match(markup,/Related archived observations \(not version compatibility\)/);
  assert.match(markup,/Source provenance or derivation replay/);
  assert.match(markup,/Not checked/);
  assert.doesNotMatch(markup, /type="file"/);
});
