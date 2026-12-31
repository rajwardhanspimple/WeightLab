import test from 'node:test';
import assert from 'node:assert/strict';
import {
  detectOrderHazards,
  findSemanticConflicts,
  makePatchRecord,
  mergePatchSets,
  patchesConflict,
  type PatchRecord,
} from '../../../src/engines/patchAlgebra';

function bytes(s: string): Uint8Array {
  return new Uint8Array([...s].map((c) => c.charCodeAt(0)));
}

/** Patch on tensor `t` at [start, start+len) writing `after`, against `before` bytes. */
function patch(id: string, start: number, after: string, before?: string, deps?: string[], tensor = 't'): PatchRecord {
  return makePatchRecord(id, tensor, start, bytes(after), bytes(before ?? after), deps);
}

test('overlapping patches with different after-bytes conflict', () => {
  const a = patch('a', 0, 'AAAA', 'aaaa');
  const b = patch('b', 2, 'BBBB', 'aaaa');
  assert.equal(patchesConflict(a, b), true);
  assert.equal(patchesConflict(b, a), true);
});

test('overlapping patches with identical after-bytes are idempotent, not a conflict', () => {
  const a = patch('a', 0, 'AAAA', 'aaaa');
  const b = patch('b', 0, 'AAAA', 'zzzz');
  assert.equal(patchesConflict(a, b), false);
});

test('adjacent (touching, non-overlapping) ranges do not conflict', () => {
  const a = patch('a', 0, 'AAAA');
  const b = patch('b', 4, 'BBBB');
  assert.equal(patchesConflict(a, b), false);
});

test('same range on different tensors does not conflict', () => {
  const a = patch('a', 0, 'AAAA', undefined, undefined, 't1');
  const b = patch('b', 0, 'BBBB', undefined, undefined, 't2');
  assert.equal(patchesConflict(a, b), false);
});

test('empty ranges never conflict', () => {
  const empty = makePatchRecord('e', 't', 2, new Uint8Array(0), new Uint8Array(0));
  const a = patch('a', 0, 'AAAA');
  assert.equal(empty.byteEnd, 2);
  assert.equal(patchesConflict(empty, a), false);
  assert.equal(patchesConflict(a, empty), false);
  assert.equal(patchesConflict(empty, patch('e2', 2, '', '')), false);
});

test('makePatchRecord hashes before/after ranges and copies afterBytes', () => {
  const after = bytes('AAAA');
  const rec = makePatchRecord('r', 't', 4, after, bytes('aaaa'), ['expert:0:1']);
  assert.equal(rec.byteStart, 4);
  assert.equal(rec.byteEnd, 8);
  assert.equal(rec.afterSha256.length, 64);
  assert.notEqual(rec.beforeSha256, rec.afterSha256);
  assert.deepEqual([...rec.afterBytes], [...bytes('AAAA')]);
  after[0] = 0x7a; // caller mutation must not rewrite the record
  assert.equal(rec.afterBytes[0], 0x41);
  assert.deepEqual(rec.semanticDeps, ['expert:0:1']);
  assert.throws(() => makePatchRecord('x', 't', -1, bytes('A'), bytes('A')), RangeError);
});

test('makePatchRecord: identical bytes give identical hashes', () => {
  const a = patch('a', 0, 'AAAA', 'aaaa');
  const b = patch('b', 0, 'AAAA', 'aaaa');
  assert.equal(a.afterSha256, b.afterSha256);
  assert.equal(a.beforeSha256, b.beforeSha256);
});

test('mergePatchSets partitions into merged / conflicts / idempotent, deterministically ordered', () => {
  const base = [patch('base-t2', 0, 'CCCC', undefined, undefined, 't2'), patch('base-t1', 0, 'AAAA')];
  const okNew = patch('new-t1', 4, 'DDDD');
  const idem = patch('idem-t1', 0, 'AAAA', 'zzzz');
  const clash = patch('clash-t1', 2, 'BBBB');
  const out = mergePatchSets(base, [clash, okNew, idem]);

  assert.deepEqual(out.merged.map((p) => p.id), ['base-t1', 'new-t1', 'base-t2']);
  assert.equal(out.conflicts.length, 1);
  assert.deepEqual(out.conflicts[0].map((p) => p.id), ['base-t1', 'clash-t1']);
  assert.deepEqual(out.idempotent.map((p) => p.id), ['idem-t1']);
  // Input order must not change the partition order.
  const reversed = mergePatchSets(base, [idem, okNew, clash]);
  assert.deepEqual(reversed.merged.map((p) => p.id), out.merged.map((p) => p.id));
  assert.deepEqual(reversed.conflicts.map(([e, i]) => `${e.id}->${i.id}`), ['base-t1->clash-t1']);
  // Base array is not mutated.
  assert.deepEqual(base.map((p) => p.id), ['base-t2', 'base-t1']);
});

test('mergePatchSets flags conflicts within the incoming batch itself', () => {
  const a = patch('a', 0, 'AAAA');
  const b = patch('b', 0, 'BBBB');
  const out = mergePatchSets([], [b, a]);
  assert.equal(out.conflicts.length, 1);
  assert.deepEqual(out.merged.map((p) => p.id), ['a']);
});

test('semantic deps: shared tag on non-overlapping patches is flagged', () => {
  const a = patch('a', 0, 'AAAA', undefined, ['expert:0:1', 'gate']);
  const b = patch('b', 8, 'BBBB', undefined, ['expert:0:1', 'up']);
  const c = patch('c', 16, 'CCCC', undefined, ['other']);
  const flagged = findSemanticConflicts([a, b, c]);
  assert.equal(flagged.length, 1);
  assert.equal(flagged[0].a.id, 'a');
  assert.equal(flagged[0].b.id, 'b');
  assert.deepEqual(flagged[0].sharedDeps, ['expert:0:1']);
});

test('semantic deps: overlapping pairs and unshared tags are not flagged', () => {
  const a = patch('a', 0, 'AAAA', undefined, ['expert:0:1']);
  const overlapping = patch('b', 2, 'BBBB', undefined, ['expert:0:1']);
  const otherTensor = patch('c', 0, 'CCCC', undefined, ['expert:0:1'], 't2');
  const flagged = findSemanticConflicts([a, overlapping, otherTensor]);
  // a<->b overlaps so byte logic owns it; a<->c and b<->c are cross-tensor shared tags.
  assert.deepEqual(flagged.map((f) => `${f.a.id}->${f.b.id}`), ['a->c', 'b->c']);
  assert.deepEqual(findSemanticConflicts([patch('x', 0, 'AAAA'), patch('y', 8, 'BBBB')]), []);
});

test('order hazards: a broken chain link is reported exactly once', () => {
  const first = makePatchRecord('p1', 't', 0, bytes('AAAA'), bytes('aaaa'));
  const second = makePatchRecord('p2', 't', 0, bytes('BBBB'), bytes('AAAA')); // builds on p1: OK
  const third = makePatchRecord('p3', 't', 0, bytes('CCCC'), bytes('ZZZZ')); // expected p2 output, got junk: broken
  const hazards = detectOrderHazards([first, second, third]);
  assert.equal(hazards.length, 1);
  assert.equal(hazards[0].earlier.id, 'p2');
  assert.equal(hazards[0].later.id, 'p3');
  assert.deepEqual(detectOrderHazards([first, second]), []);
});

test('order hazards: disjoint or cross-tensor patches form no chain', () => {
  const a = makePatchRecord('a', 't', 0, bytes('AAAA'), bytes('aaaa'));
  const b = makePatchRecord('b', 't', 8, bytes('BBBB'), bytes('zzzz'));
  const c = makePatchRecord('c', 't2', 0, bytes('CCCC'), bytes('zzzz'));
  assert.deepEqual(detectOrderHazards([a, b, c]), []);
});
