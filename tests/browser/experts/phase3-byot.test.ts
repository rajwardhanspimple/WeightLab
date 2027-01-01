import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BYOT_MAX_EXPERTS,
  ByotTelemetry,
  ByotTelemetryError,
  byotHopeMatrixForLayer,
  byotImatrixForTensor,
  byotReapForLayer,
  mergeByotTelemetry,
  parseByotTelemetry,
  serializeByotTelemetry,
  validateByotTelemetry,
} from '../../../src/engines/experts/byotTelemetry';

// Full valid fixture: E=3, blockSize=2. Hessian block is symmetric.
function fullFixture(): ByotTelemetry {
  return {
    version: 1,
    kind: 'weightlab-byot',
    source: 'gpu-sidecar',
    createdAt: '2026-01-01T00:00:00.000Z',
    hopeF: {
      layerIndex: 2,
      expertCount: 3,
      matrix: [4, 1, 0.5, 1, 2, 0.25, 0.5, 0.25, 1],
    },
    reapSaliency: {
      layerIndex: 2,
      expertCount: 3,
      scores: [0.9, 0.4, 0.1],
      routedCounts: [120, 40, 3],
    },
    imatrix: { tensorName: 'blk.2.ffn_gate.weight', channelSumsSq: [10, 20, 30, 40] },
    imatrices: [
      { tensorName: 'blk.2.ffn_up.weight', channelSumsSq: [1, 2, 3] },
      { tensorName: 'blk.2.ffn_down.weight', channelSumsSq: [5, 6] },
    ],
    localHessianBlocks: {
      tensorName: 'blk.2.ffn_gate.weight',
      blockSize: 2,
      blocks: [[2, 0.5, 0.5, 1], [3, 0.25, 0.25, 2]],
    },
    pairedActivations: {
      tensorName: 'blk.2.input',
      samples: [[1, 2, 3], [4, 5, 6]],
    },
  };
}

function clone(v: unknown): any {
  return JSON.parse(JSON.stringify(v));
}

function assertByotThrows(fn: () => unknown, pattern: RegExp): void {
  assert.throws(fn, (err: unknown) => {
    assert.ok(err instanceof ByotTelemetryError, `expected ByotTelemetryError, got ${String(err)}`);
    assert.match((err as Error).message, pattern);
    return true;
  });
}

test('phase3-byot: round-trip serialize -> parse deep-equals the original', () => {
  const t = fullFixture();
  const text = serializeByotTelemetry(t);
  assert.deepEqual(parseByotTelemetry(text), t);
  // Deterministic: serializing twice is byte-identical, canonical key order.
  assert.equal(serializeByotTelemetry(t), text);
  assert.ok(text.indexOf('"version"') < text.indexOf('"kind"'));
  assert.ok(text.indexOf('"kind"') < text.indexOf('"hopeF"'));
  assert.ok(text.indexOf('"hopeF"') < text.indexOf('"reapSaliency"'));
  assert.ok(text.indexOf('"reapSaliency"') < text.indexOf('"imatrix"'));
});

test('phase3-byot: parse accepts an object and a JSON string; result is a deep copy', () => {
  const obj = clone(fullFixture());
  const fromObject = parseByotTelemetry(obj);
  assert.deepEqual(fromObject, fullFixture());
  const fromString = parseByotTelemetry(JSON.stringify(fullFixture()));
  assert.deepEqual(fromString, fullFixture());
  // A leading UTF-8 BOM (common from Windows editors) is tolerated.
  const fromBom = parseByotTelemetry(String.fromCharCode(0xFEFF) + JSON.stringify(fullFixture()));
  assert.deepEqual(fromBom, fullFixture());
  // Mutating the input afterwards must not affect the parsed copy.
  obj.hopeF.matrix[0] = 999;
  obj.imatrices[0].channelSumsSq[0] = 999;
  assert.equal(fromObject.version, 1);
  assert.equal(fromObject.hopeF!.matrix[0], 4);
  assert.equal(fromObject.imatrices![0].channelSumsSq[0], 1);
});

test('phase3-byot: bad version and bad kind are rejected', () => {
  const badVersion = clone(fullFixture());
  badVersion.version = 3;
  assertByotThrows(() => parseByotTelemetry(badVersion), /version: must be 1 or 2/);

  const missingVersion = clone(fullFixture());
  delete missingVersion.version;
  assertByotThrows(() => parseByotTelemetry(missingVersion), /version: must be 1 or 2/);

  const stringVersion = clone(fullFixture());
  stringVersion.version = '1';
  assertByotThrows(() => parseByotTelemetry(stringVersion), /version: must be 1 or 2/);

  const badKind = clone(fullFixture());
  badKind.kind = 'weightlab-byot/1';
  assertByotThrows(() => parseByotTelemetry(badKind), /kind: must be "weightlab-byot"/);
});

test('phase3-byot: wrong HOPE matrix length and bad expertCount are rejected', () => {
  const short = clone(fullFixture());
  short.hopeF.matrix = [1, 2, 3];
  assertByotThrows(() => parseByotTelemetry(short), /hopeF\.matrix: expected length 9, got 3/);

  const e1 = clone(fullFixture());
  e1.hopeF.expertCount = 1;
  e1.hopeF.matrix = [1];
  assertByotThrows(() => parseByotTelemetry(e1), /hopeF\.expertCount: must be >= 2/);

  const eBig = clone(fullFixture());
  eBig.hopeF.expertCount = BYOT_MAX_EXPERTS + 1;
  assertByotThrows(() => parseByotTelemetry(eBig), new RegExp(`hopeF\\.expertCount: must be <= ${BYOT_MAX_EXPERTS}`));

  const negLayer = clone(fullFixture());
  negLayer.hopeF.layerIndex = -1;
  assertByotThrows(() => parseByotTelemetry(negLayer), /hopeF\.layerIndex/);

  const nanEntry = clone(fullFixture());
  nanEntry.hopeF.matrix[4] = Number.NaN;
  assertByotThrows(() => parseByotTelemetry(nanEntry), /hopeF\.matrix\[4\]: must be a finite number/);
});

test('phase3-byot: negative REAP saliency and bad routedCounts are rejected', () => {
  const neg = clone(fullFixture());
  neg.reapSaliency.scores = [0.9, -0.1, 0.1];
  assertByotThrows(() => parseByotTelemetry(neg), /reapSaliency\.scores\[1\]: must be >= 0/);

  const wrongLen = clone(fullFixture());
  wrongLen.reapSaliency.scores = [0.9, 0.4];
  assertByotThrows(() => parseByotTelemetry(wrongLen), /reapSaliency\.scores: expected length 3, got 2/);

  const fracCounts = clone(fullFixture());
  fracCounts.reapSaliency.routedCounts = [120, 40.5, 3];
  assertByotThrows(() => parseByotTelemetry(fracCounts), /reapSaliency\.routedCounts\[1\]: must be an integer/);

  const negCounts = clone(fullFixture());
  negCounts.reapSaliency.routedCounts = [120, -1, 3];
  assertByotThrows(() => parseByotTelemetry(negCounts), /reapSaliency\.routedCounts\[1\]: must be >= 0/);
});

test('phase3-byot: asymmetric Hessian block is rejected; within-tolerance asymmetry passes', () => {
  const asym = clone(fullFixture());
  asym.localHessianBlocks.blocks = [[2, 0.9, 0.1, 1]]; // (0,1)=0.9 vs (1,0)=0.1
  assertByotThrows(() => parseByotTelemetry(asym), /localHessianBlocks\.blocks\[0\]: asymmetric at \(0,1\)/);

  // |a-b| = 5e-7 <= 1e-6 * max(1, ...) passes.
  const withinTol = clone(fullFixture());
  withinTol.localHessianBlocks.blocks = [[2, 1.0000005, 1, 1]];
  assert.doesNotThrow(() => parseByotTelemetry(withinTol));

  const wrongBlockLen = clone(fullFixture());
  wrongBlockLen.localHessianBlocks.blocks = [[2, 0.5, 0.5]];
  assertByotThrows(() => parseByotTelemetry(wrongBlockLen), /localHessianBlocks\.blocks\[0\]: expected length 4, got 3/);
});

test('phase3-byot: non-rectangular paired activations are rejected', () => {
  const ragged = clone(fullFixture());
  ragged.pairedActivations.samples = [[1, 2, 3], [4, 5]];
  assertByotThrows(() => parseByotTelemetry(ragged), /pairedActivations\.samples\[1\]: expected length 3/);

  const empty = clone(fullFixture());
  empty.pairedActivations.samples = [];
  assertByotThrows(() => parseByotTelemetry(empty), /pairedActivations\.samples: must be non-empty/);
});

test('phase3-byot: unknown top-level keys are rejected and listed', () => {
  const bad = clone(fullFixture());
  bad.modelTag = 'qwen';
  bad.extra = true;
  assertByotThrows(() => parseByotTelemetry(bad), /unknown top-level key\(s\): extra, modelTag/);

  const badNested = clone(fullFixture());
  badNested.hopeF.symmetrized = true;
  assertByotThrows(() => parseByotTelemetry(badNested), /hopeF: unknown key\(s\): symmetrized/);
});

test('phase3-byot: imatrix validation (negative, empty, duplicate tensorName)', () => {
  const neg = clone(fullFixture());
  neg.imatrix.channelSumsSq = [10, -20, 30];
  assertByotThrows(() => parseByotTelemetry(neg), /imatrix\.channelSumsSq\[1\]: must be >= 0/);

  const empty = clone(fullFixture());
  empty.imatrix.channelSumsSq = [];
  assertByotThrows(() => parseByotTelemetry(empty), /imatrix\.channelSumsSq: must have length >= 1/);

  const dup = clone(fullFixture());
  dup.imatrices.push({ tensorName: 'blk.2.ffn_gate.weight', channelSumsSq: [1] });
  assertByotThrows(() => parseByotTelemetry(dup), /duplicate tensorName "blk\.2\.ffn_gate\.weight"/);
});

test('phase3-byot: invalid JSON string, non-object input, and validate twin', () => {
  assertByotThrows(() => parseByotTelemetry('{not json'), /input: invalid JSON/);
  assertByotThrows(() => parseByotTelemetry(42), /input: must be an object/);
  assertByotThrows(() => parseByotTelemetry(null), /input: must be an object/);
  assertByotThrows(() => parseByotTelemetry('[1,2]'), /input: must be an object/);

  // validateByotTelemetry never throws and reports instead.
  const bad = clone(fullFixture());
  bad.version = 99;
  bad.kind = 'nope';
  const res = validateByotTelemetry(bad);
  assert.equal(res.ok, false);
  assert.equal(res.value, undefined);
  assert.ok(res.errors.length >= 2);
  assert.ok(res.errors.some((e) => /version/.test(e)));
  assert.ok(res.errors.some((e) => /kind/.test(e)));

  const good = validateByotTelemetry(fullFixture());
  assert.equal(good.ok, true);
  assert.deepEqual(good.errors, []);
  assert.deepEqual(good.value, fullFixture());
});

test('phase3-byot: thrown error is a ByotTelemetryError instance', () => {
  let caught: unknown;
  try {
    parseByotTelemetry({ version: 2, kind: 'weightlab-byot' });
  } catch (e) {
    caught = e;
  }
  assert.ok(caught instanceof ByotTelemetryError);
  assert.ok(caught instanceof Error);
  assert.equal((caught as Error).name, 'ByotTelemetryError');
});

test('phase3-byot: envelope-only telemetry is valid; accessors return null', () => {
  const t = parseByotTelemetry({ version: 1, kind: 'weightlab-byot' });
  assert.deepEqual(t, { version: 1, kind: 'weightlab-byot' });
  assert.equal(byotHopeMatrixForLayer(t, 0), null);
  assert.equal(byotReapForLayer(t, 0), null);
  assert.equal(byotImatrixForTensor(t, 'anything'), null);
  assert.deepEqual(parseByotTelemetry(serializeByotTelemetry(t)), t);
});

test('phase3-byot: byotHopeMatrixForLayer copy semantics and layer matching', () => {
  const t = parseByotTelemetry(fullFixture());
  assert.equal(t.version, 1);
  const m = byotHopeMatrixForLayer(t, 2);
  assert.ok(m instanceof Float64Array);
  assert.equal(m.length, 9);
  const fixture = fullFixture();
  assert.equal(fixture.version, 1);
  assert.deepEqual([...m], fixture.hopeF!.matrix);
  // Mutating the returned copy must not affect the telemetry.
  m[0] = 999;
  assert.equal(t.hopeF!.matrix[0], 4);
  assert.equal(byotHopeMatrixForLayer(t, 2)![0], 4);
  // Wrong layer -> null.
  assert.equal(byotHopeMatrixForLayer(t, 3), null);
});

test('phase3-byot: byotReapForLayer and byotImatrixForTensor hits, misses, copies', () => {
  const t = parseByotTelemetry(fullFixture());
  assert.equal(t.version, 1);

  const reap = byotReapForLayer(t, 2);
  assert.ok(reap);
  assert.deepEqual([...reap.scores], [0.9, 0.4, 0.1]);
  assert.deepEqual([...(reap.routedCounts ?? [])], [120, 40, 3]);
  reap.scores[0] = 999;
  reap.routedCounts![0] = 999;
  assert.equal(t.reapSaliency!.scores[0], 0.9);
  assert.equal(t.reapSaliency!.routedCounts![0], 120);
  assert.equal(byotReapForLayer(t, 7), null);

  // Singular form first, then array form.
  assert.deepEqual([...(byotImatrixForTensor(t, 'blk.2.ffn_gate.weight') ?? [])], [10, 20, 30, 40]);
  assert.deepEqual([...(byotImatrixForTensor(t, 'blk.2.ffn_up.weight') ?? [])], [1, 2, 3]);
  assert.equal(byotImatrixForTensor(t, 'missing.tensor'), null);
  const im = byotImatrixForTensor(t, 'blk.2.ffn_down.weight')!;
  im[0] = 999;
  assert.equal(t.imatrices![1].channelSumsSq[0], 5);
});

test('phase3-byot: merge replaces same-layer hopeF/reap and reports replacedLayers', () => {
  const base = parseByotTelemetry(fullFixture());
  const incomingRaw = clone(fullFixture());
  incomingRaw.hopeF.matrix = [9, 0, 0, 0, 8, 0, 0, 0, 7];
  incomingRaw.reapSaliency.scores = [0.11, 0.22, 0.33];
  const incoming = parseByotTelemetry(incomingRaw);

  const { merged, replacedLayers } = mergeByotTelemetry(base, incoming);
  assert.equal(base.version, 1);
  assert.equal(incoming.version, 1);
  assert.equal(merged.version, 1);
  assert.deepEqual(replacedLayers, [2]);
  assert.deepEqual(merged.hopeF!.matrix, [9, 0, 0, 0, 8, 0, 0, 0, 7]);
  assert.deepEqual(merged.reapSaliency!.scores, [0.11, 0.22, 0.33]);

  // No silent blend and no aliasing: mutating merged leaves inputs untouched.
  merged.hopeF!.matrix[0] = 12345;
  assert.equal(base.hopeF!.matrix[0], 4);
  assert.equal(incoming.hopeF!.matrix[0], 9);

  // Fields absent from incoming are kept from base.
  const sparse = parseByotTelemetry({ version: 1, kind: 'weightlab-byot', source: 'later-run' });
  const kept = mergeByotTelemetry(base, sparse);
  assert.deepEqual(kept.replacedLayers, []);
  assert.deepEqual(kept.merged.hopeF, base.hopeF);
  assert.equal(kept.merged.source, 'later-run');
  assert.equal(kept.merged.createdAt, base.createdAt);
});

test('phase3-byot: merge imatrices by tensorName; differing-layer merge fails closed', () => {
  const base = parseByotTelemetry(fullFixture());
  const incoming = parseByotTelemetry({
    version: 1,
    kind: 'weightlab-byot',
    imatrices: [
      { tensorName: 'blk.2.ffn_up.weight', channelSumsSq: [7, 7, 7] },
      { tensorName: 'blk.2.new.weight', channelSumsSq: [8] },
    ],
  });
  const { merged, replacedLayers } = mergeByotTelemetry(base, incoming);
  assert.deepEqual(replacedLayers, []);
  assert.deepEqual([...(byotImatrixForTensor(merged, 'blk.2.ffn_up.weight') ?? [])], [7, 7, 7]);
  assert.deepEqual([...(byotImatrixForTensor(merged, 'blk.2.new.weight') ?? [])], [8]);
  assert.deepEqual([...(byotImatrixForTensor(merged, 'blk.2.ffn_gate.weight') ?? [])], [10, 20, 30, 40]);

  const otherLayer = parseByotTelemetry({
    version: 1,
    kind: 'weightlab-byot',
    hopeF: { layerIndex: 5, expertCount: 2, matrix: [1, 0, 0, 1] },
  });
  assertByotThrows(() => mergeByotTelemetry(base, otherLayer), /hopeF layerIndex conflict \(base 2 vs incoming 5\)/);
});

test('phase3-byot: serialize rejects an invalid telemetry object', () => {
  const bad = clone(fullFixture());
  bad.reapSaliency.scores = [1, -1, 2];
  assertByotThrows(() => serializeByotTelemetry(bad), /reapSaliency\.scores\[1\]/);
});
