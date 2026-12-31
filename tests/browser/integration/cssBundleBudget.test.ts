import assert from 'node:assert/strict';
import test from 'node:test';
import { gzipSync } from 'node:zlib';
import { CSS_MAX_GZIP_BYTES, cssBudgetBreaches, measureCssAssets } from '../../../scripts/css-bundle-budget.mjs';

test('CSS report sums distinct emitted sheets, excludes JS and sorts names', () => {
  const a = Buffer.from('body{color:teal}');
  const b = Buffer.from('.panel{display:grid}');
  const assets = new Map([['root.css', a], ['lazy.css', b]]);
  const report = measureCssAssets(['root.css', 'entry.js', 'lazy.css'], (name: string) => {
    const asset = assets.get(name);
    assert.ok(asset, 'Only generated CSS should be read');
    return asset;
  });
  assert.deepEqual(report.files.map((file) => file.name), ['lazy.css', 'root.css']);
  assert.equal(report.rawBytes, a.byteLength + b.byteLength);
  assert.equal(report.gzipBytes, [a, b].reduce((sum, bytes) => sum + gzipSync(bytes, { level: 9 }).byteLength, 0));
  assert.deepEqual(cssBudgetBreaches(report), []);
});

test('CSS guard rejects missing and empty stylesheets', () => {
  assert.equal(cssBudgetBreaches(measureCssAssets(['entry.js'], () => { throw new Error('Unexpected read'); })).length, 1);
  assert.equal(cssBudgetBreaches(measureCssAssets(['empty.css'], () => Buffer.alloc(0))).length, 1);
});

test('CSS limit is inclusive and compared in exact bytes, not rounded KiB', () => {
  const report = measureCssAssets(['root.css'], () => Buffer.from('body{color:teal}'));
  assert.deepEqual(cssBudgetBreaches({ ...report, gzipBytes: CSS_MAX_GZIP_BYTES }), []);
  assert.match(cssBudgetBreaches({ ...report, gzipBytes: CSS_MAX_GZIP_BYTES + 1 })[0], /20481 bytes exceeds budget 20480 bytes/);
});
