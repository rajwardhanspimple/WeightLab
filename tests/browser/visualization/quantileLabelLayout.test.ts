import test from 'node:test';
import assert from 'node:assert/strict';
import { layoutQuantileLabels } from '../../../src/core/visualization/quantileLabelLayout';

test('Well-spaced quantile labels stay on primary tier at exact x coordinates', () => {
  const placed = layoutQuantileLabels([
    { label: 'P1', x: 60 },
    { label: 'P5', x: 140 },
    { label: 'P50', x: 312 },
    { label: 'P95', x: 480 },
    { label: 'P99', x: 560 },
  ]);

  assert.equal(placed.length, 5);
  for (const item of placed) {
    assert.equal(item.tier, 0);
    assert.equal(item.labelY, 21);
    assert.equal(item.labelX, item.lineX);
  }
});

test('Closely spaced P1/P5 and P95/P99 stagger onto second tier without overlap', () => {
  const placed = layoutQuantileLabels([
    { label: 'P1', x: 112 },
    { label: 'P5', x: 121 },
    { label: 'P50', x: 312 },
    { label: 'P95', x: 503 },
    { label: 'P99', x: 514 },
  ]);

  const byLabel = new Map(placed.map((p) => [p.label, p]));
  assert.equal(byLabel.get('P1')!.tier, 0);
  assert.equal(byLabel.get('P5')!.tier, 1);
  assert.notEqual(byLabel.get('P1')!.labelY, byLabel.get('P5')!.labelY);

  assert.equal(byLabel.get('P50')!.tier, 0);

  assert.equal(byLabel.get('P95')!.tier, 0);
  assert.equal(byLabel.get('P99')!.tier, 1);
  assert.notEqual(byLabel.get('P95')!.labelY, byLabel.get('P99')!.labelY);

  for (const item of placed) {
    assert.ok(item.labelX >= 44 && item.labelX <= 580, `x out of bounds for ${item.label}: ${item.labelX}`);
    assert.ok(item.labelY >= 9 && item.labelY <= 21, `y out of bounds for ${item.label}: ${item.labelY}`);
  }
});

test('Collapsed constant/zeroed tensor quantiles remain inside SVG bounds with no same-tier overlap', () => {
  for (const collapsedX of [44, 312, 580]) {
    const placed = layoutQuantileLabels([
      { label: 'P1', x: collapsedX },
      { label: 'P5', x: collapsedX },
      { label: 'P50', x: collapsedX },
      { label: 'P95', x: collapsedX },
      { label: 'P99', x: collapsedX },
    ]);

    assert.equal(placed.length, 5);
    const tiers = new Map<number, number[]>();
    for (const item of placed) {
      assert.ok(item.labelX >= 44 && item.labelX <= 580, `collapsed=${collapsedX}: ${item.label} x=${item.labelX}`);
      assert.ok(item.labelY >= 9 && item.labelY <= 21, `collapsed=${collapsedX}: ${item.label} y=${item.labelY}`);
      const xs = tiers.get(item.tier) ?? [];
      xs.push(item.labelX);
      tiers.set(item.tier, xs);
    }

    for (const [tier, xs] of tiers) {
      xs.sort((a, b) => a - b);
      for (let i = 1; i < xs.length; i++) {
        assert.ok(
          xs[i] - xs[i - 1] >= 24,
          `collapsed=${collapsedX} tier=${tier}: adjacent labels too close (${xs[i - 1]} vs ${xs[i]})`,
        );
      }
    }
  }
});
