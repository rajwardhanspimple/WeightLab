export interface QuantileLabelInput {
  label: string;
  x: number;
}

export type PlacedQuantileLabel<T extends QuantileLabelInput> = T & {
  lineX: number;
  labelX: number;
  labelY: number;
  tier: 0 | 1;
};

export function layoutQuantileLabels<T extends QuantileLabelInput>(
  items: readonly T[],
  minX = 44,
  maxX = 580,
  minSpacing = 24,
  primaryY = 21,
  staggeredY = 9,
): PlacedQuantileLabel<T>[] {
  const clamp = (v: number) => (Number.isFinite(v) ? Math.max(minX, Math.min(maxX, v)) : minX);
  const last: [number, number] = [-Infinity, -Infinity];
  const rows: [PlacedQuantileLabel<T>[], PlacedQuantileLabel<T>[]] = [[], []];

  const placed = items
    .map((item, i) => ({ item, i, lineX: clamp(item.x) }))
    .sort((a, b) => a.lineX - b.lineX || a.i - b.i)
    .map(({ item, lineX }) => {
      const tier: 0 | 1 =
        lineX - last[0] >= minSpacing ? 0 : lineX - last[1] >= minSpacing ? 1 : last[0] <= last[1] ? 0 : 1;
      const labelX = Math.max(lineX, last[tier] + minSpacing);
      last[tier] = labelX;
      const out: PlacedQuantileLabel<T> = { ...item, lineX, labelX, labelY: tier ? staggeredY : primaryY, tier };
      rows[tier].push(out);
      return out;
    });

  for (const row of rows) {
    let lim = maxX;
    for (let i = row.length - 1; i >= 0; i--) {
      row[i].labelX = clamp(Math.min(row[i].labelX, lim));
      lim = row[i].labelX - minSpacing;
    }
  }

  return placed;
}
