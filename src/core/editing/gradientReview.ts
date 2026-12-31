import { getMatrixDims, type MetadataEntry } from '../types';

// Capture tags catch accidental mix-ups. They are not an authenticity proof.
// Untagged archives keep the existing local gradient workflow.
export function capturePair(state: MetadataEntry[], gradients: MetadataEntry[]) {
  const tag = (entries: MetadataEntry[], key: string) =>
    entries.find(entry => entry.key === 'weightlab.' + key)?.value;
  const a = tag(state, 'run'), b = tag(gradients, 'run');
  const left = tag(state, 'kind'), right = tag(gradients, 'kind');
  if ([a, b, left, right].every(value => value === undefined)) return 'untagged';
  return typeof a === 'string' && /^[0-9a-f]{32}$/.test(a) && a === b &&
    left === 'state' && right === 'gradients' ? 'paired' : 'mismatch';
}

export function sameGradientShape(weight: number[], gradient: number[]): boolean {
  return weight.length === gradient.length && weight.every((n, i) => n === gradient[i]);
}

export interface ReviewCell {
  outerIndex: number;
  row: number;
  col: number;
  gradient: number;
}

/** Largest nonzero derivatives for *one* tensor. No weights or updates are inferred. */
export function gradientReviewCells(shape: number[], values: Float32Array): ReviewCell[] {
  const count = shape.reduce((a, b) => a * b, 1);
  if (shape.some(n => !Number.isSafeInteger(n) || n < 1) || values.length !== count) return [];
  const { rows, cols } = getMatrixDims(shape);
  const best: ReviewCell[] = [];
  for (let i = 0; i < values.length; i++) {
    const gradient = values[i];
    if (!Number.isFinite(gradient)) return [];
    const score = Math.abs(gradient);
    if (!score || (best.length === 5 && score <= Math.abs(best[4].gradient))) continue;
    // Keep ties in row-major order without sorting or copying the full tensor.
    let at = best.length;
    while (at && Math.abs(best[at - 1].gradient) < score) at--;
    best.splice(at, 0, {
      outerIndex: Math.floor(i / (rows * cols)),
      row: Math.floor(i / cols) % rows,
      col: i % cols,
      gradient,
    });
    if (best.length > 5) best.pop();
  }
  return best;
}
