import { decodeTensorBytesToFloat32, exactWideScalarLabel, getDtypeSpecForName } from '../formats/quantCodecs';
import type { TensorRecord } from '../types';

/**
 * Helper to decode a TensorRecord's float values cleanly (works for both live checkpoints and .wmap tiles).
 */
export function resolveBaseTensorFloats(t: TensorRecord): Float32Array {
  if (t.wmapTile) {
    return t.wmapTile.signedMean;
  }
  if (!t.rawBytes) return new Float32Array(0);
  return decodeTensorBytesToFloat32(t.rawBytes, t.dtype, t.elementCount);
}

// Charts use the Float32 preview. Decode only visible labels from their own
// scalar words so neighbouring large integers and very small floats stay distinct.
export function wideWeights(dtype: string, raw: Uint8Array, base?: Uint8Array) {
  const size = getDtypeSpecForName(dtype).bytesPerBlock;
  const read = (bytes: Uint8Array | undefined, i: number) =>
    bytes && Number.isSafeInteger(i) && i >= 0 && i < Math.floor(bytes.length / size)
      ? exactWideScalarLabel(dtype, bytes.subarray(i * size, (i + 1) * size))?.label
      : undefined;
  return {
    label: (i: number) => read(raw, i) ?? 'Unavailable',
    original: (i: number) => read(base, i),
    changed(i: number) {
      if (!base || base === raw) return false;
      const current = read(raw, i);
      const original = read(base, i);
      return original !== undefined && current !== undefined && current !== original;
    },
  };
}
