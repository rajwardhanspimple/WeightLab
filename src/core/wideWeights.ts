import { exactWideScalarLabel, getDtypeSpecForName } from './quantCodecs';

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
