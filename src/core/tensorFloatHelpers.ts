import { decodeTensorBytesToFloat32 } from './quantCodecs';
import type { TensorRecord } from './types';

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
