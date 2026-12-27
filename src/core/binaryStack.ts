/** One real tensor per plane. No synthesized bytes or repeated texture tiles. */
export const STACK_SIZE = 5;
export const PREVIEW_BYTES = 60;
export const EDIT_BYTES = 8;

export function binaryRows(bytes: Uint8Array, preview?: Uint8Array): string[] {
  const sample = (bytes.length ? bytes : preview)?.subarray(0, PREVIEW_BYTES);
  if (!sample?.length) return [];
  const width = Math.ceil(Math.sqrt(sample.length / 2.4));
  const rows: string[] = [];
  for (let i = 0; i < sample.length; i += width) {
    rows.push(Array.from(sample.subarray(i, i + width), byte => binary(byte)).join(' '));
  }
  return rows;
}

export function binary(value: number): string {
  return value.toString(2).padStart(8, '0');
}

export function stackStart(selected: number, count: number) {
  return Math.max(0, Math.min(selected - Math.floor(STACK_SIZE / 2), count - STACK_SIZE));
}

/** The visible byte number is relative to the selected tensor, including in a partial load. */
export function pageStart(index: number, length: number): number {
  return Math.floor(Math.max(0, Math.min(index, length - 1)) / EDIT_BYTES) * EDIT_BYTES;
}

export function canFlipByte(
  index: number, length: number, blockBytes: number, locked: boolean,
) {
  return !locked && Number.isSafeInteger(index) && index >= 0 && blockBytes > 0 &&
    (Math.floor(index / blockBytes) + 1) * blockBytes <= length;
}

export function clampBitCursor(
  storedCursor: number | undefined,
  lowerByte: number,
  lengthBytes: number,
  fallbackBit: number,
): number {
  const minBit = Math.max(0, Math.trunc(lowerByte)) * 8;
  const maxBit = Math.max(0, Math.trunc(lengthBytes)) * 8 - 1;
  if (maxBit < minBit) return minBit;
  const raw =
    storedCursor !== undefined && Number.isFinite(storedCursor)
      ? storedCursor
      : Number.isFinite(fallbackBit)
        ? fallbackBit
        : minBit;
  return Math.max(minBit, Math.min(maxBit, Math.trunc(raw)));
}
