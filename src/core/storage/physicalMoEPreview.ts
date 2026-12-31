import type { PhysicalMoERole, PhysicalMoERow } from './physicalMoEInventory';
import type { TensorRecord, UnifiedModel } from '../types';

export const MAX_PHYSICAL_PREVIEW_BYTES = 64;
export const ORBIT_BANK_SIZE = 12;

export const ROUTED_ROLES: readonly ('gate' | 'up' | 'down' | 'router')[] = [
  'gate',
  'up',
  'down',
  'router',
] as const;

export const SHARED_ROLES: readonly (
  | 'shared_gate_projection'
  | 'shared_up'
  | 'shared_down'
  | 'shared_router_gate'
)[] = [
  'shared_gate_projection',
  'shared_up',
  'shared_down',
  'shared_router_gate',
] as const;

export function isSharedRole(role: string): boolean {
  return role.startsWith('shared_');
}

export function physicalRoleLabel(role: string): string {
  const labels: Record<string, string> = {
    gate: 'Gate',
    up: 'Up',
    down: 'Down',
    router: 'Router',
    shared_gate_projection: 'Shared Gate',
    shared_up: 'Shared Up',
    shared_down: 'Shared Down',
    shared_router_gate: 'Shared Mixing Gate',
  };
  return labels[role] ?? role;
}

export function formatPhysicalAddress(row: PhysicalMoERow): string {
  const fmt = (x: number) => x.toLocaleString('en-US');
  if (row.address.kind === 'contiguous') {
    return `[${fmt(row.byteStart)}, ${fmt(row.byteStart + row.byteLength)})`;
  }
  return `${fmt(row.byteStart)} + j × ${fmt(row.address.strideBytes)}; j=0…${fmt(row.address.wordCount - 1)}; ${row.address.wordBytes} bytes each (strided)`;
}

export interface OrbitBankRange {
  bankIndex: number;
  totalBanks: number;
  startSlot: number;
  endSlot: number;
  count: number;
}

export function computeOrbitBankRange(
  totalSlots: number,
  bankIndex: number,
  bankSize = ORBIT_BANK_SIZE,
): OrbitBankRange {
  const safeSlots = Math.max(1, totalSlots);
  const safeBankSize = Math.max(1, bankSize);
  const totalBanks = Math.max(1, Math.ceil(safeSlots / safeBankSize));
  const clampedBank = Math.max(0, Math.min(totalBanks - 1, bankIndex));
  const startSlot = clampedBank * safeBankSize;
  const endSlot = Math.min(safeSlots, startSlot + safeBankSize) - 1;
  return {
    bankIndex: clampedBank,
    totalBanks,
    startSlot,
    endSlot,
    count: Math.max(0, endSlot - startSlot + 1),
  };
}

export interface PhysicalBytePreview {
  bytes: Uint8Array;
  kind: 'contiguous' | 'strided';
  startByte: number;
  totalByteLength: number;
  sampledWords?: number;
  totalWords?: number;
  strideBytes?: number;
  wordBytes?: number;
  truncated: boolean;
  unavailableReason?: string;
}

function findRowTensor(
  model: Pick<UnifiedModel, 'tensors'>,
  row: PhysicalMoERow,
): TensorRecord | undefined {
  return (
    model.tensors.find(
      (t) =>
        t.name === row.name &&
        (t.sourceShardName === row.source || t.source?.name === row.source),
    ) ?? model.tensors.find((t) => t.name === row.name)
  );
}

/**
 * Reads a strictly bounded read-only byte preview (at most 64 bytes) for a PhysicalMoERow.
 * Contiguous rows read [byteStart, byteStart + min(maxBytes, byteLength)).
 * Strided rows read leading individual words at byteStart + j * strideBytes without
 * collapsing the strided address set into a contiguous interval.
 */
export async function readPhysicalRowPreview(
  model: Pick<UnifiedModel, 'tensors'>,
  row: PhysicalMoERow,
  maxBytes = MAX_PHYSICAL_PREVIEW_BYTES,
): Promise<PhysicalBytePreview> {
  const limit = Math.max(1, Math.min(MAX_PHYSICAL_PREVIEW_BYTES, Math.floor(maxBytes)));
  const tensor = findRowTensor(model, row);

  if (!tensor) {
    return {
      bytes: new Uint8Array(0),
      kind: row.address.kind,
      startByte: row.byteStart,
      totalByteLength: row.byteLength,
      truncated: false,
      unavailableReason: 'Source tensor descriptor not found in loaded model.',
    };
  }

  if (!tensor.source && !tensor.rawBytes) {
    return {
      bytes: new Uint8Array(0),
      kind: row.address.kind,
      startByte: row.byteStart,
      totalByteLength: row.byteLength,
      truncated: false,
      unavailableReason: 'Header-only or unloaded shard; raw byte payload is not mounted.',
    };
  }

  if (row.address.kind === 'contiguous') {
    const readLen = Math.min(limit, row.byteLength);
    if (readLen <= 0) {
      return {
        bytes: new Uint8Array(0),
        kind: 'contiguous',
        startByte: row.byteStart,
        totalByteLength: row.byteLength,
        truncated: false,
      };
    }
    let bytes: Uint8Array;
    if (tensor.source) {
      bytes = await tensor.source.readSlice(row.byteStart, row.byteStart + readLen);
    } else {
      const startRel = row.address.firstByte;
      bytes = tensor.rawBytes!.slice(startRel, startRel + readLen);
    }
    return {
      bytes,
      kind: 'contiguous',
      startByte: row.byteStart,
      totalByteLength: row.byteLength,
      truncated: row.byteLength > bytes.byteLength,
    };
  }

  // Strided address set: read leading individual words strictly without contiguous coalescing.
  const wordBytes = Math.max(1, row.address.wordBytes);
  const strideBytes = Math.max(wordBytes, row.address.strideBytes);
  const maxWords = Math.min(row.address.wordCount, Math.floor(limit / wordBytes));
  if (maxWords <= 0) {
    return {
      bytes: new Uint8Array(0),
      kind: 'strided',
      startByte: row.byteStart,
      totalByteLength: row.byteLength,
      sampledWords: 0,
      totalWords: row.address.wordCount,
      strideBytes,
      wordBytes,
      truncated: row.address.wordCount > 0,
      unavailableReason: `Word size (${wordBytes} B) exceeds ${limit}-byte preview bound.`,
    };
  }

  const out = new Uint8Array(maxWords * wordBytes);
  let written = 0;
  for (let j = 0; j < maxWords; j++) {
    let chunk: Uint8Array;
    if (tensor.source) {
      const absStart = row.byteStart + j * strideBytes;
      chunk = await tensor.source.readSlice(absStart, absStart + wordBytes);
    } else {
      const relStart = row.address.firstByte + j * strideBytes;
      chunk = tensor.rawBytes!.slice(relStart, relStart + wordBytes);
    }
    if (chunk.byteLength === 0) break;
    out.set(chunk.subarray(0, Math.min(wordBytes, out.byteLength - written)), written);
    written += Math.min(wordBytes, chunk.byteLength);
  }

  return {
    bytes: written === out.byteLength ? out : out.slice(0, written),
    kind: 'strided',
    startByte: row.byteStart,
    totalByteLength: row.byteLength,
    sampledWords: Math.floor(written / wordBytes),
    totalWords: row.address.wordCount,
    strideBytes,
    wordBytes,
    truncated: row.address.wordCount > maxWords,
  };
}

export interface PhysicalRowComparison {
  shapeMatch: boolean;
  dtypeMatch: boolean;
  byteLengthMatch: boolean;
  addressKindMatch: boolean;
  sameTensor: boolean;
  comparedBytes: number;
  differingByteIndices: number[];
}

export function comparePhysicalRows(
  a: PhysicalMoERow | undefined,
  b: PhysicalMoERow | undefined,
  bytesA?: Uint8Array | null,
  bytesB?: Uint8Array | null,
): PhysicalRowComparison {
  const shapeMatch = Boolean(a && b && a.shape.join(',') === b.shape.join(','));
  const dtypeMatch = Boolean(a && b && a.dtype === b.dtype);
  const byteLengthMatch = Boolean(a && b && a.byteLength === b.byteLength);
  const addressKindMatch = Boolean(a && b && a.address.kind === b.address.kind);
  const sameTensor = Boolean(a && b && a.name === b.name && a.source === b.source);

  const lenA = bytesA?.byteLength ?? 0;
  const lenB = bytesB?.byteLength ?? 0;
  const comparedBytes = Math.min(lenA, lenB);
  const differingByteIndices: number[] = [];
  if (bytesA && bytesB && comparedBytes > 0) {
    for (let i = 0; i < comparedBytes; i++) {
      if (bytesA[i] !== bytesB[i]) differingByteIndices.push(i);
    }
  }

  return {
    shapeMatch,
    dtypeMatch,
    byteLengthMatch,
    addressKindMatch,
    sameTensor,
    comparedBytes,
    differingByteIndices,
  };
}

export interface PhysicalExpertPin {
  layer: number;
  slot: number | null;
  role: PhysicalMoERole;
}
