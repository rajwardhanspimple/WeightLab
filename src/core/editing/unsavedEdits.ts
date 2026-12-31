import type { MetadataEntry } from '../types';

export interface UnsavedEditSummary {
  hasUnsavedEdits: boolean;
  totalCount: number;
  tensorCount: number;
  metadataCount: number;
  gradientCount: number;
}

export function countModifiedMetadata(metadata: readonly MetadataEntry[]): number {
  return metadata.filter((m) => m.isModified || m.isAdded || m.isDeleted).length;
}

export function computeUnsavedEditSummary(input: {
  isReadOnly?: boolean;
  modifiedTensorCount: number;
  metadata: readonly MetadataEntry[];
  gradientOverlayCount: number;
}): UnsavedEditSummary {
  if (input.isReadOnly) {
    return { hasUnsavedEdits: false, totalCount: 0, tensorCount: 0, metadataCount: 0, gradientCount: 0 };
  }
  const tensorCount = Math.max(0, input.modifiedTensorCount);
  const metadataCount = countModifiedMetadata(input.metadata);
  const gradientCount = Math.max(0, input.gradientOverlayCount);
  const totalCount = tensorCount + metadataCount + gradientCount;
  return { hasUnsavedEdits: totalCount > 0, totalCount, tensorCount, metadataCount, gradientCount };
}

export function formatUnsavedEditSummary(s: UnsavedEditSummary): string {
  const p = [
    s.tensorCount && `${s.tensorCount} tensor${s.tensorCount === 1 ? '' : 's'}`,
    s.metadataCount && `${s.metadataCount} metadata ${s.metadataCount === 1 ? 'entry' : 'entries'}`,
    s.gradientCount && `${s.gradientCount} gradient ${s.gradientCount === 1 ? 'overlay' : 'overlays'}`,
  ].filter(Boolean);
  const head = `${s.totalCount} unsaved edit${s.totalCount === 1 ? '' : 's'}`;
  return p.length ? `${head} (${p.join(', ')})` : head;
}
