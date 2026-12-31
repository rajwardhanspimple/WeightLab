import type { CompositeByteSegment, JournalEntry } from '../types';

export type ExpertModificationStatus = 'edited' | 'pasted' | 'ablated' | 'cross_arch_mixed';

/**
 * Set or delete a single overlay key in a Map without mutating the input.
 * Returns the original Map reference when deleting a key that is already absent.
 */
export function applyOverlayTransition<T>(
  map: Map<string, T>,
  key: string,
  nextValue: T | undefined,
): Map<string, T> {
  if (nextValue === undefined && !map.has(key)) return map;
  const next = new Map(map);
  if (nextValue === undefined) next.delete(key);
  else next.set(key, nextValue);
  return next;
}

/**
 * Apply a multi-key Map patch where `undefined` values delete keys and defined
 * values set them, matching `beforeExpertSlices` / `afterExpertSlices` snapshots.
 */
export function applyOverlayMapPatch<T>(
  map: Map<string, T>,
  patch: Map<string, T | undefined>,
): Map<string, T> {
  const next = new Map(map);
  for (const [k, v] of patch.entries()) {
    if (v === undefined) next.delete(k);
    else next.set(k, v);
  }
  return next;
}

export interface OverlayHistoryState {
  floatOverlays: Map<string, Float32Array>;
  rawOverlays: Map<string, Uint8Array>;
  promotedDtypes: Map<string, string>;
  gradOverlays: Map<string, Float32Array>;
  expertSliceOverlays: Map<string, Uint8Array>;
  layerBinaryOverrides: Map<string, CompositeByteSegment[]>;
  modifiedExperts: Map<string, ExpertModificationStatus>;
  expertBinaryDiffs: Map<string, unknown>;
}

/**
 * Pure, deterministic state transition for applying a `JournalEntry` in either
 * `'undo'` or `'redo'` direction across all overlay maps.
 */
export function applyJournalOverlayStep(
  state: OverlayHistoryState,
  entry: JournalEntry,
  direction: 'undo' | 'redo',
): OverlayHistoryState {
  let {
    floatOverlays,
    rawOverlays,
    promotedDtypes,
    gradOverlays,
    expertSliceOverlays,
    layerBinaryOverrides,
    modifiedExperts,
    expertBinaryDiffs,
  } = state;

  if (entry.editMode === 'meta_kv') {
    return state;
  }

  if (entry.editMode === 'gradient_edit') {
    const targetGrad = direction === 'undo' ? entry.beforeGrad : entry.afterGrad;
    gradOverlays = applyOverlayTransition(gradOverlays, entry.tensorName, targetGrad);
    return {
      floatOverlays,
      rawOverlays,
      promotedDtypes,
      gradOverlays,
      expertSliceOverlays,
      layerBinaryOverrides,
      modifiedExperts,
      expertBinaryDiffs,
    };
  }

  if (
    entry.editMode === 'moe_edit' ||
    entry.editMode === 'moe_paste' ||
    entry.editMode === 'revert_tensor' ||
    entry.editMode === 'revert_moe_expert'
  ) {
    if (entry.editMode === 'revert_tensor') {
      const targetFloat = direction === 'undo' ? entry.beforeFloat : undefined;
      const targetRaw = direction === 'undo' ? entry.beforeRaw : undefined;
      const targetPromoted = direction === 'undo' ? entry.beforePromotedDtype ?? undefined : undefined;
      if (direction === 'redo' || entry.beforeFloat !== undefined) {
        floatOverlays = applyOverlayTransition(floatOverlays, entry.tensorName, targetFloat);
      }
      if (direction === 'redo' || entry.beforeRaw !== undefined) {
        rawOverlays = applyOverlayTransition(rawOverlays, entry.tensorName, targetRaw);
      }
      if (direction === 'redo' || entry.beforePromotedDtype) {
        promotedDtypes = applyOverlayTransition(promotedDtypes, entry.tensorName, targetPromoted);
      }
    }

    const slicePatch = direction === 'undo' ? entry.beforeExpertSlices : entry.afterExpertSlices;
    if (slicePatch) {
      expertSliceOverlays = applyOverlayMapPatch(expertSliceOverlays, slicePatch);
    }

    const layerPatch = direction === 'undo' ? entry.beforeLayerOverrides : entry.afterLayerOverrides;
    if (layerPatch) {
      layerBinaryOverrides = applyOverlayMapPatch(layerBinaryOverrides, layerPatch);
    }

    const modPatch = direction === 'undo' ? entry.beforeModifiedExperts : entry.afterModifiedExperts;
    if (modPatch) {
      modifiedExperts = applyOverlayMapPatch(modifiedExperts, modPatch);
    }

    const diffPatch = direction === 'undo' ? entry.beforeExpertBinaryDiffs : entry.afterExpertBinaryDiffs;
    if (diffPatch) {
      expertBinaryDiffs = applyOverlayMapPatch(expertBinaryDiffs, diffPatch as Map<string, unknown | undefined>);
    } else if (direction === 'undo' && entry.beforeModifiedExperts) {
      const next = new Map(expertBinaryDiffs);
      for (const [k, v] of entry.beforeModifiedExperts.entries()) {
        if (v === undefined) next.delete(k);
      }
      expertBinaryDiffs = next;
    }

    return {
      floatOverlays,
      rawOverlays,
      promotedDtypes,
      gradOverlays,
      expertSliceOverlays,
      layerBinaryOverrides,
      modifiedExperts,
      expertBinaryDiffs,
    };
  }

  // Float / raw / promote_dtype tensor edits
  if (entry.beforeFloat !== undefined || entry.afterFloat !== undefined) {
    const targetFloat = direction === 'undo' ? entry.beforeFloat : entry.afterFloat;
    floatOverlays = applyOverlayTransition(floatOverlays, entry.tensorName, targetFloat);
  }
  if (entry.beforeRaw !== undefined || entry.afterRaw !== undefined) {
    const targetRaw = direction === 'undo' ? entry.beforeRaw : entry.afterRaw;
    rawOverlays = applyOverlayTransition(rawOverlays, entry.tensorName, targetRaw);
  }
  if (entry.editMode === 'promote_dtype') {
    const targetPromoted =
      direction === 'undo'
        ? entry.beforePromotedDtype ?? undefined
        : entry.afterPromotedDtype ?? undefined;
    promotedDtypes = applyOverlayTransition(promotedDtypes, entry.tensorName, targetPromoted);
  }

  return {
    floatOverlays,
    rawOverlays,
    promotedDtypes,
    gradOverlays,
    expertSliceOverlays,
    layerBinaryOverrides,
    modifiedExperts,
    expertBinaryDiffs,
  };
}
