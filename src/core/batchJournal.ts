import type { JournalBatchTensorSnapshot, JournalEntry, UnifiedModel } from './types';
import type { GradientOpSpec } from './weightMath';

/**
 * Formats a concise, human-readable journal summary for a surgical gradient edit.
 */
export function formatGradientOpSummary(tensorName: string, op: GradientOpSpec): string {
  switch (op.kind) {
    case 'zero':
      return `Zeroed gradient tensor ${tensorName} (G → 0)`;
    case 'clip':
      return `Clipped gradient ${tensorName} to ±${Math.abs(op.limit)}`;
    case 'mask_below':
      return `Masked gradient ${tensorName} (|G| < ${op.threshold} → 0)`;
    case 'scale':
      return `Scaled gradient ${tensorName} ×${op.factor}`;
  }
}

/**
 * Applies a `grad_edit` journal entry in either the undo or redo direction,
 * returning a new `Map` without mutating the input map.
 */
export function applyGradEditOverlayTransition(
  current: Map<string, Float32Array>,
  entry: Pick<JournalEntry, 'tensorName' | 'beforeGradFloat' | 'afterGradFloat'>,
  direction: 'undo' | 'redo',
): Map<string, Float32Array> {
  const next = new Map(current);
  const target = direction === 'undo' ? entry.beforeGradFloat : entry.afterGradFloat;
  if (target !== undefined) {
    next.set(entry.tensorName, target);
  } else {
    next.delete(entry.tensorName);
  }
  return next;
}

/**
 * Applies a multi-tensor batch journal entry in either the undo or redo direction,
 * returning new `floatOverlays` and `rawOverlays` maps. On undo, tensors that had no
 * overlay prior to the batch are cleanly deleted so `modifiedTensorNames` stays accurate.
 */
export function applyBatchTensorOverlayTransition(
  currentFloats: Map<string, Float32Array>,
  currentRaws: Map<string, Uint8Array>,
  batchTensors: readonly JournalBatchTensorSnapshot[],
  direction: 'undo' | 'redo',
): {
  floatOverlays: Map<string, Float32Array>;
  rawOverlays: Map<string, Uint8Array>;
} {
  const nextFloats = new Map(currentFloats);
  const nextRaws = new Map(currentRaws);

  if (direction === 'undo') {
    for (const snap of batchTensors) {
      if (snap.beforeHadFloatOverlay) {
        nextFloats.set(snap.tensorName, snap.beforeFloat);
      } else {
        nextFloats.delete(snap.tensorName);
      }
      if (snap.beforeHadRawOverlay) {
        nextRaws.set(snap.tensorName, snap.beforeRaw);
      } else {
        nextRaws.delete(snap.tensorName);
      }
    }
  } else {
    for (const snap of batchTensors) {
      nextFloats.set(snap.tensorName, snap.afterFloat);
      nextRaws.set(snap.tensorName, snap.afterRaw);
    }
  }

  return { floatOverlays: nextFloats, rawOverlays: nextRaws };
}

/**
 * Returns true if the active model is compatible with the built-in MicroLlama-4L
 * demo pair (`MicroLlama-4L-Instruct.gguf` and `MicroLlama-4L.grad.safetensors`).
 */
export function isMicroLlamaDemoCompatible(model: Pick<UnifiedModel, 'fileName' | 'tensors'>): boolean {
  if (/^microllama-4l/i.test(model.fileName)) {
    return true;
  }
  // Also accept custom-named copies that share the canonical MicroLlama-4L attention projection shape.
  return model.tensors.some(
    (t) =>
      t.name === 'blk.0.attn_q.weight' &&
      t.logicalShape.length === 2 &&
      t.logicalShape[0] === 128 &&
      t.logicalShape[1] === 128,
  );
}
