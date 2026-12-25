/**
 * Patch-guarded edit coordinator for lazy-loaded `patchAlgebra`.
 *
 * Keeps `patchAlgebra` out of the initial entry bundle (`import type` only) while
 * guaranteeing that no patch-tracked edit can ever bypass conflict checks,
 * return success while `patchAlgebra` is unavailable, or mutate overlays/journal
 * before `patchAlgebra` has loaded and validated the incoming patch records.
 */

import type * as PatchAlgebraModule from './patchAlgebra';
import type { PatchRecord } from './types';

export type PatchAlgebraLike = Pick<
  typeof PatchAlgebraModule,
  'makePatchRecord' | 'mergePatchSets' | 'rebuildPatchLedger'
>;

export type ToastKind = 'info' | 'success' | 'warn' | 'error';

export interface PatchLedgerRef {
  current: PatchRecord[];
}

export interface RegisterPatchRecordsOptions {
  records: PatchRecord[];
  ledgerRef: PatchLedgerRef;
  patchAlgebra: PatchAlgebraLike | null;
  onToast: (kind: ToastKind, text: string) => void;
}

/**
 * Registers incoming `PatchRecord` entries against `ledgerRef.current`.
 *
 * Fails closed when `records.length > 0` and `patchAlgebra` is unavailable so
 * conflict detection can never be silently bypassed.
 */
export function registerPatchRecords({
  records,
  ledgerRef,
  patchAlgebra,
  onToast,
}: RegisterPatchRecordsOptions): boolean {
  if (records.length === 0) return true;
  if (!patchAlgebra) {
    onToast(
      'error',
      'Patch conflict verifier is not loaded; edit aborted to prevent bypassing conflict checks.',
    );
    return false;
  }

  const { merged, conflicts } = patchAlgebra.mergePatchSets(ledgerRef.current, records);
  if (conflicts.length > 0) {
    const [existing, incoming] = conflicts[0];
    const conflictDetail = existing.afterBytes
      ? `overlaps ledger patch ${existing.id}`
      : `overlaps full-layer composite ${existing.id} (digest ${existing.afterSha256.slice(0, 12)})`;
    onToast(
      'warn',
      `Patch conflict aborted: ${incoming.id} ${conflictDetail} on ${incoming.tensorName} [${incoming.byteStart}, ${incoming.byteEnd}) with different bytes. Undo the earlier edit or target a different range.`,
    );
    return false;
  }

  ledgerRef.current = merged;
  return true;
}

export interface ExecutePatchGuardedEditOptions {
  getLoadedPatchAlgebra: () => PatchAlgebraLike | null;
  loadPatchAlgebra: () => Promise<PatchAlgebraLike>;
  ledgerRef: PatchLedgerRef;
  getEpoch: () => number;
  buildPatchRecords: (pa: PatchAlgebraLike) => PatchRecord[];
  commit: (records: PatchRecord[]) => void;
  onToast: (kind: ToastKind, text: string) => void;
}

/**
 * Ensures `patchAlgebra` is loaded before building patch records, checking for
 * conflicts, and committing overlays/journal state.
 *
 * - Never writes overlays or journal entries while `patchAlgebra` is still loading.
 * - Aborts cleanly (returning `false`) if `loadPatchAlgebra()` rejects.
 * - Aborts cleanly (returning `false`) if `getEpoch()` changes while loading
 *   (e.g. model switch, undo, redo, or revert occurred mid-load).
 * - Aborts cleanly (returning `false`) if `registerPatchRecords()` detects a conflict.
 */
export async function executePatchGuardedEdit({
  getLoadedPatchAlgebra,
  loadPatchAlgebra,
  ledgerRef,
  getEpoch,
  buildPatchRecords,
  commit,
  onToast,
}: ExecutePatchGuardedEditOptions): Promise<boolean> {
  const startEpoch = getEpoch();
  let pa = getLoadedPatchAlgebra();
  if (!pa) {
    try {
      pa = await loadPatchAlgebra();
    } catch (err) {
      onToast(
        'error',
        `Failed to load patch conflict verifier: ${err instanceof Error ? err.message : String(err)}. Edit aborted.`,
      );
      return false;
    }
  }

  if (getEpoch() !== startEpoch) {
    return false;
  }

  const records = buildPatchRecords(pa);
  if (!registerPatchRecords({ records, ledgerRef, patchAlgebra: pa, onToast })) {
    return false;
  }

  commit(records);
  return true;
}
