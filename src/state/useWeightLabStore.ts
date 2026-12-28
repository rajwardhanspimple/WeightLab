import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ColormapName } from '../core/colormaps';
import {
  DEFAULT_STARTUP_DEMO_ID,
  DEMO_FIXTURES,
  DemoModelId,
  loadDemoGradientModel,
  loadDemoModel,
  loadDemoVariantB,
} from '../core/demoModels';
import type {
  CrossLayerKLTrendReport,
  LayerKLEvaluationReport,
  ModelStructuralCompatibilityReport,
  SwapConfidenceReport,
} from '../core/expertEvaluator';
import {
  buildBlobFromCompositeSegments,
  PriorityBytePatch,
  toBlobPart,
} from '../core/byteSource';
import {
  buildDirtyShardSafetensorsExport,
  buildMergedStreamingTensorSegments,
  DirtyShardExportSummary,
  ExportShardArtifact,
} from '../core/streamingExport';
import type {
  AlignedExpertCandidate,
  CompiledExpertStrategyPlan,
  ModelLayerAlignmentMap,
  StrategyDonorId,
} from '../core/expertStrategy';
import {
  createTensorIO,
} from '../core/tensorIO';
import { ByteBudgetedFloatLru } from '../core/floatLruCache';
import type {
  ModelMergeProgress,
  RunAsyncModelMergeResult,
} from '../core/streamingDiff';
import type {
  ComparativeExpertProfileReport,
} from '../core/expertProfile';
import type {
  ExpertSpectralScan,
  LayerDeepScanReport,
} from '../core/moeHealthEngine';
import type {
  MoEXExtractedExpertRecord,
  MoEXExtractionOptions,
  MoEXExtractionResult,
  ParsedMoEXArchive,
} from '../core/moexCodec';
import {
  describeStandaloneJsonError,
  buildSafetensorsHeaderBytes,
  detectModelFormat,
  detectModelFormatFromFile,
  formatUnsupportedModelError,
  parseGGUF,
  parseGGUFStreaming,
  parseNpy,
  parseONNX,
  parseSafetensors,
  parseSafetensorsStreaming,
  parseShardedSafetensorsFiles,
  parseShardedSafetensorsStreaming,
  serializeNpy,
  serializeONNX,
  serializeSafetensors,
} from '../core/formatsCodec';
import {
  buildGGUFHeaderBytes,
  SerializableTensor,
  serializeGGUF,
  StreamingSerializableTensor,
} from '../core/ggufCodec';
import {
  decodeTensorBytesToFloat32,
  dequantizeBlock,
  encodeFloat32ToTensorBytes,
  encodeFloat32ToTensorBytesWithCertificates,
  encodeScalarFloatBytes,
  getDtypeSpecForName,
  inspectTensorBlock,
  storedBlockAddress,
  isWideSourceScalar,
  patchQuantBlockSingleCellFloat,
  patchQuantizedBlockField,
  summarizeQuantCertificates,
  toggleIEEE754Bit,
} from '../core/quantCodecs';
import {
  BlockInspectionResult,
  BlockQuantCertificate,
  ByteSliceSource,
  CompositeByteSegment,
  createBlobByteSource,
  createCompositeByteSource,
  createFileByteSource,
  createMemoryByteSource,
  dtypeNameToGGMLType,
  getMatrixDims,
  JournalEntry,
  MetadataEntry,
  SliceRegion,
  TensorRecord,
  TensorStats,
  UnifiedModel,
  VerificationReport,
} from '../core/types';
import {
  applyOverlayMapPatch,
  applyOverlayTransition,
} from '../core/journalHistory';
import {
  applyBulkOp,
  applyGradientOp,
  applyHeadAblation,
  applyOfflineGradientStep,
  BulkOpSpec,
  computeTensorStats,
  GradientOpSpec,
  MergeMethod,
  sha256Hex,
  verifyExportIntegrity,
  verifyStreamingExportIntegrity,
} from '../core/weightMath';
import type {
  CrossArchAlignmentMethod,
  CrossArchDonorSummary,
  CrossArchRouterCalibrationInput,
  ExecuteMoeStrategyOptions,
  CrossArchRouterCalibrationReceipt,
  MoEArchitectureInfo,
  MoEClipboardPayload,
  MoEExpertBinaryDiff,
  MoEExpertEditOp,
  MoEExpertStatus,
  MoEHealthReport,
  MoEProjectionKey,
  MoETransferProvenance,
  transplantCrossArchExpert,
} from '../core/moeEngine';
import { makeExpertIdKey, makeExpertSliceKey, parseExpertSliceKey } from '../core/moeKeys';
import { resolveBaseTensorFloats } from '../core/tensorFloatHelpers';
import type { MoEWmapValidationReport } from '../core/wmapCodec';
import type { PatchRecord } from '../core/patchAlgebra';
import type { ByotTelemetry } from '../core/byotTelemetry';
import type { HopeSolveResult } from '../core/hopeSolver';
import {
  createTensorRevisionTracker,
  executePatchGuardedEdit,
  registerPatchRecords,
  type PatchAlgebraLike,
} from '../core/patchEditGuard';
import { computeUnsavedEditSummary } from '../core/unsavedEdits';
import {
  getLoadedByotTelemetry,
  getLoadedHopeSolver,
  getLoadedMoeEngine,
  getLoadedMoexCodec,
  getLoadedPatchAlgebra,
  loadByotTelemetry,
  loadExpertEvaluator,
  loadExpertProfile,
  loadExpertStrategy,
  loadHfLiveLoader,
  loadHopeSolver,
  loadMoeEngine,
  loadMoeHealthEngine,
  loadMoexCodec,
  loadPatchAlgebra,
  loadStructureVerifier,
  loadWmapCodec,
} from '../core/lazyEngines';

const STREAMING_THRESHOLD_BYTES = 16 * 1024 * 1024; // 16 MB+ files use zero-RAM File.slice streaming
const MAX_HYDRATED_TENSOR_BYTES = 32 * 1024 * 1024; // Full hydration up to 32 MB raw/tensor (covers 100% of Inkling-2-Mini attention matrices); giant embeddings/FFN use block-aligned window
const MAX_HYDRATED_TENSOR_ELEMENTS = 32 * 1024 * 1024; // Cap full decoded Float32 buffer at 128 MB (32M floats) so ultra-low-bit tensors never blow browser RAM
const WINDOWED_HYDRATE_BYTES = 4 * 1024 * 1024;
const MAX_RAW_LRU_BYTES = 192 * 1024 * 1024; // Bounded 192 MB LRU cache for disk-backed raw bytes
const MAX_FLOAT_LRU_BYTES = 256 * 1024 * 1024; // Bounded 256 MB LRU cache for decoded Float32Arrays

export type { DirtyShardExportSummary, ExportShardArtifact };

export interface ExportArtifactResult {
  bytes?: Uint8Array;
  blob?: Blob;
  streamSource: ByteSliceSource;
  fileName: string;
  report: VerificationReport;
  isStreamingExport: boolean;
  shardExport?: DirtyShardExportSummary;
}

export type WorkspaceTab = 'studio' | 'moe' | 'gradients' | 'ablation' | 'diff' | 'metadata';
export type StudioLens = 'binary' | '3d-model' | '3d-neurons' | '3d-heightmap' | 'dag' | 'heatmap' | 'distribution' | 'grid';
export interface PendingDiscardAction {
  description: string;
  proceed: () => void;
}

function syncOverlay<T>(
  ref: { current: Map<string, T> },
  setter: (updater: (prev: Map<string, T>) => Map<string, T>) => void,
  name: string,
  val: T | undefined,
) {
  ref.current = applyOverlayTransition(ref.current, name, val);
  setter((prev) => applyOverlayTransition(prev, name, val));
}

export interface CrossArchLiveOverlaySnapshot {
  expertSliceOverlays: Map<string, Uint8Array>;
  layerBinaryOverrides: Map<string, CompositeByteSegment[]>;
  rawOverlays: Map<string, Uint8Array>;
  modifiedExperts: Map<string, MoEExpertStatus>;
  expertBinaryDiffs: Map<string, MoEExpertBinaryDiff>;
  moeTransfers: MoETransferProvenance[];
  byotTelemetry?: ByotTelemetry | null;
  activationSeq?: number;
}

export interface CrossArchTransplantCommitInput {
  donorModel: UnifiedModel;
  targetLayer: MoEArchitectureInfo['layers'][number];
  options: {
    donorLayerIndex: number;
    donorSlotIndex: number;
    targetLayerIndex: number;
    targetExpertIndex: number;
    alignmentMethod: CrossArchAlignmentMethod;
    blendAlpha: number;
    routerCalibration?: CrossArchRouterCalibrationInput;
  };
  result: Awaited<ReturnType<typeof transplantCrossArchExpert>>;
  expertSliceOverlays: Map<string, Uint8Array>;
  layerBinaryOverrides: Map<string, CompositeByteSegment[]>;
  rawOverlays: Map<string, Uint8Array>;
  modifiedExperts: Map<string, MoEExpertStatus>;
  expertBinaryDiffs: Map<string, MoEExpertBinaryDiff>;
  moeTransfers: MoETransferProvenance[];
  seq: number;
  /** Optional live snapshot getter to re-read latest overlays/revisions after every await. */
  getLatestState?: () => CrossArchLiveOverlaySnapshot;
  expectedActivationSeq?: number;
  /** Pre-await target slice snapshot keyed by makeExpertSliceKey(tensorName, targetExpertIndex). */
  expectedTargetSlices?: Map<string, Uint8Array | undefined>;
  /** Pre-await tensor revision tokens keyed by tensorName. */
  expectedTensorRevisions?: Map<string, string>;
  getTensorRevision?: (tensorName: string) => string;
  bumpTensorRevision?: (tensorName: string) => void;
  setExpertSliceOverlays: (next: Map<string, Uint8Array>) => void;
  setModifiedExperts: (updater: (prev: Map<string, MoEExpertStatus>) => Map<string, MoEExpertStatus>) => void;
  setExpertBinaryDiffs: (
    updater: (prev: Map<string, MoEExpertBinaryDiff>) => Map<string, MoEExpertBinaryDiff>,
  ) => void;
  setMoeTransfers: (next: MoETransferProvenance[]) => void;
  setLastMoeWmapValidation: (next: null) => void;
  setHydrationRevision: (updater: (r: number) => number) => void;
  pushJournal: (entry: Omit<JournalEntry, 'id' | 'seq' | 'timestamp'>) => void;
  showToast: (kind: 'info' | 'success' | 'warn' | 'error', text: string) => void;
}

function hasStaleTargetConflict(params: {
  latest: CrossArchLiveOverlaySnapshot;
  expectedActivationSeq?: number;
  expectedTargetSlices?: Map<string, Uint8Array | undefined>;
  expectedTensorRevisions?: Map<string, string>;
  getTensorRevision?: (tensorName: string) => string;
}): boolean {
  const {
    latest,
    expectedActivationSeq,
    expectedTargetSlices,
    expectedTensorRevisions,
    getTensorRevision,
  } = params;
  if (
    expectedActivationSeq !== undefined &&
    latest.activationSeq !== undefined &&
    latest.activationSeq !== expectedActivationSeq
  ) {
    return true;
  }
  if (expectedTensorRevisions && getTensorRevision) {
    for (const [tensorName, expectedRev] of expectedTensorRevisions.entries()) {
      if (getTensorRevision(tensorName) !== expectedRev) {
        return true;
      }
    }
  }
  if (expectedTargetSlices) {
    for (const [sliceKey, expectedBytes] of expectedTargetSlices.entries()) {
      if (latest.expertSliceOverlays.get(sliceKey) !== expectedBytes) {
        return true;
      }
    }
  }
  return false;
}

export async function commitCrossArchTransplantResult(
  input: CrossArchTransplantCommitInput,
): Promise<
  | {
      aborted: false;
      diff: MoEExpertBinaryDiff;
      transfer: MoETransferProvenance;
      bridgeLabel: string;
      routerCalibration: CrossArchRouterCalibrationReceipt;
    }
  | {
      aborted: true;
      diff: null;
      transfer: null;
      bridgeLabel: string;
      routerCalibration: CrossArchRouterCalibrationReceipt;
    }
  | null
> {
  const {
    donorModel,
    targetLayer,
    options,
    result,
    expertSliceOverlays,
    layerBinaryOverrides,
    rawOverlays,
    modifiedExperts,
    expertBinaryDiffs,
    moeTransfers,
    seq,
    getLatestState,
    expectedActivationSeq,
    expectedTargetSlices,
    expectedTensorRevisions,
    getTensorRevision,
    bumpTensorRevision,
    setExpertSliceOverlays,
    setModifiedExperts,
    setExpertBinaryDiffs,
    setMoeTransfers,
    setLastMoeWmapValidation,
    setHydrationRevision,
    pushJournal,
    showToast,
  } = input;

  const isValidated = result.alignmentReceipt.basisCorrespondence !== 'unverified_degenerate_calibration';
  if (!isValidated) {
    const reason =
      result.alignmentReceipt.verificationRefusalReason ??
      'Degenerate or zero-rank paired calibration activations cannot verify basis correspondence.';
    showToast(
      'error',
      `Refused unverified cross-arch mix (${options.alignmentMethod}) for L${options.targetLayerIndex}·E${options.targetExpertIndex}: ${reason} Editable overlays were not modified.`,
    );
    return null;
  }

  const readLatest = (): CrossArchLiveOverlaySnapshot =>
    getLatestState?.() ?? {
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
      modifiedExperts,
      expertBinaryDiffs,
      moeTransfers,
    };

  const {
    resolveMoEProjectionTensor,
    stageCrossArchTransplantOverlays,
    computeExpertBinaryDiff,
  } = await loadMoeEngine();

  const latestAfterLoad = readLatest();
  if (
    hasStaleTargetConflict({
      latest: latestAfterLoad,
      expectedActivationSeq,
      expectedTargetSlices,
      expectedTensorRevisions,
      getTensorRevision,
    })
  ) {
    showToast(
      'warn',
      `Aborted stale cross-arch mix for L${options.targetLayerIndex}·E${options.targetExpertIndex}: a newer edit landed on the target tensor while awaiting.`,
    );
    return null;
  }

  const staged = stageCrossArchTransplantOverlays({
    targetLayer,
    targetExpertIndex: options.targetExpertIndex,
    calibrationRequested: Boolean(options.routerCalibration),
    result,
    expertSliceOverlays: latestAfterLoad.expertSliceOverlays,
  });

  if (!staged.committed) {
    showToast(
      staged.toastType,
      staged.toastMessage ??
        `Router calibration failed closed — transplant aborted atomically: ${result.routerCalibration.reason}`,
    );
    return {
      aborted: true as const,
      diff: null,
      transfer: null,
      bridgeLabel: result.bridgeLabel,
      routerCalibration: result.routerCalibration,
    };
  }

  const { beforeSlices, afterSlices, nextSlices, projections, primaryTensorName } = staged;
  const touchedTensorNames = new Set<string>();
  for (const proj of projections) {
    const bytes = result.nextProjectionBytes[proj];
    const res = resolveMoEProjectionTensor(targetLayer, proj, options.targetExpertIndex);
    if (!bytes || !res) continue;
    touchedTensorNames.add(res.tensor.name);
  }

  const diff = await computeExpertBinaryDiff(
    targetLayer,
    options.targetExpertIndex,
    'cross_arch_mixed',
    nextSlices,
    latestAfterLoad.layerBinaryOverrides,
    latestAfterLoad.rawOverlays,
  );

  // Re-check latest state/revisions AFTER computeExpertBinaryDiff await so a concurrent
  // edit that landed during diff hashing is never overwritten.
  const latestAtCommit = readLatest();
  if (
    hasStaleTargetConflict({
      latest: latestAtCommit,
      expectedActivationSeq,
      expectedTargetSlices,
      expectedTensorRevisions,
      getTensorRevision,
    })
  ) {
    showToast(
      'warn',
      `Aborted stale cross-arch mix for L${options.targetLayerIndex}·E${options.targetExpertIndex}: a newer edit landed on the target tensor while awaiting.`,
    );
    return null;
  }

  // Rebase onto latest overlays so concurrent edits on OTHER experts are preserved.
  const committedSlices = new Map(latestAtCommit.expertSliceOverlays);
  for (const [sliceKey, bytes] of afterSlices.entries()) {
    if (bytes) committedSlices.set(sliceKey, bytes);
  }

  const eid = makeExpertIdKey(options.targetLayerIndex, options.targetExpertIndex);
  const beforeMod = new Map<string, MoEExpertStatus | undefined>([[eid, latestAtCommit.modifiedExperts.get(eid)]]);
  const afterMod = new Map<string, MoEExpertStatus | undefined>([[eid, 'cross_arch_mixed']]);

  const transferRecord: MoETransferProvenance = {
    id: `tr_xarch_${Date.now()}_${seq}`,
    kind: 'cross_arch_mix',
    sourceModelFileName: donorModel.fileName,
    sourceArch: donorModel.arch,
    sourceLayerIndex: options.donorLayerIndex,
    sourceSlotIndex: options.donorSlotIndex,
    targetLayerIndex: options.targetLayerIndex,
    targetExpertIndex: options.targetExpertIndex,
    alignmentMethod: options.alignmentMethod,
    blendAlpha: options.blendAlpha,
    projections,
    byteLength: result.totalBytes,
    sha256: result.combinedSha256,
    validated: isValidated,
    recordedAt: Date.now(),
    alignmentReceipt: result.alignmentReceipt,
  };

  const beforeDiffs = new Map<string, unknown>([[eid, latestAtCommit.expertBinaryDiffs.get(eid)]]);
  const afterDiffs = new Map<string, unknown>([[eid, diff]]);
  const beforeTransfers = [...latestAtCommit.moeTransfers];
  const afterTransfers = [transferRecord, ...latestAtCommit.moeTransfers];

  for (const tensorName of touchedTensorNames) {
    bumpTensorRevision?.(tensorName);
  }
  setExpertSliceOverlays(committedSlices);
  setModifiedExperts((prev) => new Map(prev).set(eid, 'cross_arch_mixed'));
  setExpertBinaryDiffs((prev) => new Map(prev).set(eid, diff));
  setMoeTransfers(afterTransfers);
  setLastMoeWmapValidation(null);
  setHydrationRevision((r) => r + 1);

  pushJournal({
    tensorName: primaryTensorName,
    editMode: 'moe_paste',
    summary: `Cross-Arch Mix ${donorModel.fileName} [L${options.donorLayerIndex}·Slot${options.donorSlotIndex}] → L${options.targetLayerIndex}·E${options.targetExpertIndex} (${options.alignmentMethod}, α=${options.blendAlpha.toFixed(2)})`,
    affectedCount: Math.max(1, result.affectedCount),
    maxAbsDelta: result.maxAbsDelta,
    hasNonFinite: false,
    beforeExpertSlices: beforeSlices,
    afterExpertSlices: afterSlices,
    beforeModifiedExperts: beforeMod,
    afterModifiedExperts: afterMod,
    beforeExpertBinaryDiffs: beforeDiffs,
    afterExpertBinaryDiffs: afterDiffs,
    beforeMoeTransfers: beforeTransfers,
    afterMoeTransfers: afterTransfers,
  });

  showToast(
    'success',
    result.routerCalibration?.routerUpdated
      ? `Cross-arch mixed ${donorModel.arch} L${options.donorLayerIndex}·#${options.donorSlotIndex} → L${options.targetLayerIndex}·E${options.targetExpertIndex} (Δ${diff.byteDiffPct.toFixed(1)}% bytes · router calibrated)`
      : `Cross-arch mixed ${donorModel.arch} L${options.donorLayerIndex}·#${options.donorSlotIndex} → L${options.targetLayerIndex}·E${options.targetExpertIndex} (Δ${diff.byteDiffPct.toFixed(1)}% bytes · RMS-matched)`,
  );

  return {
    aborted: false as const,
    diff,
    transfer: transferRecord,
    bridgeLabel: result.bridgeLabel,
    routerCalibration: result.routerCalibration,
  };
}

export async function runAsyncCrossArchMix(input: {
  targetModel: UnifiedModel;
  targetLayer: MoEArchitectureInfo['layers'][number];
  options: {
    donorDemoId?: StrategyDonorId;
    donorModelOverride?: UnifiedModel;
    donorLayerIndex: number;
    donorSlotIndex: number;
    targetLayerIndex: number;
    targetExpertIndex: number;
    alignmentMethod: CrossArchAlignmentMethod;
    blendAlpha: number;
    tiesTrimPercent?: number;
    routerCalibration?: CrossArchRouterCalibrationInput;
  };
  loadDonorModel: (donorDemoId: StrategyDonorId) => Promise<UnifiedModel>;
  getLatestState: () => CrossArchLiveOverlaySnapshot;
  getTensorRevision: (tensorName: string) => string;
  bumpTensorRevision: (tensorName: string) => void;
  getSeq: () => number;
  setExpertSliceOverlays: (next: Map<string, Uint8Array>) => void;
  setModifiedExperts: (updater: (prev: Map<string, MoEExpertStatus>) => Map<string, MoEExpertStatus>) => void;
  setExpertBinaryDiffs: (
    updater: (prev: Map<string, MoEExpertBinaryDiff>) => Map<string, MoEExpertBinaryDiff>,
  ) => void;
  setMoeTransfers: (next: MoETransferProvenance[]) => void;
  setLastMoeWmapValidation: (next: null) => void;
  setHydrationRevision: (updater: (r: number) => number) => void;
  pushJournal: (entry: Omit<JournalEntry, 'id' | 'seq' | 'timestamp'>) => void;
  showToast: (kind: 'info' | 'success' | 'warn' | 'error', text: string) => void;
}): Promise<
  | {
      aborted: false;
      diff: MoEExpertBinaryDiff;
      transfer: MoETransferProvenance;
      bridgeLabel: string;
      routerCalibration: CrossArchRouterCalibrationReceipt;
    }
  | {
      aborted: true;
      diff: null;
      transfer: null;
      bridgeLabel: string;
      routerCalibration: CrossArchRouterCalibrationReceipt;
    }
  | null
> {
  const {
    targetModel,
    targetLayer,
    options,
    loadDonorModel,
    getLatestState,
    getTensorRevision,
    bumpTensorRevision,
    getSeq,
    setExpertSliceOverlays,
    setModifiedExperts,
    setExpertBinaryDiffs,
    setMoeTransfers,
    setLastMoeWmapValidation,
    setHydrationRevision,
    pushJournal,
    showToast,
  } = input;

  const initialState = getLatestState();
  const expectedActivationSeq = initialState.activationSeq;

  const [donorModel, { transplantCrossArchExpert, resolveMoEProjectionTensor }] = await Promise.all([
    options.donorModelOverride
      ? Promise.resolve(options.donorModelOverride)
      : options.donorDemoId
        ? loadDonorModel(options.donorDemoId)
        : Promise.resolve(null),
    loadMoeEngine(),
  ]);

  if (!donorModel) {
    showToast('error', 'Select a donor model to mix from.');
    return null;
  }

  let targetSourceSHA256 = options.routerCalibration?.sourceSHA256;
  if (
    !targetSourceSHA256 &&
    options.routerCalibration &&
    targetModel.sourceFiles?.length === 1 &&
    targetModel.sourceFiles[0] &&
    targetModel.sourceFiles[0].size > 0 &&
    targetModel.sourceFiles[0].size <= 64 * 1024 * 1024
  ) {
    try {
      const srcBytes = await targetModel.sourceFiles[0].source.readSlice(0, targetModel.sourceFiles[0].size);
      targetSourceSHA256 = await sha256Hex(srcBytes);
    } catch {
      // Leave undefined if source bytes cannot be read; native staging will fail closed without bound sourceSHA256.
    }
  }

  // Re-read current overlays & revisions AFTER awaiting donor/engine lazy load.
  const preTransplantState = getLatestState();
  if (
    expectedActivationSeq !== undefined &&
    preTransplantState.activationSeq !== undefined &&
    preTransplantState.activationSeq !== expectedActivationSeq
  ) {
    showToast('warn', 'Aborted cross-arch mix: active model changed while loading donor.');
    return null;
  }

  const projections: MoEProjectionKey[] = options.routerCalibration
    ? ['gate', 'up', 'down', 'router']
    : ['gate', 'up', 'down'];
  const expectedTensorRevisions = new Map<string, string>();
  const expectedTargetSlices = new Map<string, Uint8Array | undefined>();
  for (const proj of projections) {
    const res = resolveMoEProjectionTensor(targetLayer, proj, options.targetExpertIndex);
    if (!res) continue;
    expectedTensorRevisions.set(res.tensor.name, getTensorRevision(res.tensor.name));
    const sliceKey = makeExpertSliceKey(res.tensor.name, options.targetExpertIndex);
    expectedTargetSlices.set(sliceKey, preTransplantState.expertSliceOverlays.get(sliceKey));
  }

  let result;
  try {
    result = await transplantCrossArchExpert({
      donorModel,
      donorLayerIndex: options.donorLayerIndex,
      donorSlotIndex: options.donorSlotIndex,
      targetLayer,
      targetExpertIndex: options.targetExpertIndex,
      targetModel,
      alignmentMethod: options.alignmentMethod,
      blendAlpha: options.blendAlpha,
      tiesTrimPercent: options.tiesTrimPercent,
      expertSliceOverlays: preTransplantState.expertSliceOverlays,
      layerBinaryOverrides: preTransplantState.layerBinaryOverrides,
      rawOverlays: preTransplantState.rawOverlays,
      byotTelemetry: preTransplantState.byotTelemetry,
      routerCalibration: options.routerCalibration,
      targetSourceSHA256,
    });
  } catch (err) {
    showToast('error', err instanceof Error ? err.message : String(err));
    return null;
  }

  return commitCrossArchTransplantResult({
    donorModel,
    targetLayer,
    options,
    result,
    expertSliceOverlays: preTransplantState.expertSliceOverlays,
    layerBinaryOverrides: preTransplantState.layerBinaryOverrides,
    rawOverlays: preTransplantState.rawOverlays,
    modifiedExperts: preTransplantState.modifiedExperts,
    expertBinaryDiffs: preTransplantState.expertBinaryDiffs,
    moeTransfers: preTransplantState.moeTransfers,
    seq: getSeq(),
    getLatestState,
    expectedActivationSeq,
    expectedTargetSlices,
    expectedTensorRevisions,
    getTensorRevision,
    bumpTensorRevision,
    setExpertSliceOverlays,
    setModifiedExperts,
    setExpertBinaryDiffs,
    setMoeTransfers,
    setLastMoeWmapValidation,
    setHydrationRevision,
    pushJournal,
    showToast,
  });
}

export async function executeBatchCrossArchTransplant(input: {
  options?: ExecuteMoeStrategyOptions;
  targetModel: UnifiedModel;
  moeArchitecture: MoEArchitectureInfo;
  plan: CompiledExpertStrategyPlan;
  loadDonorModel: (donorDemoId: StrategyDonorId) => Promise<UnifiedModel>;
  getLatestState: () => CrossArchLiveOverlaySnapshot;
  getTensorRevision: (tensorName: string) => string;
  bumpTensorRevision: (tensorName: string) => void;
  getSeq: () => number;
  setExpertSliceOverlays: (next: Map<string, Uint8Array>) => void;
  setModifiedExperts: (next: Map<string, MoEExpertStatus>) => void;
  setExpertBinaryDiffs: (next: Map<string, MoEExpertBinaryDiff>) => void;
  setMoeTransfers: (next: MoETransferProvenance[]) => void;
  setLastMoeWmapValidation: (next: null) => void;
  setHydrationRevision: (updater: (r: number) => number) => void;
  pushJournal: (entry: Omit<JournalEntry, 'id' | 'seq' | 'timestamp'>) => void;
  showToast: (kind: 'info' | 'success' | 'warn' | 'error', text: string) => void;
}): Promise<{ executedCount: number; totalBytes: number; layersTouched: number[] } | null> {
  const {
    targetModel,
    moeArchitecture,
    plan,
    loadDonorModel,
    getLatestState,
    getTensorRevision,
    bumpTensorRevision,
    getSeq,
    setExpertSliceOverlays,
    setModifiedExperts,
    setExpertBinaryDiffs,
    setMoeTransfers,
    setLastMoeWmapValidation,
    setHydrationRevision,
    pushJournal,
    showToast,
  } = input;

  if (targetModel.isReadOnly) return null;
  if (plan.operations.length === 0) {
    showToast('warn', 'Strategy plan has 0 executable expert operations.');
    return null;
  }

  const initialState = getLatestState();
  const expectedActivationSeq = initialState.activationSeq;

  const { transplantCrossArchExpert, resolveMoEProjectionTensor, computeExpertBinaryDiff } =
    await loadMoeEngine();

  const startState = getLatestState();
  if (
    expectedActivationSeq !== undefined &&
    startState.activationSeq !== undefined &&
    startState.activationSeq !== expectedActivationSeq
  ) {
    showToast('warn', `Aborted strategy "${plan.strategyName}": active model changed while loading.`);
    return null;
  }

  const projections: MoEProjectionKey[] = ['gate', 'up', 'down'];
  const expectedTensorRevisions = new Map<string, string>();
  const expectedTargetSlices = new Map<string, Uint8Array | undefined>();
  for (const op of plan.operations) {
    const targetLayer = moeArchitecture.layers.find((l) => l.layerIndex === op.targetLayerIndex);
    if (!targetLayer) continue;
    for (const proj of projections) {
      const res = resolveMoEProjectionTensor(targetLayer, proj, op.targetExpertIndex);
      if (!res) continue;
      if (!expectedTensorRevisions.has(res.tensor.name)) {
        expectedTensorRevisions.set(res.tensor.name, getTensorRevision(res.tensor.name));
      }
      const sliceKey = makeExpertSliceKey(res.tensor.name, op.targetExpertIndex);
      if (!expectedTargetSlices.has(sliceKey)) {
        expectedTargetSlices.set(sliceKey, startState.expertSliceOverlays.get(sliceKey));
      }
    }
  }

  const beforeSlices = new Map<string, Uint8Array | undefined>();
  const afterSlices = new Map<string, Uint8Array | undefined>();
  const beforeMod = new Map<string, MoEExpertStatus | undefined>();
  const afterMod = new Map<string, MoEExpertStatus | undefined>();

  const workingSlices = new Map(startState.expertSliceOverlays);
  const nextDiffs = new Map<string, MoEExpertBinaryDiff>();
  const newTransfers: MoETransferProvenance[] = [];
  const touchedTensorNames = new Set<string>();

  let totalBytes = 0;
  let totalAffected = 0;
  let maxDelta = 0;
  let primaryTensorName = `blk.${plan.operations[0].targetLayerIndex}.ffn_gate_exps.weight`;
  const touchedLayerSet = new Set<number>();

  let completed = 0;
  for (const op of plan.operations) {
    if (input.options?.signal?.aborted) return null;
    const targetLayer = moeArchitecture.layers.find((l) => l.layerIndex === op.targetLayerIndex);
    if (!targetLayer) continue;

    const donorModel = await loadDonorModel(op.donorDemoId);
    const latestMid = getLatestState();
    if (
      hasStaleTargetConflict({
        latest: latestMid,
        expectedActivationSeq,
        expectedTargetSlices,
        expectedTensorRevisions,
        getTensorRevision,
      })
    ) {
      showToast(
        'warn',
        `Aborted strategy "${plan.strategyName}": a newer edit landed on a target tensor while awaiting.`,
      );
      return null;
    }

    let result;
    try {
      result = await transplantCrossArchExpert({
        donorModel,
        donorLayerIndex: op.donorLayerIndex,
        donorSlotIndex: op.donorSlotIndex,
        targetLayer,
        targetExpertIndex: op.targetExpertIndex,
        targetModel,
        alignmentMethod: op.alignmentMethod,
        blendAlpha: op.effectiveAlpha,
        projectionAlphas: {
          gate: op.gateRatio,
          up: op.upRatio,
          down: op.downRatio,
        },
        rmsEnergyMatch: op.rmsEnergyMatch,
        tiesTrimPercent: op.tiesTrimPercent,
        expertSliceOverlays: workingSlices,
        layerBinaryOverrides: latestMid.layerBinaryOverrides,
        rawOverlays: latestMid.rawOverlays,
        byotTelemetry: latestMid.byotTelemetry,
      });
    } catch (err) {
      showToast(
        'error',
        `Strategy "${plan.strategyName}" failed on L${op.targetLayerIndex}·E${op.targetExpertIndex}: ${err instanceof Error ? err.message : String(err)}`,
      );
      return null;
    }

    const isValidated = result.alignmentReceipt.basisCorrespondence !== 'unverified_degenerate_calibration';
    if (!isValidated) {
      const reason =
        result.alignmentReceipt.verificationRefusalReason ??
        'Degenerate or zero-rank paired calibration activations cannot verify basis correspondence.';
      showToast(
        'error',
        `Refused unverified batch strategy "${plan.strategyName}" on L${op.targetLayerIndex}·E${op.targetExpertIndex}: ${reason} Editable overlays were not modified.`,
      );
      return null;
    }

    const opProjections: MoEProjectionKey[] = result.nextProjectionBytes.router
      ? ['gate', 'up', 'down', 'router']
      : projections;
    for (const proj of opProjections) {
      const bytes = result.nextProjectionBytes[proj];
      const res = resolveMoEProjectionTensor(targetLayer, proj, op.targetExpertIndex);
      if (!bytes || !res) continue;
      if (proj !== 'router') {
        primaryTensorName = res.tensor.name;
      }
      touchedTensorNames.add(res.tensor.name);
      const sliceKey = makeExpertSliceKey(res.tensor.name, op.targetExpertIndex);
      if (!beforeSlices.has(sliceKey)) {
        beforeSlices.set(sliceKey, startState.expertSliceOverlays.get(sliceKey));
      }
      afterSlices.set(sliceKey, bytes);
      workingSlices.set(sliceKey, bytes);
    }

    const eid = makeExpertIdKey(op.targetLayerIndex, op.targetExpertIndex);
    if (!beforeMod.has(eid)) {
      beforeMod.set(eid, startState.modifiedExperts.get(eid));
    }
    afterMod.set(eid, 'cross_arch_mixed');

    const diff = await computeExpertBinaryDiff(
      targetLayer,
      op.targetExpertIndex,
      'cross_arch_mixed',
      workingSlices,
      latestMid.layerBinaryOverrides,
      latestMid.rawOverlays,
    );
    nextDiffs.set(eid, diff);

    newTransfers.push({
      id: `tr_strat_${Date.now()}_${getSeq()}_${op.targetLayerIndex}_${op.targetExpertIndex}`,
      kind: 'cross_arch_mix',
      sourceModelFileName: donorModel.fileName,
      sourceArch: donorModel.arch,
      sourceLayerIndex: op.donorLayerIndex,
      sourceSlotIndex: op.donorSlotIndex,
      targetLayerIndex: op.targetLayerIndex,
      targetExpertIndex: op.targetExpertIndex,
      alignmentMethod: op.alignmentMethod,
      blendAlpha: op.effectiveAlpha,
      projections,
      byteLength: result.totalBytes,
      sha256: result.combinedSha256,
      validated: isValidated,
      recordedAt: Date.now(),
      alignmentReceipt: result.alignmentReceipt,
    });

    totalBytes += result.totalBytes;
    totalAffected += result.affectedCount;
    input.options?.onProgress?.({
      completed: ++completed,
      total: plan.operations.length,
      targetLayerIndex: op.targetLayerIndex,
      targetExpertIndex: op.targetExpertIndex,
    });
    if (result.maxAbsDelta > maxDelta) maxDelta = result.maxAbsDelta;
    touchedLayerSet.add(op.targetLayerIndex);
  }

  // Final conflict check after all awaits before mutating store state.
  if (input.options?.signal?.aborted) return null;
  const latestAtCommit = getLatestState();
  if (
    hasStaleTargetConflict({
      latest: latestAtCommit,
      expectedActivationSeq,
      expectedTargetSlices,
      expectedTensorRevisions,
      getTensorRevision,
    })
  ) {
    showToast(
      'warn',
      `Aborted stale batch strategy "${plan.strategyName}": a newer edit landed on a target tensor while awaiting.`,
    );
    return null;
  }

  // Rebase batch mutations onto latest overlays so edits to unrelated experts are preserved.
  const committedSlices = new Map(latestAtCommit.expertSliceOverlays);
  for (const [sliceKey, bytes] of afterSlices.entries()) {
    if (bytes) committedSlices.set(sliceKey, bytes);
  }
  const committedMod = new Map(latestAtCommit.modifiedExperts);
  for (const [eid, status] of afterMod.entries()) {
    if (status) committedMod.set(eid, status);
  }
  const committedDiffs = new Map(latestAtCommit.expertBinaryDiffs);
  const beforeDiffs = new Map<string, unknown>();
  const afterDiffs = new Map<string, unknown>();
  for (const [eid, diff] of nextDiffs.entries()) {
    beforeDiffs.set(eid, latestAtCommit.expertBinaryDiffs.get(eid));
    afterDiffs.set(eid, diff);
    committedDiffs.set(eid, diff);
  }
  const beforeTransfers = [...latestAtCommit.moeTransfers];
  const afterTransfers = [...newTransfers, ...latestAtCommit.moeTransfers];

  for (const tensorName of touchedTensorNames) {
    bumpTensorRevision(tensorName);
  }
  setExpertSliceOverlays(committedSlices);
  setModifiedExperts(committedMod);
  setExpertBinaryDiffs(committedDiffs);
  setMoeTransfers(afterTransfers);
  setLastMoeWmapValidation(null);
  setHydrationRevision((r) => r + 1);

  const layersTouched = Array.from(touchedLayerSet).sort((a, b) => a - b);
  pushJournal({
    tensorName: primaryTensorName,
    editMode: 'moe_paste',
    summary: `Strategy "${plan.strategyName}": merged ${newTransfers.length} expert(s) across ${layersTouched.length} layer(s) [G:${Math.round(plan.avgGateRatio * 100)}% U:${Math.round(plan.avgUpRatio * 100)}% D:${Math.round(plan.avgDownRatio * 100)}%]`,
    affectedCount: Math.max(1, totalAffected),
    maxAbsDelta: maxDelta,
    hasNonFinite: false,
    beforeExpertSlices: beforeSlices,
    afterExpertSlices: afterSlices,
    beforeModifiedExperts: beforeMod,
    afterModifiedExperts: afterMod,
    beforeExpertBinaryDiffs: beforeDiffs,
    afterExpertBinaryDiffs: afterDiffs,
    beforeMoeTransfers: beforeTransfers,
    afterMoeTransfers: afterTransfers,
  });

  showToast(
    'success',
    `Executed strategy "${plan.strategyName}": merged ${newTransfers.length} expert(s) across ${layersTouched.length} layer(s)`,
  );

  return {
    executedCount: newTransfers.length,
    totalBytes,
    layersTouched,
  };
}

export function useWeightLabStore() {
  const [model, setModel] = useState<UnifiedModel | null>(null);
  const [activeDemoId, setActiveDemoId] = useState<DemoModelId | 'custom'>(DEFAULT_STARTUP_DEMO_ID);
  const [hfEnabled, setHfEnabled] = useState<boolean>(false);
  const [loadingMessage, setLoadingMessage] = useState<string | null>('Loading VisionPatch-Tiny (SafeTensors)...');
  const [loadingPercent, setLoadingPercent] = useState<number | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [lastFailedLoad, setLastFailedLoad] = useState<
    { kind: 'demo'; id: DemoModelId } | { kind: 'hf'; repoId: string } | null
  >(null);
  const loadSeqRef = useRef(0);
  const loadAbortRef = useRef<AbortController | null>(null);
  const klEvalAbortRef = useRef<AbortController | null>(null);
  const deepHealthAbortRef = useRef<AbortController | null>(null);
  const exportVerifyAbortRef = useRef<AbortController | null>(null);

  const cancelMoeLayerKL = useCallback(() => {
    if (klEvalAbortRef.current) {
      klEvalAbortRef.current.abort();
      klEvalAbortRef.current = null;
    }
  }, []);

  const cancelMoeLayerDeepHealth = useCallback(() => {
    if (deepHealthAbortRef.current) {
      deepHealthAbortRef.current.abort();
      deepHealthAbortRef.current = null;
    }
  }, []);

  const cancelExportVerification = useCallback(() => {
    if (exportVerifyAbortRef.current) {
      exportVerifyAbortRef.current.abort();
      exportVerifyAbortRef.current = null;
    }
  }, []);

  const abortActiveCompute = useCallback(() => {
    cancelMoeLayerKL();
    cancelMoeLayerDeepHealth();
    cancelExportVerification();
  }, [cancelMoeLayerKL, cancelMoeLayerDeepHealth, cancelExportVerification]);

  useEffect(() => () => abortActiveCompute(), [abortActiveCompute]);
  const [toast, setToast] = useState<{ kind: 'info' | 'success' | 'warn' | 'error'; text: string } | null>(null);
  const [pendingDiscardAction, setPendingDiscardAction] = useState<PendingDiscardAction | null>(null);
  const hasUnsavedEditsRef = useRef(false);

  const deferIfDirty = useCallback((description: string, bypassConfirm: boolean, proceed: () => void): boolean => {
    if (!bypassConfirm && hasUnsavedEditsRef.current) {
      setPendingDiscardAction({ description, proceed });
      return true;
    }
    return false;
  }, []);

  const cancelPendingDiscard = useCallback(() => {
    setPendingDiscardAction(null);
  }, []);

  const confirmPendingDiscard = useCallback(() => {
    setPendingDiscardAction((current) => {
      if (current) {
        queueMicrotask(() => current.proceed());
      }
      return null;
    });
  }, []);

  const [workspaceTab, setWorkspaceTab] = useState<WorkspaceTab>('studio');
  const [studioLens, setStudioLens] = useState<StudioLens>('binary');
  const [colormap, setColormap] = useState<ColormapName>('cyan_amber');
  const [selectedTensorName, setSelectedTensorName] = useState<string>('');
  const selectedTensorNameRef = useRef<string>(selectedTensorName);
  selectedTensorNameRef.current = selectedTensorName;
  const [selectedCell, setSelectedCell] = useState<{ row: number; col: number }>({ row: 0, col: 0 });
  const [selectedRegion, setSelectedRegion] = useState<SliceRegion>({
    rowStart: 0,
    rowEnd: 0,
    colStart: 0,
    colEnd: 0,
    outerIndex: 0,
  });
  const [blastRadiusCoords, setBlastRadiusCoords] = useState<[number, number][]>([]);
  const [heightSource, setHeightSource] = useState<'weights' | 'gradients' | 'delta'>('weights');

  // Copy-on-Write overlays (original model stays strictly immutable)
  const [floatOverlays, setFloatOverlays] = useState<Map<string, Float32Array>>(new Map());
  const floatOverlaysRef = useRef<Map<string, Float32Array>>(floatOverlays);
  useEffect(() => {
    floatOverlaysRef.current = floatOverlays;
  }, [floatOverlays]);
  const [rawOverlays, setRawOverlays] = useState<Map<string, Uint8Array>>(new Map());
  const rawOverlaysRef = useRef<Map<string, Uint8Array>>(rawOverlays);
  useEffect(() => {
    rawOverlaysRef.current = rawOverlays;
  }, [rawOverlays]);
  const [promotedDtypes, setPromotedDtypes] = useState<Map<string, string>>(new Map());
  const [metadataState, setMetadataState] = useState<MetadataEntry[]>([]);

  // Sparse Per-Expert MoE binary overlays & persistent cross-model MoE clipboard
  const [expertSliceOverlays, setExpertSliceOverlays] = useState<Map<string, Uint8Array>>(new Map());
  const expertSliceOverlaysRef = useRef<Map<string, Uint8Array>>(expertSliceOverlays);
  useEffect(() => {
    expertSliceOverlaysRef.current = expertSliceOverlays;
  }, [expertSliceOverlays]);
  const [layerBinaryOverrides, setLayerBinaryOverrides] = useState<Map<string, CompositeByteSegment[]>>(new Map());
  const layerBinaryOverridesRef = useRef<Map<string, CompositeByteSegment[]>>(layerBinaryOverrides);
  useEffect(() => {
    layerBinaryOverridesRef.current = layerBinaryOverrides;
  }, [layerBinaryOverrides]);
  const [modifiedExperts, setModifiedExperts] = useState<Map<string, MoEExpertStatus>>(new Map());
  const modifiedExpertsRef = useRef<Map<string, MoEExpertStatus>>(modifiedExperts);
  useEffect(() => {
    modifiedExpertsRef.current = modifiedExperts;
  }, [modifiedExperts]);
  const [expertBinaryDiffs, setExpertBinaryDiffs] = useState<Map<string, MoEExpertBinaryDiff>>(new Map());
  const expertBinaryDiffsRef = useRef<Map<string, MoEExpertBinaryDiff>>(expertBinaryDiffs);
  useEffect(() => {
    expertBinaryDiffsRef.current = expertBinaryDiffs;
  }, [expertBinaryDiffs]);
  const [moeTransfers, setMoeTransfers] = useState<MoETransferProvenance[]>([]);
  const moeTransfersRef = useRef<MoETransferProvenance[]>(moeTransfers);
  useEffect(() => {
    moeTransfersRef.current = moeTransfers;
  }, [moeTransfers]);
  const [lastMoeWmapValidation, setLastMoeWmapValidation] = useState<MoEWmapValidationReport | null>(null);
  const [moeClipboard, setMoeClipboard] = useState<MoEClipboardPayload | null>(null);
  const [moexSessionVault, setMoexSessionVault] = useState<
    { id: string; fileName: string; bytes: Uint8Array; archive: ParsedMoEXArchive }[]
  >([]);
  // Phase-3 BYOT offline telemetry (HOPE F matrices + REAP scores imported from a
  // runtime-calibrated sidecar JSON). Per-model: cleared on model switch in activateModel.
  const [byotTelemetry, setByotTelemetry] = useState<ByotTelemetry | null>(null);
  const byotTelemetryRef = useRef<ByotTelemetry | null>(byotTelemetry);
  useEffect(() => {
    byotTelemetryRef.current = byotTelemetry;
  }, [byotTelemetry]);
  const [byotReport, setByotReport] = useState<string | null>(null);
  const donorModelCacheRef = useRef<Map<string, UnifiedModel>>(new Map());

  // Monotonic reversible journal (Undo/Redo)
  const [journal, setJournal] = useState<JournalEntry[]>([]);
  const [redoStack, setRedoStack] = useState<JournalEntry[]>([]);
  const seqRef = useRef(1);

  // Secondary attached contexts
  const [gradModel, setGradModel] = useState<UnifiedModel | null>(null);
  const [gradOverlays, setGradOverlays] = useState<Map<string, Float32Array>>(new Map());
  const gradOverlaysRef = useRef<Map<string, Float32Array>>(new Map());
  const [compareModel, setCompareModel] = useState<UnifiedModel | null>(null);

  // Cached base float decodes & bounded LRU raw-byte cache for multi-GB disk-backed models
  const baseFloatCacheRef = useRef<ByteBudgetedFloatLru>(new ByteBudgetedFloatLru(MAX_FLOAT_LRU_BYTES));
  const rawLruCacheRef = useRef<Map<string, Uint8Array>>(new Map());
  const rawLruBytesRef = useRef<number>(0);
  const gradFloatCacheRef = useRef<Map<string, Float32Array>>(new Map());
  const compareFloatCacheRef = useRef<ByteBudgetedFloatLru>(new ByteBudgetedFloatLru(MAX_FLOAT_LRU_BYTES));
  const [hydrationRevision, setHydrationRevision] = useState(0);
  const [hydratingTensorName, setHydratingTensorName] = useState<string | null>(null);
  const [windowedTensors, setWindowedTensors] = useState<Set<string>>(new Set());

  const showToast = useCallback((kind: 'info' | 'success' | 'warn' | 'error', text: string) => {
    setToast({ kind, text });
  }, []);

  // Derived patch ledger (patchAlgebra): records gated edits/pastes/splices so an overlapping
  // write of *different* bytes to the same tensor range aborts before state changes.
  // Phase 5 (WP 5.2): rebuilt deterministically from the journal via rebuildPatchLedger() on
  // undo, redo, revertTensor, and activateModel so undone/reverted edits never cause stale aborts.
  const activationSeqRef = useRef(0);
  const tensorRevisionsRef = useRef(createTensorRevisionTracker());
  const patchLedgerRef = useRef<PatchRecord[]>([]);
  const registerPatches = useCallback(
    (records: PatchRecord[], paOverride?: PatchAlgebraLike): boolean =>
      registerPatchRecords({
        records,
        ledgerRef: patchLedgerRef,
        patchAlgebra: paOverride ?? getLoadedPatchAlgebra(),
        onToast: showToast,
      }),
    [showToast],
  );

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 4200);
    return () => window.clearTimeout(t);
  }, [toast]);

  const putRawLru = useCallback((name: string, bytes: Uint8Array, protectedName?: string) => {
    const cache = rawLruCacheRef.current;
    const existing = cache.get(name);
    if (existing) {
      rawLruBytesRef.current -= existing.byteLength;
      cache.delete(name);
    }
    cache.set(name, bytes);
    rawLruBytesRef.current += bytes.byteLength;

    while (rawLruBytesRef.current > MAX_RAW_LRU_BYTES && cache.size > 1) {
      const oldestKey = cache.keys().next().value as string | undefined;
      if (!oldestKey) break;
      if (oldestKey === protectedName && cache.size > 1) {
        // Move protected key to MRU end
        const val = cache.get(oldestKey)!;
        cache.delete(oldestKey);
        cache.set(oldestKey, val);
        continue;
      }
      const evicted = cache.get(oldestKey);
      if (evicted) rawLruBytesRef.current -= evicted.byteLength;
      cache.delete(oldestKey);
      baseFloatCacheRef.current.delete(oldestKey);
    }
  }, []);

  const pickPreferredTensor = useCallback((loaded: UnifiedModel) => {
    return (
      loaded.tensors.find((t) => t.name === 'blk.0.attn_q.weight') ||
      loaded.tensors.find((t) => t.role === 'ffn_router' && t.logicalShape.length === 2 && t.elementCount >= 64) ||
      loaded.tensors.find((t) => t.role === 'attn_q' && t.logicalShape.length === 2 && t.elementCount >= 64) ||
      loaded.tensors.find((t) => t.logicalShape.length === 2 && t.elementCount >= 64 && t.byteLength <= 16 * 1024 * 1024) ||
      loaded.tensors.find((t) => t.logicalShape.length >= 2 && t.elementCount >= 64) ||
      loaded.tensors[0]
    );
  }, []);

  const prehydratePreferredTensor = useCallback(
    async (loaded: UnifiedModel): Promise<{ name: string; bytes: Uint8Array; isWindowed: boolean } | undefined> => {
      if (!loaded.isDiskBacked) return undefined;
      const preferred = pickPreferredTensor(loaded);
      if (!preferred || !preferred.source || preferred.rawBytes) return undefined;
      const spec = getDtypeSpecForName(preferred.dtype);
      const blockBytes = Math.max(1, spec.bytesPerBlock);
      const isLiveHf = loaded.formatVersion === 'SafeTensors · Live HF';
      const maxWindow = isLiveHf ? Math.min(WINDOWED_HYDRATE_BYTES, 256 * 1024) : WINDOWED_HYDRATE_BYTES;
      const isWindowed = isLiveHf
        ? preferred.byteLength > maxWindow || preferred.elementCount > MAX_HYDRATED_TENSOR_ELEMENTS
        : preferred.byteLength > MAX_HYDRATED_TENSOR_BYTES || preferred.elementCount > MAX_HYDRATED_TENSOR_ELEMENTS;
      const readLen = isWindowed
        ? Math.max(blockBytes, Math.floor(maxWindow / blockBytes) * blockBytes)
        : preferred.byteLength;
      const bytes = await preferred.source.readSlice(
        preferred.byteOffset,
        preferred.byteOffset + Math.min(preferred.byteLength, readLen),
      );
      return { name: preferred.name, bytes, isWindowed };
    },
    [pickPreferredTensor],
  );

  const activateModel = useCallback(
    (
      loaded: UnifiedModel,
      demoTag: DemoModelId | 'custom',
      preloadedRaw?: { name: string; bytes: Uint8Array; isWindowed: boolean },
      options?: { preserveMoexVault?: boolean },
    ) => {
      baseFloatCacheRef.current.clear();
      rawLruCacheRef.current.clear();
      rawLruBytesRef.current = 0;
      gradFloatCacheRef.current.clear();
      abortActiveCompute();

      const initialWindowed = new Set<string>();
      if (preloadedRaw) {
        rawLruCacheRef.current.set(preloadedRaw.name, preloadedRaw.bytes);
        rawLruBytesRef.current = preloadedRaw.bytes.byteLength;
        if (preloadedRaw.isWindowed) initialWindowed.add(preloadedRaw.name);
      }

      setWindowedTensors(initialWindowed);
      const actSeq = ++activationSeqRef.current;
      const capturedLoadSeq = loadSeqRef.current;
      setHydratingTensorName(null);
      setModel(loaded);
      setStudioLens(loaded.format === 'wmap' ? '3d-model' : 'binary');
      setActiveDemoId(demoTag);
      setMoeArchitecture(null);
      setMoeHealthReport(null);
      setMoeHydrationRequested(false);
      setFloatOverlays(new Map());
      floatOverlaysRef.current = new Map();
      setRawOverlays(new Map());
      rawOverlaysRef.current = new Map();
      tensorRevisionsRef.current.bumpAll();
      setPromotedDtypes(new Map());
      setExpertSliceOverlays(new Map());
      setLayerBinaryOverrides(new Map());
      setModifiedExperts(new Map());
      setExpertBinaryDiffs(new Map());
      setMoeTransfers([]);
      setLastMoeWmapValidation(null);
      // UB-009 & UB-031: clear stale attached gradients and prior-model MOEX session vault on model switch
      setGradModel(null);
      setGradOverlays(new Map());
      gradOverlaysRef.current = new Map();
      if (!options?.preserveMoexVault) {
        setMoexSessionVault([]);
      }
      // BYOT telemetry is calibrated against the previous checkpoint — never carry
      // its HOPE F / REAP layers across a model switch.
      setByotTelemetry(null);
      setByotReport(null);
      setMetadataState(loaded.metadata.map((m) => ({ ...m })));
      setJournal([]);
      setRedoStack([]);
      patchLedgerRef.current = [];
      seqRef.current = 1;
      setBlastRadiusCoords([]);
      setErrorMessage(null);
      setHeightSource('weights');
      setHydrationRevision((r) => r + 1);

      // Phase 1 structural consistency: defer verification asynchronously so
      // structureVerifier (and its moeEngine dependency) stay out of the entry bundle,
      // guarded by loadSeqRef & activationSeqRef so stale loads never toast outdated warnings.
      void loadStructureVerifier()
        .then(({ verifyModelStructure, summarizeStructureFailures }) => {
          if (loadSeqRef.current !== capturedLoadSeq || activationSeqRef.current !== actSeq) return;
          try {
            const structure = verifyModelStructure(loaded);
            if (!structure.ok) {
              const failures = summarizeStructureFailures(structure);
              showToast(
                'warn',
                `Model structure issue: ${failures[0] ?? 'verification failed'}${failures.length > 1 ? ` (+${failures.length - 1} more)` : ''}`,
              );
            }
          } catch {
            // verifyModelStructure never throws by design; ignore defensively.
          }
        })
        .catch(() => {
          // Ignore transient dynamic chunk load failures for advisory verification.
        });

      const preferred = pickPreferredTensor(loaded);
      if (preferred) {
        setSelectedTensorName(preferred.name);
        const { rows, cols } = getMatrixDims(preferred.logicalShape);
        setSelectedCell({ row: 0, col: 0 });
        setSelectedRegion({ rowStart: 0, rowEnd: rows - 1, colStart: 0, colEnd: cols - 1, outerIndex: 0 });
      } else {
        setSelectedTensorName('');
      }
    },
    [pickPreferredTensor, showToast],
  );

  // Non-blocking health probe to detect whether server-side Hugging Face streaming is explicitly enabled.
  // Defaults safely to false if the request fails or the app runs in static mode.
  useEffect(() => {
    const c = new AbortController();
    fetch('/api/health', { cache: 'no-store', signal: c.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((d: { hfEnabled?: unknown } | null) => {
        if (!c.signal.aborted && d?.hfEnabled === true) setHfEnabled(true);
      })
      .catch(() => {});
    return () => c.abort();
  }, []);

  // Boot directly into compact offline SafeTensors fixture so float inspection & verified export work immediately
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const m = await loadDemoModel(DEFAULT_STARTUP_DEMO_ID);
        const preloaded = await prehydratePreferredTensor(m);
        if (!alive) return;
        activateModel(m, DEFAULT_STARTUP_DEMO_ID, preloaded);
        setLoadingMessage(null);
      } catch (err) {
        if (!alive) return;
        setErrorMessage(err instanceof Error ? err.message : String(err));
        setLoadingMessage(null);
      }
    })();
    return () => {
      alive = false;
    };
  }, [activateModel, prehydratePreferredTensor]);

  const cancelActiveLoad = useCallback(() => {
    loadSeqRef.current += 1;
    if (loadAbortRef.current) {
      loadAbortRef.current.abort();
      loadAbortRef.current = null;
    }
    setLoadingMessage(null);
    setLoadingPercent(null);
    showToast('info', 'Cancelled model stream — returned to active workspace.');
  }, [showToast]);

  const switchDemo = useCallback(
    async (id: DemoModelId, forceRetry = false, bypassConfirm = false): Promise<boolean> => {
      const fixtureInfo = DEMO_FIXTURES.find((f) => f.id === id);
      if (deferIfDirty(`switch checkpoint to ${fixtureInfo?.label ?? id}`, bypassConfirm, () => void switchDemo(id, forceRetry, true))) {
        return false;
      }
      const seq = ++loadSeqRef.current;
      if (loadAbortRef.current) loadAbortRef.current.abort();
      const controller = new AbortController();
      loadAbortRef.current = controller;

      setErrorMessage(null);
      setLastFailedLoad(null);
      setLoadingPercent(null);
      setLoadingMessage(
        fixtureInfo?.hfRepoId
          ? `Streaming real SafeTensors from Hugging Face (${fixtureInfo.hfRepoId})...`
          : fixtureInfo
            ? `Loading ${fixtureInfo.label}...`
            : `Loading ${id}...`,
      );
      try {
        const loaded = await loadDemoModel(id, {
          signal: controller.signal,
          forceRetry,
          onProgress: (msg, pct) => {
            if (seq !== loadSeqRef.current) return;
            setLoadingMessage(msg);
            if (pct !== undefined) setLoadingPercent(pct);
          },
        });
        if (seq !== loadSeqRef.current) return false;
        const preloaded = await prehydratePreferredTensor(loaded);
        if (seq !== loadSeqRef.current) return false;
        activateModel(loaded, id, preloaded);
        if (loaded.format === 'wmap') {
          setStudioLens('3d-model');
        }
        showToast(
          'success',
          fixtureInfo?.hfRepoId
            ? `Live HF connected: ${fixtureInfo.hfRepoId} (${loaded.tensors.length} tensors)`
            : `Loaded ${loaded.fileName} (${loaded.tensors.length} tensors)`,
        );
        return true;
      } catch (err) {
        if (seq !== loadSeqRef.current) return false;
        if (err instanceof DOMException && err.name === 'AbortError') return false;
        setErrorMessage(err instanceof Error ? err.message : String(err));
        setLastFailedLoad({ kind: 'demo', id });
        return false;
      } finally {
        if (seq === loadSeqRef.current) {
          loadAbortRef.current = null;
          setLoadingMessage(null);
          setLoadingPercent(null);
        }
      }
    },
    [activateModel, prehydratePreferredTensor, showToast],
  );

  const loadHuggingFaceRepo = useCallback(
    async (repoId: string, forceRetry = false, bypassConfirm = false): Promise<boolean> => {
      const trimmed = repoId.trim();
      if (!trimmed) return false;
      if (deferIfDirty(`stream ${trimmed} from Hugging Face`, bypassConfirm, () => void loadHuggingFaceRepo(trimmed, forceRetry, true))) {
        return false;
      }
      const seq = ++loadSeqRef.current;
      if (loadAbortRef.current) loadAbortRef.current.abort();
      const controller = new AbortController();
      loadAbortRef.current = controller;

      setErrorMessage(null);
      setLastFailedLoad(null);
      setLoadingPercent(null);
      setLoadingMessage(`Streaming real SafeTensors from Hugging Face (${trimmed})...`);
      try {
        const { loadHuggingFaceLiveModel } = await loadHfLiveLoader();
        const loaded = await loadHuggingFaceLiveModel(trimmed, {
          signal: controller.signal,
          forceRetry,
          onProgress: (msg, pct) => {
            if (seq !== loadSeqRef.current) return;
            setLoadingMessage(msg);
            if (pct !== undefined) setLoadingPercent(pct);
          },
        });
        if (seq !== loadSeqRef.current) return false;
        const preloaded = await prehydratePreferredTensor(loaded);
        if (seq !== loadSeqRef.current) return false;
        const matchedPreset = DEMO_FIXTURES.find(
          (f) => f.hfRepoId?.toLowerCase() === trimmed.toLowerCase(),
        );
        activateModel(loaded, matchedPreset ? matchedPreset.id : 'custom', preloaded);
        showToast('success', `Live HF connected: ${trimmed} (${loaded.tensors.length} tensors)`);
        return true;
      } catch (err) {
        if (seq !== loadSeqRef.current) return false;
        if (err instanceof DOMException && err.name === 'AbortError') return false;
        setErrorMessage(err instanceof Error ? err.message : String(err));
        setLastFailedLoad({ kind: 'hf', repoId: trimmed });
        return false;
      } finally {
        if (seq === loadSeqRef.current) {
          loadAbortRef.current = null;
          setLoadingMessage(null);
          setLoadingPercent(null);
        }
      }
    },
    [activateModel, prehydratePreferredTensor, showToast],
  );

  const retryLastFailedLoad = useCallback(() => {
    if (!lastFailedLoad) return;
    if (lastFailedLoad.kind === 'demo') {
      void switchDemo(lastFailedLoad.id, true);
    } else {
      void loadHuggingFaceRepo(lastFailedLoad.repoId, true);
    }
  }, [lastFailedLoad, switchDemo, loadHuggingFaceRepo]);

  // Lazy on-demand disk hydration for the currently selected tensor on big models
  useEffect(() => {
    if (!model || !model.isDiskBacked || !selectedTensorName) return;
    const rec = model.tensors.find((t) => t.name === selectedTensorName);
    if (!rec || !rec.source || rec.rawBytes || rawLruCacheRef.current.has(rec.name) || rawOverlays.has(rec.name)) {
      return;
    }

    let cancelled = false;
    setHydratingTensorName(rec.name);

    const spec = getDtypeSpecForName(rec.dtype);
    const blockBytes = Math.max(1, spec.bytesPerBlock);
    const isLiveHf = model.formatVersion === 'SafeTensors · Live HF';
    const maxWindow = isLiveHf ? Math.min(WINDOWED_HYDRATE_BYTES, 512 * 1024) : WINDOWED_HYDRATE_BYTES;
    const isWindowed = isLiveHf
      ? rec.byteLength > maxWindow || rec.elementCount > MAX_HYDRATED_TENSOR_ELEMENTS
      : rec.byteLength > MAX_HYDRATED_TENSOR_BYTES || rec.elementCount > MAX_HYDRATED_TENSOR_ELEMENTS;
    const readLen = isWindowed
      ? Math.max(blockBytes, Math.floor(maxWindow / blockBytes) * blockBytes)
      : rec.byteLength;

    rec.source
      .readSlice(rec.byteOffset, rec.byteOffset + Math.min(rec.byteLength, readLen))
      .then((slice) => {
        if (cancelled) return;
        putRawLru(rec.name, slice, selectedTensorName);
        baseFloatCacheRef.current.delete(rec.name);
        if (isWindowed) {
          setWindowedTensors((prev) => {
            if (prev.has(rec.name)) return prev;
            const next = new Set(prev);
            next.add(rec.name);
            return next;
          });
        }
        setHydratingTensorName((cur) => (cur === rec.name ? null : cur));
        setHydrationRevision((r) => r + 1);
      })
      .catch((err) => {
        if (cancelled) return;
        setHydratingTensorName(null);
        showToast('error', `Failed to read tensor slice "${rec.name}": ${err instanceof Error ? err.message : String(err)}`);
      });

    return () => {
      cancelled = true;
    };
  }, [model, selectedTensorName, rawOverlays, putRawLru, showToast]);

  // Lightweight background 3D preview prefetcher (reads <= 1 KB/tensor so 200+ tensors show real entropy in 3D!)
  useEffect(() => {
    if (!model || !model.isDiskBacked) return;
    // Never fan-out hundreds of HTTP Range calls on Live HF models; key previews are fetched server-side
    if (model.formatVersion === 'SafeTensors · Live HF') return;
    // Skip immediately when previews were already populated synchronously at load time (e.g. Inkling-2-Mini)
    if (model.tensors.every((t) => Boolean(t.previewBytes || t.rawBytes || !t.source))) return;
    let cancelled = false;

    const run = async () => {
      const BATCH = 28;
      let updated = false;
      for (let i = 0; i < model.tensors.length; i += BATCH) {
        if (cancelled) return;
        const sliceBatch = model.tensors.slice(i, i + BATCH);
        await Promise.all(
          sliceBatch.map(async (t) => {
            if (t.previewBytes || t.rawBytes || !t.source) return;
            const spec = getDtypeSpecForName(t.dtype);
            const blockBytes = Math.max(1, spec.bytesPerBlock);
            const targetLen = Math.min(t.byteLength, Math.max(blockBytes * 4, Math.floor(1024 / blockBytes) * blockBytes));
            if (targetLen <= 0) return;
            try {
              const head = await t.source.readSlice(t.byteOffset, t.byteOffset + targetLen);
              t.previewBytes = head;
              // Unknown U8 is encoded storage, not evidence of a specific FP4 operator.
              const sampleElems=Math.min(t.elementCount,Math.max(64,spec.blockElements*2));
              const sampleFloats=t.dtype==='U8'||t.isRawOnly?new Float32Array(0):decodeTensorBytesToFloat32(head,t.dtype,sampleElems,512);
              let sumSq = 0;
              let cnt = 0;
              for (let k = 0; k < sampleFloats.length; k++) {
                const v = sampleFloats[k];
                if (Number.isFinite(v)) {
                  sumSq += v * v;
                  cnt++;
                }
              }
              if (cnt > 0) {
                t.previewRms = Math.sqrt(sumSq / cnt);
              }
              updated = true;
            } catch {
              // Ignore individual preview read error
            }
          }),
        );
      }
      if (!cancelled && updated) {
        setHydrationRevision((r) => r + 1);
      }
    };

    run();
    return () => {
      cancelled = true;
    };
  }, [model]);

  const finishLocalLoad = useCallback(
    (parsed: UnifiedModel, okText: string) => {
      activateModel(parsed, 'custom');
      setLoadingMessage(null);
      showToast(
        parsed.warnings.length > 0 ? 'warn' : 'success',
        parsed.warnings.length > 0
          ? `Loaded ${parsed.fileName} with warnings (${parsed.tensors.length} tensors): ${parsed.warnings[0]}`
          : okText,
      );
    },
    [activateModel, showToast],
  );

  const failLocalLoad = useCallback((prefix: string, err: unknown) => {
    setErrorMessage(`${prefix}: ${err instanceof Error ? err.message : String(err)}`);
    setLastFailedLoad(null);
    setLoadingMessage(null);
    setToast(null);
  }, []);

  const loadLocalFiles = useCallback(
    async (fileList: File[] | FileList, bypassConfirm = false, onProceed?: () => void): Promise<boolean> => {
      const files = Array.from(fileList);
      if (files.length === 0) return false;
      const label = files.length === 1 ? files[0].name : `${files.length} local files`;
      if (deferIfDirty(`open ${label}`, bypassConfirm, () => void loadLocalFiles(files, true, onProceed))) {
        return false;
      }
      onProceed?.();
      try {
        setErrorMessage(null);
        setLastFailedLoad(null);
        const stFiles = files.filter((f) => f.name.toLowerCase().endsWith('.safetensors'));
        const indexFile = files.find((f) => f.name.toLowerCase().endsWith('.index.json'));

        // Multi-shard SafeTensors selection (e.g. model-00001-of-00004.safetensors + index.json)
        if (stFiles.length > 1 || (stFiles.length === 1 && indexFile)) {
          setLoadingMessage(`Streaming headers across ${stFiles.length} SafeTensors shard(s)...`);
          const parsed = await parseShardedSafetensorsFiles(files);
          finishLocalLoad(parsed, `Streamed ${parsed.fileName} (${parsed.tensors.length} tensors · zero-RAM disk mode)`);
          return true;
        }

        // Standalone .index.json or generic .json selected without .safetensors shards
        const standaloneJson = indexFile ?? files.find((f) => f.name.toLowerCase().endsWith('.json'));
        if (stFiles.length === 0 && standaloneJson) {
          setLoadingMessage(`Inspecting ${standaloneJson.name}...`);
          throw new Error(describeStandaloneJsonError(standaloneJson.name, await standaloneJson.text()));
        }

        const file = files[0];
        setLoadingMessage(`Inspecting ${file.name}...`);
        const fmt = await detectModelFormatFromFile(file);
        if (fmt === 'unknown') throw new Error(formatUnsupportedModelError(file.name));

        let parsed: UnifiedModel;
        if (fmt === 'gguf' && file.size > STREAMING_THRESHOLD_BYTES) {
          setLoadingMessage(`Streaming GGUF header from ${file.name}...`);
          parsed = await parseGGUFStreaming(createFileByteSource(file), file.name);
        } else if (fmt === 'safetensors' && file.size > STREAMING_THRESHOLD_BYTES) {
          setLoadingMessage(`Streaming SafeTensors manifest from ${file.name}...`);
          parsed = await parseSafetensorsStreaming(createFileByteSource(file), file.name);
        } else if ((fmt === 'onnx' || fmt === 'npy') && file.size > 512 * 1024 * 1024) {
          throw new Error(
            `${file.name} is ${(file.size / (1024 ** 3)).toFixed(2)} GB. Browser streaming supports arbitrarily large GGUF and sharded SafeTensors models; convert giant ONNX/NPY files to GGUF or SafeTensors first.`,
          );
        } else {
          setLoadingMessage(`Parsing ${file.name}...`);
          const bytes = new Uint8Array(await file.arrayBuffer());
          if (fmt === 'gguf') parsed = parseGGUF(bytes, file.name);
          else if (fmt === 'moex') {
            const { parseMoex, moexArchiveToUnifiedModel } = await loadMoexCodec();
            const archive = await parseMoex(bytes, file.name);
            parsed = moexArchiveToUnifiedModel(archive);
            activateModel(parsed, 'custom', undefined, { preserveMoexVault: true });
            setMoexSessionVault((prev) => [
              { id: `moex_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`, fileName: file.name, bytes, archive },
              ...prev.slice(0, 11),
            ]);
            setLoadingMessage(null);
            showToast('success', `Parsed ${file.name} as ${parsed.formatVersion}`);
            return true;
          } else if (fmt === 'safetensors') parsed = parseSafetensors(bytes, file.name);
          else if (fmt === 'onnx') parsed = parseONNX(bytes, file.name);
          else if (fmt === 'npy') parsed = parseNpy(bytes, file.name);
          else parsed = await (await loadWmapCodec()).parseWmap(bytes, file.name);
        }

        finishLocalLoad(
          parsed,
          parsed.isDiskBacked
            ? `Streamed ${file.name} (${parsed.tensors.length} tensors · disk-backed zero-RAM mode)`
            : `Parsed ${file.name} as ${parsed.formatVersion}`,
        );
        return true;
      } catch (err) {
        failLocalLoad('Failed to open model', err);
        return false;
      }
    },
    [activateModel, finishLocalLoad, failLocalLoad, showToast, deferIfDirty],
  );

  const addMissingShards = useCallback(
    async (fileList: File[] | FileList) => {
      const files = Array.from(fileList);
      if (!model || files.length === 0) return;
      try {
        setErrorMessage(null);
        setLastFailedLoad(null);
        const newStFiles = files.filter((f) => f.name.toLowerCase().endsWith('.safetensors'));
        const newIndexFile = files.find((f) => f.name.toLowerCase().endsWith('.index.json'));
        if (newStFiles.length === 0) {
          throw new Error('Select one or more .safetensors shard files to add.');
        }

        const merged = new Map((model.sourceFiles ?? []).map((sf) => [sf.name, sf.source] as const));
        for (const f of newStFiles) merged.set(f.name, createFileByteSource(f));

        const indexText = newIndexFile ? await newIndexFile.text() : model.shardIndexJson;
        setLoadingMessage(`Streaming headers across ${merged.size} SafeTensors shard(s)...`);
        const parsed = await parseShardedSafetensorsStreaming(Array.from(merged.values()), indexText);
        finishLocalLoad(parsed, `All shards loaded for ${parsed.fileName} (${parsed.tensors.length} tensors · zero-RAM disk mode)`);
      } catch (err) {
        failLocalLoad('Failed to add shards', err);
      }
    },
    [model, finishLocalLoad, failLocalLoad],
  );

  const loadLocalFile = useCallback(
    async (file: File) => {
      return loadLocalFiles([file]);
    },
    [loadLocalFiles],
  );

  const loadWmapBytesStandalone = useCallback(
    async (bytes: Uint8Array, fileName: string, bypassConfirm = false): Promise<boolean> => {
      if (deferIfDirty(`load ${fileName} standalone in 3D`, bypassConfirm, () => void loadWmapBytesStandalone(bytes, fileName, true))) {
        return false;
      }
      const { parseWmap } = await loadWmapCodec();
      const parsed = await parseWmap(bytes, fileName);
      activateModel(parsed, 'custom');
      setWorkspaceTab('studio');
      setStudioLens('3d-model');
      showToast('success', `Loaded standalone .wmap 3D topography (${parsed.tensors.length} tensors, zero raw weights)`);
      return true;
    },
    [activateModel, showToast],
  );

  const modelTensorByName=useMemo(()=>new Map((model?.tensors??[]).map(t=>[t.name,t])),[model]);
  const compareTensorByName = useMemo(
    () => new Map((compareModel?.tensors ?? []).map((t) => [t.name, t])),
    [compareModel],
  );
  const modelATensorIO = useMemo(
    () =>
      model
        ? createTensorIO(model, {
            rawOverlays,
            floatOverlays,
            promotedDtypes,
            layerOverrides: layerBinaryOverrides,
          })
        : null,
    [model, rawOverlays, floatOverlays, promotedDtypes, layerBinaryOverrides],
  );
  const modelBTensorIO = useMemo(
    () => (compareModel ? createTensorIO(compareModel) : null),
    [compareModel],
  );
  const getBaseFloats = useCallback(
    (tensorName: string): Float32Array => {
      if (!model) return new Float32Array(0);
      const cached = baseFloatCacheRef.current.get(tensorName);
      if (cached) return cached;
      const rec = modelTensorByName.get(tensorName);
      if (!rec) return new Float32Array(0);
      if (rec.wmapTile) return rec.wmapTile.signedMean;
      const raw = rawLruCacheRef.current.get(tensorName) ?? rec.rawBytes;
      if (!raw || raw.byteLength === 0) return new Float32Array(0);
      const decoded = decodeTensorBytesToFloat32(raw, rec.dtype, rec.elementCount);
      baseFloatCacheRef.current.set(tensorName, decoded, selectedTensorNameRef.current);
      return decoded;
    },
    [model, modelTensorByName, hydrationRevision],
  );

  const getResolvedFloats = useCallback(
    (tensorName: string): Float32Array => {
      const over = floatOverlays.get(tensorName);
      if (over) return over;
      return getBaseFloats(tensorName);
    },
    [floatOverlays, getBaseFloats],
  );

  const getBaseRawBytes = useCallback(
    (tensorName: string): Uint8Array | undefined => {
      const lru = rawLruCacheRef.current.get(tensorName);
      if (lru) return lru;
      return modelTensorByName.get(tensorName)?.rawBytes;
    },
    [modelTensorByName, hydrationRevision],
  );

  const getResolvedRawBytes = useCallback(
    (tensorName: string): Uint8Array => {
      const over = rawOverlays.get(tensorName);
      if (over) return over;
      const lru = rawLruCacheRef.current.get(tensorName);
      if (lru) return lru;
      const rec = modelTensorByName.get(tensorName);
      return rec?.rawBytes ?? new Uint8Array(0);
    },
    [modelTensorByName, rawOverlays, hydrationRevision],
  );

  // Ref-backed getters for edit paths so rapid synchronous or post-await edits
  // always observe the latest committed float/raw overlays without stale closures.
  const getLatestFloats = useCallback(
    (tensorName: string): Float32Array =>
      floatOverlaysRef.current.get(tensorName) ?? getResolvedFloats(tensorName),
    [getResolvedFloats],
  );

  const getLatestRawBytes = useCallback(
    (tensorName: string): Uint8Array =>
      rawOverlaysRef.current.get(tensorName) ?? getResolvedRawBytes(tensorName),
    [getResolvedRawBytes],
  );

  const getResolvedDtype = useCallback(
    (tensorName: string): string => {
      const prom = promotedDtypes.get(tensorName);
      if (prom) return prom;
      return modelTensorByName.get(tensorName)?.dtype ?? 'F32';
    },
    [modelTensorByName, promotedDtypes],
  );

  const activeTensor: TensorRecord | null = useMemo(() => {
    if (!model || !selectedTensorName) return null;
    return model.tensors.find((t) => t.name === selectedTensorName) ?? null;
  }, [model, selectedTensorName]);

  const activeFloats = useMemo(() => {
    if (!activeTensor) return new Float32Array(0);
    return getResolvedFloats(activeTensor.name);
  }, [activeTensor, getResolvedFloats]);

  const activeBaseFloats = useMemo(() => {
    if (!activeTensor) return new Float32Array(0);
    return getBaseFloats(activeTensor.name);
  }, [activeTensor, getBaseFloats]);

  const activeStats: TensorStats | null = useMemo(() => {
    if (!activeTensor) return null;
    if (activeTensor.wmapStats && !floatOverlays.has(activeTensor.name)) {
      return activeTensor.wmapStats;
    }
    const hasEdit = floatOverlays.has(activeTensor.name);
    return computeTensorStats(
      activeFloats,
      hasEdit ? activeBaseFloats : undefined,
      activeTensor.logicalShape,
    );
  }, [activeTensor, activeFloats, activeBaseFloats, floatOverlays]);

  const activeBlockInspection: BlockInspectionResult | null = useMemo(() => {
    if (!activeTensor || activeTensor.wmapTile||activeTensor.isRawOnly) return null;
    const raw = getResolvedRawBytes(activeTensor.name);
    if (raw.byteLength === 0) return null;
    const dtype = getResolvedDtype(activeTensor.name);
    if(!storedBlockAddress(activeTensor.logicalShape,dtype,selectedCell.row,selectedCell.col,selectedRegion.outerIndex,raw.length))return null;
    return inspectTensorBlock(
      activeTensor.name,
      raw,
      dtype,
      activeTensor.logicalShape,
      selectedCell.row,
      selectedCell.col,
      selectedRegion.outerIndex,
      activeTensor.byteOffset,
    );
  }, [activeTensor, getResolvedRawBytes, getResolvedDtype, selectedCell, selectedRegion.outerIndex]);

  // Lazy MoE hydration: skip extractMoEArchitecture and analyzeMoEExpertHealth during
  // Studio model loads until the user opens the MoE workspace (or a MoE action requests it).
  const [moeArchitecture, setMoeArchitecture] = useState<MoEArchitectureInfo | null>(null);
  const [moeHealthReport, setMoeHealthReport] = useState<MoEHealthReport | null>(null);
  const [moeHydrationRequested, setMoeHydrationRequested] = useState(false);

  useEffect(() => {
    if (!model) {
      setMoeArchitecture(null);
      setMoeHealthReport(null);
      return;
    }
    if (workspaceTab !== 'moe' && !moeHydrationRequested) {
      return;
    }

    let alive = true;
    const actSeq = activationSeqRef.current;

    // Preload BYOT & HOPE engines in the background when entering MoE workspace so
    // synchronous programmatic helpers (loadByotTelemetryBytes / solveHopeForLayer) stay ready.
    void loadByotTelemetry().catch(() => {});
    void loadHopeSolver().catch(() => {});

    const cachedMoe = getLoadedMoeEngine();
    if (cachedMoe) {
      const arch = cachedMoe.extractMoEArchitecture(model, modifiedExperts, expertBinaryDiffs);
      const health = arch ? cachedMoe.analyzeMoEExpertHealth(arch, modifiedExperts, expertBinaryDiffs) : null;
      setMoeArchitecture(arch);
      setMoeHealthReport(health);
      return;
    }

    void loadMoeEngine()
      .then(({ extractMoEArchitecture, analyzeMoEExpertHealth }) => {
        if (!alive || activationSeqRef.current !== actSeq) return;
        const arch = extractMoEArchitecture(model, modifiedExperts, expertBinaryDiffs);
        const health = arch ? analyzeMoEExpertHealth(arch, modifiedExperts, expertBinaryDiffs) : null;
        setMoeArchitecture(arch);
        setMoeHealthReport(health);
      })
      .catch(() => {
        // Ignore transient dynamic chunk load failures; user can retry by switching tabs.
      });

    return () => {
      alive = false;
    };
  }, [model, workspaceTab, moeHydrationRequested, modifiedExperts, expertBinaryDiffs]);

  const modifiedTensorNames = useMemo(() => {
    const set = new Set<string>();
    for (const k of floatOverlays.keys()) set.add(k);
    for (const k of rawOverlays.keys()) set.add(k);
    for (const k of promotedDtypes.keys()) set.add(k);
    for (const k of layerBinaryOverrides.keys()) set.add(k);
    for (const k of expertSliceOverlays.keys()) {
      const parsed = parseExpertSliceKey(k);
      if (parsed) set.add(parsed.tensorName);
    }
    return set;
  }, [floatOverlays, rawOverlays, promotedDtypes, layerBinaryOverrides, expertSliceOverlays]);

  const unsavedEditSummary = useMemo(
    () =>
      computeUnsavedEditSummary({
        isReadOnly: model?.isReadOnly,
        modifiedTensorCount: modifiedTensorNames.size,
        metadata: metadataState,
        gradientOverlayCount: gradOverlays.size,
      }),
    [model?.isReadOnly, modifiedTensorNames.size, metadataState, gradOverlays.size],
  );
  const hasUnsavedEdits = unsavedEditSummary.hasUnsavedEdits;
  hasUnsavedEditsRef.current = hasUnsavedEdits;

  const hasAnyNonFinite=useMemo(()=>{for(const [name,arr] of floatOverlays){const dtype=getResolvedDtype(name).toUpperCase();if(dtype==="F64"){const raw=rawOverlays.get(name);if(raw){const dv=new DataView(raw.buffer,raw.byteOffset,raw.byteLength);for(let k=0;k+8<=raw.length;k+=8)if(!Number.isFinite(dv.getFloat64(k,true)))return true;continue;}}else if(isWideSourceScalar(dtype))continue;for(const v of arr)if(!Number.isFinite(v))return true;}return false;},[floatOverlays,rawOverlays,getResolvedDtype]);

  const selectTensor = useCallback(
    (name: string) => {
      if (!model) return;
      const rec = model.tensors.find((t) => t.name === name);
      if (!rec) return;
      setSelectedTensorName(name);
      const { rows, cols } = getMatrixDims(rec.logicalShape);
      setSelectedCell({ row: 0, col: 0 });
      setSelectedRegion({ rowStart: 0, rowEnd: rows - 1, colStart: 0, colEnd: cols - 1, outerIndex: 0 });
      setBlastRadiusCoords([]);
    },
    [model],
  );

  const pushJournal = useCallback((entry: Omit<JournalEntry, 'id' | 'seq' | 'timestamp'>): JournalEntry => {
    const seq = seqRef.current++;
    const full: JournalEntry = {
      ...entry,
      id: `je_${seq}_${Date.now()}`,
      seq,
      timestamp: Date.now(),
    };
    setJournal((prev) => [full, ...prev]);
    setRedoStack([]);
    return full;
  }, []);

  const commitTensorOverlay = useCallback(
    (name: string, floatBefore: Float32Array, afterFloat: Float32Array, rawBefore: Uint8Array, afterRaw: Uint8Array) => {
      const beforeFloat = floatOverlaysRef.current.has(name) ? floatBefore : undefined;
      const beforeRaw = rawOverlaysRef.current.has(name) ? rawBefore : undefined;
      syncOverlay(rawOverlaysRef, setRawOverlays, name, afterRaw);
      syncOverlay(floatOverlaysRef, setFloatOverlays, name, afterFloat);
      tensorRevisionsRef.current.bump(name);
      return { beforeFloat, afterFloat, beforeRaw, afterRaw };
    },
    [],
  );

  // ---- Mode 1A: IEEE-754 Bit Toggle ----
  const flipScalarBit = useCallback(
    (msbBitIndex: number) => {
      if (!model || !activeTensor || model.isReadOnly) return;
      const dtype = getResolvedDtype(activeTensor.name);
      const spec = getDtypeSpecForName(dtype);
      if (!spec.supportsBitEdit) return;

      const rawBefore = new Uint8Array(getLatestRawBytes(activeTensor.name));
      const floatBefore = new Float32Array(getLatestFloats(activeTensor.name));
      const { rows, cols } = getMatrixDims(activeTensor.logicalShape);
      const flatIdx = selectedRegion.outerIndex * rows * cols + selectedCell.row * cols + selectedCell.col;
      const bpb = spec.bytesPerBlock;
      const off = flatIdx * bpb;
      if (off + bpb > rawBefore.byteLength) return;

      const sliceBefore = rawBefore.subarray(off, off + bpb);
      const nextBits = toggleIEEE754Bit(sliceBefore, dtype, msbBitIndex);

      const rawAfter = new Uint8Array(rawBefore);
      rawAfter.set(nextBits.rawBytes, off);
      const floatAfter = new Float32Array(floatBefore);
      floatAfter[flatIdx] = nextBits.decodedValue;

      const delta = Math.abs(nextBits.decodedValue - floatBefore[flatIdx]);

      pushJournal({
        tensorName: activeTensor.name,
        editMode: 'binary_bit',
        summary: `Flipped ${dtype} bit #${msbBitIndex} at [${selectedCell.row}, ${selectedCell.col}] → ${nextBits.rawHex}`,
        affectedCount: 1,
        maxAbsDelta: Number.isFinite(delta) ? delta : Infinity,
        hasNonFinite: nextBits.isNaN || nextBits.isInf,
        ...commitTensorOverlay(activeTensor.name, floatBefore, floatAfter, rawBefore, rawAfter),
      });

      if (nextBits.isNaN || nextBits.isInf) {
        showToast('warn', `Non-finite ${nextBits.isNaN ? 'NaN' : '±Inf'} created at [${selectedCell.row}, ${selectedCell.col}]`);
      }
    },
    [model, activeTensor, getResolvedDtype, getLatestRawBytes, getLatestFloats, selectedRegion.outerIndex, selectedCell, commitTensorOverlay, pushJournal, showToast],
  );

  // ---- Mode 1B: Raw GGUF Quantized Block Field Edit (Zero-Bleed Nibble or Blast-Radius Scale) ----
  const editBlockField = useCallback(
    (fieldId: string, newValue: number) => {
      if (!model || !activeTensor || !activeBlockInspection || model.isReadOnly) return;
      const dtype = getResolvedDtype(activeTensor.name);
      const rawBefore = new Uint8Array(getLatestRawBytes(activeTensor.name));
      const floatBefore = new Float32Array(getLatestFloats(activeTensor.name));

      const patched = patchQuantizedBlockField(activeBlockInspection, fieldId, newValue);
      const rawAfter = new Uint8Array(rawBefore);
      const blockStartByte = activeBlockInspection.blockIndex * activeBlockInspection.blockByteLength;
      rawAfter.set(patched.newBlockBytes, blockStartByte);

      const floatAfter = new Float32Array(floatBefore);
      const blockStartElem = activeBlockInspection.blockIndex * activeBlockInspection.blockElements;
      for (let i = 0; i < patched.afterValues.length && blockStartElem + i < floatAfter.length; i++) {
        floatAfter[blockStartElem + i] = patched.afterValues[i];
      }

      const overlaySnap = commitTensorOverlay(activeTensor.name, floatBefore, floatAfter, rawBefore, rawAfter);

      const field = activeBlockInspection.fields.find((f) => f.id === fieldId);
      if (field && !field.affectsSingleElement) {
        setBlastRadiusCoords(activeBlockInspection.blastRadiusCoords);
      } else {
        setBlastRadiusCoords([[activeBlockInspection.row, activeBlockInspection.col]]);
      }

      pushJournal({
        tensorName: activeTensor.name,
        editMode: 'binary_bytes',
        summary: `Patched ${dtype} block #${activeBlockInspection.blockIndex} ${field?.name ?? fieldId} → ${newValue} (${patched.affectedCount} weight${patched.affectedCount === 1 ? '' : 's'})`,
        affectedCount: patched.affectedCount,
        maxAbsDelta: patched.maxAbsDelta,
        hasNonFinite: patched.hasNonFinite,
        ...overlaySnap,
      });
      showToast('success', `Patched ${fieldId}: ${patched.affectedCount} weight(s) affected (max |Δ| = ${patched.maxAbsDelta.toExponential(2)})`);
    },
    [model, activeTensor, activeBlockInspection, getResolvedDtype, getLatestRawBytes, getLatestFloats, commitTensorOverlay, pushJournal, showToast],
  );

  // ---- Mode 1C: Direct Raw Tensor Byte / Single Bit Edit (from 3D Tensor Binary & Code Editor) ----
  const patchRawTensorByte = useCallback(
    (tensorName: string, byteIndex: number, newByteValue: number, summaryOverride?: string) => {
      if (!model || model.isReadOnly) return;
      const rec = model.tensors.find((t) => t.name === tensorName);
      if (!rec) return;
      const rawBefore = new Uint8Array(getLatestRawBytes(tensorName));
      if (byteIndex < 0 || byteIndex >= rawBefore.byteLength) return;

      const clamped = Math.max(0, Math.min(255, Math.round(newByteValue))) & 0xff;
      const oldByte = rawBefore[byteIndex];
      if (clamped === oldByte) return;

      const dtype = getResolvedDtype(tensorName);
      const spec = getDtypeSpecForName(dtype);
      const floatBefore = new Float32Array(getLatestFloats(tensorName));

      const rawAfter = new Uint8Array(rawBefore);
      rawAfter[byteIndex] = clamped;

      const floatAfter = new Float32Array(floatBefore);
      const blockIdx = Math.floor(byteIndex / Math.max(1, spec.bytesPerBlock));
      const blockStartByte = blockIdx * spec.bytesPerBlock;
      const blockStartElem = blockIdx * spec.blockElements;
      const blockSlice = rawAfter.subarray(blockStartByte, Math.min(rawAfter.byteLength, blockStartByte + spec.bytesPerBlock));

      const reDecoded =
        spec.blockElements > 1
          ? dequantizeBlock(blockSlice, dtype)
          : decodeTensorBytesToFloat32(blockSlice, dtype, 1);

      let affectedCount = 0;
      let maxAbsDelta = 0;
      let hasNonFinite = false;
      const { cols } = getMatrixDims(rec.logicalShape);
      const blastCoords: [number, number][] = [];

      for (let i = 0; i < reDecoded.length && blockStartElem + i < floatAfter.length; i++) {
        const idx = blockStartElem + i;
        const nextV = reDecoded[i];
        const prevV = floatBefore[idx];
        floatAfter[idx] = nextV;
        if (!Number.isFinite(nextV)) hasNonFinite = true;
        const d = Math.abs(nextV - prevV);
        if (d > 0) {
          affectedCount++;
          if (Number.isFinite(d) && d > maxAbsDelta) maxAbsDelta = d;
        }
        blastCoords.push([Math.floor(idx / Math.max(1, cols)), idx % Math.max(1, cols)]);
      }

      const overlaySnap = commitTensorOverlay(tensorName, floatBefore, floatAfter, rawBefore, rawAfter);
      setBlastRadiusCoords(blastCoords);

      const oldHex = oldByte.toString(16).toUpperCase().padStart(2, '0');
      const newHex = clamped.toString(16).toUpperCase().padStart(2, '0');
      const summary =
        summaryOverride ??
        `Patched ${tensorName} byte #${byteIndex} (0x${(rec.byteOffset + byteIndex).toString(16).toUpperCase()}) 0x${oldHex} → 0x${newHex}`;

      pushJournal({
        tensorName,
        editMode: 'binary_bytes',
        summary,
        affectedCount: Math.max(1, affectedCount),
        maxAbsDelta,
        hasNonFinite,
        ...overlaySnap,
      });

      if (hasNonFinite) {
        showToast('warn', `Byte patch 0x${oldHex}→0x${newHex} produced non-finite value(s) in block #${blockIdx}`);
      } else {
        showToast('success', `Byte #${byteIndex} patched 0x${oldHex}→0x${newHex} (${Math.max(1, affectedCount)} weight${affectedCount === 1 ? '' : 's'} updated)`);
      }
    },
    [model, getLatestRawBytes, getResolvedDtype, getLatestFloats, commitTensorOverlay, pushJournal, showToast],
  );

  const flipRawTensorBit = useCallback(
    (tensorName: string, byteIndex: number, bitIndexFromMsb: number) => {
      const raw = getLatestRawBytes(tensorName);
      if (byteIndex < 0 || byteIndex >= raw.byteLength) return;
      const bitPos = Math.max(0, Math.min(7, bitIndexFromMsb));
      const mask = 1 << (7 - bitPos);
      const oldByte = raw[byteIndex];
      const nextByte = oldByte ^ mask;
      const nextBit = (nextByte >> (7 - bitPos)) & 1;
      patchRawTensorByte(
        tensorName,
        byteIndex,
        nextByte,
        `Flipped ${tensorName} byte #${byteIndex} bit b${7 - bitPos} → ${nextBit} (0x${oldByte.toString(16).toUpperCase().padStart(2, '0')}→0x${nextByte.toString(16).toUpperCase().padStart(2, '0')})`,
      );
    },
    [getLatestRawBytes, patchRawTensorByte],
  );

  // Helper: commit modified Float32Array with single-block or full-tensor re-encoding
  const commitFloatEdit = useCallback(
    async (
      tensorName: string,
      nextFloats: Float32Array,
      editMode: JournalEntry['editMode'],
      summary: string,
      affectedCount: number,
      maxAbsDelta: number,
      hasNonFinite: boolean,
      beforeOverride?: { floatBefore: Float32Array; rawBefore?: Uint8Array },
    ): Promise<boolean> => {
      if (!model || model.isReadOnly) return false;
      const rec = modelTensorByName.get(tensorName);
      if (!rec) return false;
      const dtype = getResolvedDtype(tensorName);
      const spec = getDtypeSpecForName(dtype);
      const targetDecodeCount = windowedTensors.has(tensorName) ? nextFloats.length : rec.elementCount;

      let floatBefore: Float32Array = new Float32Array(0);
      let rawBefore: Uint8Array = new Uint8Array(0);
      let rawAfter: Uint8Array = new Uint8Array(0);
      let certSummary: ReturnType<typeof summarizeQuantCertificates>;
      let encodedCertificates: ReturnType<typeof encodeFloat32ToTensorBytesWithCertificates>['certificates'] = [];
      let reDecoded: Float32Array = new Float32Array(0);

      return executePatchGuardedEdit({
        getLoadedPatchAlgebra,
        loadPatchAlgebra,
        ledgerRef: patchLedgerRef,
        getEpoch: () => tensorRevisionsRef.current.get(tensorName),
        onToast: showToast,
        staleToastMessage: `Bulk edit on ${tensorName} was skipped because a newer edit occurred while loading the patch verifier.`,
        buildPatchRecords: (pa) => {
          const latestFloat = getLatestFloats(tensorName);
          const latestRaw = getLatestRawBytes(tensorName);
          floatBefore = new Float32Array(
            latestFloat.length > 0 ? latestFloat : (beforeOverride?.floatBefore ?? latestFloat),
          );
          rawBefore = new Uint8Array(
            latestRaw.byteLength > 0 ? latestRaw : (beforeOverride?.rawBefore ?? latestRaw),
          );

          // Re-encode into active dtype so raw bytes & decoded floats stay bit-exact!
          const encoded = encodeFloat32ToTensorBytesWithCertificates(nextFloats, dtype, {
            includeDecoded: targetDecodeCount === nextFloats.length,
          });
          rawAfter = encoded.bytes;
          encodedCertificates = encoded.certificates;
          certSummary = summarizeQuantCertificates(encoded.certificates);
          reDecoded =
            encoded.decoded && encoded.decoded.length === targetDecodeCount
              ? encoded.decoded
              : decodeTensorBytesToFloat32(rawAfter, dtype, targetDecodeCount);

          // Register bounding byte interval of changed elements (block-aligned over-approximation).
          const blockBytes = Math.max(1, spec.bytesPerBlock);
          const minLen = Math.min(rawBefore.byteLength, rawAfter.byteLength);
          let firstChanged = -1;
          let lastChanged = -1;
          for (let i = 0; i < minLen; i++) {
            if (rawBefore[i] !== rawAfter[i]) {
              if (firstChanged === -1) firstChanged = i;
              lastChanged = i;
            }
          }
          if (rawBefore.byteLength !== rawAfter.byteLength) {
            if (firstChanged === -1) firstChanged = minLen;
            lastChanged = Math.max(rawBefore.byteLength, rawAfter.byteLength) - 1;
          }
          const commitPatchRecords: PatchRecord[] = [];
          if (firstChanged >= 0 && lastChanged >= firstChanged) {
            const byteStart = Math.floor(firstChanged / blockBytes) * blockBytes;
            const byteEnd = Math.min(rawAfter.byteLength, (Math.floor(lastChanged / blockBytes) + 1) * blockBytes);
            if (byteEnd > byteStart) {
              const patchId = `patch_${editMode}_${tensorName}_${seqRef.current}`;
              const afterSlice = rawAfter.subarray(byteStart, byteEnd);
              const beforeSlice = rawBefore.subarray(byteStart, Math.min(rawBefore.byteLength, byteEnd));
              commitPatchRecords.push(
                pa.makePatchRecord(patchId, tensorName, byteStart, afterSlice, beforeSlice),
              );
            }
          }
          return commitPatchRecords;
        },
        commit: (commitPatchRecords) => {
          let quantErr = 0;
          for (let i = 0; i < reDecoded.length; i++) {
            const e = Math.abs(reDecoded[i] - nextFloats[i]);
            if (Number.isFinite(e) && e > quantErr) quantErr = e;
          }

          const quantNote =
            spec.blockElements > 1 ? ` [re-encoded ${dtype}, max quant err ${quantErr.toExponential(2)}]` : '';

          pushJournal({
            tensorName,
            editMode,
            summary: `${summary}${quantNote}`,
            affectedCount,
            maxAbsDelta,
            hasNonFinite,
            ...commitTensorOverlay(tensorName, floatBefore, reDecoded, rawBefore, rawAfter),
            quantCertificates: encodedCertificates.length > 0 ? encodedCertificates : undefined,
            quantCertificateSummary: certSummary,
            patchRecords: commitPatchRecords.length > 0 ? commitPatchRecords : undefined,
          });
        },
      });
    },
    [model, windowedTensors, getResolvedDtype, getLatestFloats, getLatestRawBytes, commitTensorOverlay, pushJournal, showToast],
  );

  // ---- Mode 2A: Single Cell Direct Float Edit ----
  const editSingleCellFloat = useCallback(
    (row: number, col: number, newValue: number) => {
      if (!model || !activeTensor || model.isReadOnly) return;
      const { rows, cols } = getMatrixDims(activeTensor.logicalShape);
      const flatIdx = selectedRegion.outerIndex * rows * cols + row * cols + col;
      const dtype=getResolvedDtype(activeTensor.name);
      if(isWideSourceScalar(dtype)){showToast("error","Wide scalar numeric edits would round through Float32 preview; use exact raw bits/bytes");return;}
      const spec = getDtypeSpecForName(dtype);
      const floatBefore = new Float32Array(getLatestFloats(activeTensor.name));
      const rawBefore = new Uint8Array(getLatestRawBytes(activeTensor.name));

      if(!storedBlockAddress(activeTensor.logicalShape,dtype,row,col,selectedRegion.outerIndex,rawBefore.length)||flatIdx>=floatBefore.length){showToast("error","Selected cell has no complete own source block; no edit applied");return;}
      const beforeVal=floatBefore[flatIdx];
      const floatAfter = new Float32Array(floatBefore);
      floatAfter[flatIdx] = newValue;

      // Re-encode ONLY the touched element or block (zero neighbor corruption outside touched block)
      const rawAfter = new Uint8Array(rawBefore);
      let quantErr = 0;

      if (spec.blockElements === 1) {
        const encoded = encodeScalarFloatBytes(newValue, dtype);
        const off = flatIdx * spec.bytesPerBlock;
        if (off + encoded.byteLength <= rawAfter.byteLength) {
          rawAfter.set(encoded, off);
          const re = decodeTensorBytesToFloat32(encoded, dtype, 1)[0];
          floatAfter[flatIdx] = re;
          quantErr = Math.abs(re - newValue);
        }
      } else {
        const blockIdx = Math.floor(flatIdx / spec.blockElements);
        const indexInBlock = flatIdx % spec.blockElements;
        const startElem = blockIdx * spec.blockElements;
        const blockFloats = new Float32Array(spec.blockElements);
        for (let i = 0; i < spec.blockElements && startElem + i < floatAfter.length; i++) {
          blockFloats[i] = floatAfter[startElem + i];
        }
        const byteOff = blockIdx * spec.bytesPerBlock;
        const origBlockBytes =
          byteOff + spec.bytesPerBlock <= rawBefore.byteLength
            ? rawBefore.subarray(byteOff, byteOff + spec.bytesPerBlock)
            : new Uint8Array(0);
        const newBlockBytes = patchQuantBlockSingleCellFloat(
          origBlockBytes,
          blockFloats,
          dtype,
          indexInBlock,
        );
        if (byteOff + newBlockBytes.byteLength <= rawAfter.byteLength) {
          rawAfter.set(newBlockBytes, byteOff);
          const reBlock = dequantizeBlock(newBlockBytes, dtype);
          for (let i = 0; i < reBlock.length && startElem + i < floatAfter.length; i++) {
            floatAfter[startElem + i] = reBlock[i];
          }
          quantErr = Math.abs(floatAfter[flatIdx] - newValue);
        }
      }

      const delta = Math.abs(floatAfter[flatIdx] - beforeVal);
      pushJournal({
        tensorName: activeTensor.name,
        editMode: 'float_op',
        summary: `Set [${row}, ${col}] = ${newValue.toFixed(5)} (quant err ${quantErr.toExponential(2)})`,
        affectedCount: 1,
        maxAbsDelta: Number.isFinite(delta) ? delta : 0,
        hasNonFinite: !Number.isFinite(floatAfter[flatIdx]),
        ...commitTensorOverlay(activeTensor.name, floatBefore, floatAfter, rawBefore, rawAfter),
      });
    },
    [model, activeTensor, selectedRegion.outerIndex, getResolvedDtype, getLatestFloats, getLatestRawBytes, commitTensorOverlay, pushJournal, showToast],
  );

  // ---- Mode 2B: Bulk Mathematical Transforms ----
  const runBulkTransform = useCallback(
    async (op: BulkOpSpec, scope: 'slice' | 'tensor') => {
      if (!model || !activeTensor || model.isReadOnly) return;
      if(isWideSourceScalar(getResolvedDtype(activeTensor.name))){showToast("error","Wide scalar bulk conversion is unavailable; source words preserved");return;}
      const { rows, cols } = getMatrixDims(activeTensor.logicalShape);
      const region: SliceRegion =
        scope === 'tensor'
          ? { rowStart: 0, rowEnd: rows - 1, colStart: 0, colEnd: cols - 1, outerIndex: selectedRegion.outerIndex }
          : selectedRegion;
      const cur = getLatestFloats(activeTensor.name);
      const res = applyBulkOp(cur, activeTensor.logicalShape, region, op);
      if (res.affectedCount === 0) {
        showToast('info', 'No weights changed under current transform parameters.');
        return;
      }

      const labelMap: Record<BulkOpSpec['kind'], string> = {
        set: `Set constant ${op.kind === 'set' ? op.value : ''}`,
        scale: `Scale × ${op.kind === 'scale' ? op.factor : ''}`,
        shift: `Shift + ${op.kind === 'shift' ? op.delta : ''}`,
        clamp: `Clamp [${op.kind === 'clamp' ? `${op.min}, ${op.max}` : ''}]`,
        prune_threshold: `Prune |w| < ${op.kind === 'prune_threshold' ? op.threshold : ''}`,
        prune_percent: `Prune bottom ${op.kind === 'prune_percent' ? op.percent : ''}%`,
        gaussian_noise: `Gaussian noise σ=${op.kind === 'gaussian_noise' ? op.sigma : ''}`,
      };

      const committed = await commitFloatEdit(
        activeTensor.name,
        res.nextValues,
        'float_op',
        `${labelMap[op.kind]} on ${scope === 'tensor' ? 'full tensor' : `slice [${region.rowStart}:${region.rowEnd}, ${region.colStart}:${region.colEnd}]`}`,
        res.affectedCount,
        res.maxAbsDelta,
        res.hasNonFinite,
      );
      if (committed) {
        showToast('success', `${labelMap[op.kind]} applied to ${res.affectedCount.toLocaleString()} weights`);
      }
    },
    [model, activeTensor, selectedRegion, getLatestFloats, getResolvedDtype, commitFloatEdit, showToast],
  );

  // ---- Mode 3: Precision Promotion (F16 / Q8_0) ----
  const promoteTensorPrecision = useCallback(
    (tensorName: string, targetDtype: 'F16' | 'Q8_0' | 'F32') => {
      if (!model || model.isReadOnly) return;
      const rec = model.tensors.find((t) => t.name === tensorName);
      if (!rec) return;
      if(isWideSourceScalar(getResolvedDtype(tensorName))){showToast("error","Wide source numeric promotion through Float32 preview is unavailable");return;}
      if (windowedTensors.has(tensorName)) {
        showToast(
          'warn',
          `Precision promotion is disabled on windowed >24 MB disk-streamed tensor "${tensorName}" to avoid partial-tail corruption.`,
        );
        return;
      }
      const beforeProm = promotedDtypes.get(tensorName) ?? null;
      const floatBefore = new Float32Array(getLatestFloats(tensorName));
      const rawBefore = new Uint8Array(getLatestRawBytes(tensorName));
      const rawAfter = encodeFloat32ToTensorBytes(floatBefore, targetDtype);
      const floatAfter = decodeTensorBytesToFloat32(rawAfter, targetDtype, rec.elementCount);

      setPromotedDtypes((prev) => new Map(prev).set(tensorName, targetDtype));

      pushJournal({
        tensorName,
        editMode: 'promote_dtype',
        summary: `Promoted ${tensorName} from ${rec.dtype} → ${targetDtype} for lossless streaming rewrite`,
        affectedCount: rec.elementCount,
        maxAbsDelta: 0,
        hasNonFinite: false,
        ...commitTensorOverlay(tensorName, floatBefore, floatAfter, rawBefore, rawAfter),
        beforePromotedDtype: beforeProm,
        afterPromotedDtype: targetDtype,
      });
      showToast('success', `Promoted ${tensorName} to ${targetDtype}`);
    },
    [model, windowedTensors, promotedDtypes, getLatestFloats, getLatestRawBytes, getResolvedDtype, commitTensorOverlay, pushJournal, showToast],
  );

  // ---- Attention-Head & Layer Ablation ----
  const runAblation = useCallback(
    async (
      tensorName: string,
      headCount: number,
      headIndices: number[],
      retentionFactor: number,
      axis: 'rows' | 'cols' = 'rows',
    ) => {
      if (!model || model.isReadOnly) return;
      const rec = model.tensors.find((t) => t.name === tensorName);
      if (!rec) return;
      const cur = getLatestFloats(tensorName);
      const res = applyHeadAblation(cur, rec.logicalShape, headCount, headIndices, retentionFactor, axis);
      if (res.affectedCount === 0) {
        showToast('info', 'Selected heads are already at target attenuation.');
        return;
      }
      const actionLabel = retentionFactor === 0 ? 'Zero-ablated' : `Attenuated (${Math.round(retentionFactor * 100)}%)`;
      const committed = await commitFloatEdit(
        tensorName,
        res.nextValues,
        'ablation',
        `${actionLabel} head(s) [${headIndices.join(', ')}] in ${tensorName} (L2 ${res.l2Before.toFixed(2)} → ${res.l2After.toFixed(2)})`,
        res.affectedCount,
        res.maxAbsDelta,
        false,
      );
      if (committed) {
        showToast('success', `${actionLabel} ${headIndices.length} head(s) on ${tensorName}`);
      }
    },
    [model, getLatestFloats, commitFloatEdit, showToast],
  );

  // ---- Offline Gradients & Optimizer-State Workbench ----
  const attachDemoGradients = useCallback(() => {
    gradFloatCacheRef.current.clear();
    const gm = loadDemoGradientModel();
    setGradModel(gm);
    gradOverlaysRef.current = new Map();
    setGradOverlays(new Map());
    showToast('success', `Attached ${gm.fileName} (${gm.tensors.length} gradient tensors)`);
  }, [showToast]);

  const attachLocalGradientFile = useCallback(
    async (file: File) => {
      try {
        const buf = new Uint8Array(await file.arrayBuffer());
        const fmt = detectModelFormat(buf, file.name);
        let parsed: UnifiedModel;
        if (fmt === 'safetensors') parsed = parseSafetensors(buf, file.name);
        else if (fmt === 'npy') parsed = parseNpy(buf, file.name);
        else if (fmt === 'gguf') parsed = parseGGUF(buf, file.name);
        else if (fmt === 'onnx') parsed = parseONNX(buf, file.name);
        else throw new Error(formatUnsupportedModelError(file.name));

        gradFloatCacheRef.current.clear();
        setGradModel(parsed);
        gradOverlaysRef.current = new Map();
        setGradOverlays(new Map());
        showToast('success', `Attached gradient file ${file.name} (${parsed.tensors.length} tensors)`);
      } catch (err) {
        showToast('error', `Failed to load gradients: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [showToast],
  );

  const getGradientFloats = useCallback(
    (tensorName: string): Float32Array | null => {
      if (!gradModel) return null;
      const over = gradOverlays.get(tensorName);
      if (over) return over;
      const cached = gradFloatCacheRef.current.get(tensorName);
      if (cached) return cached;
      const rec = gradModel.tensors.find((t) => t.name === tensorName);
      if (!rec) return null;
      const decoded = resolveBaseTensorFloats(rec);
      gradFloatCacheRef.current.set(tensorName, decoded);
      return decoded;
    },
    [gradModel, gradOverlays],
  );

  const editGradientTensor = useCallback(
    (tensorName: string, op: GradientOpSpec) => {
      const cur = getGradientFloats(tensorName);
      if (!cur) return;
      const beforeGrad = gradOverlaysRef.current.get(tensorName);
      const res = applyGradientOp(cur, op);
      syncOverlay(gradOverlaysRef, setGradOverlays, tensorName, res.nextGrads);
      pushJournal({
        tensorName,
        editMode: 'gradient_edit',
        summary: `Gradient ${op.kind} on ${tensorName} (${res.affectedCount.toLocaleString()} values)`,
        affectedCount: res.affectedCount,
        maxAbsDelta: res.maxAbsDelta,
        hasNonFinite: res.nextGrads.some((v) => !Number.isFinite(v)),
        beforeGrad,
        afterGrad: res.nextGrads,
      });
      showToast('success', `Updated gradient ${tensorName} (${res.affectedCount.toLocaleString()} values changed)`);
    },
    [getGradientFloats, pushJournal, showToast],
  );

  const commitOfflineGradientStep = useCallback(
    async (tensorNames: string[], learningRate: number) => {
      if (!model || !gradModel || model.isReadOnly) return;
      let applied = 0;
      for (const name of tensorNames) {
        const g = getGradientFloats(name);
        const rec = model.tensors.find((t) => t.name === name);
        if (!g || !rec) continue;
        const w = getLatestFloats(name);
        const step = applyOfflineGradientStep(w, g, learningRate);
        if (step.affectedCount > 0) {
          const committed = await commitFloatEdit(
            name,
            step.nextWeights,
            'gradient_step',
            `Offline gradient step W' = W - ${learningRate}·G (‖ΔW‖₂ = ${step.l2StepNorm.toFixed(4)})`,
            step.affectedCount,
            step.maxAbsDelta,
            step.hasNonFinite,
          );
          if (committed) applied++;
        }
      }
      if (applied > 0) {
        showToast('success', `Committed offline gradient step (η=${learningRate}) across ${applied} tensor(s)`);
      }
    },
    [model, gradModel, getGradientFloats, getLatestFloats, commitFloatEdit, showToast],
  );

  // ---- Two-Model Diff & Merge ----
  const loadDemoCompareModel = useCallback(() => {
    compareFloatCacheRef.current.clear();
    const b = loadDemoVariantB();
    setCompareModel(b);
    showToast('success', `Loaded comparison Model B: ${b.fileName}`);
  }, [showToast]);

  const loadLocalCompareFile = useCallback(
    async (file: File) => {
      try {
        const fmt = await detectModelFormatFromFile(file);
        if (fmt === 'unknown') {
          throw new Error(formatUnsupportedModelError(file.name));
        }
        let parsed: UnifiedModel;
        if (fmt === 'gguf' && file.size > STREAMING_THRESHOLD_BYTES) {
          parsed = await parseGGUFStreaming(createFileByteSource(file), file.name);
        } else if (fmt === 'safetensors' && file.size > STREAMING_THRESHOLD_BYTES) {
          parsed = await parseSafetensorsStreaming(createFileByteSource(file), file.name);
        } else {
          const buf = new Uint8Array(await file.arrayBuffer());
          if (fmt === 'gguf') parsed = parseGGUF(buf, file.name);
          else if (fmt === 'safetensors') parsed = parseSafetensors(buf, file.name);
          else if (fmt === 'onnx') parsed = parseONNX(buf, file.name);
          else if (fmt === 'npy') parsed = parseNpy(buf, file.name);
          else if (fmt === 'wmap') {
            const { parseWmap } = await loadWmapCodec();
            parsed = await parseWmap(buf, file.name);
          } else {
            throw new Error(formatUnsupportedModelError(file.name));
          }
        }

        compareFloatCacheRef.current.clear();
        setCompareModel(parsed);
        showToast('success', `Loaded comparison Model B: ${file.name}`);
      } catch (err) {
        showToast('error', `Failed to parse Model B: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [showToast],
  );

  const getCompareFloats = useCallback(
    (tensorName: string): Float32Array => {
      if (!compareModel) return new Float32Array(0);
      const cached = compareFloatCacheRef.current.get(tensorName);
      if (cached) return cached;
      const rec = compareTensorByName.get(tensorName);
      if (!rec) return new Float32Array(0);
      const decoded = resolveBaseTensorFloats(rec);
      if (decoded.length > 0) {
        compareFloatCacheRef.current.set(tensorName, decoded);
      }
      return decoded;
    },
    [compareModel, compareTensorByName],
  );

  const applyModelMerge = useCallback(
    async (
      tensorNames: string[],
      method: MergeMethod,
      alpha: number,
      options?: {
        signal?: AbortSignal;
        onProgress?: (progress: ModelMergeProgress) => void;
      },
    ): Promise<RunAsyncModelMergeResult> => {
      if (!model || !compareModel || model.isReadOnly) {
        return { mergedCount: 0, attemptedCount: 0, cancelled: false };
      }

      const { runAsyncModelMerge } = await import('../core/streamingDiff');
      const ioA = createTensorIO(model, {
        rawOverlays: rawOverlaysRef.current,
        floatOverlays: floatOverlaysRef.current,
        promotedDtypes,
        layerOverrides: layerBinaryOverrides,
      });
      const ioB = createTensorIO(compareModel);

      const result = await runAsyncModelMerge({
        tensorNames,
        modelATensorMap: modelTensorByName,
        modelBTensorMap: compareTensorByName,
        method,
        alpha,
        signal: options?.signal,
        onProgress: options?.onProgress,
        resolveTensorA: async (recA) => {
          const latestFloats = getLatestFloats(recA.name);
          const latestRaw = getLatestRawBytes(recA.name);
          if (latestFloats.length > 0) {
            return {
              floats: latestFloats,
              rawBytes: latestRaw.byteLength > 0 ? latestRaw : undefined,
            };
          }
          if (ioA.hasByteSource(recA.name)) {
            const rawBytes = await ioA.readAllBytes(recA.name);
            const dtype = getResolvedDtype(recA.name);
            const floats = decodeTensorBytesToFloat32(rawBytes, dtype, recA.elementCount);
            return { floats, rawBytes };
          }
          const floats = await ioA.readAllFloats(recA.name);
          return floats.length > 0 ? { floats } : null;
        },
        resolveTensorB: async (recB) => {
          const cached = compareFloatCacheRef.current.get(recB.name);
          if (cached && cached.length > 0) return cached;
          if (recB.rawBytes || recB.wmapTile) {
            const decoded = resolveBaseTensorFloats(recB);
            if (decoded.length > 0) {
              compareFloatCacheRef.current.set(recB.name, decoded);
            }
            return decoded;
          }
          const streamed = await ioB.readAllFloats(recB.name);
          if (streamed.length > 0) {
            compareFloatCacheRef.current.set(recB.name, streamed);
          }
          return streamed;
        },
        commitMerged: (recA, merged, maxD, beforeFloat, beforeRaw) =>
          commitFloatEdit(
            recA.name,
            merged,
            'merge',
            `Merged ${recA.name} with ${compareModel.fileName} via ${method.toUpperCase()} (α=${alpha.toFixed(2)})`,
            merged.length,
            maxD,
            false,
            { floatBefore: beforeFloat, rawBefore: beforeRaw },
          ),
      });

      if (result.cancelled) {
        showToast(
          'info',
          `Cancelled ${method.toUpperCase()} merge after ${result.mergedCount} of ${tensorNames.length} tensor(s)`,
        );
      } else if (result.mergedCount > 0) {
        showToast(
          'success',
          `Applied ${method.toUpperCase()} merge (α=${alpha.toFixed(2)}) to ${result.mergedCount} tensor(s)`,
        );
      }
      return result;
    },
    [
      model,
      compareModel,
      modelTensorByName,
      compareTensorByName,
      promotedDtypes,
      layerBinaryOverrides,
      getLatestFloats,
      getLatestRawBytes,
      getResolvedDtype,
      commitFloatEdit,
      showToast,
    ],
  );

  // ---- Metadata KV Editing ----
  const updateMetadataEntry = useCallback(
    (key: string, nextValue: string | number | boolean | (string | number | boolean)[], valueType?: string) => {
      if (!model || model.isReadOnly) return;
      const before = metadataState.map((m) => ({ ...m }));
      const exists = metadataState.some((m) => m.key === key && !m.isDeleted);
      const after = exists
        ? metadataState.map((m) => (m.key === key ? { ...m, value: nextValue, isModified: true, isDeleted: false } : m))
        : [
            ...metadataState,
            {
              key,
              valueType: valueType ?? 'STRING',
              value: nextValue,
              isAdded: true,
              isModified: true,
            },
          ];
      setMetadataState(after);
      pushJournal({
        tensorName: '(metadata)',
        editMode: 'meta_kv',
        summary: `${exists ? 'Updated' : 'Added'} metadata "${key}" = ${Array.isArray(nextValue) ? `[${nextValue.length} items]` : String(nextValue)}`,
        affectedCount: 1,
        maxAbsDelta: 0,
        hasNonFinite: false,
        beforeMetadata: before,
        afterMetadata: after,
      });
    },
    [model, metadataState, pushJournal],
  );

  const deleteMetadataEntry = useCallback(
    (key: string) => {
      if (!model || model.isReadOnly) return;
      const before = metadataState.map((m) => ({ ...m }));
      const after = metadataState.map((m) => (m.key === key ? { ...m, isDeleted: true, isModified: true } : m));
      setMetadataState(after);
      pushJournal({
        tensorName: '(metadata)',
        editMode: 'meta_kv',
        summary: `Removed metadata key "${key}"`,
        affectedCount: 1,
        maxAbsDelta: 0,
        hasNonFinite: false,
        beforeMetadata: before,
        afterMetadata: after,
      });
    },
    [model, metadataState, pushJournal],
  );

  // ---- Mixture of Experts (MoE) Surgical Edit, Copy & Cross-Model Binary Paste ----
  const readMoeExpertBytes = useCallback(
    async (layerIndex: number, expertIndex: number, projection: MoEProjectionKey) => {
      if (!moeArchitecture) return null;
      const layer = moeArchitecture.layers.find((l) => l.layerIndex === layerIndex);
      if (!layer) return null;
      const { readExpertProjectionBytes } = await loadMoeEngine();
      return readExpertProjectionBytes(
        layer,
        projection,
        expertIndex,
        expertSliceOverlays,
        layerBinaryOverrides,
        rawOverlays,
      );
    },
    [moeArchitecture, expertSliceOverlays, layerBinaryOverrides, rawOverlays],
  );

  const editMoeExpert = useCallback(
    async (
      layerIndex: number,
      expertIndex: number,
      projections: MoEProjectionKey[],
      op: MoEExpertEditOp,
    ) => {
      if (!model || !moeArchitecture || model.isReadOnly) return;
      const layer = moeArchitecture.layers.find((l) => l.layerIndex === layerIndex);
      if (!layer || projections.length === 0) return;

      const [
        { readExpertProjectionBytes, transformExpertBinarySlice, computeExpertBinaryDiff },
        { makePatchRecord },
      ] = await Promise.all([loadMoeEngine(), loadPatchAlgebra()]);

      const beforeSlices = new Map<string, Uint8Array | undefined>();
      const afterSlices = new Map<string, Uint8Array | undefined>();
      const nextSliceMap = new Map(expertSliceOverlays);

      let totalAffected = 0;
      let maxDelta = 0;
      let anyNonFinite = false;
      let lastSummary = '';
      let primaryTensorName = `blk.${layerIndex}.ffn_gate_exps.weight`;
      const editCerts: BlockQuantCertificate[] = [];
      const editPatchRecords: PatchRecord[] = [];

      for (const proj of projections) {
        const readRes = await readExpertProjectionBytes(
          layer,
          proj,
          expertIndex,
          expertSliceOverlays,
          layerBinaryOverrides,
          rawOverlays,
        );
        if (!readRes) continue;
        primaryTensorName = readRes.tensor.name;
        const sliceKey = makeExpertSliceKey(readRes.tensor.name, expertIndex);
        const transformed = transformExpertBinarySlice(
          readRes.rawBytes,
          readRes.tensor.dtype,
          readRes.sliceShape,
          op,
        );
        beforeSlices.set(sliceKey, expertSliceOverlays.get(sliceKey));
        afterSlices.set(sliceKey, transformed.nextBytes);
        nextSliceMap.set(sliceKey, transformed.nextBytes);
        editPatchRecords.push(
          makePatchRecord(
            `patch_edit_L${layerIndex}_E${expertIndex}_${proj}_${seqRef.current}`,
            readRes.tensor.name,
            readRes.relativeByteOffset,
            transformed.nextBytes,
            readRes.rawBytes,
            [`expert:${layerIndex}:${expertIndex}`],
          ),
        );
        if (transformed.certificates?.length) {
          editCerts.push(...transformed.certificates);
        }
        totalAffected += transformed.affectedCount;
        if (transformed.maxAbsDelta > maxDelta) maxDelta = transformed.maxAbsDelta;
        if (transformed.hasNonFinite) anyNonFinite = true;
        lastSummary = transformed.summary;
      }

      if (afterSlices.size === 0) return;
      if (!registerPatches(editPatchRecords)) return;

      const expIdKey = makeExpertIdKey(layerIndex, expertIndex);
      const nextStatus: MoEExpertStatus = op.kind === 'ablate' ? 'ablated' : 'edited';
      const beforeMod = new Map<string, MoEExpertStatus | undefined>([[expIdKey, modifiedExperts.get(expIdKey)]]);
      const afterMod = new Map<string, MoEExpertStatus | undefined>([[expIdKey, nextStatus]]);

      const diff = await computeExpertBinaryDiff(
        layer,
        expertIndex,
        nextStatus,
        nextSliceMap,
        layerBinaryOverrides,
        rawOverlays,
      );

      const beforeDiffs = new Map<string, unknown>([[expIdKey, expertBinaryDiffs.get(expIdKey)]]);
      const afterDiffs = new Map<string, unknown>([[expIdKey, diff]]);

      setExpertSliceOverlays(nextSliceMap);
      setModifiedExperts((prev) => new Map(prev).set(expIdKey, nextStatus));
      setExpertBinaryDiffs((prev) => new Map(prev).set(expIdKey, diff));
      setLastMoeWmapValidation(null);
      setHydrationRevision((r) => r + 1);

      pushJournal({
        tensorName: primaryTensorName,
        editMode: 'moe_edit',
        summary: `MoE L${layerIndex}·E${expertIndex} [${projections.join(',')}]: ${lastSummary}`,
        affectedCount: Math.max(1, totalAffected),
        maxAbsDelta: maxDelta,
        hasNonFinite: anyNonFinite,
        beforeExpertSlices: beforeSlices,
        afterExpertSlices: afterSlices,
        beforeModifiedExperts: beforeMod,
        afterModifiedExperts: afterMod,
        beforeExpertBinaryDiffs: beforeDiffs,
        afterExpertBinaryDiffs: afterDiffs,
        quantCertificates: editCerts.length > 0 ? editCerts : undefined,
        quantCertificateSummary: summarizeQuantCertificates(editCerts),
        patchRecords: editPatchRecords,
      });

      showToast(
        anyNonFinite ? 'warn' : 'success',
        `Updated L${layerIndex} · E${expertIndex} (${projections.join(', ')}): ${lastSummary} · Δ${diff.byteDiffPct.toFixed(1)}% bytes`,
      );
    },
    [model, moeArchitecture, expertSliceOverlays, layerBinaryOverrides, rawOverlays, modifiedExperts, expertBinaryDiffs, registerPatches, pushJournal, showToast],
  );

  const copyMoeExpertBinary = useCallback(
    async (layerIndex: number, expertIndex: number) => {
      if (!moeArchitecture) return null;
      const { captureSingleExpertClipboard } = await loadMoeEngine();
      const payload = await captureSingleExpertClipboard(
        moeArchitecture,
        layerIndex,
        expertIndex,
        expertSliceOverlays,
        layerBinaryOverrides,
        rawOverlays,
      );
      setMoeClipboard(payload);
      showToast(
        'success',
        `Copied binary expert L${layerIndex}·E${expertIndex} from ${payload.sourceModelFileName} (${(payload.totalBytes / (1024 * 1024)).toFixed(2)} MB · SHA ${payload.fingerprintSha256.slice(0, 8)})`,
      );
      return payload;
    },
    [moeArchitecture, expertSliceOverlays, layerBinaryOverrides, rawOverlays, showToast],
  );

  const copyMoeLayerBinary = useCallback(
    async (layerIndex: number) => {
      if (!moeArchitecture) return null;
      const { captureFullLayerClipboard } = await loadMoeEngine();
      const payload = await captureFullLayerClipboard(
        moeArchitecture,
        layerIndex,
        expertSliceOverlays,
        layerBinaryOverrides,
        rawOverlays,
      );
      setMoeClipboard(payload);
      showToast(
        'success',
        `Copied full MoE layer blk.${layerIndex} (${payload.expertCount} experts) from ${payload.sourceModelFileName} · SHA ${payload.fingerprintSha256.slice(0, 8)}`,
      );
      return payload;
    },
    [moeArchitecture, expertSliceOverlays, layerBinaryOverrides, rawOverlays, showToast],
  );

  const pasteMoeClipboard = useCallback(
    async (
      targetLayerIndex: number,
      targetExpertIndex: number,
      options?: {
        projections?: MoEProjectionKey[];
        blendAlpha?: number;
        targetExpertEnd?: number;
      },
    ) => {
      if (!model || !moeArchitecture || !moeClipboard || model.isReadOnly) return;
      const targetLayer = moeArchitecture.layers.find((l) => l.layerIndex === targetLayerIndex);
      if (!targetLayer) {
        showToast('error', `Target MoE layer blk.${targetLayerIndex} does not exist in ${model.fileName}.`);
        return;
      }

      const [
        {
          resolveMoEProjectionTensor,
          buildCompositeSegmentsWithExpertPatches,
          computeExpertBinaryDiff,
          readExpertProjectionBytes,
          adaptOrSpliceExpertBytes,
        },
        { computeCompositeSegmentsDigest, makeHashOnlyPatchRecord, makePatchRecord },
      ] = await Promise.all([loadMoeEngine(), loadPatchAlgebra()]);

      const projections: MoEProjectionKey[] = options?.projections ?? ['gate', 'up', 'down', 'router'];
      const blendAlpha = options?.blendAlpha ?? 1.0;

      if (moeClipboard.kind === 'full_layer' && moeClipboard.layerSources) {
        const beforeLayerOvers = new Map<string, CompositeByteSegment[] | undefined>();
        const afterLayerOvers = new Map<string, CompositeByteSegment[] | undefined>();
        const nextLayerOvers = new Map(layerBinaryOverrides);
        const beforeSlices = new Map<string, Uint8Array | undefined>();
        const afterSlices = new Map<string, Uint8Array | undefined>();
        const nextSlices = new Map(expertSliceOverlays);
        const beforeMod = new Map<string, MoEExpertStatus | undefined>();
        const afterMod = new Map<string, MoEExpertStatus | undefined>();
        const nextMod = new Map(modifiedExperts);

        let pastedProjCount = 0;
        let primaryTensorName = `blk.${targetLayerIndex}.ffn_gate_exps.weight`;
        const layerPatchRecords: PatchRecord[] = [];

        for (const proj of projections) {
          const srcRef = moeClipboard.layerSources[proj];
          const targetRes = resolveMoEProjectionTensor(targetLayer, proj, 0);
          if (!srcRef || !targetRes || !targetRes.isPacked) continue;
          const targetTensor = targetRes.tensor;
          primaryTensorName = targetTensor.name;

          if (
            srcRef.dtype.toUpperCase() === targetTensor.dtype.toUpperCase() &&
            srcRef.byteLength === targetTensor.byteLength
          ) {
            // Zero-RAM exact binary layer transplant preserving any composite overrides or sparse edits from source!
            const baseSegs: CompositeByteSegment[] = srcRef.compositeSegments
              ? srcRef.compositeSegments.map((seg) =>
                  seg.kind === 'bytes' ? { kind: 'bytes', bytes: new Uint8Array(seg.bytes) } : { ...seg },
                )
              : srcRef.rawBytes
                ? [{ kind: 'bytes', bytes: srcRef.rawBytes }]
                : srcRef.source
                  ? [{ kind: 'slice', source: srcRef.source, start: srcRef.byteOffset, length: srcRef.byteLength }]
                  : [{ kind: 'zeros', length: srcRef.byteLength }];

            const priorSegs: CompositeByteSegment[] =
              layerBinaryOverrides.get(targetTensor.name) ??
              (rawOverlays.get(targetTensor.name)
                ? [{ kind: 'bytes', bytes: rawOverlays.get(targetTensor.name)! }]
                : targetTensor.rawBytes
                  ? [{ kind: 'bytes', bytes: targetTensor.rawBytes }]
                  : targetTensor.source
                    ? [
                        {
                          kind: 'slice',
                          source: targetTensor.source,
                          start: targetTensor.byteOffset,
                          length: targetTensor.byteLength,
                        },
                      ]
                    : [{ kind: 'zeros', length: targetTensor.byteLength }]);

            beforeLayerOvers.set(targetTensor.name, layerBinaryOverrides.get(targetTensor.name));
            afterLayerOvers.set(targetTensor.name, baseSegs);
            nextLayerOvers.set(targetTensor.name, baseSegs);

            // Clear stale target sparse slices for this tensor and copy over any source sparse edits
            for (const key of Array.from(nextSlices.keys())) {
              const parsed = parseExpertSliceKey(key);
              if (parsed && parsed.tensorName === targetTensor.name) {
                beforeSlices.set(key, nextSlices.get(key));
                afterSlices.set(key, undefined);
                nextSlices.delete(key);
              }
            }
            if (srcRef.sparseExpertOverrides) {
              for (const [eIdx, bytes] of srcRef.sparseExpertOverrides.entries()) {
                const key = makeExpertSliceKey(targetTensor.name, eIdx);
                if (!beforeSlices.has(key)) beforeSlices.set(key, expertSliceOverlays.get(key));
                const copy = new Uint8Array(bytes);
                afterSlices.set(key, copy);
                nextSlices.set(key, copy);
              }
            }

            // Streaming, zero-RAM segmentation-invariant hash-only patch record for full-layer gating.
            const effectiveAfterSegs =
              buildCompositeSegmentsWithExpertPatches(targetTensor, nextSlices, nextLayerOvers) ?? baseSegs;
            const [beforeDigest, afterDigest] = await Promise.all([
              computeCompositeSegmentsDigest(priorSegs),
              computeCompositeSegmentsDigest(effectiveAfterSegs),
            ]);
            layerPatchRecords.push(
              makeHashOnlyPatchRecord(
                `patch_layer_paste_L${targetLayerIndex}_${proj}_${seqRef.current}`,
                targetTensor.name,
                0,
                targetTensor.byteLength,
                afterDigest,
                beforeDigest,
                [`layer:${targetLayerIndex}`],
              ),
            );
            pastedProjCount++;
          }
        }

        if (pastedProjCount === 0) {
          showToast(
            'warn',
            `Full-layer binary paste requires matching tensor shapes & dtype (${moeClipboard.dtype}). Copy a single expert to auto-adapt across different shapes/dtypes.`,
          );
          return;
        }
        if (!registerPatches(layerPatchRecords)) return;

        const sampleDiff = await computeExpertBinaryDiff(
          targetLayer,
          0,
          'pasted',
          nextSlices,
          nextLayerOvers,
          rawOverlays,
        );
        const nextDiffs = new Map(expertBinaryDiffs);
        for (let e = 0; e < targetLayer.expertCount; e++) {
          const eid = makeExpertIdKey(targetLayerIndex, e);
          beforeMod.set(eid, modifiedExperts.get(eid));
          afterMod.set(eid, 'pasted');
          nextMod.set(eid, 'pasted');
          nextDiffs.set(eid, {
            ...sampleDiff,
            layerIndex: targetLayerIndex,
            expertIndex: e,
            origin: 'pasted',
          });
        }

        const transferRecord: MoETransferProvenance = {
          id: `tr_layer_${Date.now()}_${seqRef.current}`,
          kind: 'full_layer_copy',
          sourceModelFileName: moeClipboard.sourceModelFileName,
          sourceArch: moeClipboard.sourceArch,
          sourceLayerIndex: moeClipboard.sourceLayerIndex,
          targetLayerIndex,
          alignmentMethod: 'exact_binary',
          blendAlpha: 1.0,
          projections,
          byteLength: moeClipboard.totalBytes,
          sha256: moeClipboard.fingerprintSha256,
          validated: true,
          recordedAt: Date.now(),
        };

        const beforeDiffs = new Map<string, unknown>();
        const afterDiffs = new Map<string, unknown>();
        for (let e = 0; e < targetLayer.expertCount; e++) {
          const eid = makeExpertIdKey(targetLayerIndex, e);
          beforeDiffs.set(eid, expertBinaryDiffs.get(eid));
          afterDiffs.set(eid, nextDiffs.get(eid));
        }
        const beforeTransfers = [...moeTransfers];
        const afterTransfers = [transferRecord, ...moeTransfers];

        setLayerBinaryOverrides(nextLayerOvers);
        setExpertSliceOverlays(nextSlices);
        setModifiedExperts(nextMod);
        setExpertBinaryDiffs(nextDiffs);
        setMoeTransfers(afterTransfers);
        setLastMoeWmapValidation(null);
        setHydrationRevision((r) => r + 1);

        pushJournal({
          tensorName: primaryTensorName,
          editMode: 'moe_paste',
          summary: `Pasted full binary MoE layer blk.${moeClipboard.sourceLayerIndex} (${moeClipboard.sourceModelFileName}) → blk.${targetLayerIndex} (${pastedProjCount} projections · ${targetLayer.expertCount} experts)`,
          affectedCount: targetLayer.expertCount,
          maxAbsDelta: 1.0,
          hasNonFinite: false,
          beforeExpertSlices: beforeSlices,
          afterExpertSlices: afterSlices,
          beforeLayerOverrides: beforeLayerOvers,
          afterLayerOverrides: afterLayerOvers,
          beforeModifiedExperts: beforeMod,
          afterModifiedExperts: afterMod,
          beforeExpertBinaryDiffs: beforeDiffs,
          afterExpertBinaryDiffs: afterDiffs,
          beforeMoeTransfers: beforeTransfers,
          afterMoeTransfers: afterTransfers,
          patchRecords: layerPatchRecords,
        });

        showToast(
          'success',
          `Transplanted full binary layer blk.${moeClipboard.sourceLayerIndex} → blk.${targetLayerIndex} (${targetLayer.expertCount} experts · zero-loss binary)`,
        );
        return;
      }

      // Single-expert binary paste (supports single slot OR range E_start..E_end!)
      if (!moeClipboard.slices) return;
      const startE = Math.max(0, Math.min(targetLayer.expertCount - 1, targetExpertIndex));
      const endE = Math.max(
        startE,
        Math.min(targetLayer.expertCount - 1, options?.targetExpertEnd ?? startE),
      );

      const beforeSlices = new Map<string, Uint8Array | undefined>();
      const afterSlices = new Map<string, Uint8Array | undefined>();
      const nextSlices = new Map(expertSliceOverlays);
      const beforeMod = new Map<string, MoEExpertStatus | undefined>();
      const afterMod = new Map<string, MoEExpertStatus | undefined>();
      const nextMod = new Map(modifiedExperts);
      const nextDiffs = new Map(expertBinaryDiffs);

      let totalAffected = 0;
      let maxDelta = 0;
      let pastedTotalBytes = 0;
      const pastePatchRecords: PatchRecord[] = [];
      const pasteCerts: BlockQuantCertificate[] = [];
      let pasteModeLabel: 'exact_binary' | 'blended' | 'adapted_requant' = 'exact_binary';
      let primaryTensorName = `blk.${targetLayerIndex}.ffn_gate_exps.weight`;

      for (let eIdx = startE; eIdx <= endE; eIdx++) {
        let touchedAny = false;
        for (const proj of projections) {
          const srcSlice = moeClipboard.slices[proj];
          if (!srcSlice) continue;
          const existing = await readExpertProjectionBytes(
            targetLayer,
            proj,
            eIdx,
            expertSliceOverlays,
            layerBinaryOverrides,
            rawOverlays,
          );
          if (!existing) continue;
          primaryTensorName = existing.tensor.name;

          const spliced = adaptOrSpliceExpertBytes(
            srcSlice,
            existing.tensor.dtype,
            existing.sliceShape,
            existing.rawBytes,
            blendAlpha,
          );
          if (spliced.certificates?.length) {
            pasteCerts.push(...spliced.certificates);
          }
          const sliceKey = makeExpertSliceKey(existing.tensor.name, eIdx);
          if (!beforeSlices.has(sliceKey)) beforeSlices.set(sliceKey, expertSliceOverlays.get(sliceKey));
          afterSlices.set(sliceKey, spliced.nextBytes);
          nextSlices.set(sliceKey, spliced.nextBytes);
          pastePatchRecords.push(
            makePatchRecord(
              `patch_paste_L${targetLayerIndex}_E${eIdx}_${proj}_${seqRef.current}`,
              existing.tensor.name,
              existing.relativeByteOffset,
              spliced.nextBytes,
              existing.rawBytes,
              [`expert:${targetLayerIndex}:${eIdx}`],
            ),
          );
          pastedTotalBytes += spliced.nextBytes.byteLength;

          totalAffected += spliced.affectedCount;
          if (spliced.maxAbsDelta > maxDelta) maxDelta = spliced.maxAbsDelta;
          if (spliced.mode !== 'exact_binary') pasteModeLabel = spliced.mode;
          touchedAny = true;
        }
        if (touchedAny) {
          const eid = makeExpertIdKey(targetLayerIndex, eIdx);
          beforeMod.set(eid, modifiedExperts.get(eid));
          afterMod.set(eid, 'pasted');
          nextMod.set(eid, 'pasted');
          const diff = await computeExpertBinaryDiff(
            targetLayer,
            eIdx,
            'pasted',
            nextSlices,
            layerBinaryOverrides,
            rawOverlays,
          );
          nextDiffs.set(eid, diff);
        }
      }

      if (afterSlices.size === 0) return;
      // Derived ledger gate: abort before any state setters below on a byte conflict.
      if (!registerPatches(pastePatchRecords)) return;

      const transferRecord: MoETransferProvenance = {
        id: `tr_exp_${Date.now()}_${seqRef.current}`,
        kind: 'single_expert_paste',
        sourceModelFileName: moeClipboard.sourceModelFileName,
        sourceArch: moeClipboard.sourceArch,
        sourceLayerIndex: moeClipboard.sourceLayerIndex,
        sourceSlotIndex: moeClipboard.sourceExpertIndex ?? 0,
        targetLayerIndex,
        targetExpertIndex: startE,
        targetExpertEnd: endE > startE ? endE : undefined,
        alignmentMethod: pasteModeLabel,
        blendAlpha,
        projections,
        byteLength: Math.max(1, pastedTotalBytes),
        sha256: moeClipboard.fingerprintSha256,
        validated: true,
        recordedAt: Date.now(),
      };

      const beforeDiffs = new Map<string, unknown>();
      const afterDiffs = new Map<string, unknown>();
      for (const eid of afterMod.keys()) {
        beforeDiffs.set(eid, expertBinaryDiffs.get(eid));
        afterDiffs.set(eid, nextDiffs.get(eid));
      }
      const beforeTransfers = [...moeTransfers];
      const afterTransfers = [transferRecord, ...moeTransfers];

      setExpertSliceOverlays(nextSlices);
      setModifiedExperts(nextMod);
      setExpertBinaryDiffs(nextDiffs);
      setMoeTransfers(afterTransfers);
      setLastMoeWmapValidation(null);
      setHydrationRevision((r) => r + 1);

      const targetRangeStr = startE === endE ? `L${targetLayerIndex}·E${startE}` : `L${targetLayerIndex}·E${startE}–E${endE}`;
      const modeDesc =
        pasteModeLabel === 'exact_binary'
          ? 'exact zero-loss binary'
          : pasteModeLabel === 'blended'
            ? `blended α=${blendAlpha.toFixed(2)}`
            : `adapted → ${targetLayer.dtype}`;

      pushJournal({
        tensorName: primaryTensorName,
        editMode: 'moe_paste',
        summary: `Pasted L${moeClipboard.sourceLayerIndex}·E${moeClipboard.sourceExpertIndex ?? 0} (${moeClipboard.sourceModelFileName}) → ${targetRangeStr} [${projections.join(',')}] (${modeDesc})`,
        affectedCount: Math.max(1, totalAffected),
        maxAbsDelta: maxDelta,
        hasNonFinite: false,
        beforeExpertSlices: beforeSlices,
        afterExpertSlices: afterSlices,
        beforeModifiedExperts: beforeMod,
        afterModifiedExperts: afterMod,
        beforeExpertBinaryDiffs: beforeDiffs,
        afterExpertBinaryDiffs: afterDiffs,
        beforeMoeTransfers: beforeTransfers,
        afterMoeTransfers: afterTransfers,
        quantCertificates: pasteCerts.length > 0 ? pasteCerts : undefined,
        quantCertificateSummary: summarizeQuantCertificates(pasteCerts),
        patchRecords: pastePatchRecords,
      });

      showToast(
        'success',
        `Pasted expert binary into ${targetRangeStr} (${modeDesc})`,
      );
    },
    [model, moeArchitecture, moeClipboard, expertSliceOverlays, layerBinaryOverrides, rawOverlays, modifiedExperts, expertBinaryDiffs, moeTransfers, pushJournal, showToast, registerPatches],
  );

  // ---- Cross-Architecture Specific-Expert Mixer (Inkling Dense SwiGLU <-> Qwen MoE, No MergeKit) ----
  const getOrLoadDonorModel = useCallback(
    async (donorDemoId: StrategyDonorId): Promise<UnifiedModel> => {
      if (donorDemoId === 'custom_donor') {
        if (compareModel) return compareModel;
        throw new Error('No custom donor model is attached yet. Open a local model in Compare/Diff or load a donor file first.');
      }
      const cached = donorModelCacheRef.current.get(donorDemoId);
      if (cached) return cached;
      const loaded = await loadDemoModel(donorDemoId);
      donorModelCacheRef.current.set(donorDemoId, loaded);
      return loaded;
    },
    [compareModel],
  );

  const loadCrossArchDonorSummary = useCallback(
    async (donorDemoId: StrategyDonorId): Promise<CrossArchDonorSummary | null> => {
      const [donor, { inspectCrossArchDonorModel }] = await Promise.all([
        getOrLoadDonorModel(donorDemoId),
        loadMoeEngine(),
      ]);
      return inspectCrossArchDonorModel(donor);
    },
    [getOrLoadDonorModel],
  );

  const getLatestCrossArchSnapshot = useCallback(
    (): CrossArchLiveOverlaySnapshot => ({
      expertSliceOverlays: expertSliceOverlaysRef.current,
      layerBinaryOverrides: layerBinaryOverridesRef.current,
      rawOverlays: rawOverlaysRef.current,
      modifiedExperts: modifiedExpertsRef.current,
      expertBinaryDiffs: expertBinaryDiffsRef.current,
      moeTransfers: moeTransfersRef.current,
      byotTelemetry: byotTelemetryRef.current,
      activationSeq: activationSeqRef.current,
    }),
    [],
  );

  const mixCrossArchExpert = useCallback(
    async (options: {
      donorDemoId?: StrategyDonorId;
      donorModelOverride?: UnifiedModel;
      donorLayerIndex: number;
      donorSlotIndex: number;
      targetLayerIndex: number;
      targetExpertIndex: number;
      alignmentMethod: CrossArchAlignmentMethod;
      blendAlpha: number;
      tiesTrimPercent?: number;
      routerCalibration?: CrossArchRouterCalibrationInput;
    }) => {
      if (!model || !moeArchitecture || model.isReadOnly) return null;
      const targetLayer = moeArchitecture.layers.find((l) => l.layerIndex === options.targetLayerIndex);
      if (!targetLayer) {
        showToast('error', `Target MoE layer blk.${options.targetLayerIndex} does not exist.`);
        return null;
      }

      return runAsyncCrossArchMix({
        targetModel: model,
        targetLayer,
        options,
        loadDonorModel: getOrLoadDonorModel,
        getLatestState: getLatestCrossArchSnapshot,
        getTensorRevision: (tensorName) => tensorRevisionsRef.current.get(tensorName),
        bumpTensorRevision: (tensorName) => tensorRevisionsRef.current.bump(tensorName),
        getSeq: () => seqRef.current,
        setExpertSliceOverlays: (next) => {
          expertSliceOverlaysRef.current = next;
          setExpertSliceOverlays(next);
        },
        setModifiedExperts,
        setExpertBinaryDiffs,
        setMoeTransfers: (next) => {
          moeTransfersRef.current = next;
          setMoeTransfers(next);
        },
        setLastMoeWmapValidation,
        setHydrationRevision,
        pushJournal,
        showToast,
      });
    },
    [
      model,
      moeArchitecture,
      getOrLoadDonorModel,
      getLatestCrossArchSnapshot,
      pushJournal,
      showToast,
    ],
  );

  // ---- Expert Evaluator (KL-Divergence) & Structural Compatibility Checker ----
  const evaluateMoeLayerKL = useCallback(
    async (
      layerIndex: number,
      baselineId: 'self_base' | StrategyDonorId,
    ): Promise<LayerKLEvaluationReport | null> => {
      if (!model || !moeArchitecture) return null;
      if (klEvalAbortRef.current) klEvalAbortRef.current.abort();
      const controller = new AbortController();
      klEvalAbortRef.current = controller;
      try {
        const [baselineModel, { evaluateLayerExpertsKL }] = await Promise.all([
          baselineId === 'self_base' ? Promise.resolve(null) : getOrLoadDonorModel(baselineId),
          loadExpertEvaluator(),
        ]);
        if (controller.signal.aborted) return null;
        const fixtureLabel =
          baselineId === 'self_base'
            ? `${model.fileName} (Original Untouched Base)`
            : (DEMO_FIXTURES.find((f) => f.id === baselineId)?.label ?? baselineModel?.fileName ?? baselineId);

        return await evaluateLayerExpertsKL({
          activeModel: model,
          moeArch: moeArchitecture,
          layerIndex,
          baselineModel,
          baselineLabel: fixtureLabel,
          modifiedExperts,
          expertSliceOverlays,
          layerBinaryOverrides,
          rawOverlays,
          signal: controller.signal,
        });
      } finally {
        if (klEvalAbortRef.current === controller) {
          klEvalAbortRef.current = null;
        }
      }
    },
    [
      model,
      moeArchitecture,
      getOrLoadDonorModel,
      modifiedExperts,
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
    ],
  );

  const checkMoeStructuralCompatibility = useCallback(
    async (
      compareDemoId: StrategyDonorId,
    ): Promise<ModelStructuralCompatibilityReport | null> => {
      if (!model) return null;
      const [compareTarget, { evaluateModelStructuralCompatibility }] = await Promise.all([
        getOrLoadDonorModel(compareDemoId),
        loadExpertEvaluator(),
      ]);
      return evaluateModelStructuralCompatibility(model, compareTarget);
    },
    [model, getOrLoadDonorModel],
  );

  const evaluateMoeCrossLayerKLTrend = useCallback(
    async (
      baselineId: 'self_base' | StrategyDonorId,
    ): Promise<CrossLayerKLTrendReport | null> => {
      if (!model || !moeArchitecture) return null;
      const [baselineModel, { evaluateCrossLayerKLTrend }] = await Promise.all([
        baselineId === 'self_base' ? Promise.resolve(null) : getOrLoadDonorModel(baselineId),
        loadExpertEvaluator(),
      ]);
      const fixtureLabel =
        baselineId === 'self_base'
          ? `${model.fileName} (Original Untouched Base)`
          : (DEMO_FIXTURES.find((f) => f.id === baselineId)?.label ?? baselineModel?.fileName ?? baselineId);

      return evaluateCrossLayerKLTrend({
        activeModel: model,
        moeArch: moeArchitecture,
        baselineModel,
        baselineLabel: fixtureLabel,
        samplePerLayer: 8,
        modifiedExperts,
        expertSliceOverlays,
        layerBinaryOverrides,
        rawOverlays,
      });
    },
    [
      model,
      moeArchitecture,
      getOrLoadDonorModel,
      modifiedExperts,
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
    ],
  );

  const generateMoeSwapConfidence = useCallback(
    async (
      compareDemoId: StrategyDonorId,
      options?: {
        structuralReport?: ModelStructuralCompatibilityReport;
        targetLayerIndex?: number;
        compareLayerIndex?: number;
      },
    ): Promise<SwapConfidenceReport | null> => {
      if (!model) return null;
      const [compareTarget, { generateSwapConfidenceReport }] = await Promise.all([
        getOrLoadDonorModel(compareDemoId),
        loadExpertEvaluator(),
      ]);
      return generateSwapConfidenceReport({
        activeModel: model,
        compareModel: compareTarget,
        structuralReport: options?.structuralReport,
        targetLayerIndex: options?.targetLayerIndex,
        compareLayerIndex: options?.compareLayerIndex,
      });
    },
    [model, getOrLoadDonorModel],
  );

  const inspectMoeExpertDeepHealth = useCallback(
    async (layerIndex: number, expertIndex: number): Promise<ExpertSpectralScan | null> => {
      if (!moeArchitecture) return null;
      const { inspectExpertDeepHealth } = await loadMoeHealthEngine();
      return inspectExpertDeepHealth({
        arch: moeArchitecture,
        layerIndex,
        expertIndex,
        status: modifiedExperts.get(makeExpertIdKey(layerIndex, expertIndex)),
        expertSliceOverlays,
        layerBinaryOverrides,
        rawOverlays,
      });
    },
    [moeArchitecture, modifiedExperts, expertSliceOverlays, layerBinaryOverrides, rawOverlays],
  );

  const scanMoeLayerDeepHealth = useCallback(
    async (
      layerIndex: number,
      onProgress?: (completed: number, total: number) => void,
    ): Promise<LayerDeepScanReport | null> => {
      if (!moeArchitecture || !moeHealthReport) return null;
      if (deepHealthAbortRef.current) deepHealthAbortRef.current.abort();
      const controller = new AbortController();
      deepHealthAbortRef.current = controller;
      try {
        const { scanLayerExpertsDeepHealth } = await loadMoeHealthEngine();
        if (controller.signal.aborted) return null;
        return await scanLayerExpertsDeepHealth({
          arch: moeArchitecture,
          healthReport: moeHealthReport,
          layerIndex,
          maxExperts: model?.formatVersion === 'SafeTensors · Live HF' ? 8 : 12,
          modifiedExperts,
          expertSliceOverlays,
          layerBinaryOverrides,
          rawOverlays,
          onProgress,
          signal: controller.signal,
        });
      } finally {
        if (deepHealthAbortRef.current === controller) {
          deepHealthAbortRef.current = null;
        }
      }
    },
    [
      model?.formatVersion,
      moeArchitecture,
      moeHealthReport,
      modifiedExperts,
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
    ],
  );

  // ---- Layer Alignment Map & Custom Expert Strategy Batch Executor (No MergeKit) ----
  const buildMoeLayerAlignmentMap = useCallback(
    async (donorDemoId: StrategyDonorId): Promise<ModelLayerAlignmentMap | null> => {
      if (!model) return null;
      const [donorModel, { buildLayerAlignmentMap }] = await Promise.all([
        getOrLoadDonorModel(donorDemoId),
        loadExpertStrategy(),
      ]);
      return buildLayerAlignmentMap(model, donorModel);
    },
    [model, getOrLoadDonorModel],
  );

  const evaluateMoeAlignedLayerExperts = useCallback(
    async (
      donorDemoId: StrategyDonorId,
      activeLayerIndex: number,
      donorLayerIndex: number,
    ): Promise<AlignedExpertCandidate[]> => {
      if (!moeArchitecture) return [];
      const [donorModel, { evaluateAlignedLayerExperts }] = await Promise.all([
        getOrLoadDonorModel(donorDemoId),
        loadExpertStrategy(),
      ]);
      return evaluateAlignedLayerExperts({
        moeArch: moeArchitecture,
        donorModel,
        activeLayerIndex,
        donorLayerIndex,
        healthReport: moeHealthReport,
        modifiedExperts,
      });
    },
    [moeArchitecture, getOrLoadDonorModel, moeHealthReport, modifiedExperts],
  );

  // ---- Comparative Expert Profile (Overlay Dual-Model SwiGLU Activations & Thresholds) ----
  const compareMoeExpertProfiles = useCallback(
    async (options: {
      activeLayerIndex: number;
      activeExpertIndex: number;
      donorDemoId: StrategyDonorId;
      donorLayerIndex: number;
      donorSlotIndex: number;
    }): Promise<ComparativeExpertProfileReport | null> => {
      if (!model || !moeArchitecture) return null;
      const [donorModel, { computeComparativeExpertProfile }] = await Promise.all([
        options.donorDemoId === activeDemoId ? Promise.resolve(model) : getOrLoadDonorModel(options.donorDemoId),
        loadExpertProfile(),
      ]);
      return computeComparativeExpertProfile({
        activeModel: model,
        moeArch: moeArchitecture,
        activeLayerIndex: options.activeLayerIndex,
        activeExpertIndex: options.activeExpertIndex,
        donorModel,
        donorLayerIndex: options.donorLayerIndex,
        donorSlotIndex: options.donorSlotIndex,
        expertSliceOverlays,
        layerBinaryOverrides,
        rawOverlays,
        modifiedExperts,
      });
    },
    [
      model,
      activeDemoId,
      moeArchitecture,
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
      modifiedExperts,
      getOrLoadDonorModel,
    ],
  );

  const findBestProfileDonorSlot = useCallback(
    async (options: {
      activeLayerIndex: number;
      activeExpertIndex: number;
      donorDemoId: StrategyDonorId;
      donorLayerIndex: number;
    }) => {
      if (!model || !moeArchitecture) return null;
      const [donorModel, { findBestMatchingDonorSlot }] = await Promise.all([
        options.donorDemoId === activeDemoId ? Promise.resolve(model) : getOrLoadDonorModel(options.donorDemoId),
        loadExpertProfile(),
      ]);
      return findBestMatchingDonorSlot({
        activeModel: model,
        moeArch: moeArchitecture,
        activeLayerIndex: options.activeLayerIndex,
        activeExpertIndex: options.activeExpertIndex,
        donorModel,
        donorLayerIndex: options.donorLayerIndex,
        expertSliceOverlays,
        layerBinaryOverrides,
        rawOverlays,
      });
    },
    [
      model,
      activeDemoId,
      moeArchitecture,
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
      getOrLoadDonorModel,
    ],
  );

  const executeMoeExpertStrategy = useCallback(
    async (
      plan: CompiledExpertStrategyPlan,
      options?: ExecuteMoeStrategyOptions,
    ): Promise<{ executedCount: number; totalBytes: number; layersTouched: number[] } | null> => {
      if (!model || !moeArchitecture || model.isReadOnly) return null;
      return executeBatchCrossArchTransplant({
        options,
        targetModel: model,
        moeArchitecture,
        plan,
        loadDonorModel: getOrLoadDonorModel,
        getLatestState: getLatestCrossArchSnapshot,
        getTensorRevision: (tensorName) => tensorRevisionsRef.current.get(tensorName),
        bumpTensorRevision: (tensorName) => tensorRevisionsRef.current.bump(tensorName),
        getSeq: () => seqRef.current,
        setExpertSliceOverlays: (next) => {
          expertSliceOverlaysRef.current = next;
          setExpertSliceOverlays(next);
        },
        setModifiedExperts: (next) => {
          modifiedExpertsRef.current = next;
          setModifiedExperts(next);
        },
        setExpertBinaryDiffs: (next) => {
          expertBinaryDiffsRef.current = next;
          setExpertBinaryDiffs(next);
        },
        setMoeTransfers: (next) => {
          moeTransfersRef.current = next;
          setMoeTransfers(next);
        },
        setLastMoeWmapValidation,
        setHydrationRevision,
        pushJournal,
        showToast,
      });
    },
    [
      model,
      moeArchitecture,
      getOrLoadDonorModel,
      getLatestCrossArchSnapshot,
      pushJournal,
      showToast,
    ],
  );

  // ---- Validate & Export MoE .wmap v2 (with cross-model copied layers & binary patch validation) ----
  const validateMoePatches = useCallback(async (): Promise<MoEWmapValidationReport | null> => {
    if (!model || !moeArchitecture) return null;
    const { validateMoECrossModelPatches } = await loadWmapCodec();
    const report = await validateMoECrossModelPatches(
      model,
      moeArchitecture,
      expertSliceOverlays,
      layerBinaryOverrides,
      moeTransfers,
    );
    setLastMoeWmapValidation(report);
    return report;
  }, [model, moeArchitecture, expertSliceOverlays, layerBinaryOverrides, moeTransfers]);

  const exportMoeWmap = useCallback(async () => {
    if (!model || !moeArchitecture) {
      throw new Error('No active MoE checkpoint loaded.');
    }
    const { recordMoEWmap } = await loadWmapCodec();
    const bundle = await recordMoEWmap({
      model,
      moeArchitecture,
      modifiedExperts,
      expertBinaryDiffs,
      expertSliceOverlays,
      layerBinaryOverrides,
      transfers: moeTransfers,
      healthReport: moeHealthReport,
    });
    setLastMoeWmapValidation(bundle.validation);
    showToast(
      'success',
      `Validated & packed ${bundle.fileName} (${bundle.patchCount} binary patches · ${bundle.validation.checkedCopiedLayers} copied layers · ${(bundle.bytes.byteLength / 1024).toFixed(1)} KB)`,
    );
    return bundle;
  }, [
    model,
    moeArchitecture,
    modifiedExperts,
    expertBinaryDiffs,
    expertSliceOverlays,
    layerBinaryOverrides,
    moeTransfers,
    moeHealthReport,
    showToast,
  ]);

  const revertMoeExpert = useCallback(
    (layerIndex: number, expertIndex: number) => {
      if (!moeArchitecture) return;
      const moeEngine = getLoadedMoeEngine();
      if (!moeEngine) return;
      const layer = moeArchitecture.layers.find((l) => l.layerIndex === layerIndex);
      if (!layer) return;

      const beforeExpertSlices = new Map<string, Uint8Array | undefined>();
      const afterExpertSlices = new Map<string, Uint8Array | undefined>();
      let removedBytes = 0;
      for (const proj of ['gate', 'up', 'down', 'router'] as MoEProjectionKey[]) {
        const res = moeEngine.resolveMoEProjectionTensor(layer, proj, expertIndex);
        if (!res) continue;
        const key = makeExpertSliceKey(res.tensor.name, expertIndex);
        const existing = expertSliceOverlays.get(key);
        if (existing !== undefined) {
          beforeExpertSlices.set(key, existing);
          afterExpertSlices.set(key, undefined);
          removedBytes += existing.byteLength;
        }
      }
      const eid = makeExpertIdKey(layerIndex, expertIndex);
      const prevMod = modifiedExperts.get(eid);
      const prevDiff = expertBinaryDiffs.get(eid);
      if (beforeExpertSlices.size > 0 || prevMod !== undefined || prevDiff !== undefined) {
        const summary = `Reverted edits on L${layerIndex} · E${expertIndex}`;
        setExpertSliceOverlays((prev) => applyOverlayMapPatch(prev, afterExpertSlices));
        setModifiedExperts((prev) => applyOverlayTransition(prev, eid, undefined));
        setExpertBinaryDiffs((prev) => applyOverlayTransition(prev, eid, undefined));

        const revertEntry = pushJournal({
          tensorName: `blk.${layerIndex}.E${expertIndex}`,
          editMode: 'revert_moe_expert',
          summary,
          affectedCount: Math.max(1, removedBytes || beforeExpertSlices.size),
          maxAbsDelta: 0,
          hasNonFinite: false,
          beforeExpertSlices: beforeExpertSlices.size > 0 ? beforeExpertSlices : undefined,
          afterExpertSlices: afterExpertSlices.size > 0 ? afterExpertSlices : undefined,
          beforeModifiedExperts: prevMod !== undefined ? new Map([[eid, prevMod]]) : undefined,
          afterModifiedExperts: prevMod !== undefined ? new Map([[eid, undefined]]) : undefined,
          beforeExpertBinaryDiffs: prevDiff !== undefined ? new Map([[eid, prevDiff]]) : undefined,
          afterExpertBinaryDiffs: prevDiff !== undefined ? new Map([[eid, undefined]]) : undefined,
          revertedSemanticDeps: [`expert:${layerIndex}:${expertIndex}`],
        });
        tensorRevisionsRef.current.bumpAll();
        syncPatchLedger([revertEntry, ...journal]);

        setLastMoeWmapValidation(null);
        setHydrationRevision((r) => r + 1);
        showToast('info', summary);
      }
    },
    [moeArchitecture, expertSliceOverlays, modifiedExperts, expertBinaryDiffs, journal, pushJournal, showToast],
  );

  const clearMoeClipboard = useCallback(() => {
    setMoeClipboard(null);
    showToast('info', 'Cleared MoE binary clipboard');
  }, [showToast]);

  // ---- Phase-3 BYOT telemetry import (offline HOPE F + REAP sidecar) & HOPE pruning solve ----
  const loadByotTelemetryBytes = useCallback(
    (bytes: Uint8Array): boolean => {
      const byotMod = getLoadedByotTelemetry();
      if (!byotMod) {
        void loadByotTelemetry().catch(() => {});
        showToast('info', 'Loading BYOT telemetry parser — please retry.');
        return false;
      }
      try {
        const parsed = byotMod.parseByotTelemetry(JSON.parse(new TextDecoder().decode(bytes)));
        setByotTelemetry(parsed);
        const layerIndices = moeArchitecture?.layers.map((l) => l.layerIndex) ?? [];
        const hopeLayers = layerIndices.filter(
          (layerIndex) => byotMod.byotHopeMatrixForLayer(parsed, layerIndex) !== null,
        );
        const reapLayers = layerIndices.filter(
          (layerIndex) => byotMod.byotReapForLayer(parsed, layerIndex) !== null,
        );
        const fmtLayers = (layers: number[]) =>
          layers.length > 0 ? layers.map((n) => `blk.${n}`).join(', ') : 'none';
        const summary =
          `HOPE F for ${fmtLayers(hopeLayers)} (${hopeLayers.length} layer(s)) · ` +
          `REAP for ${fmtLayers(reapLayers)} (${reapLayers.length} layer(s))`;
        setByotReport(summary);
        showToast('success', `BYOT telemetry loaded: ${summary}`);
        return true;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        showToast('error', `Failed to load BYOT telemetry: ${msg}`);
        return false;
      }
    },
    [moeArchitecture, showToast],
  );

  const clearByotTelemetry = useCallback(() => {
    setByotTelemetry(null);
    setByotReport(null);
  }, []);

  const solveHopeForLayer = useCallback(
    (layerIndex: number, pruneCount: number): HopeSolveResult | null => {
      if (!byotTelemetry) return null;
      const byotMod = getLoadedByotTelemetry();
      const hopeMod = getLoadedHopeSolver();
      if (!byotMod || !hopeMod) {
        void loadByotTelemetry().catch(() => {});
        void loadHopeSolver().catch(() => {});
        return null;
      }
      const F = byotMod.byotHopeMatrixForLayer(byotTelemetry, layerIndex);
      if (!F) return null;
      const E = Math.round(Math.sqrt(F.length));
      if (E * E !== F.length) {
        showToast(
          'error',
          `HOPE F for blk.${layerIndex} is not a square E×E matrix (${F.length} entries); cannot solve.`,
        );
        return null;
      }
      try {
        return hopeMod.solveHopePruning(F, E, pruneCount);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        showToast('error', `HOPE solve failed for blk.${layerIndex}: ${msg}`);
        return null;
      }
    },
    [byotTelemetry, showToast],
  );

  // ---- Universal .moex Lossless Expert Extraction, Vault & Bit-Exact Injection ----
  const extractMoeExpertsToMoex = useCallback(
    async (options: MoEXExtractionOptions): Promise<{ result: MoEXExtractionResult; archive: ParsedMoEXArchive } | null> => {
      if (!model) return null;
      try {
        const { extractExpertsToMoex, parseMoex } = await loadMoexCodec();
        const result = await extractExpertsToMoex({
          model,
          moeArch: moeArchitecture,
          options,
          expertSliceOverlays,
          layerBinaryOverrides,
          rawOverlays,
          modifiedExperts,
        });
        const archive = await parseMoex(result.bytes, result.fileName);
        setMoexSessionVault((prev) => [
          {
            id: `moex_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
            fileName: result.fileName,
            bytes: result.bytes,
            archive,
          },
          ...prev.slice(0, 11),
        ]);
        showToast(
          'success',
          `Extracted ${result.manifest.experts.length} expert(s) to ${result.fileName} (0 bits lost · SHA-256 verified)`,
        );
        return { result, archive };
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        showToast('error', `MOEX extraction failed: ${msg}`);
        return null;
      }
    },
    [model, moeArchitecture, expertSliceOverlays, layerBinaryOverrides, rawOverlays, modifiedExperts, showToast],
  );

  const importLocalMoexFile = useCallback(
    async (file: File): Promise<ParsedMoEXArchive | null> => {
      try {
        const [bytes, { parseMoex }] = await Promise.all([
          file.arrayBuffer().then((b) => new Uint8Array(b)),
          loadMoexCodec(),
        ]);
        const archive = await parseMoex(bytes, file.name);
        setMoexSessionVault((prev) => [
          {
            id: `moex_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
            fileName: file.name,
            bytes,
            archive,
          },
          ...prev.slice(0, 11),
        ]);
        showToast(
          archive.verification.bitExactVerified ? 'success' : 'warn',
          archive.verification.bitExactVerified
            ? `Verified ${file.name} (${archive.manifest.experts.length} expert(s) · 0 bits lost)`
            : `Loaded ${file.name} with integrity warnings`,
        );
        return archive;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        showToast('error', `Failed to open .moex file: ${msg}`);
        return null;
      }
    },
    [showToast],
  );

  const openMoexArchiveInStudio = useCallback(
    (archive: ParsedMoEXArchive, bypassConfirm = false) => {
      if (deferIfDirty(`open ${archive.fileName} in Studio`, bypassConfirm, () => openMoexArchiveInStudio(archive, true))) {
        return;
      }
      const openWith = (moexMod: Awaited<ReturnType<typeof loadMoexCodec>>) => {
        const studioModel = moexMod.moexArchiveToUnifiedModel(archive);
        activateModel(studioModel, 'custom');
        setWorkspaceTab('studio');
        showToast(
          'success',
          `Opened ${archive.fileName} in Studio (${studioModel.tensors.length} extracted expert tensors)`,
        );
      };
      const cached = getLoadedMoexCodec();
      if (cached) {
        openWith(cached);
      } else {
        void loadMoexCodec().then(openWith).catch(() => {});
      }
    },
    [activateModel, showToast],
  );

  const injectMoexExpertIntoActiveModel = useCallback(
    async (
      archive: ParsedMoEXArchive,
      expertRecord: MoEXExtractedExpertRecord,
      targetLayerIndex: number,
      targetExpertIndex: number,
    ): Promise<boolean> => {
      if (!model || !moeArchitecture) {
        showToast('error', 'Load a routed MoE model first to inject a .moex expert.');
        return false;
      }
      if (model.isReadOnly) {
        showToast('warn', 'Active model is read-only; MOEX expert staging is disabled.');
        return false;
      }
      const [
        { checkMoexInjectionCompatibility },
        {
          resolveMoEProjectionTensor,
          getExpertSliceByteRange,
          readExpertProjectionBytes,
          computeExpertBinaryDiff,
        },
        { makePatchRecord },
      ] = await Promise.all([loadMoexCodec(), loadMoeEngine(), loadPatchAlgebra()]);
      const compat = checkMoexInjectionCompatibility(archive, expertRecord, moeArchitecture, targetLayerIndex);
      if (!compat.bitExactPossible || !compat.preflight.verified) {
        showToast('warn', compat.reason);
        return false;
      }

      const targetLayer = moeArchitecture.layers.find((l) => l.layerIndex === targetLayerIndex);
      if (!targetLayer) {
        showToast('error', `Target layer blk.${targetLayerIndex} not found.`);
        return false;
      }

      const gateEntry = expertRecord.tensors.find((t) => t.role === 'ffn_gate');
      const upEntry = expertRecord.tensors.find((t) => t.role === 'ffn_up');
      const downEntry = expertRecord.tensors.find((t) => t.role === 'ffn_down');
      const routerEntry = expertRecord.tensors.find(
        (t) => t.role === 'router_row' || t.role === 'mod_router_row',
      );
      if (!gateEntry || !upEntry || !downEntry) {
        showToast('error', 'Archive expert is missing Gate/Up/Down projections.');
        return false;
      }

      const beforeExpertSlices = new Map<string, Uint8Array | undefined>();
      const afterExpertSlices = new Map<string, Uint8Array>();
      const nextSlices = new Map(expertSliceOverlays);

      const projPairs: [MoEProjectionKey, typeof gateEntry][] = [
        ['gate', gateEntry],
        ['up', upEntry],
        ['down', downEntry],
      ];

      let totalBytes = 0;
      const injectPatchRecords: PatchRecord[] = [];
      const splicedProjections: MoEProjectionKey[] = [];
      for (const [proj, entry] of projPairs) {
        const resolved = resolveMoEProjectionTensor(targetLayer, proj, targetExpertIndex);
        if (!resolved) continue;
        const key = makeExpertSliceKey(resolved.tensor.name, targetExpertIndex);
        beforeExpertSlices.set(key, expertSliceOverlays.get(key));
        const rawBytes = archive.getTensorBytes(entry);
        // Advisory ledger record (gate/up/down only — the router splice below may be a
        // strided/transposed gather, which is not one contiguous range). Best-effort read of
        // the pre-splice effective bytes; falls back to the prior overlay (or empty) on failure.
        let beforeBytes: Uint8Array = expertSliceOverlays.get(key) ?? new Uint8Array(0);
        let byteStart = getExpertSliceByteRange(
          resolved.tensor,
          targetExpertIndex,
          resolved.isPacked ? targetLayer.expertCount : 1,
        ).relativeByteOffset;
        try {
          const existing = await readExpertProjectionBytes(
            targetLayer,
            proj,
            targetExpertIndex,
            expertSliceOverlays,
            layerBinaryOverrides,
            rawOverlays,
          );
          if (existing) {
            beforeBytes = existing.rawBytes;
            byteStart = existing.relativeByteOffset;
          }
        } catch {
          // Ledger is advisory only; never let a pre-read failure block the splice.
        }
        injectPatchRecords.push(
          makePatchRecord(
            `patch_moex_L${targetLayerIndex}_E${targetExpertIndex}_${proj}_${seqRef.current}`,
            resolved.tensor.name,
            byteStart,
            rawBytes,
            beforeBytes,
            [`expert:${targetLayerIndex}:${targetExpertIndex}`],
          ),
        );
        nextSlices.set(key, rawBytes);
        afterExpertSlices.set(key, rawBytes);
        totalBytes += rawBytes.byteLength;
        splicedProjections.push(proj);
      }

      // Also splice exact F32 router row if present and matching
      if (routerEntry && targetLayer.routerTensor) {
        const rBytes = archive.getTensorBytes(routerEntry);
        const rKey = makeExpertSliceKey(targetLayer.routerTensor.name, targetExpertIndex);
        const expectedRowBytes = Math.floor(targetLayer.routerTensor.byteLength / Math.max(1, targetLayer.expertCount));
        if (rBytes.byteLength === expectedRowBytes) {
          beforeExpertSlices.set(rKey, expertSliceOverlays.get(rKey));
          nextSlices.set(rKey, rBytes);
          afterExpertSlices.set(rKey, rBytes);
          totalBytes += rBytes.byteLength;
          splicedProjections.push('router');
        }
      }

      const eid = makeExpertIdKey(targetLayerIndex, targetExpertIndex);
      const beforeModifiedExperts = new Map<string, MoEExpertStatus | undefined>([[eid, modifiedExperts.get(eid)]]);
      const nextStatus: MoEExpertStatus = 'pasted';
      const afterModifiedExperts = new Map<string, MoEExpertStatus | undefined>([[eid, nextStatus]]);
      const nextMod = new Map(modifiedExperts);
      nextMod.set(eid, nextStatus);

      // Advisory ledger gate: abort before any state setters on a byte conflict.
      if (!registerPatches(injectPatchRecords)) return false;

      setExpertSliceOverlays(nextSlices);
      setModifiedExperts(nextMod);
      setLastMoeWmapValidation(null);
      setHydrationRevision((r) => r + 1);

      // Compute exact base-vs-overlay binary diff asynchronously
      const diff = await computeExpertBinaryDiff(
        targetLayer,
        targetExpertIndex,
        nextStatus,
        nextSlices,
        layerBinaryOverrides,
        rawOverlays,
      );
      const beforeDiffs = new Map<string, unknown>([[eid, expertBinaryDiffs.get(eid)]]);
      const afterDiffs = new Map<string, unknown>([[eid, diff]]);
      const transfer: MoETransferProvenance = {
        id: `moex_tr_${Date.now()}_${seqRef.current}`,
        kind: 'single_expert_paste',
        sourceModelFileName: archive.fileName,
        sourceArch: archive.manifest.sourceModel.arch,
        sourceLayerIndex: expertRecord.layerIndex,
        sourceSlotIndex: expertRecord.expertIndex,
        targetLayerIndex,
        targetExpertIndex,
        alignmentMethod: 'exact_binary',
        blendAlpha: 1,
        projections: splicedProjections,
        byteLength: totalBytes,
        sha256: archive.manifest.integrity.payloadSha256,
        validated: true,
        recordedAt: Date.now(),
      };
      const beforeTransfers = [...moeTransfers];
      const afterTransfers = [transfer, ...moeTransfers];

      setExpertBinaryDiffs((prev) => {
        const next = new Map(prev);
        next.set(eid, diff);
        return next;
      });
      setMoeTransfers(afterTransfers);

      const entry: JournalEntry = {
        id: `moex_inj_${Date.now()}_${seqRef.current}`,
        seq: seqRef.current++,
        timestamp: Date.now(),
        tensorName: `blk.${targetLayerIndex}.E${targetExpertIndex}`,
        editMode: 'moe_paste',
        summary: `Lossless .moex splice: ${archive.fileName} (${expertRecord.label}) → blk.${targetLayerIndex}·E${targetExpertIndex}`,
        affectedCount: totalBytes,
        maxAbsDelta: 0,
        hasNonFinite: false,
        beforeExpertSlices,
        afterExpertSlices,
        beforeModifiedExperts,
        afterModifiedExperts,
        beforeExpertBinaryDiffs: beforeDiffs,
        afterExpertBinaryDiffs: afterDiffs,
        beforeMoeTransfers: beforeTransfers,
        afterMoeTransfers: afterTransfers,
        patchRecords: injectPatchRecords,
      };
      setJournal((prev) => [entry, ...prev]);
      setRedoStack([]);

      showToast(
        'success',
        `Injected ${expertRecord.label} from ${archive.fileName} into blk.${targetLayerIndex}·E${targetExpertIndex} (0 bits lost)`,
      );
      return true;
    },
    [
      model,
      moeArchitecture,
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
      modifiedExperts,
      expertBinaryDiffs,
      moeTransfers,
      showToast,
      registerPatches,
    ],
  );

  // ---- Undo / Redo / Revert Tensor ----
  const syncPatchLedger = (entries: JournalEntry[]) => {
    const pa = getLoadedPatchAlgebra();
    patchLedgerRef.current = pa ? pa.rebuildPatchLedger(entries) : [];
  };

  const applyJournalEntry = useCallback(
    (top: JournalEntry, isUndo: boolean) => {
      if (top.editMode === 'meta_kv') {
        const meta = isUndo ? top.beforeMetadata : top.afterMetadata;
        if (meta) setMetadataState(meta);
        return;
      }
      if (top.editMode === 'gradient_edit') {
        syncOverlay(gradOverlaysRef, setGradOverlays, top.tensorName, isUndo ? top.beforeGrad : top.afterGrad);
        return;
      }
      if (
        top.editMode === 'moe_edit' ||
        top.editMode === 'moe_paste' ||
        top.editMode === 'revert_tensor' ||
        top.editMode === 'revert_moe_expert'
      ) {
        if (top.editMode === 'revert_tensor') {
          syncOverlay(floatOverlaysRef, setFloatOverlays, top.tensorName, isUndo ? top.beforeFloat : undefined);
          syncOverlay(rawOverlaysRef, setRawOverlays, top.tensorName, isUndo ? top.beforeRaw : undefined);
          setPromotedDtypes((prev) =>
            applyOverlayTransition(prev, top.tensorName, isUndo ? top.beforePromotedDtype ?? undefined : undefined),
          );
        }
        const patchMap = <T,>(
          setter: (fn: (p: Map<string, T>) => Map<string, T>) => void,
          patch?: Map<string, T | undefined>,
        ) => {
          if (patch) setter((p) => applyOverlayMapPatch(p, patch));
        };
        patchMap(setExpertSliceOverlays, isUndo ? top.beforeExpertSlices : top.afterExpertSlices);
        patchMap(setLayerBinaryOverrides, isUndo ? top.beforeLayerOverrides : top.afterLayerOverrides);
        patchMap(setModifiedExperts, isUndo ? top.beforeModifiedExperts : top.afterModifiedExperts);
        // UB-010: restore exact MoE expertBinaryDiffs & moeTransfers snapshots on undo/redo
        const diffs = isUndo ? top.beforeExpertBinaryDiffs : top.afterExpertBinaryDiffs;
        if (diffs) {
          patchMap(setExpertBinaryDiffs, diffs as Map<string, MoEExpertBinaryDiff | undefined>);
        } else if (isUndo && top.beforeModifiedExperts) {
          setExpertBinaryDiffs((prev) => {
            const next = new Map(prev);
            for (const [k, v] of top.beforeModifiedExperts!.entries()) {
              if (v === undefined) next.delete(k);
            }
            return next;
          });
        }
        const transfers = isUndo ? top.beforeMoeTransfers : top.afterMoeTransfers;
        if (transfers) setMoeTransfers(transfers as MoETransferProvenance[]);
        setLastMoeWmapValidation(null);
        setHydrationRevision((r) => r + 1);
        return;
      }
      if (top.beforeFloat !== undefined || top.afterFloat !== undefined) {
        syncOverlay(floatOverlaysRef, setFloatOverlays, top.tensorName, isUndo ? top.beforeFloat : top.afterFloat);
      }
      if (top.beforeRaw !== undefined || top.afterRaw !== undefined) {
        syncOverlay(rawOverlaysRef, setRawOverlays, top.tensorName, isUndo ? top.beforeRaw : top.afterRaw);
      }
      if (top.editMode === 'promote_dtype') {
        const target = isUndo ? top.beforePromotedDtype ?? undefined : top.afterPromotedDtype ?? undefined;
        setPromotedDtypes((prev) => applyOverlayTransition(prev, top.tensorName, target));
      }
    },
    [],
  );

  const undo = useCallback(() => {
    tensorRevisionsRef.current.bumpAll();
    if (journal.length === 0) return;
    const [top, ...rest] = journal;
    setJournal(rest);
    setRedoStack((prev) => [top, ...prev]);
    syncPatchLedger(rest);
    applyJournalEntry(top, true);
    showToast('info', `Undid: ${top.summary}`);
  }, [journal, applyJournalEntry, showToast]);

  const redo = useCallback(() => {
    tensorRevisionsRef.current.bumpAll();
    if (redoStack.length === 0) return;
    const [top, ...rest] = redoStack;
    const nextJournal = [top, ...journal];
    setRedoStack(rest);
    setJournal(nextJournal);
    syncPatchLedger(nextJournal);
    applyJournalEntry(top, false);
    showToast('info', `Redid: ${top.summary}`);
  }, [journal, redoStack, applyJournalEntry, showToast]);

  const revertTensor = useCallback(
    (tensorName: string) => {
      const beforeFloat = floatOverlaysRef.current.get(tensorName) ?? floatOverlays.get(tensorName);
      const beforeRaw = rawOverlaysRef.current.get(tensorName) ?? rawOverlays.get(tensorName);
      const beforePromotedDtype = promotedDtypes.get(tensorName) ?? null;

      const beforeLayerOverrides = new Map<string, CompositeByteSegment[] | undefined>();
      const afterLayerOverrides = new Map<string, CompositeByteSegment[] | undefined>();
      const nextLayerOvers = new Map(layerBinaryOverrides);
      const removedLayerOver = nextLayerOvers.has(tensorName);
      if (removedLayerOver) {
        beforeLayerOverrides.set(tensorName, layerBinaryOverrides.get(tensorName));
        afterLayerOverrides.set(tensorName, undefined);
        nextLayerOvers.delete(tensorName);
      }

      const beforeExpertSlices = new Map<string, Uint8Array | undefined>();
      const afterExpertSlices = new Map<string, Uint8Array | undefined>();
      const nextSlices = new Map(expertSliceOverlays);
      const removedExpertIndices = new Set<number>();
      for (const [k, v] of expertSliceOverlays.entries()) {
        const parsed = parseExpertSliceKey(k);
        if (parsed && parsed.tensorName === tensorName) {
          beforeExpertSlices.set(k, v);
          afterExpertSlices.set(k, undefined);
          nextSlices.delete(k);
          removedExpertIndices.add(parsed.expertIndex);
        }
      }

      const hadAnyChange =
        Boolean(beforeFloat) ||
        Boolean(beforeRaw) ||
        Boolean(beforePromotedDtype) ||
        removedLayerOver ||
        removedExpertIndices.size > 0;
      if (!hadAnyChange) {
        showToast('info', `No edits to revert on ${tensorName}`);
        return;
      }

      syncOverlay(floatOverlaysRef, setFloatOverlays, tensorName, undefined);
      syncOverlay(rawOverlaysRef, setRawOverlays, tensorName, undefined);
      setPromotedDtypes((prev) => applyOverlayTransition(prev, tensorName, undefined));
      if (removedLayerOver) {
        setLayerBinaryOverrides(nextLayerOvers);
      }
      if (removedExpertIndices.size > 0) {
        setExpertSliceOverlays(nextSlices);
      }

      const beforeModifiedExperts = new Map<string, MoEExpertStatus | undefined>();
      const afterModifiedExperts = new Map<string, MoEExpertStatus | undefined>();
      const beforeExpertBinaryDiffs = new Map<string, unknown>();
      const afterExpertBinaryDiffs = new Map<string, unknown>();

      if (moeArchitecture && (removedLayerOver || removedExpertIndices.size > 0)) {
        const collectLayerNames = (l: (typeof moeArchitecture.layers)[number]) =>
          new Set(
            [
              l.gateTensor,
              l.upTensor,
              l.downTensor,
              l.routerTensor,
              ...(l.perExpertGateTensors?.values() ?? []),
              ...(l.perExpertUpTensors?.values() ?? []),
              ...(l.perExpertDownTensors?.values() ?? []),
            ]
              .filter((t): t is NonNullable<typeof t> => Boolean(t))
              .map((t) => t.name),
          );
        const affectedLayer = moeArchitecture.layers.find((l) => collectLayerNames(l).has(tensorName));
        if (affectedLayer) {
          const layerTensorNames = collectLayerNames(affectedLayer);

          const layerStillOverridden = Array.from(layerTensorNames).some((n) => nextLayerOvers.has(n));
          const expertsToCheck = removedLayerOver
            ? Array.from({ length: affectedLayer.expertCount }, (_, i) => i)
            : Array.from(removedExpertIndices);

          const orphanedExpertIds: string[] = [];
          for (const eIdx of expertsToCheck) {
            if (layerStillOverridden) continue;
            let hasRemainingSlice = false;
            for (const k of nextSlices.keys()) {
              const p = parseExpertSliceKey(k);
              if (p && p.expertIndex === eIdx && layerTensorNames.has(p.tensorName)) {
                hasRemainingSlice = true;
                break;
              }
            }
            if (!hasRemainingSlice) {
              orphanedExpertIds.push(makeExpertIdKey(affectedLayer.layerIndex, eIdx));
            }
          }

          if (orphanedExpertIds.length > 0) {
            for (const eid of orphanedExpertIds) {
              beforeModifiedExperts.set(eid, modifiedExperts.get(eid));
              afterModifiedExperts.set(eid, undefined);
              beforeExpertBinaryDiffs.set(eid, expertBinaryDiffs.get(eid));
              afterExpertBinaryDiffs.set(eid, undefined);
            }
            setModifiedExperts((prev) => applyOverlayMapPatch(prev, afterModifiedExperts));
            setExpertBinaryDiffs((prev) =>
              applyOverlayMapPatch(prev, afterExpertBinaryDiffs as Map<string, MoEExpertBinaryDiff | undefined>),
            );
          }
        }
        setLastMoeWmapValidation(null);
        setHydrationRevision((r) => r + 1);
      }

      // UB-024: push a reversible JournalEntry (clears redoStack) so Ctrl+Z restores reverted edits cleanly
      const revertEntry = pushJournal({
        tensorName,
        editMode: 'revert_tensor',
        summary: `Reverted all edits on ${tensorName}`,
        affectedCount: beforeFloat?.length ?? beforeRaw?.byteLength ?? Math.max(1, removedExpertIndices.size),
        maxAbsDelta: 0,
        hasNonFinite: false,
        beforeFloat,
        beforeRaw,
        beforePromotedDtype,
        beforeExpertSlices: beforeExpertSlices.size > 0 ? beforeExpertSlices : undefined,
        afterExpertSlices: afterExpertSlices.size > 0 ? afterExpertSlices : undefined,
        beforeLayerOverrides: beforeLayerOverrides.size > 0 ? beforeLayerOverrides : undefined,
        afterLayerOverrides: afterLayerOverrides.size > 0 ? afterLayerOverrides : undefined,
        beforeModifiedExperts: beforeModifiedExperts.size > 0 ? beforeModifiedExperts : undefined,
        afterModifiedExperts: afterModifiedExperts.size > 0 ? afterModifiedExperts : undefined,
        beforeExpertBinaryDiffs: beforeExpertBinaryDiffs.size > 0 ? beforeExpertBinaryDiffs : undefined,
        afterExpertBinaryDiffs: afterExpertBinaryDiffs.size > 0 ? afterExpertBinaryDiffs : undefined,
      });
      tensorRevisionsRef.current.bumpAll();
      syncPatchLedger([revertEntry, ...journal]);

      setBlastRadiusCoords([]);
      showToast('info', `Reverted all edits on ${tensorName}`);
    },
    [
      floatOverlays,
      rawOverlays,
      promotedDtypes,
      layerBinaryOverrides,
      expertSliceOverlays,
      modifiedExperts,
      expertBinaryDiffs,
      moeArchitecture,
      journal,
      pushJournal,
      showToast,
    ],
  );

  // ---- Build Verified Binary Export (In-Memory OR Zero-RAM Multi-GB Streaming) ----
  const buildVerifiedExport = useCallback(
    async (
      targetFormat: 'gguf' | 'safetensors' | 'onnx' | 'npy',
      allowNonFinite: boolean,
      options?: { mergeShards?: boolean },
    ): Promise<ExportArtifactResult> => {
      if (!model) throw new Error('No active model');
      if(model.layoutFlags.includes('live-hf-stream'))throw new Error('Live catalog/range source is not a completely verified materialized checkpoint. Open a complete local checkpoint to export a model. Exact eligible expert archives remain separate.');
      if (model.format === 'wmap') {
        throw new Error('.wmap files are visual pattern snapshots with zero runnable weights and cannot be exported as runnable checkpoints.');
      }

      if (exportVerifyAbortRef.current) exportVerifyAbortRef.current.abort();
      const exportController = new AbortController();
      exportVerifyAbortRef.current = exportController;
      const exportSignal = exportController.signal;

      const baseName = model.fileName.replace(/\.[^.]+$/, '');
      const outFileName = `${baseName}.patched.${targetFormat}`;

      try {
      // Zero-RAM streaming export path for disk-backed multi-GB GGUF & SafeTensors checkpoints
      if (model.isDiskBacked) {
        if (targetFormat === 'npy') {
          const rec = model.tensors.find((t) => t.name === selectedTensorName) ?? model.tensors[0];
          if (windowedTensors.has(rec.name) || rec.byteLength > MAX_HYDRATED_TENSOR_BYTES) {
            throw new Error(
              `Tensor "${rec.name}" exceeds the 32 MB RAM hydration window (${rec.elementCount.toLocaleString()} elements) and cannot be exported as a single in-memory .npy file without truncation. Select a smaller tensor or export in native ${model.format.toUpperCase()} format.`,
            );
          }
          // UB-023: stream unhydrated disk-backed tensors via TensorIO instead of exporting empty floats
          let floats = getResolvedFloats(rec.name);
          if (floats.length === 0) {
            const io = createTensorIO(model, {
              rawOverlays,
              layerOverrides: layerBinaryOverrides,
            });
            const rawBytes = await io.readBytes(rec.name, 0, rec.byteLength);
            floats = decodeTensorBytesToFloat32(rawBytes, getResolvedDtype(rec.name), rec.elementCount);
          }
          const npyBytes = serializeNpy({
            name: rec.name,
            dtype: 'F32',
            logicalShape: rec.logicalShape,
            rawBytes: encodeFloat32ToTensorBytes(floats, 'F32'),
          });
          const report = await verifyExportIntegrity(
            model,
            npyBytes,
            'npy',
            modifiedTensorNames,
            new Set(promotedDtypes.keys()),
            hasAnyNonFinite,
            allowNonFinite,
            undefined,
            exportSignal,
          );
          return {
            bytes: npyBytes,
            blob: new Blob([toBlobPart(npyBytes)], { type: 'application/octet-stream' }),
            streamSource: createMemoryByteSource(npyBytes, outFileName),
            fileName: outFileName,
            report,
            isStreamingExport: false,
          };
        }

        if (targetFormat !== model.format || (targetFormat !== 'gguf' && targetFormat !== 'safetensors')) {
          throw new Error(
            `Cross-format conversion (${model.format.toUpperCase()} → ${targetFormat.toUpperCase()}) requires full RAM dequantization and is disabled on multi-GB disk-streamed models. Export in native ${model.format.toUpperCase()} format for zero-RAM disk streaming.`,
          );
        }

        const streamTensors: StreamingSerializableTensor[] = model.tensors.map((t) => {
          const isModified = modifiedTensorNames.has(t.name);
          const targetDtype = getResolvedDtype(t.name);
          const overRaw = rawOverlays.get(t.name);
          if (isModified && overRaw && !windowedTensors.has(t.name)) {
            return {
              name: t.name,
              dtype: targetDtype,
              ggmlTypeId: dtypeNameToGGMLType(targetDtype) ?? t.ggmlTypeId,
              logicalShape: t.logicalShape,
              byteLength: overRaw.byteLength,
              rawBytes: overRaw,
            };
          }
          return {
            name: t.name,
            dtype: t.dtype,
            ggmlTypeId: t.ggmlTypeId,
            logicalShape: t.logicalShape,
            byteLength: t.byteLength,
            rawBytes: t.rawBytes,
            source: t.source,
            sourceByteOffset: t.byteOffset,
          };
        });

        const moeExportEngine =
          expertSliceOverlays.size > 0 || layerBinaryOverrides.size > 0
            ? await loadMoeEngine()
            : null;

        const getExpertPatchesForTensor = (orig: TensorRecord): PriorityBytePatch[] => {
          if (!moeExportEngine) return [];
          const routerLayerExpertCount =
            orig.logicalShape.length === 2 && orig.role === 'ffn_router'
              ? moeArchitecture?.layers.find((l) => l.routerTensor?.name === orig.name)?.expertCount
              : undefined;
          const expertCountOverride =
            orig.logicalShape.length >= 3
              ? Math.max(1, orig.logicalShape[0])
              : routerLayerExpertCount;
          const patches: PriorityBytePatch[] = [];
          for (const patch of moeExportEngine.buildExpertOverlayBytePatches(
            orig,
            expertSliceOverlays,
            expertCountOverride,
          )) {
            patches.push({
              offset: patch.offset,
              bytes: patch.bytes,
              priority: 20,
            });
          }
          return patches;
        };

        // Dirty-shard-only SafeTensors export for sharded models unless single merged file requested
        if (
          targetFormat === 'safetensors' &&
          (model.sourceFiles?.length ?? 0) > 1 &&
          !options?.mergeShards
        ) {
          return buildDirtyShardSafetensorsExport({
            model,
            streamTensors,
            metadataState,
            modifiedTensorNames,
            promotedTensorNames: new Set(promotedDtypes.keys()),
            rawOverlays,
            windowedTensors,
            layerBinaryOverrides,
            getExpertPatches: getExpertPatchesForTensor,
            hasAnyNonFinite,
            allowNonFinite,
          });
        }

        // Build zero-copy composite stream source (supports BOTH real File.slice and procedural virtual streams!)
        const compositeSegments: CompositeByteSegment[] = [];
        let blob: Blob | undefined;

        if (targetFormat === 'gguf') {
          const { headerBytes, tensorRelOffsets, dataSectionOffset } = buildGGUFHeaderBytes(
            metadataState,
            streamTensors,
            model.alignment || 32,
          );
          compositeSegments.push({ kind: 'bytes', bytes: headerBytes });
          let cursor = dataSectionOffset;
          let allSupportBlobSlice = true;

          for (let i = 0; i < streamTensors.length; i++) {
            const st = streamTensors[i];
            const orig = model.tensors[i];
            const targetPos = dataSectionOffset + tensorRelOffsets[i];
            if (targetPos > cursor) {
              compositeSegments.push({ kind: 'zeros', length: targetPos - cursor });
              cursor = targetPos;
            }
            const { segments, supportsBlobSlice } = buildMergedStreamingTensorSegments(orig, st, {
              rawOverlay: rawOverlays.get(orig.name),
              isWindowed: windowedTensors.has(orig.name),
              layerOverride: layerBinaryOverrides.get(orig.name),
              expertPatches: getExpertPatchesForTensor(orig),
            });
            for (const seg of segments) compositeSegments.push(seg);
            if (!supportsBlobSlice) allSupportBlobSlice = false;
            cursor += st.byteLength;
          }

          if (allSupportBlobSlice) {
            blob = buildBlobFromCompositeSegments(compositeSegments, 'application/octet-stream');
          }
        } else {
          // SafeTensors zero-RAM streaming (single file or explicitly requested merged export)
          const { headerBytes } = buildSafetensorsHeaderBytes(metadataState, streamTensors);
          compositeSegments.push({ kind: 'bytes', bytes: headerBytes });
          let allSupportBlobSlice = true;

          for (let i = 0; i < streamTensors.length; i++) {
            const st = streamTensors[i];
            const orig = model.tensors[i];
            const { segments, supportsBlobSlice } = buildMergedStreamingTensorSegments(orig, st, {
              rawOverlay: rawOverlays.get(orig.name),
              isWindowed: windowedTensors.has(orig.name),
              layerOverride: layerBinaryOverrides.get(orig.name),
              expertPatches: getExpertPatchesForTensor(orig),
            });
            for (const seg of segments) compositeSegments.push(seg);
            if (!supportsBlobSlice) allSupportBlobSlice = false;
          }

          if (allSupportBlobSlice) {
            blob = buildBlobFromCompositeSegments(compositeSegments, 'application/octet-stream');
          }
        }

        const streamSource = blob
          ? createBlobByteSource(blob, outFileName)
          : createCompositeByteSource(compositeSegments, outFileName);

        const report = await verifyStreamingExportIntegrity(
          model,
          streamSource,
          targetFormat,
          modifiedTensorNames,
          new Set(promotedDtypes.keys()),
          hasAnyNonFinite,
          allowNonFinite,
          metadataState,
          exportSignal,
        );

        return {
          blob,
          streamSource,
          fileName: outFileName,
          report,
          isStreamingExport: true,
        };
      }

      // Standard in-memory export for compact models (MicroLlama-4L, VisionPatch, ONNX, NPY, in-memory MoE)
      const materializeSegments = (segments: CompositeByteSegment[]): Promise<Uint8Array> => {
        const src = createCompositeByteSource(segments, 'mat.bin');
        return src.readSlice(0, src.size);
      };

      const moeMatEngine =
        expertSliceOverlays.size > 0 || layerBinaryOverrides.size > 0
          ? await loadMoeEngine()
          : null;

      const serializable: SerializableTensor[] = await Promise.all(
        model.tensors.map(async (t) => {
          const isModified = modifiedTensorNames.has(t.name);
          const targetDtype = getResolvedDtype(t.name);
          const moeComposite = moeMatEngine
            ? moeMatEngine.buildCompositeSegmentsWithExpertPatches(
                t,
                expertSliceOverlays,
                layerBinaryOverrides,
              )
            : null;
          if (moeComposite) {
            const patchedRaw = await materializeSegments(moeComposite);
            if (targetFormat === model.format) {
              return {
                name: t.name,
                dtype: t.dtype,
                ggmlTypeId: t.ggmlTypeId,
                logicalShape: t.logicalShape,
                rawBytes: patchedRaw,
              };
            }
            const safeDtype =
              targetFormat === 'safetensors' && getDtypeSpecForName(targetDtype).blockElements > 1
                ? 'F16'
                : targetDtype;
            const decoded = decodeTensorBytesToFloat32(patchedRaw, t.dtype, t.elementCount);
            return {
              name: t.name,
              dtype: safeDtype,
              ggmlTypeId: dtypeNameToGGMLType(safeDtype) ?? t.ggmlTypeId,
              logicalShape: t.logicalShape,
              rawBytes: encodeFloat32ToTensorBytes(decoded, safeDtype),
            };
          }
          if (targetFormat === model.format && !isModified) {
            return {
              name: t.name,
              dtype: t.dtype,
              ggmlTypeId: t.ggmlTypeId,
              logicalShape: t.logicalShape,
              rawBytes: t.rawBytes!,
            };
          }
          if (targetFormat === model.format && rawOverlays.has(t.name)) {
            return {
              name: t.name,
              dtype: targetDtype,
              ggmlTypeId: dtypeNameToGGMLType(targetDtype) ?? t.ggmlTypeId,
              logicalShape: t.logicalShape,
              rawBytes: rawOverlays.get(t.name)!,
            };
          }
          const floats = getResolvedFloats(t.name);
          const safeDtype =
            targetFormat === 'safetensors' && getDtypeSpecForName(targetDtype).blockElements > 1
              ? 'F16'
              : targetDtype;
          return {
            name: t.name,
            dtype: safeDtype,
            ggmlTypeId: dtypeNameToGGMLType(safeDtype) ?? t.ggmlTypeId,
            logicalShape: t.logicalShape,
            rawBytes: encodeFloat32ToTensorBytes(floats, safeDtype),
          };
        }),
      );

      let exportedBytes: Uint8Array;
      if (targetFormat === 'gguf') {
        exportedBytes = serializeGGUF(metadataState, serializable, model.alignment || 32);
      } else if (targetFormat === 'safetensors') {
        exportedBytes = serializeSafetensors(metadataState, serializable);
      } else if (targetFormat === 'onnx') {
        exportedBytes = serializeONNX(model, metadataState, serializable);
      } else {
        const chosen = serializable.find((s) => s.name === selectedTensorName) ?? serializable[0];
        exportedBytes = serializeNpy(chosen);
      }

      const report = await verifyExportIntegrity(
        model,
        exportedBytes,
        targetFormat,
        modifiedTensorNames,
        new Set(promotedDtypes.keys()),
        hasAnyNonFinite,
        allowNonFinite,
        metadataState,
        exportSignal,
      );

      return {
        bytes: exportedBytes,
        blob: new Blob([toBlobPart(exportedBytes)], { type: 'application/octet-stream' }),
        streamSource: createMemoryByteSource(exportedBytes, outFileName),
        fileName: outFileName,
        report,
        isStreamingExport: false,
      };
      } finally {
        if (exportVerifyAbortRef.current === exportController) {
          exportVerifyAbortRef.current = null;
        }
      }
    },
    [
      model,
      modifiedTensorNames,
      promotedDtypes,
      rawOverlays,
      expertSliceOverlays,
      layerBinaryOverrides,
      windowedTensors,
      metadataState,
      selectedTensorName,
      hasAnyNonFinite,
      getResolvedDtype,
      getResolvedFloats,
    ],
  );

  const generateWmapSnapshot = useCallback(
    async (resolution: 32 | 64 | 128, includeGradients: boolean) => {
      if (!model) throw new Error('No active model');
      const { recordWmap } = await loadWmapCodec();
      const unresolved=new Set<string>(layerBinaryOverrides.keys());for(const key of expertSliceOverlays.keys()){const parsed=parseExpertSliceKey(key);if(parsed)unresolved.add(parsed.tensorName);}
      return recordWmap(model, getResolvedFloats, { resolution, includeGradients,modifiedTensorNames,unresolvedComposedEdits:unresolved,effectiveDtypes:promotedDtypes });
    },
    [model, getResolvedFloats,modifiedTensorNames,layerBinaryOverrides,expertSliceOverlays,promotedDtypes],
  );

  const exportPatchedGradients = useCallback((): { bytes: Uint8Array; fileName: string } | null => {
    if (!gradModel) return null;
    const serializable: SerializableTensor[] = gradModel.tensors.map((t) => {
      const f = getGradientFloats(t.name);
      return {
        name: t.name,
        dtype: 'F32',
        logicalShape: t.logicalShape,
        rawBytes: f ? encodeFloat32ToTensorBytes(f, 'F32') : t.rawBytes!,
      };
    });
    const bytes = serializeSafetensors(gradModel.metadata, serializable);
    const base = gradModel.fileName.replace(/\.[^.]+$/, '');
    return { bytes, fileName: `${base}.patched.safetensors` };
  }, [gradModel, getGradientFloats]);

  return {
    model,
    activeDemoId,
    hfEnabled,
    loadingMessage,
    loadingPercent,
    errorMessage,
    setErrorMessage,
    hasRetryableLoad: lastFailedLoad !== null,
    cancelActiveLoad,
    retryLastFailedLoad,
    toast,
    hydrationRevision,
    hydratingTensorName,
    windowedTensors,
    workspaceTab,
    setWorkspaceTab,
    studioLens,
    setStudioLens,
    colormap,
    setColormap,
    selectedTensorName,
    selectTensor,
    activeTensor,
    activeFloats,
    activeBaseFloats,
    activeStats,
    activeBlockInspection,
    selectedCell,
    setSelectedCell,
    selectedRegion,
    setSelectedRegion,
    blastRadiusCoords,
    setBlastRadiusCoords,
    heightSource,
    setHeightSource,
    modifiedTensorNames,
    hasUnsavedEdits,
    unsavedEditSummary,
    pendingDiscardAction,
    cancelPendingDiscard,
    confirmPendingDiscard,
    promotedDtypes,
    metadataState,
    moeArchitecture,
    moeHealthReport,
    modifiedExperts,
    expertBinaryDiffs,
    moeTransfers,
    lastMoeWmapValidation,
    expertSliceOverlays,
    layerBinaryOverrides,
    moeClipboard,
    journal,
    redoStack,
    hasAnyNonFinite,
    gradModel,
    gradOverlays,
    compareModel,
    switchDemo,
    loadHuggingFaceRepo,
    loadLocalFile,
    loadLocalFiles,
    addMissingShards,
    loadWmapBytesStandalone,
    getBaseFloats,
    getBaseRawBytes,
    getResolvedFloats,
    getResolvedRawBytes,
    getResolvedDtype,
    flipScalarBit,
    editBlockField,
    patchRawTensorByte,
    flipRawTensorBit,
    editSingleCellFloat,
    runBulkTransform,
    promoteTensorPrecision,
    runAblation,
    readMoeExpertBytes,
    editMoeExpert,
    copyMoeExpertBinary,
    copyMoeLayerBinary,
    pasteMoeClipboard,
    loadCrossArchDonorSummary,
    mixCrossArchExpert,
    evaluateMoeLayerKL,
    cancelMoeLayerKL,
    evaluateMoeCrossLayerKLTrend,
    checkMoeStructuralCompatibility,
    generateMoeSwapConfidence,
    inspectMoeExpertDeepHealth,
    scanMoeLayerDeepHealth,
    cancelMoeLayerDeepHealth,
    buildMoeLayerAlignmentMap,
    evaluateMoeAlignedLayerExperts,
    executeMoeExpertStrategy,
    compareMoeExpertProfiles,
    findBestProfileDonorSlot,
    moexSessionVault,
    extractMoeExpertsToMoex,
    importLocalMoexFile,
    openMoexArchiveInStudio,
    injectMoexExpertIntoActiveModel,
    byotTelemetry,
    byotReport,
    loadByotTelemetryBytes,
    clearByotTelemetry,
    solveHopeForLayer,
    validateMoePatches,
    exportMoeWmap,
    revertMoeExpert,
    clearMoeClipboard,
    attachDemoGradients,
    attachLocalGradientFile,
    getGradientFloats,
    editGradientTensor,
    commitOfflineGradientStep,
    exportPatchedGradients,
    loadDemoCompareModel,
    loadLocalCompareFile,
    getCompareFloats,
    modelATensorIO,
    modelBTensorIO,
    applyModelMerge,
    updateMetadataEntry,
    deleteMetadataEntry,
    undo,
    redo,
    revertTensor,
    buildVerifiedExport,
    cancelExportVerification,
    generateWmapSnapshot,
    showToast,
  };
}

export type WeightLabStore = ReturnType<typeof useWeightLabStore>;
