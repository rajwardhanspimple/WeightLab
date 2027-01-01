import {
  buildBlobFromCompositeSegments,
  buildPriorityTensorSegments,
  PriorityBytePatch,
  segmentsSupportBlobSlice,
  toBlobPart,
} from './storage/byteSource';
import { formatBytes } from './visualization/colormaps';
import { buildSafetensorsHeader } from './formats/formatsCodec';
import type { StreamingSerializableTensor } from './formats/ggufCodec';
import {
  ByteSliceSource,
  CompositeByteSegment,
  createBlobByteSource,
  createCompositeByteSource,
  createMemoryByteSource,
  MetadataEntry,
  TensorRecord,
  UnifiedModel,
  VerificationReport,
} from './types';
import { verifyStreamingExportIntegrity } from './weightMath';

const TEXT_ENCODER = new TextEncoder();

export interface MergedStreamingTensorOptions {
  rawOverlay?: Uint8Array;
  isWindowed?: boolean;
  layerOverride?: CompositeByteSegment[];
  expertPatches?: PriorityBytePatch[];
}

export function buildMergedStreamingTensorSegments(
  orig: TensorRecord,
  st: StreamingSerializableTensor,
  options?: MergedStreamingTensorOptions,
): { segments: CompositeByteSegment[]; supportsBlobSlice: boolean } {
  const overRaw = options?.rawOverlay;
  const layerOverride = options?.layerOverride;
  const expertPatches = options?.expertPatches ?? [];
  if (expertPatches.length && st.dtype !== orig.dtype) {
    throw Error('Cannot apply expert bytes after a dtype change: ' + orig.name);
  }
  const hasWindowedRaw = Boolean(options?.isWindowed && overRaw);

  if (layerOverride || expertPatches.length > 0 || (hasWindowedRaw && overRaw)) {
    const baseSegments: CompositeByteSegment[] = layerOverride
      ? layerOverride
      : orig.rawBytes
        ? [{ kind: 'bytes', bytes: orig.rawBytes }]
        : orig.source
          ? [{ kind: 'slice', source: orig.source, start: orig.byteOffset, length: orig.byteLength }]
          : [];
    const patches = overRaw ? [...expertPatches, { offset: 0, bytes: overRaw, priority: 10 }] : expertPatches;
    const merged = buildPriorityTensorSegments({ totalLength: st.byteLength, baseSegments, patches });
    return { segments: merged, supportsBlobSlice: segmentsSupportBlobSlice(merged) };
  }

  if (st.rawBytes) {
    return { segments: [{ kind: 'bytes', bytes: st.rawBytes }], supportsBlobSlice: true };
  }
  if (st.source && st.sourceByteOffset !== undefined) {
    const segments: CompositeByteSegment[] = [
      { kind: 'slice', source: st.source, start: st.sourceByteOffset, length: st.byteLength },
    ];
    return { segments, supportsBlobSlice: segmentsSupportBlobSlice(segments) };
  }
  return { segments: [], supportsBlobSlice: true };
}

export interface ExportShardArtifact {
  fileName: string;
  blob?: Blob;
  bytes?: Uint8Array;
  streamSource: ByteSliceSource;
  report?: VerificationReport;
  kind: 'shard' | 'index';
  tensorCount?: number;
  modifiedTensorCount?: number;
}

export interface DirtyShardExportSummary {
  mode: 'dirty-shards' | 'merged';
  totalShards: number;
  dirtyShardNames: string[];
  untouchedShardNames: string[];
  indexUpdated: boolean;
  artifacts: ExportShardArtifact[];
}

export interface DirtyShardSafetensorsExportResult {
  blob?: Blob;
  streamSource: ByteSliceSource;
  fileName: string;
  report: VerificationReport;
  isStreamingExport: true;
  shardExport: DirtyShardExportSummary;
}

export async function buildDirtyShardSafetensorsExport(params: {
  model: UnifiedModel;
  streamTensors: StreamingSerializableTensor[];
  metadataState: MetadataEntry[];
  modifiedTensorNames: Set<string>;
  promotedTensorNames: Set<string>;
  rawOverlays: Map<string, Uint8Array>;
  windowedTensors: Set<string>;
  layerBinaryOverrides: Map<string, CompositeByteSegment[]>;
  getExpertPatches?: (orig: TensorRecord) => PriorityBytePatch[];
  hasAnyNonFinite: boolean;
  allowNonFinite: boolean;
}): Promise<DirtyShardSafetensorsExportResult> {
  const {
    model,
    streamTensors,
    metadataState,
    modifiedTensorNames,
    promotedTensorNames,
    rawOverlays,
    windowedTensors,
    layerBinaryOverrides,
    getExpertPatches,
    hasAnyNonFinite,
    allowNonFinite,
  } = params;

  const sourceFiles = model.sourceFiles ?? [];
  const sourceFileByName = new Map(sourceFiles.map((sf) => [sf.name, sf]));
  const shardItemsMap = new Map<string, { orig: TensorRecord; st: StreamingSerializableTensor; expertPatches: PriorityBytePatch[] }[]>();
  for (const sf of sourceFiles) shardItemsMap.set(sf.name, []);

  const fallbackShardName = sourceFiles[0]?.name ?? model.fileName;
  for (let i = 0; i < model.tensors.length; i++) {
    const orig = model.tensors[i];
    const shardName = orig.sourceShardName ?? fallbackShardName;
    let list = shardItemsMap.get(shardName);
    if (!list) {
      list = [];
      shardItemsMap.set(shardName, list);
    }
    list.push({ orig, st: streamTensors[i], expertPatches: getExpertPatches ? getExpertPatches(orig) : [] });
  }

  const orderedShardNames = Array.from(shardItemsMap.keys());
  const hasMetadataEdits = metadataState.some((m) => Boolean(m.isModified || m.isAdded || m.isDeleted));
  const shardMetadata = metadataState.filter((m) => !(m.key === 'safetensors.shards' && !m.isModified && !m.isAdded));

  const dirtyShardNames: string[] = [];
  const untouchedShardNames: string[] = [];
  for (const shardName of orderedShardNames) {
    const items = shardItemsMap.get(shardName)!;
    const isDirty =
      hasMetadataEdits ||
      items.some(
        ({ orig, expertPatches }) =>
          modifiedTensorNames.has(orig.name) ||
          promotedTensorNames.has(orig.name) ||
          rawOverlays.has(orig.name) ||
          layerBinaryOverrides.has(orig.name) ||
          expertPatches.length > 0,
      );
    (isDirty ? dirtyShardNames : untouchedShardNames).push(shardName);
  }

  const artifacts: ExportShardArtifact[] = [];
  const shardReports: VerificationReport[] = [];
  let indexUpdated = hasMetadataEdits;

  for (const shardName of dirtyShardNames) {
    const items = shardItemsMap.get(shardName)!;
    const { headerBytes } = buildSafetensorsHeader(shardMetadata, items.map((x) => x.st));
    const compositeSegments: CompositeByteSegment[] = [{ kind: 'bytes', bytes: headerBytes }];
    const shardEdits = new Map<string, { offset: number; bytes: Uint8Array }[]>();
    let allSupportBlobSlice = true;

    for (const { orig, st, expertPatches } of items) {
      const { segments, supportsBlobSlice } = buildMergedStreamingTensorSegments(orig, st, {
        rawOverlay: rawOverlays.get(orig.name),
        isWindowed: windowedTensors.has(orig.name),
        layerOverride: layerBinaryOverrides.get(orig.name),
        expertPatches,
      });
      let offset = 0;
      const spans: { offset: number; bytes: Uint8Array }[] = [];
      for (const seg of segments) {
        if (seg.kind === 'bytes' && modifiedTensorNames.has(st.name)) {
          spans.push({ offset, bytes: seg.bytes });
        }
        offset += seg.kind === 'bytes' ? seg.bytes.length : seg.length;
        compositeSegments.push(seg);
      }
      if (offset !== st.byteLength) throw Error('Incomplete streaming payload: ' + st.name);
      if (spans.length) shardEdits.set(st.name, spans);
      if (!supportsBlobSlice) allSupportBlobSlice = false;
      if (orig.byteLength !== st.byteLength || orig.dtype.toUpperCase() !== st.dtype.toUpperCase()) {
        indexUpdated = true;
      }
    }

    const blob = allSupportBlobSlice ? buildBlobFromCompositeSegments(compositeSegments) : undefined;
    const streamSource = blob
      ? createBlobByteSource(blob, shardName)
      : createCompositeByteSource(compositeSegments, shardName);
    const origSourceFile = sourceFileByName.get(shardName);
    if (origSourceFile && streamSource.size !== origSourceFile.size) indexUpdated = true;

    const shardModified = new Set(items.filter((x) => modifiedTensorNames.has(x.orig.name)).map((x) => x.orig.name));
    const shardPromoted = new Set(items.filter((x) => promotedTensorNames.has(x.orig.name)).map((x) => x.orig.name));
    const shardReport = await verifyStreamingExportIntegrity(
      { ...model, fileName: shardName, byteSize: origSourceFile?.size ?? streamSource.size, tensors: items.map((x) => x.orig) },
      streamSource,
      'safetensors',
      shardModified,
      shardPromoted,
      hasAnyNonFinite,
      allowNonFinite,
      shardMetadata,
      shardEdits,
    );
    shardReports.push(shardReport);
    artifacts.push({
      fileName: shardName,
      blob,
      streamSource,
      report: shardReport,
      kind: 'shard',
      tensorCount: items.length,
      modifiedTensorCount: shardModified.size,
    });
  }

  indexUpdated = dirtyShardNames.length > 0 && indexUpdated;
  if (indexUpdated) {
    const weightMap: Record<string, string> = {};
    let totalSize = 0;
    for (const [shardName, items] of shardItemsMap) {
      for (const { orig, st } of items) {
        weightMap[orig.name] = shardName;
        totalSize += st.byteLength;
      }
    }
    const indexBytes = TEXT_ENCODER.encode(`${JSON.stringify({ metadata: { total_size: totalSize }, weight_map: weightMap }, null, 2)}\n`);
    artifacts.push({
      fileName: 'model.safetensors.index.json',
      bytes: indexBytes,
      blob: new Blob([toBlobPart(indexBytes)], { type: 'application/json' }),
      streamSource: createMemoryByteSource(indexBytes, 'model.safetensors.index.json'),
      kind: 'index',
    });
  }

  const blockedNoEdits = dirtyShardNames.length === 0 && hasAnyNonFinite && !allowNonFinite;
  const invariantChecks: { name: string; passed: boolean; detail: string }[] = [
    {
      name: 'Dirty-Shard SafeTensors Scope',
      passed: true,
      detail: `${dirtyShardNames.length}/${orderedShardNames.length} shard(s) exported; ${untouchedShardNames.length} untouched shard(s) preserved.${indexUpdated ? ' Updated model.safetensors.index.json emitted.' : ''}`,
    },
  ];
  if (blockedNoEdits) {
    invariantChecks.push({ name: 'Finite Weights Guard (NaN / ±Inf)', passed: false, detail: 'Export blocked: non-finite weights.' });
  }
  shardReports.forEach((rep, i) => {
    for (const chk of rep.invariantChecks) {
      invariantChecks.push({ name: `[${dirtyShardNames[i]}] ${chk.name}`, passed: chk.passed, detail: chk.detail });
    }
  });

  const sumReports = (fn: (r: VerificationReport) => number) => shardReports.reduce((s, r) => s + fn(r), 0);
  const report: VerificationReport = {
    passed: !blockedNoEdits && shardReports.every((r) => r.passed),
    format: 'safetensors',
    exportedBytes: artifacts.reduce((sum, a) => sum + a.streamSource.size, 0),
    isStreamingExport: true,
    sampledUntouchedCount: sumReports((r) => r.sampledUntouchedCount ?? 0),
    untouchedSkipped: sumReports((r) => r.untouchedSkipped ?? 0),
    invariantChecks,
    untouchedTensorCount: dirtyShardNames.length ? sumReports((r) => r.untouchedTensorCount) : model.tensors.length,
    verifiedUntouchedCount: dirtyShardNames.length ? sumReports((r) => r.verifiedUntouchedCount) : model.tensors.length,
    modifiedTensorCount: sumReports((r) => r.modifiedTensorCount),
    hasNonFiniteBlocked: blockedNoEdits || shardReports.some((r) => r.hasNonFiniteBlocked),
    tensorDigests: shardReports.flatMap((r) => r.tensorDigests),
  };

  const primary = artifacts[0];
  return {
    blob: primary?.blob,
    streamSource: primary?.streamSource ?? createMemoryByteSource(new Uint8Array(0), model.fileName),
    fileName: primary?.fileName ?? model.fileName,
    report,
    isStreamingExport: true,
    shardExport: {
      mode: 'dirty-shards',
      totalShards: orderedShardNames.length,
      dirtyShardNames,
      untouchedShardNames,
      indexUpdated,
      artifacts,
    },
  };
}

export interface SaveFilePickerWindow {
  showSaveFilePicker?: (opts?: { suggestedName?: string }) => Promise<{
    createWritable: () => Promise<{
      write: (chunk: BufferSource) => Promise<void>;
      close: () => Promise<void>;
      abort: () => Promise<void>;
    }>;
  }>;
}

export interface StreamableArtifact {
  fileName: string;
  blob?: Blob;
  bytes?: Uint8Array;
  streamSource: ByteSliceSource;
  isStreamingExport: boolean;
  report: { passed: boolean };
}

export const MAX_FALLBACK_BLOB_BYTES = 1.5 * 1024 * 1024 * 1024;
const STREAM_CHUNK_BYTES = 4 * 1024 * 1024;

export function downloadBlob(blob: Blob, fileName: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export function downloadBytes(bytes: Uint8Array, fileName: string) {
  downloadBlob(new Blob([toBlobPart(bytes)], { type: 'application/octet-stream' }), fileName);
}

async function forEachStreamChunk(
  source: ByteSliceSource,
  onProgress: (pct: number) => void,
  onChunk: (chunk: Uint8Array<ArrayBuffer>) => Promise<void> | void,
) {
  const total = source.size;
  for (let off = 0; off < total; off += STREAM_CHUNK_BYTES) {
    const end = Math.min(total, off + STREAM_CHUNK_BYTES);
    await onChunk(toBlobPart(await source.readSlice(off, end)));
    onProgress(Math.round((end / Math.max(1, total)) * 100));
  }
}

export async function streamArtifactToDisk(
  artifact: StreamableArtifact,
  onProgress: (pct: number) => void,
  opts?: {
    win?: SaveFilePickerWindow;
    onDownloadBlob?: (blob: Blob, fileName: string) => void;
    onDownloadBytes?: (bytes: Uint8Array, fileName: string) => void;
  },
): Promise<'picker' | 'blob'> {
  if (!artifact.report.passed) throw new Error('Save blocked: artifact verification did not pass.');
  const win = opts?.win ?? (typeof window !== 'undefined' ? (window as SaveFilePickerWindow) : undefined);
  const emitBlob = opts?.onDownloadBlob ?? downloadBlob;
  const emitBytes = opts?.onDownloadBytes ?? downloadBytes;
  const total = artifact.streamSource.size;

  if (artifact.isStreamingExport && typeof win?.showSaveFilePicker === 'function') {
    const writable = await (await win.showSaveFilePicker({ suggestedName: artifact.fileName })).createWritable();
    try {
      await forEachStreamChunk(artifact.streamSource, onProgress, (chunk) => writable.write(chunk));
      await writable.close();
      return 'picker';
    } catch (err) {
      await writable.abort().catch(() => {});
      throw err;
    }
  }
  if (artifact.blob) {
    emitBlob(artifact.blob, artifact.fileName);
    return 'blob';
  }
  if (artifact.bytes) {
    emitBytes(artifact.bytes, artifact.fileName);
    return 'blob';
  }
  if (artifact.isStreamingExport && total <= MAX_FALLBACK_BLOB_BYTES) {
    const parts: BlobPart[] = [];
    await forEachStreamChunk(artifact.streamSource, onProgress, (chunk) => {
      parts.push(chunk);
    });
    emitBlob(new Blob(parts, { type: 'application/octet-stream' }), artifact.fileName);
    return 'blob';
  }
  throw new Error(
    `Artifact (${formatBytes(total)}) exceeds browser Blob fallback limit (1.5 GB) and File System Access API (showSaveFilePicker) is unavailable in this browser context.`,
  );
}
