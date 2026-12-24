import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ColormapName } from '../core/colormaps';
import {
  DEMO_FIXTURES,
  DemoModelId,
  loadDemoGradientModel,
  loadDemoModel,
  loadDemoVariantB,
} from '../core/demoModels';
import {
  CrossLayerKLTrendReport,
  evaluateCrossLayerKLTrend,
  evaluateLayerExpertsKL,
  evaluateModelStructuralCompatibility,
  generateSwapConfidenceReport,
  LayerKLEvaluationReport,
  ModelStructuralCompatibilityReport,
  SwapConfidenceReport,
} from '../core/expertEvaluator';
import {
  AlignedExpertCandidate,
  buildLayerAlignmentMap,
  CompiledExpertStrategyPlan,
  evaluateAlignedLayerExperts,
  ModelLayerAlignmentMap,
} from '../core/expertStrategy';
import {
  ComparativeExpertProfileReport,
  computeComparativeExpertProfile,
  findBestMatchingDonorSlot,
} from '../core/expertProfile';
import {
  checkMoexInjectionCompatibility,
  extractExpertsToMoex,
  moexArchiveToUnifiedModel,
  MoEXExtractedExpertRecord,
  MoEXExtractionOptions,
  MoEXExtractionResult,
  parseMoex,
  ParsedMoEXArchive,
} from '../core/moexCodec';
import {
  detectModelFormat,
  detectModelFormatFromFile,
  parseGGUF,
  parseGGUFStreaming,
  parseNpy,
  parseONNX,
  parseSafetensors,
  parseSafetensorsStreaming,
  parseShardedSafetensorsFiles,
  serializeNpy,
  serializeONNX,
  serializeSafetensors,
  serializeSafetensorsStreamingParts,
} from '../core/formatsCodec';
import {
  buildGGUFHeaderBytes,
  SerializableTensor,
  serializeGGUF,
  serializeGGUFStreamingParts,
  StreamingSerializableTensor,
} from '../core/ggufCodec';
import {
  decodeTensorBytesToFloat32,
  dequantizeBlock,
  encodeFloat32ToTensorBytes,
  encodeScalarFloatBytes,
  getDtypeSpecForName,
  inspectTensorBlock,
  patchQuantizedBlockField,
  quantizeBlock,
  toggleIEEE754Bit,
} from '../core/quantCodecs';
import {
  BlockInspectionResult,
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
  applyBulkOp,
  applyGradientOp,
  applyHeadAblation,
  applyOfflineGradientStep,
  BulkOpSpec,
  computeTensorStats,
  GradientOpSpec,
  MergeMethod,
  mergeTensorArrays,
  verifyExportIntegrity,
  verifyStreamingExportIntegrity,
} from '../core/weightMath';
import {
  adaptOrSpliceExpertBytes,
  analyzeMoEExpertHealth,
  buildCompositeSegmentsWithExpertPatches,
  captureFullLayerClipboard,
  captureSingleExpertClipboard,
  computeExpertBinaryDiff,
  CrossArchAlignmentMethod,
  CrossArchDonorSummary,
  extractMoEArchitecture,
  inspectCrossArchDonorModel,
  makeExpertIdKey,
  makeExpertSliceKey,
  MoEArchitectureInfo,
  MoEClipboardPayload,
  MoEExpertBinaryDiff,
  MoEExpertEditOp,
  MoEExpertStatus,
  MoEHealthReport,
  MoEProjectionKey,
  MoETransferProvenance,
  parseExpertSliceKey,
  readExpertProjectionBytes,
  resolveMoEProjectionTensor,
  transformExpertBinarySlice,
  transplantCrossArchExpert,
} from '../core/moeEngine';
import {
  MoEWmapValidationReport,
  parseWmap,
  recordMoEWmap,
  recordWmap,
  resolveBaseTensorFloats,
  validateMoECrossModelPatches,
} from '../core/wmapCodec';

const STREAMING_THRESHOLD_BYTES = 16 * 1024 * 1024; // 16 MB+ files use zero-RAM File.slice streaming
const MAX_HYDRATED_TENSOR_BYTES = 32 * 1024 * 1024; // Full hydration up to 32 MB/tensor (covers 100% of Inkling-2-Mini layer matrices); giant embeddings use 8 MB block-aligned window
const WINDOWED_HYDRATE_BYTES = 8 * 1024 * 1024;
const MAX_RAW_LRU_BYTES = 192 * 1024 * 1024; // Bounded 192 MB LRU cache for disk-backed models

export interface ExportArtifactResult {
  bytes?: Uint8Array;
  blob?: Blob;
  streamSource: ByteSliceSource;
  fileName: string;
  report: VerificationReport;
  isStreamingExport: boolean;
}

export type WorkspaceTab = 'studio' | 'moe' | 'gradients' | 'ablation' | 'diff' | 'metadata';
export type StudioLens = '3d-model' | '3d-neurons' | '3d-heightmap' | 'dag' | 'heatmap' | 'distribution' | 'grid';

export function useWeightLabStore() {
  const [model, setModel] = useState<UnifiedModel | null>(null);
  const [activeDemoId, setActiveDemoId] = useState<DemoModelId | 'custom'>('inkling_26b_nvfp4');
  const [loadingMessage, setLoadingMessage] = useState<string | null>('Loading Inkling-2-Mini 26B NVFP4 (26.07B full parameters)...');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [toast, setToast] = useState<{ kind: 'info' | 'success' | 'warn' | 'error'; text: string } | null>(null);

  const [workspaceTab, setWorkspaceTab] = useState<WorkspaceTab>('studio');
  const [studioLens, setStudioLens] = useState<StudioLens>('3d-model');
  const [colormap, setColormap] = useState<ColormapName>('cyan_amber');
  const [selectedTensorName, setSelectedTensorName] = useState<string>('');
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
  const [rawOverlays, setRawOverlays] = useState<Map<string, Uint8Array>>(new Map());
  const [promotedDtypes, setPromotedDtypes] = useState<Map<string, string>>(new Map());
  const [metadataState, setMetadataState] = useState<MetadataEntry[]>([]);

  // Sparse Per-Expert MoE binary overlays & persistent cross-model MoE clipboard
  const [expertSliceOverlays, setExpertSliceOverlays] = useState<Map<string, Uint8Array>>(new Map());
  const [layerBinaryOverrides, setLayerBinaryOverrides] = useState<Map<string, CompositeByteSegment[]>>(new Map());
  const [modifiedExperts, setModifiedExperts] = useState<Map<string, MoEExpertStatus>>(new Map());
  const [expertBinaryDiffs, setExpertBinaryDiffs] = useState<Map<string, MoEExpertBinaryDiff>>(new Map());
  const [moeTransfers, setMoeTransfers] = useState<MoETransferProvenance[]>([]);
  const [lastMoeWmapValidation, setLastMoeWmapValidation] = useState<MoEWmapValidationReport | null>(null);
  const [moeClipboard, setMoeClipboard] = useState<MoEClipboardPayload | null>(null);
  const [moexSessionVault, setMoexSessionVault] = useState<
    { id: string; fileName: string; bytes: Uint8Array; archive: ParsedMoEXArchive }[]
  >([]);
  const donorModelCacheRef = useRef<Map<string, UnifiedModel>>(new Map());

  // Monotonic reversible journal (Undo/Redo)
  const [journal, setJournal] = useState<JournalEntry[]>([]);
  const [redoStack, setRedoStack] = useState<JournalEntry[]>([]);
  const seqRef = useRef(1);

  // Secondary attached contexts
  const [gradModel, setGradModel] = useState<UnifiedModel | null>(null);
  const [gradOverlays, setGradOverlays] = useState<Map<string, Float32Array>>(new Map());
  const [compareModel, setCompareModel] = useState<UnifiedModel | null>(null);

  // Cached base float decodes & bounded LRU raw-byte cache for multi-GB disk-backed models
  const baseFloatCacheRef = useRef<Map<string, Float32Array>>(new Map());
  const rawLruCacheRef = useRef<Map<string, Uint8Array>>(new Map());
  const rawLruBytesRef = useRef<number>(0);
  const gradFloatCacheRef = useRef<Map<string, Float32Array>>(new Map());
  const compareFloatCacheRef = useRef<Map<string, Float32Array>>(new Map());
  const [hydrationRevision, setHydrationRevision] = useState(0);
  const [hydratingTensorName, setHydratingTensorName] = useState<string | null>(null);
  const [windowedTensors, setWindowedTensors] = useState<Set<string>>(new Set());

  const showToast = useCallback((kind: 'info' | 'success' | 'warn' | 'error', text: string) => {
    setToast({ kind, text });
  }, []);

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
      const isWindowed = preferred.byteLength > MAX_HYDRATED_TENSOR_BYTES;
      const readLen = isWindowed
        ? Math.max(blockBytes, Math.floor(WINDOWED_HYDRATE_BYTES / blockBytes) * blockBytes)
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
    ) => {
      baseFloatCacheRef.current.clear();
      rawLruCacheRef.current.clear();
      rawLruBytesRef.current = 0;

      const initialWindowed = new Set<string>();
      if (preloadedRaw) {
        rawLruCacheRef.current.set(preloadedRaw.name, preloadedRaw.bytes);
        rawLruBytesRef.current = preloadedRaw.bytes.byteLength;
        if (preloadedRaw.isWindowed) initialWindowed.add(preloadedRaw.name);
      }

      setWindowedTensors(initialWindowed);
      setHydratingTensorName(null);
      setModel(loaded);
      setActiveDemoId(demoTag);
      setFloatOverlays(new Map());
      setRawOverlays(new Map());
      setPromotedDtypes(new Map());
      setExpertSliceOverlays(new Map());
      setLayerBinaryOverrides(new Map());
      setModifiedExperts(new Map());
      setExpertBinaryDiffs(new Map());
      setMoeTransfers([]);
      setLastMoeWmapValidation(null);
      setMetadataState(loaded.metadata.map((m) => ({ ...m })));
      setJournal([]);
      setRedoStack([]);
      seqRef.current = 1;
      setBlastRadiusCoords([]);
      setErrorMessage(null);
      setHeightSource('weights');
      setHydrationRevision((r) => r + 1);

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
    [pickPreferredTensor],
  );

  // Boot directly into Inkling-2-Mini 26B NVFP4 (26.07B full parameters across all 435 tensors) in a single fast pass
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const m = await loadDemoModel('inkling_26b_nvfp4');
        const preloaded = await prehydratePreferredTensor(m);
        if (!alive) return;
        activateModel(m, 'inkling_26b_nvfp4', preloaded);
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

  const switchDemo = useCallback(
    async (id: DemoModelId) => {
      try {
        setLoadingMessage(
          id === 'inkling_26b_nvfp4'
            ? 'Loading Inkling-2-Mini 26B NVFP4 (26.07B full parameters)...'
            : id === 'qwen4_35b_a3b_nvfp4'
              ? 'Loading Qwen4-35B-A3B NVFP4 (35.36B MoE · 3.03B active)...'
              : id === 'qwen4_35b_a3b_coder_nvfp4'
                ? 'Loading Qwen4-35B-A3B-Coder NVFP4 (35.36B Coding MoE · 128 Experts)...'
                : id === 'bigllm_26b_stream'
                  ? 'Loading Inkling-2-Mini 26B Q4_K_M (26.07B full parameters)...'
                  : id === 'bigllm_2b_stream'
                    ? 'Loading Inkling-2-Mini 2B (1.73B full parameters)...'
                    : `Loading ${id}...`,
        );
        const loaded = await loadDemoModel(id);
        const preloaded = await prehydratePreferredTensor(loaded);
        activateModel(loaded, id, preloaded);
        if (loaded.format === 'wmap') {
          setStudioLens('3d-model');
        }
        setLoadingMessage(null);
        showToast('success', `Loaded ${loaded.fileName} (${loaded.tensors.length} tensors)`);
      } catch (err) {
        setErrorMessage(err instanceof Error ? err.message : String(err));
        setLoadingMessage(null);
      }
    },
    [activateModel, prehydratePreferredTensor, showToast],
  );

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
    const isWindowed = rec.byteLength > MAX_HYDRATED_TENSOR_BYTES;
    const readLen = isWindowed
      ? Math.max(blockBytes, Math.floor(WINDOWED_HYDRATE_BYTES / blockBytes) * blockBytes)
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
              // Compute a fast sampled RMS from the first 1-2 blocks
              const sampleElems = Math.min(t.elementCount, Math.max(64, spec.blockElements * 2));
              const sampleFloats = decodeTensorBytesToFloat32(head, t.dtype, sampleElems, 512);
              let sumSq = 0;
              let cnt = 0;
              for (let k = 0; k < sampleFloats.length; k++) {
                const v = sampleFloats[k];
                if (Number.isFinite(v)) {
                  sumSq += v * v;
                  cnt++;
                }
              }
              t.previewRms = cnt > 0 ? Math.sqrt(sumSq / cnt) : 0.16;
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

  const loadLocalFiles = useCallback(
    async (fileList: File[] | FileList) => {
      const files = Array.from(fileList);
      if (files.length === 0) return;
      try {
        setErrorMessage(null);
        const stFiles = files.filter((f) => f.name.toLowerCase().endsWith('.safetensors'));
        const hasIndex = files.some((f) => f.name.toLowerCase().endsWith('.index.json'));

        // Multi-shard SafeTensors selection (e.g. model-00001-of-00004.safetensors + index.json)
        if (stFiles.length > 1 || (stFiles.length === 1 && hasIndex)) {
          setLoadingMessage(`Streaming headers across ${stFiles.length} SafeTensors shard(s)...`);
          const parsed = await parseShardedSafetensorsFiles(files);
          activateModel(parsed, 'custom');
          setLoadingMessage(null);
          showToast(
            'success',
            `Streamed ${parsed.fileName} (${parsed.tensors.length} tensors · zero-RAM disk mode)`,
          );
          return;
        }

        const file = files[0];
        setLoadingMessage(`Inspecting ${file.name}...`);
        const fmt = await detectModelFormatFromFile(file);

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
          const buf = await file.arrayBuffer();
          const bytes = new Uint8Array(buf);
          if (fmt === 'gguf') parsed = parseGGUF(bytes, file.name);
          else if (fmt === 'moex') {
            const archive = await parseMoex(bytes, file.name);
            setMoexSessionVault((prev) => [
              { id: `moex_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`, fileName: file.name, bytes, archive },
              ...prev.slice(0, 11),
            ]);
            parsed = moexArchiveToUnifiedModel(archive);
          } else if (fmt === 'safetensors') parsed = parseSafetensors(bytes, file.name);
          else if (fmt === 'onnx') parsed = parseONNX(bytes, file.name);
          else if (fmt === 'npy') parsed = parseNpy(bytes, file.name);
          else parsed = await parseWmap(bytes, file.name);
        }

        activateModel(parsed, 'custom');
        setLoadingMessage(null);
        showToast(
          'success',
          parsed.isDiskBacked
            ? `Streamed ${file.name} (${parsed.tensors.length} tensors · disk-backed zero-RAM mode)`
            : `Parsed ${file.name} as ${parsed.formatVersion}`,
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setErrorMessage(`Failed to open model: ${msg}`);
        setLoadingMessage(null);
        showToast('error', msg);
      }
    },
    [activateModel, showToast],
  );

  const loadLocalFile = useCallback(
    async (file: File) => {
      return loadLocalFiles([file]);
    },
    [loadLocalFiles],
  );

  const loadWmapBytesStandalone = useCallback(
    async (bytes: Uint8Array, fileName: string) => {
      const parsed = await parseWmap(bytes, fileName);
      activateModel(parsed, 'custom');
      setWorkspaceTab('studio');
      setStudioLens('3d-model');
      showToast('success', `Loaded standalone .wmap 3D topography (${parsed.tensors.length} tensors, zero raw weights)`);
    },
    [activateModel, showToast],
  );

  const getBaseFloats = useCallback(
    (tensorName: string): Float32Array => {
      if (!model) return new Float32Array(0);
      const cached = baseFloatCacheRef.current.get(tensorName);
      if (cached) return cached;
      const rec = model.tensors.find((t) => t.name === tensorName);
      if (!rec) return new Float32Array(0);
      if (rec.wmapTile) return rec.wmapTile.signedMean;
      const raw = rawLruCacheRef.current.get(tensorName) ?? rec.rawBytes;
      if (!raw || raw.byteLength === 0) return new Float32Array(0);
      const decoded = decodeTensorBytesToFloat32(raw, rec.dtype, rec.elementCount);
      baseFloatCacheRef.current.set(tensorName, decoded);
      return decoded;
    },
    [model, hydrationRevision],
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
      return model?.tensors.find((t) => t.name === tensorName)?.rawBytes;
    },
    [model, hydrationRevision],
  );

  const getResolvedRawBytes = useCallback(
    (tensorName: string): Uint8Array => {
      const over = rawOverlays.get(tensorName);
      if (over) return over;
      const lru = rawLruCacheRef.current.get(tensorName);
      if (lru) return lru;
      const rec = model?.tensors.find((t) => t.name === tensorName);
      return rec?.rawBytes ?? new Uint8Array(0);
    },
    [model, rawOverlays, hydrationRevision],
  );

  const getResolvedDtype = useCallback(
    (tensorName: string): string => {
      const prom = promotedDtypes.get(tensorName);
      if (prom) return prom;
      return model?.tensors.find((t) => t.name === tensorName)?.dtype ?? 'F32';
    },
    [model, promotedDtypes],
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
    if (!activeTensor || activeTensor.wmapTile) return null;
    const raw = getResolvedRawBytes(activeTensor.name);
    if (raw.byteLength === 0) return null;
    const dtype = getResolvedDtype(activeTensor.name);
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

  const moeArchitecture: MoEArchitectureInfo | null = useMemo(() => {
    if (!model) return null;
    return extractMoEArchitecture(model, modifiedExperts);
  }, [model, modifiedExperts]);

  const moeHealthReport: MoEHealthReport | null = useMemo(() => {
    if (!moeArchitecture) return null;
    return analyzeMoEExpertHealth(moeArchitecture, modifiedExperts, expertBinaryDiffs);
  }, [moeArchitecture, modifiedExperts, expertBinaryDiffs]);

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

  const hasAnyNonFinite = useMemo(() => {
    for (const arr of floatOverlays.values()) {
      for (let i = 0; i < arr.length; i++) {
        if (!Number.isFinite(arr[i])) return true;
      }
    }
    return false;
  }, [floatOverlays]);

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

  const pushJournal = useCallback((entry: Omit<JournalEntry, 'id' | 'seq' | 'timestamp'>) => {
    const seq = seqRef.current++;
    const full: JournalEntry = {
      ...entry,
      id: `je_${seq}_${Date.now()}`,
      seq,
      timestamp: Date.now(),
    };
    setJournal((prev) => [full, ...prev]);
    setRedoStack([]);
  }, []);

  // ---- Mode 1A: IEEE-754 Bit Toggle ----
  const flipScalarBit = useCallback(
    (msbBitIndex: number) => {
      if (!model || !activeTensor || model.isReadOnly) return;
      const dtype = getResolvedDtype(activeTensor.name);
      const spec = getDtypeSpecForName(dtype);
      if (!spec.supportsBitEdit) return;

      const rawBefore = new Uint8Array(getResolvedRawBytes(activeTensor.name));
      const floatBefore = new Float32Array(getResolvedFloats(activeTensor.name));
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

      setRawOverlays((prev) => new Map(prev).set(activeTensor.name, rawAfter));
      setFloatOverlays((prev) => new Map(prev).set(activeTensor.name, floatAfter));
      pushJournal({
        tensorName: activeTensor.name,
        editMode: 'binary_bit',
        summary: `Flipped ${dtype} bit #${msbBitIndex} at [${selectedCell.row}, ${selectedCell.col}] → ${nextBits.rawHex}`,
        affectedCount: 1,
        maxAbsDelta: Number.isFinite(delta) ? delta : Infinity,
        hasNonFinite: nextBits.isNaN || nextBits.isInf,
        beforeFloat: floatBefore,
        afterFloat: floatAfter,
        beforeRaw: rawBefore,
        afterRaw: rawAfter,
      });

      if (nextBits.isNaN || nextBits.isInf) {
        showToast('warn', `Non-finite ${nextBits.isNaN ? 'NaN' : '±Inf'} created at [${selectedCell.row}, ${selectedCell.col}]`);
      }
    },
    [model, activeTensor, getResolvedDtype, getResolvedRawBytes, getResolvedFloats, selectedRegion.outerIndex, selectedCell, pushJournal, showToast],
  );

  // ---- Mode 1B: Raw GGUF Quantized Block Field Edit (Zero-Bleed Nibble or Blast-Radius Scale) ----
  const editBlockField = useCallback(
    (fieldId: string, newValue: number) => {
      if (!model || !activeTensor || !activeBlockInspection || model.isReadOnly) return;
      const dtype = getResolvedDtype(activeTensor.name);
      const rawBefore = new Uint8Array(getResolvedRawBytes(activeTensor.name));
      const floatBefore = new Float32Array(getResolvedFloats(activeTensor.name));

      const patched = patchQuantizedBlockField(activeBlockInspection, fieldId, newValue);
      const rawAfter = new Uint8Array(rawBefore);
      const blockStartByte = activeBlockInspection.blockIndex * activeBlockInspection.blockByteLength;
      rawAfter.set(patched.newBlockBytes, blockStartByte);

      const floatAfter = new Float32Array(floatBefore);
      const blockStartElem = activeBlockInspection.blockIndex * activeBlockInspection.blockElements;
      for (let i = 0; i < patched.afterValues.length && blockStartElem + i < floatAfter.length; i++) {
        floatAfter[blockStartElem + i] = patched.afterValues[i];
      }

      setRawOverlays((prev) => new Map(prev).set(activeTensor.name, rawAfter));
      setFloatOverlays((prev) => new Map(prev).set(activeTensor.name, floatAfter));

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
        beforeFloat: floatBefore,
        afterFloat: floatAfter,
        beforeRaw: rawBefore,
        afterRaw: rawAfter,
      });
      showToast('success', `Patched ${fieldId}: ${patched.affectedCount} weight(s) affected (max |Δ| = ${patched.maxAbsDelta.toExponential(2)})`);
    },
    [model, activeTensor, activeBlockInspection, getResolvedDtype, getResolvedRawBytes, getResolvedFloats, pushJournal, showToast],
  );

  // ---- Mode 1C: Direct Raw Tensor Byte / Single Bit Edit (from 3D Tensor Binary & Code Editor) ----
  const patchRawTensorByte = useCallback(
    (tensorName: string, byteIndex: number, newByteValue: number, summaryOverride?: string) => {
      if (!model || model.isReadOnly) return;
      const rec = model.tensors.find((t) => t.name === tensorName);
      if (!rec) return;
      const rawBefore = new Uint8Array(getResolvedRawBytes(tensorName));
      if (byteIndex < 0 || byteIndex >= rawBefore.byteLength) return;

      const clamped = Math.max(0, Math.min(255, Math.round(newByteValue))) & 0xff;
      const oldByte = rawBefore[byteIndex];
      if (clamped === oldByte) return;

      const dtype = getResolvedDtype(tensorName);
      const spec = getDtypeSpecForName(dtype);
      const floatBefore = new Float32Array(getResolvedFloats(tensorName));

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

      setRawOverlays((prev) => new Map(prev).set(tensorName, rawAfter));
      setFloatOverlays((prev) => new Map(prev).set(tensorName, floatAfter));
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
        beforeFloat: floatBefore,
        afterFloat: floatAfter,
        beforeRaw: rawBefore,
        afterRaw: rawAfter,
      });

      if (hasNonFinite) {
        showToast('warn', `Byte patch 0x${oldHex}→0x${newHex} produced non-finite value(s) in block #${blockIdx}`);
      } else {
        showToast('success', `Byte #${byteIndex} patched 0x${oldHex}→0x${newHex} (${Math.max(1, affectedCount)} weight${affectedCount === 1 ? '' : 's'} updated)`);
      }
    },
    [model, getResolvedRawBytes, getResolvedDtype, getResolvedFloats, pushJournal, showToast],
  );

  const flipRawTensorBit = useCallback(
    (tensorName: string, byteIndex: number, bitIndexFromMsb: number) => {
      const raw = getResolvedRawBytes(tensorName);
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
    [getResolvedRawBytes, patchRawTensorByte],
  );

  // Helper: commit modified Float32Array with single-block or full-tensor re-encoding
  const commitFloatEdit = useCallback(
    (
      tensorName: string,
      nextFloats: Float32Array,
      editMode: JournalEntry['editMode'],
      summary: string,
      affectedCount: number,
      maxAbsDelta: number,
      hasNonFinite: boolean,
    ) => {
      if (!model || model.isReadOnly) return;
      const rec = model.tensors.find((t) => t.name === tensorName);
      if (!rec) return;
      const dtype = getResolvedDtype(tensorName);
      const floatBefore = new Float32Array(getResolvedFloats(tensorName));
      const rawBefore = new Uint8Array(getResolvedRawBytes(tensorName));

      // Re-encode into active dtype so raw bytes & decoded floats stay bit-exact!
      const rawAfter = encodeFloat32ToTensorBytes(nextFloats, dtype);
      const reDecoded = decodeTensorBytesToFloat32(rawAfter, dtype, rec.elementCount);

      let quantErr = 0;
      for (let i = 0; i < reDecoded.length; i++) {
        const e = Math.abs(reDecoded[i] - nextFloats[i]);
        if (Number.isFinite(e) && e > quantErr) quantErr = e;
      }

      setRawOverlays((prev) => new Map(prev).set(tensorName, rawAfter));
      setFloatOverlays((prev) => new Map(prev).set(tensorName, reDecoded));

      const quantNote =
        getDtypeSpecForName(dtype).blockElements > 1 ? ` [re-encoded ${dtype}, max quant err ${quantErr.toExponential(2)}]` : '';

      pushJournal({
        tensorName,
        editMode,
        summary: `${summary}${quantNote}`,
        affectedCount,
        maxAbsDelta,
        hasNonFinite,
        beforeFloat: floatBefore,
        afterFloat: reDecoded,
        beforeRaw: rawBefore,
        afterRaw: rawAfter,
      });
    },
    [model, getResolvedDtype, getResolvedFloats, getResolvedRawBytes, pushJournal],
  );

  // ---- Mode 2A: Single Cell Direct Float Edit ----
  const editSingleCellFloat = useCallback(
    (row: number, col: number, newValue: number) => {
      if (!model || !activeTensor || model.isReadOnly) return;
      const { rows, cols } = getMatrixDims(activeTensor.logicalShape);
      const flatIdx = selectedRegion.outerIndex * rows * cols + row * cols + col;
      const dtype = getResolvedDtype(activeTensor.name);
      const spec = getDtypeSpecForName(dtype);
      const floatBefore = new Float32Array(getResolvedFloats(activeTensor.name));
      const rawBefore = new Uint8Array(getResolvedRawBytes(activeTensor.name));

      const beforeVal = floatBefore[flatIdx] ?? 0;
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
        const startElem = blockIdx * spec.blockElements;
        const blockFloats = new Float32Array(spec.blockElements);
        for (let i = 0; i < spec.blockElements && startElem + i < floatAfter.length; i++) {
          blockFloats[i] = floatAfter[startElem + i];
        }
        const newBlockBytes = quantizeBlock(blockFloats, dtype);
        const byteOff = blockIdx * spec.bytesPerBlock;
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
      setRawOverlays((prev) => new Map(prev).set(activeTensor.name, rawAfter));
      setFloatOverlays((prev) => new Map(prev).set(activeTensor.name, floatAfter));
      pushJournal({
        tensorName: activeTensor.name,
        editMode: 'float_op',
        summary: `Set [${row}, ${col}] = ${newValue.toFixed(5)} (quant err ${quantErr.toExponential(2)})`,
        affectedCount: 1,
        maxAbsDelta: Number.isFinite(delta) ? delta : 0,
        hasNonFinite: !Number.isFinite(floatAfter[flatIdx]),
        beforeFloat: floatBefore,
        afterFloat: floatAfter,
        beforeRaw: rawBefore,
        afterRaw: rawAfter,
      });
    },
    [model, activeTensor, selectedRegion.outerIndex, getResolvedDtype, getResolvedFloats, getResolvedRawBytes, pushJournal],
  );

  // ---- Mode 2B: Bulk Mathematical Transforms ----
  const runBulkTransform = useCallback(
    (op: BulkOpSpec, scope: 'slice' | 'tensor') => {
      if (!model || !activeTensor || model.isReadOnly) return;
      const { rows, cols } = getMatrixDims(activeTensor.logicalShape);
      const region: SliceRegion =
        scope === 'tensor'
          ? { rowStart: 0, rowEnd: rows - 1, colStart: 0, colEnd: cols - 1, outerIndex: selectedRegion.outerIndex }
          : selectedRegion;
      const cur = getResolvedFloats(activeTensor.name);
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

      commitFloatEdit(
        activeTensor.name,
        res.nextValues,
        'float_op',
        `${labelMap[op.kind]} on ${scope === 'tensor' ? 'full tensor' : `slice [${region.rowStart}:${region.rowEnd}, ${region.colStart}:${region.colEnd}]`}`,
        res.affectedCount,
        res.maxAbsDelta,
        res.hasNonFinite,
      );
      showToast('success', `${labelMap[op.kind]} applied to ${res.affectedCount.toLocaleString()} weights`);
    },
    [model, activeTensor, selectedRegion, getResolvedFloats, commitFloatEdit, showToast],
  );

  // ---- Mode 3: Precision Promotion (F16 / Q8_0) ----
  const promoteTensorPrecision = useCallback(
    (tensorName: string, targetDtype: 'F16' | 'Q8_0' | 'F32') => {
      if (!model || model.isReadOnly) return;
      const rec = model.tensors.find((t) => t.name === tensorName);
      if (!rec) return;
      const beforeProm = promotedDtypes.get(tensorName) ?? null;
      const floatBefore = new Float32Array(getResolvedFloats(tensorName));
      const rawBefore = new Uint8Array(getResolvedRawBytes(tensorName));
      const rawAfter = encodeFloat32ToTensorBytes(floatBefore, targetDtype);
      const floatAfter = decodeTensorBytesToFloat32(rawAfter, targetDtype, rec.elementCount);

      setPromotedDtypes((prev) => new Map(prev).set(tensorName, targetDtype));
      setRawOverlays((prev) => new Map(prev).set(tensorName, rawAfter));
      setFloatOverlays((prev) => new Map(prev).set(tensorName, floatAfter));

      pushJournal({
        tensorName,
        editMode: 'promote_dtype',
        summary: `Promoted ${tensorName} from ${rec.dtype} → ${targetDtype} for lossless streaming rewrite`,
        affectedCount: rec.elementCount,
        maxAbsDelta: 0,
        hasNonFinite: false,
        beforeFloat: floatBefore,
        afterFloat: floatAfter,
        beforeRaw: rawBefore,
        afterRaw: rawAfter,
        beforePromotedDtype: beforeProm,
        afterPromotedDtype: targetDtype,
      });
      showToast('success', `Promoted ${tensorName} to ${targetDtype}`);
    },
    [model, promotedDtypes, getResolvedFloats, getResolvedRawBytes, pushJournal, showToast],
  );

  // ---- Attention-Head & Layer Ablation ----
  const runAblation = useCallback(
    (
      tensorName: string,
      headCount: number,
      headIndices: number[],
      retentionFactor: number,
      axis: 'rows' | 'cols' = 'rows',
    ) => {
      if (!model || model.isReadOnly) return;
      const rec = model.tensors.find((t) => t.name === tensorName);
      if (!rec) return;
      const cur = getResolvedFloats(tensorName);
      const res = applyHeadAblation(cur, rec.logicalShape, headCount, headIndices, retentionFactor, axis);
      if (res.affectedCount === 0) {
        showToast('info', 'Selected heads are already at target attenuation.');
        return;
      }
      const actionLabel = retentionFactor === 0 ? 'Zero-ablated' : `Attenuated (${Math.round(retentionFactor * 100)}%)`;
      commitFloatEdit(
        tensorName,
        res.nextValues,
        'ablation',
        `${actionLabel} head(s) [${headIndices.join(', ')}] in ${tensorName} (L2 ${res.l2Before.toFixed(2)} → ${res.l2After.toFixed(2)})`,
        res.affectedCount,
        res.maxAbsDelta,
        false,
      );
      showToast('success', `${actionLabel} ${headIndices.length} head(s) on ${tensorName}`);
    },
    [model, getResolvedFloats, commitFloatEdit, showToast],
  );

  // ---- Offline Gradients & Optimizer-State Workbench ----
  const attachDemoGradients = useCallback(() => {
    gradFloatCacheRef.current.clear();
    const gm = loadDemoGradientModel();
    setGradModel(gm);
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
        else parsed = parseONNX(buf, file.name);

        gradFloatCacheRef.current.clear();
        setGradModel(parsed);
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
      const res = applyGradientOp(cur, op);
      setGradOverlays((prev) => new Map(prev).set(tensorName, res.nextGrads));
      showToast('success', `Updated gradient ${tensorName} (${res.affectedCount.toLocaleString()} values changed)`);
    },
    [getGradientFloats, showToast],
  );

  const commitOfflineGradientStep = useCallback(
    (tensorNames: string[], learningRate: number) => {
      if (!model || !gradModel || model.isReadOnly) return;
      let applied = 0;
      for (const name of tensorNames) {
        const g = getGradientFloats(name);
        const rec = model.tensors.find((t) => t.name === name);
        if (!g || !rec) continue;
        const w = getResolvedFloats(name);
        const step = applyOfflineGradientStep(w, g, learningRate);
        if (step.affectedCount > 0) {
          commitFloatEdit(
            name,
            step.nextWeights,
            'gradient_step',
            `Offline gradient step W' = W - ${learningRate}·G (‖ΔW‖₂ = ${step.l2StepNorm.toFixed(4)})`,
            step.affectedCount,
            step.maxAbsDelta,
            step.hasNonFinite,
          );
          applied++;
        }
      }
      if (applied > 0) {
        showToast('success', `Committed offline gradient step (η=${learningRate}) across ${applied} tensor(s)`);
      }
    },
    [model, gradModel, getGradientFloats, getResolvedFloats, commitFloatEdit, showToast],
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
          else parsed = await parseWmap(buf, file.name);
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
      const rec = compareModel.tensors.find((t) => t.name === tensorName);
      if (!rec) return new Float32Array(0);
      const decoded = resolveBaseTensorFloats(rec);
      compareFloatCacheRef.current.set(tensorName, decoded);
      return decoded;
    },
    [compareModel],
  );

  const applyModelMerge = useCallback(
    (tensorNames: string[], method: MergeMethod, alpha: number) => {
      if (!model || !compareModel || model.isReadOnly) return;
      let mergedCount = 0;
      for (const name of tensorNames) {
        const recA = model.tensors.find((t) => t.name === name);
        const recB = compareModel.tensors.find((t) => t.name === name);
        if (!recA || !recB || recA.logicalShape.join('x') !== recB.logicalShape.join('x')) continue;
        const a = getResolvedFloats(name);
        const b = getCompareFloats(name);
        const merged = mergeTensorArrays(a, b, method, alpha);
        let maxD = 0;
        for (let i = 0; i < merged.length; i++) {
          const d = Math.abs(merged[i] - a[i]);
          if (d > maxD) maxD = d;
        }
        commitFloatEdit(
          name,
          merged,
          'merge',
          `Merged ${name} with ${compareModel.fileName} via ${method.toUpperCase()} (α=${alpha.toFixed(2)})`,
          merged.length,
          maxD,
          false,
        );
        mergedCount++;
      }
      if (mergedCount > 0) {
        showToast('success', `Applied ${method.toUpperCase()} merge (α=${alpha.toFixed(2)}) to ${mergedCount} tensor(s)`);
      }
    },
    [model, compareModel, getResolvedFloats, getCompareFloats, commitFloatEdit, showToast],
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

      const beforeSlices = new Map<string, Uint8Array | undefined>();
      const afterSlices = new Map<string, Uint8Array | undefined>();
      const nextSliceMap = new Map(expertSliceOverlays);

      let totalAffected = 0;
      let maxDelta = 0;
      let anyNonFinite = false;
      let lastSummary = '';
      let primaryTensorName = `blk.${layerIndex}.ffn_gate_exps.weight`;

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
        totalAffected += transformed.affectedCount;
        if (transformed.maxAbsDelta > maxDelta) maxDelta = transformed.maxAbsDelta;
        if (transformed.hasNonFinite) anyNonFinite = true;
        lastSummary = transformed.summary;
      }

      if (afterSlices.size === 0) return;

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
      });

      showToast(
        anyNonFinite ? 'warn' : 'success',
        `Updated L${layerIndex} · E${expertIndex} (${projections.join(', ')}): ${lastSummary} · Δ${diff.byteDiffPct.toFixed(1)}% bytes`,
      );
    },
    [model, moeArchitecture, expertSliceOverlays, layerBinaryOverrides, rawOverlays, modifiedExperts, pushJournal, showToast],
  );

  const copyMoeExpertBinary = useCallback(
    async (layerIndex: number, expertIndex: number) => {
      if (!moeArchitecture) return null;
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
            // Zero-RAM exact binary layer transplant preserving any sparse edits from source!
            const baseSegs: CompositeByteSegment[] = srcRef.rawBytes
              ? [{ kind: 'bytes', bytes: srcRef.rawBytes }]
              : srcRef.source
                ? [{ kind: 'slice', source: srcRef.source, start: srcRef.byteOffset, length: srcRef.byteLength }]
                : [{ kind: 'zeros', length: srcRef.byteLength }];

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

        setLayerBinaryOverrides(nextLayerOvers);
        setExpertSliceOverlays(nextSlices);
        setModifiedExperts(nextMod);
        setExpertBinaryDiffs(nextDiffs);
        setMoeTransfers((prev) => [transferRecord, ...prev]);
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
          const sliceKey = makeExpertSliceKey(existing.tensor.name, eIdx);
          if (!beforeSlices.has(sliceKey)) beforeSlices.set(sliceKey, expertSliceOverlays.get(sliceKey));
          afterSlices.set(sliceKey, spliced.nextBytes);
          nextSlices.set(sliceKey, spliced.nextBytes);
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

      setExpertSliceOverlays(nextSlices);
      setModifiedExperts(nextMod);
      setExpertBinaryDiffs(nextDiffs);
      setMoeTransfers((prev) => [transferRecord, ...prev]);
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
      });

      showToast(
        'success',
        `Pasted expert binary into ${targetRangeStr} (${modeDesc})`,
      );
    },
    [model, moeArchitecture, moeClipboard, expertSliceOverlays, layerBinaryOverrides, rawOverlays, modifiedExperts, expertBinaryDiffs, pushJournal, showToast],
  );

  // ---- Cross-Architecture Specific-Expert Mixer (Inkling Dense SwiGLU <-> Qwen MoE, No MergeKit) ----
  const getOrLoadDonorModel = useCallback(async (donorDemoId: DemoModelId): Promise<UnifiedModel> => {
    const cached = donorModelCacheRef.current.get(donorDemoId);
    if (cached) return cached;
    const loaded = await loadDemoModel(donorDemoId);
    donorModelCacheRef.current.set(donorDemoId, loaded);
    return loaded;
  }, []);

  const loadCrossArchDonorSummary = useCallback(
    async (donorDemoId: DemoModelId): Promise<CrossArchDonorSummary | null> => {
      const donor = await getOrLoadDonorModel(donorDemoId);
      return inspectCrossArchDonorModel(donor);
    },
    [getOrLoadDonorModel],
  );

  const mixCrossArchExpert = useCallback(
    async (options: {
      donorDemoId?: DemoModelId;
      donorModelOverride?: UnifiedModel;
      donorLayerIndex: number;
      donorSlotIndex: number;
      targetLayerIndex: number;
      targetExpertIndex: number;
      alignmentMethod: CrossArchAlignmentMethod;
      blendAlpha: number;
      tiesTrimPercent?: number;
    }) => {
      if (!model || !moeArchitecture || model.isReadOnly) return null;
      const targetLayer = moeArchitecture.layers.find((l) => l.layerIndex === options.targetLayerIndex);
      if (!targetLayer) {
        showToast('error', `Target MoE layer blk.${options.targetLayerIndex} does not exist.`);
        return null;
      }

      const donorModel =
        options.donorModelOverride ??
        (options.donorDemoId ? await getOrLoadDonorModel(options.donorDemoId) : null);
      if (!donorModel) {
        showToast('error', 'Select a donor model to mix from.');
        return null;
      }

      const result = await transplantCrossArchExpert({
        donorModel,
        donorLayerIndex: options.donorLayerIndex,
        donorSlotIndex: options.donorSlotIndex,
        targetLayer,
        targetExpertIndex: options.targetExpertIndex,
        alignmentMethod: options.alignmentMethod,
        blendAlpha: options.blendAlpha,
        tiesTrimPercent: options.tiesTrimPercent,
        expertSliceOverlays,
        layerBinaryOverrides,
        rawOverlays,
      });

      const beforeSlices = new Map<string, Uint8Array | undefined>();
      const afterSlices = new Map<string, Uint8Array | undefined>();
      const nextSlices = new Map(expertSliceOverlays);
      const projections: MoEProjectionKey[] = ['gate', 'up', 'down'];
      let primaryTensorName = `blk.${options.targetLayerIndex}.ffn_gate_exps.weight`;

      for (const proj of projections) {
        const bytes = result.nextProjectionBytes[proj];
        const res = resolveMoEProjectionTensor(targetLayer, proj, options.targetExpertIndex);
        if (!bytes || !res) continue;
        primaryTensorName = res.tensor.name;
        const sliceKey = makeExpertSliceKey(res.tensor.name, options.targetExpertIndex);
        beforeSlices.set(sliceKey, expertSliceOverlays.get(sliceKey));
        afterSlices.set(sliceKey, bytes);
        nextSlices.set(sliceKey, bytes);
      }

      const eid = makeExpertIdKey(options.targetLayerIndex, options.targetExpertIndex);
      const beforeMod = new Map<string, MoEExpertStatus | undefined>([[eid, modifiedExperts.get(eid)]]);
      const afterMod = new Map<string, MoEExpertStatus | undefined>([[eid, 'cross_arch_mixed']]);

      const diff = await computeExpertBinaryDiff(
        targetLayer,
        options.targetExpertIndex,
        'cross_arch_mixed',
        nextSlices,
        layerBinaryOverrides,
        rawOverlays,
      );

      const transferRecord: MoETransferProvenance = {
        id: `tr_xarch_${Date.now()}_${seqRef.current}`,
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
        validated: true,
        recordedAt: Date.now(),
      };

      setExpertSliceOverlays(nextSlices);
      setModifiedExperts((prev) => new Map(prev).set(eid, 'cross_arch_mixed'));
      setExpertBinaryDiffs((prev) => new Map(prev).set(eid, diff));
      setMoeTransfers((prev) => [transferRecord, ...prev]);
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
      });

      showToast(
        'success',
        `Cross-arch mixed ${donorModel.arch} L${options.donorLayerIndex}·#${options.donorSlotIndex} → L${options.targetLayerIndex}·E${options.targetExpertIndex} (Δ${diff.byteDiffPct.toFixed(1)}% bytes · RMS-matched)`,
      );

      return { diff, transfer: transferRecord, bridgeLabel: result.bridgeLabel };
    },
    [
      model,
      moeArchitecture,
      getOrLoadDonorModel,
      expertSliceOverlays,
      layerBinaryOverrides,
      rawOverlays,
      modifiedExperts,
      pushJournal,
      showToast,
    ],
  );

  // ---- Expert Evaluator (KL-Divergence) & Structural Compatibility Checker ----
  const evaluateMoeLayerKL = useCallback(
    async (
      layerIndex: number,
      baselineId: 'self_base' | DemoModelId,
    ): Promise<LayerKLEvaluationReport | null> => {
      if (!model || !moeArchitecture) return null;
      const baselineModel =
        baselineId === 'self_base' ? null : await getOrLoadDonorModel(baselineId);
      const fixtureLabel =
        baselineId === 'self_base'
          ? `${model.fileName} (Original Untouched Base)`
          : (DEMO_FIXTURES.find((f) => f.id === baselineId)?.label ?? baselineModel?.fileName ?? baselineId);

      return evaluateLayerExpertsKL({
        activeModel: model,
        moeArch: moeArchitecture,
        layerIndex,
        baselineModel,
        baselineLabel: fixtureLabel,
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

  const checkMoeStructuralCompatibility = useCallback(
    async (
      compareDemoId: DemoModelId,
    ): Promise<ModelStructuralCompatibilityReport | null> => {
      if (!model) return null;
      const compareModel = await getOrLoadDonorModel(compareDemoId);
      return evaluateModelStructuralCompatibility(model, compareModel);
    },
    [model, getOrLoadDonorModel],
  );

  const evaluateMoeCrossLayerKLTrend = useCallback(
    async (
      baselineId: 'self_base' | DemoModelId,
    ): Promise<CrossLayerKLTrendReport | null> => {
      if (!model || !moeArchitecture) return null;
      const baselineModel =
        baselineId === 'self_base' ? null : await getOrLoadDonorModel(baselineId);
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
      compareDemoId: DemoModelId,
      options?: {
        structuralReport?: ModelStructuralCompatibilityReport;
        targetLayerIndex?: number;
        compareLayerIndex?: number;
      },
    ): Promise<SwapConfidenceReport | null> => {
      if (!model) return null;
      const compareModel = await getOrLoadDonorModel(compareDemoId);
      return generateSwapConfidenceReport({
        activeModel: model,
        compareModel,
        structuralReport: options?.structuralReport,
        targetLayerIndex: options?.targetLayerIndex,
        compareLayerIndex: options?.compareLayerIndex,
      });
    },
    [model, getOrLoadDonorModel],
  );

  // ---- Layer Alignment Map & Custom Expert Strategy Batch Executor (No MergeKit) ----
  const buildMoeLayerAlignmentMap = useCallback(
    async (donorDemoId: DemoModelId): Promise<ModelLayerAlignmentMap | null> => {
      if (!model) return null;
      const donorModel = await getOrLoadDonorModel(donorDemoId);
      return buildLayerAlignmentMap(model, donorModel);
    },
    [model, getOrLoadDonorModel],
  );

  const evaluateMoeAlignedLayerExperts = useCallback(
    async (
      donorDemoId: DemoModelId,
      activeLayerIndex: number,
      donorLayerIndex: number,
    ): Promise<AlignedExpertCandidate[]> => {
      if (!moeArchitecture) return [];
      const donorModel = await getOrLoadDonorModel(donorDemoId);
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
      donorDemoId: DemoModelId;
      donorLayerIndex: number;
      donorSlotIndex: number;
    }): Promise<ComparativeExpertProfileReport | null> => {
      if (!model || !moeArchitecture) return null;
      const donorModel =
        options.donorDemoId === activeDemoId ? model : await getOrLoadDonorModel(options.donorDemoId);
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
      donorDemoId: DemoModelId;
      donorLayerIndex: number;
    }) => {
      if (!model || !moeArchitecture) return null;
      const donorModel =
        options.donorDemoId === activeDemoId ? model : await getOrLoadDonorModel(options.donorDemoId);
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
    ): Promise<{ executedCount: number; totalBytes: number; layersTouched: number[] } | null> => {
      if (!model || !moeArchitecture || model.isReadOnly) return null;
      if (plan.operations.length === 0) {
        showToast('warn', 'Strategy plan has 0 executable expert operations.');
        return null;
      }

      const beforeSlices = new Map<string, Uint8Array | undefined>();
      const afterSlices = new Map<string, Uint8Array | undefined>();
      const beforeMod = new Map<string, MoEExpertStatus | undefined>();
      const afterMod = new Map<string, MoEExpertStatus | undefined>();

      const nextSlices = new Map(expertSliceOverlays);
      const nextMod = new Map(modifiedExperts);
      const nextDiffs = new Map(expertBinaryDiffs);
      const newTransfers: MoETransferProvenance[] = [];

      const projections: MoEProjectionKey[] = ['gate', 'up', 'down'];
      let totalBytes = 0;
      let totalAffected = 0;
      let maxDelta = 0;
      let primaryTensorName = `blk.${plan.operations[0].targetLayerIndex}.ffn_gate_exps.weight`;
      const touchedLayerSet = new Set<number>();

      for (const op of plan.operations) {
        const targetLayer = moeArchitecture.layers.find((l) => l.layerIndex === op.targetLayerIndex);
        if (!targetLayer) continue;

        const donorModel = await getOrLoadDonorModel(op.donorDemoId);
        const result = await transplantCrossArchExpert({
          donorModel,
          donorLayerIndex: op.donorLayerIndex,
          donorSlotIndex: op.donorSlotIndex,
          targetLayer,
          targetExpertIndex: op.targetExpertIndex,
          alignmentMethod: op.alignmentMethod,
          blendAlpha: op.effectiveAlpha,
          projectionAlphas: {
            gate: op.gateRatio,
            up: op.upRatio,
            down: op.downRatio,
          },
          rmsEnergyMatch: op.rmsEnergyMatch,
          tiesTrimPercent: op.tiesTrimPercent,
          expertSliceOverlays: nextSlices,
          layerBinaryOverrides,
          rawOverlays,
        });

        for (const proj of projections) {
          const bytes = result.nextProjectionBytes[proj];
          const res = resolveMoEProjectionTensor(targetLayer, proj, op.targetExpertIndex);
          if (!bytes || !res) continue;
          primaryTensorName = res.tensor.name;
          const sliceKey = makeExpertSliceKey(res.tensor.name, op.targetExpertIndex);
          if (!beforeSlices.has(sliceKey)) {
            beforeSlices.set(sliceKey, expertSliceOverlays.get(sliceKey));
          }
          afterSlices.set(sliceKey, bytes);
          nextSlices.set(sliceKey, bytes);
        }

        const eid = makeExpertIdKey(op.targetLayerIndex, op.targetExpertIndex);
        if (!beforeMod.has(eid)) {
          beforeMod.set(eid, modifiedExperts.get(eid));
        }
        afterMod.set(eid, 'cross_arch_mixed');
        nextMod.set(eid, 'cross_arch_mixed');

        const diff = await computeExpertBinaryDiff(
          targetLayer,
          op.targetExpertIndex,
          'cross_arch_mixed',
          nextSlices,
          layerBinaryOverrides,
          rawOverlays,
        );
        nextDiffs.set(eid, diff);

        newTransfers.push({
          id: `tr_strat_${Date.now()}_${seqRef.current}_${op.targetLayerIndex}_${op.targetExpertIndex}`,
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
          validated: true,
          recordedAt: Date.now(),
        });

        totalBytes += result.totalBytes;
        totalAffected += result.affectedCount;
        if (result.maxAbsDelta > maxDelta) maxDelta = result.maxAbsDelta;
        touchedLayerSet.add(op.targetLayerIndex);
      }

      setExpertSliceOverlays(nextSlices);
      setModifiedExperts(nextMod);
      setExpertBinaryDiffs(nextDiffs);
      setMoeTransfers((prev) => [...newTransfers, ...prev]);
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
    },
    [
      model,
      moeArchitecture,
      expertSliceOverlays,
      modifiedExperts,
      expertBinaryDiffs,
      layerBinaryOverrides,
      rawOverlays,
      getOrLoadDonorModel,
      pushJournal,
      showToast,
    ],
  );

  // ---- Validate & Export MoE .wmap v2 (with cross-model copied layers & binary patch validation) ----
  const validateMoePatches = useCallback(async (): Promise<MoEWmapValidationReport | null> => {
    if (!model || !moeArchitecture) return null;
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
      const layer = moeArchitecture.layers.find((l) => l.layerIndex === layerIndex);
      if (!layer) return;

      const projections: MoEProjectionKey[] = ['gate', 'up', 'down', 'router'];
      const nextSlices = new Map(expertSliceOverlays);
      let removed = 0;
      for (const proj of projections) {
        const res = resolveMoEProjectionTensor(layer, proj, expertIndex);
        if (!res) continue;
        const key = makeExpertSliceKey(res.tensor.name, expertIndex);
        if (nextSlices.delete(key)) removed++;
      }
      const eid = makeExpertIdKey(layerIndex, expertIndex);
      const nextMod = new Map(modifiedExperts);
      const hadMod = nextMod.delete(eid);
      if (removed > 0 || hadMod) {
        setExpertSliceOverlays(nextSlices);
        setModifiedExperts(nextMod);
        setExpertBinaryDiffs((prev) => {
          if (!prev.has(eid)) return prev;
          const next = new Map(prev);
          next.delete(eid);
          return next;
        });
        setLastMoeWmapValidation(null);
        setHydrationRevision((r) => r + 1);
        showToast('info', `Reverted edits on L${layerIndex} · E${expertIndex}`);
      }
    },
    [moeArchitecture, expertSliceOverlays, modifiedExperts, showToast],
  );

  const clearMoeClipboard = useCallback(() => {
    setMoeClipboard(null);
    showToast('info', 'Cleared MoE binary clipboard');
  }, [showToast]);

  // ---- Universal .moex Lossless Expert Extraction, Vault & Bit-Exact Injection ----
  const extractMoeExpertsToMoex = useCallback(
    async (options: MoEXExtractionOptions): Promise<{ result: MoEXExtractionResult; archive: ParsedMoEXArchive } | null> => {
      if (!model) return null;
      try {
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
        const bytes = new Uint8Array(await file.arrayBuffer());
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
    (archive: ParsedMoEXArchive) => {
      const studioModel = moexArchiveToUnifiedModel(archive);
      activateModel(studioModel, 'custom');
      setWorkspaceTab('studio');
      showToast(
        'success',
        `Opened ${archive.fileName} in Studio (${studioModel.tensors.length} extracted expert tensors)`,
      );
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
      const compat = checkMoexInjectionCompatibility(archive, expertRecord, moeArchitecture, targetLayerIndex);
      if (!compat.bitExactPossible) {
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
      for (const [proj, entry] of projPairs) {
        const resolved = resolveMoEProjectionTensor(targetLayer, proj, targetExpertIndex);
        if (!resolved) continue;
        const key = makeExpertSliceKey(resolved.tensor.name, targetExpertIndex);
        beforeExpertSlices.set(key, expertSliceOverlays.get(key));
        const rawBytes = archive.getTensorBytes(entry);
        nextSlices.set(key, rawBytes);
        afterExpertSlices.set(key, rawBytes);
        totalBytes += rawBytes.byteLength;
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
        }
      }

      const eid = makeExpertIdKey(targetLayerIndex, targetExpertIndex);
      const beforeModifiedExperts = new Map<string, MoEExpertStatus | undefined>([[eid, modifiedExperts.get(eid)]]);
      const nextStatus: MoEExpertStatus = 'pasted';
      const afterModifiedExperts = new Map<string, MoEExpertStatus | undefined>([[eid, nextStatus]]);
      const nextMod = new Map(modifiedExperts);
      nextMod.set(eid, nextStatus);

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
      setExpertBinaryDiffs((prev) => {
        const next = new Map(prev);
        next.set(eid, diff);
        return next;
      });

      const transfer: MoETransferProvenance = {
        id: `moex_tx_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        kind: 'single_expert_paste',
        sourceModelFileName: archive.fileName,
        sourceArch: archive.manifest.sourceModel.arch,
        sourceLayerIndex: expertRecord.layerIndex,
        sourceSlotIndex: expertRecord.expertIndex,
        targetLayerIndex,
        targetExpertIndex,
        alignmentMethod: 'exact_binary',
        blendAlpha: 1,
        projections: ['gate', 'up', 'down'],
        byteLength: totalBytes,
        sha256: archive.manifest.integrity.payloadSha256,
        validated: true,
        recordedAt: Date.now(),
      };
      setMoeTransfers((prev) => [transfer, ...prev]);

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
      showToast,
    ],
  );

  // ---- Undo / Redo / Revert Tensor ----
  const undo = useCallback(() => {
    if (journal.length === 0) return;
    const [top, ...rest] = journal;
    setJournal(rest);
    setRedoStack((prev) => [top, ...prev]);

    if (top.editMode === 'meta_kv' && top.beforeMetadata) {
      setMetadataState(top.beforeMetadata);
    } else if (top.editMode === 'moe_edit' || top.editMode === 'moe_paste') {
      if (top.beforeExpertSlices) {
        setExpertSliceOverlays((prev) => {
          const next = new Map(prev);
          for (const [k, v] of top.beforeExpertSlices!.entries()) {
            if (v === undefined) next.delete(k);
            else next.set(k, v);
          }
          return next;
        });
      }
      if (top.beforeLayerOverrides) {
        setLayerBinaryOverrides((prev) => {
          const next = new Map(prev);
          for (const [k, v] of top.beforeLayerOverrides!.entries()) {
            if (v === undefined) next.delete(k);
            else next.set(k, v);
          }
          return next;
        });
      }
      if (top.beforeModifiedExperts) {
        setModifiedExperts((prev) => {
          const next = new Map(prev);
          for (const [k, v] of top.beforeModifiedExperts!.entries()) {
            if (v === undefined) next.delete(k);
            else next.set(k, v);
          }
          return next;
        });
        setExpertBinaryDiffs((prev) => {
          const next = new Map(prev);
          for (const [k, v] of top.beforeModifiedExperts!.entries()) {
            if (v === undefined) next.delete(k);
          }
          return next;
        });
      }
      setLastMoeWmapValidation(null);
      setHydrationRevision((r) => r + 1);
    } else {
      if (top.beforeFloat) {
        setFloatOverlays((prev) => {
          const next = new Map(prev);
          next.set(top.tensorName, top.beforeFloat!);
          return next;
        });
      }
      if (top.beforeRaw) {
        setRawOverlays((prev) => {
          const next = new Map(prev);
          next.set(top.tensorName, top.beforeRaw!);
          return next;
        });
      }
      if (top.editMode === 'promote_dtype') {
        setPromotedDtypes((prev) => {
          const next = new Map(prev);
          if (top.beforePromotedDtype) next.set(top.tensorName, top.beforePromotedDtype);
          else next.delete(top.tensorName);
          return next;
        });
      }
    }
    showToast('info', `Undid: ${top.summary}`);
  }, [journal, showToast]);

  const redo = useCallback(() => {
    if (redoStack.length === 0) return;
    const [top, ...rest] = redoStack;
    setRedoStack(rest);
    setJournal((prev) => [top, ...prev]);

    if (top.editMode === 'meta_kv' && top.afterMetadata) {
      setMetadataState(top.afterMetadata);
    } else if (top.editMode === 'moe_edit' || top.editMode === 'moe_paste') {
      if (top.afterExpertSlices) {
        setExpertSliceOverlays((prev) => {
          const next = new Map(prev);
          for (const [k, v] of top.afterExpertSlices!.entries()) {
            if (v === undefined) next.delete(k);
            else next.set(k, v);
          }
          return next;
        });
      }
      if (top.afterLayerOverrides) {
        setLayerBinaryOverrides((prev) => {
          const next = new Map(prev);
          for (const [k, v] of top.afterLayerOverrides!.entries()) {
            if (v === undefined) next.delete(k);
            else next.set(k, v);
          }
          return next;
        });
      }
      if (top.afterModifiedExperts) {
        setModifiedExperts((prev) => {
          const next = new Map(prev);
          for (const [k, v] of top.afterModifiedExperts!.entries()) {
            if (v === undefined) next.delete(k);
            else next.set(k, v);
          }
          return next;
        });
      }
      setHydrationRevision((r) => r + 1);
    } else {
      if (top.afterFloat) {
        setFloatOverlays((prev) => new Map(prev).set(top.tensorName, top.afterFloat!));
      }
      if (top.afterRaw) {
        setRawOverlays((prev) => new Map(prev).set(top.tensorName, top.afterRaw!));
      }
      if (top.editMode === 'promote_dtype' && top.afterPromotedDtype) {
        setPromotedDtypes((prev) => new Map(prev).set(top.tensorName, top.afterPromotedDtype!));
      }
    }
    showToast('info', `Redid: ${top.summary}`);
  }, [redoStack, showToast]);

  const revertTensor = useCallback(
    (tensorName: string) => {
      setFloatOverlays((prev) => {
        const next = new Map(prev);
        next.delete(tensorName);
        return next;
      });
      setRawOverlays((prev) => {
        const next = new Map(prev);
        next.delete(tensorName);
        return next;
      });
      setPromotedDtypes((prev) => {
        const next = new Map(prev);
        next.delete(tensorName);
        return next;
      });
      setLayerBinaryOverrides((prev) => {
        if (!prev.has(tensorName)) return prev;
        const next = new Map(prev);
        next.delete(tensorName);
        return next;
      });
      setExpertSliceOverlays((prev) => {
        let changed = false;
        const next = new Map(prev);
        for (const k of prev.keys()) {
          const parsed = parseExpertSliceKey(k);
          if (parsed && parsed.tensorName === tensorName) {
            next.delete(k);
            changed = true;
          }
        }
        return changed ? next : prev;
      });
      setBlastRadiusCoords([]);
      showToast('info', `Reverted all edits on ${tensorName}`);
    },
    [showToast],
  );

  // Global Ctrl+Z / Ctrl+Y keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        redo();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [undo, redo]);

  // ---- Build Verified Binary Export (In-Memory OR Zero-RAM Multi-GB Streaming) ----
  const buildVerifiedExport = useCallback(
    async (
      targetFormat: 'gguf' | 'safetensors' | 'onnx' | 'npy',
      allowNonFinite: boolean,
    ): Promise<ExportArtifactResult> => {
      if (!model) throw new Error('No active model');
      if (model.format === 'wmap') {
        throw new Error('.wmap files are visual pattern snapshots with zero runnable weights and cannot be exported as runnable checkpoints.');
      }

      const baseName = model.fileName.replace(/\.[^.]+$/, '');
      const outFileName = `${baseName}.patched.${targetFormat}`;

      // Zero-RAM streaming export path for disk-backed multi-GB GGUF & SafeTensors checkpoints
      if (model.isDiskBacked) {
        if (targetFormat === 'npy') {
          const rec = model.tensors.find((t) => t.name === selectedTensorName) ?? model.tensors[0];
          const floats = getResolvedFloats(rec.name);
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
          );
          const copy = new Uint8Array(npyBytes.byteLength);
          copy.set(npyBytes);
          return {
            bytes: npyBytes,
            blob: new Blob([copy.buffer], { type: 'application/octet-stream' }),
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
            const overRaw = rawOverlays.get(orig.name);
            const moeComposite = buildCompositeSegmentsWithExpertPatches(
              orig,
              expertSliceOverlays,
              layerBinaryOverrides,
            );
            if (moeComposite) {
              for (const seg of moeComposite) {
                compositeSegments.push(seg);
                if (seg.kind === 'slice' && !seg.source.sliceBlob) allSupportBlobSlice = false;
              }
              allSupportBlobSlice = false;
            } else if (windowedTensors.has(orig.name) && overRaw && orig.source) {
              // Windowed edit on a giant >24MB tensor: patch ONLY the modified head window + stream untouched tail!
              compositeSegments.push({ kind: 'bytes', bytes: overRaw });
              if (orig.byteLength > overRaw.byteLength) {
                compositeSegments.push({
                  kind: 'slice',
                  source: orig.source,
                  start: orig.byteOffset + overRaw.byteLength,
                  length: orig.byteLength - overRaw.byteLength,
                });
              }
              if (!orig.source.sliceBlob) allSupportBlobSlice = false;
            } else if (st.rawBytes) {
              compositeSegments.push({ kind: 'bytes', bytes: st.rawBytes });
            } else if (st.source && st.sourceByteOffset !== undefined) {
              compositeSegments.push({
                kind: 'slice',
                source: st.source,
                start: st.sourceByteOffset,
                length: st.byteLength,
              });
              if (!st.source.sliceBlob) allSupportBlobSlice = false;
            }
            cursor += st.byteLength;
          }

          if (
            allSupportBlobSlice &&
            expertSliceOverlays.size === 0 &&
            layerBinaryOverrides.size === 0 &&
            !Array.from(windowedTensors).some((n) => rawOverlays.has(n))
          ) {
            const { parts } = serializeGGUFStreamingParts(metadataState, streamTensors, model.alignment || 32);
            blob = new Blob(parts, { type: 'application/octet-stream' });
          }
        } else {
          // SafeTensors zero-RAM streaming
          const allSupportBlobSlice = streamTensors.every((st) => Boolean(st.rawBytes || st.source?.sliceBlob));
          const headerObj: Record<string, unknown> = {};
          const activeMeta = metadataState.filter((m) => !m.isDeleted);
          if (activeMeta.length > 0) {
            const metaMap: Record<string, string> = {};
            for (const m of activeMeta) {
              metaMap[m.key] = Array.isArray(m.value) ? JSON.stringify(m.value) : String(m.value);
            }
            headerObj.__metadata__ = metaMap;
          }
          let off = 0;
          for (const st of streamTensors) {
            headerObj[st.name] = { dtype: st.dtype.toUpperCase(), shape: st.logicalShape, data_offsets: [off, off + st.byteLength] };
            off += st.byteLength;
          }
          const jsonBytes = new TextEncoder().encode(JSON.stringify(headerObj));
          const headerBytes = new Uint8Array(8 + jsonBytes.byteLength);
          new DataView(headerBytes.buffer).setBigUint64(0, BigInt(jsonBytes.byteLength), true);
          headerBytes.set(jsonBytes, 8);
          compositeSegments.push({ kind: 'bytes', bytes: headerBytes });

          for (let i = 0; i < streamTensors.length; i++) {
            const st = streamTensors[i];
            const orig = model.tensors[i];
            const overRaw = rawOverlays.get(orig.name);
            const moeComposite = buildCompositeSegmentsWithExpertPatches(
              orig,
              expertSliceOverlays,
              layerBinaryOverrides,
            );
            if (moeComposite) {
              for (const seg of moeComposite) compositeSegments.push(seg);
            } else if (windowedTensors.has(orig.name) && overRaw && orig.source) {
              compositeSegments.push({ kind: 'bytes', bytes: overRaw });
              if (orig.byteLength > overRaw.byteLength) {
                compositeSegments.push({
                  kind: 'slice',
                  source: orig.source,
                  start: orig.byteOffset + overRaw.byteLength,
                  length: orig.byteLength - overRaw.byteLength,
                });
              }
            } else if (st.rawBytes) {
              compositeSegments.push({ kind: 'bytes', bytes: st.rawBytes });
            } else if (st.source && st.sourceByteOffset !== undefined) {
              compositeSegments.push({
                kind: 'slice',
                source: st.source,
                start: st.sourceByteOffset,
                length: st.byteLength,
              });
            }
          }

          if (
            allSupportBlobSlice &&
            expertSliceOverlays.size === 0 &&
            layerBinaryOverrides.size === 0 &&
            !Array.from(windowedTensors).some((n) => rawOverlays.has(n))
          ) {
            const { parts } = serializeSafetensorsStreamingParts(metadataState, streamTensors);
            blob = new Blob(parts, { type: 'application/octet-stream' });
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
        );

        return {
          blob,
          streamSource,
          fileName: outFileName,
          report,
          isStreamingExport: true,
        };
      }

      // Standard in-memory export for compact models (MicroLlama-4L, VisionPatch, ONNX, NPY)
      const serializable: SerializableTensor[] = model.tensors.map((t) => {
        const isModified = modifiedTensorNames.has(t.name);
        const targetDtype = getResolvedDtype(t.name);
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
      });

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
      );

      const copy = new Uint8Array(exportedBytes.byteLength);
      copy.set(exportedBytes);
      return {
        bytes: exportedBytes,
        blob: new Blob([copy.buffer], { type: 'application/octet-stream' }),
        streamSource: createMemoryByteSource(exportedBytes, outFileName),
        fileName: outFileName,
        report,
        isStreamingExport: false,
      };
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
      return recordWmap(model, getResolvedFloats, { resolution, includeGradients });
    },
    [model, getResolvedFloats],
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
    loadingMessage,
    errorMessage,
    setErrorMessage,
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
    loadLocalFile,
    loadLocalFiles,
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
    evaluateMoeCrossLayerKLTrend,
    checkMoeStructuralCompatibility,
    generateMoeSwapConfidence,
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
    applyModelMerge,
    updateMetadataEntry,
    deleteMetadataEntry,
    undo,
    redo,
    revertTensor,
    buildVerifiedExport,
    generateWmapSnapshot,
    showToast,
  };
}

export type WeightLabStore = ReturnType<typeof useWeightLabStore>;
