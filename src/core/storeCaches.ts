import {
  detectModelFormatFromFile,
  formatUnsupportedModelError,
  parseGGUF,
  parseGGUFStreaming,
  parseNpy,
  parseONNX,
  parseSafetensors,
  parseSafetensorsStreaming,
} from './formatsCodec';
import { decodeTensorBytesToFloat32, getDtypeSpecForName } from './quantCodecs';
import { createFileByteSource, type TensorRecord, type UnifiedModel } from './types';

export const MAX_PREVIEW_LRU_BYTES = 16 * 1024 * 1024; // 16 MB bounded preview LRU cache
export const MAX_GRAD_FLOAT_LRU_BYTES = 64 * 1024 * 1024; // 64 MB bounded gradient float LRU cache
export const MAX_COMPARE_FLOAT_LRU_BYTES = 64 * 1024 * 1024; // 64 MB bounded compare float LRU cache
export const MAX_DONOR_MODEL_CACHE_ENTRIES = 2; // Bounded donor model cache entry cap

const DEFAULT_STREAMING_THRESHOLD_BYTES = 16 * 1024 * 1024;
const DEFAULT_MAX_HYDRATED_TENSOR_BYTES = 32 * 1024 * 1024;
const DEFAULT_MAX_HYDRATED_TENSOR_ELEMENTS = 32 * 1024 * 1024;
const DEFAULT_WINDOWED_HYDRATE_BYTES = 4 * 1024 * 1024;

/**
 * Independent byte-bounded LRU cache. Keeps each store cache capped locally
 * without a global cross-pool scheduler.
 */
export class ByteBoundedLruCache<V> {
  private readonly map = new Map<string, V>();
  private _totalBytes = 0;

  constructor(
    public readonly maxBytes: number,
    private readonly sizeOf: (value: V) => number,
    private readonly onEvict?: (key: string, value: V) => void,
  ) {}

  get size(): number {
    return this.map.size;
  }

  get totalBytes(): number {
    return this._totalBytes;
  }

  has(key: string): boolean {
    return this.map.has(key);
  }

  keys(): IterableIterator<string> {
    return this.map.keys();
  }

  get(key: string): V | undefined {
    const val = this.map.get(key);
    if (val === undefined) return undefined;
    // Refresh recency (MRU end)
    this.map.delete(key);
    this.map.set(key, val);
    return val;
  }

  set(key: string, value: V, protectedKey?: string): void {
    const existing = this.map.get(key);
    if (existing !== undefined) {
      this._totalBytes = Math.max(0, this._totalBytes - this.sizeOf(existing));
      this.map.delete(key);
    }
    this.map.set(key, value);
    this._totalBytes += this.sizeOf(value);

    let rotatedProtected = false;
    while (this._totalBytes > this.maxBytes && this.map.size > 1) {
      const oldestKey = this.map.keys().next().value as string | undefined;
      if (oldestKey === undefined) break;
      if (oldestKey === protectedKey && !rotatedProtected && this.map.size > 1) {
        const val = this.map.get(oldestKey)!;
        this.map.delete(oldestKey);
        this.map.set(oldestKey, val);
        rotatedProtected = true;
        continue;
      }
      const evicted = this.map.get(oldestKey);
      this.map.delete(oldestKey);
      if (evicted !== undefined) {
        this._totalBytes = Math.max(0, this._totalBytes - this.sizeOf(evicted));
        this.onEvict?.(oldestKey, evicted);
      }
    }
  }

  delete(key: string): boolean {
    const existing = this.map.get(key);
    if (existing === undefined) return false;
    this.map.delete(key);
    this._totalBytes = Math.max(0, this._totalBytes - this.sizeOf(existing));
    this.onEvict?.(key, existing);
    return true;
  }

  clear(): void {
    if (this.onEvict) {
      for (const [key, value] of this.map.entries()) {
        this.onEvict(key, value);
      }
    }
    this.map.clear();
    this._totalBytes = 0;
  }
}

/**
 * Independent count-bounded LRU cache (e.g. for donor models).
 */
export class CountBoundedLruCache<V> extends ByteBoundedLruCache<V> {
  constructor(
    public readonly maxEntries: number,
    onEvict?: (key: string, value: V) => void,
  ) {
    super(maxEntries, () => 1, onEvict);
  }
}

export interface PreviewCacheEntry {
  bytes: Uint8Array;
  rms?: number;
  tensor: TensorRecord;
}

/**
 * Creates a byte-bounded preview LRU cache that releases `previewBytes` / `previewRms`
 * on evicted disk-backed tensors so memory stays under the configured byte cap.
 */
export function createPreviewLruCache(maxBytes = MAX_PREVIEW_LRU_BYTES): ByteBoundedLruCache<PreviewCacheEntry> {
  return new ByteBoundedLruCache<PreviewCacheEntry>(
    maxBytes,
    (entry) => entry.bytes.byteLength,
    (_key, entry) => {
      entry.tensor.previewBytes = undefined;
      entry.tensor.previewRms = undefined;
    },
  );
}

/**
 * Reads a <= 1 KB block-aligned preview slice for a single disk-backed tensor,
 * computes its sample RMS, populates `tensor.previewBytes`/`previewRms`, and inserts
 * the slice into the bounded preview LRU cache.
 */
export async function loadTensorPreviewIntoCache(
  tensor: TensorRecord,
  cache: ByteBoundedLruCache<PreviewCacheEntry>,
): Promise<boolean> {
  if (tensor.previewBytes || tensor.rawBytes || !tensor.source) return false;
  const spec = getDtypeSpecForName(tensor.dtype);
  const blockBytes = Math.max(1, spec.bytesPerBlock);
  const targetLen = Math.min(
    tensor.byteLength,
    Math.max(blockBytes * 4, Math.floor(1024 / blockBytes) * blockBytes),
  );
  if (targetLen <= 0) return false;

  const head = await tensor.source.readSlice(tensor.byteOffset, tensor.byteOffset + targetLen);
  const sampleElems = Math.min(tensor.elementCount, Math.max(64, spec.blockElements * 2));
  const sampleFloats =
    tensor.dtype === 'U8' || tensor.isRawOnly
      ? new Float32Array(0)
      : decodeTensorBytesToFloat32(head, tensor.dtype, sampleElems, 512);

  let sumSq = 0;
  let cnt = 0;
  for (let k = 0; k < sampleFloats.length; k++) {
    const v = sampleFloats[k];
    if (Number.isFinite(v)) {
      sumSq += v * v;
      cnt++;
    }
  }
  const rms = cnt > 0 ? Math.sqrt(sumSq / cnt) : undefined;
  tensor.previewBytes = head;
  if (rms !== undefined) {
    tensor.previewRms = rms;
  }
  cache.set(tensor.name, { bytes: head, rms, tensor });
  return true;
}

const MOE_PREVIEW_ROLES = new Set(['ffn_router', 'ffn_gate', 'ffn_up', 'ffn_down']);

/**
 * Determines which tensor previews should be loaded on demand for the currently
 * active workspace tab and studio lens.
 *
 * BinaryStack explicitly requests only its currently visible stack tensors via
 * `requestTensorPreviews`, so startup on the default `studio` + `binary` view
 * returns an empty list here instead of fanning out across all model tensors.
 */
export function selectDemandPreviewTensorNames(
  model: UnifiedModel | null,
  workspaceTab: string,
  studioLens: string,
  moeHydrationRequested: boolean,
): string[] {
  if (!model || !model.isDiskBacked) return [];
  if (model.formatVersion === 'SafeTensors · Live HF') return [];

  if (workspaceTab === 'studio' && (studioLens === '3d-model' || studioLens === '3d-neurons')) {
    return model.tensors
      .filter((t) => !t.previewBytes && !t.rawBytes && Boolean(t.source))
      .map((t) => t.name);
  }

  if (workspaceTab === 'moe' || moeHydrationRequested) {
    return model.tensors
      .filter((t) => !t.previewBytes && !t.rawBytes && Boolean(t.source) && MOE_PREVIEW_ROLES.has(t.role))
      .map((t) => t.name);
  }

  return [];
}

/**
 * Parses a local gradient file using `detectModelFormatFromFile`, routing
 * `.gguf` and `.safetensors` files above `thresholdBytes` (default 16 MB) to
 * zero-RAM streaming parsers instead of calling `file.arrayBuffer()`.
 */
export async function loadGradientFileModel(
  file: File,
  thresholdBytes = DEFAULT_STREAMING_THRESHOLD_BYTES,
  parseWmapFallback?: (buf: Uint8Array, name: string) => Promise<UnifiedModel>,
): Promise<UnifiedModel> {
  const fmt = await detectModelFormatFromFile(file);
  if (fmt === 'unknown') {
    throw new Error(formatUnsupportedModelError(file.name));
  }
  if (fmt === 'gguf' && file.size > thresholdBytes) {
    return parseGGUFStreaming(createFileByteSource(file), file.name);
  }
  if (fmt === 'safetensors' && file.size > thresholdBytes) {
    return parseSafetensorsStreaming(createFileByteSource(file), file.name);
  }
  const buf = new Uint8Array(await file.arrayBuffer());
  if (fmt === 'safetensors') return parseSafetensors(buf, file.name);
  if (fmt === 'npy') return parseNpy(buf, file.name);
  if (fmt === 'gguf') return parseGGUF(buf, file.name);
  if (fmt === 'onnx') return parseONNX(buf, file.name);
  if (fmt === 'wmap' && parseWmapFallback) return parseWmapFallback(buf, file.name);
  throw new Error(formatUnsupportedModelError(file.name));
}

/**
 * Reads a block-aligned slice for a disk-backed tensor, returning the raw bytes
 * and whether a bounded window was used instead of the full tensor.
 */
export async function readDiskBackedTensorSlice(
  rec: TensorRecord,
  maxBytes = DEFAULT_MAX_HYDRATED_TENSOR_BYTES,
  maxElements = DEFAULT_MAX_HYDRATED_TENSOR_ELEMENTS,
  windowBytes = DEFAULT_WINDOWED_HYDRATE_BYTES,
): Promise<{ bytes: Uint8Array; isWindowed: boolean }> {
  const blockBytes = Math.max(1, getDtypeSpecForName(rec.dtype).bytesPerBlock);
  const isWindowed = rec.byteLength > maxBytes || rec.elementCount > maxElements;
  const readLen = isWindowed
    ? Math.max(blockBytes, Math.floor(windowBytes / blockBytes) * blockBytes)
    : rec.byteLength;
  const bytes = await rec.source!.readSlice(rec.byteOffset, rec.byteOffset + Math.min(rec.byteLength, readLen));
  return { bytes, isWindowed };
}

/**
 * On-demand slice hydration for a disk-backed tensor (e.g. streamed gradient or
 * compare tensors), returning decoded Float32 values bounded by block alignment.
 */
export async function hydrateDiskBackedTensorFloats(
  rec: TensorRecord,
  opts?: {
    maxBytes?: number;
    maxElements?: number;
    windowBytes?: number;
  },
): Promise<Float32Array> {
  if (rec.wmapTile) return rec.wmapTile.signedMean;
  if (rec.rawBytes) return decodeTensorBytesToFloat32(rec.rawBytes, rec.dtype, rec.elementCount);
  if (!rec.source || rec.byteLength <= 0) return new Float32Array(0);
  const { bytes } = await readDiskBackedTensorSlice(rec, opts?.maxBytes, opts?.maxElements, opts?.windowBytes);
  return decodeTensorBytesToFloat32(bytes, rec.dtype, rec.elementCount);
}
