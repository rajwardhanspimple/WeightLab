import { fetchHfRedirects, readBoundedBody, readBoundedRangePrefix, readExactRange } from "./hfTransport.js";
/**
 * Pure server-side Hugging Face SafeTensors HTTP Range streaming engine.
 * Streams real config.json, model.safetensors.index.json, binary SafeTensors headers,
 * and on-demand raw weight byte ranges directly from Hugging Face Hub with strict input validation.
 */

const FP4_E2M1_TABLE = new Float32Array([
  0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
  -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]);

function f8E4M3ToF32(byte: number): number {
  const s = (byte >>> 7) & 1;
  const e = (byte >>> 3) & 0xf;
  const m = byte & 0x7;
  if (e === 15 && m === 7) return Number.NaN;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -6) * (m / 8);
  }
  return (s ? -1 : 1) * Math.pow(2, e - 7) * (1 + m / 8);
}

function decodePackedFp4(
  packedBytes: Uint8Array,
  scaleBytes?: Uint8Array | null,
  scale2 = 1.0,
  blockElements = 16,
): Float32Array {
  const numWeights = packedBytes.byteLength * 2;
  const out = new Float32Array(numWeights);
  if (numWeights === 0) return out;
  const safeBlock = Math.max(2, blockElements);
  const gScale = Number.isFinite(scale2) ? scale2 : 1.0;

  let decodedScales: Float32Array | null = null;
  if (scaleBytes && scaleBytes.byteLength > 0) {
    decodedScales = new Float32Array(scaleBytes.byteLength);
    for (let i = 0; i < scaleBytes.byteLength; i++) {
      const s = f8E4M3ToF32(scaleBytes[i]);
      decodedScales[i] = Number.isFinite(s) ? s : 0;
    }
  }

  for (let b = 0; b < packedBytes.byteLength; b++) {
    const byte = packedBytes[b];
    const wIdx0 = b * 2;
    const wIdx1 = wIdx0 + 1;
    const blk0 = Math.floor(wIdx0 / safeBlock);
    const blk1 = Math.floor(wIdx1 / safeBlock);
    const s0 = decodedScales && blk0 < decodedScales.length ? decodedScales[blk0] : 1.0;
    const s1 = decodedScales && blk1 < decodedScales.length ? decodedScales[blk1] : 1.0;
    out[wIdx0] = FP4_E2M1_TABLE[byte & 0x0f] * s0 * gScale;
    out[wIdx1] = FP4_E2M1_TABLE[(byte >>> 4) & 0x0f] * s1 * gScale;
  }
  return out;
}

export const HF_UPSTREAM_ORIGIN = 'https://huggingface.co';
export const MAX_HF_SLICE_BYTES = 16 * 1024 * 1024; // 16 MiB cap per slice request
const MAX_HEADER_BYTES = 128 * 1024 * 1024; // 128 MiB safety cap on SafeTensors JSON header
const SHARD_HEADER_PROBE_BYTES = 64 * 1024; // 64 KiB speculative prefix probe (bytes=0-65535)
const FETCH_TIMEOUT_MS = 25_000;
const INDEX_FETCH_TIMEOUT_MS = 120_000; // 120s for ultra-scale 100+ MB SafeTensors index files (e.g. Kimi-K3.1-Pro 117.6 MB)

const REPO_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,99}\/[A-Za-z0-9][A-Za-z0-9._-]{0,119}$/;
const FILE_RE = /^[A-Za-z0-9._-]{1,180}\.(safetensors|json|gguf)$/;
const TENSOR_RE = /^[A-Za-z0-9._-]{1,260}$/;

export function validateHfRepoId(raw: unknown): string {
  if (typeof raw !== 'string') throw new Error('Missing Hugging Face repository ID');
  const trimmed = raw.trim();
  if (!REPO_RE.test(trimmed) || trimmed.includes('..')) {
    throw new Error('Invalid Hugging Face repository ID (expected "owner/repo")');
  }
  return trimmed;
}

export function validateHfFileName(raw: unknown): string {
  if (typeof raw !== 'string') throw new Error('Missing file name');
  const trimmed = raw.trim();
  if (!FILE_RE.test(trimmed) || trimmed.includes('..')) {
    throw new Error('Invalid shard file name');
  }
  return trimmed;
}

export function validateHfTensorName(raw: unknown): string {
  if (typeof raw !== 'string') throw new Error('Missing tensor name');
  const trimmed = raw.trim();
  if (!TENSOR_RE.test(trimmed) || trimmed.includes('..')) {
    throw new Error('Invalid tensor name');
  }
  return trimmed;
}

export function validateByteRange(
  startRaw: unknown,
  endRaw: unknown,
  maxBytes = MAX_HF_SLICE_BYTES,
): { start: number; end: number } {
  const start = typeof startRaw === 'number' ? startRaw : Number(startRaw);
  const end = typeof endRaw === 'number' ? endRaw : Number(endRaw);
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end <= start) {
    throw new Error('Invalid byte range (expected safe integers with 0 <= start < end)');
  }
  if (end - start > maxBytes) {
    throw new Error(`Requested slice exceeds ${maxBytes} byte safety limit`);
  }
  return { start, end };
}

export interface SafeTensorHeaderEntry {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

export interface ParsedShardHeader {
  shard: string;
  dataStart: number;
  totalBytes: number;
  entries: Record<string, SafeTensorHeaderEntry>;
}

export interface HfManifestTensor {
  name: string;
  dtype: string;
  shape: number[];
  byteLength: number;
  shard: string;
  /** Non-zero for virtual-grouped split experts backed by real per-expert HF SafeTensors keys */
  splitExpertGroup?: {
    layerIndex: number;
    proj: 'gate' | 'up' | 'down';
    expertCount: number;
    perExpertByteLength: number;
    templatePrefix: string;
    templateProjName: string;
  };
  /** Base64-encoded real preview bytes sampled from Hugging Face when available */
  previewBase64?: string;
  /** Real RMS computed directly from sampled Hugging Face bytes */
  previewRms?: number;
  /** Only when exact source evidence covers the packed coefficient/sidecar layout. */
  nvfp4ScaleLayoutVerified?: boolean;
  nvfp4ScaleLayoutSampled?: boolean;
  descriptorEvidence?: "exact-header" | "template-estimate" | "grouped-index-template";
}

export interface HfRealMoELayerMetrics {
  layerIndex: number;
  metricKind: 'hf_router_bias' | 'hf_router_weight_l2';
  sourceTensor: string;
  routerScores: number[];
  expertRms?: number[];
  expertRmsKind?: 'router_derived' | 'ffn_weight' | 'unavailable';
  minRaw: number;
  maxRaw: number;
}

export interface HfRealMoEMetrics {
  sourceLabel: string;
  layers: Record<number, HfRealMoELayerMetrics>;
}

export interface HfModelManifestResponse {
  repo: string;
  revision?: string;
  modelType: string;
  architectures: string[];
  numLayers: number;
  hiddenSize: number;
  numExperts: number;
  numExpertsPerTok: number;
  numSharedExperts?: number;
  routedExpertHiddenSize?: number;
  routerActivation?: string;
  topkMethod?: string;
  hiddenAct?: string;
  vocabSize: number;
  contextLength: number;
  totalSizeBytes: number;
  totalRawTensorCount: number;
  shardCount: number;
  layoutKind: 'packed_3d' | 'split_experts' | 'dense';
  config: Record<string, unknown>;
  tensors: HfManifestTensor[];
  moeMetrics?: HfRealMoEMetrics;
}

export interface HfRepoLoadProgress {
  repo: string;
  stage: string;
  downloadedBytes: number;
  totalBytes: number;
  percent: number | null;
  startedAt: number;
  elapsedMs: number;
}

export type HfModelStatusResponse =
  | { status: 'loading'; progress: HfRepoLoadProgress }
  | { status: 'ready'; manifest: HfModelManifestResponse }
  | { status: 'error'; error: string };

interface CachedRepoIndex {
  repo: string;
  config: Record<string, unknown>;
  weightMap: Record<string, string>;
  shards: string[];
  totalSizeBytes: number;
  manifest: HfModelManifestResponse;
  fetchedAt: number;
}

const repoIndexCache = new Map<string, CachedRepoIndex>();
const repoRevisions = new Map<string, string>();
const pendingRevisions = new Map<string, Promise<string>>();
const inflightRepoLoads = new Map<string, Promise<CachedRepoIndex>>();
const repoLoadProgress = new Map<string, HfRepoLoadProgress>();
const repoLoadErrors = new Map<string, { error: string; failedAt: number }>();
const shardHeaderCache = new Map<string, ParsedShardHeader>();
const inflightShardHeaders = new Map<string, Promise<ParsedShardHeader>>();
const MAX_SHARD_HEADER_CACHE = 400;
type CachedTensorSlice = { bytes: Uint8Array; dtype: string; shape: number[]; totalBytes: number; shard: string };
const tensorSliceCache = new Map<string, CachedTensorSlice>();
const inflightSliceFetches = new Map<string, Promise<CachedTensorSlice>>();
const MAX_TENSOR_SLICE_CACHE = 320;
const MAX_CACHEABLE_SLICE_BYTES = 262_144;

let customHfFetcher: ((input: string, init?: RequestInit) => Promise<Response>) | null = null;

export function setHfProxyFetcherForTests(
  fetcher: ((input: string, init?: RequestInit) => Promise<Response>) | null,
): void {
  customHfFetcher = fetcher;
}

export function clearHfProxyCachesForTests(): void {
  repoIndexCache.clear();
  repoRevisions.clear(); pendingRevisions.clear();
  inflightRepoLoads.clear();
  repoLoadProgress.clear();
  repoLoadErrors.clear();
  shardHeaderCache.clear();
  inflightShardHeaders.clear();
  tensorSliceCache.clear();
  inflightSliceFetches.clear();
}

function updateRepoProgress(
  repo: string,
  patch: Partial<Omit<HfRepoLoadProgress, 'repo' | 'startedAt' | 'elapsedMs'>>,
) {
  const prev = repoLoadProgress.get(repo);
  const startedAt = prev?.startedAt ?? Date.now();
  const nextPercent =
    patch.percent === undefined
      ? (prev?.percent ?? null)
      : patch.percent === null
        ? (prev?.percent ?? null)
        : Math.max(prev?.percent ?? 0, patch.percent);
  const next: HfRepoLoadProgress = {
    repo,
    stage: patch.stage ?? prev?.stage ?? 'Connecting to Hugging Face Hub',
    downloadedBytes: patch.downloadedBytes ?? prev?.downloadedBytes ?? 0,
    totalBytes: patch.totalBytes ?? prev?.totalBytes ?? 0,
    percent: nextPercent,
    startedAt,
    elapsedMs: Date.now() - startedAt,
  };
  repoLoadProgress.set(repo, next);
}

/**
 * Safely parses a JSON response body, surfacing a clear error if an upstream server
 * or reverse proxy returned an HTML error page (e.g. "<!doctype html>") instead of JSON.
 */
export function parseJsonTextSafely<T>(rawText: string, contextLabel: string): T {
  const trimmed = rawText.trimStart();
  if (trimmed.startsWith('<')) {
    throw new Error(
      `${contextLabel} returned an HTML page instead of JSON (upstream gateway timeout or unavailable endpoint).`,
    );
  }
  try {
    return JSON.parse(rawText) as T;
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(`${contextLabel} returned invalid JSON: ${detail}`);
  }
}

async function readResponseTextWithProgress(res: Response, onProgress?: (downloadedBytes: number, totalBytes: number) => void): Promise<string> {
  return new TextDecoder("utf-8", {fatal:true}).decode(await readBoundedBody(res, MAX_HEADER_BYTES, onProgress));
}

function hfHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = {
    'User-Agent': 'WeightLab/1.0 (SafeTensors Range Inspector)',
    ...extra,
  };
  const token = process.env.HF_TOKEN?.trim();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

function buildHfResolveUrl(repo: string, file: string): string {
  // Always strictly anchored to HF_UPSTREAM_ORIGIN with validated repo and file
  const safeRepo = validateHfRepoId(repo);
  const safeFile = validateHfFileName(file);
  const revision=repoRevisions.get(safeRepo);
  if(!revision) throw new Error("Hugging Face repository revision is not pinned");
  return `${HF_UPSTREAM_ORIGIN}/${safeRepo}/resolve/${revision}/${safeFile}`;
}

async function ensureRepoRevision(repo: string): Promise<string> {
  const known=repoRevisions.get(repo); if(known)return known;
  const inflight=pendingRevisions.get(repo); if(inflight)return inflight;
  const job=(async()=>{
    const res=await fetchHfResilient(HF_UPSTREAM_ORIGIN+"/api/models/"+repo);
    if(!res.ok)throw new Error("Unable to resolve exact Hugging Face repository revision");
    const obj=parseJsonTextSafely<{sha?:string}>(new TextDecoder().decode(await readBoundedBody(res,4*1024*1024)),"repository revision");
    if(typeof obj.sha!=="string" || !/^[0-9a-f]{40}$/.test(obj.sha))throw new Error("Invalid Hugging Face immutable revision");
    repoRevisions.set(repo,obj.sha);return obj.sha;
  })();
  pendingRevisions.set(repo,job);
  try{return await job;}finally{pendingRevisions.delete(repo);}
}
async function fetchHfResilient(
  url: string,
  extraHeaders?: Record<string, string>,
  timeoutMs = FETCH_TIMEOUT_MS,
  maxAttempts = 3,
): Promise<Response> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      const fetchFn = customHfFetcher ?? fetch;
      const res = await fetchHfRedirects(url, hfHeaders(extraHeaders), AbortSignal.timeout(timeoutMs), fetchFn);
      if (
        (res.status === 429 || res.status === 502 || res.status === 503 || res.status === 504) &&
        attempt < maxAttempts
      ) {
        await res.body?.cancel();
        await new Promise((r) => setTimeout(r, 250 * attempt));
        continue;
      }
      return res;
    } catch (err) {
      lastError = err;
      if (attempt < maxAttempts) {
        await new Promise((r) => setTimeout(r, 250 * attempt));
        continue;
      }
    }
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}

export async function fetchShardHeader(repo: string, shard: string): Promise<ParsedShardHeader> {
  const safeRepo = validateHfRepoId(repo);
  const safeShard = validateHfFileName(shard);
  const cacheKey = `${safeRepo}::${safeShard}`;
  const cached = shardHeaderCache.get(cacheKey);
  if (cached) return cached;
  const inflight = inflightShardHeaders.get(cacheKey);
  if (inflight) return inflight;

  const job = (async (): Promise<ParsedShardHeader> => {
    await ensureRepoRevision(safeRepo);
    const url = buildHfResolveUrl(safeRepo, safeShard);
    const probeEndInclusive = SHARD_HEADER_PROBE_BYTES - 1;
    const r0 = await fetchHfResilient(url, { Range: `bytes=0-${probeEndInclusive}` });
    const prefix = await readBoundedRangePrefix(r0, probeEndInclusive);
    const dv = new DataView(prefix.bytes.buffer, prefix.bytes.byteOffset, 8);
    const headerLenBig = dv.getBigUint64(0, true);
    if (headerLenBig <= 0n || headerLenBig > BigInt(MAX_HEADER_BYTES)) {
      throw new Error(`Invalid SafeTensors header size (${headerLenBig}) in ${safeShard}`);
    }
    const headerLen = Number(headerLenBig);
    if (8 + headerLen > prefix.total) {
      throw new Error(`Invalid SafeTensors header size (${headerLen}) in ${safeShard}`);
    }

    let headerBytes: Uint8Array;
    if (8 + headerLen <= prefix.bytes.byteLength) {
      headerBytes = prefix.bytes.subarray(8, 8 + headerLen);
    } else {
      const tailStart = prefix.bytes.byteLength;
      const tailEndExclusive = 8 + headerLen;
      const r1 = await fetchHfResilient(url, { Range: `bytes=${tailStart}-${tailEndExclusive - 1}` });
      const tail = await readExactRange(r1, tailStart, tailEndExclusive, prefix.total);
      headerBytes = new Uint8Array(headerLen);
      const headPart = prefix.bytes.subarray(8);
      headerBytes.set(headPart, 0);
      headerBytes.set(tail.bytes, headPart.byteLength);
    }

    const hdrJson = parseJsonTextSafely<Record<string, unknown>>(
      new TextDecoder("utf-8", { fatal: true }).decode(headerBytes),
      "SafeTensors header (" + safeShard + ")",
    );
    const entries: Record<string, SafeTensorHeaderEntry> = Object.create(null);
    for (const [k, v] of Object.entries(hdrJson)) {
      if (k === "__metadata__") continue;
      if (!v || typeof v !== "object") throw new Error("Invalid remote tensor descriptor");
      validateHfTensorName(k);
      const rec = v as Partial<SafeTensorHeaderEntry>;
      if (
        typeof rec.dtype === 'string' &&
        Array.isArray(rec.shape) &&
        Array.isArray(rec.data_offsets) &&
        rec.data_offsets.length === 2 && rec.shape.every(n=>typeof n==="number"&&Number.isSafeInteger(n)&&n>=0) && rec.data_offsets.every(n=>typeof n==="number"&&Number.isSafeInteger(n)&&n>=0) && rec.data_offsets[1]>=rec.data_offsets[0] && rec.data_offsets[1]<=prefix.total-8-headerLen
      ) {
        entries[k] = {
          dtype: rec.dtype,
          shape: rec.shape.map((n) => Number(n)),
          data_offsets: [Number(rec.data_offsets[0]), Number(rec.data_offsets[1])],
        };
      } else throw new Error("Invalid remote tensor range or shape: "+k);
    }
    const nonEmpty=Object.values(entries).filter(e=>e.data_offsets[1]>e.data_offsets[0]).sort((a,b)=>a.data_offsets[0]-b.data_offsets[0]);
    let previousEnd=0;for(const e of nonEmpty){if(e.data_offsets[0]<previousEnd)throw new Error("Overlapping remote tensor ranges");previousEnd=e.data_offsets[1];}

    const parsed: ParsedShardHeader = {
      shard: safeShard,
      dataStart: 8 + headerLen,
      totalBytes: prefix.total,
      entries,
    };
    if (shardHeaderCache.size >= MAX_SHARD_HEADER_CACHE) {
      const oldestKey = shardHeaderCache.keys().next().value;
      if (oldestKey) shardHeaderCache.delete(oldestKey);
    }
    shardHeaderCache.set(cacheKey, parsed);
    return parsed;
  })();

  inflightShardHeaders.set(cacheKey, job);
  try {
    return await job;
  } finally {
    if (inflightShardHeaders.get(cacheKey) === job) {
      inflightShardHeaders.delete(cacheKey);
    }
  }
}

function readNum(obj: Record<string, unknown> | undefined, keys: string[]): number {
  if (!obj) return 0;
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'number' && Number.isFinite(v) && v > 0) return v;
  }
  return 0;
}

function readStr(obj: Record<string, unknown> | undefined, keys: string[]): string | undefined {
  if (!obj) return undefined;
  for (const k of keys) {
    const v = obj[k];
    if (typeof v === 'string' && v.trim().length > 0) return v.trim();
  }
  return undefined;
}

function normalizeLayerSuffixKey(name: string): string {
  return name.replace(/(layers|blk|h|block)\.\d+\./i, '$1.{L}.');
}

/**
 * Non-blocking status/start API for loading ultra-scale Hugging Face manifests.
 * Returns immediately (<10ms) with live byte progress so reverse proxies never time out
 * while downloading 100+ MB SafeTensors index files (e.g. Kimi-K3.1-Pro 117.6 MB).
 */
export function startOrPollHfRepoManifest(rawRepo: unknown, forceRetry = false): HfModelStatusResponse {
  const repo = validateHfRepoId(rawRepo);
  const existing = repoIndexCache.get(repo);
  if (existing && Date.now() - existing.fetchedAt < 30 * 60 * 1000) {
    return { status: 'ready', manifest: existing.manifest };
  }

  if (inflightRepoLoads.has(repo)) {
    const prog = repoLoadProgress.get(repo) ?? {
      repo,
      stage: 'Connecting to Hugging Face Hub',
      downloadedBytes: 0,
      totalBytes: 0,
      percent: null,
      startedAt: Date.now(),
      elapsedMs: 0,
    };
    return {
      status: 'loading',
      progress: { ...prog, elapsedMs: Date.now() - prog.startedAt },
    };
  }

  const recentErr = repoLoadErrors.get(repo);
  if (!forceRetry && recentErr && Date.now() - recentErr.failedAt < 3_000) {
    return { status: 'error', error: recentErr.error };
  }
  repoLoadErrors.delete(repo);

  updateRepoProgress(repo, {
    stage: 'Connecting to Hugging Face Hub',
    downloadedBytes: 0,
    totalBytes: 0,
    percent: null,
  });

  // Fire and track in background; errors are captured into repoLoadErrors
  void getOrLoadHfRepoIndex(repo).catch((err) => {
    const message = err instanceof Error ? err.message : String(err);
    repoLoadErrors.set(repo, { error: message, failedAt: Date.now() });
  });

  const prog = repoLoadProgress.get(repo)!;
  return {
    status: 'loading',
    progress: { ...prog, elapsedMs: Date.now() - prog.startedAt },
  };
}

export async function getOrLoadHfRepoIndex(rawRepo: unknown): Promise<CachedRepoIndex> {
  const repo = validateHfRepoId(rawRepo);
  const existing = repoIndexCache.get(repo);
  if (existing && Date.now() - existing.fetchedAt < 30 * 60 * 1000) {
    return existing;
  }
  const inflight = inflightRepoLoads.get(repo);
  if (inflight) {
    return inflight;
  }

  const promise = loadHfRepoIndexInternal(repo)
    .then((result) => {
      repoLoadErrors.delete(repo);
      repoLoadProgress.delete(repo);
      return result;
    })
    .catch((err) => {
      const message = err instanceof Error ? err.message : String(err);
      repoLoadErrors.set(repo, { error: message, failedAt: Date.now() });
      repoLoadProgress.delete(repo);
      throw err;
    })
    .finally(() => {
      inflightRepoLoads.delete(repo);
    });

  inflightRepoLoads.set(repo, promise);
  return promise;
}

async function loadHfRepoIndexInternal(repo: string): Promise<CachedRepoIndex> {
  updateRepoProgress(repo, {
    stage: 'Fetching config.json & model.safetensors.index.json',
    downloadedBytes: 0,
    totalBytes: 0,
    percent: null,
  });

  const revision=await ensureRepoRevision(repo);
  const [cfgRes,idxRes]=await Promise.all([fetchHfResilient(buildHfResolveUrl(repo,"config.json")),fetchHfResilient(buildHfResolveUrl(repo,"model.safetensors.index.json"),undefined,INDEX_FETCH_TIMEOUT_MS)]);
  const config: Record<string,unknown>=cfgRes.ok ? parseJsonTextSafely<Record<string,unknown>>(new TextDecoder("utf-8",{fatal:true}).decode(await readBoundedBody(cfgRes,4*1024*1024)),repo+"/config.json") : {};
  const textCfg =
    config.text_config && typeof config.text_config === 'object'
      ? (config.text_config as Record<string, unknown>)
      : config.llm_config && typeof config.llm_config === 'object'
        ? (config.llm_config as Record<string, unknown>)
        : undefined;

  let weightMap: Record<string, string> = {};
  let totalSizeBytes = 0;

  if (idxRes.ok) {
    const idxText = await readResponseTextWithProgress(idxRes, (downloaded, total) => {
      updateRepoProgress(repo, {
        stage: 'Downloading SafeTensors shard index',
        downloadedBytes: downloaded,
        totalBytes: total,
        percent: total > 0 ? Math.min(99, Math.round((downloaded / total) * 100)) : null,
      });
    });
    updateRepoProgress(repo, {
      stage: 'Parsing SafeTensors tensor map',
      percent: 82,
    });
    const idxJson = parseJsonTextSafely<{
      metadata?: { total_size?: number | string };
      weight_map?: Record<string, string>;
    }>(idxText, `${repo}/model.safetensors.index.json`);
    weightMap = idxJson.weight_map ?? {};
    for (const [name,file] of Object.entries(weightMap)) {validateHfTensorName(name);validateHfFileName(file);}
    totalSizeBytes = Number(idxJson.metadata?.total_size ?? 0) || 0;
  } else {
    // Fallback: single non-sharded model.safetensors
    updateRepoProgress(repo, {
      stage: 'Reading single SafeTensors header',
      percent: 50,
    });
    const singleHdr = await fetchShardHeader(repo, 'model.safetensors');
    for (const [tName, entry] of Object.entries(singleHdr.entries)) {
      weightMap[tName] = 'model.safetensors';
      totalSizeBytes += Math.max(0, entry.data_offsets[1] - entry.data_offsets[0]);
    }
  }

  const allTensorNames = Object.keys(weightMap);
  if (allTensorNames.length === 0) {
    throw new Error(`No SafeTensors weights found in Hugging Face repository "${repo}"`);
  }

  const shards = Array.from(new Set(Object.values(weightMap))).sort();
  const modelType =
    (typeof config.model_type === 'string' && config.model_type) ||
    (typeof textCfg?.model_type === 'string' && textCfg.model_type) ||
    'transformer';
  const architectures = Array.isArray(config.architectures)
    ? config.architectures.filter((a): a is string => typeof a === 'string')
    : [];
  const numLayers =
    readNum(config, ['num_hidden_layers', 'n_layer', 'num_layers']) ||
    readNum(textCfg, ['num_hidden_layers', 'n_layer', 'num_layers']);
  const hiddenSize =
    readNum(config, ['hidden_size', 'n_embd', 'd_model']) ||
    readNum(textCfg, ['hidden_size', 'n_embd', 'd_model']);
  const numExperts =
    readNum(config, ['n_routed_experts', 'num_experts', 'num_local_experts', 'moe_num_experts']) ||
    readNum(textCfg, ['n_routed_experts', 'num_experts', 'num_local_experts', 'moe_num_experts']);
  const numExpertsPerTok =
    readNum(config, ['num_experts_per_tok', 'num_experts_per_token', 'moe_top_k', 'num_selected_experts']) ||
    readNum(textCfg, ['num_experts_per_tok', 'num_experts_per_token', 'moe_top_k', 'num_selected_experts']) ||
    readNum(config, ['top_k']) ||
    readNum(textCfg, ['top_k']);
  const numSharedExperts =
    readNum(config, ['num_shared_experts', 'n_shared_experts']) ||
    readNum(textCfg, ['num_shared_experts', 'n_shared_experts']) ||
    undefined;
  const routedExpertHiddenSize =
    readNum(config, ['routed_expert_hidden_size']) ||
    readNum(textCfg, ['routed_expert_hidden_size']) ||
    undefined;
  const routerActivation =
    readStr(config, ['moe_router_activation_func', 'scoring_func']) ||
    readStr(textCfg, ['moe_router_activation_func', 'scoring_func']);
  const topkMethod =
    readStr(config, ['topk_method']) ||
    readStr(textCfg, ['topk_method']);
  const hiddenAct =
    readStr(config, ['hidden_act']) ||
    readStr(textCfg, ['hidden_act']);
  const vocabSize =
    readNum(config, ['vocab_size']) || readNum(textCfg, ['vocab_size']);
  const contextLength =
    readNum(config, ['max_position_embeddings', 'max_seq_len']) ||
    readNum(textCfg, ['max_position_embeddings', 'max_seq_len']);

  let tensors: HfManifestTensor[] = [];
  let layoutKind: 'packed_3d' | 'split_experts' | 'dense' = 'dense';
  const splitRe = /^(.*?(?:layers|blk|h|block)\.(\d+)\..*?experts\.)(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$/;
  const hasSplitExperts = allTensorNames.some((n) => splitRe.test(n));

  if (allTensorNames.length <= 5000 && !hasSplitExperts) {
    // Compact / packed 3D layout (e.g., Tesseract3D/ERGO-NVFP4 with 1,401 tensors across 65 shards)
    // Fetch all real shard headers in fast parallel batches!
    updateRepoProgress(repo, {
      stage: `Inspecting ${shards.length} SafeTensors shard headers`,
      percent: 60,
    });
    const shardHeaders = new Map<string, ParsedShardHeader>();
    const BATCH = 16;
    for (let i = 0; i < shards.length; i += BATCH) {
      const slice = shards.slice(i, i + BATCH);
      const results = await Promise.all(slice.map((s) => fetchShardHeader(repo, s)));
      for (const h of results) shardHeaders.set(h.shard, h);
    }

    let sumBytes = 0;
    let hasPacked3D = false;
    for (const tName of allTensorNames) {
      const shard = weightMap[tName];
      const hdr = shardHeaders.get(shard);
      const entry = hdr?.entries[tName];
      if (!entry) continue;
      const byteLength = Math.max(0, entry.data_offsets[1] - entry.data_offsets[0]);
      sumBytes += byteLength;
      if (entry.shape.length >= 3 && entry.shape[0] >= 2) hasPacked3D = true;
      tensors.push({
        name: tName,
        dtype: entry.dtype,
        shape: entry.shape,
        byteLength,
        shard,
      });
    }
    if (totalSizeBytes === 0) totalSizeBytes = sumBytes;
    layoutKind = hasPacked3D || numExperts >= 2 ? 'packed_3d' : 'dense';
  } else {
    // Split-expert SafeTensors (e.g., Mixtral, Qwen4 124K, DeepSeek-V4.1 188K, GLM-5.3 232K, Kimi-K3.1 992K)
    layoutKind = 'split_experts';
    const expertScaleRe = /experts\.\d+\..*(?:scale|scale_2|scale_inv|zero|bias)$/;

    interface LayerSplitMeta {
      layerIndex: number;
      proj: 'gate' | 'up' | 'down';
      prefix: string;
      projName: string;
      maxExpertIdx: number;
      count: number;
      sampleTensorName: string;
      sampleShard: string;
    }

    const splitGroups = new Map<string, LayerSplitMeta>();
    const nonExpertNames: string[] = [];

    for (const tName of allTensorNames) {
      const m = splitRe.exec(tName);
      if (m) {
        const prefix = m[1];
        const layerIndex = Number.parseInt(m[2], 10);
        const expertIdx = Number.parseInt(m[3], 10);
        const projName = m[4];
        const proj: 'gate' | 'up' | 'down' =
          projName === 'gate_proj' || projName === 'w1'
            ? 'gate'
            : projName === 'up_proj' || projName === 'w3'
              ? 'up'
              : 'down';
        const gKey = `${layerIndex}::${proj}`;
        let grp = splitGroups.get(gKey);
        if (!grp) {
          grp = {
            layerIndex,
            proj,
            prefix,
            projName,
            maxExpertIdx: expertIdx,
            count: 1,
            sampleTensorName: tName,
            sampleShard: weightMap[tName],
          };
          splitGroups.set(gKey, grp);
        } else {
          grp.count += 1;
          if (expertIdx > grp.maxExpertIdx) grp.maxExpertIdx = expertIdx;
          if (expertIdx === 0) {
            grp.sampleTensorName = tName;
            grp.sampleShard = weightMap[tName];
          }
        }
        continue;
      }
      if (expertScaleRe.test(tName)) {
        // Keep scale tensors in weightMap on server for on-demand inspection, omit from main UI list
        continue;
      }
      nonExpertNames.push(tName);
    }

    // Pick a compact representative set of shards to inspect real headers immediately:
    // - Shard 0 & last shard (embeddings / lm_head)
    // - Shards containing first MoE layer & mid-model MoE layer
    const shardsToInspect = new Set<string>();
    if (shards.length > 0) shardsToInspect.add(shards[0]);
    if (shards.length > 1) shardsToInspect.add(shards[shards.length - 1]);

    const sortedGroupList = Array.from(splitGroups.values()).sort(
      (a, b) => a.layerIndex - b.layerIndex || a.proj.localeCompare(b.proj),
    );
    const firstMoELayer = sortedGroupList[0]?.layerIndex ?? 1;
    const midMoELayer = sortedGroupList[Math.floor(sortedGroupList.length / 2)]?.layerIndex ?? firstMoELayer;

    for (const grp of sortedGroupList) {
      if (grp.layerIndex === firstMoELayer || grp.layerIndex === midMoELayer) {
        shardsToInspect.add(grp.sampleShard);
      }
    }
    const maxSampleShards = allTensorNames.length > 400_000 ? 8 : 14;
    for (const name of nonExpertNames) {
      if (
        /(?:layers|blk)\.(0|1|5)\./.test(name) ||
        name.includes(`layers.${firstMoELayer}.`) ||
        /embed_tokens|lm_head|token_embd/i.test(name)
      ) {
        shardsToInspect.add(weightMap[name]);
        if (shardsToInspect.size >= maxSampleShards) break;
      }
    }

    updateRepoProgress(repo, {
      stage: `Inspecting ${shardsToInspect.size} representative SafeTensors shard headers`,
      percent: 86,
    });

    const fetchedHeaders = await Promise.all(
      Array.from(shardsToInspect).map((s) => fetchShardHeader(repo, s)),
    );
    const headerByShard = new Map<string, ParsedShardHeader>();
    const templateEntryByNormName = new Map<string, SafeTensorHeaderEntry>();

    for (const h of fetchedHeaders) {
      headerByShard.set(h.shard, h);
      for (const [k, entry] of Object.entries(h.entries)) {
        const norm = normalizeLayerSuffixKey(k);
        if (!templateEntryByNormName.has(norm)) {
          templateEntryByNormName.set(norm, entry);
        }
      }
    }

    // Resolve exact single-expert shapes per projection from the inspected real SafeTensors headers
    const expertTemplateByProj = new Map<'gate' | 'up' | 'down', { dtype: string; shape: number[]; byteLength: number }>();
    for (const grp of sortedGroupList) {
      if (expertTemplateByProj.has(grp.proj)) continue;
      const hdr = headerByShard.get(grp.sampleShard);
      const entry = hdr?.entries[grp.sampleTensorName];
      if (entry) {
        expertTemplateByProj.set(grp.proj, {
          dtype: entry.dtype,
          shape: entry.shape,
          byteLength: Math.max(0, entry.data_offsets[1] - entry.data_offsets[0]),
        });
      }
    }

    // Emit non-expert real tensors (skipping per-tensor tiny scalar input_scale/weight_scale_2 if count is huge)
    const filteredNonExperts =
      nonExpertNames.length > 4000
        ? nonExpertNames.filter((n) => !/\.(input_scale|weight_scale_2)$/.test(n))
        : nonExpertNames;

    for (const tName of filteredNonExperts) {
      const shard = weightMap[tName];
      const exactEntry = headerByShard.get(shard)?.entries[tName];
      const entry = exactEntry ?? templateEntryByNormName.get(normalizeLayerSuffixKey(tName));
      // US-009: Never fabricate synthetic BF16 / [hiddenSize || 1] / byteLength=0 entries for uninspected tensors
      if (!entry) continue;
      const byteLength = Math.max(0, entry.data_offsets[1] - entry.data_offsets[0]);
      if (byteLength <= 0) continue;
      tensors.push({
        name: tName,
        dtype: entry.dtype,
        shape: entry.shape,
        byteLength,
        shard,
        descriptorEvidence: exactEntry ? "exact-header" : "template-estimate",
      });
    }

    // Emit one real indexed 3D expert tensor per (layer, proj) covering all real experts 0..E-1
    for (const grp of sortedGroupList) {
      const exactEntry = headerByShard.get(grp.sampleShard)?.entries[grp.sampleTensorName];
      const tmpl = exactEntry
        ? {
            dtype: exactEntry.dtype,
            shape: exactEntry.shape,
            byteLength: Math.max(0, exactEntry.data_offsets[1] - exactEntry.data_offsets[0]),
          }
        : expertTemplateByProj.get(grp.proj);
      if (!tmpl) continue;
      const expertCount = grp.maxExpertIdx + 1;
      // A virtual group cannot invent absent expert indices.
      if(grp.count!==expertCount)continue;
      const sampleScaleName=grp.sampleTensorName+"_scale";
      const sampleScale=headerByShard.get(weightMap[sampleScaleName])?.entries[sampleScaleName];
      const scaleShape=tmpl.shape.map((n,i)=>i===tmpl.shape.length-1?n/8:n);
      const sampleMatches=!!sampleScale && sampleScale.dtype==="F8_E4M3" && scaleShape.every(Number.isInteger) && sampleScale.shape.length===scaleShape.length && sampleScale.shape.every((n,i)=>n===scaleShape[i]) && (sampleScale.data_offsets[1]-sampleScale.data_offsets[0])*8===tmpl.byteLength;
      let allScaleIndexed=true, allExact=sampleMatches;
      for(let e=0;e<expertCount;e++){const name=grp.prefix+e+"."+grp.projName+".weight",side=name+"_scale";if(!weightMap[name]||!weightMap[side]){allScaleIndexed=false;allExact=false;break;}const w=headerByShard.get(weightMap[name])?.entries[name],a=headerByShard.get(weightMap[side])?.entries[side];if(!w||!a||w.dtype!==tmpl.dtype||w.shape.length!==tmpl.shape.length||w.shape.some((n,i)=>n!==tmpl.shape[i])||w.data_offsets[1]-w.data_offsets[0]!==tmpl.byteLength||a.dtype!=="F8_E4M3"||a.shape.length!==scaleShape.length||a.shape.some((n,i)=>n!==scaleShape[i])||(a.data_offsets[1]-a.data_offsets[0])*8!==tmpl.byteLength)allExact=false;}
      const canonicalName = `${grp.prefix}${grp.projName}.weight`;
      tensors.push({
        name: canonicalName,
        dtype: tmpl.dtype,
        shape: [expertCount, ...tmpl.shape],
        byteLength: expertCount * tmpl.byteLength,
        shard: grp.sampleShard,
        descriptorEvidence:"grouped-index-template",
        nvfp4ScaleLayoutVerified:allExact && allScaleIndexed,
        nvfp4ScaleLayoutSampled:sampleMatches && allScaleIndexed,
        splitExpertGroup: {
          layerIndex: grp.layerIndex,
          proj: grp.proj,
          expertCount,
          perExpertByteLength: tmpl.byteLength,
          templatePrefix: grp.prefix,
          templateProjName: grp.projName,
        },
      });
    }
  }

  // Time budget for optional live preview + router sweeps so ultra-scale 93L repos return promptly
  const isUltraScaleRepo = allTensorNames.length > 400_000;
  const previewBudgetDeadline = Date.now() + (isUltraScaleRepo ? 6_000 : 14_000);

  // 1. Sample real preview bytes (64 B each) across the full transformer depth
  //    so Studio 3D Model renders authentic Hugging Face bitmaps & RMS per layer (not all-zero walls)
  updateRepoProgress(repo, {
    stage: 'Sampling live layer weight slices',
    percent: 91,
  });
  const layerRmsMap = new Map<number, number>();
  const previewJobs: { target: HfManifestTensor; realTensorName: string }[] = [];
  const seenPreviewKey = new Set<string>();
  const isQuantScaleName = (n: string) =>
    /\.(?:weight_scale|weight_scale_2|input_scale|scale_inv|scale|zero_point|qzeros)$/i.test(n);
  const isNonLanguageName = (n: string) =>
    /^(?:model\.)?(?:vision|visual|vision_tower|vision_model|audio|image_newline|multi_modal_projector|mm_projector|mtp|engram|hyper_connection_mixer|ple)\b/i.test(n);

  // Pick embedding + output head
  for (const t of tensors) {
    if (t.splitExpertGroup || t.byteLength < 16 || isQuantScaleName(t.name) || isNonLanguageName(t.name)) continue;
    if (/embed_tokens|tok_embeddings|token_embd|lm_head\.weight|^output\.weight$/i.test(t.name)) {
      if (!seenPreviewKey.has(t.name) && previewJobs.length < 2) {
        seenPreviewKey.add(t.name);
        previewJobs.push({ target: t, realTensorName: t.name });
      }
    }
  }

  // Group candidate language-layer attn + FFN/expert tensors
  const layerAttnCandidate = new Map<number, HfManifestTensor>();
  const layerFfnCandidate = new Map<number, HfManifestTensor>();
  for (const t of tensors) {
    if (t.byteLength < 16 || isQuantScaleName(t.name) || isNonLanguageName(t.name)) continue;
    const lIdx = extractLanguageLayerIndex(t.name);
    if (lIdx === null) continue;
    if (t.splitExpertGroup) {
      if (!layerFfnCandidate.has(lIdx)) layerFfnCandidate.set(lIdx, t);
      continue;
    }
    if (
      !layerAttnCandidate.has(lIdx) &&
      /(?:q_proj|q_a_proj|wq_a|wqkv|qkv_proj|in_proj_qkv|o_proj|out_proj|linear_attn|attn_q)/i.test(t.name)
    ) {
      layerAttnCandidate.set(lIdx, t);
    } else if (
      !layerFfnCandidate.has(lIdx) &&
      /(?:down_proj|up_proj|gate_proj|fc1|fc2|\.w1\.|\.w2\.|\.w3\.)/i.test(t.name)
    ) {
      layerFfnCandidate.set(lIdx, t);
    }
  }

  const detectedLangLayers = Array.from(
    new Set<number>([...layerAttnCandidate.keys(), ...layerFfnCandidate.keys()]),
  ).sort((a, b) => a - b);
  const layerStride = detectedLangLayers.length > 72 ? 4 : detectedLangLayers.length > 48 ? 2 : 1;
  const maxLayerIdx = detectedLangLayers[detectedLangLayers.length - 1] ?? -1;

  for (let i = 0; i < detectedLangLayers.length; i++) {
    const lIdx = detectedLangLayers[i];
    if (layerStride > 1 && i % layerStride !== 0 && lIdx !== maxLayerIdx) continue;
    const attnT = layerAttnCandidate.get(lIdx);
    if (attnT && !seenPreviewKey.has(attnT.name)) {
      seenPreviewKey.add(attnT.name);
      previewJobs.push({ target: attnT, realTensorName: attnT.name });
    }
    const ffnT = layerFfnCandidate.get(lIdx);
    if (ffnT && !seenPreviewKey.has(ffnT.name)) {
      seenPreviewKey.add(ffnT.name);
      const realTensorName = ffnT.splitExpertGroup
        ? `${ffnT.splitExpertGroup.templatePrefix}0.${ffnT.splitExpertGroup.templateProjName}.weight`
        : ffnT.name;
      previewJobs.push({ target: ffnT, realTensorName });
    }
  }

  const PREVIEW_BATCH = 14;
  for (let i = 0; i < previewJobs.length; i += PREVIEW_BATCH) {
    if (i > 0 && Date.now() > previewBudgetDeadline) break;
    const batch = previewJobs.slice(i, i + PREVIEW_BATCH);
    await Promise.all(
      batch.map(async ({ target, realTensorName }) => {
        try {
          const sliceBytes = target.splitExpertGroup
            ? Math.min(64, target.splitExpertGroup.perExpertByteLength)
            : Math.min(64, target.byteLength);
          const raw = await fetchHfTensorSliceInternal(repo, weightMap, realTensorName, 0, sliceBytes);
          const expShape=target.splitExpertGroup?target.shape.slice(1):target.shape;
          const expBytes=target.splitExpertGroup?target.splitExpertGroup.perExpertByteLength:target.byteLength;
          if (raw.bytes.byteLength > 0 && raw.dtype===target.dtype && raw.totalBytes===expBytes && raw.shape.length===expShape.length && raw.shape.every((n,i)=>n===expShape[i])) {
            target.previewBase64 = Buffer.from(raw.bytes).toString('base64');
            const rms = raw.dtype.toUpperCase()==="U8"?undefined:computeSampledByteRms(raw.bytes, raw.dtype || target.dtype);
            if (rms !== undefined) {
              target.previewRms = rms;
              const lIdx = extractLanguageLayerIndex(target.name);
              if (lIdx !== null && !layerRmsMap.has(lIdx) && rms > 0) {
                layerRmsMap.set(lIdx, rms);
              }
            }
          }
        } catch {
          // Non-fatal: tensor still streams live on demand when inspected
        }
      }),
    );
  }

  // 2. Stream REAL Hugging Face MoE router biases / router weight matrices across MoE layers
  //    so MoE 3D router scores, Top-K highlights, routing arcs, and RMS profiles are 100% real (zero PRNG)
  let moeMetrics: HfRealMoEMetrics | undefined;
  if (numExperts >= 2) {
    updateRepoProgress(repo, {
      stage: 'Streaming live MoE router bias & gate metrics',
      percent: 95,
    });
    const biasByLayer = new Map<number, string>();
    const weightByLayer = new Map<number, string>();

    for (const tName of allTensorNames) {
      if (isNonLanguageName(tName) || isQuantScaleName(tName)) continue;
      const lIdx = extractLanguageLayerIndex(tName);
      if (lIdx === null) continue;
      if (/(?:e_score_correction_bias|(?:ffn|mlp|block_sparse_moe|feed_forward)\.(?:gate|router)\.bias)$/i.test(tName)) {
        if (!biasByLayer.has(lIdx)) biasByLayer.set(lIdx, tName);
      } else if (
        /(?:ffn|mlp|block_sparse_moe|feed_forward)\.(?:gate\.weight|gate_kernel|router(?:\.layer)?\.weight)$/i.test(tName)
      ) {
        if (!weightByLayer.has(lIdx)) weightByLayer.set(lIdx, tName);
      }
    }

    const sortedMoeLayerIndices = Array.from(
      new Set<number>([...biasByLayer.keys(), ...weightByLayer.keys()]),
    ).sort((a, b) => a - b);

    // Prioritize evenly-spaced coverage first on 70+ layer ultra-scale models so time-budgeted profiling spans full depth
    const orderedMoeLayers =
      sortedMoeLayerIndices.length > 68
        ? [
            ...sortedMoeLayerIndices.filter(
              (_, idx) => idx === 0 || idx === sortedMoeLayerIndices.length - 1 || idx % 3 === 0,
            ),
            ...sortedMoeLayerIndices.filter(
              (_, idx) => idx !== 0 && idx !== sortedMoeLayerIndices.length - 1 && idx % 3 !== 0,
            ),
          ]
        : sortedMoeLayerIndices;

    const realLayers: Record<number, HfRealMoELayerMetrics> = {};
    let biasLayerCount = 0;
    let weightL2LayerCount = 0;
    let detectedMetricDtype = '';

    const routerBudgetDeadline = Date.now() + (isUltraScaleRepo ? 24_000 : 40_000);
    const ROUTER_BATCH = 14;
    for (let i = 0; i < orderedMoeLayers.length; i += ROUTER_BATCH) {
      if (i > 0 && Date.now() > routerBudgetDeadline) break;
      const batch = orderedMoeLayers.slice(i, i + ROUTER_BATCH);
      await Promise.all(
        batch.map(async (lIdx) => {
          const layerBaseRms = layerRmsMap.get(lIdx) ?? 0.14;
          const biasName = biasByLayer.get(lIdx);
          if (biasName) {
            try {
              const shard = weightMap[biasName];
              const hdr = shard ? await fetchShardHeader(repo, shard) : null;
              const entry = hdr?.entries[biasName];
              if (entry && entry.shape.length === 1 && entry.shape[0] === numExperts) {
                const byteLen = Math.max(0, entry.data_offsets[1] - entry.data_offsets[0]);
                if (byteLen > 0 && byteLen <= 65_536) {
                  const raw = await fetchHfTensorSliceInternal(repo, weightMap, biasName, 0, byteLen);
                  const computed = computeRealRouterMetricsFromSlice(
                    raw.bytes,
                    raw.dtype,
                    raw.shape,
                    numExperts,
                    layerBaseRms,
                  );
                  if (computed) {
                    realLayers[lIdx] = {
                      layerIndex: lIdx,
                      metricKind: computed.metricKind,
                      sourceTensor: biasName,
                      routerScores: computed.routerScores,
                      expertRms: computed.expertRms,
                      expertRmsKind: computed.expertRmsKind,
                      minRaw: computed.minRaw,
                      maxRaw: computed.maxRaw,
                    };
                    biasLayerCount++;
                    if (!detectedMetricDtype) detectedMetricDtype = raw.dtype;
                    return;
                  }
                }
              }
            } catch {
              // Fall through to router weight L2 norm if bias slice fails
            }
          }

          const weightName = weightByLayer.get(lIdx);
          if (weightName) {
            try {
              const shard = weightMap[weightName];
              const hdr = shard ? await fetchShardHeader(repo, shard) : null;
              const entry = hdr?.entries[weightName];
              if (entry && entry.shape.length === 2) {
                const elemBytes = entry.dtype.toUpperCase() === 'F32' ? 4 : 2;
                const totalBytes = Math.max(0, entry.data_offsets[1] - entry.data_offsets[0]);
                let fetchBytes = 0;
                if (entry.shape[1] === numExperts && entry.shape[0] !== numExperts) {
                  // Transposed [H, E] (e.g. ERGO gate_kernel [8192, 256]): stream first 64 rows (32 KB)
                  fetchBytes = Math.min(totalBytes, Math.min(entry.shape[0], 64) * numExperts * elemBytes);
                } else if (entry.shape[0] === numExperts) {
                  // Standard [E, H] (e.g. Qwen4 gate.weight [256, 2048]): stream full matrix up to 8 MiB
                  fetchBytes = Math.min(totalBytes, 8 * 1024 * 1024);
                }
                if (fetchBytes > 0) {
                  const raw = await fetchHfTensorSliceInternal(repo, weightMap, weightName, 0, fetchBytes);
                  const computed = computeRealRouterMetricsFromSlice(
                    raw.bytes,
                    raw.dtype,
                    raw.shape,
                    numExperts,
                    layerBaseRms,
                  );
                  if (computed) {
                    realLayers[lIdx] = {
                      layerIndex: lIdx,
                      metricKind: computed.metricKind,
                      sourceTensor: weightName,
                      routerScores: computed.routerScores,
                      expertRms: computed.expertRms,
                      expertRmsKind: computed.expertRmsKind,
                      minRaw: computed.minRaw,
                      maxRaw: computed.maxRaw,
                    };
                    weightL2LayerCount++;
                    if (!detectedMetricDtype) detectedMetricDtype = raw.dtype;
                  }
                }
              }
            } catch {
              // Non-fatal per-layer fallback
            }
          }
        }),
      );
    }

    const totalProfiled = biasLayerCount + weightL2LayerCount;
    if (totalProfiled > 0) {
      const kindText =
        biasLayerCount >= weightL2LayerCount
          ? `Live HF Router Bias (${detectedMetricDtype || 'F32'})`
          : `Live HF Router Weight L2 (${detectedMetricDtype || 'BF16'})`;
      moeMetrics = {
        sourceLabel: `${kindText} · ${totalProfiled}/${sortedMoeLayerIndices.length}L`,
        layers: realLayers,
      };
    }
  }

  const manifest: HfModelManifestResponse = {
    repo,
    revision,
    modelType,
    architectures,
    numLayers,
    hiddenSize,
    numExperts,
    numExpertsPerTok,
    numSharedExperts,
    routedExpertHiddenSize,
    routerActivation,
    topkMethod,
    hiddenAct,
    vocabSize,
    contextLength,
    totalSizeBytes,
    totalRawTensorCount: allTensorNames.length,
    shardCount: shards.length,
    layoutKind,
    config,
    tensors,
    moeMetrics,
  };

  const cached: CachedRepoIndex = {
    repo,
    config,
    weightMap,
    shards,
    totalSizeBytes,
    manifest,
    fetchedAt: Date.now(),
  };
  repoIndexCache.set(repo, cached);
  return cached;
}

export function extractLanguageLayerIndex(name: string): number | null {
  if (/^(?:model\.)?(?:vision|visual|vision_tower|vision_model|audio|mtp|engram)\b/i.test(name)) {
    return null;
  }
  const m = name.match(/(?:^|\.)(?:layers|blk|h|block)\.(\d+)\./i);
  if (!m) return null;
  const idx = Number.parseInt(m[1], 10);
  return Number.isFinite(idx) && idx >= 0 ? idx : null;
}

export function decodeBf16ToFloat32(bytes: Uint8Array): Float32Array {
  const count = Math.floor(bytes.byteLength / 2);
  const out = new Float32Array(count);
  const u32 = new Uint32Array(out.buffer);
  for (let i = 0; i < count; i++) {
    const lo = bytes[i * 2];
    const hi = bytes[i * 2 + 1];
    u32[i] = ((hi << 8) | lo) << 16;
  }
  return out;
}

export function decodeF16ToFloat32(bytes: Uint8Array): Float32Array {
  const count = Math.floor(bytes.byteLength / 2);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const h = bytes[i * 2] | (bytes[i * 2 + 1] << 8);
    const sign = (h & 0x8000) !== 0 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x03ff;
    if (exp === 0) {
      out[i] = frac === 0 ? 0 : sign * Math.pow(2, -14) * (frac / 1024);
    } else if (exp === 31) {
      out[i] = frac === 0 ? sign * Infinity : Number.NaN;
    } else {
      out[i] = sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
    }
  }
  return out;
}

function decodeSliceByDtype(bytes: Uint8Array, dtype: string): Float32Array {
  const upper = dtype.toUpperCase();
  if (upper === 'F32' || upper === 'FLOAT32') {
    const count = Math.floor(bytes.byteLength / 4);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getFloat32(i * 4, true);
    return out;
  }
  if (upper === 'BF16' || upper === 'BFLOAT16') {
    return decodeBf16ToFloat32(bytes);
  }
  if (upper === 'F16' || upper === 'FLOAT16') {
    return decodeF16ToFloat32(bytes);
  }
  if (upper === 'F64' || upper === 'FLOAT64') {
    const count = Math.floor(bytes.byteLength / 8);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getFloat64(i * 8, true);
    return out;
  }
  if (upper === 'F8_E4M3' || upper === 'FP8_E4M3') {
    const out = new Float32Array(bytes.byteLength);
    for (let i = 0; i < bytes.byteLength; i++) out[i] = f8E4M3ToF32(bytes[i]);
    return out;
  }
  if (upper === 'I8') {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const out = new Float32Array(bytes.byteLength);
    for (let i = 0; i < bytes.byteLength; i++) out[i] = dv.getInt8(i);
    return out;
  }
  if (upper === 'I16') {
    const count = Math.floor(bytes.byteLength / 2);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getInt16(i * 2, true);
    return out;
  }
  if (upper === 'I32') {
    const count = Math.floor(bytes.byteLength / 4);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = dv.getInt32(i * 4, true);
    return out;
  }
  // US-007: Never fabricate (b - 128) / 128 pseudo-floats for unsupported/packed dtypes
  return new Float32Array(0);
}

export function computeSampledByteRms(
  bytes: Uint8Array,
  dtype: string,
  sidecarScaleBytes?: Uint8Array | null,
  scale2 = 1.0,
): number | undefined {
  if (bytes.byteLength === 0) return undefined;
  const upper = dtype.toUpperCase();
  if (upper === 'U8' || upper === 'NVFP4' || upper === 'FP4') {
    // US-007 / UB-002: Never invent a 0.06 magic scale! Only compute physical RMS when real sidecar scales are provided.
    if (!sidecarScaleBytes || sidecarScaleBytes.byteLength === 0) {
      return undefined;
    }
    const decoded = decodePackedFp4(bytes, sidecarScaleBytes, scale2, 16);
    let sumSq = 0;
    let count = 0;
    for (let i = 0; i < decoded.length; i++) {
      const v = decoded[i];
      if (Number.isFinite(v)) {
        sumSq += v * v;
        count++;
      }
    }
    return count > 0 ? Math.sqrt(sumSq / count) : undefined;
  }
  const floats = decodeSliceByDtype(bytes, upper);
  if (floats.length === 0) return undefined;
  let sumSq = 0;
  let count = 0;
  for (let i = 0; i < floats.length; i++) {
    const v = floats[i];
    if (Number.isFinite(v)) {
      sumSq += v * v;
      count++;
    }
  }
  return count > 0 ? Math.sqrt(sumSq / count) : undefined;
}

/**
 * Pure, deterministic decoder computing static per-expert router priors (and router-derived
 * weight norms ONLY when a 2D router weight matrix is decoded) directly from Hugging Face SafeTensors.
 * Note: Static checkpoint inspection does not run token-conditioned forward passes; these are
 * unstretched static gate-norm / bias priors (never min-max stretched to [0.04, 0.96]).
 * Returns null if the slice is degenerate (e.g. all-equal constants on a 1D bias vector).
 */
export function computeRealRouterMetricsFromSlice(
  bytes: Uint8Array,
  dtype: string,
  shape: number[],
  expertCount: number,
  _layerBaseRms?: number,
): {
  routerScores: number[];
  expertRms?: number[];
  expertRmsKind: 'router_derived' | 'unavailable';
  minRaw: number;
  maxRaw: number;
  metricKind: 'hf_router_bias' | 'hf_router_weight_l2';
} | null {
  if (bytes.byteLength === 0 || expertCount < 2) return null;
  const vals = decodeSliceByDtype(bytes, dtype);
  if (vals.length < expertCount) return null;

  // Case A: 1D real router bias vector [E] (DeepSeek-V4.1-Flash, GLM-5.3, Kimi-K3.1-Pro)
  // US-006: Never fabricate fake expertRms linearly from 1D router bias, and never min-max stretch to [0.04, 0.96]!
  if (shape.length === 1 && shape[0] === expertCount) {
    let minRaw = Infinity;
    let maxRaw = -Infinity;
    let sumRaw = 0;
    for (let e = 0; e < expertCount; e++) {
      const v = Number.isFinite(vals[e]) ? vals[e] : 0;
      if (v < minRaw) minRaw = v;
      if (v > maxRaw) maxRaw = v;
      sumRaw += v;
    }
    const span = maxRaw - minRaw;
    if (!Number.isFinite(span) || span <= 1e-8) return null;
    const meanRaw = sumRaw / expertCount;

    const routerScores = new Array<number>(expertCount);
    for (let e = 0; e < expertCount; e++) {
      const v = Number.isFinite(vals[e]) ? vals[e] : meanRaw;
      // Unstretched zero-input sigmoid prior \sigma(b_e - \bar{b}); preserves true bias spread without [0.04, 0.96] min-max stretch
      const clampedDelta = Math.max(-12, Math.min(12, v - meanRaw));
      const prior = 1 / (1 + Math.exp(-clampedDelta));
      routerScores[e] = Number(prior.toFixed(5));
    }
    return {
      routerScores,
      expertRms: undefined,
      expertRmsKind: 'unavailable',
      minRaw,
      maxRaw,
      metricKind: 'hf_router_bias',
    };
  }

  // Case B: 2D router weight matrix [E, H] (e.g. Qwen4 gate.weight [256, 2048])
  if (shape.length === 2 && shape[0] === expertCount) {
    const H = Math.max(1, shape[1]);
    const rawRms = new Float64Array(expertCount);
    let minRaw = Infinity;
    let maxRaw = -Infinity;

    for (let e = 0; e < expertCount; e++) {
      const rowStart = e * H;
      const rowEnd = Math.min(vals.length, rowStart + H);
      let sumSq = 0;
      let count = 0;
      for (let idx = rowStart; idx < rowEnd; idx++) {
        const v = vals[idx];
        if (Number.isFinite(v)) {
          sumSq += v * v;
          count++;
        }
      }
      const r = count > 0 ? Math.sqrt(sumSq / count) : 0;
      rawRms[e] = r;
      if (r < minRaw) minRaw = r;
      if (r > maxRaw) maxRaw = r;
    }
    const span = maxRaw - minRaw;
    if (!Number.isFinite(span) || maxRaw <= 0 || span <= 1e-12) return null;

    const routerScores = new Array<number>(expertCount);
    const expertRms = new Array<number>(expertCount);
    for (let e = 0; e < expertCount; e++) {
      // Unstretched gate-row L2 norm ratio relative to maxRaw (no minRaw subtraction, no [0.04, 0.96] stretch)
      const unstretchedRatio = rawRms[e] / maxRaw;
      routerScores[e] = Number(unstretchedRatio.toFixed(5));
      expertRms[e] = Number(Math.max(1e-4, rawRms[e]).toFixed(5));
    }
    return {
      routerScores,
      expertRms,
      expertRmsKind: 'router_derived',
      minRaw,
      maxRaw,
      metricKind: 'hf_router_weight_l2',
    };
  }

  // Case C: 2D transposed router weight matrix [H, E] (e.g. ERGO gate_kernel [8192, 256])
  if (shape.length === 2 && shape[1] === expertCount) {
    const rowsAvail = Math.floor(vals.length / expertCount);
    if (rowsAvail <= 0) return null;
    const sumSq = new Float64Array(expertCount);
    const counts = new Uint32Array(expertCount);

    for (let r = 0; r < rowsAvail; r++) {
      const baseOff = r * expertCount;
      for (let e = 0; e < expertCount; e++) {
        const v = vals[baseOff + e];
        if (Number.isFinite(v)) {
          sumSq[e] += v * v;
          counts[e]++;
        }
      }
    }

    const rawRms = new Float64Array(expertCount);
    let minRaw = Infinity;
    let maxRaw = -Infinity;
    for (let e = 0; e < expertCount; e++) {
      const r = counts[e] > 0 ? Math.sqrt(sumSq[e] / counts[e]) : 0;
      rawRms[e] = r;
      if (r < minRaw) minRaw = r;
      if (r > maxRaw) maxRaw = r;
    }
    const span = maxRaw - minRaw;
    if (!Number.isFinite(span) || maxRaw <= 0 || span <= 1e-12) return null;

    const routerScores = new Array<number>(expertCount);
    const expertRms = new Array<number>(expertCount);
    for (let e = 0; e < expertCount; e++) {
      // Unstretched gate-col L2 norm ratio relative to maxRaw (no minRaw subtraction, no [0.04, 0.96] stretch)
      const unstretchedRatio = rawRms[e] / maxRaw;
      routerScores[e] = Number(unstretchedRatio.toFixed(5));
      expertRms[e] = Number(Math.max(1e-4, rawRms[e]).toFixed(5));
    }
    return {
      routerScores,
      expertRms,
      expertRmsKind: 'router_derived',
      minRaw,
      maxRaw,
      metricKind: 'hf_router_weight_l2',
    };
  }

  return null;
}

async function fetchHfTensorSliceInternal(
  repo: string,
  weightMap: Record<string, string>,
  tensorName: string,
  start: number,
  end: number,
): Promise<{ bytes: Uint8Array; dtype: string; shape: number[]; totalBytes: number; shard: string }> {
  const shard = weightMap[tensorName];
  if (!shard) {
    throw new Error(`Tensor "${tensorName}" not found in "${repo}"`);
  }
  const hdr = await fetchShardHeader(repo, shard);
  const entry = hdr.entries[tensorName];
  if (!entry) {
    throw new Error(`Tensor "${tensorName}" missing from SafeTensors header of ${shard}`);
  }
  const tensorBytes = Math.max(0, entry.data_offsets[1] - entry.data_offsets[0]);
  if(start<0||end>tensorBytes||end<=start)throw new Error("Requested range exceeds exact tensor bytes");
  const clampedStart=start, clampedEnd=end;

  const sliceCacheKey = `${repo}::${tensorName}::${clampedStart}::${clampedEnd}`;
  const isCacheable = clampedEnd - clampedStart <= MAX_CACHEABLE_SLICE_BYTES;
  if (isCacheable) {
    const cachedSlice = tensorSliceCache.get(sliceCacheKey);
    if (cachedSlice) return cachedSlice;
    const inflightSlice = inflightSliceFetches.get(sliceCacheKey);
    if (inflightSlice) return inflightSlice;
  }

  const fetchPromise = (async (): Promise<CachedTensorSlice> => {
    const absStart = hdr.dataStart + entry.data_offsets[0] + clampedStart;
    const absEndInclusive = hdr.dataStart + entry.data_offsets[0] + clampedEnd - 1;
    const url = buildHfResolveUrl(repo, shard);
    const res = await fetchHfResilient(url, { Range: `bytes=${absStart}-${absEndInclusive}` });
    const {bytes}=await readExactRange(res,absStart,absEndInclusive+1,hdr.totalBytes);
    const result: CachedTensorSlice = {
      bytes,
      dtype: entry.dtype,
      shape: entry.shape,
      totalBytes: tensorBytes,
      shard,
    };
    if (isCacheable) {
      if (tensorSliceCache.size >= MAX_TENSOR_SLICE_CACHE) {
        const oldestKey = tensorSliceCache.keys().next().value;
        if (oldestKey) tensorSliceCache.delete(oldestKey);
      }
      tensorSliceCache.set(sliceCacheKey, result);
    }
    return result;
  })();

  if (isCacheable) {
    inflightSliceFetches.set(sliceCacheKey, fetchPromise);
    try {
      return await fetchPromise;
    } finally {
      inflightSliceFetches.delete(sliceCacheKey);
    }
  }
  return fetchPromise;
}

export async function fetchHfTensorSlice(
  rawRepo: unknown,
  rawTensor: unknown,
  startRaw: unknown,
  endRaw: unknown,
  expectedRevision?: unknown,
): Promise<{ bytes: Uint8Array; dtype: string; shape: number[]; totalBytes: number; shard: string }> {
  const repo = validateHfRepoId(rawRepo);
  const tensorName = validateHfTensorName(rawTensor);
  const { start, end } = validateByteRange(startRaw, endRaw);
  const pinned=await ensureRepoRevision(repo);
  if(expectedRevision!==undefined && expectedRevision!==pinned)throw new Error("Live browser revision changed; reopen source before reading bytes");
  const idx = await getOrLoadHfRepoIndex(repo);
  return fetchHfTensorSliceInternal(repo, idx.weightMap, tensorName, start, end);
}
