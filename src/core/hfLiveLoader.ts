import { buildInferredArchitectureGraph } from './ggufCodec';
import type {
  HfManifestTensor,
  HfModelManifestResponse,
  HfModelStatusResponse,
  HfRepoLoadProgress,
} from './hfProxyCore';
import {
  ByteMapSegment,
  ByteSliceSource,
  computeElementCount,
  dtypeNameToGGMLType,
  GGMLType,
  inferTensorLayerAndRole,
  MetadataEntry,
  TensorRecord,
  UnifiedModel,
} from './types';

export interface HfLivePreset {
  demoId:
    | 'deepseek_v4_1_flash_nvfp4'
    | 'kimi_k3_1_pro_nvfp4'
    | 'glm_5_3_nvfp4'
    | 'qwen4_nvfp4'
    | 'ergo_1_nvfp4';
  repoId: string;
  label: string;
  summary: string;
  moeSummaryBadge: string;
  moeExpertCount: number;
  moeArchTag: string;
}

/**
 * Verified public Hugging Face open-weight NVFP4 SafeTensors repositories
 * streamed directly via HTTP Range requests (zero synthetic weights).
 */
export const HF_LIVE_PRESETS: HfLivePreset[] = [
  {
    demoId: 'deepseek_v4_1_flash_nvfp4',
    repoId: 'nvidia/DeepSeek-V4.1-Flash-NVFP4',
    label: 'DeepSeek-V4.1-Flash · NVFP4 [Live HF]',
    summary:
      'Live Hugging Face SafeTensors (nvidia/DeepSeek-V4.1-Flash-NVFP4): streamed directly from Hub config & SafeTensors headers',
    moeSummaryBadge: 'DeepSeek MoE · Live HF',
    moeExpertCount: 384,
    moeArchTag: 'DeepSeek MoE (Live HF config)',
  },
  {
    demoId: 'kimi_k3_1_pro_nvfp4',
    repoId: 'nvidia/Kimi-K3.1-Pro-NVFP4',
    label: 'Kimi-K3.1-Pro · NVFP4 [Live HF]',
    summary:
      'Live Hugging Face SafeTensors (nvidia/Kimi-K3.1-Pro-NVFP4): streamed directly from Hub config & SafeTensors headers',
    moeSummaryBadge: 'Kimi MoE · Live HF',
    moeExpertCount: 896,
    moeArchTag: 'Kimi KDA/DSA MoE (Live HF config)',
  },
  {
    demoId: 'glm_5_3_nvfp4',
    repoId: 'nvidia/GLM-5.3-NVFP4',
    label: 'GLM-5.3 · NVFP4 [Live HF]',
    summary:
      'Live Hugging Face SafeTensors (nvidia/GLM-5.3-NVFP4): streamed directly from Hub config & SafeTensors headers',
    moeSummaryBadge: 'GLM MoE · Live HF',
    moeExpertCount: 256,
    moeArchTag: 'GLM DSA MoE (Live HF config)',
  },
  {
    demoId: 'qwen4_nvfp4',
    repoId: 'RadixArk/Qwen4-35B-A3B-NVFP4',
    label: 'Qwen4-35B-A3B · NVFP4 [Live HF]',
    summary:
      'Live Hugging Face SafeTensors (RadixArk/Qwen4-35B-A3B-NVFP4): streamed directly from Hub config & SafeTensors headers',
    moeSummaryBadge: 'Qwen4 MoE · Live HF',
    moeExpertCount: 256,
    moeArchTag: 'Qwen4 Hybrid MoE (Live HF config)',
  },
  {
    demoId: 'ergo_1_nvfp4',
    repoId: 'Tesseract3D/ERGO-NVFP4',
    label: 'Amazon Ergo-1.0 · NVFP4 [Live HF]',
    summary:
      'Live Hugging Face SafeTensors (Tesseract3D/ERGO-NVFP4): streamed directly from Hub config & SafeTensors headers',
    moeSummaryBadge: 'Ergo MoE · Live HF',
    moeExpertCount: 256,
    moeArchTag: 'Ergo MoE (Live HF config)',
  },
];

function decodeBase64Bytes(b64: string): Uint8Array {
  if (typeof atob === 'function') {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  return new Uint8Array(Buffer.from(b64, 'base64'));
}

export interface HfSliceExpectation { dtype:string; shape:number[]; totalBytes:number; }
export type HfSliceFetcher = (
  repo: string,
  tensorName: string,
  start: number,
  end: number,
  revision?: string,
  expected?: HfSliceExpectation,
) => Promise<Uint8Array>;

export async function fetchLiveTensorRange(
  repo: string,
  tensorName: string,
  start: number,
  end: number,
  revision?: string,
  expected?: HfSliceExpectation,
): Promise<Uint8Array> {
  if(!revision || !/^[0-9a-f]{40}$/.test(revision))throw new Error("Missing pinned live source revision");
  const qs = new URLSearchParams({
    repo,
    revision,
    tensor: tensorName,
    start: String(Math.max(0, Math.floor(start))),
    end: String(Math.max(1, Math.floor(end))),
  });
  const res = await fetch(`/api/hf/tensor-slice?${qs.toString()}`);
  const ct = (res.headers.get('content-type') ?? '').toLowerCase();
  if (!res.ok || ct.includes('text/html')) {
    let errText = ct.includes('text/html')
      ? `Gateway returned HTML instead of binary slice (HTTP ${res.status})`
      : `HTTP ${res.status}`;
    if (!ct.includes('text/html')) {
      try {
        const j = (await res.json()) as { error?: string };
        if (j.error) errText = j.error;
      } catch {
        // ignore json parse error
      }
    }
    throw new Error(`Hugging Face live slice failed for ${tensorName}: ${errText}`);
  }
  if(!expected)throw new Error("Missing expected live tensor descriptor");
  const actualShape=res.headers.get("X-Tensor-Shape"); let shape:unknown;
  try{shape=JSON.parse(actualShape??"null")}catch{throw new Error("Invalid live tensor shape header");}
  if(res.headers.get("X-Tensor-Dtype")!==expected.dtype||Number(res.headers.get("X-Tensor-Bytes"))!==expected.totalBytes||!Array.isArray(shape)||shape.length!==expected.shape.length||shape.some((n,i)=>n!==expected.shape[i]))throw new Error("Live exact shard descriptor differs from catalog estimate; reopen/materialize source");
  const bytes=new Uint8Array(await res.arrayBuffer());
  if(bytes.byteLength!==end-start)throw new Error("Live source range length mismatch");
  return bytes;
}

/**
 * Builds a ByteSliceSource backed by real Hugging Face HTTP Range requests.
 * For split-expert grouped 3D views, seamlessly maps any [start, end) byte offset
 * to the exact underlying real per-expert SafeTensors tensor(s) on Hugging Face.
 */
function createHfTensorByteSource(
  repo: string,
  t: HfManifestTensor,
  revision: string | undefined,
  verifiedPacked: boolean,
  sliceFetcher: HfSliceFetcher = fetchLiveTensorRange,
): ByteSliceSource {
  const descriptor:HfSliceExpectation={dtype:t.dtype,shape:t.splitExpertGroup?t.shape.slice(1):t.shape,totalBytes:t.splitExpertGroup?t.splitExpertGroup.perExpertByteLength:t.byteLength};
  const scaleDescriptor:HfSliceExpectation={dtype:"F8_E4M3",shape:descriptor.shape.map((n,i)=>i===descriptor.shape.length-1?n/8:n),totalBytes:descriptor.totalBytes/8};
  const sliceCache = new Map<string, Uint8Array>();
  const MAX_CACHE_ENTRIES = 16;

  const remember = (k: string, val: Uint8Array) => {
    if (sliceCache.size >= MAX_CACHE_ENTRIES) {
      const oldest = sliceCache.keys().next().value;
      if (oldest) sliceCache.delete(oldest);
    }
    sliceCache.set(k, val);
  };

  return {
    name: `${repo}@${revision??"synthetic-unpinned"}/${t.shard}`,
    size: t.byteLength,
    async readSlice(start: number, end: number): Promise<Uint8Array> {
      const clampedStart = Math.max(0, Math.min(t.byteLength, Math.floor(start)));
      const clampedEnd = Math.max(clampedStart, Math.min(t.byteLength, Math.floor(end)));
      const totalLen = clampedEnd - clampedStart;
      if (totalLen <= 0) return new Uint8Array(0);

      const cacheKey = `${clampedStart}:${clampedEnd}`;
      const hit = sliceCache.get(cacheKey);
      if (hit) return hit.slice();

      if (!t.splitExpertGroup) {
        const bytes = await sliceFetcher(repo, t.name, clampedStart, clampedEnd, revision, descriptor);
        remember(cacheKey, bytes);
        return bytes.slice();
      }

      // Split-expert real SafeTensors routing: map [clampedStart, clampedEnd) across real expert shards
      const { perExpertByteLength, expertCount, templatePrefix, templateProjName } = t.splitExpertGroup;
      if (perExpertByteLength <= 0) return new Uint8Array(0);

      const firstExp = Math.floor(clampedStart / perExpertByteLength);
      const lastExp = Math.min(expertCount - 1, Math.floor((clampedEnd - 1) / perExpertByteLength));

      if (firstExp === lastExp) {
        const localStart = clampedStart - firstExp * perExpertByteLength;
        const localEnd = clampedEnd - firstExp * perExpertByteLength;
        const realTensorName = `${templatePrefix}${firstExp}.${templateProjName}.weight`;
        const bytes = await sliceFetcher(repo, realTensorName, localStart, localEnd, revision, descriptor);
        remember(cacheKey, bytes);
        return bytes.slice();
      }

      // UB-008: Stream ALL experts spanning [firstExp, lastExp] (never silently zero-fill trailing experts!)
      const out = new Uint8Array(totalLen);
      let cursor = 0;
      const BATCH_SIZE = 6;
      const expertIndices: number[] = [];
      for (let e = firstExp; e <= lastExp; e++) expertIndices.push(e);

      for (let i = 0; i < expertIndices.length; i += BATCH_SIZE) {
        const batch = expertIndices.slice(i, i + BATCH_SIZE);
        const parts = await Promise.all(
          batch.map(async (e) => {
            const expGlobalStart = e * perExpertByteLength;
            const localStart = Math.max(0, clampedStart - expGlobalStart);
            const localEnd = Math.min(perExpertByteLength, clampedEnd - expGlobalStart);
            if (localEnd <= localStart) return new Uint8Array(0);
            const realTensorName = `${templatePrefix}${e}.${templateProjName}.weight`;
            const expectedLen = localEnd - localStart;
            const part = await sliceFetcher(repo, realTensorName, localStart, localEnd, revision, descriptor);
            if (part.byteLength < expectedLen) {
              throw new Error(
                `Short read on split expert "${realTensorName}" [${localStart}, ${localEnd}): received ${part.byteLength} B, expected ${expectedLen} B`,
              );
            }
            return part.subarray(0, expectedLen);
          }),
        );
        for (const part of parts) {
          out.set(part, cursor);
          cursor += part.byteLength;
        }
      }
      remember(cacheKey, out);
      return out.slice();
    },
    async readScaleSlice(weightStart: number, weightEnd: number): Promise<Uint8Array | null> {
      if (t.dtype.toUpperCase() !== 'U8' || !verifiedPacked) return null;
      const clampedStart = Math.max(0, Math.min(t.byteLength, Math.floor(weightStart)));
      const clampedEnd = Math.max(clampedStart, Math.min(t.byteLength, Math.floor(weightEnd)));
      if (clampedEnd <= clampedStart) return null;

      const scaleCacheKey = `scale:${clampedStart}:${clampedEnd}`;
      const hit = sliceCache.get(scaleCacheKey);
      if (hit) return hit.slice();

      try {
        if (!t.splitExpertGroup) {
          // Packed 3D NVFP4 tensor (e.g. ERGO layers.N.feed_forward.up_proj.weight -> *.weight_scale)
          const scaleTensorName = `${t.name}_scale`;
          const scaleStart = Math.floor(clampedStart / 8);
          const scaleEnd = Math.max(scaleStart + 1, Math.ceil(clampedEnd / 8));
          const scaleBytes = await sliceFetcher(repo, scaleTensorName, scaleStart, scaleEnd, revision, scaleDescriptor);
          if (scaleBytes.byteLength > 0) {
            remember(scaleCacheKey, scaleBytes);
            return scaleBytes.slice();
          }
          return null;
        }

        const { perExpertByteLength, expertCount, templatePrefix, templateProjName } = t.splitExpertGroup;
        if (perExpertByteLength <= 0) return null;
        const firstExp = Math.max(0, Math.min(expertCount - 1, Math.floor(clampedStart / perExpertByteLength)));
        const localStart = Math.max(0, clampedStart - firstExp * perExpertByteLength);
        const localEnd = Math.min(perExpertByteLength, clampedEnd - firstExp * perExpertByteLength);
        if (localEnd <= localStart) return null;
        const scaleStart = Math.floor(localStart / 8);
        const scaleEnd = Math.max(scaleStart + 1, Math.ceil(localEnd / 8));
        const scaleTensorName = `${templatePrefix}${firstExp}.${templateProjName}.weight_scale`;
        const scaleBytes = await sliceFetcher(repo, scaleTensorName, scaleStart, scaleEnd, revision, scaleDescriptor);
        if (scaleBytes.byteLength > 0) {
          remember(scaleCacheKey, scaleBytes);
          return scaleBytes.slice();
        }
      } catch {
        // Optional sidecar scale: gracefully return null when unavailable in offline mock fixtures
      }
      return null;
    },
  };
}

/**
 * Converts a live Hugging Face manifest JSON response into a full WeightLab UnifiedModel
 * with zero-RAM on-demand HTTP Range byte streaming.
 */
export function buildUnifiedModelFromHfManifest(
  manifest: HfModelManifestResponse,
  sliceFetcher: HfSliceFetcher = fetchLiveTensorRange,
): UnifiedModel {
  const arch = manifest.modelType || 'transformer';

  const metadata: MetadataEntry[] = [
    { key: 'general.source', valueType: 'STRING', value: 'Live Hugging Face Hub (HTTP Range Streaming)' },
    { key: 'general.source_repo', valueType: 'STRING', value: manifest.repo },
    { key: 'general.source_revision', valueType: 'STRING', value: manifest.revision??"unverified mock/source" },
    { key: 'general.architecture', valueType: 'STRING', value: arch },
    { key: 'general.name', valueType: 'STRING', value: manifest.repo },
    { key: 'general.shard_count', valueType: 'UINT32', value: manifest.shardCount },
    { key: 'general.raw_tensor_count', valueType: 'UINT32', value: manifest.totalRawTensorCount },
    { key: 'general.layout', valueType: 'STRING', value: manifest.layoutKind },
  ];

  if (manifest.architectures.length > 0) {
    metadata.push({
      key: 'general.hf_architectures',
      valueType: 'STRING',
      value: manifest.architectures.join(', '),
    });
  }
  if (manifest.numLayers > 0) {
    metadata.push({ key: `${arch}.block_count`, valueType: 'UINT32', value: manifest.numLayers });
  }
  if (manifest.hiddenSize > 0) {
    metadata.push({ key: `${arch}.embedding_length`, valueType: 'UINT32', value: manifest.hiddenSize });
  }
  if (manifest.numExperts > 0) {
    metadata.push({ key: `${arch}.expert_count`, valueType: 'UINT32', value: manifest.numExperts });
  }
  if (manifest.numExpertsPerTok > 0) {
    metadata.push({ key: `${arch}.expert_used_count`, valueType: 'UINT32', value: manifest.numExpertsPerTok });
  }
  if (manifest.numSharedExperts && manifest.numSharedExperts > 0) {
    metadata.push({ key: `${arch}.shared_expert_count`, valueType: 'UINT32', value: manifest.numSharedExperts });
  }
  if (manifest.routedExpertHiddenSize && manifest.routedExpertHiddenSize > 0) {
    metadata.push({
      key: `${arch}.routed_expert_hidden_size`,
      valueType: 'UINT32',
      value: manifest.routedExpertHiddenSize,
    });
  }
  if (manifest.routerActivation) {
    metadata.push({ key: `${arch}.router_activation`, valueType: 'STRING', value: manifest.routerActivation });
  }
  if (manifest.topkMethod) {
    metadata.push({ key: `${arch}.topk_method`, valueType: 'STRING', value: manifest.topkMethod });
  }
  if (manifest.hiddenAct) {
    metadata.push({ key: `${arch}.hidden_act`, valueType: 'STRING', value: manifest.hiddenAct });
  }
  if (manifest.vocabSize > 0) {
    metadata.push({ key: `${arch}.vocab_size`, valueType: 'UINT32', value: manifest.vocabSize });
  }
  if (manifest.contextLength > 0) {
    metadata.push({ key: `${arch}.context_length`, valueType: 'UINT32', value: manifest.contextLength });
  }

  // Expose top-level primitive config.json entries cleanly in the Metadata Ledger
  for (const [k, v] of Object.entries(manifest.config)) {
    if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') {
      metadata.push({
        key: `hf.config.${k}`,
        valueType: typeof v === 'number' ? 'FLOAT32' : typeof v === 'boolean' ? 'BOOL' : 'STRING',
        value: v,
      });
    }
  }

  let totalParams = 0;
  let runningVirtualOffset = 0;
  const tensors: TensorRecord[] = [];
  const byteMapSegments: ByteMapSegment[] = [];

  const manifestByName=new Map(manifest.tensors.map(t=>[t.name,t]));
  const quant=manifest.config.quantization_config;
  const q=(quant&&typeof quant==="object")?quant as Record<string,unknown>:{};
  const declaredNvfp4=String(q.quant_method??"").toLowerCase()==="modelopt" && String(q.quant_algo??"").toUpperCase()==="NVFP4";
  function provenPacked(t:HfManifestTensor):boolean {
    if(!declaredNvfp4 || t.dtype.toUpperCase()!=="U8" || !/\.weight$/i.test(t.name) || t.descriptorEvidence==="template-estimate")return false;
    if(t.splitExpertGroup)return t.nvfp4ScaleLayoutVerified===true||t.nvfp4ScaleLayoutSampled===true; // sampled expected geometry is revalidated on every actual read
    const scale=manifestByName.get(t.name+"_scale");
    const expected=t.shape.map((n,i)=>i===t.shape.length-1?n/8:n);
    return !!scale && scale.descriptorEvidence!=="template-estimate" && scale.dtype.toUpperCase()==="F8_E4M3" && expected.every(Number.isInteger) && scale.shape.length===expected.length && scale.shape.every((n,i)=>n===expected[i]) && scale.byteLength*8===t.byteLength;
  }
  for (const t of manifest.tensors) {
    const info = inferTensorLayerAndRole(t.name);
    const elemCount = computeElementCount(t.shape);
    // NVIDIA ModelOpt NVFP4 stores 2 E2M1 4-bit weights per U8 byte
    const isPackedFp4Weight = provenPacked(t);
    const effectiveParams = isPackedFp4Weight ? elemCount * 2 : elemCount;
    totalParams += effectiveParams;

    const previewBytes = t.previewBase64 ? decodeBase64Bytes(t.previewBase64) : undefined;
    const source = createHfTensorByteSource(manifest.repo, t, manifest.revision, isPackedFp4Weight, sliceFetcher);

    // Tag the GGML-compatible type id so downstream .moex extraction never
    // inherits getDtypeSpecForName('U8').id === -1 (validator requires >= 0).
    // Packed ModelOpt NVFP4 `.weight` tensors are logically NVFP4 (id 40);
    // dtype/block geometry stay scalar U8 (packed bytes, sidecar scales).
    tensors.push({
      name: t.name,
      dtype: t.dtype,
      ggmlTypeId: isPackedFp4Weight ? GGMLType.NVFP4 : dtypeNameToGGMLType(t.dtype),
      physicalShape: [...t.shape],
      logicalShape: [...t.shape],
      elementCount: elemCount,
      byteOffset: 0, // relative to this tensor's dedicated live HF ByteSliceSource
      relativeOffset: runningVirtualOffset,
      byteLength: t.byteLength,
      layerIndex: info.layerIndex,
      role: info.role,
      group: info.group,
      isRawOnly: t.dtype.toUpperCase()==="U8" && !isPackedFp4Weight,
      source,
      sourceShardName: t.shard,
      isDiskBacked: true,
      previewBytes,
      previewRms: typeof t.previewRms === 'number' && Number.isFinite(t.previewRms) ? t.previewRms : undefined,
    });

    byteMapSegments.push({
      id: `hf-tensor-${t.name}`,
      label: t.name,
      kind: 'tensor',
      byteOffset: runningVirtualOffset,
      byteLength: Math.max(1, t.byteLength),
      tensorName: t.name,
      dtype: t.dtype,
    });
    runningVirtualOffset += Math.max(1, t.byteLength);
  }

  return {
    id: `hf-${manifest.repo.replace(/[^A-Za-z0-9_-]/g, '_')}-${Date.now()}`,
    fileName: `${manifest.repo} @${manifest.revision?.slice(0,10)??"mock"} (Live HF · ${manifest.shardCount} shards)`,
    format: 'safetensors',
    formatVersion: 'SafeTensors · Live HF',
    byteSize: manifest.totalSizeBytes || runningVirtualOffset,
    arch,
    alignment: 8,
    endianness: 'le',
    isReadOnly: false,
    warnings: [
      `Streaming bounded SafeTensors ranges from ${manifest.repo} at ${manifest.revision??"mock/unverified"}; no entire checkpoint SHA verified. Grouped/template dimensions provisional; U8 without explicit profile and matching scale layout stays raw.`,
    ],
    layoutFlags: ['live-hf-stream', `shards:${manifest.shardCount}`, manifest.layoutKind, 'template layouts are provisional until exact range read'],
    metadata,
    tensors,
    byteMapSegments,
    graph: buildInferredArchitectureGraph(tensors),
    totalParams,
    isDiskBacked: true,
    realMoEMetrics: manifest.moeMetrics
      ? {
          sourceLabel: manifest.moeMetrics.sourceLabel,
          layers: manifest.moeMetrics.layers,
        }
      : undefined,
  };
}

export interface HfLiveLoadOptions {
  signal?: AbortSignal;
  onProgress?: (message: string, percent?: number | null) => void;
  forceRetry?: boolean;
}

/**
 * Safely parses JSON from an HTTP response without crashing on HTML gateway/SPA error pages
 * ("Unexpected token '<', \"<!doctype \"... is not valid JSON").
 */
export async function parseApiJsonOrThrow<T>(res: Response, contextLabel: string): Promise<T> {
  const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
  const rawText = await res.text();
  const trimmed = rawText.trimStart();

  if (trimmed.startsWith('<') || contentType.includes('text/html')) {
    const statusHint = res.ok
      ? 'The WeightLab live Hugging Face API server is unavailable (received SPA HTML page instead of JSON).'
      : `Gateway returned HTTP ${res.status} HTML page while streaming ${contextLabel}.`;
    throw new Error(`${statusHint} Click Retry to resume once the server finishes warming.`);
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    throw new Error(`Unexpected non-JSON response (HTTP ${res.status}) while loading ${contextLabel}.`);
  }

  if (!res.ok) {
    const errObj = parsed as { error?: string };
    throw new Error(errObj.error || `HTTP ${res.status} while loading ${contextLabel}`);
  }
  return parsed as T;
}

function formatProgressMessage(repo: string, progress: HfRepoLoadProgress): string {
  const mbDone = progress.downloadedBytes / (1024 * 1024);
  const mbTotal = progress.totalBytes / (1024 * 1024);
  if (mbTotal >= 1) {
    const pct = progress.percent != null ? ` (${progress.percent}%)` : '';
    return `Streaming ${repo} — ${progress.stage}: ${mbDone.toFixed(1)} / ${mbTotal.toFixed(1)} MB${pct}`;
  }
  if (mbDone >= 1) {
    return `Streaming ${repo} — ${progress.stage}: ${mbDone.toFixed(1)} MB downloaded`;
  }
  const pct = progress.percent != null ? ` (${progress.percent}%)` : '';
  return `Streaming ${repo} — ${progress.stage}${pct}`;
}

function sleepAbortable(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) {
    return Promise.reject(new DOMException('Model load cancelled', 'AbortError'));
  }
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException('Model load cancelled', 'AbortError'));
    };
    const timer = window.setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * Loads a real public Hugging Face SafeTensors model via non-blocking `/api/hf/model-status`
 * polling (immune to reverse-proxy 30s gateway timeouts on 100+ MB shard indexes like Kimi-K3.1-Pro)
 * with zero-RAM on-demand HTTP Range byte streaming.
 */
export async function loadHuggingFaceLiveModel(
  repoId: string,
  options?: HfLiveLoadOptions,
): Promise<UnifiedModel> {
  const cleanedRepo = repoId.trim();
  const signal = options?.signal;
  const maxWaitMs = 150_000;
  const startedAt = Date.now();
  let attempt = 0;

  while (Date.now() - startedAt < maxWaitMs) {
    if (signal?.aborted) {
      throw new DOMException('Model load cancelled', 'AbortError');
    }
    const retryParam = attempt === 0 && options?.forceRetry ? '&retry=1' : '';
    const url = `/api/hf/model-status?repo=${encodeURIComponent(cleanedRepo)}${retryParam}`;
    attempt++;

    const res = await fetch(url, { signal, cache: 'no-store' });
    const payload = await parseApiJsonOrThrow<HfModelStatusResponse>(res, cleanedRepo);

    if (payload.status === 'ready') {
      options?.onProgress?.(`Connected to ${cleanedRepo} — building workspace…`, 100);
      return buildUnifiedModelFromHfManifest(payload.manifest);
    }
    if (payload.status === 'error') {
      throw new Error(`Failed to load Hugging Face repo "${cleanedRepo}": ${payload.error}`);
    }

    options?.onProgress?.(
      formatProgressMessage(cleanedRepo, payload.progress),
      payload.progress.percent,
    );
    await sleepAbortable(650, signal);
  }

  throw new Error(
    `Timed out waiting for Hugging Face index of "${cleanedRepo}" after 150s. Click Retry to resume.`,
  );
}
