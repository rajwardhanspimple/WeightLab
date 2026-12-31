import { decodeTensorBytesToFloat32, getDtypeSpecForName } from '../../core/formats/quantCodecs';
import {
  getExpertSliceByteRange,
  readExpertProjectionBytes,
  resolveMoEProjectionTensor,
  type MoEArchitectureInfo,
  type MoELayerRecord,
  type MoEProjectionKey,
} from '../moe/moeEngine';
import { decodePackedFp4 } from '../../core/storage/tensorIO';
import type { CompositeByteSegment, EvidenceLabel } from '../../core/types';

/**
 * AIMER expert scorer (Phase 2, WP 2.1): weight-only, calibration-free.
 *
 * AIMER(w) = sum|w| / sqrt(N * sum(w^2)) = mean|w| / RMS(w), computed over the
 * pooled gate+up+down weights of one expert. Score in (0, 1]: 1 iff all |w| are
 * equal (uniform magnitude), -> 1/sqrt(N) for one-hot concentration.
 *
 * Pruning direction (verified 2026-12-09):
 * - llm-compressor docs (https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/aimer_expert_pruning):
 *   "As in the paper, the experts with the highest scores in each layer are pruned."
 * - Paper (arXiv:2603.18492, Eq. 4 / Alg. 1): "we prune experts with larger AIMER scores".
 * Hence rankedPruneOrder is descending AIMER (prune candidates first); the most
 * concentrated / distinctive experts (lowest AIMER) are retained last.
 *
 * Streaming/memory: slices are read one projection at a time via
 * readExpertProjectionBytes (honoring sparse/layer/raw overlays), decoded in
 * block-aligned chunks of ~1M elements, and accumulated into Float64 sums.
 * At most one projection's bytes plus one decoded chunk of floats are held;
 * no full-expert float array is materialized. Full scans are `exact`;
 * scans capped by maxElementsPerExpert are `approximate` with coverage %.
 * Unavailable slices yield aimer=null (never a fabricated 0) and are
 * excluded from the ranking.
 */

export interface ExpertAimerScore {
  layerIndex: number;
  expertIndex: number;
  aimer: number | null;
  sumAbs: number;
  sumSq: number;
  elementsScanned: number;
  elementsTotal: number;
  coveragePct: number;
  evidence: EvidenceLabel;
  note?: string;
}

export interface AimerLayerReport {
  layerIndex: number;
  scores: ExpertAimerScore[];
  /** Expert indices, highest AIMER first (prune candidates first). Nulls excluded. */
  rankedPruneOrder: number[];
  evidence: EvidenceLabel;
}

export interface ComputeExpertAimerOptions {
  expertSliceOverlays?: Map<string, Uint8Array>;
  layerBinaryOverrides?: Map<string, CompositeByteSegment[]>;
  rawOverlays?: Map<string, Uint8Array>;
  /** Cap total elements scanned per expert (split proportionally across gate/up/down). */
  maxElementsPerExpert?: number;
  /** Router weights are never part of AIMER (paper scores FFN projections only). */
  includeRouter?: false;
}

const PROJECTIONS = ['gate', 'up', 'down'] as const;
type ExpertProjectionKey = (typeof PROJECTIONS)[number];

const CHUNK_ELEMENTS = 1_048_576;

/** Pure AIMER from pooled statistics. Null when n==0, sumSq==0, or inputs non-finite. */
export function aimerScoreFromStats(sumAbs: number, sumSq: number, n: number): number | null {
  if (!Number.isFinite(sumAbs) || !Number.isFinite(sumSq) || !Number.isFinite(n)) return null;
  if (n <= 0 || sumSq <= 0 || sumAbs < 0) return null;
  const value = sumAbs / Math.sqrt(n * sumSq);
  // Cauchy-Schwarz bound: mathematically <= 1; clamp float dust only.
  return Math.min(1, Math.max(0, value));
}

/** Descending-AIMER expert indices (prune candidates first); nulls excluded, ties by lower index. */
export function rankExpertsByAimer(scores: ExpertAimerScore[]): number[] {
  return scores
    .filter((s) => s.aimer !== null && Number.isFinite(s.aimer))
    .sort((a, b) => (b.aimer as number) - (a.aimer as number) || a.expertIndex - b.expertIndex)
    .map((s) => s.expertIndex);
}

interface Accumulator {
  sumAbs: number;
  sumSq: number;
  scanned: number;
  sawNonFinite: boolean;
}

function accumulate(floats: Float32Array, limit: number, acc: Accumulator): void {
  const count = Math.min(floats.length, Math.max(0, limit));
  for (let i = 0; i < count; i++) {
    const v = floats[i];
    acc.scanned++;
    if (!Number.isFinite(v)) {
      acc.sawNonFinite = true;
      continue;
    }
    const a = Math.abs(v);
    acc.sumAbs += a;
    acc.sumSq += a * a;
  }
}

function bytesForElements(elements: number, dtype: string): number {
  if (elements <= 0) return 0;
  if (dtype.toUpperCase() === 'U8') return Math.ceil(elements / 16) * 8;
  const spec = getDtypeSpecForName(dtype);
  const blockElements = Math.max(1, spec.blockElements);
  const bytesPerBlock = Math.max(1, spec.bytesPerBlock);
  return Math.ceil(elements / blockElements) * bytesPerBlock;
}

function shapeProduct(shape: [number, number]): number {
  const [a, b] = shape;
  return Number.isFinite(a) && Number.isFinite(b) && a > 0 && b > 0 ? a * b : 0;
}

function expectedElementsFor(
  layer: MoELayerRecord,
  projection: ExpertProjectionKey,
  expertIndex: number,
): number {
  const resolved = resolveMoEProjectionTensor(layer, projection, expertIndex);
  if (resolved) {
    const range = getExpertSliceByteRange(
      resolved.tensor,
      expertIndex,
      resolved.isPacked ? layer.expertCount : 1,
    );
    if (range.elementCount > 0) return range.elementCount;
  }
  switch (projection) {
    case 'gate':
      return shapeProduct(layer.expertGateShape);
    case 'up':
      return shapeProduct(layer.expertUpShape);
    case 'down':
      return shapeProduct(layer.expertDownShape);
  }
}

async function scoreExpert(
  layer: MoELayerRecord,
  expertIndex: number,
  options?: ComputeExpertAimerOptions,
): Promise<ExpertAimerScore> {
  const expected: number[] = PROJECTIONS.map((p) => expectedElementsFor(layer, p, expertIndex));
  const totalExpected = expected.reduce((a, b) => a + b, 0);

  const hasCap = options?.maxElementsPerExpert !== undefined;
  const capTotal = hasCap ? Math.max(0, Math.floor(options.maxElementsPerExpert as number)) : 0;
  const capped = hasCap && capTotal < totalExpected;

  // Proportional per-projection allocation of the cap (last projection takes the remainder).
  const alloc: number[] = PROJECTIONS.map((_, idx) => {
    if (!capped) return Number.POSITIVE_INFINITY;
    if (idx < PROJECTIONS.length - 1) {
      return totalExpected > 0 ? Math.floor((capTotal * expected[idx]) / totalExpected) : 0;
    }
    const prev = PROJECTIONS.slice(0, idx).reduce((a, _p, i) => a + Math.floor((capTotal * expected[i]) / totalExpected), 0);
    return Math.max(0, Math.min(expected[idx], capTotal - prev));
  });

  const acc: Accumulator = { sumAbs: 0, sumSq: 0, scanned: 0, sawNonFinite: false };
  const readExpected = [0, 0, 0];
  const notes: string[] = [];
  let unavailableProj: ExpertProjectionKey | null = null;
  let shortRead = false;

  for (let idx = 0; idx < PROJECTIONS.length; idx++) {
    const proj: MoEProjectionKey = PROJECTIONS[idx];
    const resolved = resolveMoEProjectionTensor(layer, proj, expertIndex);
    const dtype = (resolved?.tensor.dtype ?? layer.dtype).toUpperCase();
    const allocElems = alloc[idx];
    const maxReadBytes = capped ? bytesForElements(allocElems, dtype) : undefined;

    const read = await readExpertProjectionBytes(
      layer,
      proj,
      expertIndex,
      options?.expertSliceOverlays,
      options?.layerBinaryOverrides,
      options?.rawOverlays,
      maxReadBytes,
    );
    if (!read) {
      unavailableProj = PROJECTIONS[idx];
      break;
    }
    readExpected[idx] = read.elementCount;
    const targetElems = Math.min(read.elementCount, allocElems);
    const scannedBefore = acc.scanned;

    if (dtype === 'U8') {
      // Packed FP4 (ModelOpt): 2 nibbles/byte, one F8_E4M3 scale per 16 weights.
      // Never decode U8 as scalar 0-255.
      let byteCount = read.rawBytes.byteLength;
      if (targetElems < read.elementCount) {
        byteCount = Math.min(byteCount, Math.ceil(targetElems / 2));
        if (byteCount < read.rawBytes.byteLength && byteCount >= 8) {
          byteCount = Math.floor(byteCount / 8) * 8;
        }
      }
      const packedView = byteCount === read.rawBytes.byteLength ? read.rawBytes : read.rawBytes.subarray(0, byteCount);
      let scaleView = read.scaleBytes;
      if (scaleView && byteCount < read.rawBytes.byteLength) {
        scaleView = scaleView.subarray(0, Math.ceil(byteCount / 8));
      }
      const floats = decodePackedFp4(packedView, scaleView, 1.0, 16);
      accumulate(floats, targetElems, acc);
    } else {
      const spec = getDtypeSpecForName(dtype);
      const blockElements = Math.max(1, spec.blockElements);
      const bytesPerBlock = Math.max(1, spec.bytesPerBlock);
      const chunkElemsAligned = Math.max(blockElements, Math.floor(CHUNK_ELEMENTS / blockElements) * blockElements);
      let offsetElems = 0;
      while (offsetElems < targetElems) {
        const chunkElems = Math.min(chunkElemsAligned, targetElems - offsetElems);
        const byteStart = Math.floor(offsetElems / blockElements) * bytesPerBlock;
        const byteLen = Math.ceil(chunkElems / blockElements) * bytesPerBlock;
        const chunkBytes = read.rawBytes.subarray(byteStart, Math.min(read.rawBytes.byteLength, byteStart + byteLen));
        if (chunkBytes.byteLength === 0) break;
        // Explicit counts: no MAX_SAFE_DECODED_FLOATS preview truncation.
        const floats = decodeTensorBytesToFloat32(chunkBytes, dtype, chunkElems, chunkElems);
        if (floats.length === 0) break;
        accumulate(floats, chunkElems, acc);
        offsetElems += chunkElems;
        if (floats.length < chunkElems) break;
      }
    }

    if (acc.scanned - scannedBefore < targetElems) shortRead = true;
  }

  const elementsTotal = PROJECTIONS.reduce(
    (sum, _p, idx) => sum + Math.max(expected[idx], readExpected[idx]),
    0,
  );
  const coveragePct = elementsTotal > 0 ? Math.min(100, (100 * acc.scanned) / elementsTotal) : 0;

  let evidence: EvidenceLabel;
  if (unavailableProj) {
    evidence = 'approximate';
    notes.push(`unavailable: ${unavailableProj} slice could not be read`);
  } else if (capped && acc.scanned < elementsTotal) {
    evidence = 'approximate';
    notes.push(`capped at maxElementsPerExpert=${capTotal}`);
  } else if (acc.sawNonFinite) {
    evidence = 'approximate';
    notes.push('non-finite values skipped');
  } else if (shortRead || acc.scanned < elementsTotal) {
    evidence = 'approximate';
    notes.push('short read: decoded fewer elements than expected');
  } else {
    evidence = 'exact';
  }
  if (!unavailableProj && acc.scanned > 0 && acc.sumSq === 0) {
    notes.push('zero weights (sumSq=0)');
  }

  return {
    layerIndex: layer.layerIndex,
    expertIndex,
    aimer: unavailableProj ? null : aimerScoreFromStats(acc.sumAbs, acc.sumSq, acc.scanned),
    sumAbs: acc.sumAbs,
    sumSq: acc.sumSq,
    elementsScanned: acc.scanned,
    elementsTotal,
    coveragePct,
    evidence,
    ...(notes.length > 0 ? { note: notes.join('; ') } : {}),
  };
}

/**
 * Score every expert of every MoE layer in `arch` (gate+up+down pooled).
 * Reports are returned in arch.layers order.
 */
export async function computeExpertAimerScores(
  arch: MoEArchitectureInfo,
  options?: ComputeExpertAimerOptions,
): Promise<AimerLayerReport[]> {
  const reports: AimerLayerReport[] = [];
  for (const layer of arch.layers) {
    const scores: ExpertAimerScore[] = [];
    for (let e = 0; e < layer.expertCount; e++) {
      scores.push(await scoreExpert(layer, e, options));
    }
    const evidence: EvidenceLabel =
      scores.length > 0 && scores.every((s) => s.evidence === 'exact') ? 'exact' : 'approximate';
    reports.push({
      layerIndex: layer.layerIndex,
      scores,
      rankedPruneOrder: rankExpertsByAimer(scores),
      evidence,
    });
  }
  return reports;
}
