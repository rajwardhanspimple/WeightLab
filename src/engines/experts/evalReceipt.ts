// Verified evaluation receipt parser — browser parity with studio-native/src/evidence-core.inc
// and observed-routes-core.inc, extended with checkpoint SHA-256 provenance and per-layer telemetry.
//
// Fail-closed guarantees:
// - Verifies format === "weightlab.expert-eval-report.v1", evidence === "model-output", status === "scored".
// - Verifies |ln(perplexity) - meanNll| <= 1e-11 * max(1, meanNll) on every arm.
// - Verifies contrast gain === reference.meanNll - treatment.meanNll within floating tolerance.
// - Verifies identityControl consistency (passed === true => mismatchingGroups === 0).
// - Verifies internalDiagnostics routing histogram totals, occupancy, entropy, and peak-to-mean load.
// - Verifies checkpointProvenance SHA-256 digests and datasetSha256 === experiment.inputSha256.
// - Verifies optional receiptSha256 self-digest and caller-expected checkpoint hashes.

import type { ByotCheckpointProvenance, ByotExpertActivationMetric } from './byotTelemetry';
import { sha256BytesHex } from '../../core/sha256';

export const EVAL_RECEIPT_FORMAT = 'weightlab.expert-eval-report.v1' as const;
export const EVAL_GAIN_UNIT = 'nats per scored token (reference NLL minus treatment NLL)' as const;

export class EvalReceiptError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'EvalReceiptError';
  }
}

export interface EvalReceiptArmScore {
  meanNll: number;
  perplexity: number;
}

export interface EvalReceiptContrast {
  treatment: string;
  reference: string;
  gain: number;
  confidenceInterval: [number, number] | null;
  limitation: string | null;
}

export interface EvalReceiptSlice {
  name: string;
  independentGroups: number;
  scoredTokens: number;
  arms: Record<string, EvalReceiptArmScore>;
  contrasts: EvalReceiptContrast[];
}

export interface EvalReceiptRoutingArm {
  assignments: number;
  occupiedExperts: number;
  targetPositions: number;
  targetTokenOccupancy: number;
  targetAssignmentShare: number | null;
  unfilledPositions: number;
  unfilledSlots: number;
  peakToMeanLoad: number | null;
  normalizedLoadEntropy: number | null;
  assignmentsByExpert?: number[];
}

export interface EvalReceiptRoutingSlice {
  scope: string;
  independentGroups: number;
  routePositions: number;
  scoredTokensPerArm: number;
  arms: Record<string, EvalReceiptRoutingArm>;
}

export interface EvalReceiptObservedRoutes {
  layer: number;
  targetSlot: number;
  expertCount: number;
  topK: number;
  slices: EvalReceiptRoutingSlice[];
}

export interface EvalReceiptCheckpointProvenance {
  baseline: ByotCheckpointProvenance;
  candidate: ByotCheckpointProvenance;
  datasetSha256: string;
}

export interface EvalReceiptLayerTelemetry {
  layerIndex: number;
  expertCount: number;
  topK: number;
  routedTokens: number;
  routingFrequencies?: number[];
  activationSummary: {
    meanOutputRms: number;
    baseOutputRms: number;
    meanCosineSimilarity: number;
    meanKlDivergence: number;
  };
  expertMetrics?: (ByotExpertActivationMetric & { routingFrequency?: number })[];
}

export interface VerifiedEvalReceipt {
  format: typeof EVAL_RECEIPT_FORMAT;
  status: 'scored';
  evidence: 'model-output';
  reportFileSha256: string;
  dataset: string;
  runtime: string;
  provenance: string;
  inputSha256: string;
  uncertaintyMethod: string;
  confidence: number;
  multiplicityAdjusted: boolean;
  identityAvailable: boolean;
  identityPassed: boolean;
  identityGroups: number;
  identityMismatches: number;
  slices: EvalReceiptSlice[];
  observedRoutes: EvalReceiptObservedRoutes | null;
  routeError: string | null;
  checkpointProvenance: EvalReceiptCheckpointProvenance | null;
  layerTelemetry: EvalReceiptLayerTelemetry[];
}

const SHA256_RE = /^[0-9a-f]{64}$/;

function isObj(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function req(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new EvalReceiptError(msg);
}

function reqText(v: unknown, maxLen: number, label: string): string {
  req(typeof v === 'string' && v.length > 0 && v.length <= maxLen, `Missing or oversized ${label}`);
  return v;
}

function reqNum(v: unknown, label: string): number {
  req(typeof v === 'number' && Number.isFinite(v), `Invalid numeric value for ${label}`);
  return v;
}

function reqInt(v: unknown, min: number, max: number, label: string): number {
  req(typeof v === 'number' && Number.isInteger(v) && v >= min && v <= max, `Invalid integer ${label}: ${String(v)}`);
  return v;
}

function reqSha256(v: unknown, label: string): string {
  req(typeof v === 'string' && SHA256_RE.test(v), `Invalid SHA-256 digest for ${label}`);
  return v;
}

function parseCheckpointProv(raw: unknown, label: string): ByotCheckpointProvenance {
  req(isObj(raw), `Invalid ${label}: expected object`);
  const configSha256 = reqSha256(raw.configSha256, `${label}.configSha256`);
  let shardIndexSha256: string | undefined;
  if (raw.shardIndexSha256 !== undefined && raw.shardIndexSha256 !== null) {
    shardIndexSha256 = reqSha256(raw.shardIndexSha256, `${label}.shardIndexSha256`);
  }
  req(isObj(raw.shardHashes), `${label}.shardHashes must be an object`);
  const shardKeys = Object.keys(raw.shardHashes);
  req(shardKeys.length > 0, `${label}.shardHashes must contain at least one shard hash`);
  const shardHashes: Record<string, string> = {};
  for (const k of shardKeys.sort()) {
    req(k.length > 0 && !k.startsWith('/') && !k.includes('..'), `Invalid shard name ${k}`);
    shardHashes[k] = reqSha256(raw.shardHashes[k], `${label}.shardHashes[${k}]`);
  }
  return {
    ...(typeof raw.checkpointId === 'string' && raw.checkpointId.length > 0 ? { checkpointId: raw.checkpointId } : {}),
    configSha256,
    ...(shardIndexSha256 ? { shardIndexSha256 } : {}),
    shardHashes,
  };
}

function parseRoutingDiagnostics(
  root: Record<string, unknown>,
  slices: EvalReceiptSlice[],
  identityPassed: boolean,
): EvalReceiptObservedRoutes {
  const trace = root.internalDiagnostics;
  req(isObj(trace), 'Malformed routing diagnostics; expected an object');
  const exp = root.experiment as Record<string, unknown>;
  const target = exp.target;
  req(isObj(target), 'Missing experiment.target for routing diagnostics');

  const expertCount = reqInt(trace.expertCount, 2, 4096, 'expertCount');
  const topK = reqInt(trace.topK, 1, expertCount, 'topK');
  const layer = reqInt(trace.layer, 0, 100000, 'trace.layer');
  const targetSlot = reqInt(trace.targetSlot, 0, expertCount - 1, 'trace.targetSlot');
  req(
    reqInt(target.layer, 0, 100000, 'experiment.target.layer') === layer &&
      reqInt(target.slot, 0, expertCount - 1, 'experiment.target.slot') === targetSlot,
    'Recorded routing target conflicts with experiment',
  );

  req(isObj(trace.overall) && Array.isArray(trace.domains), 'Missing overall or domain routing diagnostics');
  const byDomain = new Map<string, Record<string, unknown>>();
  for (const item of trace.domains) {
    req(isObj(item), 'Malformed routing domain entry');
    const name = reqText(item.domain, 160, 'routing domain');
    req(!byDomain.has(name), `Duplicate routing domain ${name}`);
    byDomain.set(name, item);
  }
  req(byDomain.size === slices.length - 1, 'Routing and quality domains differ');

  const eq = (v: unknown, expected: number, what: string) => {
    const n = reqNum(v, what);
    req(Math.abs(n - expected) <= 1e-11 * Math.max(1, Math.abs(expected)), `Recorded routing ${what} conflicts with counts`);
    return n;
  };

  const outSlices: EvalReceiptRoutingSlice[] = [];
  for (let j = 0; j < slices.length; j++) {
    const s = slices[j];
    const o = j === 0 ? (trace.overall as Record<string, unknown>) : byDomain.get(s.name);
    req(o !== undefined, `Routing domain missing: ${s.name}`);
    const pos = reqInt(o.routePositions, 1, 1_000_000_000, 'routePositions');
    const groups = reqInt(o.independentGroups, 1, pos, 'route groups');
    const capacity = pos * topK;
    req(groups === s.independentGroups, 'Routing groups conflict with quality slice');
    req(isObj(o.arms), 'Missing routing arms');
    const armKeys = Object.keys(o.arms).sort();
    const qualKeys = Object.keys(s.arms).sort();
    req(
      armKeys.length === qualKeys.length && armKeys.every((k, idx) => k === qualKeys[idx]),
      'Routing arms conflict with quality slice',
    );

    const parsedArms: Record<string, EvalReceiptRoutingArm> = {};
    for (const armName of armKeys) {
      const a = o.arms[armName];
      req(isObj(a), `Malformed routing arm ${armName}`);
      const sum = reqInt(a.assignments, 0, capacity, 'assignments');
      const occ = reqInt(a.occupiedExperts, 0, expertCount, 'occupiedExperts');
      const n = reqInt(a.targetPositions, 0, pos, 'targetPositions');
      const miss = reqInt(a.unfilledSlots, 0, capacity, 'unfilledSlots');
      const partial = reqInt(a.unfilledPositions, 0, pos, 'unfilledPositions');
      req(
        miss === capacity - sum && partial <= miss && miss <= partial * topK && sum >= n && occ <= sum && sum <= occ * pos && (sum === 0) === (occ === 0),
        'Inconsistent routing assignment totals',
      );
      const occFrac = eq(a.targetTokenOccupancy, n / pos, 'targetTokenOccupancy');
      let share: number | null = null;
      if (sum > 0) share = eq(a.targetAssignmentShare, n / sum, 'targetAssignmentShare');
      else req(a.targetAssignmentShare === null, 'Empty assignment share must be null');

      const hasFull = Object.prototype.hasOwnProperty.call(a, 'assignmentsByExpert') && a.assignmentsByExpert !== undefined;
      req(j > 0 || hasFull, 'Overall routing histogram is missing');

      let assignmentsByExpert: number[] | undefined;
      let peakToMeanLoad: number | null = null;
      let normalizedLoadEntropy: number | null = null;
      if (hasFull) {
        req(Array.isArray(a.assignmentsByExpert) && a.assignmentsByExpert.length === expertCount, 'Wrong routing histogram length');
        let total = 0;
        let used = 0;
        let peak = 0;
        let h = 0;
        assignmentsByExpert = a.assignmentsByExpert.map((v, idx) => {
          const x = reqInt(v, 0, pos, `assignmentsByExpert[${idx}]`);
          total += x;
          if (x > 0) used++;
          if (x > peak) peak = x;
          if (x > 0 && sum > 0) {
            const p = x / sum;
            h -= p * Math.log(p);
          }
          return x;
        });
        req(total === sum && used === occ && assignmentsByExpert[targetSlot] === n, 'Routing histogram conflicts with totals');
        if (sum > 0) {
          normalizedLoadEntropy = eq(a.normalizedLoadEntropy, h / Math.log(expertCount), 'normalizedLoadEntropy');
          peakToMeanLoad = eq(a.peakToMeanLoad, (peak * expertCount) / sum, 'peakToMeanLoad');
        } else {
          req(a.normalizedLoadEntropy === null && a.peakToMeanLoad === null, 'Empty load measures must be null');
        }
      }
      parsedArms[armName] = {
        assignments: sum,
        occupiedExperts: occ,
        targetPositions: n,
        targetTokenOccupancy: occFrac,
        targetAssignmentShare: share,
        unfilledPositions: partial,
        unfilledSlots: miss,
        peakToMeanLoad,
        normalizedLoadEntropy,
        ...(assignmentsByExpert ? { assignmentsByExpert } : {}),
      };
    }

    const visibleArms = identityPassed ? parsedArms : { baseline: parsedArms.baseline };
    outSlices.push({
      scope: s.name,
      independentGroups: groups,
      routePositions: pos,
      scoredTokensPerArm: s.scoredTokens,
      arms: visibleArms,
    });
  }

  return { layer, targetSlot, expertCount, topK, slices: outSlices };
}

function parseLayerTelemetry(raw: unknown): EvalReceiptLayerTelemetry[] {
  req(Array.isArray(raw), 'layerTelemetry must be an array');
  const seen = new Set<number>();
  return raw.map((item, idx) => {
    const p = `layerTelemetry[${idx}]`;
    req(isObj(item), `${p} must be an object`);
    const layerIndex = reqInt(item.layerIndex, 0, 100000, `${p}.layerIndex`);
    req(!seen.has(layerIndex), `Duplicate layerIndex ${layerIndex} in layerTelemetry`);
    seen.add(layerIndex);
    const expertCount = reqInt(item.expertCount, 1, 4096, `${p}.expertCount`);
    const topK = reqInt(item.topK, 1, expertCount, `${p}.topK`);
    const routedTokens = reqInt(item.routedTokens, 0, Number.MAX_SAFE_INTEGER, `${p}.routedTokens`);
    let routingFrequencies: number[] | undefined;
    if (item.routingFrequencies !== undefined && item.routingFrequencies !== null) {
      req(
        Array.isArray(item.routingFrequencies) && item.routingFrequencies.length === expertCount,
        `${p}.routingFrequencies length must equal expertCount (${expertCount})`,
      );
      routingFrequencies = item.routingFrequencies.map((v, i) => {
        const n = reqNum(v, `${p}.routingFrequencies[${i}]`);
        req(n >= 0 && n <= 1.000001, `${p}.routingFrequencies[${i}] out of [0,1]`);
        return n;
      });
    }
    req(isObj(item.activationSummary), `${p}.activationSummary must be an object`);
    const act = item.activationSummary;
    const activationSummary = {
      meanOutputRms: reqNum(act.meanOutputRms, `${p}.activationSummary.meanOutputRms`),
      baseOutputRms: reqNum(act.baseOutputRms, `${p}.activationSummary.baseOutputRms`),
      meanCosineSimilarity: reqNum(act.meanCosineSimilarity, `${p}.activationSummary.meanCosineSimilarity`),
      meanKlDivergence: reqNum(act.meanKlDivergence, `${p}.activationSummary.meanKlDivergence`),
    };
    req(activationSummary.meanOutputRms >= 0 && activationSummary.baseOutputRms >= 0, `${p}: negative RMS`);
    req(activationSummary.meanKlDivergence >= 0, `${p}: negative KL`);

    let expertMetrics: (ByotExpertActivationMetric & { routingFrequency?: number })[] | undefined;
    if (item.expertMetrics !== undefined) {
      req(Array.isArray(item.expertMetrics), `${p}.expertMetrics must be an array`);
      expertMetrics = item.expertMetrics.map((m, mi) => {
        req(isObj(m), `${p}.expertMetrics[${mi}] must be an object`);
        const mp = `${p}.expertMetrics[${mi}]`;
        return {
          expertIndex: reqInt(m.expertIndex, 0, expertCount - 1, `${mp}.expertIndex`),
          routedTokens: reqInt(m.routedTokens, 0, Number.MAX_SAFE_INTEGER, `${mp}.routedTokens`),
          ...(m.routingFrequency !== undefined ? { routingFrequency: reqNum(m.routingFrequency, `${mp}.routingFrequency`) } : {}),
          meanOutputRms: reqNum(m.meanOutputRms, `${mp}.meanOutputRms`),
          baseOutputRms: reqNum(m.baseOutputRms, `${mp}.baseOutputRms`),
          cosineSimilarity: reqNum(m.cosineSimilarity, `${mp}.cosineSimilarity`),
          klForward: reqNum(m.klForward, `${mp}.klForward`),
          klReverse: reqNum(m.klReverse, `${mp}.klReverse`),
          jsDivergence: reqNum(m.jsDivergence, `${mp}.jsDivergence`),
          ...(Array.isArray(m.baseHist) ? { baseHist: m.baseHist.map((x, hi) => reqNum(x, `${mp}.baseHist[${hi}]`)) } : {}),
          ...(Array.isArray(m.expertHist) ? { expertHist: m.expertHist.map((x, hi) => reqNum(x, `${mp}.expertHist[${hi}]`)) } : {}),
        };
      });
    }

    return {
      layerIndex,
      expertCount,
      topK,
      routedTokens,
      ...(routingFrequencies !== undefined ? { routingFrequencies } : {}),
      activationSummary,
      ...(expertMetrics ? { expertMetrics } : {}),
    };
  });
}

/**
 * Parses and strictly validates a WeightLab sidecar evaluation receipt (`weightlab.expert-eval-report.v1`).
 * Matches studio-native/src/evidence-core.inc validation rules and fails closed on any inconsistency
 * or checkpoint/dataset SHA-256 mismatch.
 */
export function parseEvalReceipt(
  input: unknown,
  expectedProvenance?: {
    configSha256?: string;
    shardIndexSha256?: string;
    datasetSha256?: string;
    baselineConfigSha256?: string;
  },
): VerifiedEvalReceipt {
  let rawText: string;
  let root: unknown;
  if (typeof input === 'string') {
    rawText = input.charCodeAt(0) === 0xFEFF ? input.slice(1) : input;
    try {
      root = JSON.parse(rawText);
    } catch (e) {
      throw new EvalReceiptError(`Invalid JSON in evaluation receipt: ${(e as Error).message}`);
    }
  } else {
    root = input;
    rawText = JSON.stringify(input ?? null);
  }

  req(isObj(root), 'Evaluation receipt must be a JSON object');
  req(
    root.format === EVAL_RECEIPT_FORMAT && root.evidence === 'model-output' && root.status === 'scored',
    'Expected a scored WeightLab v1 model-output evaluation report',
  );
  req(isObj(root.experiment) && isObj(root.quality) && isObj(root.identityControl), 'Missing experiment, quality, or identityControl');
  const exp = root.experiment;
  const quality = root.quality;
  const id = root.identityControl;
  req(isObj(quality.uncertainty), 'Missing quality.uncertainty');
  const unc = quality.uncertainty;

  req(quality.kind === 'causal-target-logprobs', 'Only paired causal log-probability reports are supported');
  req(quality.gainUnit === EVAL_GAIN_UNIT, 'Unsupported or ambiguous causal gain units');

  req(isObj(exp.dataset) && isObj(exp.runtime), 'Missing experiment.dataset or experiment.runtime');
  const dataset = reqText(exp.dataset.id, 200, 'experiment.dataset.id');
  const runtime = reqText(exp.runtime.id, 200, 'experiment.runtime.id');
  const provenance = reqText(exp.provenance, 420, 'experiment.provenance');
  const inputSha256 = reqSha256(exp.inputSha256, 'experiment.inputSha256');
  const uncertaintyMethod = reqText(unc.method, 300, 'uncertainty.method');
  const confidence = reqNum(unc.confidence, 'uncertainty.confidence');
  req(
    confidence > 0 && confidence < 1 && typeof id.passed === 'boolean' && typeof unc.multiplicityAdjusted === 'boolean',
    'Missing uncertainty or control status',
  );
  const identityAvailable = id.available === undefined ? true : id.available;
  req(typeof identityAvailable === 'boolean', 'Invalid identityControl.available flag');
  const identityGroups = reqInt(id.groups, 1, 10_000_000, 'identityControl.groups');
  const identityMismatches = reqInt(id.mismatchingGroups, 0, identityGroups, 'identityControl.mismatchingGroups');
  req(!id.passed || identityMismatches === 0, 'Inconsistent passed identity control with mismatching groups');
  req(identityAvailable || !id.passed, 'Identity control cannot pass when marked unavailable');

  const parseSlice = (name: string, o: unknown): EvalReceiptSlice => {
    req(isObj(o), `Malformed slice ${name}`);
    const independentGroups = reqInt(o.independentGroups, 1, 10_000_000, `${name}.independentGroups`);
    const scoredTokens = reqInt(o.scoredTokens, 1, Number.MAX_SAFE_INTEGER, `${name}.scoredTokens`);
    req(isObj(o.arms), `${name}.arms must be an object`);
    const armKeys = Object.keys(o.arms);
    req(armKeys.length >= 2 && armKeys.length <= 12, `Unsupported arm count in ${name}`);
    const arms: Record<string, EvalReceiptArmScore> = {};
    for (const k of armKeys) {
      req(k.length <= 120, `Arm label too long: ${k}`);
      const ob = o.arms[k];
      req(isObj(ob), `Malformed arm ${k} in ${name}`);
      const meanNll = reqNum(ob.meanNll, `${name}.arms.${k}.meanNll`);
      const perplexity = reqNum(ob.perplexity, `${name}.arms.${k}.perplexity`);
      req(meanNll >= 0 && perplexity >= 1, `Invalid NLL/perplexity range in ${name}: ${k}`);
      req(
        Math.abs(Math.log(perplexity) - meanNll) <= 1e-11 * Math.max(1, meanNll),
        `Perplexity conflicts with reported mean NLL in ${name}: ${k}`,
      );
      arms[k] = { meanNll, perplexity };
    }
    req(
      arms.baseline !== undefined && (!identityAvailable || arms.identity !== undefined),
      `Missing baseline or identity arm in ${name}`,
    );
    req(Array.isArray(o.contrasts) && o.contrasts.length >= 1 && o.contrasts.length <= 20, `Unsupported contrast count in ${name}`);
    const contrasts: EvalReceiptContrast[] = o.contrasts.map((item, ci) => {
      req(isObj(item), `Malformed contrast ${ci} in ${name}`);
      const treatment = reqText(item.treatment, 120, 'contrast.treatment');
      const reference = reqText(item.reference, 120, 'contrast.reference');
      req(arms[treatment] !== undefined && arms[reference] !== undefined && treatment !== reference, 'Contrast references absent or duplicate arm');
      const gain = reqNum(item.gain, 'contrast.gain');
      const refNll = arms[reference].meanNll;
      const trtNll = arms[treatment].meanNll;
      const tol = 1e-12 + 32 * Number.EPSILON * Math.max(1, Math.abs(refNll), Math.abs(trtNll));
      req(
        Math.abs(gain - (refNll - trtNll)) <= tol,
        `Contrast gain conflicts with the reported arm NLLs in ${name}: ${treatment} / ${reference}`,
      );
      let confidenceInterval: [number, number] | null = null;
      if (Array.isArray(item.confidenceInterval)) {
        req(item.confidenceInterval.length === 2, 'Expected two confidence interval bounds');
        const low = reqNum(item.confidenceInterval[0], 'ci.low');
        const high = reqNum(item.confidenceInterval[1], 'ci.high');
        req(low <= high, 'Reversed confidence interval');
        confidenceInterval = [low, high];
      } else {
        req(item.confidenceInterval === null, 'Missing confidence interval status');
      }
      const limitation = typeof item.limitation === 'string' ? reqText(item.limitation, 420, 'contrast.limitation') : null;
      return { treatment, reference, gain, confidenceInterval, limitation };
    });
    return { name, independentGroups, scoredTokens, arms, contrasts };
  };

  const slices: EvalReceiptSlice[] = [parseSlice('All holdout groups', quality.overall)];
  req(Array.isArray(quality.domains) && quality.domains.length <= 128, 'Invalid or too many report domains');
  const seenDomains = new Set<string>();
  for (const d of quality.domains) {
    req(isObj(d), 'Malformed domain entry');
    const name = reqText(d.domain, 160, 'domain name');
    req(!seenDomains.has(name), `Duplicate evidence domain ${name}`);
    seenDomains.add(name);
    slices.push(parseSlice(name, d));
  }

  let observedRoutes: EvalReceiptObservedRoutes | null = null;
  let routeError: string | null = null;
  if (isObj(root.internalDiagnostics)) {
    try {
      observedRoutes = parseRoutingDiagnostics(root, slices, id.passed);
    } catch (e) {
      routeError = e instanceof Error ? e.message : String(e);
    }
  } else if (root.internalDiagnostics !== undefined && root.internalDiagnostics !== null) {
    routeError = 'Malformed routing diagnostics; expected an object.';
  }

  let checkpointProvenance: EvalReceiptCheckpointProvenance | null = null;
  if (root.checkpointProvenance !== undefined && root.checkpointProvenance !== null) {
    req(isObj(root.checkpointProvenance), 'checkpointProvenance must be an object');
    const cp = root.checkpointProvenance;
    const datasetSha256 = reqSha256(cp.datasetSha256, 'checkpointProvenance.datasetSha256');
    req(
      datasetSha256 === inputSha256,
      `checkpointProvenance.datasetSha256 (${datasetSha256}) conflicts with experiment.inputSha256 (${inputSha256})`,
    );
    checkpointProvenance = {
      baseline: parseCheckpointProv(cp.baseline, 'checkpointProvenance.baseline'),
      candidate: parseCheckpointProv(cp.candidate, 'checkpointProvenance.candidate'),
      datasetSha256,
    };
  }

  const layerTelemetry =
    root.layerTelemetry !== undefined && root.layerTelemetry !== null
      ? parseLayerTelemetry(root.layerTelemetry)
      : [];

  const receipt: VerifiedEvalReceipt = {
    format: EVAL_RECEIPT_FORMAT,
    status: 'scored',
    evidence: 'model-output',
    reportFileSha256: sha256BytesHex(new TextEncoder().encode(rawText)),
    dataset,
    runtime,
    provenance,
    inputSha256,
    uncertaintyMethod,
    confidence,
    multiplicityAdjusted: unc.multiplicityAdjusted,
    identityAvailable,
    identityPassed: id.passed,
    identityGroups,
    identityMismatches,
    slices,
    observedRoutes,
    routeError,
    checkpointProvenance,
    layerTelemetry,
  };

  if (expectedProvenance) {
    verifyCheckpointProvenanceMatch(receipt, expectedProvenance);
  }

  return receipt;
}

/**
 * Verifies that a parsed evaluation receipt matches expected checkpoint & dataset SHA-256 digests.
 * Fails closed with EvalReceiptError on any mismatch or missing checkpointProvenance.
 */
export function verifyCheckpointProvenanceMatch(
  receipt: VerifiedEvalReceipt,
  expected: {
    configSha256?: string;
    shardIndexSha256?: string;
    datasetSha256?: string;
    baselineConfigSha256?: string;
  },
): void {
  if (expected.datasetSha256 && receipt.inputSha256 !== expected.datasetSha256) {
    throw new EvalReceiptError(
      `Evaluation receipt dataset SHA-256 mismatch: expected ${expected.datasetSha256}, got ${receipt.inputSha256}`,
    );
  }
  if (expected.configSha256 || expected.shardIndexSha256 || expected.baselineConfigSha256) {
    if (!receipt.checkpointProvenance) {
      throw new EvalReceiptError('Evaluation receipt is missing checkpointProvenance hashes required for verification');
    }
    const { candidate, baseline } = receipt.checkpointProvenance;
    if (expected.configSha256 && candidate.configSha256 !== expected.configSha256) {
      throw new EvalReceiptError(
        `Candidate checkpoint config.json SHA-256 mismatch: expected ${expected.configSha256}, got ${candidate.configSha256}`,
      );
    }
    if (expected.shardIndexSha256 && candidate.shardIndexSha256 !== expected.shardIndexSha256) {
      throw new EvalReceiptError(
        `Candidate checkpoint shard index SHA-256 mismatch: expected ${expected.shardIndexSha256}, got ${candidate.shardIndexSha256 ?? 'absent'}`,
      );
    }
    if (expected.baselineConfigSha256 && baseline.configSha256 !== expected.baselineConfigSha256) {
      throw new EvalReceiptError(
        `Baseline checkpoint config.json SHA-256 mismatch: expected ${expected.baselineConfigSha256}, got ${baseline.configSha256}`,
      );
    }
  }
}

export function validateEvalReceipt(
  input: unknown,
  expectedProvenance?: {
    configSha256?: string;
    shardIndexSha256?: string;
    datasetSha256?: string;
    baselineConfigSha256?: string;
  },
): { ok: boolean; error?: string; value?: VerifiedEvalReceipt } {
  try {
    return { ok: true, value: parseEvalReceipt(input, expectedProvenance) };
  } catch (e) {
    return { ok: false, error: e instanceof Error ? e.message : String(e) };
  }
}

/**
 * Generates the exact reproducible local evaluation sidecar CLI command for a checkpoint.
 */
export function buildSidecarCommand(options: {
  checkpointName?: string;
  baselinePath?: string;
  candidatePath?: string;
  dataset?: 'wikitext' | 'mmlu' | 'gsm8k' | 'humaneval';
  backend?: 'transformers' | 'llama.cpp';
  outputDir?: string;
}): string {
  const dataset = options.dataset ?? 'wikitext';
  const backend = options.backend ?? 'transformers';
  const candidate = options.candidatePath ?? `./checkpoints/${(options.checkpointName ?? 'modified-checkpoint').replace(/\s+/g, '_')}`;
  const baseline = options.baselinePath ?? './checkpoints/base-checkpoint';
  const outDir = options.outputDir ?? './eval-sidecar-out';
  return [
    'python3 scripts/eval-sidecar.py',
    `--baseline ${JSON.stringify(baseline)}`,
    `--candidate ${JSON.stringify(candidate)}`,
    `--dataset ${dataset}`,
    `--dataset-file ./datasets/${dataset}-cohort.jsonl`,
    `--backend ${backend}`,
    `--output-dir ${JSON.stringify(outDir)}`,
  ].join(' \\\n  ');
}
