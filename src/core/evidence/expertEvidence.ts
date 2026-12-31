import { REVIEWED_EXPERT_RECEIPTS } from './expertEvidenceReceipts';

/** This module compares saved summary metadata only. It never loads or changes a model. */
export type ExpertEvidenceId = keyof typeof REVIEWED_EXPERT_RECEIPTS;

const KIMI = 'moonshotai/Kimi-K3.1-Pro';
const OLMOE = 'allenai/OLMoE-1B-7B-0924';
const GRANITE_BASE = 'ibm-granite/granite-3.1-1b-a400m-base';
const GRANITE_INSTRUCT = 'ibm-granite/granite-3.1-1b-a400m-instruct';
const QWEN = 'Qwen/Qwen3.6-35B-A3B';

export interface EvidenceModelProfile {
  readonly id: string;
  readonly revision: string;
  readonly identityDoc: string;
  readonly interface: string;
  readonly coverage: string;
}

export const EXPERT_EVIDENCE_MODELS: readonly EvidenceModelProfile[] = [
  { id: KIMI, revision: '80aff651e9b2d2f5b9f70f92a0a7a77054418e16',
    identityDoc: 'studio-native/docs/KIMI-EXPERT-PREFLIGHT.md',
    interface: 'Original SiTU-GLU / shared latent adapter and post-mixture normalization; 7,168 external, 3,584 latent, 3,072 intermediate coordinates.',
    coverage: 'Recorded bounded original selected ranges and declared mathematical operators; no full donor execution.' },
  { id: OLMOE, revision: '6d84c48581ece794365f2b8e9cfb043c68ade9c5',
    identityDoc: 'studio-native/docs/OLMOE-SHARD-EXPORT.md',
    interface: 'Bias-free SwiGLU; 2,048 external, 1,024 intermediate; original top-eight routing without renormalizing retained weights.',
    coverage: 'Recorded original third-shard evidence and one declared foreign expert in the prior cohort; no full donor runtime.' },
  { id: GRANITE_BASE, revision: '408b6e90baab8cf24f4aa9f8e19703ffa0a53b29',
    identityDoc: 'studio-native/docs/WHOLE-TOKEN-SCORE.md',
    interface: 'Pinned Granite Base causal receiver; original complete two-shard geometry and mixture used by the historical mathematical scorer.',
    coverage: 'Historical full causal reference under declared literal controls; not evidence of general transferable skill.' },
  { id: GRANITE_INSTRUCT, revision: '0da7a48b0276d500ce5922fd2b33944091fc6c09',
    identityDoc: 'studio-native/docs/GRANITE-EXPERT-EXPORT.md',
    interface: 'Bias-free SwiGLU; 1,024 external, 512 intermediate, 32 local slots; top-eight routing.',
    coverage: 'The budget study used this separate expert archive as requested geometry and isolated reference, not as an aligned receiver.' },
  { id: QWEN, revision: '345d467b117d1fd5eda9b879a5988de9ae5f47a7',
    identityDoc: 'studio-native/docs/QA-KIMI-QWEN36.json',
    interface: 'Bias-free SwiGLU; 2,048 external, 512 intermediate; original packed gate/up and top-eight routed reference.',
    coverage: 'Three selected publisher ranges only; no full checkpoint, original runtime or target verification.' },
];

export type EvidenceScope = 'Source arithmetic only' | 'High approximation error' |
  'Exact equivalence excluded (scoped)' | 'Inconclusive paired outcome' | 'Mixed literal controls';

export interface EvidenceDetail {
  readonly label: string;
  readonly value: string;
}
export interface EvidenceContrast {
  readonly label: string;
  readonly delta: number;
  readonly interval?: readonly [number, number];
}
export interface EvidenceLiteral {
  readonly label: string;
  readonly targetId: number;
  readonly prefix: readonly [number, number, number];
  readonly spread: readonly [number, number, number];
  readonly routerOnly: number;
}

export interface EvidenceStudy {
  readonly id: ExpertEvidenceId;
  readonly source: string;
  readonly receiver: string | null;
  readonly title: string;
  readonly scope: EvidenceScope;
  readonly finding: string;
  readonly limitation: string;
  readonly details: readonly EvidenceDetail[];
  readonly contrasts?: readonly EvidenceContrast[];
  readonly literals?: readonly EvidenceLiteral[];
}

const receipts = REVIEWED_EXPERT_RECEIPTS;
const f = receipts.olmoeNatural.summary;
const m = receipts.olmoeMatched.summary;
const b = receipts.kimiBudget1024.summary;
const q = receipts.kimiQwen2048.summary;
const k = receipts.kimiMatchedLiteral.summary;
const v = receipts.kimiV6.summary;

const detail = (label: string, value: number | string): EvidenceDetail => ({
  label, value: typeof value === 'number' ? String(value) : value,
});
const range = (values: readonly [number, number]) => `${values[0]} – ${values[1]}`;
const contrast = (label: string, row: { readonly meanDeltaNLL: number; readonly pairedArticlePercentile95: readonly [number, number] }): EvidenceContrast => ({
  label, delta: row.meanDeltaNLL, interval: row.pairedArticlePercentile95,
});
const counts = (x: { readonly articles: number; readonly directPositions: number; readonly causallyExposedPositions: number }) =>
  `${x.articles} articles · ${x.directPositions} direct · ${x.causallyExposedPositions} causal positions`;

export const EXPERT_EVIDENCE_STUDIES: readonly EvidenceStudy[] = [
  {
    id: 'kimiBudget1024', source: KIMI, receiver: GRANITE_INSTRUCT,
    title: 'Smaller internal budget · H1024 geometry', scope: 'High approximation error',
    finding: 'Both fixed smaller source budgets lost considerable original response.',
    limitation: 'Compared with each full source path, NOT the receiver as a quality measure. No shared basis, aligned target, trained transfer or stage authority.',
    details: [detail('Nonzero relative L2 range', range(b.independentPrespecifiedControls.nonzeroRelativeL2)),
      detail('Independent vectors', b.independentPrespecifiedControls.vectors),
      detail('Independently compared coordinates', b.independentPrespecifiedControls.uniqueCoordinates),
      detail('Exact zero control', 'Recorded exact')],
  },
  {
    id: 'kimiQwen2048', source: KIMI, receiver: QWEN,
    title: 'Alternate Qwen geometry · H2048', scope: 'Exact equivalence excluded (scoped)',
    finding: 'Lossy reduced budgets; the fixed positive-ray witness excludes global exact equality to a finite bias-free same-coordinate standard SwiGLU expert.',
    limitation: 'Only this declared source operator and exact equivalence class are excluded. Finite-domain approximations, other transforms/operators, real Qwen runtime and useful transfer remain unestablished.',
    details: [detail('Nonzero relative L2 range', range(q.independentActualProbes.relativeBudgetL2Range)),
      detail('Compared output coordinates', q.independentActualProbes.outputCoordinates),
      detail('Original selected Qwen bytes', q.originalRanges.verifiedRangeBytes),
      detail('Exact numerator sign', q.exactGlobalSwiGLURayWitness.numeratorSign),
      detail('Rounded finite limit (illustration only)', q.exactGlobalSwiGLURayWitness.approximateFiniteLimitDiagnostic.value)],
  },
  {
    id: 'kimiV6', source: KIMI, receiver: null,
    title: 'Two original source slots · MOEX v6', scope: 'Source arithmetic only',
    finding: 'Independent source-only composition arithmetic and replay evidence were recorded.',
    limitation: 'No receiver is involved. No actual routed token traffic, full donor model, approximate target parameters or general transfer claim.',
    details: [detail('Raw source payload bytes compared', v.independentOriginalReview.rawPayloadBytes),
      detail('Exact chunks', v.independentOriginalReview.exactChunks),
      detail('Mixture rows', v.independentOriginalReview.mixtureRows),
      detail('Stage/summary coordinates checked', v.independentOriginalReview.stageAndSummaryCoordinatesChecked),
      detail('Maximum correct-output difference', v.independentOriginalReview.maxCorrectOutputAbsDelta)],
  },
  {
    id: 'kimiMatchedLiteral', source: KIMI, receiver: GRANITE_BASE,
    title: 'Full source wrapper · matched literal controls', scope: 'Mixed literal controls',
    finding: 'Archived technical controls include adverse, favorable and unchanged literal-target effects. A selected slot alone does not establish useful acceptance.',
    limitation: 'These are the previously recorded pinned mathematical conditions, not new evaluations, general task accuracy, transfer success or an editing capability.',
    details: [detail('Vocabulary values checked', k.independentRawReceiver.fullVocabularyValues),
      detail('Ordered route IDs checked', k.independentRawReceiver.orderedRoutes),
      detail('Literal target rows', k.controls.reportedAllLiteralResults.length),
      detail('Exact distribution guards', k.independentRawReceiver.exactDistributionGuards),
      detail('Contrasts independently checked', k.independentRawReceiver.contrasts)],
    literals: k.controls.reportedAllLiteralResults.map(row => ({
      label: `${row.control} · position ${row.position}`, targetId: row.targetId,
      prefix: row.prefix, spread: row.spread, routerOnly: row.routerOnly,
    })),
  },
  {
    id: 'olmoeNatural', source: OLMOE, receiver: GRANITE_BASE,
    title: 'Original policy · 24 article cohort', scope: 'Inconclusive paired outcome',
    finding: 'Both predeclared paired article intervals contain zero: neither map demonstrated reliable benefit.',
    limitation: 'Only short literal article windows. No learned basis correspondence, longer-context skill or general model-quality conclusion.',
    details: [detail('Article receipts', f.fourArmStandaloneReceiptsCompared), detail('Targets per condition', f.targetsPerArm),
      detail('Exposed articles', f.exposedArticles), detail('Direct positions', f.directPositions),
      detail('Causally exposed positions', f.causallyExposedPositions)],
    contrasts: [contrast('Even map', f.even), contrast('Odd map', f.odd)],
  },
  {
    id: 'olmoeMatched', source: OLMOE, receiver: GRANITE_BASE,
    title: 'Matched policy · separate 13 article cohort', scope: 'Inconclusive paired outcome',
    finding: 'More direct selection did not establish useful acceptance. Both primary matched estimates were worse in direction and their intervals contain zero.',
    limitation: 'Seven distinct recorded policy contrasts; preserve the adverse results and no-exposure controls. Not a Kimi experiment or evidence of task-level skill.',
    details: [detail('Distinct articles', m.articleCount), detail('Known target scores checked across conditions', m.knownTargetScores),
      detail('Natural exposure', counts(m.exposure.natural)), detail('Intervention exposure', counts(m.exposure.offset))],
    contrasts: [
      contrast('Even · matched intervention (primary)', m.contrasts.evenOffset),
      contrast('Odd · matched intervention (primary)', m.contrasts.oddOffset),
      contrast('Even · natural', m.contrasts.evenNatural),
      contrast('Odd · natural', m.contrasts.oddNatural),
      contrast('Even · interaction', m.contrasts.evenInteraction),
      contrast('Odd · interaction', m.contrasts.oddInteraction),
      contrast('Router-only', m.contrasts.routerOnly),
    ],
  },
];

const object = (x: unknown): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x);
const own = (x: object, key: string): boolean => Object.prototype.hasOwnProperty.call(x, key);

/** Compare only the deliberately allowlisted saved receipt fields. No inferred/missing numbers. */
export function matchesReviewedProjection(expected: unknown, actual: unknown): boolean {
  if (Array.isArray(expected)) {
    return Array.isArray(actual) && actual.length === expected.length &&
      expected.every((item, index) => own(actual, String(index)) && matchesReviewedProjection(item, actual[index]));
  }
  if (object(expected)) {
    return object(actual) && Object.keys(expected).every(key =>
      own(actual, key) && matchesReviewedProjection(expected[key], actual[key]));
  }
  return Object.is(expected, actual);
}

export function matchesOriginalEvidenceReceipt(id: ExpertEvidenceId, actual: unknown): boolean {
  return own(receipts, id) && matchesReviewedProjection(receipts[id].summary, actual);
}

export function matchesRecordedEvidence(id: ExpertEvidenceId, candidate: unknown): boolean {
  return own(receipts, id) && matchesReviewedProjection(receipts[id], candidate);
}

export interface EvidencePair {
  readonly source: string;
  readonly receiver: string | null;
}
export const EXPERT_EVIDENCE_PAIRS: readonly EvidencePair[] =
  EXPERT_EVIDENCE_STUDIES
    .map(({source, receiver}) => ({source, receiver}))
    .filter((pair, index, pairs) => pairs.findIndex(p => p.source === pair.source && p.receiver === pair.receiver) === index);

export interface ExpertEvidenceView {
  readonly state: 'recorded' | 'unknown' | 'unavailable';
  readonly source: EvidenceModelProfile | null;
  readonly receiver: EvidenceModelProfile | null;
  readonly reason: string;
  readonly studies: readonly EvidenceStudy[];
}
const profile = (id: string | null): EvidenceModelProfile | null =>
  EXPERT_EVIDENCE_MODELS.find(model => model.id === id) ?? null;

/** Exact model IDs only; no name guessing, active file inspection, or implied compatibility. */
export function inspectExpertEvidence(sourceId: string, receiverId: string | null, records: unknown = receipts): ExpertEvidenceView {
  const source = profile(sourceId), receiver = profile(receiverId);
  const base = {source, receiver};
  if (!source || (receiverId !== null && !receiver)) {
    return {...base, state: 'unknown', reason: 'Exact publisher identity not established. No compatibility evidence is inferred.', studies: []};
  }
  const studies = EXPERT_EVIDENCE_STUDIES.filter(s => s.source === sourceId && s.receiver === receiverId);
  if (studies.length === 0) {
    return {...base, state: 'unknown', reason: 'No reviewed record for this exact source and receiver pairing.', studies: []};
  }
  if (!object(records) || studies.some(s => !own(records, s.id) || !matchesRecordedEvidence(s.id, records[s.id]))) {
    return {...base, state: 'unavailable', reason: 'Saved receipt identity or summary is missing or disagrees. No result is presented.', studies: []};
  }
  return {...base, state: 'recorded', reason: 'Archived reviewed evidence only. No implemented compatible target, new translated weights or successful router acceptance is established.', studies};
}
