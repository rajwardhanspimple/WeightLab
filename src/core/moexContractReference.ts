import {
  EXPERT_EVIDENCE_MODELS, inspectExpertEvidence,
  type ExpertEvidenceId, type EvidenceModelProfile,
} from './expertEvidence';

/**
 * A descriptive research reference, not a new MOEX binary schema, validator or loader.
 * It accepts only reference-selector IDs. No file data or model-operation dependency.
 */
export interface MoexReferenceCitation {
  readonly path: string;
  readonly gitBlob: string;
}
export interface MoexRepresentationReference {
  readonly id: string;
  readonly label: string;
  readonly version: 1 | 2 | 3 | 4 | 5 | 6;
  readonly family: 'Browser' | 'Native';
  readonly representation: string;
  readonly sourceInterface: string;
  readonly provenanceBoundary: string;
  readonly compatibilityBoundary: string;
  readonly historicalSourceIds: readonly string[];
  readonly relatedEvidenceIds: readonly ExpertEvidenceId[];
  readonly citations: readonly MoexReferenceCitation[];
}

const KIMI = 'moonshotai/Kimi-K3.1-Pro';
const OLMOE = 'allenai/OLMoE-1B-7B-0924';
const GRANITE = 'ibm-granite/granite-3.1-1b-a400m-instruct';
const cite = (path: string, gitBlob: string): MoexReferenceCitation => ({path, gitBlob});

export const MOEX_REPRESENTATION_REFERENCES: readonly MoexRepresentationReference[] = [
  {
    id: 'browser-v1', label: 'Browser MOEX v1', version: 1, family: 'Browser',
    representation: 'Legacy archive metadata and original stored tensor records (EXPX manifest).',
    sourceInterface: 'An archive declaration describes model/family, expert roles, configuration and stored data. A manifest declaration is not independent proof of exact content or behavior.',
    provenanceBoundary: 'Format-specific metadata and integrity fields do not authenticate an arbitrary original model or every architecture named in the schema.',
    compatibilityBoundary: 'Distinct from native v2–v6. No automatic interchange, executable model or receiver compatibility follows from a v1 declaration.',
    historicalSourceIds: [], relatedEvidenceIds: [],
    citations: [cite('schemas/moex.schema.json','fad5b9823755ffe9662f8b226c27d285a3a8aafd'),
      cite('docs/BROWSER-WORKBENCH.md','7d22565825c77030b670e31e19498d96b4cab8f9')],
  },
  {
    id: 'native-v2', label: 'Native MOEX v2', version: 2, family: 'Native',
    representation: 'Scoped original/exact derivative expert archives; separately supported standalone tensor interchange.',
    sourceInterface: 'Known compatible profile definitions describe physical roles, stored orientation and numeric representation. Original-source profiles and the existing narrow bound workspace differ from archive-only profiles.',
    provenanceBoundary: 'Archive integrity, source attestation and separately witnessed binding are distinct. A standalone header, matching digest or same apparent width does not establish a shared basis.',
    compatibilityBoundary: 'Only previous explicitly witnessed narrow source or same-basis cases are documented. The OLMoE archive-only contract stays archive-only; this reference never issues a binding or transfer authority.',
    historicalSourceIds: [OLMOE, GRANITE], relatedEvidenceIds: ['olmoeNatural','olmoeMatched'],
    citations: [cite('studio-native/README.md','0dbb254ecbb25e342f302a8b1c1ca20043224395'),
      cite('studio-native/docs/EXPERT-INTERCHANGE.md','e6e2f2a4abd199e33b94ddcedf51953e3caab0f5'),
      cite('studio-native/docs/GRANITE-EXPERT-EXPORT.md','e6bc84d15d8ad1b7f8d78041f674bfeb25ec9e1e'),
      cite('studio-native/docs/OLMOE-SHARD-EXPORT.md','1516dcb2d4ac63c11f434fcdcd9d5c1c64e33f9d')],
  },
  {
    id: 'native-v3', label: 'Native MOEX v3', version: 3, family: 'Native',
    representation: 'Declared fixed cropped coordinate operator, a derived mathematical artifact.',
    sourceInterface: 'Explicit original/source geometry and a declared derived SwiGLU operator; stored shape or chosen coordinates do not establish learned correspondence.',
    provenanceBoundary: 'Internal archive consistency differs from independent replay against both documented original source/reference archives.',
    compatibilityBoundary: 'Not a v2 expert, not a target binding, and not evidence of useful target behavior. An exact declared coordinate map cannot stand in for transferable knowledge.',
    historicalSourceIds: [OLMOE], relatedEvidenceIds: [],
    citations: [cite('studio-native/docs/DERIVED-EXPERT.md','b8be2ae3ca5db792f9a6720b2ed6dca1503f856d')],
  },
  {
    id: 'native-v4', label: 'Native MOEX v4', version: 4, family: 'Native',
    representation: 'Pinned Kimi selected latent expert source profile.',
    sourceInterface: 'Original isolated SiTU-GLU latent operator; surrounding residual adapters and router are not contained in this source-only representation.',
    provenanceBoundary: 'Bounded original publisher-range and profile evidence; not authentication of the entire Kimi checkpoint.',
    compatibilityBoundary: 'The isolated latent capture is not an ordinary receiver SwiGLU expert, nor a compatible full residual or routed operation. No target authority.',
    historicalSourceIds: [KIMI], relatedEvidenceIds: ['kimiBudget1024','kimiQwen2048'],
    citations: [cite('studio-native/docs/KIMI-MOEX-V4.md','b408926055417ab1e652e1b9e3a807154606e027')],
  },
  {
    id: 'native-v5', label: 'Native MOEX v5', version: 5, family: 'Native',
    representation: 'Full original inner Kimi source operator with a declared external coordinate interface.',
    sourceInterface: 'All original latent and intermediate dimensions retained; external geometry is a declared interface, not a narrower learned inner expert or standard SwiGLU.',
    provenanceBoundary: 'Standalone integrity and reconstructed source-parent replay are explicitly different. Matching checksums do not alone establish the gathered adapter provenance.',
    compatibilityBoundary: 'Declared external coordinates do not establish a common hidden representation, arbitrary execution compatibility or useful routing acceptance.',
    historicalSourceIds: [KIMI], relatedEvidenceIds: ['kimiMatchedLiteral'],
    citations: [cite('studio-native/docs/KIMI-MOEX-V5.md','0a5f797c9d5eb1340330a5030324dee7d51e1b19')],
  },
  {
    id: 'native-v6', label: 'Native MOEX v6', version: 6, family: 'Native',
    representation: 'Pinned two-slot original Kimi source-only mathematical composition.',
    sourceInterface: 'Both original latent/intermediate dimensions retained; a common post-aggregate normalization belongs to the composition, not independent normalized outputs.',
    provenanceBoundary: 'Original-parent replay differs from self-contained archive integrity; bounded original selected source ranges are not a verified whole donor.',
    compatibilityBoundary: 'Source-only composition, not actual token routing, full inference, a smaller executable receiver expert or a compatible target checkpoint.',
    historicalSourceIds: [KIMI], relatedEvidenceIds: ['kimiV6'],
    citations: [cite('studio-native/docs/KIMI-MOEX-V6.md','7b81962f071c37f81032461f792936ea6e4aa600')],
  },
];

export interface MoexEvidenceBoundary {
  readonly label: string;
  readonly status: string;
  readonly explanation: string;
}
export interface MoexReferenceView {
  readonly representation: MoexRepresentationReference | null;
  readonly source: EvidenceModelProfile | null;
  readonly receiver: EvidenceModelProfile | null;
  readonly representationState: 'documented' | 'unknown';
  readonly sourceState: 'historically-referenced' | 'not-established';
  readonly receiverState: 'not-established' | 'no-receiver';
  readonly relatedEvidenceIds: readonly ExpertEvidenceId[];
  readonly evidenceBoundaries: readonly MoexEvidenceBoundary[];
}
const model = (id: string | null) => EXPERT_EVIDENCE_MODELS.find(x => x.id === id) ?? null;

/**
 * Read-only classification of known reference labels. This is not an archive parser.
 * No possible input authorizes transfer, editing, routing or an operative binding.
 */
export function inspectMoexContractReference(referenceId: string, sourceId: string, receiverId: string | null): MoexReferenceView {
  const representation = MOEX_REPRESENTATION_REFERENCES.find(x => x.id === referenceId) ?? null;
  const source = model(sourceId), receiver = model(receiverId);
  const referenced = !!representation && !!source && representation.historicalSourceIds.includes(source.id);
  const paired = inspectExpertEvidence(sourceId, receiverId);
  const relatedEvidenceIds = referenced && representation && paired.state === 'recorded'
    ? paired.studies.filter(study => representation.relatedEvidenceIds.includes(study.id)).map(study => study.id)
    : [];
  const evidenceBoundaries: readonly MoexEvidenceBoundary[] = [
    { label:'Representation contract', status: representation ? 'Documented reference' : 'Unknown',
      explanation: representation ? 'The selected reference describes a historical version, not a file verification.' : 'No version or format inferred.' },
    { label:'Source identity', status: referenced ? 'Historical reference only' : 'Not established',
      explanation: 'An exact publisher identity or historical scope is not authentication of a current file, missing weights or arbitrary source.' },
    { label:'Physical payload integrity', status:'Not checked',
      explanation:'This reference accepts no files or payloads. Claimed roles and byte integrity would be separate evidence.' },
    { label:'Source provenance or derivation replay', status:'Not checked',
      explanation:'Independent original-source provenance is distinct from a self-contained archive declaration or integrity check.' },
    { label:'Operator and interface correspondence', status:'Not established',
      explanation:'Representation, physical roles, activation, normalization, external and internal coordinates, and routing context must be understood separately. Shape alone does not prove behavior.' },
    { label:'Receiver execution compatibility', status:receiverId === null ? 'No receiver' : 'Not established',
      explanation:'No actual receiver runtime is exercised. No ordinary model, target binding or executable operator is produced here.' },
    { label:'Independent downstream usefulness', status:relatedEvidenceIds.length ? 'Related archived observations only' : 'No related evidence established',
      explanation:'Historical observations are scoped diagnostics, including adverse and inconclusive outcomes. No universal or useful acceptance claim.' },
    { label:'Source and distribution rights', status:'Not established',
      explanation:'Representation and mathematical evidence do not grant rights to distribute original or derived model material.' },
  ];
  return {
    representation, source, receiver,
    representationState: representation ? 'documented' : 'unknown',
    sourceState: referenced ? 'historically-referenced' : 'not-established',
    receiverState: receiverId === null ? 'no-receiver' : 'not-established',
    relatedEvidenceIds, evidenceBoundaries,
  };
}
