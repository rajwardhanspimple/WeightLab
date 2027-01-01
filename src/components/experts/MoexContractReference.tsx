import { useState } from 'react';
import { BookOpen } from 'lucide-react';
import { MOEX_REPRESENTATION_REFERENCES, inspectMoexContractReference, type MoexReferenceView } from '../../core/evidence/moexContractReference';
import { EXPERT_EVIDENCE_STUDIES } from '../../core/evidence/expertEvidence';

export function MoexContractReadout({ view }: { view: MoexReferenceView }) {
  const reference = view.representation;
  return (
    <div data-testid="moex-contract-readout" data-representation-state={view.representationState} data-receiver-state={view.receiverState} className="min-w-0 space-y-3" aria-live="polite">
      {!reference ? (
        <div className="rounded border border-border-strong bg-surface p-3 text-xs leading-relaxed text-text-on-tint">
          <div className="font-semibold text-text-bright">Unknown representation</div>
          Choose one documented format reference. No version, selected source or compatibility is inferred.
        </div>
      ) : (
        <>
          <section className="min-w-0 space-y-3 rounded border border-border-strong bg-surface p-3">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <h3 className="text-sm font-semibold text-text-bright">{reference.label} · documented reference</h3>
              <span className="rounded border border-accent-amber/50 bg-surface-amber/40 px-2 py-1 text-[11px] text-accent-amber-soft">Compatibility not established</span>
            </div>
            <dl className="space-y-3 text-xs leading-relaxed text-text-on-tint">
              {([
                ['Representation',reference.representation], ['Source interface',reference.sourceInterface],
                ['Provenance boundary',reference.provenanceBoundary], ['Compatibility boundary',reference.compatibilityBoundary],
              ] as const).map(([name, text]) => (
                <div key={name} className="min-w-0"><dt className="font-semibold text-text-muted">{name}</dt><dd className="mt-0.5 break-words">{text}</dd></div>
              ))}
            </dl>
            <div className="flex flex-wrap gap-2 border-t border-border-strong pt-3">
              <div className="min-w-0 basis-[14rem] grow rounded bg-obsidian p-2 text-xs">
                <div className="text-text-muted">Selected source reference</div>
                <div className="mt-1 break-all text-text-bright">{view.source?.id ?? 'Unknown source identity'}</div>
                <div className="mt-1 text-accent-amber-soft">{view.sourceState === 'historically-referenced' ? 'Historical reference only; no file authenticated' : 'Not established for this representation'}</div>
              </div>
              <div className="min-w-0 basis-[14rem] grow rounded bg-obsidian p-2 text-xs">
                <div className="text-text-muted">Selected receiver reference</div>
                <div className="mt-1 break-all text-text-bright">{view.receiver?.id ?? (view.receiverState === 'no-receiver' ? 'No receiver selected (source only)' : 'Unknown receiver identity')}</div>
                <div className="mt-1 text-accent-amber-soft">{view.receiverState === 'no-receiver' ? 'No receiver claim' : 'Receiver execution not established'}</div>
              </div>
            </div>
            {view.relatedEvidenceIds.length > 0 && <div className="text-xs leading-relaxed text-text-on-tint">
              <div className="font-semibold text-text-muted">Related archived observations (not version compatibility)</div>
              <ul className="mt-1 list-disc space-y-1 pl-5">
                {view.relatedEvidenceIds.map(id => <li key={id}>{EXPERT_EVIDENCE_STUDIES.find(study => study.id === id)?.title ?? id}</li>)}
              </ul>
            </div>}
            <div className="border-t border-border-strong pt-2 space-y-2 text-[11px] text-text-muted">
              <div>Document references · current candidate tests check exact Git blob identities:</div>
              {reference.citations.map(citation => <div key={citation.path} className="font-mono break-all">{citation.path}<br />{citation.gitBlob}</div>)}
            </div>
          </section>
          <section className="rounded border border-border-strong bg-surface-deep p-3">
            <h4 className="text-sm font-semibold text-text-bright">Independent evidence boundaries</h4>
            <p className="mt-1 text-[11px] leading-relaxed text-text-muted">A documented format is only one boundary. None of the other requirements is proven or authorized by this reference.</p>
            <dl className="mt-3 space-y-2">
              {view.evidenceBoundaries.map(axis => (
                <div key={axis.label} className="rounded bg-surface p-3 text-xs">
                  <div className="flex flex-wrap justify-between gap-x-3 gap-y-1">
                    <dt className="font-semibold text-text-primary">{axis.label}</dt>
                    <dd className="font-medium text-accent-amber-soft">{axis.status}</dd>
                  </div>
                  <dd className="mt-1 leading-relaxed text-text-muted">{axis.explanation}</dd>
                </div>
              ))}
            </dl>
          </section>
        </>
      )}
    </div>
  );
}

/** Only the evidence viewer's local identity selectors are supplied. No model or operation props. */
export function MoexContractReference({ sourceId, receiverId }: { sourceId: string; receiverId: string | null }) {
  const [referenceId, setReferenceId] = useState('');
  const view = inspectMoexContractReference(referenceId, sourceId, receiverId);
  return (
    <section className="min-w-0 space-y-3 rounded-md border border-border-strong bg-surface-deep p-4" data-testid="moex-contract-reference">
      <header>
        <h3 className="flex gap-2 text-sm font-semibold text-text-bright"><BookOpen className="h-4 w-4 text-accent-cyan-bright" aria-hidden="true" /> MOEX representation and compatibility reference</h3>
        <p className="mt-2 text-xs leading-relaxed text-text-on-tint">Version-neutral research evidence, not a new MOEX archive or converter. No file is opened or written. Different versions and architectures can describe different operators; a known format does not establish an executable receiver.</p>
      </header>
      <label className="block max-w-md space-y-1 text-xs text-text-on-tint">
        <span>Documented representation</span>
        <select value={referenceId} onChange={event => setReferenceId(event.target.value)} className="block w-full min-w-0 rounded border border-control-border hover:border-control-border-hover bg-obsidian px-3 py-2 text-xs text-text-bright focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-cyan-bright">
          <option value="">Unknown / choose archived reference</option>
          {MOEX_REPRESENTATION_REFERENCES.map(reference => <option key={reference.id} value={reference.id}>{reference.label}</option>)}
        </select>
      </label>
      <MoexContractReadout view={view} />
    </section>
  );
}
