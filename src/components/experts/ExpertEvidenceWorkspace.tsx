import { useState } from 'react';
import { BookOpen, Info } from 'lucide-react';
import {
  EXPERT_EVIDENCE_MODELS, EXPERT_EVIDENCE_PAIRS, inspectExpertEvidence,
  type EvidenceStudy, type ExpertEvidenceView, type EvidenceModelProfile,
} from '../../core/evidence/expertEvidence';
import { REVIEWED_EXPERT_RECEIPTS } from '../../core/evidence/expertEvidenceReceipts';
import { MoexContractReference } from './MoexContractReference';

const sourceOnly = '__source_only__';
const selectClass = 'block w-full min-w-0 rounded border border-control-border hover:border-control-border-hover bg-[#0B111B] px-3 py-2 text-xs text-[#F8FAFC] focus-visible:outline focus-visible:outline-2 focus-visible:outline-[#22D3EE]';
const signed = (n: number) => n === 0 ? '0.000000' : `${n > 0 ? '+' : ''}${n.toFixed(6)}`;
const label = (id: string | null) => id === null ? 'Source only' : id.split('/').at(-1) ?? id;

function ModelProfile({ role, model }: { role: string; model: EvidenceModelProfile }) {
  return (
    <div className="min-w-0 basis-[17rem] grow rounded-md border border-[#263449] bg-[#101724] p-3">
      <div className="text-[11px] uppercase tracking-wide text-[#94A3B8]">{role}</div>
      <div className="mt-1 break-all text-sm font-semibold text-[#F8FAFC]">{model.id}</div>
      <div className="break-all font-mono text-[11px] text-[#94A3B8]">{model.revision}</div>
      <p className="mt-2 text-xs leading-relaxed text-[#CBD5E1]">{model.interface}</p>
      <p className="mt-2 text-xs leading-relaxed text-[#FBBF24]">{model.coverage}</p>
      <p className="mt-2 break-all font-mono text-[10px] text-[#94A3B8]">{model.identityDoc}</p>
    </div>
  );
}

function StudyCard({ study }: { study: EvidenceStudy }) {
  const receipt = REVIEWED_EXPERT_RECEIPTS[study.id];
  return (
    <section className="min-w-0 space-y-4 rounded-md border border-[#263449] bg-[#101724] p-4" data-testid={`expert-evidence-${study.id}`}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <h3 className="text-sm font-semibold text-[#F8FAFC]">{study.title}</h3>
        <span className="rounded border border-[#92400E] bg-[#422006]/40 px-2 py-1 text-[11px] font-medium text-[#FCD34D]">{study.scope}</span>
      </div>
      <p className="text-sm leading-relaxed text-[#E2E8F0]">{study.finding}</p>
      <p className="border-l-2 border-[#F59E0B] pl-3 text-xs leading-relaxed text-[#FCD34D]">{study.limitation}</p>
      <dl className="flex flex-wrap gap-2">
        {study.details.map(metric => (
          <div key={metric.label} className="min-w-0 basis-[10rem] grow rounded bg-[#080E18] px-3 py-2">
            <dt className="text-[11px] leading-relaxed text-[#94A3B8]">{metric.label}</dt>
            <dd className="mt-1 break-words font-mono text-sm tabular-nums text-[#F8FAFC]">{metric.value}</dd>
          </div>
        ))}
      </dl>
      {study.contrasts && (
        <div className="space-y-2">
          <h4 className="text-xs font-semibold text-[#CBD5E1]">Recorded paired negative log-loss differences (nats)</h4>
          <p className="text-[11px] leading-relaxed text-[#94A3B8]">Negative is lower loss on measured targets; positive is worse. Values displayed to six decimals. Intervals are the recorded 95% paired article intervals.</p>
          {study.contrasts.map(row => (
            <div key={row.label} className="flex flex-wrap items-start justify-between gap-x-4 gap-y-1 rounded border border-[#263449] bg-[#0B111B] px-3 py-2 text-xs">
              <span className="flex-1 basis-[12rem] text-[#CBD5E1]">{row.label}</span>
              <span className="font-mono tabular-nums text-[#F8FAFC]" title={String(row.delta)}>{signed(row.delta)}</span>
              {row.interval && <span className="break-words font-mono tabular-nums text-[#CBD5E1]" title={row.interval.join(', ')}>[{signed(row.interval[0])}, {signed(row.interval[1])}]</span>}
            </div>
          ))}
        </div>
      )}
      {study.literals && (
        <details className="min-w-0 rounded border border-[#263449] p-3">
          <summary className="cursor-pointer text-xs font-semibold text-[#CBD5E1] focus-visible:outline focus-visible:outline-2 focus-visible:outline-[#22D3EE]">All {study.literals.length} archived literal target rows</summary>
          <p className="mt-2 text-[11px] leading-relaxed text-[#94A3B8]">Recorded loss contrasts only, not a new router evaluation. Negative means lower loss on that target; positive means worse. Rounded to six decimals.</p>
          <div className="mt-3 space-y-2">
            {study.literals.map(row => (
              <div key={`${row.label}:${row.targetId}`} className="min-w-0 rounded bg-[#080E18] p-3 space-y-2">
                <h5 className="text-xs text-[#F8FAFC]">{row.label} · target {row.targetId}</h5>
                <div className="text-[11px] font-mono text-[#CBD5E1]" title={String(row.routerOnly)}>Router-only {signed(row.routerOnly)}</div>
                {([['Prefix', row.prefix], ['Spread', row.spread]] as const).map(([name, values]) => (
                  <div key={name} className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-[#94A3B8]">
                    <span className="font-semibold text-[#CBD5E1]">{name}</span>
                    {values.map((value, index) => (
                      <span key={index} className="font-mono tabular-nums" title={String(value)}>{['Natural', 'Matched intervention', 'Interaction'][index]} <span className="text-[#F8FAFC]">{signed(value)}</span></span>
                    ))}
                  </div>
                ))}
              </div>
            ))}
          </div>
        </details>
      )}
      <div className="min-w-0 border-t border-[#263449] pt-2 text-[11px] text-[#94A3B8]">
        <div className="break-all font-mono">{receipt.path}</div>
        <div className="break-all font-mono">Recorded Git blob: {receipt.gitBlob}</div>
        <div>Selected historical summary fields checked against the pinned receipt by the repository test suite, not a live source verification.</div>
      </div>
    </section>
  );
}

export function ExpertEvidenceReadout({ view }: { view: ExpertEvidenceView }) {
  return (
    <div className="min-w-0 space-y-3" aria-live="polite" data-testid="expert-evidence-readout" data-evidence-state={view.state}>
      <div className="rounded border border-[#334155] bg-[#111827] p-3">
        <div className="font-semibold text-sm text-[#F8FAFC]">{view.state === 'recorded' ? 'Recorded evidence · compatibility not established' : view.state === 'unavailable' ? 'Evidence unavailable' : 'Unknown / not established'}</div>
        <p className="mt-1 text-xs leading-relaxed text-[#CBD5E1]">{view.reason}</p>
      </div>
      <div className="flex flex-wrap gap-2">
        {view.source && <ModelProfile role="Source identity" model={view.source} />}
        {view.receiver && <ModelProfile role="Receiver / reference identity" model={view.receiver} />}
        {view.state === 'recorded' && !view.receiver && <div className="basis-[17rem] grow rounded border border-[#263449] p-3 text-xs text-[#94A3B8]">Source-only record · no receiver.</div>}
      </div>
      {view.studies.map(study => <StudyCard key={study.id} study={study} />)}
    </div>
  );
}

/** Independent read-only evidence workspace: no model or model-operation props. */
export function ExpertEvidenceWorkspace() {
  const [sourceId, setSourceId] = useState('');
  const [receiverId, setReceiverId] = useState('');
  const view = inspectExpertEvidence(sourceId, receiverId === sourceOnly ? null : receiverId);
  return (
    <article className="min-w-0 space-y-4 rounded-md border border-border-subtle bg-[#0E131D] p-4" data-testid="expert-evidence-workspace">
      <header className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-base font-semibold text-[#F8FAFC]"><BookOpen className="h-4 w-4 text-[#22D3EE]" aria-hidden="true" /> Expert translation evidence</h2>
          <span className="rounded border border-[#475569] px-2 py-1 text-[11px] font-mono text-[#CBD5E1]">Read-only · no target operation</span>
        </div>
        <p className="flex gap-2 text-xs leading-relaxed text-[#CBD5E1]"><Info className="mt-0.5 h-4 w-4 shrink-0 text-[#22D3EE]" aria-hidden="true" /> Choose exact historical publisher identities. This view compares saved research evidence; it does not inspect the open model, create approximated weights, modify routing or establish compatibility. “Qwen 3.1 Pro” is not an established identity here: Kimi K3.1 Pro and Qwen3.6 are separate models.</p>
      </header>
      <div className="flex flex-wrap gap-3">
        <label className="block min-w-0 basis-[16rem] grow space-y-1 text-xs text-[#CBD5E1]">
          <span>Source identity</span>
          <select className={selectClass} value={sourceId} onChange={event => setSourceId(event.target.value)}>
            <option value="">Unknown / select exact source</option>
            {EXPERT_EVIDENCE_MODELS.map(model => <option key={model.id} value={model.id}>{model.id}</option>)}
          </select>
        </label>
        <label className="block min-w-0 basis-[16rem] grow space-y-1 text-xs text-[#CBD5E1]">
          <span>Receiver or reference identity</span>
          <select className={selectClass} value={receiverId} onChange={event => setReceiverId(event.target.value)}>
            <option value="">Unknown / select exact receiver</option>
            <option value={sourceOnly}>Source only · no receiver</option>
            {EXPERT_EVIDENCE_MODELS.map(model => <option key={model.id} value={model.id}>{model.id}</option>)}
          </select>
        </label>
      </div>
      <div className="space-y-2">
        <div className="text-xs font-semibold text-[#CBD5E1]">Recorded research comparisons</div>
        <div className="flex flex-wrap gap-2">
          {EXPERT_EVIDENCE_PAIRS.map(pair => {
            const selected = sourceId === pair.source && receiverId === (pair.receiver ?? sourceOnly);
            return <button type="button" key={`${pair.source}:${pair.receiver ?? sourceOnly}`} aria-pressed={selected}
              className={`min-w-0 rounded border px-3 py-2 text-left text-[11px] break-words focus-visible:outline focus-visible:outline-2 focus-visible:outline-[#22D3EE] ${selected ?'border-[#22D3EE]/60 bg-[#164E63]/20 text-[#F8FAFC]' : 'border-control-border bg-[#0B111B] text-[#CBD5E1] hover:border-[#64748B]'}`}
              onClick={() => { setSourceId(pair.source); setReceiverId(pair.receiver ?? sourceOnly); }}>
              {label(pair.source)} → {label(pair.receiver)}
            </button>;
          })}
        </div>
      </div>
      <ExpertEvidenceReadout view={view} />
      <MoexContractReference sourceId={sourceId} receiverId={receiverId === sourceOnly ? null : receiverId} />
    </article>
  );
}
