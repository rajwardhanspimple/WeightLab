import { useState } from 'react';
import { BookOpen, Info } from 'lucide-react';
import {
  EXPERT_EVIDENCE_MODELS, EXPERT_EVIDENCE_PAIRS, inspectExpertEvidence,
  type EvidenceStudy, type ExpertEvidenceView, type EvidenceModelProfile,
} from '../../core/evidence/expertEvidence';
import { REVIEWED_EXPERT_RECEIPTS } from '../../core/evidence/expertEvidenceReceipts';
import { MoexContractReference } from './MoexContractReference';

const sourceOnly = '__source_only__';
const selectClass = 'block w-full min-w-0 rounded border border-control-border hover:border-control-border-hover bg-surface-deep px-3 py-2 text-xs text-text-bright focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-cyan-bright';
const signed = (n: number) => n === 0 ? '0.000000' : `${n > 0 ? '+' : ''}${n.toFixed(6)}`;
const label = (id: string | null) => id === null ? 'Source only' : id.split('/').at(-1) ?? id;

function ModelProfile({ role, model }: { role: string; model: EvidenceModelProfile }) {
  return (
    <div className="min-w-0 basis-[17rem] grow rounded-md border border-border-strong bg-surface p-3">
      <div className="text-[11px] uppercase tracking-wide text-text-muted">{role}</div>
      <div className="mt-1 break-all text-sm font-semibold text-text-bright">{model.id}</div>
      <div className="break-all font-mono text-[11px] text-text-muted">{model.revision}</div>
      <p className="mt-2 text-xs leading-relaxed text-text-on-tint">{model.interface}</p>
      <p className="mt-2 text-xs leading-relaxed text-accent-amber">{model.coverage}</p>
      <p className="mt-2 break-all font-mono text-[10px] text-text-muted">{model.identityDoc}</p>
    </div>
  );
}

function StudyCard({ study }: { study: EvidenceStudy }) {
  const receipt = REVIEWED_EXPERT_RECEIPTS[study.id];
  return (
    <section className="min-w-0 space-y-4 rounded-md border border-border-strong bg-surface p-4" data-testid={`expert-evidence-${study.id}`}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <h3 className="text-sm font-semibold text-text-bright">{study.title}</h3>
        <span className="rounded border border-accent-amber/50 bg-surface-amber/40 px-2 py-1 text-[11px] font-medium text-accent-amber-soft">{study.scope}</span>
      </div>
      <p className="text-sm leading-relaxed text-text-primary">{study.finding}</p>
      <p className="border-l-2 border-accent-amber pl-3 text-xs leading-relaxed text-accent-amber-soft">{study.limitation}</p>
      <dl className="flex flex-wrap gap-2">
        {study.details.map(metric => (
          <div key={metric.label} className="min-w-0 basis-[10rem] grow rounded bg-obsidian px-3 py-2">
            <dt className="text-[11px] leading-relaxed text-text-muted">{metric.label}</dt>
            <dd className="mt-1 break-words font-mono text-sm tabular-nums text-text-bright">{metric.value}</dd>
          </div>
        ))}
      </dl>
      {study.contrasts && (
        <div className="space-y-2">
          <h4 className="text-xs font-semibold text-text-on-tint">Recorded paired negative log-loss differences (nats)</h4>
          <p className="text-[11px] leading-relaxed text-text-muted">Negative is lower loss on measured targets; positive is worse. Values displayed to six decimals. Intervals are the recorded 95% paired article intervals.</p>
          {study.contrasts.map(row => (
            <div key={row.label} className="flex flex-wrap items-start justify-between gap-x-4 gap-y-1 rounded border border-border-strong bg-surface-deep px-3 py-2 text-xs">
              <span className="flex-1 basis-[12rem] text-text-on-tint">{row.label}</span>
              <span className="font-mono tabular-nums text-text-bright" title={String(row.delta)}>{signed(row.delta)}</span>
              {row.interval && <span className="break-words font-mono tabular-nums text-text-on-tint" title={row.interval.join(', ')}>[{signed(row.interval[0])}, {signed(row.interval[1])}]</span>}
            </div>
          ))}
        </div>
      )}
      {study.literals && (
        <details className="min-w-0 rounded border border-border-strong p-3">
          <summary className="cursor-pointer text-xs font-semibold text-text-on-tint focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-cyan-bright">All {study.literals.length} archived literal target rows</summary>
          <p className="mt-2 text-[11px] leading-relaxed text-text-muted">Recorded loss contrasts only, not a new router evaluation. Negative means lower loss on that target; positive means worse. Rounded to six decimals.</p>
          <div className="mt-3 space-y-2">
            {study.literals.map(row => (
              <div key={`${row.label}:${row.targetId}`} className="min-w-0 rounded bg-obsidian p-3 space-y-2">
                <h5 className="text-xs text-text-bright">{row.label} · target {row.targetId}</h5>
                <div className="text-[11px] font-mono text-text-on-tint" title={String(row.routerOnly)}>Router-only {signed(row.routerOnly)}</div>
                {([['Prefix', row.prefix], ['Spread', row.spread]] as const).map(([name, values]) => (
                  <div key={name} className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-text-muted">
                    <span className="font-semibold text-text-on-tint">{name}</span>
                    {values.map((value, index) => (
                      <span key={index} className="font-mono tabular-nums" title={String(value)}>{['Natural', 'Matched intervention', 'Interaction'][index]} <span className="text-text-bright">{signed(value)}</span></span>
                    ))}
                  </div>
                ))}
              </div>
            ))}
          </div>
        </details>
      )}
      <div className="min-w-0 border-t border-border-strong pt-2 text-[11px] text-text-muted">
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
      <div className="rounded border border-border-strong bg-surface p-3">
        <div className="font-semibold text-sm text-text-bright">{view.state === 'recorded' ? 'Recorded evidence · compatibility not established' : view.state === 'unavailable' ? 'Evidence unavailable' : 'Unknown / not established'}</div>
        <p className="mt-1 text-xs leading-relaxed text-text-on-tint">{view.reason}</p>
      </div>
      <div className="flex flex-wrap gap-2">
        {view.source && <ModelProfile role="Source identity" model={view.source} />}
        {view.receiver && <ModelProfile role="Receiver / reference identity" model={view.receiver} />}
        {view.state === 'recorded' && !view.receiver && <div className="basis-[17rem] grow rounded border border-border-strong p-3 text-xs text-text-muted">Source-only record · no receiver.</div>}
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
    <article className="min-w-0 space-y-4 rounded-md border border-border-subtle bg-surface p-4" data-testid="expert-evidence-workspace">
      <header className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-base font-semibold text-text-bright"><BookOpen className="h-4 w-4 text-accent-cyan-bright" aria-hidden="true" /> Expert translation evidence</h2>
          <span className="rounded border border-border-strong px-2 py-1 text-[11px] font-mono text-text-on-tint">Read-only · no target operation</span>
        </div>
        <p className="flex gap-2 text-xs leading-relaxed text-text-on-tint"><Info className="mt-0.5 h-4 w-4 shrink-0 text-accent-cyan-bright" aria-hidden="true" /> Choose exact historical publisher identities. This view compares saved research evidence; it does not inspect the open model, create approximated weights, modify routing or establish compatibility. “Qwen 3.1 Pro” is not an established identity here: Kimi K3.1 Pro and Qwen3.6 are separate models.</p>
      </header>
      <div className="flex flex-wrap gap-3">
        <label className="block min-w-0 basis-[16rem] grow space-y-1 text-xs text-text-on-tint">
          <span>Source identity</span>
          <select className={selectClass} value={sourceId} onChange={event => setSourceId(event.target.value)}>
            <option value="">Unknown / select exact source</option>
            {EXPERT_EVIDENCE_MODELS.map(model => <option key={model.id} value={model.id}>{model.id}</option>)}
          </select>
        </label>
        <label className="block min-w-0 basis-[16rem] grow space-y-1 text-xs text-text-on-tint">
          <span>Receiver or reference identity</span>
          <select className={selectClass} value={receiverId} onChange={event => setReceiverId(event.target.value)}>
            <option value="">Unknown / select exact receiver</option>
            <option value={sourceOnly}>Source only · no receiver</option>
            {EXPERT_EVIDENCE_MODELS.map(model => <option key={model.id} value={model.id}>{model.id}</option>)}
          </select>
        </label>
      </div>
      <div className="space-y-2">
        <div className="text-xs font-semibold text-text-on-tint">Recorded research comparisons</div>
        <div className="flex flex-wrap gap-2">
          {EXPERT_EVIDENCE_PAIRS.map(pair => {
            const selected = sourceId === pair.source && receiverId === (pair.receiver ?? sourceOnly);
            return <button type="button" key={`${pair.source}:${pair.receiver ?? sourceOnly}`} aria-pressed={selected}
              className={`min-w-0 rounded border px-3 py-2 text-left text-[11px] break-words focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent-cyan-bright ${selected ?'border-accent-cyan-bright/60 bg-surface-cyan/20 text-text-bright' : 'border-control-border bg-surface-deep text-text-on-tint hover:border-control-border'}`}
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
