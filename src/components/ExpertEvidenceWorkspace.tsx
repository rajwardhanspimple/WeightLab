import { useState } from 'react';
import { BookOpen, FileCheck2, Info, ShieldAlert, ShieldCheck, Upload } from 'lucide-react';
import {
  EXPERT_EVIDENCE_MODELS, EXPERT_EVIDENCE_PAIRS, inspectExpertEvidence,
  type EvidenceStudy, type ExpertEvidenceView, type EvidenceModelProfile,
} from '../core/expertEvidence';
import { REVIEWED_EXPERT_RECEIPTS } from '../core/expertEvidenceReceipts';
import { parseEvalReceipt, type VerifiedEvalReceipt } from '../core/evalReceipt';
import { MoexContractReference } from './MoexContractReference';

const sourceOnly = '__source_only__';
const selectClass = 'block w-full min-w-0 rounded border border-[#334155] bg-[#0B111B] px-3 py-2 text-xs text-[#F8FAFC] focus-visible:outline focus-visible:outline-2 focus-visible:outline-[#22D3EE]';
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

function SidecarReceiptSection() {
  const [receipt, setReceipt] = useState<VerifiedEvalReceipt | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleFileChange = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      const verified = parseEvalReceipt(text);
      setReceipt(verified);
      setFileName(file.name);
      setError(null);
    } catch (err) {
      setReceipt(null);
      setFileName(file.name);
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <section
      className="min-w-0 space-y-3 rounded-md border border-[#263449] bg-[#101724] p-4"
      data-testid="sidecar-receipt-importer"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="space-y-0.5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-[#F8FAFC]">
            <FileCheck2 className="h-4 w-4 text-[#22D3EE]" aria-hidden="true" />
            Verified sidecar evaluation receipt
          </h3>
          <p className="text-[11px] leading-relaxed text-[#94A3B8]">
            Import a <code className="font-mono text-[#CBD5E1]">weightlab.expert-eval-report.v1</code> JSON receipt emitted by <code className="font-mono text-[#CBD5E1]">scripts/eval-sidecar.py</code>. Verified with the same fail-closed contract as native Studio (<code className="font-mono text-[#CBD5E1]">evidence-core.inc</code>).
          </p>
        </div>
        <div className="flex items-center gap-2">
          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded border border-[#22D3EE]/50 bg-[#164E63]/20 px-3 py-1.5 text-xs font-medium text-[#E0F2FE] hover:border-[#22D3EE]">
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Import receipt JSON</span>
            <input
              type="file"
              accept=".json,application/json"
              className="sr-only"
              data-testid="sidecar-receipt-file-input"
              onChange={handleFileChange}
            />
          </label>
          {receipt && (
            <button
              type="button"
              onClick={() => { setReceipt(null); setFileName(null); setError(null); }}
              className="rounded border border-[#334155] bg-[#0B111B] px-2.5 py-1.5 text-xs text-[#CBD5E1] hover:border-[#64748B]"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {error && (
        <div
          role="alert"
          data-testid="sidecar-receipt-error"
          className="flex items-start gap-2 rounded border border-[#EF4444]/60 bg-[#450A0A]/40 p-3 text-xs text-[#FECACA]"
        >
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#F87171]" aria-hidden="true" />
          <div className="min-w-0 space-y-1">
            <div className="font-semibold text-[#FCA5A5]">
              Receipt rejected{fileName ? ` (${fileName})` : ''}
            </div>
            <p className="break-words font-mono text-[11px]">{error}</p>
          </div>
        </div>
      )}

      {receipt && (() => {
        const identityVerified = receipt.identityAvailable && receipt.identityPassed;
        return (
        <div
          className="space-y-3"
          data-testid={
            identityVerified
              ? 'sidecar-receipt-verified'
              : !receipt.identityAvailable
                ? 'sidecar-receipt-identity-unavailable'
                : 'sidecar-receipt-identity-failed'
          }
        >
          {identityVerified ? (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-[#10B981]/50 bg-[#064E3B]/25 px-3 py-2 text-xs">
              <div className="flex items-center gap-2 font-semibold text-[#A7F3D0]">
                <ShieldCheck className="h-4 w-4 shrink-0 text-[#34D399]" aria-hidden="true" />
                <span>
                  Verified {receipt.format} · {receipt.dataset} ({receipt.runtime})
                </span>
              </div>
              <span className="font-mono text-[11px] text-[#6EE7B7]">
                Identity control: PASS ({receipt.identityGroups} groups)
              </span>
            </div>
          ) : !receipt.identityAvailable ? (
            <div
              role="alert"
              className="space-y-1 rounded border border-[#F59E0B]/60 bg-[#451A03]/40 px-3 py-2.5 text-xs text-[#FDE68A]"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 font-semibold text-[#FCD34D]">
                  <ShieldAlert className="h-4 w-4 shrink-0 text-[#FBBF24]" aria-hidden="true" />
                  <span>
                    Identity Control Skipped/Unavailable · {receipt.format} · {receipt.dataset} ({receipt.runtime})
                  </span>
                </div>
                <span className="font-mono text-[11px] text-[#FDE68A]">
                  Identity control: UNAVAILABLE · contrasts withheld
                </span>
              </div>
              <p className="text-[11px] text-[#FDE68A]/90">
                The identity control arm was skipped or not evaluated independently. Candidate-vs-baseline contrasts and layer telemetry are withheld until an independent identity control passes.
              </p>
            </div>
          ) : (
            <div
              role="alert"
              className="space-y-1 rounded border border-[#EF4444]/60 bg-[#450A0A]/40 px-3 py-2.5 text-xs text-[#FECACA]"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 font-semibold text-[#FCA5A5]">
                  <ShieldAlert className="h-4 w-4 shrink-0 text-[#F87171]" aria-hidden="true" />
                  <span>
                    Identity Control Failed · {receipt.format} · {receipt.dataset} ({receipt.runtime})
                  </span>
                </div>
                <span className="font-mono text-[11px] text-[#FCA5A5]">
                  Identity control: FAIL ({receipt.identityMismatches}/{receipt.identityGroups} mismatches) · contrasts withheld
                </span>
              </div>
              <p className="text-[11px] text-[#FECACA]/90">
                The independent identity control arm diverged from baseline. Candidate-vs-baseline contrasts and layer telemetry are withheld because the evaluation run failed identity verification.
              </p>
            </div>
          )}

          <dl className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded bg-[#080E18] px-3 py-2">
              <dt className="text-[10px] uppercase tracking-wide text-[#94A3B8]">Report SHA-256</dt>
              <dd className="mt-1 truncate font-mono text-[11px] text-[#F8FAFC]" title={receipt.reportFileSha256}>
                {receipt.reportFileSha256.slice(0, 16)}…
              </dd>
            </div>
            <div className="rounded bg-[#080E18] px-3 py-2">
              <dt className="text-[10px] uppercase tracking-wide text-[#94A3B8]">Dataset SHA-256</dt>
              <dd className="mt-1 truncate font-mono text-[11px] text-[#F8FAFC]" title={receipt.inputSha256}>
                {receipt.inputSha256.slice(0, 16)}…
              </dd>
            </div>
            <div className="rounded bg-[#080E18] px-3 py-2">
              <dt className="text-[10px] uppercase tracking-wide text-[#94A3B8]">Uncertainty</dt>
              <dd className="mt-1 font-mono text-[11px] text-[#F8FAFC]">
                {receipt.uncertaintyMethod} ({Math.round(receipt.confidence * 100)}%)
              </dd>
            </div>
            <div className="rounded bg-[#080E18] px-3 py-2">
              <dt className="text-[10px] uppercase tracking-wide text-[#94A3B8]">Layer telemetry</dt>
              <dd className="mt-1 font-mono text-[11px] text-[#F8FAFC]">
                {identityVerified
                  ? `${receipt.layerTelemetry.length} layer${receipt.layerTelemetry.length === 1 ? '' : 's'}`
                  : 'Withheld (identity unverified)'}
              </dd>
            </div>
          </dl>

          {receipt.checkpointProvenance && (
            <div className="rounded border border-[#263449] bg-[#0B111B] p-3 text-[11px] space-y-1.5">
              <div className="font-semibold text-[#CBD5E1]">Verified checkpoint provenance</div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 font-mono text-[#94A3B8]">
                <div className="truncate" title={receipt.checkpointProvenance.baseline.configSha256}>
                  Baseline config: <span className="text-[#E2E8F0]">{receipt.checkpointProvenance.baseline.configSha256.slice(0, 16)}…</span> ({Object.keys(receipt.checkpointProvenance.baseline.shardHashes).length} shards)
                </div>
                <div className="truncate" title={receipt.checkpointProvenance.candidate.configSha256}>
                  Candidate config: <span className="text-[#E2E8F0]">{receipt.checkpointProvenance.candidate.configSha256.slice(0, 16)}…</span> ({Object.keys(receipt.checkpointProvenance.candidate.shardHashes).length} shards)
                </div>
              </div>
            </div>
          )}

          {receipt.slices.map(slice => (
            <div key={slice.name} className="space-y-2 rounded border border-[#263449] bg-[#0B111B] p-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-[#F8FAFC]">Slice: {slice.name}</span>
                <span className="font-mono text-[11px] text-[#94A3B8]">
                  {slice.independentGroups} groups · {slice.scoredTokens.toLocaleString()} scored tokens
                </span>
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {Object.entries(slice.arms).map(([armName, arm]) => (
                  <div key={armName} className="rounded bg-[#080E18] px-3 py-2 text-xs">
                    <div className="font-mono text-[11px] text-[#94A3B8]">{armName}</div>
                    <div className="mt-1 font-mono tabular-nums text-[#F8FAFC]">
                      NLL {arm.meanNll.toFixed(6)} · PPL {arm.perplexity.toFixed(4)}
                    </div>
                  </div>
                ))}
              </div>
              {identityVerified && slice.contrasts.length > 0 && (
                <div className="space-y-1" data-testid="sidecar-slice-contrasts">
                  <div className="text-[11px] font-semibold text-[#CBD5E1]">Paired gains (reference NLL − treatment NLL)</div>
                  {slice.contrasts.map((c, idx) => (
                    <div key={`${c.treatment}-${c.reference}-${idx}`} className="flex flex-wrap items-center justify-between gap-2 rounded bg-[#080E18] px-2.5 py-1.5 text-[11px]">
                      <span className="font-mono text-[#CBD5E1]">{c.treatment} vs {c.reference}</span>
                      <span className="font-mono tabular-nums text-[#F8FAFC]">{signed(c.gain)} nats</span>
                      {c.confidenceInterval ? (
                        <span className="font-mono tabular-nums text-[#94A3B8]">
                          [{signed(c.confidenceInterval[0])}, {signed(c.confidenceInterval[1])}]
                        </span>
                      ) : c.limitation ? (
                        <span className="font-mono text-[#FBBF24]">
                          CI withheld: {c.limitation}
                        </span>
                      ) : null}
                    </div>
                  ))}
                </div>
              )}
              {!identityVerified && slice.contrasts.length > 0 && (
                <div
                  data-testid="sidecar-contrasts-withheld"
                  className="rounded border border-[#334155] bg-[#080E18] px-2.5 py-1.5 text-[11px] text-[#94A3B8]"
                >
                  Candidate-vs-baseline contrasts withheld: {receipt.identityAvailable ? 'identity control failed' : 'identity control skipped/unavailable'}.
                </div>
              )}
            </div>
          ))}

          {receipt.observedRoutes && (
            <div className="rounded border border-[#263449] bg-[#0B111B] p-3 text-xs space-y-1.5">
              <div className="font-semibold text-[#CBD5E1]">
                Observed routing · Layer {receipt.observedRoutes.layer} · slot {receipt.observedRoutes.targetSlot} ({receipt.observedRoutes.expertCount} experts, top-{receipt.observedRoutes.topK})
              </div>
              <div className="space-y-1 text-[11px] font-mono text-[#94A3B8]">
                {receipt.observedRoutes.slices.map(rs => (
                  <div key={rs.scope} className="flex flex-wrap gap-3">
                    <span className="text-[#E2E8F0]">{rs.scope}</span>
                    <span>{rs.routePositions.toLocaleString()} positions</span>
                    {Object.entries(rs.arms).map(([arm, m]) => (
                      <span key={arm}>
                        {arm}: occ {(m.targetTokenOccupancy * 100).toFixed(1)}%
                        {m.normalizedLoadEntropy !== null ? ` · H=${m.normalizedLoadEntropy.toFixed(3)}` : ''}
                      </span>
                    ))}
                  </div>
                ))}
              </div>
            </div>
          )}

          {identityVerified && receipt.layerTelemetry.length > 0 && (
            <details className="rounded border border-[#263449] bg-[#0B111B] p-3 text-xs">
              <summary className="cursor-pointer font-semibold text-[#CBD5E1]">
                Per-layer telemetry summary ({receipt.layerTelemetry.length} layers)
              </summary>
              <div className="mt-2 max-h-48 overflow-auto space-y-1 font-mono text-[11px]">
                {receipt.layerTelemetry.map(lt => (
                  <div key={lt.layerIndex} className="flex flex-wrap items-center justify-between gap-2 rounded bg-[#080E18] px-2.5 py-1">
                    <span className="text-[#E2E8F0]">Layer {lt.layerIndex}</span>
                    <span className="text-[#94A3B8]">{lt.routedTokens.toLocaleString()} tokens · {lt.expertCount} experts</span>
                    <span className="text-[#CBD5E1]">
                      KL {lt.activationSummary.meanKlDivergence.toFixed(5)} · cos {lt.activationSummary.meanCosineSimilarity.toFixed(4)}
                    </span>
                  </div>
                ))}
              </div>
            </details>
          )}
        </div>
        );
      })()}
    </section>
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
      <SidecarReceiptSection />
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
              className={`min-w-0 rounded border px-3 py-2 text-left text-[11px] break-words focus-visible:outline focus-visible:outline-2 focus-visible:outline-[#22D3EE] ${selected ? 'border-[#22D3EE]/60 bg-[#164E63]/20 text-[#F8FAFC]' : 'border-[#334155] bg-[#0B111B] text-[#CBD5E1] hover:border-[#64748B]'}`}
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
