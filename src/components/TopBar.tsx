import { Download, Monitor } from 'lucide-react';
import { useRef } from 'react';
import { WorkspaceTab } from '../state/useWeightLabStore';

interface TopBarProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  onOpenExport: () => void;
  editCount: number;
  readOnlyAtlas?:boolean;
}

const NAV_ITEMS: { id: WorkspaceTab; label: string }[] = [
  { id: 'studio', label: 'Studio' },
  { id: 'moe', label: 'MoE 3D' },
  { id: 'gradients', label: 'Gradients' },
  { id: 'ablation', label: 'Ablation' },
  { id: 'diff', label: 'Diff & Merge' },
  { id: 'metadata', label: 'Metadata & Ledger' },
];

export function TopBar({ activeTab, onSelectTab, onOpenExport, editCount,readOnlyAtlas=false }: TopBarProps) {
  const guide=useRef<HTMLDialogElement>(null);
  return (
    <header className="h-13 shrink-0 bg-[#0E131D] border-b border-[#1E293B] px-2.5 sm:px-3.5 min-[1180px]:px-5 flex items-center justify-between gap-2 sm:gap-3 min-[1180px]:gap-8">
      {/* Zone 1: Single-element display wordmark */}
      <a
        href="#studio"
        onClick={(e) => {
          e.preventDefault();
          onSelectTab('studio');
        }}
        className="text-base font-bold tracking-tight text-[#F8FAFC] whitespace-nowrap shrink-0"
        style={{ fontFamily: 'var(--font-display)' }}
      >
        WeightLab
      </a>

      {/* Zone 2: 5 clean single-line workspace navigation links */}
      <nav aria-label="Workspace views" className="hidden min-[1180px]:flex min-w-0 flex-1 justify-center items-center gap-4">
        {NAV_ITEMS.map((item) => {
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              data-testid={`nav-tab-${item.id}`}
              onClick={() => onSelectTab(item.id)}
              aria-current={isActive ? 'page' : undefined}
              className={`relative py-3.5 text-sm font-medium transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
                isActive ? 'text-[#F8FAFC]' : 'text-[#94A3B8] hover:text-[#E2E8F0]'
              }`}
            >
              <span>{item.label}</span>
              {item.id === 'metadata' && editCount > 0 && (
                <span className="ml-1.5 font-mono tabular-nums text-xs text-[#F59E0B]">
                  ({editCount})
                </span>
              )}
              {isActive && (
                <span
                  aria-hidden="true"
                  className="absolute left-0 right-0 bottom-0 h-[2px] bg-[#06B6D4]"
                />
              )}
            </button>
          );
        })}
      </nav>

      {/* A real labeled selection control, rather than hidden horizontally clipped tabs. */}
      <label className="min-[1180px]:hidden min-w-0 flex-1 flex items-center gap-1.5 max-w-[280px]">
        <span className="hidden sm:inline text-[10px] tracking-wider uppercase text-slate-400">Workspace</span>
        <select aria-label="Workspace views" data-testid="compact-workspace-select" value={activeTab} onChange={e=>onSelectTab(e.target.value as WorkspaceTab)} className="min-w-0 w-full px-2 py-2 rounded-md border border-[#475569] bg-[#141B29] text-sm text-slate-100 focus:outline-2 focus:outline-[#06B6D4]">
          {NAV_ITEMS.map(item=><option key={item.id} value={item.id}>{item.label}{item.id==='metadata'&&editCount>0?' ('+editCount+')':''}</option>)}
        </select>
      </label>
      {/* Zone 3: Single primary action button */}
      <div className="shrink-0 flex items-center gap-2">
        <button type="button" data-testid="native-handoff" onClick={()=>guide.current?.showModal()} className="inline-flex items-center gap-2 px-3 py-2 rounded-md border border-[#334155] text-xs text-[#E2E8F0] hover:border-[#06B6D4]" title="Native Studio and local hand-off" aria-label="Native Studio and local hand-off"><Monitor className="w-4 h-4" aria-hidden="true"/><span className="hidden min-[640px]:inline">Native Studio</span></button>
        {readOnlyAtlas?<span data-testid="readonly-atlas-status" className="text-xs px-3 py-2 rounded-md border border-slate-600 text-slate-300 whitespace-nowrap">Read-only atlas</span>:<button
          type="button"
          data-testid="btn-open-export"
          onClick={onOpenExport}
          aria-label="Export & Verify" title="Export & Verify"
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-[#07090E] bg-[#06B6D4] hover:bg-[#22D3EE] rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5" aria-hidden="true" />
          <span className="hidden min-[640px]:inline">Export &amp; Verify</span>
        </button>}
      </div>
      <dialog ref={guide} aria-label="Native Studio and local file hand-off" className="m-auto max-w-[min(440px,92vw)] p-5 backdrop:bg-black/60 rounded-xl border border-[#334155] bg-[#0E131D] text-[#E2E8F0]"><h2 className="text-lg font-semibold mb-3">One repository, two native and browser tools</h2><p className="text-sm mb-3">This is the browser tensor workbench. The C++/Qt Studio is a separate offline Windows and Linux executable, built from the same WeightLab repository. It does not need this server or Bun.</p><ol className="text-sm list-decimal pl-5 space-y-2"><li>From the repository root, run <code>bun run native:configure</code>, <code>bun run native:build</code>, then <code>bun run native:launch</code>. Or use the private native package.</li>{readOnlyAtlas?<li>This read-only atlas supplies descriptor receipts only. It does not grant a binary write, edit, or export workflow.</li>:<li>For the existing supported local file exchange workflow, see the repository guide and its explicit verification limits. Originals remain separate.</li>}<li>Ordinary native stored-tensor inspection does not need a binding. Expert-bound export/staging requires its own verified native contract. Browser MOEX v1 and native v2–v6 have different contracts and are not silently interchangeable.</li></ol><form method="dialog" className="mt-4 flex justify-end"><button autoFocus className="px-3 py-2 rounded bg-[#06B6D4] text-[#07090E] font-medium">Close</button></form></dialog>
    </header>
  );
}
