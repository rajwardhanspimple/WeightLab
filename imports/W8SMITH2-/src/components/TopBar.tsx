import { Download } from 'lucide-react';
import { WorkspaceTab } from '../state/useWeightLabStore';

interface TopBarProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  onOpenExport: () => void;
  editCount: number;
}

const NAV_ITEMS: { id: WorkspaceTab; label: string }[] = [
  { id: 'studio', label: 'Studio' },
  { id: 'moe', label: 'MoE 3D' },
  { id: 'gradients', label: 'Gradients' },
  { id: 'ablation', label: 'Ablation' },
  { id: 'diff', label: 'Diff & Merge' },
  { id: 'metadata', label: 'Metadata & Ledger' },
];

export function TopBar({ activeTab, onSelectTab, onOpenExport, editCount }: TopBarProps) {
  return (
    <header className="h-13 shrink-0 bg-[#0E131D] border-b border-[#1E293B] px-5 flex items-center justify-between gap-8">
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
      <nav aria-label="Workspace views" className="flex items-center gap-6 overflow-x-auto no-scrollbar">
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

      {/* Zone 3: Single primary action button */}
      <div className="shrink-0">
        <button
          type="button"
          data-testid="btn-open-export"
          onClick={onOpenExport}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-[#07090E] bg-[#06B6D4] hover:bg-[#22D3EE] rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5" aria-hidden="true" />
          <span>Export &amp; Verify</span>
        </button>
      </div>
    </header>
  );
}
