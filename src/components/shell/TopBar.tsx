import { Contrast, Download, Monitor, Upload } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { WorkspaceTab } from '../../state/useWeightLabStore';
import { ModalDialog } from '../ui/ModalDialog';
import { ResponsiveToolbar, ResponsiveToolbarItem } from '../ui/ResponsiveToolbar';

interface TopBarProps {
  onTranslate: () => void;
  onExplore: () => void;
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  onOpenExport: () => void;
  onOpenFiles: (files: FileList) => void;
  editCount: number;
  readOnlyAtlas?: boolean;
  isHighContrast: boolean;
  onToggleContrast: () => void;
}

const NAV_ITEMS: { id: WorkspaceTab; label: string }[] = [
  { id: 'studio', label: 'Studio' },
  { id: 'moe', label: 'MoE 3D' },
  { id: 'gradients', label: 'Gradients' },
  { id: 'ablation', label: 'Ablation' },
  { id: 'diff', label: 'Diff & Merge' },
  { id: 'metadata', label: 'Metadata & Ledger' },
];

export function TopBar({ onExplore, onTranslate,
  activeTab,
  onSelectTab,
  onOpenExport,
  onOpenFiles,
  editCount,
  readOnlyAtlas = false,
  isHighContrast,
  onToggleContrast,
}: TopBarProps) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [guideOpen, setGuideOpen] = useState(false);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const primaryItems = useMemo<ResponsiveToolbarItem[]>(
    () => [
      {
        id: 'translate',
        label: 'Translate expert',
        active: false,
        pinned: false,
        renderInline: () => (
          <button
            type="button"
            data-testid="nav-action-translate"
            onClick={onTranslate}
            className="relative py-3 text-sm font-medium transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer text-text-muted hover:text-[#E2E8F0]"
          >
            <span>Translate expert</span>
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            data-testid="nav-action-translate"
            onClick={() => {
              onTranslate();
              closeMenu();
            }}
            className="w-full text-left px-2.5 py-2 rounded text-xs font-medium flex items-center justify-between gap-2 transition-colors cursor-pointer text-[#E2E8F0] hover:bg-[#141B29] border border-transparent"
          >
            <span>Translate expert</span>
          </button>
        ),
      },
      ...NAV_ITEMS.map((item): ResponsiveToolbarItem => {
        const isActive = activeTab === item.id;
        return {
          id: item.id,
          label: item.label,
          active: isActive,
          measureKey: item.id === 'metadata' ? `${item.label}:${editCount}` : item.label,
          renderInline: () => (
            <button
              type="button"
              data-testid={`nav-tab-${item.id}`}
              onClick={() => onSelectTab(item.id)}
              aria-current={isActive ? 'page' : undefined}
              className={`relative py-3 text-sm font-medium transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
                isActive ? 'text-[#F8FAFC]' : 'text-text-muted hover:text-[#E2E8F0]'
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
          ),
          renderOverflow: ({ closeMenu }) => (
            <button
              type="button"
              data-testid={`nav-tab-${item.id}`}
              aria-current={isActive ? 'page' : undefined}
              onClick={() => {
                onSelectTab(item.id);
                closeMenu();
              }}
              className={`w-full text-left px-2.5 py-2 rounded text-xs font-medium flex items-center justify-between gap-2 transition-colors cursor-pointer ${
                isActive
                  ? 'bg-[#06B6D4]/18 text-[#22D3EE] border border-[#06B6D4]/40'
                  : 'text-[#E2E8F0] hover:bg-[#141B29] border border-transparent'
              }`}
            >
              <span>{item.label}</span>
              {item.id === 'metadata' && editCount > 0 && (
                <span className="font-mono tabular-nums text-[11px] text-[#F59E0B]">
                  ({editCount})
                </span>
              )}
            </button>
          ),
        };
      }),
    ],
    [activeTab, editCount, onSelectTab, onTranslate],
  );

  const trailingItems = useMemo<ResponsiveToolbarItem[]>(() => {
    const items: ResponsiveToolbarItem[] = [
      {
        id: 'contrast-mode',
        label: 'High Contrast',
        pinned: false,
        measureKey: `contrast:${isHighContrast}`,
        renderInline: () => (
          <button
            type="button"
            data-testid="contrast-mode-toggle"
            aria-pressed={isHighContrast}
            aria-label="Toggle high contrast mode"
            title={isHighContrast ? 'Switch to standard dark contrast' : 'Switch to high contrast mode'}
            onClick={onToggleContrast}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border text-xs font-medium transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
              isHighContrast
                ? 'bg-[#06B6D4]/20 border-[#22D3EE] text-[#F8FAFC] hover:bg-[#06B6D4]/30'
                : 'bg-[#141B29] border-control-border text-[#E2E8F0] hover:border-[#06B6D4]'
            }`}
          >
            <Contrast className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>High Contrast</span>
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            data-testid="contrast-mode-toggle"
            aria-pressed={isHighContrast}
            aria-label="Toggle high contrast mode"
            title={isHighContrast ? 'Switch to standard dark contrast' : 'Switch to high contrast mode'}
            onClick={() => {
              onToggleContrast();
              closeMenu();
            }}
            className={`w-full text-left px-2.5 py-2 rounded text-xs font-medium flex items-center justify-between gap-2 cursor-pointer ${
              isHighContrast
                ? 'bg-[#06B6D4]/18 text-[#F8FAFC] border border-[#22D3EE]/50'
                : 'text-[#E2E8F0] hover:bg-[#141B29] border border-transparent'
            }`}
          >
            <span className="inline-flex items-center gap-2">
              <Contrast className="w-3.5 h-3.5 shrink-0 text-text-muted" aria-hidden="true" />
              <span>High Contrast</span>
            </span>
            <span className="text-[10px] font-mono text-text-muted">{isHighContrast ? 'ON' : 'OFF'}</span>
          </button>
        ),
      },
      {
        id: 'native-handoff',
        label: 'Native Studio',
        pinned: false,
        renderInline: () => (
          <button
            type="button"
            aria-label="Native Studio"
            data-testid="native-handoff"
            onClick={() => setGuideOpen(true)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-control-border text-xs text-[#E2E8F0] hover:border-[#06B6D4] whitespace-nowrap cursor-pointer"
            title="Native Studio and local hand-off"
          >
            <Monitor className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>Native Studio</span>
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            aria-label="Native Studio"
            data-testid="native-handoff"
            onClick={() => {
              closeMenu();
              setGuideOpen(true);
            }}
            className="w-full text-left px-2.5 py-2 rounded text-xs text-[#E2E8F0] hover:bg-[#141B29] flex items-center gap-2 cursor-pointer"
            title="Native Studio and local hand-off"
          >
            <Monitor className="w-3.5 h-3.5 shrink-0 text-[#94A3B8]" aria-hidden="true" />
            <span>Native Studio</span>
          </button>
        ),
      },
      {
        id: 'open-files',
        label: 'Open File(s)',
        pinned: false,
        renderInline: () => (
          <button
            type="button"
            aria-label="Open File(s)"
            title="Open model files or shards and their index"
            onClick={() => fileInput.current?.click()}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md border border-control-border bg-[#141B29] text-xs font-medium text-[#E2E8F0] hover:border-[#06B6D4] whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>Open File(s)</span>
          </button>
        ),
        renderOverflow: ({ closeMenu }) => (
          <button
            type="button"
            aria-label="Open File(s)"
            title="Open model files or shards and their index"
            onClick={() => {
              closeMenu();
              fileInput.current?.click();
            }}
            className="w-full text-left px-2.5 py-2 rounded text-xs font-medium text-[#E2E8F0] hover:bg-[#141B29] flex items-center gap-2 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5 shrink-0 text-[#94A3B8]" aria-hidden="true" />
            <span>Open File(s)</span>
          </button>
        ),
      },
      {
        id: 'export-action',
        label: readOnlyAtlas ? 'Read-only atlas' : 'Export & Verify',
        pinned: true,
        measureKey: readOnlyAtlas ? 'readonly' : 'export',
        renderInline: () =>
          readOnlyAtlas ? (
            <span
              data-testid="readonly-atlas-status"
              className="text-xs px-2.5 py-1.5 rounded-md border border-slate-600 text-slate-300 whitespace-nowrap"
            >
              Read-only atlas
            </span>
          ) : (
            <button
              type="button"
              aria-label="Export & Verify"
              title="Export & Verify"
              data-testid="btn-open-export"
              onClick={onOpenExport}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-[#07090E] bg-[#06B6D4] hover:bg-[#22D3EE] rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>Export &amp; Verify</span>
            </button>
          ),
        renderOverflow: ({ closeMenu }) =>
          readOnlyAtlas ? (
            <div
              data-testid="readonly-atlas-status"
              className="w-full px-2.5 py-2 rounded border border-slate-600 text-xs text-slate-300"
            >
              Read-only atlas
            </div>
          ) : (
            <button
              type="button"
              aria-label="Export & Verify"
              title="Export & Verify"
              data-testid="btn-open-export"
              onClick={() => {
                closeMenu();
                onOpenExport();
              }}
              className="w-full text-left px-2.5 py-2 rounded text-xs font-semibold text-[#07090E] bg-[#06B6D4] hover:bg-[#22D3EE] flex items-center gap-2 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>Export &amp; Verify</span>
            </button>
          ),
      },
    ];
    return items;
  }, [isHighContrast, onOpenExport, onToggleContrast, readOnlyAtlas]);

  return (
    <header style={{ minHeight: 52 }} className="relative z-30 shrink-0 bg-[#0E131D] border-b border-border-subtle px-4 py-0.5 flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
      {/* Zone 1: Back to Explore link */}
      <a
        href="#explore"
        aria-label="Back to Explore"
        title="Back to Explore"
        onClick={(e) => {
          e.preventDefault();
          onExplore();
        }}
        className="inline-flex items-center gap-2.5 text-sm font-bold tracking-tight text-[#F8FAFC] whitespace-nowrap shrink-0"
        style={{ fontFamily: 'var(--font-display)' }}
      >
        <i className="wl-symbol" aria-hidden="true" />
        <span>← Explore</span>
      </a>

      <input
        hidden
        ref={fileInput}
        type="file"
        multiple
        accept=".gguf,.safetensors,.json,.onnx,.npy,.wmap,.moex"
        onChange={(event) => {
          const files = event.currentTarget.files;
          if (files?.length) onOpenFiles(files);
          event.currentTarget.value = '';
        }}
      />

      {/* Zone 2 & 3: Priority-plus workspace navigation + secondary/primary actions */}
      <nav aria-label="Workspace views" style={{ minWidth: 160 }} className="flex-1">
        <ResponsiveToolbar
          items={primaryItems}
          trailingItems={trailingItems}
          gap={12}
          popoverPlacement="bottom"
          popoverAlign="right"
          moreLabel="More"
          moreTestId="topbar-more-button"
          popoverTestId="topbar-more-menu"
          className="w-full"
          trailingClassName="gap-2"
        />
      </nav>
      <ModalDialog
        isOpen={guideOpen}
        onClose={() => setGuideOpen(false)}
        ariaLabel="Native Studio and local file hand-off"
        testId="native-studio-dialog"
        initialFocusRef={closeButtonRef}
        backdropClassName="backdrop:bg-black/60"
      >
        <div className="max-w-[min(440px,92vw)] max-h-[calc(100vh-2rem)] overflow-y-auto p-5 rounded-xl border border-[#334155] bg-[#0E131D] text-[#E2E8F0]">
          <h2 className="text-lg font-semibold mb-3">One repository, two native and browser tools</h2>
          <p className="text-sm mb-3">This is the browser tensor workbench. The C++/Qt Studio is a separate offline Windows and Linux executable, built from the same WeightLab repository. It does not need this server or Bun.</p>
          <ol className="text-sm list-decimal pl-5 space-y-2">
            <li>From the repository root, run <code>bun run native:configure</code>, <code>bun run native:build</code>, then <code>bun run native:launch</code>. Or use a native CI preview.</li>
            {readOnlyAtlas ? (
              <li>This read-only atlas supplies descriptor receipts only. It does not grant a binary write, edit, or export workflow.</li>
            ) : (
              <li>For the existing supported local file exchange workflow, see the repository guide and its explicit verification limits. Originals remain separate.</li>
            )}
            <li>Ordinary native stored-tensor inspection does not need a binding. Expert-bound export/staging requires its own verified native contract. Browser MOEX v1 and native v2–v6 have different contracts and are not silently interchangeable.</li>
          </ol>
          <div className="mt-4 flex justify-end">
            <button
              ref={closeButtonRef}
              type="button"
              onClick={() => setGuideOpen(false)}
              className="px-3 py-2 rounded bg-[#06B6D4] text-[#07090E] font-medium cursor-pointer"
            >
              Close
            </button>
          </div>
        </div>
      </ModalDialog>
    </header>
  );
}
