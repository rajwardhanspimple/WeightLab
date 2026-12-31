import { Contrast, Download, Monitor, Upload } from 'lucide-react';
import { useRef, useState } from 'react';
import { WorkspaceTab } from '../../state/useWeightLabStore';
import { ModalDialog } from '../ui/ModalDialog';

interface TopBarProps {
  onTranslate: () => void;
  onExplore: () => void;
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  onOpenExport: () => void;
  onOpenFiles: (files: FileList) => void;
  editCount: number;
  readOnlyAtlas?:boolean;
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
  return (
    <header className="wl-header h-13 shrink-0 bg-surface border-b border-border-subtle px-5 flex items-center justify-between gap-6">
      <a
        href="#explore"
        aria-label="Back to Explore"
        title="Back to Explore"
        onClick={(e) => {
          e.preventDefault();
          onExplore();
        }}
        className="text-base font-bold tracking-tight text-text-bright whitespace-nowrap shrink-0"
        style={{ fontFamily: 'var(--font-display)' }}
      >
        <i className="wl-symbol" aria-hidden="true" />← Explore
      </a>

      <nav aria-label="Workspace views" className="flex items-center gap-6 overflow-x-auto no-scrollbar">
        <button onClick={onTranslate} className="whitespace-nowrap">Translate expert</button>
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
                isActive ? 'text-text-bright' : 'text-text-muted hover:text-text-primary'
              }`}
            >
              <span>{item.label}</span>
              {item.id === 'metadata' && editCount > 0 && (
                <span className="ml-1.5 font-mono tabular-nums text-xs text-accent-amber">
                  ({editCount})
                </span>
              )}
              {isActive && (
                <span
                  aria-hidden="true"
                  className="absolute left-0 right-0 bottom-0 h-[2px] bg-accent-cyan"
                />
              )}
            </button>
          );
        })}
      </nav>

      <select aria-label="Workspace" className="wl-mobile-nav" value={activeTab}
        onChange={event => event.target.value === "translate" ? onTranslate() : onSelectTab(event.target.value as WorkspaceTab)}>
        <option value="translate">Translate expert</option>
        {NAV_ITEMS.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
      </select>

      {/* Zone 3: Appearance contrast switch, native hand-off, and primary export action */}
      <div className="shrink-0 flex items-center gap-2">
        <button
          type="button"
          data-testid="contrast-mode-toggle"
          aria-pressed={isHighContrast}
          aria-label="Toggle high contrast mode"
          title={isHighContrast ? 'Switch to standard dark contrast' : 'Switch to high contrast mode'}
          onClick={onToggleContrast}
          className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-md border text-xs font-medium transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
            isHighContrast
              ? 'bg-accent-cyan/20 border-accent-cyan-bright text-text-bright hover:bg-accent-cyan/30'
              : 'bg-surface-elevated border-control-border text-text-primary hover:border-accent-cyan'
          }`}
        >
          <Contrast className="w-3.5 h-3.5" aria-hidden="true" />
          <span>High Contrast</span>
        </button>
        <button type="button" aria-label="Native Studio" data-testid="native-handoff" onClick={() => setGuideOpen(true)} className="inline-flex items-center gap-2 px-3 py-2 rounded-md border border-control-border text-xs text-text-primary hover:border-accent-cyan whitespace-nowrap shrink-0 cursor-pointer" title="Native Studio and local hand-off"><Monitor className="w-4 h-4" aria-hidden="true"/><span>Native Studio</span></button>
        <input hidden ref={fileInput} type="file" multiple
          accept=".gguf,.safetensors,.json,.onnx,.npy,.wmap,.moex"
          onChange={event => {
            const files = event.currentTarget.files;
            if (files?.length) onOpenFiles(files);
            event.currentTarget.value = '';
          }} />
        <button type="button" aria-label="Open File(s)" title="Open model files or shards and their index" onClick={() => fileInput.current?.click()}>
          <Upload size={15} aria-hidden="true" /><span>Open File(s)</span>
        </button>
        {readOnlyAtlas?<span data-testid="readonly-atlas-status" className="text-xs px-3 py-2 rounded-md border border-slate-600 text-slate-300 whitespace-nowrap">Read-only atlas</span>:<button
          type="button"
          aria-label="Export & Verify" title="Export & Verify" data-testid="btn-open-export"
          onClick={onOpenExport}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-text-inverse bg-accent-cyan hover:bg-accent-cyan-bright rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5" aria-hidden="true" />
          <span>Export &amp; Verify</span>
        </button>}
      </div>
      <ModalDialog
        isOpen={guideOpen}
        onClose={() => setGuideOpen(false)}
        ariaLabel="Native Studio and local file hand-off"
        testId="native-studio-dialog"
        initialFocusRef={closeButtonRef}
        backdropClassName="backdrop:bg-black/60"
      >
        <div className="max-w-[min(440px,92vw)] max-h-[calc(100vh-2rem)] overflow-y-auto p-5 rounded-xl border border-border-strong bg-surface text-text-primary">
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
              className="px-3 py-2 rounded bg-accent-cyan text-text-inverse font-medium cursor-pointer"
            >
              Close
            </button>
          </div>
        </div>
      </ModalDialog>
    </header>
  );
}
