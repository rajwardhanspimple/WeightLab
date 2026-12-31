import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { Command, Search, X } from 'lucide-react';
import {
  filterPaletteCommands,
  formatShortcutLabel,
  PaletteCommand,
} from '../../core/interface/shortcuts';
import type { WorkspaceTab } from '../../state/useWeightLabStore';
import { ModalDialog } from '../ui/ModalDialog';

export interface CommandPaletteProps {
  isOpen: boolean;
  onClose: () => void;
  workspaceTab: WorkspaceTab;
  readOnlyLocalMoE: boolean;
  hasModel: boolean;
  isHighContrast: boolean;
  canvasFocus: boolean;
  canUndo: boolean;
  canRedo: boolean;
  onSelectTab: (tab: WorkspaceTab) => void;
  onOpenFiles: () => void;
  onOpenExport: () => void;
  onToggleContrast: () => void;
  onOpenShortcutHelp: () => void;
  onFocusTensorSearch: () => void;
  onToggleCanvasFocus: () => void;
  onToggleExplorer: () => void;
  onToggleInspector: () => void;
  onUndo: () => void;
  onRedo: () => void;
}

export function CommandPalette({
  isOpen,
  onClose,
  workspaceTab,
  readOnlyLocalMoE,
  hasModel,
  isHighContrast,
  canvasFocus,
  canUndo,
  canRedo,
  onSelectTab,
  onOpenFiles,
  onOpenExport,
  onToggleContrast,
  onOpenShortcutHelp,
  onFocusTensorSearch,
  onToggleCanvasFocus,
  onToggleExplorer,
  onToggleInspector,
  onUndo,
  onRedo,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('');
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const listId = useId();
  const titleId = useId();

  const commands = useMemo<PaletteCommand[]>(
    () => [
      {
        id: 'nav-studio',
        label: 'Go to Studio',
        description: 'Open Studio tensor workbench and visualization lenses',
        category: 'Navigation',
        shortcutId: 'workspace-studio',
        keywords: ['workspace', 'workbench', '3d', 'heatmap', 'binary'],
        onExecute: () => onSelectTab('studio'),
      },
      {
        id: 'nav-moe',
        label: 'Go to MoE 3D',
        description: 'Open Mixture of Experts 3D & Cross-Model Binary Transfer workspace',
        category: 'Navigation',
        shortcutId: 'workspace-moe',
        keywords: ['workspace', 'experts', 'router', 'moex'],
        onExecute: () => onSelectTab('moe'),
      },
      {
        id: 'nav-gradients',
        label: 'Go to Gradients',
        description: 'Open Offline Gradients workspace',
        category: 'Navigation',
        shortcutId: 'workspace-gradients',
        keywords: ['workspace', 'grad', 'step', 'learning rate'],
        onExecute: () => onSelectTab('gradients'),
      },
      {
        id: 'nav-ablation',
        label: 'Go to Ablation',
        description: 'Open Attention-Head & Layer Ablation workspace',
        category: 'Navigation',
        shortcutId: 'workspace-ablation',
        keywords: ['workspace', 'attention', 'head', 'layer'],
        onExecute: () => onSelectTab('ablation'),
      },
      {
        id: 'nav-diff',
        label: 'Go to Diff & Merge',
        description: 'Open Two-Model Diff & Merge workspace',
        category: 'Navigation',
        shortcutId: 'workspace-diff',
        keywords: ['workspace', 'compare', 'merge'],
        onExecute: () => onSelectTab('diff'),
      },
      {
        id: 'nav-metadata',
        label: 'Go to Metadata & Ledger',
        description: 'Open Metadata KV Editor & Overlay Journal Ledger',
        category: 'Navigation',
        shortcutId: 'workspace-metadata',
        keywords: ['workspace', 'journal', 'ledger', 'kv'],
        onExecute: () => onSelectTab('metadata'),
      },
      {
        id: 'action-open-files',
        label: 'Open File(s)',
        description: 'Open local SafeTensors, GGUF, ONNX, NPY, WMAP, or MOEX files',
        category: 'Actions',
        shortcutId: 'open-files',
        keywords: ['load', 'checkpoint', 'shard', 'import'],
        onExecute: onOpenFiles,
      },
      {
        id: 'action-export',
        label: 'Export & Verify',
        description: 'Open binary export, SHA-256 verification, and .wmap recorder',
        category: 'Actions',
        shortcutId: 'open-export',
        keywords: ['save', 'download', 'verify', 'sha256'],
        disabled: readOnlyLocalMoE || !hasModel,
        disabledReason: readOnlyLocalMoE
          ? 'Disabled in read-only local MoE mode'
          : 'Load a checkpoint to export',
        onExecute: onOpenExport,
      },
      {
        id: 'action-contrast',
        label: isHighContrast ? 'Switch to Standard Dark Contrast' : 'Switch to High Contrast Mode',
        description: 'Toggle high-contrast interface theme',
        category: 'Actions',
        keywords: ['theme', 'contrast', 'accessibility', 'a11y'],
        onExecute: onToggleContrast,
      },
      {
        id: 'action-shortcut-help',
        label: 'Keyboard Shortcuts Help',
        description: 'View all active keyboard shortcuts and scopes',
        category: 'Actions',
        shortcutId: 'open-shortcut-help',
        keywords: ['help', 'keys', 'bindings', 'reference'],
        onExecute: onOpenShortcutHelp,
      },
      {
        id: 'studio-focus-search',
        label: 'Focus Tensor Search',
        description: 'Jump to the Model Explorer tensor filter input',
        category: 'Studio',
        shortcutId: 'focus-tensor-search',
        keywords: ['find', 'filter', 'search', 'tensor'],
        onExecute: onFocusTensorSearch,
      },
      {
        id: 'studio-canvas-focus',
        label: canvasFocus ? 'Restore Studio Panels' : 'Focus Studio Canvas',
        description: 'Toggle maximized Studio visualization canvas',
        category: 'Studio',
        shortcutId: 'toggle-canvas-focus',
        keywords: ['maximize', 'fullscreen', 'zen', 'canvas'],
        onExecute: () => {
          if (workspaceTab !== 'studio') onSelectTab('studio');
          onToggleCanvasFocus();
        },
      },
      {
        id: 'studio-toggle-explorer',
        label: 'Toggle Model Explorer',
        description: 'Show or hide the left Model Explorer panel',
        category: 'Studio',
        shortcutId: 'toggle-explorer',
        keywords: ['sidebar', 'panel', 'left', 'tree'],
        onExecute: () => {
          if (workspaceTab !== 'studio') onSelectTab('studio');
          onToggleExplorer();
        },
      },
      {
        id: 'studio-toggle-inspector',
        label: 'Toggle Tensor Inspector',
        description: 'Show or hide the right Tensor Inspector panel',
        category: 'Studio',
        shortcutId: 'toggle-inspector',
        keywords: ['sidebar', 'panel', 'right', 'edit'],
        onExecute: () => {
          if (workspaceTab !== 'studio') onSelectTab('studio');
          onToggleInspector();
        },
      },
      {
        id: 'edit-undo',
        label: 'Undo Edit',
        description: 'Revert the most recent tensor or metadata edit',
        category: 'Editing',
        shortcutId: 'undo',
        keywords: ['revert', 'history'],
        disabled: readOnlyLocalMoE || !canUndo,
        disabledReason: readOnlyLocalMoE ? 'Disabled in read-only local MoE mode' : 'No edits to undo',
        onExecute: onUndo,
      },
      {
        id: 'edit-redo',
        label: 'Redo Edit',
        description: 'Re-apply the last undone edit',
        category: 'Editing',
        shortcutId: 'redo',
        keywords: ['history'],
        disabled: readOnlyLocalMoE || !canRedo,
        disabledReason: readOnlyLocalMoE ? 'Disabled in read-only local MoE mode' : 'No edits to redo',
        onExecute: onRedo,
      },
    ],
    [
      workspaceTab,
      readOnlyLocalMoE,
      hasModel,
      isHighContrast,
      canvasFocus,
      canUndo,
      canRedo,
      onSelectTab,
      onOpenFiles,
      onOpenExport,
      onToggleContrast,
      onOpenShortcutHelp,
      onFocusTensorSearch,
      onToggleCanvasFocus,
      onToggleExplorer,
      onToggleInspector,
      onUndo,
      onRedo,
    ],
  );

  useEffect(() => {
    if (isOpen) {
      setQuery('');
      setActiveIndex(0);
    }
  }, [isOpen]);

  const filtered = useMemo(() => filterPaletteCommands(commands, query), [commands, query]);
  const safeIndex = filtered.length > 0 ? Math.max(0, Math.min(activeIndex, filtered.length - 1)) : -1;
  const activeCommand = safeIndex >= 0 ? filtered[safeIndex] : null;

  useEffect(() => {
    setActiveIndex(0);
  }, [query]);

  useEffect(() => {
    if (safeIndex < 0 || !listRef.current) return;
    const itemEl = listRef.current.querySelector<HTMLElement>(`[data-palette-index="${safeIndex}"]`);
    itemEl?.scrollIntoView({ block: 'nearest' });
  }, [safeIndex]);

  const executeCommand = (cmd: PaletteCommand) => {
    if (cmd.disabled) return;
    onClose();
    cmd.onExecute();
  };

  return (
    <ModalDialog
      isOpen={isOpen}
      onClose={onClose}
      ariaLabelledBy={titleId}
      testId="command-palette-dialog"
      initialFocusRef={inputRef}
    >
      <div
        style={{ width: 'min(560px, 92vw)', maxHeight: 'min(520px, 82vh)' }}
        className="flex flex-col rounded-xl border border-[#334155] bg-[#0E131D] text-[#E2E8F0] shadow-2xl overflow-hidden"
      >
        <div className="flex items-center justify-between gap-2 px-4 py-2.5 border-b border-border-subtle bg-[#0B0F17]">
          <div className="flex items-center gap-2">
            <Command className="w-4 h-4 text-[#22D3EE]" aria-hidden="true" />
            <h2 id={titleId} className="text-xs font-semibold tracking-wide uppercase text-[#CBD5E1]">
              Command Palette
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close command palette"
            className="p-1 rounded text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-[#1E293B] cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        <div className="p-3 border-b border-border-subtle bg-[#0E131D]">
          <div className="relative">
            <Search
              className="w-4 h-4 text-text-muted absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              ref={inputRef}
              type="text"
              role="combobox"
              aria-expanded={true}
              aria-controls={listId}
              aria-activedescendant={activeCommand ? `${listId}-${activeCommand.id}` : undefined}
              aria-label="Search commands"
              data-testid="command-palette-input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'ArrowDown') {
                  e.preventDefault();
                  if (filtered.length > 0) {
                    setActiveIndex((i) => (i + 1) % filtered.length);
                  }
                } else if (e.key === 'ArrowUp') {
                  e.preventDefault();
                  if (filtered.length > 0) {
                    setActiveIndex((i) => (i - 1 + filtered.length) % filtered.length);
                  }
                } else if (e.key === 'Home') {
                  e.preventDefault();
                  setActiveIndex(0);
                } else if (e.key === 'End') {
                  e.preventDefault();
                  if (filtered.length > 0) setActiveIndex(filtered.length - 1);
                } else if (e.key === 'Enter') {
                  if (activeCommand && !activeCommand.disabled) {
                    e.preventDefault();
                    executeCommand(activeCommand);
                  }
                }
              }}
              placeholder="Type a command, workspace, or shortcut..."
              className="w-full bg-[#07090E] border border-control-border focus:border-[#06B6D4] rounded-lg pl-8 pr-2.5 py-2 text-sm text-[#F8FAFC] placeholder:text-text-muted focus:outline-none"
            />
          </div>
        </div>

        <div
          ref={listRef}
          id={listId}
          role="listbox"
          aria-label="Available commands"
          data-testid="command-palette-list"
          className="flex-1 overflow-y-auto p-2 space-y-0.5"
        >
          {filtered.length === 0 ? (
            <div className="px-4 py-4 text-center text-xs text-text-muted" data-testid="command-palette-empty">
              No commands match &ldquo;{query}&rdquo;.
            </div>
          ) : (
            filtered.map((cmd, idx) => {
              const isSelected = idx === safeIndex;
              return (
                <button
                  key={cmd.id}
                  id={`${listId}-${cmd.id}`}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  aria-disabled={cmd.disabled || undefined}
                  data-palette-index={idx}
                  data-testid={`command-palette-item-${cmd.id}`}
                  onMouseEnter={() => setActiveIndex(idx)}
                  onClick={() => executeCommand(cmd)}
                  style={cmd.disabled ? { opacity: 0.5, cursor: 'not-allowed' } : undefined}
                  className={`w-full text-left px-3 py-2 rounded-lg flex items-center justify-between gap-3 transition-colors border ${
                    cmd.disabled ? '' : 'cursor-pointer'
                  } ${
                    isSelected
                      ? 'bg-[#06B6D4]/15 text-[#F8FAFC] border-[#06B6D4]/50'
                      : 'border-transparent hover:bg-[#141B29] text-[#E2E8F0]'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-medium truncate">{cmd.label}</span>
                      <span className="text-[10px] font-mono uppercase tracking-wider px-1.5 py-0.5 rounded bg-[#141B29] text-text-muted border border-border-subtle">
                        {cmd.category}
                      </span>
                    </div>
                    <p className="text-[11px] text-text-muted truncate mt-0.5">
                      {cmd.disabled && cmd.disabledReason ? cmd.disabledReason : cmd.description}
                    </p>
                  </div>
                  {cmd.shortcutId && (
                    <kbd className="shrink-0 px-2 py-0.5 rounded bg-[#07090E] border border-[#334155] text-[11px] font-mono text-[#22D3EE]">
                      {formatShortcutLabel(cmd.shortcutId)}
                    </kbd>
                  )}
                </button>
              );
            })
          )}
        </div>

        <div className="px-4 py-2 border-t border-border-subtle bg-[#0B0F17] flex items-center justify-between text-[11px] text-text-muted font-mono">
          <span>↑↓ navigate · Enter run · Esc close</span>
          <span>{formatShortcutLabel('open-command-palette')} to toggle</span>
        </div>
      </div>
    </ModalDialog>
  );
}
