import { useId, useMemo, useRef } from 'react';
import { Keyboard, X } from 'lucide-react';
import {
  formatShortcutAllLabels,
  getShortcutsByCategory,
} from '../../core/interface/shortcuts';
import { ModalDialog } from '../ui/ModalDialog';

export interface ShortcutHelpModalProps {
  isOpen: boolean;
  onClose: () => void;
  readOnlyLocalMoE?: boolean;
}

export function ShortcutHelpModal({
  isOpen,
  onClose,
  readOnlyLocalMoE = false,
}: ShortcutHelpModalProps) {
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const titleId = useId();
  const groups = useMemo(() => getShortcutsByCategory(), []);

  return (
    <ModalDialog
      isOpen={isOpen}
      onClose={onClose}
      ariaLabelledBy={titleId}
      testId="shortcut-help-dialog"
      initialFocusRef={closeButtonRef}
    >
      <div
        style={{ width: 'min(640px, 92vw)', maxHeight: 'min(600px, 84vh)' }}
        className="flex flex-col rounded-xl border border-[#334155] bg-[#0E131D] text-[#E2E8F0] shadow-2xl overflow-hidden"
      >
        <div className="flex items-center justify-between gap-3 px-5 py-3.5 border-b border-border-subtle bg-[#0B0F17]">
          <div className="flex items-center gap-2.5">
            <Keyboard className="w-4 h-4 text-[#22D3EE]" aria-hidden="true" />
            <h2 id={titleId} className="text-sm font-semibold text-[#F8FAFC]">
              Keyboard Shortcuts
            </h2>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            aria-label="Close keyboard shortcuts"
            data-testid="shortcut-help-close"
            className="p-1.5 rounded text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-[#1E293B] cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-5">
          {readOnlyLocalMoE && (
            <div className="px-3 py-2 rounded-lg bg-[#1D160A] border border-[#F59E0B]/40 text-xs text-[#FDE68A]">
              Read-only local MoE mode is active. Undo, redo, and export shortcuts are disabled.
            </div>
          )}

          {groups.map((group) => (
            <section key={group.category} aria-label={`${group.category} shortcuts`} className="space-y-2">
              <h3 className="text-[11px] font-mono uppercase tracking-wider text-[#22D3EE]">
                {group.category}
              </h3>
              <div className="rounded-lg border border-border-subtle bg-[#0B0F17]">
                {group.items.map((item, idx) => {
                  const labels = formatShortcutAllLabels(item.id);
                  const isBlocked = readOnlyLocalMoE && item.blockedInReadOnlyLocalMoE;
                  return (
                    <div
                      key={item.id}
                      data-testid={`shortcut-row-${item.id}`}
                      style={isBlocked ? { opacity: 0.5 } : undefined}
                      className={`px-3.5 py-2.5 flex items-center justify-between gap-4 ${
                        idx < group.items.length - 1 ? 'border-b border-border-subtle' : ''
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="text-xs font-medium text-[#F8FAFC]">{item.label}</div>
                        <div className="text-[11px] text-text-muted">
                          {item.description} · <span className="text-[#CBD5E1]">{item.scopeLabel}</span>
                        </div>
                      </div>
                      <div className="shrink-0 flex items-center gap-1.5">
                        {labels.map((comboLabel) => (
                          <kbd
                            key={comboLabel}
                            className="px-2 py-0.5 rounded bg-[#07090E] border border-[#334155] text-[11px] font-mono text-[#E2E8F0] whitespace-nowrap"
                          >
                            {comboLabel}
                          </kbd>
                        ))}
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>
          ))}
        </div>

        <div className="px-5 py-2.5 border-t border-border-subtle bg-[#0B0F17] flex items-center justify-between text-[11px] text-text-muted">
          <span>Shortcuts are ignored while typing in inputs, textareas, or select menus.</span>
          <span className="font-mono">Esc to close</span>
        </div>
      </div>
    </ModalDialog>
  );
}
