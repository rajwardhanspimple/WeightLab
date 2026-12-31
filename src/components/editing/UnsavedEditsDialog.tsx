import { AlertTriangle } from 'lucide-react';
import { formatUnsavedEditSummary, UnsavedEditSummary } from '../../core/editing/unsavedEdits';
import { ModalDialog } from '../ui/ModalDialog';
import { ActionButton } from '../ui';

interface UnsavedEditsDialogProps {
  isOpen: boolean;
  actionDescription: string;
  summary: UnsavedEditSummary;
  onCancel: () => void;
  onExportFirst: () => void;
  onDiscardAndContinue: () => void;
}

export function UnsavedEditsDialog({
  isOpen,
  actionDescription,
  summary,
  onCancel,
  onExportFirst,
  onDiscardAndContinue,
}: UnsavedEditsDialogProps) {
  return (
    <ModalDialog
      isOpen={isOpen}
      onClose={onCancel}
      ariaLabelledBy="unsaved-edits-title"
      ariaDescribedBy="unsaved-edits-desc"
      testId="unsaved-edits-dialog"
    >
      <div className="max-w-[min(440px,92vw)] p-5 rounded-xl border border-[#334155] bg-[#0E131D] text-[#E2E8F0] space-y-4">
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-[#F59E0B] shrink-0 mt-0.5" aria-hidden="true" />
          <div className="space-y-1.5 min-w-0">
            <h2 id="unsaved-edits-title" className="text-sm font-semibold text-[#F8FAFC]">
              Unsaved edits will be discarded
            </h2>
            <p id="unsaved-edits-desc" className="text-xs text-[#CBD5E1] leading-relaxed">
              You have <strong className="text-[#F8FAFC] font-mono">{formatUnsavedEditSummary(summary)}</strong>.
              Continuing to {actionDescription} will discard unexported changes.
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center justify-end gap-2">
          <ActionButton data-testid="unsaved-edits-cancel" onClick={onCancel}>
            Cancel
          </ActionButton>
          <ActionButton
            data-testid="unsaved-edits-export"
            onClick={onExportFirst}
            className="bg-[#06B6D4] hover:bg-[#22D3EE] border-transparent text-[#07090E] font-semibold"
          >
            Export first
          </ActionButton>
          <ActionButton variant="danger" data-testid="unsaved-edits-discard" onClick={onDiscardAndContinue}>
            Discard and continue
          </ActionButton>
        </div>
      </div>
    </ModalDialog>
  );
}
