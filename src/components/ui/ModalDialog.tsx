import React, { useEffect, useRef, useState } from 'react';
import { prefersReducedMotion } from '../../core/visualization/cameraTween';

const FOCUSABLE_SELECTOR = [
  'a[href]',
  'area[href]',
  'button:not([disabled])',
  'input:not([disabled]):not([type="hidden"])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  'iframe',
  'object',
  'embed',
  '[contenteditable]:not([contenteditable="false"])',
  '[tabindex]:not([tabindex="-1"])',
].join(', ');

export function getFocusableElements(container: HTMLElement): HTMLElement[] {
  const candidates = Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR));
  return candidates.filter((el) => {
    if (el.hasAttribute('disabled') || el.getAttribute('aria-disabled') === 'true') {
      return false;
    }
    if (el.closest('[hidden], [inert], [aria-hidden="true"]')) {
      return false;
    }
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') {
      return false;
    }
    return el.getClientRects().length > 0;
  });
}

export interface ModalDialogProps {
  isOpen: boolean;
  onClose: () => void;
  ariaLabel?: string;
  ariaLabelledBy?: string;
  ariaDescribedBy?: string;
  initialFocusRef?: React.RefObject<HTMLElement | null>;
  returnFocusRef?: React.RefObject<HTMLElement | null>;
  testId?: string;
  className?: string;
  backdropClassName?: string;
  children: React.ReactNode;
}

export function ModalDialog({
  isOpen,
  onClose,
  ariaLabel,
  ariaLabelledBy,
  ariaDescribedBy,
  initialFocusRef,
  returnFocusRef,
  testId,
  className = '',
  backdropClassName = 'backdrop:bg-[#07090E]/80',
  children,
}: ModalDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const onCloseRef = useRef(onClose);
  const initialFocusRefLatest = useRef(initialFocusRef);
  const returnFocusRefLatest = useRef(returnFocusRef);
  const triggerRef = useRef<HTMLElement | null>(null);
  const wasOpenRef = useRef(false);
  const [rendered, setRendered] = useState(isOpen);
  const [closing, setClosing] = useState(false);

  onCloseRef.current = onClose;
  initialFocusRefLatest.current = initialFocusRef;
  returnFocusRefLatest.current = returnFocusRef;

  useEffect(() => {
    if (isOpen) {
      setRendered(true);
      setClosing(false);
    } else if (rendered) {
      if (prefersReducedMotion()) {
        setRendered(false);
        setClosing(false);
      } else {
        setClosing(true);
        const timer = window.setTimeout(() => {
          setRendered(false);
          setClosing(false);
        }, 150);
        return () => window.clearTimeout(timer);
      }
    }
  }, [isOpen, rendered]);

  useEffect(() => {
    if (!rendered) return;
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (!dialog.open) {
      triggerRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      wasOpenRef.current = true;
      dialog.showModal();
    }

    if (isOpen) {
      const explicitTarget = initialFocusRefLatest.current?.current ?? null;
      if (explicitTarget && dialog.contains(explicitTarget)) {
        explicitTarget.focus();
      } else {
        const focusables = getFocusableElements(dialog);
        if (focusables.length > 0) {
          focusables[0].focus();
        } else {
          dialog.focus();
        }
      }
    }

    const handleCancel = (e: Event) => {
      e.preventDefault();
      if (!closing) onCloseRef.current();
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Tab') return;
      const focusables = getFocusableElements(dialog);
      if (focusables.length === 0) {
        e.preventDefault();
        dialog.focus();
        return;
      }
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const active = document.activeElement as HTMLElement | null;

      if (e.shiftKey) {
        if (!active || active === first || active === dialog || !dialog.contains(active)) {
          e.preventDefault();
          last.focus();
        }
      } else if (!active || active === last || !dialog.contains(active)) {
        e.preventDefault();
        first.focus();
      }
    };

    dialog.addEventListener('cancel', handleCancel);
    dialog.addEventListener('keydown', handleKeyDown);

    return () => {
      dialog.removeEventListener('cancel', handleCancel);
      dialog.removeEventListener('keydown', handleKeyDown);
    };
  }, [rendered, isOpen, closing]);

  useEffect(() => {
    if (rendered) return;
    if (wasOpenRef.current) {
      wasOpenRef.current = false;
      const restoreTarget = returnFocusRefLatest.current?.current ?? triggerRef.current;
      triggerRef.current = null;
      if (restoreTarget && restoreTarget.isConnected) {
        restoreTarget.focus();
      }
    }
  }, [rendered]);

  useEffect(() => {
    return () => {
      const dialog = dialogRef.current;
      if (dialog?.open) {
        dialog.close();
      }
      if (wasOpenRef.current) {
        wasOpenRef.current = false;
        const restoreTarget = returnFocusRefLatest.current?.current ?? triggerRef.current;
        triggerRef.current = null;
        if (restoreTarget && restoreTarget.isConnected) {
          restoreTarget.focus();
        }
      }
    };
  }, []);

  if (!rendered) return null;

  return (
    <dialog
      ref={dialogRef}
      tabIndex={-1}
      aria-label={ariaLabel}
      aria-labelledby={ariaLabelledBy}
      aria-describedby={ariaDescribedBy}
      data-testid={testId}
      data-state={closing ? 'closing' : 'open'}
      onClick={(e) => {
        if (!closing && e.target === dialogRef.current) {
          onCloseRef.current();
        }
      }}
      className={`wl-modal-dialog m-auto p-0 bg-transparent border-0 text-inherit max-w-[calc(100vw-2rem)] max-h-[calc(100vh-2rem)] overflow-visible focus:outline-none ${backdropClassName} ${className}`.trim()}
    >
      {children}
    </dialog>
  );
}
