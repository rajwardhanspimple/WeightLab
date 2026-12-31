import React, { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { getGlossaryEntry, type GlossaryTermId } from '../../core/interface/glossary';

const POPOVER_EVENT = 'wl-term-popover-open';
const POPOVER_WIDTH = 256;
const VIEWPORT_MARGIN = 8;

export interface TermPopoverProps {
  term: GlossaryTermId;
  /** Optional custom accessible label suffix (defaults to entry.shortLabel). */
  label?: string;
  className?: string;
}

/**
 * Compact, keyboard-accessible inline help popover for technical WeightLab terms.
 * Opens on click or Enter/Space, closes on Escape or outside click, and exposes
 * aria-expanded + aria-describedby for screen readers.
 */
export const TermPopover: React.FC<TermPopoverProps> = ({ term, label, className = '' }) => {
  const entry = getGlossaryEntry(term);
  const popoverId = useId();
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number; above: boolean }>({
    top: 0,
    left: 0,
    above: false,
  });
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);

  const updatePosition = useCallback(() => {
    const btn = triggerRef.current;
    if (!btn || typeof window === 'undefined') return;
    const rect = btn.getBoundingClientRect();
    const estHeight = popoverRef.current?.offsetHeight ?? 110;
    const spaceBelow = window.innerHeight - rect.bottom - VIEWPORT_MARGIN;
    const above = spaceBelow < estHeight + 8 && rect.top > estHeight + VIEWPORT_MARGIN;
    const rawLeft = rect.left + rect.width / 2 - POPOVER_WIDTH / 2;
    const left = Math.max(
      VIEWPORT_MARGIN,
      Math.min(rawLeft, window.innerWidth - POPOVER_WIDTH - VIEWPORT_MARGIN),
    );
    const top = above
      ? Math.max(VIEWPORT_MARGIN, rect.top - estHeight - 6)
      : Math.min(window.innerHeight - estHeight - VIEWPORT_MARGIN, rect.bottom + 6);
    setCoords({ top, left, above });
  }, []);

  const close = useCallback((restoreFocus: boolean) => {
    setOpen(false);
    if (restoreFocus) {
      requestAnimationFrame(() => triggerRef.current?.focus());
    }
  }, []);

  const toggle = useCallback(() => {
    setOpen((prev) => {
      const next = !prev;
      if (next && typeof window !== 'undefined') {
        window.dispatchEvent(new CustomEvent(POPOVER_EVENT, { detail: popoverId }));
      }
      return next;
    });
  }, [popoverId]);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
  }, [open, updatePosition]);

  useEffect(() => {
    if (!open) return;

    const onOtherOpen = (e: Event) => {
      const detail = (e as CustomEvent<string>).detail;
      if (detail !== popoverId) setOpen(false);
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        close(true);
      }
    };

    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (
        target &&
        !triggerRef.current?.contains(target) &&
        !popoverRef.current?.contains(target)
      ) {
        close(false);
      }
    };

    const onScrollOrResize = () => updatePosition();

    window.addEventListener(POPOVER_EVENT, onOtherOpen);
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('resize', onScrollOrResize);
    window.addEventListener('scroll', onScrollOrResize, true);
    return () => {
      window.removeEventListener(POPOVER_EVENT, onOtherOpen);
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('resize', onScrollOrResize);
      window.removeEventListener('scroll', onScrollOrResize, true);
    };
  }, [open, popoverId, close, updatePosition]);

  const accessibleName = `Help: ${label ?? entry.shortLabel}`;

  return (
    <span className={`inline-flex items-center align-middle ${className}`}>
      <button
        ref={triggerRef}
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          toggle();
        }}
        onKeyDown={(e) => {
          if (e.key === 'Escape' && open) {
            e.preventDefault();
            e.stopPropagation();
            close(true);
          }
        }}
        aria-label={accessibleName}
        aria-expanded={open}
        aria-controls={open ? popoverId : undefined}
        aria-describedby={open ? popoverId : undefined}
        data-testid={`term-help-${entry.id}`}
        data-help-term={entry.id}
        title={accessibleName}
        className="pointer-events-auto inline-flex items-center justify-center w-4 h-4 rounded-full border border-control-border bg-surface-elevated text-text-on-tint hover:border-accent-cyan-bright hover:text-accent-cyan-bright hover:bg-surface-cyan text-[10px] font-mono font-bold leading-none transition-colors cursor-pointer shrink-0 focus-visible:outline-2 focus-visible:outline-focus-ring focus-visible:outline-offset-2"
      >
        ?
      </button>
      {open &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            ref={popoverRef}
            id={popoverId}
            role="tooltip"
            data-testid={`term-popover-${entry.id}`}
            style={{
              position: 'fixed',
              top: `${coords.top}px`,
              left: `${coords.left}px`,
              width: `${POPOVER_WIDTH}px`,
              zIndex: 9999,
            }}
            className="rounded-lg border border-accent-sky/55 bg-surface text-text-primary shadow-[0_12px_30px_rgba(0,0,0,0.65)] p-2.5 text-left font-sans pointer-events-auto"
          >
            <div className="flex items-start justify-between gap-2 mb-1">
              <strong className="text-[11px] font-mono font-semibold text-status-nominal-soft leading-snug">
                {entry.term}
              </strong>
              <button
                type="button"
                aria-label={`Close ${entry.shortLabel} help`}
                onClick={() => close(true)}
                className="text-text-muted hover:text-text-bright text-xs leading-none px-1 py-0.5 rounded cursor-pointer"
              >
                ×
              </button>
            </div>
            <p className="text-[11.5px] leading-relaxed text-text-on-tint m-0">
              {entry.definition}
            </p>
          </div>,
          document.body,
        )}
    </span>
  );
};
