import { MoreHorizontal } from 'lucide-react';
import {
  KeyboardEvent,
  ReactNode,
  RefObject,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

export interface ResponsiveToolbarItem {
  /** Stable unique identifier for this control or tab. */
  id: string;
  /** Accessible label used for debugging / fallback identification. */
  label: string;
  /** When true, this item is pinned in the visible row so the active selection stays visible. */
  active?: boolean;
  /** When true, prioritize keeping this item inline ahead of non-pinned items (still overflows if space is exhausted). */
  pinned?: boolean;
  /** Cache key that invalidates cached intrinsic width when dynamic labels/badges change. */
  measureKey?: string | number;
  /** Render the item inline in the toolbar row. */
  renderInline: () => ReactNode;
  /** Render the item inside the overflow disclosure popover. */
  renderOverflow: (ctx: { closeMenu: () => void }) => ReactNode;
}

export interface ResponsiveToolbarProps {
  /** Primary items (e.g. navigation links, lens tabs, or 3D dock controls). */
  items: ResponsiveToolbarItem[];
  /**
   * Optional right-aligned trailing items rendered outside `listRole` when inline
   * (e.g. Colormap/Undo/Redo beside a `role="tablist"`, or primary action button),
   * and moved into the overflow popover if space becomes too tight.
   */
  trailingItems?: ResponsiveToolbarItem[];
  /** ARIA role for the primary inline item container (e.g. "tablist" or "group"). */
  listRole?: 'tablist' | 'group';
  /** Accessible label for the primary inline item container. */
  listAriaLabel?: string;
  /** Gap in pixels between inline items (default: 4). */
  gap?: number;
  /** Popover placement relative to the toolbar (default: "bottom"). */
  popoverPlacement?: 'bottom' | 'top';
  /** Popover horizontal alignment relative to the toolbar container (default: "right"). */
  popoverAlign?: 'right' | 'left';
  /** Visible text on the overflow trigger button (default: "More"). */
  moreLabel?: string;
  /** Accessible label for the overflow trigger button. */
  moreAriaLabel?: string;
  /** Optional data-testid for the overflow trigger button. */
  moreTestId?: string;
  /** Optional data-testid for the overflow popover panel. */
  popoverTestId?: string;
  /**
   * Optional external element whose clientWidth represents the maximum available width
   * (used by centered shrink-to-fit 3D bottom docks to avoid ResizeObserver feedback loops).
   */
  measureContainerRef?: RefObject<HTMLElement | null>;
  /** Fixed pixel width reserved by sibling controls inside `measureContainerRef` (e.g. collapse button + padding). */
  reservedWidth?: number;
  /** Additional classes for the outer toolbar wrapper. */
  className?: string;
  /** Additional classes for the primary inline list container. */
  listClassName?: string;
  /** Additional classes for the trailing inline group container. */
  trailingClassName?: string;
  /** Additional classes for the overflow trigger button. */
  triggerClassName?: string;
  /** Additional classes for the overflow popover container. */
  popoverClassName?: string;
}

export interface LayoutSplit {
  visiblePrimaryIds: string[];
  visibleTrailingIds: string[];
  overflowPrimaryIds: string[];
  overflowTrailingIds: string[];
}

export interface FocusableNodeLike {
  isConnected: boolean;
  focus: () => void;
}

export interface ContainerNodeLike<TNode = Node> {
  isConnected?: boolean;
  contains: (node: TNode | null) => boolean;
  querySelector?: (selector: string) => FocusableNodeLike | null;
}

export interface ResolveCloseFocusOptions<TNode = Node> {
  returnFocus: boolean;
  activeBeforeClose: TNode | null;
  currentActive: TNode | null;
  body: TNode | null;
  documentElement: TNode | null;
  popover: ContainerNodeLike<TNode> | null;
  trigger: (FocusableNodeLike & ContainerNodeLike<TNode>) | null;
  root: ContainerNodeLike<TNode> | null;
}

/**
 * Determines which element (if any) should receive focus after closing the overflow popover.
 * Restores focus to the overflow trigger button (or active/first toolbar control if the trigger
 * unmounted after a resize) unless focus intentionally moved to an external target.
 */
export function resolveOverflowCloseFocusTarget<TNode = Node>({
  returnFocus,
  activeBeforeClose,
  currentActive,
  body,
  documentElement,
  popover,
  trigger,
  root,
}: ResolveCloseFocusOptions<TNode>): FocusableNodeLike | null {
  if (!returnFocus) return null;

  const focusWasInsidePopover = Boolean(
    activeBeforeClose &&
      (popover?.contains(activeBeforeClose) || trigger?.contains(activeBeforeClose)),
  );

  const focusMovedExternally =
    Boolean(currentActive) &&
    currentActive !== body &&
    currentActive !== documentElement &&
    !popover?.contains(currentActive) &&
    !trigger?.contains(currentActive) &&
    currentActive !== activeBeforeClose;

  if (focusMovedExternally) {
    return null;
  }

  if (
    !focusWasInsidePopover &&
    currentActive &&
    currentActive !== body &&
    currentActive !== documentElement
  ) {
    return null;
  }

  if (trigger && trigger.isConnected) {
    return trigger;
  }

  if (root && root.isConnected !== false && root.querySelector) {
    return (
      root.querySelector('[aria-selected="true"], [aria-current="page"]') ??
      root.querySelector(FOCUSABLE_SELECTOR)
    );
  }

  return null;
}

/**
 * Returns true when an open overflow popover should close on a layout split update
 * (either because overflow disappeared or because the overflow membership changed on resize).
 */
export function shouldCloseOverflowOnSplitChange(
  open: boolean,
  prevSplit: LayoutSplit,
  nextSplit: LayoutSplit,
): boolean {
  if (!open) return false;
  const nextOverflowCount =
    nextSplit.overflowPrimaryIds.length + nextSplit.overflowTrailingIds.length;
  return nextOverflowCount === 0 || !splitEqual(prevSplit, nextSplit);
}

const FOCUSABLE_SELECTOR =
  'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

function arraysEqual(a: string[], b: string[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function splitEqual(a: LayoutSplit, b: LayoutSplit): boolean {
  return (
    arraysEqual(a.visiblePrimaryIds, b.visiblePrimaryIds) &&
    arraysEqual(a.visibleTrailingIds, b.visibleTrailingIds) &&
    arraysEqual(a.overflowPrimaryIds, b.overflowPrimaryIds) &&
    arraysEqual(a.overflowTrailingIds, b.overflowTrailingIds)
  );
}

/**
 * Shared priority-plus responsive toolbar with ResizeObserver measurement,
 * intrinsic width caching, active-item pinning, and a keyboard-accessible
 * sibling overflow disclosure menu.
 */
export function ResponsiveToolbar({
  items,
  trailingItems = [],
  listRole,
  listAriaLabel,
  gap = 4,
  popoverPlacement = 'bottom',
  popoverAlign = 'right',
  moreLabel = 'More',
  moreAriaLabel,
  moreTestId,
  popoverTestId,
  measureContainerRef,
  reservedWidth = 0,
  className = '',
  listClassName = '',
  trailingClassName = '',
  triggerClassName = '',
  popoverClassName = '',
}: ResponsiveToolbarProps) {
  const menuId = useId();
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);
  const fontProbeRef = useRef<HTMLSpanElement>(null);
  const moreProbeRef = useRef<HTMLSpanElement>(null);
  const itemNodeMapRef = useRef<Map<string, HTMLDivElement>>(new Map());
  const widthCacheRef = useRef<Map<string, { width: number; sig: string }>>(new Map());
  const moreWidthRef = useRef<number>(76);
  const rafIdRef = useRef<number | null>(null);
  const focusRafIdRef = useRef<number | null>(null);
  const lastFontProbeWidthRef = useRef<number>(0);

  const [open, setOpen] = useState(false);
  const [measureEpoch, setMeasureEpoch] = useState(0);
  const [, setMeasureTick] = useState(0);
  const [split, setSplit] = useState<LayoutSplit>(() => ({
    visiblePrimaryIds: items.map((item) => item.id),
    visibleTrailingIds: trailingItems.map((item) => item.id),
    overflowPrimaryIds: [],
    overflowTrailingIds: [],
  }));

  const allItems = useMemo(() => [...items, ...trailingItems], [items, trailingItems]);

  const itemSigs = useMemo(() => {
    const map = new Map<string, string>();
    for (const item of allItems) {
      map.set(item.id, `${measureEpoch}:${String(item.measureKey ?? item.label)}`);
    }
    return map;
  }, [allItems, measureEpoch]);

  // Determine whether any item lacks a valid cached width for its current signature.
  // Computed directly (not memoized) because widthCacheRef is populated in useLayoutEffect.
  let hasUncachedItem = false;
  for (const item of allItems) {
    const cached = widthCacheRef.current.get(item.id);
    if (!cached || cached.sig !== itemSigs.get(item.id)) {
      hasUncachedItem = true;
      break;
    }
  }

  const getAvailableWidth = useCallback((): number => {
    if (measureContainerRef?.current) {
      return Math.max(0, measureContainerRef.current.clientWidth - reservedWidth);
    }
    if (rootRef.current) {
      return Math.max(0, rootRef.current.clientWidth);
    }
    return 0;
  }, [measureContainerRef, reservedWidth]);

  const computeSplit = useCallback((): LayoutSplit => {
    const available = getAvailableWidth();
    const getWidth = (id: string) => widthCacheRef.current.get(id)?.width ?? 64;

    if (available <= 0) {
      return {
        visiblePrimaryIds: items.map((i) => i.id),
        visibleTrailingIds: trailingItems.map((i) => i.id),
        overflowPrimaryIds: [],
        overflowTrailingIds: [],
      };
    }

    // Check if every primary + trailing item fits without needing a More button.
    const trailingGroupGap = trailingItems.length > 0 && items.length > 0 ? Math.max(gap, 8) : 0;
    let totalAll = 0;
    for (let i = 0; i < items.length; i += 1) {
      totalAll += getWidth(items[i].id) + (i > 0 ? gap : 0);
    }
    if (trailingItems.length > 0) {
      totalAll += trailingGroupGap;
      for (let i = 0; i < trailingItems.length; i += 1) {
        totalAll += getWidth(trailingItems[i].id) + (i > 0 ? gap : 0);
      }
    }

    if (totalAll <= available + 0.5) {
      return {
        visiblePrimaryIds: items.map((i) => i.id),
        visibleTrailingIds: trailingItems.map((i) => i.id),
        overflowPrimaryIds: [],
        overflowTrailingIds: [],
      };
    }

    // Overflow is needed: reserve space for the More trigger button + gap.
    const moreWidth = moreWidthRef.current;
    const budget = Math.max(0, available - moreWidth - gap);

    const selectedPrimary = new Set<string>();
    const selectedTrailing = new Set<string>();
    let used = 0;

    // 1. Always pin active primary item(s) first so the current workspace/lens stays visible.
    for (const item of items) {
      if (item.active) {
        const w = getWidth(item.id);
        used += w + (selectedPrimary.size > 0 ? gap : 0);
        selectedPrimary.add(item.id);
      }
    }

    // 2. Try to keep pinned trailing items (e.g. Colormap/Undo/Redo or primary CTA) if they fit
    // alongside the active item and More button.
    if (trailingItems.length > 0) {
      const pinnedTrailing = trailingItems.filter((t) => t.pinned || t.active);
      for (const item of pinnedTrailing) {
        const w = getWidth(item.id);
        const extraGap =
          selectedTrailing.size > 0
            ? gap
            : selectedPrimary.size > 0
              ? Math.max(gap, 6)
              : 0;
        if (used + w + extraGap <= budget + 0.5) {
          used += w + extraGap;
          selectedTrailing.add(item.id);
        }
      }
    }

    // 3. Try to keep pinned non-active primary items if they fit.
    for (const item of items) {
      if (item.pinned && !selectedPrimary.has(item.id)) {
        const w = getWidth(item.id);
        const extraGap = selectedPrimary.size > 0 ? gap : 0;
        if (used + w + extraGap <= budget + 0.5) {
          used += w + extraGap;
          selectedPrimary.add(item.id);
        }
      }
    }

    // 4. Fill remaining budget with primary items in natural order (priority-plus).
    for (const item of items) {
      if (selectedPrimary.has(item.id)) continue;
      const w = getWidth(item.id);
      const extraGap = selectedPrimary.size > 0 ? gap : 0;
      if (used + w + extraGap <= budget + 0.5) {
        used += w + extraGap;
        selectedPrimary.add(item.id);
      } else {
        break;
      }
    }

    // 5. Fill any remaining budget with non-pinned trailing items in natural order.
    for (const item of trailingItems) {
      if (selectedTrailing.has(item.id)) continue;
      const w = getWidth(item.id);
      const extraGap =
        selectedTrailing.size > 0
          ? gap
          : selectedPrimary.size > 0
            ? Math.max(gap, 6)
            : 0;
      if (used + w + extraGap <= budget + 0.5) {
        used += w + extraGap;
        selectedTrailing.add(item.id);
      } else {
        break;
      }
    }

    return {
      visiblePrimaryIds: items.filter((i) => selectedPrimary.has(i.id)).map((i) => i.id),
      visibleTrailingIds: trailingItems.filter((i) => selectedTrailing.has(i.id)).map((i) => i.id),
      overflowPrimaryIds: items.filter((i) => !selectedPrimary.has(i.id)).map((i) => i.id),
      overflowTrailingIds: trailingItems.filter((i) => !selectedTrailing.has(i.id)).map((i) => i.id),
    };
  }, [gap, getAvailableWidth, items, trailingItems]);

  const scheduleRecompute = useCallback(() => {
    if (rafIdRef.current !== null) {
      cancelAnimationFrame(rafIdRef.current);
    }
    rafIdRef.current = requestAnimationFrame(() => {
      rafIdRef.current = null;
      if (moreProbeRef.current) {
        const probeW = Math.ceil(moreProbeRef.current.getBoundingClientRect().width);
        if (probeW > 0) {
          moreWidthRef.current = probeW + 4;
        }
      }
      const next = computeSplit();
      setSplit((prev) => (splitEqual(prev, next) ? prev : next));
    });
  }, [computeSplit]);

  // Synchronous measurement pass before browser paint whenever uncached items exist
  // or when active/order changes.
  useLayoutEffect(() => {
    if (moreProbeRef.current) {
      const probeW = Math.ceil(moreProbeRef.current.getBoundingClientRect().width);
      if (probeW > 0) {
        moreWidthRef.current = probeW + 4;
      }
    }
    if (fontProbeRef.current) {
      const fw = fontProbeRef.current.getBoundingClientRect().width;
      if (fw > 0 && lastFontProbeWidthRef.current === 0) {
        lastFontProbeWidthRef.current = fw;
      }
    }

    let measuredAnyNew = false;
    for (const item of allItems) {
      const node = itemNodeMapRef.current.get(item.id);
      if (node) {
        const rect = node.getBoundingClientRect();
        const width = Math.ceil(rect.width);
        const sig = itemSigs.get(item.id) ?? '';
        const prevCached = widthCacheRef.current.get(item.id);
        if (width > 0 && (!prevCached || prevCached.sig !== sig || prevCached.width !== width)) {
          widthCacheRef.current.set(item.id, { width, sig });
          measuredAnyNew = true;
        }
      }
    }

    const next = computeSplit();
    setSplit((prev) => (splitEqual(prev, next) ? prev : next));
    if (measuredAnyNew) {
      setMeasureTick((t) => t + 1);
    }
  }, [allItems, computeSplit, hasUncachedItem, itemSigs]);

  // Observe container resize + font-size/zoom changes in a single ResizeObserver.
  useEffect(() => {
    const target = measureContainerRef?.current ?? rootRef.current;
    const fontProbe = fontProbeRef.current;
    if (!target || typeof ResizeObserver === 'undefined') return;

    const ro = new ResizeObserver((entries) => {
      let fontChanged = false;
      for (const entry of entries) {
        if (entry.target === fontProbe) {
          const w = entry.contentRect.width;
          if (w > 0 && Math.abs(w - lastFontProbeWidthRef.current) > 0.5) {
            lastFontProbeWidthRef.current = w;
            fontChanged = true;
          }
        }
      }

      if (fontChanged) {
        widthCacheRef.current.clear();
        setMeasureEpoch((e) => e + 1);
      } else {
        scheduleRecompute();
      }
    });

    ro.observe(target);
    if (fontProbe) {
      ro.observe(fontProbe);
    }

    return () => {
      ro.disconnect();
      if (rafIdRef.current !== null) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };
  }, [measureContainerRef, scheduleRecompute]);

  // Close popover and restore focus cleanly when overflow items change on resize or vanish.
  const overflowCount = split.overflowPrimaryIds.length + split.overflowTrailingIds.length;

  const closeMenu = useCallback((returnFocus = true) => {
    const activeBeforeClose = document.activeElement;
    const popoverBeforeClose = popoverRef.current;

    setOpen(false);

    if (!returnFocus) return;

    if (focusRafIdRef.current !== null) {
      cancelAnimationFrame(focusRafIdRef.current);
    }
    focusRafIdRef.current = requestAnimationFrame(() => {
      focusRafIdRef.current = null;
      const target = resolveOverflowCloseFocusTarget({
        returnFocus,
        activeBeforeClose,
        currentActive: document.activeElement,
        body: document.body,
        documentElement: document.documentElement,
        popover: popoverBeforeClose,
        trigger: triggerRef.current,
        root: rootRef.current,
      });
      target?.focus();
    });
  }, []);

  useEffect(() => {
    return () => {
      if (focusRafIdRef.current !== null) {
        cancelAnimationFrame(focusRafIdRef.current);
        focusRafIdRef.current = null;
      }
    };
  }, []);

  const prevSplitRef = useRef<LayoutSplit>(split);
  useEffect(() => {
    const prevSplit = prevSplitRef.current;
    prevSplitRef.current = split;
    if (shouldCloseOverflowOnSplitChange(open, prevSplit, split)) {
      closeMenu(true);
    }
  }, [split, open, closeMenu]);

  // Close on outside click.
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (
        target &&
        !popoverRef.current?.contains(target) &&
        !triggerRef.current?.contains(target)
      ) {
        closeMenu(false);
      }
    };
    const onKeyDown = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopPropagation();
        closeMenu(true);
      }
    };
    document.addEventListener('pointerdown', onPointerDown, true);
    document.addEventListener('keydown', onKeyDown, true);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown, true);
      document.removeEventListener('keydown', onKeyDown, true);
    };
  }, [open, closeMenu]);

  // Move focus into the popover when opened.
  useEffect(() => {
    if (!open) return;
    const raf = requestAnimationFrame(() => {
      const focusables = popoverRef.current?.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR);
      if (focusables && focusables.length > 0) {
        focusables[0].focus();
      }
    });
    return () => cancelAnimationFrame(raf);
  }, [open]);

  const handleTriggerKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === 'ArrowDown' || (e.key === 'ArrowUp' && popoverPlacement === 'top')) {
      e.preventDefault();
      setOpen(true);
    } else if (e.key === 'Escape' && open) {
      e.preventDefault();
      closeMenu(true);
    }
  };

  const handlePopoverKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      closeMenu(true);
      return;
    }

    const activeEl = document.activeElement as HTMLElement | null;
    // Allow native arrow handling inside <select> or <input type="number">.
    if (
      activeEl &&
      (activeEl.tagName === 'SELECT' ||
        (activeEl.tagName === 'INPUT' && (activeEl as HTMLInputElement).type === 'number'))
    ) {
      return;
    }

    if (e.key === 'ArrowDown' || e.key === 'ArrowUp' || e.key === 'Home' || e.key === 'End') {
      const focusables = Array.from(
        popoverRef.current?.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR) ?? [],
      );
      if (focusables.length === 0) return;

      e.preventDefault();
      const idx = activeEl ? focusables.indexOf(activeEl) : -1;
      let nextIdx = 0;
      if (e.key === 'Home') {
        nextIdx = 0;
      } else if (e.key === 'End') {
        nextIdx = focusables.length - 1;
      } else if (e.key === 'ArrowDown') {
        nextIdx = idx < 0 ? 0 : (idx + 1) % focusables.length;
      } else if (e.key === 'ArrowUp') {
        nextIdx = idx <= 0 ? focusables.length - 1 : idx - 1;
      }
      focusables[nextIdx]?.focus();
    }
  };

  const setItemRef = (id: string) => (el: HTMLDivElement | null) => {
    if (el) {
      itemNodeMapRef.current.set(id, el);
    } else {
      itemNodeMapRef.current.delete(id);
    }
  };

  // During a synchronous measurement pass (before paint), render all items so every uncached width is measured.
  const visiblePrimarySet = useMemo(
    () => new Set(hasUncachedItem ? items.map((i) => i.id) : split.visiblePrimaryIds),
    [hasUncachedItem, items, split.visiblePrimaryIds],
  );
  const visibleTrailingSet = useMemo(
    () => new Set(hasUncachedItem ? trailingItems.map((i) => i.id) : split.visibleTrailingIds),
    [hasUncachedItem, trailingItems, split.visibleTrailingIds],
  );

  const visiblePrimary = items.filter((i) => visiblePrimarySet.has(i.id));
  const visibleTrailing = trailingItems.filter((i) => visibleTrailingSet.has(i.id));
  const overflowPrimary = items.filter((i) => split.overflowPrimaryIds.includes(i.id));
  const overflowTrailing = trailingItems.filter((i) => split.overflowTrailingIds.includes(i.id));

  const popoverPositionClasses =
    popoverPlacement === 'top' ? 'bottom-full mb-1.5' : 'top-full mt-1.5';
  const popoverSizeStyle = {
    minWidth: 180,
    maxHeight:
      popoverPlacement === 'top'
        ? 'min(280px, calc(100vh - 205px))'
        : 'min(320px, calc(100vh - 110px))',
    maxWidth: 'min(280px, calc(100vw - 16px))',
  };
  const popoverAlignClasses = popoverAlign === 'left' ? 'left-0' : 'right-0';

  const resolvedMoreAriaLabel =
    moreAriaLabel ?? `${moreLabel} (${overflowCount} more ${overflowCount === 1 ? 'item' : 'items'})`;

  return (
    <div
      ref={rootRef}
      className={`relative flex items-center min-w-0 ${className}`}
      style={{ gap: `${gap}px` }}
    >
      {/* Non-interactive font-size probe for detecting 200% text resize / font loads */}
      <span
        ref={fontProbeRef}
        aria-hidden="true"
        style={{ top: -9999, visibility: 'hidden' }}
        className="pointer-events-none fixed left-0 whitespace-nowrap select-none text-xs"
      >
        FontScaleProbe
      </span>

      {/* Non-interactive More-button width probe */}
      <span
        ref={moreProbeRef}
        aria-hidden="true"
        style={{ top: -9999, visibility: 'hidden' }}
        className={`pointer-events-none fixed left-0 inline-flex items-center gap-1 whitespace-nowrap select-none px-2 py-1 rounded border text-xs font-medium ${triggerClassName}`}
      >
        <MoreHorizontal className="w-3.5 h-3.5 shrink-0" />
        <span>{moreLabel}</span>
        <span className="px-1 rounded text-[10px] font-mono tabular-nums">99</span>
      </span>

      {/* Primary inline items container (keeps role="tablist" clean of non-tab children) */}
      <div
        role={listRole}
        aria-label={listAriaLabel}
        className={`flex items-center min-w-0 ${listClassName}`}
        style={{ gap: `${gap}px` }}
      >
        {visiblePrimary.map((item) => (
          <div
            key={item.id}
            ref={setItemRef(item.id)}
            role={listRole === 'tablist' ? 'presentation' : undefined}
            className="shrink-0 flex items-center"
          >
            {item.renderInline()}
          </div>
        ))}
      </div>

      {/* Sibling More disclosure trigger (never nested inside role="tablist") */}
      {!hasUncachedItem && overflowCount > 0 && (
        <button
          ref={triggerRef}
          type="button"
          data-testid={moreTestId}
          aria-expanded={open}
          aria-controls={menuId}
          aria-label={resolvedMoreAriaLabel}
          onClick={() => setOpen((v) => !v)}
          onKeyDown={handleTriggerKeyDown}
          className={`inline-flex items-center gap-1 px-2 py-1 rounded border text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
            open
              ? 'bg-[#06B6D4]/20 border-[#06B6D4]/60 text-[#22D3EE]'
              : 'bg-[#141B29] border-[#334155] text-[#E2E8F0] hover:border-[#06B6D4]/60 hover:text-[#F8FAFC]'
          } ${triggerClassName}`}
        >
          <MoreHorizontal className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
          <span>{moreLabel}</span>
          <span
            aria-hidden="true"
            className="px-1 rounded bg-[#07090E]/90 text-[10px] font-mono tabular-nums text-[#22D3EE]"
          >
            {overflowCount}
          </span>
        </button>
      )}

      {/* Optional trailing inline items (rendered outside role="tablist") */}
      {visibleTrailing.length > 0 && (
        <div
          className={`ml-auto flex items-center shrink-0 ${trailingClassName}`}
          style={{ gap: `${gap}px` }}
        >
          {visibleTrailing.map((item) => (
            <div key={item.id} ref={setItemRef(item.id)} className="shrink-0 flex items-center">
              {item.renderInline()}
            </div>
          ))}
        </div>
      )}

      {/* Overflow disclosure popover */}
      {open && overflowCount > 0 && (
        <div
          ref={popoverRef}
          id={menuId}
          role="group"
          aria-label={moreAriaLabel ?? `${moreLabel} controls`}
          data-testid={popoverTestId}
          onKeyDown={handlePopoverKeyDown}
          style={popoverSizeStyle}
          className={`absolute ${popoverPositionClasses} ${popoverAlignClasses} z-50 overflow-y-auto rounded-md border border-[#334155] bg-[#0E131D] p-1.5 shadow-2xl flex flex-col gap-1 ${popoverClassName}`}
        >
          {overflowPrimary.map((item) => (
            <div key={item.id} className="w-full">
              {item.renderOverflow({ closeMenu: () => closeMenu(true) })}
            </div>
          ))}
          {overflowPrimary.length > 0 && overflowTrailing.length > 0 && (
            <div role="separator" className="border-t border-border-subtle" />
          )}
          {overflowTrailing.map((item) => (
            <div key={item.id} className="w-full">
              {item.renderOverflow({ closeMenu: () => closeMenu(true) })}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
