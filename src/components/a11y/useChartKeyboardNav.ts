import React, { useCallback, useRef } from 'react';

export interface LinearChartNavOptions {
  count: number;
  activeIndex: number;
  onIndexChange: (nextIndex: number) => void;
  onActivate?: (index: number) => void;
  orientation?: 'horizontal' | 'vertical' | 'both';
  pageStep?: number;
}

/**
 * Keyboard stepping hook for 1D interactive charts (bars, trend curves,
 * probe columns, KV head groups). Supports Arrow keys, Home, End,
 * PageUp/PageDown, and Enter/Space activation.
 */
export function useLinearChartKeyboardNav({
  count,
  activeIndex,
  onIndexChange,
  onActivate,
  orientation = 'horizontal',
  pageStep = 5,
}: LinearChartNavOptions) {
  const itemRefs = useRef<Map<number, HTMLElement | SVGElement>>(new Map());

  const setItemRef = useCallback(
    (index: number) => (el: HTMLElement | SVGElement | null) => {
      if (el) {
        itemRefs.current.set(index, el);
      } else {
        itemRefs.current.delete(index);
      }
    },
    [],
  );

  const focusItem = useCallback((index: number) => {
    const el = itemRefs.current.get(index);
    if (el && typeof el.focus === 'function') {
      el.focus();
    }
  }, []);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent, currentIndex: number = activeIndex, shouldFocusItem = false) => {
      if (count <= 0) return;

      const allowHoriz = orientation === 'horizontal' || orientation === 'both';
      const allowVert = orientation === 'vertical' || orientation === 'both';
      let next: number | null = null;

      if ((allowHoriz && e.key === 'ArrowRight') || (allowVert && e.key === 'ArrowDown')) {
        next = Math.min(count - 1, currentIndex + 1);
      } else if ((allowHoriz && e.key === 'ArrowLeft') || (allowVert && e.key === 'ArrowUp')) {
        next = Math.max(0, currentIndex - 1);
      } else if (e.key === 'Home') {
        next = 0;
      } else if (e.key === 'End') {
        next = count - 1;
      } else if (e.key === 'PageUp') {
        next = Math.max(0, currentIndex - pageStep);
      } else if (e.key === 'PageDown') {
        next = Math.min(count - 1, currentIndex + pageStep);
      } else if (e.key === 'Enter' || e.key === ' ') {
        if (onActivate) {
          e.preventDefault();
          onActivate(currentIndex);
        }
        return;
      }

      if (next !== null) {
        e.preventDefault();
        if (next !== currentIndex) {
          onIndexChange(next);
        }
        if (shouldFocusItem) {
          focusItem(next);
        }
      }
    },
    [activeIndex, count, focusItem, onActivate, onIndexChange, orientation, pageStep],
  );

  return {
    setItemRef,
    focusItem,
    handleKeyDown,
  };
}

export interface GridChartNavOptions {
  rows: number;
  cols: number;
  activeRow: number;
  activeCol: number;
  onCellChange: (row: number, col: number, shiftKey: boolean) => void;
  onActivate?: (row: number, col: number) => void;
  pageStep?: number;
}

/**
 * Keyboard stepping hook for 2D grid charts (heatmaps, expert mini-matrices).
 * Supports Arrow keys, Shift+Arrow range/slice expansion, Home/End,
 * Ctrl+Home/End, PageUp/PageDown, and Enter/Space activation.
 */
export function useGridChartKeyboardNav({
  rows,
  cols,
  activeRow,
  activeCol,
  onCellChange,
  onActivate,
  pageStep = 10,
}: GridChartNavOptions) {
  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (rows <= 0 || cols <= 0) return;

      let nextRow = activeRow;
      let nextCol = activeCol;
      let handled = true;

      switch (e.key) {
        case 'ArrowUp':
          nextRow = Math.max(0, activeRow - 1);
          break;
        case 'ArrowDown':
          nextRow = Math.min(rows - 1, activeRow + 1);
          break;
        case 'ArrowLeft':
          nextCol = Math.max(0, activeCol - 1);
          break;
        case 'ArrowRight':
          nextCol = Math.min(cols - 1, activeCol + 1);
          break;
        case 'Home':
          if (e.ctrlKey || e.metaKey) {
            nextRow = 0;
            nextCol = 0;
          } else {
            nextCol = 0;
          }
          break;
        case 'End':
          if (e.ctrlKey || e.metaKey) {
            nextRow = rows - 1;
            nextCol = cols - 1;
          } else {
            nextCol = cols - 1;
          }
          break;
        case 'PageUp':
          nextRow = Math.max(0, activeRow - pageStep);
          break;
        case 'PageDown':
          nextRow = Math.min(rows - 1, activeRow + pageStep);
          break;
        case 'Enter':
        case ' ':
          if (onActivate) {
            e.preventDefault();
            onActivate(activeRow, activeCol);
          }
          return;
        default:
          handled = false;
      }

      if (handled) {
        e.preventDefault();
        onCellChange(nextRow, nextCol, e.shiftKey);
      }
    },
    [activeCol, activeRow, cols, onActivate, onCellChange, pageStep, rows],
  );

  return { handleKeyDown };
}

export const useChartKeyboardNav = useLinearChartKeyboardNav;

