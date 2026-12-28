export interface VirtualRowWindowInput {
  totalRows: number;
  scrollTop: number;
  viewportHeight: number;
  rowHeight: number;
  overscan?: number;
}

export interface VirtualRowWindow {
  startIndex: number;
  endIndex: number;
  topSpacerHeight: number;
  bottomSpacerHeight: number;
  totalHeight: number;
}

/**
 * Computes the visible row slice and spacer heights for a fixed-row-height virtualized table.
 */
export function computeVirtualRowWindow(input: VirtualRowWindowInput): VirtualRowWindow {
  const totalRows = Math.max(0, Math.floor(input.totalRows));
  const rowHeight = Math.max(1, input.rowHeight);
  const viewportHeight = Math.max(rowHeight, input.viewportHeight);
  const overscan = Math.max(0, Math.floor(input.overscan ?? 6));
  const totalHeight = totalRows * rowHeight;

  if (totalRows === 0) {
    return {
      startIndex: 0,
      endIndex: 0,
      topSpacerHeight: 0,
      bottomSpacerHeight: 0,
      totalHeight: 0,
    };
  }

  const maxScrollTop = Math.max(0, totalHeight - viewportHeight);
  const clampedScrollTop = Math.max(0, Math.min(input.scrollTop, maxScrollTop));
  const firstVisible = Math.floor(clampedScrollTop / rowHeight);
  const visibleCount = Math.ceil(viewportHeight / rowHeight);

  const startIndex = Math.max(0, firstVisible - overscan);
  const endIndex = Math.min(totalRows, firstVisible + visibleCount + overscan);

  return {
    startIndex,
    endIndex,
    topSpacerHeight: startIndex * rowHeight,
    bottomSpacerHeight: Math.max(0, (totalRows - endIndex) * rowHeight),
    totalHeight,
  };
}
