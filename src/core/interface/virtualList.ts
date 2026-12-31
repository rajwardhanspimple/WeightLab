export interface VirtualWindow {
  startIndex: number;
  endIndex: number;
  topSpacerHeight: number;
  bottomSpacerHeight: number;
  totalHeight: number;
}

export function computeVirtualWindow(
  itemCount: number,
  rowHeight: number,
  scrollTop: number,
  viewportHeight: number,
  overscan = 5,
): VirtualWindow {
  if (itemCount <= 0 || rowHeight <= 0) {
    return { startIndex: 0, endIndex: 0, topSpacerHeight: 0, bottomSpacerHeight: 0, totalHeight: 0 };
  }
  const totalHeight = itemCount * rowHeight;
  const top = Math.max(0, Math.min(scrollTop, Math.max(0, totalHeight - viewportHeight)));
  const first = Math.floor(top / rowHeight);
  const startIndex = Math.max(0, first - overscan);
  const endIndex = Math.min(itemCount, first + Math.ceil(Math.max(rowHeight, viewportHeight) / rowHeight) + overscan);
  return {
    startIndex,
    endIndex,
    topSpacerHeight: startIndex * rowHeight,
    bottomSpacerHeight: Math.max(0, (itemCount - endIndex) * rowHeight),
    totalHeight,
  };
}

export function computeScrollTopForIndex(
  index: number,
  itemCount: number,
  rowHeight: number,
  scrollTop: number,
  viewportHeight: number,
): number | null {
  if (index < 0 || index >= itemCount || rowHeight <= 0 || viewportHeight <= 0) return null;
  const rowTop = index * rowHeight;
  if (rowTop < scrollTop) return rowTop;
  if (rowTop + rowHeight > scrollTop + viewportHeight) return Math.max(0, rowTop + rowHeight - viewportHeight);
  return null;
}
