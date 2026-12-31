import React, { useEffect, useMemo, useRef, useState } from 'react';
import { formatNumber } from '../../core/visualization/colormaps';
import { parseStrictFiniteNumber } from '../../core/editing/numericInputValidation';
import { TensorRecord } from '../../core/types';
import {matrixEvidence,matrixEvidenceText,patternScopeLabel,valueAt} from '../../core/storage/matrixEvidence';
import { formatAccessibleStateSuffix, VISUAL_ENCODING_TOKENS } from '../../core/visualization/visualEncoding';
import { EncodingLegend } from '../a11y/EncodingLegend';

interface NumericGridProps {
  tensor: TensorRecord;
  values: Float32Array;
  baseValues: Float32Array;
  outerIndex: number;
  selectedCell: { row: number; col: number };
  blastRadiusCoords: [number, number][];
  isReadOnly: boolean;
  onSelectCell: (row: number, col: number) => void;
  onCommitCellEdit: (row: number, col: number, nextValue: number) => void;
}

const ROW_H = 28;
const COL_W = 88;
const HEADER_W = 54;

export const NumericGrid: React.FC<NumericGridProps> = ({
  tensor,
  values,
  baseValues,
  outerIndex,
  selectedCell,
  blastRadiusCoords,
  isReadOnly,
  onSelectCell,
  onCommitCellEdit,
}) => {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const pendingFocusRef = useRef<{ row: number; col: number } | null>(null);
  const skipBlurCommitRef = useRef(false);
  const [scrollPos, setScrollPos] = useState({ top: 0, left: 0 });
  const [editingCell, setEditingCell] = useState<{ row: number; col: number } | null>(null);
  const [draft, setDraft] = useState('');
  const [draftError, setDraftError] = useState<string | null>(null);

  const ev=useMemo(()=>matrixEvidence(tensor,values,baseValues,outerIndex),[tensor,values,baseValues,outerIndex]);const {rows,cols,data,baseline,derived,offset,available,declared}=ev;
  const effectiveReadOnly = isReadOnly || derived;

  const blastSet = useMemo(() => {
    const s = new Set<string>();
    for (const [r, c] of blastRadiusCoords) s.add(`${r}:${c}`);
    return s;
  }, [blastRadiusCoords]);

  // The visible window can exceed the default on tall or wide monitors.
  // A focused cell must stay mounted when the browser scrolls its input.
  const [viewport, setViewport] = useState({ rows: 28, cols: 14 });
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const observer = new ResizeObserver(() => {
      setViewport({
        rows: Math.max(28, Math.ceil(el.clientHeight / ROW_H)),
        cols: Math.max(14, Math.ceil(el.clientWidth / COL_W)),
      });
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  const { rows: viewportRows, cols: viewportCols } = viewport;
  const startRow = Math.max(0, Math.floor(scrollPos.top / ROW_H) - 2);
  const endRow = Math.min(rows - 1, startRow + viewportRows + 2);
  const startCol = Math.max(0, Math.floor(scrollPos.left / COL_W) - 1);
  const endCol = Math.min(cols - 1, startCol + viewportCols + 1);

  const visibleRows: number[] = [];
  for (let r = startRow; r <= endRow; r++) visibleRows.push(r);
  const visibleCols: number[] = [];
  for (let c = startCol; c <= endCol; c++) visibleCols.push(c);

  const selectedInWindow =
    rows > 0 &&
    cols > 0 &&
    selectedCell.row >= startRow &&
    selectedCell.row <= endRow &&
    selectedCell.col >= startCol &&
    selectedCell.col <= endCol;
  const tabStopRow = selectedInWindow ? selectedCell.row : visibleRows[0];
  const tabStopCol = selectedInWindow ? selectedCell.col : visibleCols[0];

  const baseOff=offset;

  useEffect(() => {
    skipBlurCommitRef.current = true;
    setEditingCell(null);
    setDraftError(null);
  }, [outerIndex, tensor, isReadOnly, derived]);

  useEffect(() => {
    if (editingCell) return;
    const target = pendingFocusRef.current;
    if (!target || !scrollRef.current) return;
    const el = scrollRef.current.querySelector<HTMLElement>(
      `[data-grid-focus-cell="true"][data-row="${target.row}"][data-col="${target.col}"]`,
    );
    if (el) {
      el.focus({ preventScroll: true });
      pendingFocusRef.current = null;
    }
  }, [selectedCell.row, selectedCell.col, startRow, endRow, startCol, endCol, editingCell, effectiveReadOnly]);

  const commitDraft = (): boolean => {
    if (!editingCell) return false;
    const res = parseStrictFiniteNumber(draft, 'Cell value');
    if (!res.ok) {
      setDraftError(res.error);
      return false;
    }
    setDraftError(null);
    onCommitCellEdit(editingCell.row, editingCell.col, res.value);
    setEditingCell(null);
    return true;
  };

  const syncScrollToCell = (nextRow: number, nextCol: number) => {
    const el = scrollRef.current;
    if (!el) return;

    const maxWindowH = Math.max(ROW_H * 2, viewportRows * ROW_H);
    const maxWindowW = Math.max(HEADER_W + COL_W, HEADER_W + (viewportCols - 1) * COL_W);
    const viewH = el.clientHeight > ROW_H ? Math.min(el.clientHeight, maxWindowH) : maxWindowH;
    const viewW = el.clientWidth > HEADER_W ? Math.min(el.clientWidth, maxWindowW) : maxWindowW;

    let nextTop = el.scrollTop;
    let nextLeft = el.scrollLeft;

    const cellTop = nextRow * ROW_H;
    const cellBottom = ROW_H + (nextRow + 1) * ROW_H;
    if (cellTop < nextTop) {
      nextTop = cellTop;
    } else if (cellBottom > nextTop + viewH) {
      nextTop = Math.max(0, cellBottom - viewH);
    }

    const cellLeft = nextCol * COL_W;
    const cellRight = HEADER_W + (nextCol + 1) * COL_W;
    if (cellLeft < nextLeft) {
      nextLeft = cellLeft;
    } else if (cellRight > nextLeft + viewW) {
      nextLeft = Math.max(0, cellRight - viewW);
    }

    if (nextTop !== el.scrollTop || nextLeft !== el.scrollLeft) {
      el.scrollTop = nextTop;
      el.scrollLeft = nextLeft;
      setScrollPos({ top: nextTop, left: nextLeft });
    }
  };

  // Arriving from another workspace mounts the grid with an existing selection.
  // Center that point once without snapping back during ordinary scrolling.
  const initialCell = useRef(selectedCell);
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const { row, col } = initialCell.current;
    el.scrollTop = Math.max(0, (row + 1) * ROW_H - el.clientHeight / 2);
    el.scrollLeft = Math.max(0, (col + 0.5) * COL_W + HEADER_W / 2 - el.clientWidth / 2);
    setScrollPos({ top: el.scrollTop, left: el.scrollLeft });
  }, []);

  const startEditing = (r: number, c: number, val: number | undefined) => {
    if (effectiveReadOnly || val === undefined) return;
    onSelectCell(r, c);
    skipBlurCommitRef.current = false;
    setDraftError(null);
    setEditingCell({ row: r, col: c });
    setDraft(String(val));
  };

  const handleCellKeyDown = (
    e: React.KeyboardEvent<HTMLElement>,
    r: number,
    c: number,
    val: number | undefined,
  ) => {
    if (editingCell) return;
    if (rows <= 0 || cols <= 0) return;

    if (!effectiveReadOnly && (e.key === 'Enter' || e.key === 'F2')) {
      e.preventDefault();
      if (val !== undefined) {
        startEditing(r, c, val);
      }
      return;
    }

    const pageStep =
      scrollRef.current && scrollRef.current.clientHeight > ROW_H
        ? Math.max(1, Math.floor((scrollRef.current.clientHeight - ROW_H) / ROW_H))
        : viewportRows;

    let nextRow = r;
    let nextCol = c;
    let handled = true;

    switch (e.key) {
      case 'ArrowUp':
        nextRow = Math.max(0, r - 1);
        break;
      case 'ArrowDown':
        nextRow = Math.min(rows - 1, r + 1);
        break;
      case 'ArrowLeft':
        nextCol = Math.max(0, c - 1);
        break;
      case 'ArrowRight':
        nextCol = Math.min(cols - 1, c + 1);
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
        nextRow = Math.max(0, r - pageStep);
        break;
      case 'PageDown':
        nextRow = Math.min(rows - 1, r + pageStep);
        break;
      default:
        handled = false;
    }

    if (!handled) return;
    e.preventDefault();
    if (nextRow !== r || nextCol !== c) {
      pendingFocusRef.current = { row: nextRow, col: nextCol };
      onSelectCell(nextRow, nextCol);
      syncScrollToCell(nextRow, nextCol);
    }
  };

  const cellStateClass = (isSelected: boolean, isBlast: boolean, isModified: boolean) =>
    isSelected
      ? 'bg-accent-cyan/20 ring-1 ring-inset ring-accent-cyan-bright text-text-bright'
      : isBlast
        ? 'bg-accent-amber/15 text-accent-amber-soft border-l-2 border-l-accent-amber border-dashed'
        : isModified
          ? 'bg-accent-amber/10 text-accent-amber border-l-2 border-l-accent-amber'
          : 'hover:bg-surface-elevated text-text-on-tint';

  const renderCellContent = (val: number | undefined, display: string, isBlast: boolean, isModified: boolean) => (
    <>
      {isBlast && (
        <span aria-hidden="true" className="text-[9px] font-bold text-accent-amber-soft shrink-0">
          {VISUAL_ENCODING_TOKENS.blast_radius.glyph}
        </span>
      )}
      {isModified && (
        <span aria-hidden="true" className="text-[9px] font-bold text-accent-amber shrink-0">
          {VISUAL_ENCODING_TOKENS.modified.glyph}
        </span>
      )}
      <span className={val===undefined?'text-text-muted':!Number.isFinite(val)?'text-status-hazard font-semibold':''}>
        {display}
      </span>
    </>
  );

  const gridAriaLabel = derived
    ? `Derived WMAP tile grid for ${tensor.name}`
    : isReadOnly
      ? `Read-only matrix inspector for ${tensor.name}, outer ${outerIndex}`
      : `Matrix editor for ${tensor.name}, outer ${outerIndex}`;

  return (
    <div className="w-full h-full flex flex-col bg-obsidian" data-testid="numeric-grid">
      <div className="px-3 py-2 border-b border-border-subtle bg-surface flex items-center justify-between text-[11px] font-mono">
        <div className="text-text-muted">
          <span className="text-text-bright font-semibold">{derived?"Derived WMAP tile grid":isReadOnly?"Read-only Matrix Inspector":"Virtualized Matrix Editor"}</span>
          <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
          <span>
            {rows} rows × {cols} cols
          </span>
        </div>
        <div className="flex items-center gap-3 flex-wrap justify-end">
          <EncodingLegend
            compact
            ariaLabel="Numeric grid cell state legend"
            items={[
              { tokenKey: 'modified', label: `${VISUAL_ENCODING_TOKENS.modified.glyph} Modified` },
              { tokenKey: 'blast_radius', label: `${VISUAL_ENCODING_TOKENS.blast_radius.glyph} Blast radius` },
            ]}
          />
          <div className="text-text-muted">
            {derived?patternScopeLabel(tensor.wmapTile!):isReadOnly?`Read-only source · ${available}/${declared} own positions`:`${available}/${declared} own positions · loaded cells only`}
          </div>
        </div>
      </div>

      {effectiveReadOnly && (
        <div className="px-3 py-1.5 border-b border-border-subtle text-[10px] font-mono text-text-muted flex flex-wrap gap-x-3 gap-y-1" data-testid="readonly-grid-selection">
          <span>{derived ? `Selected derived tile row ${selectedCell.row}, column ${selectedCell.col}` : `Selected outer ${outerIndex}, row ${selectedCell.row}, column ${selectedCell.col}`}</span>
          <span>Arrow keys, Home/End, PageUp/PageDown navigate · Enter/Space selects only</span>
        </div>
      )}

      {draftError && editingCell && (
        <div
          id="numeric-grid-cell-error"
          role="alert"
          aria-live="assertive"
          data-testid="numeric-grid-cell-error"
          className="px-3 py-1.5 border-b border-status-hazard/50 bg-status-hazard/15 text-[11px] font-mono text-status-hazard-soft"
        >
          Cell [{editingCell.row}, {editingCell.col}]: {draftError} Press Escape to cancel.
        </div>
      )}

      <div
        ref={scrollRef}
        onScroll={(e) => {
          const el = e.currentTarget;
          setScrollPos({ top: el.scrollTop, left: el.scrollLeft });
        }}
        className="relative flex-1 overflow-auto font-mono text-[11px] tabular-nums"
      >
        {/* Virtual canvas sizer */}
        <div
          role="grid"
          aria-label={gridAriaLabel}
          aria-rowcount={rows + 1}
          aria-colcount={cols + 1}
          aria-readonly={effectiveReadOnly}
          style={{
            width: HEADER_W + cols * COL_W,
            height: ROW_H + rows * ROW_H,
            position: 'relative',
          }}
        >
          {/* Sticky Column Headers */}
          <div
            role="row"
            aria-rowindex={1}
            style={{
              position: 'sticky',
              top: 0,
              left: 0,
              zIndex: 20,
              height: ROW_H,
              width: HEADER_W + cols * COL_W,
              background: '#0E131D',
              borderBottom: '1px solid #1E293B',
            }}
          >
            <div
              role="columnheader"
              aria-colindex={1}
              style={{
                position: 'sticky',
                left: 0,
                width: HEADER_W,
                height: ROW_H,
                zIndex: 30,
              }}
              className="inline-flex items-center justify-center bg-surface border-r border-border-subtle text-text-muted text-[10px]"
            >
              r\c
            </div>
            {visibleCols.map((c) => (
              <div
                key={`ch-${c}`}
                role="columnheader"
                aria-colindex={c + 2}
                style={{
                  position: 'absolute',
                  top: 0,
                  left: HEADER_W + c * COL_W,
                  width: COL_W,
                  height: ROW_H,
                }}
                className={`flex items-center justify-end pr-2 border-r border-border-subtle text-[10px] ${
                  selectedCell.col === c ? 'text-accent-cyan-bright bg-surface-elevated' : 'text-text-muted'
                }`}
              >
                c{c}
              </div>
            ))}
          </div>

          {/* Visible Rows */}
          {visibleRows.map((r) => (
            <div
              key={`row-${r}`}
              role="row"
              aria-rowindex={r + 2}
              style={{
                position: 'absolute',
                top: ROW_H + r * ROW_H,
                left: 0,
                height: ROW_H,
                width: HEADER_W + cols * COL_W,
              }}
              className="border-b border-border-subtle/60"
            >
              {/* Sticky Row Header */}
              <div
                role="rowheader"
                aria-colindex={1}
                style={{
                  position: 'sticky',
                  left: 0,
                  width: HEADER_W,
                  height: ROW_H,
                  zIndex: 10,
                }}
                className={`inline-flex items-center justify-center bg-surface border-r border-border-subtle text-[10px] ${
                  selectedCell.row === r ? 'text-accent-cyan-bright' : 'text-text-muted'
                }`}
              >
                r{r}
              </div>

              {visibleCols.map((c) => {
                const idx = baseOff + r * cols + c;
                const val=valueAt(data,idx),baseVal=valueAt(baseline,idx);
                const isModified=val!==undefined&&baseVal!==undefined&&(Math.abs(val-baseVal)>1e-7||(Number.isNaN(val)&&!Number.isNaN(baseVal)));
                const isSelected = selectedCell.row === r && selectedCell.col === c;
                const isTabStop = tabStopRow === r && tabStopCol === c;
                const isBlast = blastSet.has(`${r}:${c}`);
                const isEditing = editingCell?.row === r && editingCell?.col === c;

                if (effectiveReadOnly) {
                  const coordinate = derived
                    ? `Derived WMAP tile row ${r}, column ${c}`
                    : `Read-only source outer ${outerIndex}, row ${r}, column ${c}`;
                  const display = matrixEvidenceText(val, v => formatNumber(v, 4));
                  const evidence = val === undefined
                    ? 'Unavailable'
                    : !Number.isFinite(val) ? `Nonfinite preview ${display}`
                    : `${derived ? 'Tile mean preview' : 'Value preview'} ${display}`;
                  const stateSuffix = formatAccessibleStateSuffix({
                    isModified,
                    isBlastRadius: isBlast,
                  });
                  const label = `${coordinate}; ${evidence}; ${derived ? 'derived aggregate, not a source scalar; ' : ''}read-only selection${stateSuffix ? `; ${stateSuffix}` : ''}`;
                  return (
                    <div
                      key={`cell-${r}-${c}`}
                      role="gridcell"
                      aria-colindex={c + 2}
                      aria-selected={isSelected}
                      style={{
                        position: 'absolute',
                        top: 0,
                        left: HEADER_W + c * COL_W,
                        width: COL_W,
                        height: ROW_H,
                      }}
                    >
                      <button
                        type="button"
                        data-testid="readonly-grid-cell"
                        data-grid-focus-cell="true"
                        data-row={r}
                        data-col={c}
                        data-outer={derived ? undefined : outerIndex}
                        tabIndex={isTabStop ? 0 : -1}
                        aria-label={label}
                        aria-pressed={isSelected}
                        title={label}
                        onClick={() => onSelectCell(r, c)}
                        onKeyDown={(e) => handleCellKeyDown(e, r, c, val)}
                        className={`w-full h-full flex items-center justify-end gap-1 px-2 border-r border-border-subtle/50 cursor-pointer select-none focus-visible:outline focus-visible:outline-2 focus-visible:outline-inset focus-visible:outline-text-bright ${cellStateClass(isSelected, isBlast, isModified)}`}
                      >
                        {renderCellContent(val, display, isBlast, isModified)}
                      </button>
                    </div>
                  );
                }

                const display = matrixEvidenceText(val, v => formatNumber(v, 4));
                const editableStateSuffix = formatAccessibleStateSuffix({
                  isNonFinite: val !== undefined && !Number.isFinite(val),
                  isModified,
                  isBlastRadius: isBlast,
                });
                const editableBaseLabel = val === undefined
                  ? `Outer ${outerIndex}, row ${r}, column ${c}; Unavailable`
                  : `Outer ${outerIndex}, row ${r}, column ${c}; Value ${display}`;
                const editableLabel = `${editableBaseLabel}${editableStateSuffix ? `; ${editableStateSuffix}` : ''}`;

                return (
                  <div
                    key={`cell-${r}-${c}`}
                    role="gridcell"
                    aria-colindex={c + 2}
                    aria-selected={isSelected}
                    aria-readonly={val === undefined}
                    aria-label={editableLabel}
                    title={editableLabel}
                    data-testid="editable-grid-cell"
                    data-grid-focus-cell="true"
                    data-row={r}
                    data-col={c}
                    tabIndex={isTabStop ? 0 : -1}
                    style={{
                      position: 'absolute',
                      top: 0,
                      left: HEADER_W + c * COL_W,
                      width: COL_W,
                      height: ROW_H,
                    }}
                    onClick={() => onSelectCell(r, c)}
                    onDoubleClick={() => startEditing(r, c, val)}
                    onKeyDown={(e) => handleCellKeyDown(e, r, c, val)}
                    className={`flex items-center justify-end gap-1 px-2 border-r border-border-subtle/50 cursor-pointer select-none focus-visible:outline focus-visible:outline-2 focus-visible:outline-inset focus-visible:outline-text-bright ${cellStateClass(isSelected, isBlast, isModified)}`}
                  >
                    {isEditing ? (
                      <input
                        type="text"
                        inputMode="decimal"
                        autoFocus
                        aria-label={`Edit outer ${outerIndex}, row ${r}, column ${c}`}
                        aria-invalid={draftError ? 'true' : undefined}
                        aria-describedby={draftError ? 'numeric-grid-cell-error' : undefined}
                        value={draft}
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) => {
                          setDraft(e.target.value);
                          if (draftError !== null) setDraftError(null);
                        }}
                        onBlur={() => {
                          if (skipBlurCommitRef.current) {
                            skipBlurCommitRef.current = false;
                            return;
                          }
                          commitDraft();
                        }}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') {
                            e.preventDefault();
                            e.stopPropagation();
                            if (commitDraft()) {
                              skipBlurCommitRef.current = true;
                              pendingFocusRef.current = { row: r, col: c };
                            }
                          } else if (e.key === 'Escape') {
                            e.preventDefault();
                            e.stopPropagation();
                            skipBlurCommitRef.current = true;
                            pendingFocusRef.current = { row: r, col: c };
                            setDraftError(null);
                            setEditingCell(null);
                          } else if (
                            e.key === 'ArrowUp' ||
                            e.key === 'ArrowDown' ||
                            e.key === 'ArrowLeft' ||
                            e.key === 'ArrowRight' ||
                            e.key === 'Home' ||
                            e.key === 'End' ||
                            e.key === 'PageUp' ||
                            e.key === 'PageDown' ||
                            e.key === 'F2'
                          ) {
                            e.stopPropagation();
                          }
                        }}
                        className={`w-full h-full bg-obsidian text-text-bright text-right px-1 border focus-visible:outline focus-visible:outline-2 focus-visible:outline-inset focus-visible:outline-text-bright ${
                          draftError ? 'border-status-hazard' : 'border-accent-cyan'
                        }`}
                      />
                    ) : (
                      renderCellContent(val, display, isBlast, isModified)
                    )}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
