import React, { useMemo, useRef, useState } from 'react';
import { formatNumber } from '../core/colormaps';
import { TensorRecord } from '../core/types';
import {matrixEvidence,matrixEvidenceText,patternScopeLabel,valueAt} from '../core/matrixEvidence';
import { formatAccessibleStateSuffix, VISUAL_ENCODING_TOKENS } from '../core/visualEncoding';
import { EncodingLegend } from './EncodingLegend';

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
  const [scrollPos, setScrollPos] = useState({ top: 0, left: 0 });
  const [editingCell, setEditingCell] = useState<{ row: number; col: number } | null>(null);
  const [draft, setDraft] = useState('');

  const ev=useMemo(()=>matrixEvidence(tensor,values,baseValues,outerIndex),[tensor,values,baseValues,outerIndex]);const {rows,cols,data,baseline,derived,offset,available,declared}=ev;

  const blastSet = useMemo(() => {
    const s = new Set<string>();
    for (const [r, c] of blastRadiusCoords) s.add(`${r}:${c}`);
    return s;
  }, [blastRadiusCoords]);

  const viewportRows = 28;
  const viewportCols = 14;
  const startRow = Math.max(0, Math.floor(scrollPos.top / ROW_H) - 2);
  const endRow = Math.min(rows - 1, startRow + viewportRows);
  const startCol = Math.max(0, Math.floor(scrollPos.left / COL_W) - 1);
  const endCol = Math.min(cols - 1, startCol + viewportCols);

  const visibleRows: number[] = [];
  for (let r = startRow; r <= endRow; r++) visibleRows.push(r);
  const visibleCols: number[] = [];
  for (let c = startCol; c <= endCol; c++) visibleCols.push(c);

  const baseOff=offset;

  const commitDraft = () => {
    if (!editingCell) return;
    const parsed = Number(draft);
    if (Number.isFinite(parsed)) {
      onCommitCellEdit(editingCell.row, editingCell.col, parsed);
    }
    setEditingCell(null);
  };

  return (
    <div className="w-full h-full flex flex-col bg-[#07090E]" data-testid="numeric-grid">
      <div className="px-3 py-2 border-b border-[#1E293B] bg-[#0E131D] flex items-center justify-between text-[11px] font-mono">
        <div className="text-[#94A3B8]">
          <span className="text-[#F8FAFC] font-semibold">{derived?"Derived WMAP tile grid":isReadOnly?"Read-only Matrix Inspector":"Virtualized Matrix Editor"}</span>
          <span className="mx-1.5 text-[#475569]">·</span>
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
          <div className="text-[#64748B]">
            {derived?patternScopeLabel(tensor.wmapTile!):isReadOnly?`Read-only source · ${available}/${declared} own positions`:`${available}/${declared} own positions · loaded cells only`}
          </div>
        </div>
      </div>

      {(isReadOnly || derived) && (
        <div className="px-3 py-1.5 border-b border-[#1E293B] text-[10px] font-mono text-[#94A3B8] flex flex-wrap gap-x-3 gap-y-1" data-testid="readonly-grid-selection">
          <span>{derived ? `Selected derived tile row ${selectedCell.row}, column ${selectedCell.col}` : `Selected outer ${outerIndex}, row ${selectedCell.row}, column ${selectedCell.col}`}</span>
          <span>Tab to rendered cells · Enter/Space selects only</span>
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
          style={{
            width: HEADER_W + cols * COL_W,
            height: ROW_H + rows * ROW_H,
            position: 'relative',
          }}
        >
          {/* Sticky Column Headers */}
          <div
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
              style={{
                position: 'sticky',
                left: 0,
                width: HEADER_W,
                height: ROW_H,
                zIndex: 30,
              }}
              className="inline-flex items-center justify-center bg-[#0E131D] border-r border-[#1E293B] text-[#64748B] text-[10px]"
            >
              r\c
            </div>
            {visibleCols.map((c) => (
              <div
                key={`ch-${c}`}
                style={{
                  position: 'absolute',
                  top: 0,
                  left: HEADER_W + c * COL_W,
                  width: COL_W,
                  height: ROW_H,
                }}
                className={`flex items-center justify-end pr-2 border-r border-[#1E293B] text-[10px] ${
                  selectedCell.col === c ? 'text-[#22D3EE] bg-[#141B29]' : 'text-[#64748B]'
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
              style={{
                position: 'absolute',
                top: ROW_H + r * ROW_H,
                left: 0,
                height: ROW_H,
                width: HEADER_W + cols * COL_W,
              }}
              className="border-b border-[#1E293B]/60"
            >
              {/* Sticky Row Header */}
              <div
                style={{
                  position: 'sticky',
                  left: 0,
                  width: HEADER_W,
                  height: ROW_H,
                  zIndex: 10,
                }}
                className={`inline-flex items-center justify-center bg-[#0E131D] border-r border-[#1E293B] text-[10px] ${
                  selectedCell.row === r ? 'text-[#22D3EE]' : 'text-[#64748B]'
                }`}
              >
                r{r}
              </div>

              {visibleCols.map((c) => {
                const idx = baseOff + r * cols + c;
                const val=valueAt(data,idx),baseVal=valueAt(baseline,idx);
                const isModified=val!==undefined&&baseVal!==undefined&&(Math.abs(val-baseVal)>1e-7||(Number.isNaN(val)&&!Number.isNaN(baseVal)));
                const isSelected = selectedCell.row === r && selectedCell.col === c;
                const isBlast = blastSet.has(`${r}:${c}`);
                const isEditing = editingCell?.row === r && editingCell?.col === c;

                if (isReadOnly || derived) {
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
                    <button
                      key={`cell-${r}-${c}`}
                      type="button"
                      data-testid="readonly-grid-cell"
                      data-row={r}
                      data-col={c}
                      data-outer={derived ? undefined : outerIndex}
                      aria-label={label}
                      aria-pressed={isSelected}
                      title={label}
                      style={{
                        position: 'absolute',
                        top: 0,
                        left: HEADER_W + c * COL_W,
                        width: COL_W,
                        height: ROW_H,
                      }}
                      onClick={() => onSelectCell(r, c)}
                      className={`flex items-center justify-end gap-1 px-2 border-r border-[#1E293B]/50 cursor-pointer select-none focus-visible:outline focus-visible:outline-2 focus-visible:outline-inset focus-visible:outline-[#F8FAFC] ${
                        isSelected
                          ? 'bg-[#06B6D4]/20 ring-1 ring-inset ring-[#22D3EE] text-[#F8FAFC]'
                          : isBlast
                            ? 'bg-[#F59E0B]/15 text-[#FDE68A] border-l-2 border-l-[#F59E0B] border-dashed'
                            : isModified
                              ? 'bg-[#F59E0B]/10 text-[#F59E0B] border-l-2 border-l-[#F59E0B]'
                              : 'hover:bg-[#141B29] text-[#CBD5E1]'
                      }`}
                    >
                      {isBlast && (
                        <span aria-hidden="true" className="text-[9px] font-bold text-[#FDE68A] shrink-0">
                          {VISUAL_ENCODING_TOKENS.blast_radius.glyph}
                        </span>
                      )}
                      {isModified && (
                        <span aria-hidden="true" className="text-[9px] font-bold text-[#F59E0B] shrink-0">
                          {VISUAL_ENCODING_TOKENS.modified.glyph}
                        </span>
                      )}
                      <span className={val===undefined?'text-[#64748B]':!Number.isFinite(val)?'text-[#F43F5E] font-semibold':''}>
                        {display}
                      </span>
                    </button>
                  );
                }

                const editableDisplay = matrixEvidenceText(val, v => formatNumber(v, 4));
                const editableStateSuffix = formatAccessibleStateSuffix({
                  isUnavailable: val === undefined,
                  isNonFinite: val !== undefined && !Number.isFinite(val),
                  isModified,
                  isBlastRadius: isBlast,
                });
                const editableLabel = `Row ${r}, column ${c}; ${editableDisplay}${editableStateSuffix ? `; ${editableStateSuffix}` : ''}`;

                return (
                  <div
                    key={`cell-${r}-${c}`}
                    data-testid="editable-grid-cell"
                    data-row={r}
                    data-col={c}
                    aria-label={editableLabel}
                    title={editableLabel}
                    style={{
                      position: 'absolute',
                      top: 0,
                      left: HEADER_W + c * COL_W,
                      width: COL_W,
                      height: ROW_H,
                    }}
                    onClick={() => onSelectCell(r, c)}
                    onDoubleClick={() => {
                      if (isReadOnly||derived||val===undefined) return;
                      onSelectCell(r, c);
                      setEditingCell({ row: r, col: c });
                      setDraft(String(val));
                    }}
                    className={`flex items-center justify-end gap-1 px-2 border-r border-[#1E293B]/50 cursor-pointer select-none ${
                      isSelected
                        ? 'bg-[#06B6D4]/20 ring-1 ring-inset ring-[#22D3EE] text-[#F8FAFC]'
                        : isBlast
                          ? 'bg-[#F59E0B]/15 text-[#FDE68A] border-l-2 border-l-[#F59E0B] border-dashed'
                          : isModified
                            ? 'bg-[#F59E0B]/10 text-[#F59E0B] border-l-2 border-l-[#F59E0B]'
                            : 'hover:bg-[#141B29] text-[#CBD5E1]'
                    }`}
                  >
                    {isEditing ? (
                      <input
                        type="text"
                        autoFocus
                        aria-label={`Edit ${editableLabel}`}
                        value={draft}
                        onChange={(e) => setDraft(e.target.value)}
                        onBlur={commitDraft}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') commitDraft();
                          else if (e.key === 'Escape') setEditingCell(null);
                        }}
                        className="w-full h-full bg-[#07090E] text-[#F8FAFC] text-right outline-none px-1 border border-[#06B6D4]"
                      />
                    ) : (
                      <>
                        {isBlast && (
                          <span aria-hidden="true" className="text-[9px] font-bold text-[#FDE68A] shrink-0">
                            {VISUAL_ENCODING_TOKENS.blast_radius.glyph}
                          </span>
                        )}
                        {isModified && (
                          <span aria-hidden="true" className="text-[9px] font-bold text-[#F59E0B] shrink-0">
                            {VISUAL_ENCODING_TOKENS.modified.glyph}
                          </span>
                        )}
                        <span className={val===undefined?'text-[#64748B]':!Number.isFinite(val)?'text-[#F43F5E] font-semibold':''}>
                          {editableDisplay}
                        </span>
                      </>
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
