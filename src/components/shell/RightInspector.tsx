import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Binary,
  Flame,
  Layers,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import { formatBytes, formatNumber } from '../../core/visualization/colormaps';
import { decodeIEEE754Bits, getDtypeSpecForName,exactWideScalarLabel,isWideSourceScalar,storedBlockAddress } from '../../core/formats/quantCodecs';
import {
  BlockInspectionResult,
  getMatrixDims,
  SliceRegion,
  TensorRecord,
  TensorStats,
} from '../../core/types';
import { BulkOpSpec } from '../../core/weightMath';
import {
  type BulkInputField,
  parseStrictFiniteNumber,
  validateBulkOpInputs,
} from '../../core/editing/numericInputValidation';
import {matrixEvidenceText,patternScopeLabel,valueAt} from '../../core/storage/matrixEvidence';
import { InlineAlert } from '../ui/InlineAlert';
import { useAnnounce } from '../a11y/LiveAnnouncer';
import { ActionButton } from '../ui';
import { TabList, TabPanel, useTabGroup } from '../ui/TabList';
import { ToggleChip } from '../ui/ToggleChip';
import { resolveGlossaryTerm } from '../../core/interface/glossary';
import { TermPopover } from '../ui/TermPopover';

interface RightInspectorProps {
  onInspect?: () => void;
  tensor: TensorRecord | null;
  resolvedDtype: string;
  isPromoted: boolean;
  isModified: boolean;
  isReadOnly: boolean;
  values: Float32Array;
  baseValues: Float32Array;
  baseRawBytes?:Uint8Array;
  stats: TensorStats | null;
  blockInspection: BlockInspectionResult | null;
  selectedCell: { row: number; col: number };
  selectedRegion: SliceRegion;
  blastRadiusCoords: [number, number][];
  onSelectCell: (row: number, col: number) => void;
  onSelectRegion: (region: SliceRegion) => void;
  onSetBlastRadius: (coords: [number, number][]) => void;
  onFlipScalarBit: (msbBitIndex: number) => void;
  onEditBlockField: (fieldId: string, newValue: number) => void;
  onEditSingleCellFloat: (row: number, col: number, newValue: number) => void;
  onRunBulkTransform: (op: BulkOpSpec, scope: 'slice' | 'tensor') => void;
  onPromotePrecision: (tensorName: string, targetDtype: 'F16' | 'Q8_0' | 'F32') => void;
  onRevertTensor: (tensorName: string) => void;
}

type InspectorTab = 'binary' | 'float' | 'precision';

export const RightInspector: React.FC<RightInspectorProps> = ({
  tensor,
  resolvedDtype,
  isPromoted,
  isModified,
  isReadOnly,
  values,
  baseValues,baseRawBytes,
  stats,
  blockInspection,
  selectedCell,
  selectedRegion,
  blastRadiusCoords,
  onSelectCell,
  onSelectRegion,
  onSetBlastRadius,
  onFlipScalarBit,
  onEditBlockField,
  onEditSingleCellFloat,
  onRunBulkTransform,
  onPromotePrecision,
  onInspect,
  onRevertTensor,
}) => {
  const announce = useAnnounce();
  const lastNonFiniteKeyRef = useRef<string | null>(null);
  const [tab, setTab] = useState<InspectorTab>('binary');
  const inspectorTabs = useTabGroup();
  const [cellDraft, setCellDraft] = useState('0');
  const [cellError, setCellError] = useState<string | null>(null);
  const [fieldDrafts, setFieldDrafts] = useState<Record<string, string>>({});

  // Bulk op state
  const [bulkKind, setBulkKind] = useState<BulkOpSpec['kind']>('scale');
  const [bulkScope, setBulkScope] = useState<'slice' | 'tensor'>('tensor');
  const [bulkDrafts, setBulkDrafts] = useState<Record<BulkInputField, string>>({
    factor: '1.1',
    delta: '0.01',
    clampMin: '-0.5',
    clampMax: '0.5',
    pruneThresh: '0.05',
    prunePct: '20',
    noiseSigma: '0.02',
    noiseSeed: '42',
    setVal: '0',
  });
  const [bulkError, setBulkError] = useState<string | null>(null);
  const [bulkInvalidFields, setBulkInvalidFields] = useState<BulkInputField[]>([]);

  const dims = tensor ? getMatrixDims(tensor.logicalShape) : { rows: 1, cols: 1, outerDims: [] };
  const flatIdx = selectedRegion.outerIndex * dims.rows * dims.cols + selectedCell.row * dims.cols + selectedCell.col;
  const ownCurrent=valueAt(values,flatIdx),ownBaseline=valueAt(baseValues,flatIdx);
  const wide=isWideSourceScalar(resolvedDtype);const exact=wide&&blockInspection?exactWideScalarLabel(resolvedDtype,blockInspection.blockBytes):null;
  const baseAddress=tensor&&baseRawBytes&&isWideSourceScalar(tensor.dtype)?storedBlockAddress(tensor.logicalShape,tensor.dtype,selectedCell.row,selectedCell.col,selectedRegion.outerIndex,baseRawBytes.length):null;const exactBase=baseAddress&&tensor&&baseRawBytes?exactWideScalarLabel(tensor.dtype,baseRawBytes.subarray(baseAddress.blockStartByte,baseAddress.blockEndByte)):null;
  const currentVal=wide?(exact?.numeric??NaN):(ownCurrent??NaN),baselineVal=ownBaseline??NaN;

  const ieee754 = useMemo(() => {
    if (!blockInspection) return null;
    const spec = getDtypeSpecForName(resolvedDtype);
    if (!spec.supportsBitEdit) return null;
    return decodeIEEE754Bits(blockInspection.blockBytes, resolvedDtype);
  }, [blockInspection, resolvedDtype]);

  useEffect(() => {
    setCellDraft(wide?(exact?.label??"Unavailable"):Number.isFinite(currentVal)?String(Number(currentVal.toFixed(6))):String(currentVal));
    setCellError(null);
  }, [currentVal, selectedCell.row, selectedCell.col, tensor?.name]);

  useEffect(() => {
    setBulkError(null);
    setBulkInvalidFields([]);
  }, [tensor?.name]);

  useEffect(() => {
    if (!blockInspection) return;
    const next: Record<string, string> = {};
    for (const f of blockInspection.fields) {
      next[f.id] =
        f.kind === 'scale' || f.kind === 'min'
          ? String(Number(f.decodedValue.toFixed(6)))
          : String(f.decodedValue);
    }
    setFieldDrafts(next);
  }, [blockInspection]);

  useEffect(() => {
    if (!ieee754 || (!ieee754.isNaN && !ieee754.isInf)) {
      lastNonFiniteKeyRef.current = null;
      return;
    }
    const key = `${tensor?.name ?? ''}:${selectedCell.row}:${selectedCell.col}:${ieee754.rawHex}`;
    if (lastNonFiniteKeyRef.current !== key) {
      lastNonFiniteKeyRef.current = key;
      announce(
        `Non-finite ${ieee754.isNaN ? 'NaN' : 'Infinity'} detected. Export guard will warn.`,
        'assertive',
      );
    }
  }, [ieee754, tensor?.name, selectedCell.row, selectedCell.col, announce]);

  if (!tensor) {
    return (
      <aside
        id="studio-inspector"
        tabIndex={-1}
        aria-label="Tensor Inspector"
        className="w-[336px] shrink-0 border-l border-border-subtle bg-surface flex items-center justify-center p-6 text-xs text-text-muted font-mono focus:outline-none"
      >
        <h2 className="sr-only">Tensor Inspector</h2>
        Select a tensor to open the Surgical Inspector.
      </aside>
    );
  }

  if(tensor.wmapTile){const tile=tensor.wmapTile,r=Math.min(tile.rows-1,selectedCell.row),c=Math.min(tile.cols-1,selectedCell.col),i=r*tile.cols+c,valid=tile.patternScope?.kind!=="unavailable";return <aside id="studio-inspector" tabIndex={-1} aria-label="Tensor Inspector" data-testid="right-inspector" className="w-[336px] shrink-0 border-l border-border-subtle bg-surface p-4 text-xs text-text-muted font-mono space-y-3 overflow-auto focus:outline-none"><h2 className="text-text-bright break-all font-mono">{tensor.name}</h2><div className="text-accent-cyan-bright">DERIVED WMAP · NO ORIGINAL RAW SCALAR</div><p>{patternScopeLabel(tile)}</p><p>Tile [{r}, {c}] · {tile.rows} × {tile.cols}</p><p>Signed mean: {matrixEvidenceText(valid?valueAt(tile.signedMean,i):undefined,formatNumber)}</p><p>Absolute peak: {matrixEvidenceText(valid?valueAt(tile.absMax,i):undefined,formatNumber)}</p><p>Standard deviation: {matrixEvidenceText(valid?valueAt(tile.stdDev,i):undefined,formatNumber)}</p><p>Read-only pooled pattern; no raw bit or scalar editing.</p></aside>;}
  const clearBulkError = () => {
    if (bulkError !== null) setBulkError(null);
    if (bulkInvalidFields.length > 0) setBulkInvalidFields([]);
  };

  const bulkInputProps = (field: BulkInputField) => {
    const invalid = bulkInvalidFields.includes(field);
    return {
      value: bulkDrafts[field],
      onChange: (e: React.ChangeEvent<HTMLInputElement>) => {
        const val = e.target.value;
        setBulkDrafts((prev) => ({ ...prev, [field]: val }));
        clearBulkError();
      },
      'aria-invalid': invalid ? ('true' as const) : undefined,
      'aria-describedby': bulkError && invalid ? 'bulk-transform-error' : undefined,
      className: `w-full bg-obsidian border rounded px-2 py-1 text-xs text-text-bright ${
        invalid
          ? 'border-status-hazard focus:border-status-hazard'
          : 'border-control-border hover:border-control-border-hover focus:border-accent-cyan'
      }`,
    };
  };

  const handleBulkApply = () => {
    if (wide) return;
    const validation = validateBulkOpInputs({ kind: bulkKind, ...bulkDrafts });
    if (!validation.ok) {
      setBulkError(validation.error);
      setBulkInvalidFields(validation.invalidFields);
      return;
    }
    setBulkError(null);
    setBulkInvalidFields([]);
    onRunBulkTransform(validation.op, bulkScope);
  };

  return (
    <aside
      id="studio-inspector"
      tabIndex={-1}
      aria-label="Tensor Inspector"
      className="w-[336px] shrink-0 border-l border-border-subtle bg-surface flex flex-col overflow-hidden focus:outline-none"
      data-testid="right-inspector"
    >
      {/* Active Tensor Header (zero-pill metadata) */}
      <div className="px-3.5 py-3 border-b border-border-subtle">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <h2 className="text-xs font-semibold text-text-bright font-mono truncate" title={tensor.name}>
              {tensor.name}
            </h2>
            <div className="text-[11px] font-mono text-text-muted mt-1 tabular-nums flex flex-wrap items-center gap-x-1.5 gap-y-0.5">
              <span className={`inline-flex items-center gap-1 ${isPromoted ? 'text-accent-cyan-bright' : 'text-text-primary'}`}>
                <span>{resolvedDtype}</span>
                {(() => {
                  const dtypeTerm = resolveGlossaryTerm(resolvedDtype);
                  return dtypeTerm ? <TermPopover term={dtypeTerm.id} /> : null;
                })()}
              </span>
              <span className="text-text-muted" aria-hidden="true">·</span>
              <span>[{tensor.logicalShape.join('×')}]</span>
              <span className="text-text-muted" aria-hidden="true">·</span>
              <span>{formatBytes(tensor.byteLength)}</span>
            </div>
          </div>
          {isModified && (
            <ActionButton
              variant="warning"
              onClick={() => onRevertTensor(tensor.name)}
              className="shrink-0 text-[10px] font-mono gap-1"
              title="Revert all changes on this tensor"
            >
              <RotateCcw className="w-3 h-3" aria-hidden="true" />
              Revert
            </ActionButton>
          )}
        </div>

        {onInspect && <button onClick={onInspect} className="mt-2 text-xs text-teal-300 underline">Check factuality</button>}
        {/* Active Expert / Outer Slice Selector for 3D+ MoE Tensors */}
        {dims.outerDims.length > 0 && (() => {
          const outerCount = dims.outerDims.reduce((a, b) => a * b, 1);
          return (
            <div className="mt-2 flex items-center justify-between text-[11px] font-mono tabular-nums bg-surface-elevated border border-border-subtle rounded px-2.5 py-1">
              <span className="text-text-muted">Expert / Slice</span>
              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  aria-label="Selected expert or outer slice"
                  min={0}
                  max={Math.max(0, outerCount - 1)}
                  value={selectedRegion.outerIndex}
                  onChange={(e) =>
                    onSelectRegion({
                      ...selectedRegion,
                      outerIndex: Math.max(0, Math.min(outerCount - 1, Number(e.target.value) || 0)),
                    })
                  }
                  className="w-14 min-h-6 bg-obsidian border border-control-border hover:border-control-border-hover rounded px-1 py-0.5 text-status-nominal text-center"
                />
                <span className="text-text-muted">/ {outerCount}</span>
              </div>
            </div>
          );
        })()}

        {/* Active Cell Coordinates */}
        <div className="mt-2.5 flex items-center justify-between text-[11px] font-mono tabular-nums bg-surface-elevated border border-border-subtle rounded px-2.5 py-1.5">
          <div className="flex items-center gap-1.5">
            <span className="text-text-muted">Cell</span>
            <input
              type="number"
              aria-label="Selected row"
              min={0}
              max={dims.rows - 1}
              value={selectedCell.row}
              onChange={(e) =>
                onSelectCell(Math.max(0, Math.min(dims.rows - 1, Number(e.target.value) || 0)), selectedCell.col)
              }
              className="w-12 min-h-6 bg-obsidian border border-control-border hover:border-control-border-hover rounded px-1 py-0.5 text-accent-cyan-bright text-center"
            />
            <span className="text-text-muted">,</span>
            <input
              type="number"
              aria-label="Selected column"
              min={0}
              max={dims.cols - 1}
              value={selectedCell.col}
              onChange={(e) =>
                onSelectCell(selectedCell.row, Math.max(0, Math.min(dims.cols - 1, Number(e.target.value) || 0)))
              }
              className="w-12 min-h-6 bg-obsidian border border-control-border hover:border-control-border-hover rounded px-1 py-0.5 text-accent-cyan-bright text-center"
            />
          </div>
          <div className="text-right">
            <span className={!Number.isFinite(currentVal) ? 'text-status-hazard font-semibold' : 'text-text-bright'}>
              {wide?(exact?.label??"Unavailable"):matrixEvidenceText(ownCurrent,formatNumber)}
            </span>
          </div>
        </div>

        {wide&&<div className="text-[10px] text-text-muted mt-1" data-testid="exact-wide-scalar-label">Exact selected raw scalar · Float32 projection for statistics/other previews; numeric/bulk conversion disabled to preserve wide source words.</div>}
        {/* Compact Tensor Health Strip */}
        {stats && (() => {
          const k = stats.excessKurtosis ?? 0;
          const outPct = stats.outlier4SigmaPct ?? 0;
          const hasNf = stats.nanCount + stats.infCount > 0;
          const stateLabel = hasNf
            ? (wide?'Preview NaN/Inf':'NaN/Inf')
            : k > 6 || outPct > 0.35
              ? 'Outliers'
              : stats.sparsity > 0.55
                ? 'Sparse'
                : 'Nominal';
          const stateColor = hasNf
            ? 'text-status-hazard-soft'
            : k > 6 || outPct > 0.35 || stats.sparsity > 0.55
              ? 'text-accent-amber-soft'
              : 'text-status-nominal-bright';
          return (
            <div
              data-testid="inspector-health-strip"
              className="mt-2 flex items-center justify-between text-[10px] font-mono tabular-nums px-2 py-1 rounded bg-surface-deep border border-border-subtle text-text-muted"
            >
              <span className="inline-flex flex-wrap items-center gap-x-1 gap-y-0.5">
                <span className="inline-flex items-center gap-1">
                  <span>RMS</span>
                  <TermPopover term="RMS" />
                  <span className="text-text-primary">{formatNumber(stats.rms, 3)}</span>
                </span>
                <span className="text-text-muted" aria-hidden="true">·</span>
                <span className="inline-flex items-center gap-1">
                  <span>κ</span>
                  <TermPopover term="κ" />
                  <span className={k > 6 ? 'text-accent-amber-soft' : 'text-text-primary'}>{k.toFixed(1)}</span>
                </span>
                <span className="text-text-muted" aria-hidden="true">·</span>
                <span className="inline-flex items-center gap-1">
                  <span>&gt;4σ</span>
                  <TermPopover term=">4σ" />
                  <span className={outPct > 0.35 ? 'text-accent-amber-soft' : 'text-text-primary'}>{outPct.toFixed(2)}%</span>
                </span>
              </span>
              <span className={`font-semibold ${stateColor}`}>{stateLabel}</span>
            </div>
          );
        })()}
      </div>

      {/* Mode Tabs */}
      <TabList
        idPrefix={inspectorTabs.idPrefix}
        ariaLabel="Tensor inspector modes"
        activeId={tab}
        onChange={setTab}
        className="grid grid-cols-3 border-b border-border-subtle bg-surface-deep text-[11px] font-mono"
        items={[
          {
            id: 'binary',
            label: (
              <>
                <Binary className="w-3.5 h-3.5" aria-hidden="true" />
                Bit/Block
              </>
            ),
          },
          {
            id: 'float',
            label: (
              <>
                <SlidersHorizontal className="w-3.5 h-3.5" aria-hidden="true" />
                Float/Bulk
              </>
            ),
          },
          {
            id: 'precision',
            label: (
              <>
                <Layers className="w-3.5 h-3.5" aria-hidden="true" />
                Precision
              </>
            ),
          },
        ]}
        tabClassName={(_item, active) =>
          `py-2 flex items-center justify-center gap-1.5 border-b-2 transition-colors ${
            active
              ? 'border-accent-cyan text-text-bright bg-surface'
              : 'border-transparent text-text-muted hover:text-text-on-tint'
          }`
        }
      />

      {/* Tab Content */}
      <TabPanel
        idPrefix={inspectorTabs.idPrefix}
        tabId={tab}
        className="flex-1 overflow-y-auto p-3.5 space-y-4"
      >
        {isReadOnly && (
          <div className="p-2.5 rounded bg-surface-elevated border border-accent-amber/40 text-[11px] text-accent-amber-soft font-mono">
            {tensor?.wmapTile?'Read-only .wmap topography snapshot (contains zero runnable weights). Editing controls are disabled.':'Read-only source. Editing controls are disabled.'}
          </div>
        )}

        {/* TAB 1: DIRECT BINARY / BIT & GGUF BLOCK INSPECTOR */}
        {tab === 'binary' && (
          <div className="space-y-4">
            {!blockInspection && (
              <div className="text-xs text-text-muted font-mono">
                {tensor?.wmapTile?'Raw binary block inspection is unavailable for .wmap LOD snapshots.':tensor?.source?'Own raw block bytes are not loaded at this coordinate yet. Select the exact tensor/cell to load its available source window.':'Own raw block bytes are unavailable for this tensor.'}
              </div>
            )}

            {/* Scalar IEEE-754 Bit Switch Panel */}
            {blockInspection && ieee754 && (
              <div className="space-y-3" data-testid="ieee754-bit-editor">
                <div className="flex items-center justify-between text-[11px] font-mono">
                  <h3 className="text-text-muted font-mono inline-flex items-center gap-1.5">
                    <span>IEEE-754 {resolvedDtype} Layout</span>
                    <TermPopover term="IEEE-754" />
                  </h3>
                  <span className="text-accent-cyan-bright tabular-nums">{ieee754.rawHex}</span>
                </div>

                {(ieee754.isNaN || ieee754.isInf) && (
                  <InlineAlert
                    severity="error"
                    announceMode="none"
                    className="p-2 text-[11px] font-mono flex items-center gap-2"
                  >
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-status-hazard" aria-hidden="true" />
                    <span>
                      Non-finite {ieee754.isNaN ? 'NaN' : '±Infinity'} detected. Export guard will warn.
                    </span>
                  </InlineAlert>
                )}

                {/* Sign Bit */}
                <div>
                  <div className="text-[10px] font-mono text-text-muted mb-1">Sign (1 bit)</div>
                  <div className="flex gap-1">
                    <button
                      type="button"
                      disabled={isReadOnly||ownCurrent===undefined}
                      onClick={() => onFlipScalarBit(0)}
                      className={`w-7 h-7 rounded font-mono text-xs font-semibold border transition-colors ${
                        ieee754.signBits[0] === 1
                          ? 'bg-accent-amber/25 border-accent-amber text-accent-amber-soft'
                          : 'bg-surface-elevated border-control-border text-text-muted hover:border-accent-amber'
                      }`}
                      title="Toggle sign bit (MSB 0)"
                    >
                      {ieee754.signBits[0] ?? 0}
                    </button>
                  </div>
                </div>

                {/* Exponent Bits */}
                <div>
                  <div className="text-[10px] font-mono text-text-muted mb-1">
                    Exponent ({ieee754.exponentBits.length} bits)
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {ieee754.exponentBits.map((bit, i) => (
                      <button
                        key={`exp-${i}`}
                        type="button"
                        disabled={isReadOnly||ownCurrent===undefined}
                        onClick={() => onFlipScalarBit(1 + i)}
                        className={`w-6 h-7 rounded font-mono text-xs border transition-colors ${
                          bit === 1
                            ? 'bg-accent-cyan/25 border-accent-cyan text-accent-cyan-bright'
                            : 'bg-surface-elevated border-control-border text-text-muted hover:border-accent-cyan'
                        }`}
                        title={`Toggle exponent bit #${1 + i}`}
                      >
                        {bit}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Mantissa Bits */}
                <div>
                  <div className="text-[10px] font-mono text-text-muted mb-1">
                    Mantissa ({ieee754.mantissaBits.length} bits)
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {ieee754.mantissaBits.map((bit, i) => {
                      const msb = 1 + ieee754.exponentBits.length + i;
                      return (
                        <button
                          key={`man-${i}`}
                          type="button"
                          disabled={isReadOnly||ownCurrent===undefined}
                          onClick={() => onFlipScalarBit(msb)}
                          className={`w-6 h-6 rounded font-mono text-[11px] border transition-colors ${
                            bit === 1
                              ? 'bg-status-nominal/20 border-status-nominal/60 text-status-nominal-soft'
                              : 'bg-surface-elevated border-control-border text-text-muted hover:border-control-border-hover'
                          }`}
                          title={`Toggle mantissa bit #${msb}`}
                        >
                          {bit}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="text-[10px] font-mono text-text-muted pt-1 border-t border-border-subtle tabular-nums">
                  File offset: 0x{blockInspection.physicalByteOffset.toString(16)} · Baseline: {isWideSourceScalar(tensor.dtype)?(exactBase?.label??"Unavailable"):matrixEvidenceText(ownBaseline,formatNumber)}
                </div>
              </div>
            )}

            {/* GGUF Quantized Block Field Inspector */}
            {blockInspection && !ieee754 && (
              <div className="space-y-3" data-testid="quant-block-inspector">
                <div className="bg-surface-elevated border border-border-subtle rounded p-2.5 text-[11px] font-mono tabular-nums space-y-1">
                  <div className="flex justify-between">
                    <span className="text-text-muted">Quant Block</span>
                    <span className="text-text-bright inline-flex items-center gap-1">
                      <span>#{blockInspection.blockIndex} ({blockInspection.dtype})</span>
                      {(() => {
                        const blockTerm = resolveGlossaryTerm(blockInspection.dtype);
                        return blockTerm ? <TermPopover term={blockTerm.id} /> : null;
                      })()}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-text-muted">Element in Block</span>
                    <span className="text-accent-cyan-bright">
                      {blockInspection.indexInBlock} / {blockInspection.blockElements}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-text-muted">Block Size · Offset</span>
                    <span className="text-text-on-tint">
                      {blockInspection.blockByteLength} B · 0x{blockInspection.physicalByteOffset.toString(16)}
                    </span>
                  </div>
                </div>

                {/* Blast Radius Highlight Toggle */}
                <ToggleChip
                  pressed={blastRadiusCoords.length > 0}
                  onClick={() =>
                    onSetBlastRadius(
                      blastRadiusCoords.length > 0 ? [] : blockInspection.blastRadiusCoords,
                    )
                  }
                  className={`w-full py-1.5 px-2.5 rounded border text-[11px] font-mono flex items-center justify-center gap-1.5 transition-colors ${
                    blastRadiusCoords.length > 0
                      ? 'bg-accent-amber/20 border-accent-amber text-accent-amber-soft'
                      : 'bg-surface-elevated border-control-border text-text-on-tint hover:border-accent-amber/60'
                  }`}
                >
                  <Flame className="w-3.5 h-3.5 text-accent-amber" aria-hidden="true" />
                  {blastRadiusCoords.length > 0
                    ? `Clear Blast Radius (${blastRadiusCoords.length} weights)`
                    : `Highlight Block Blast Radius (${blockInspection.blastRadiusCoords.length} weights)`}
                </ToggleChip>

                {/* Editable Quantized Block Fields */}
                <div className="space-y-2">
                  {blockInspection.fields.map((field) => {
                    const draft = fieldDrafts[field.id] ?? String(field.decodedValue);
                    return (
                      <div
                        key={field.id}
                        className="bg-surface-elevated border border-border-subtle rounded p-2.5 space-y-1.5"
                      >
                        <div className="flex items-center justify-between text-[11px] font-mono">
                          <span className="text-text-bright font-medium inline-flex items-center gap-1">
                            <span>{field.name}</span>
                            {(() => {
                              const fieldTerm = resolveGlossaryTerm(field.name);
                              return fieldTerm ? <TermPopover term={fieldTerm.id} /> : null;
                            })()}
                          </span>
                          <span className="text-[10px] text-text-muted">
                            {field.affectsSingleElement
                              ? '1 weight (zero bleed)'
                              : blockInspection.dtype === 'NVFP4' && field.id.startsWith('d_')
                                ? 'shared (16w)'
                                : `shared (${blockInspection.blockElements}w)`}
                          </span>
                        </div>
                        <div className="text-[10px] font-mono text-text-muted flex justify-between tabular-nums">
                          <span>
                            byte +{field.byteOffsetInBlock} · {field.bitLength}b
                          </span>
                          <span className="text-accent-cyan-bright">{field.rawHex}</span>
                        </div>
                        {field.editable && !isReadOnly&&!wide && (
                          <div className="flex items-center gap-1.5 pt-1">
                            <input
                              type="number"
                              step={field.kind === 'scale' || field.kind === 'min' ? '0.001' : '1'}
                              value={draft}
                              onChange={(e) =>
                                setFieldDrafts((prev) => ({ ...prev, [field.id]: e.target.value }))
                              }
                              aria-label={`Edit ${field.name}`}
                              className="flex-1 bg-obsidian border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright focus:border-accent-cyan"
                            />
                            <button
                              type="button"
                              onClick={() => {
                                const parsed = Number(draft);
                                if (Number.isFinite(parsed)) {
                                  onEditBlockField(field.id, parsed);
                                }
                              }}
                              className="px-2.5 py-1 rounded bg-accent-cyan/20 hover:bg-accent-cyan/30 border border-accent-cyan/50 text-accent-cyan-bright text-[11px] font-mono font-medium"
                            >
                              Patch
                            </button>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 2: DIRECT FLOAT, SLICE & BULK MATH OPS */}
        {tab === 'float' && (
          <div className="space-y-4">
            {/* Single Cell Direct Float Edit */}
            <div className="bg-surface-elevated border border-border-subtle rounded p-3 space-y-2">
              <div className="text-[11px] font-mono text-text-muted flex justify-between">
                <h3 className="font-mono">Direct Cell Value [{selectedCell.row}, {selectedCell.col}]</h3>
                <span className="text-text-muted">Base {isWideSourceScalar(tensor.dtype)?(exactBase?.label??"Unavailable"):formatNumber(baselineVal,4)}</span>
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  disabled={isReadOnly||ownCurrent===undefined||wide}
                  value={cellDraft}
                  onChange={(e) => {
                    setCellDraft(e.target.value);
                    if (cellError !== null) setCellError(null);
                  }}
                  aria-label="Direct cell float value"
                  aria-invalid={cellError ? 'true' : undefined}
                  aria-describedby={cellError ? 'direct-cell-float-error' : undefined}
                  className={`flex-1 bg-obsidian border rounded px-2 py-1.5 text-xs font-mono text-text-bright ${
                    cellError
                      ? 'border-status-hazard focus:border-status-hazard'
                      : 'border-control-border hover:border-control-border-hover focus:border-accent-cyan'
                  }`}
                />
                <button
                  type="button"
                  disabled={isReadOnly||ownCurrent===undefined||wide}
                  onClick={() => {
                    const res = parseStrictFiniteNumber(cellDraft, 'Cell value');
                    if (!res.ok) {
                      setCellError(res.error);
                      return;
                    }
                    setCellError(null);
                    onEditSingleCellFloat(selectedCell.row, selectedCell.col, res.value);
                  }}
                  className="px-3 py-1.5 rounded bg-accent-cyan hover:bg-accent-cyan-bright text-text-inverse text-xs font-semibold disabled:opacity-40"
                >
                  Set
                </button>
              </div>
              {cellError && (
                <InlineAlert
                  id="direct-cell-float-error"
                  severity="error"
                  announceMode="live"
                  data-testid="direct-cell-float-error"
                  className="px-2 py-1 text-[11px] font-mono"
                >
                  {cellError}
                </InlineAlert>
              )}
            </div>

            {/* Active Slice Coordinates */}
            <div className="bg-surface-elevated border border-border-subtle rounded p-3 space-y-2">
              <div className="flex items-center justify-between text-[11px] font-mono">
                <h3 className="text-text-muted font-mono">Slice Bounds</h3>
                <ActionButton
                  variant="ghost"
                  onClick={() =>
                    onSelectRegion({
                      rowStart: 0,
                      rowEnd: dims.rows - 1,
                      colStart: 0,
                      colEnd: dims.cols - 1,
                      outerIndex: selectedRegion.outerIndex,
                    })
                  }
                  className="px-1.5 text-[10px] font-mono text-accent-cyan-bright hover:underline"
                >
                  Full Matrix
                </ActionButton>
              </div>
              <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
                {(
                  [
                    ['Row Start', 'rowStart', dims.rows - 1],
                    ['Row End', 'rowEnd', dims.rows - 1],
                    ['Col Start', 'colStart', dims.cols - 1],
                    ['Col End', 'colEnd', dims.cols - 1],
                  ] as const
                ).map(([label, key, max]) => (
                  <label key={key} className="space-y-1">
                    <span className="text-[10px] text-text-muted">{label}</span>
                    <input
                      type="number"
                      min={0}
                      max={max}
                      value={selectedRegion[key]}
                      onChange={(e) =>
                        onSelectRegion({
                          ...selectedRegion,
                          [key]: Math.max(0, Math.min(max, Number(e.target.value) || 0)),
                        })
                      }
                      className="w-full bg-obsidian border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-text-bright"
                    />
                  </label>
                ))}
              </div>
            </div>

            {/* Bulk Math Operations */}
            <div className="bg-surface-elevated border border-border-subtle rounded p-3 space-y-2.5">
              <div className="flex items-center justify-between text-[11px] font-mono">
                <h3 className="text-text-bright font-medium font-mono">Bulk Math Transform</h3>
                <select
                  aria-label="Bulk operation scope"
                  value={bulkScope}
                  onChange={(e) => setBulkScope(e.target.value as 'slice' | 'tensor')}
                  className="bg-obsidian border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-[10px] text-accent-cyan-bright"
                >
                  <option value="tensor">Full Tensor</option>
                  <option value="slice">Active Slice</option>
                </select>
              </div>

              <select
                aria-label="Bulk mathematical operation"
                value={bulkKind}
                onChange={(e) => {
                  setBulkKind(e.target.value as BulkOpSpec['kind']);
                  clearBulkError();
                }}
                className="w-full bg-obsidian border border-control-border hover:border-control-border-hover rounded px-2 py-1.5 text-xs font-mono text-text-bright"
              >
                <option value="scale">Scale (w × factor)</option>
                <option value="shift">Shift (w + delta)</option>
                <option value="clamp">Clamp ([min, max])</option>
                <option value="prune_threshold">Magnitude Prune (|w| &lt; τ → 0)</option>
                <option value="prune_percent">Magnitude Prune (bottom P% → 0)</option>
                <option value="gaussian_noise">Seeded Gaussian Noise (σ)</option>
                <option value="set">Set Constant Value</option>
              </select>

              {bulkKind === 'scale' && (
                <label className="block text-[11px] font-mono space-y-1">
                  <span className="text-text-muted">Scale Factor</span>
                  <input type="number" step="0.05" {...bulkInputProps('factor')} />
                </label>
              )}
              {bulkKind === 'shift' && (
                <label className="block text-[11px] font-mono space-y-1">
                  <span className="text-text-muted">Additive Delta</span>
                  <input type="number" step="0.005" {...bulkInputProps('delta')} />
                </label>
              )}
              {bulkKind === 'clamp' && (
                <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
                  <label className="space-y-1">
                    <span className="text-text-muted">Min</span>
                    <input type="number" step="0.05" {...bulkInputProps('clampMin')} />
                  </label>
                  <label className="space-y-1">
                    <span className="text-text-muted">Max</span>
                    <input type="number" step="0.05" {...bulkInputProps('clampMax')} />
                  </label>
                </div>
              )}
              {bulkKind === 'prune_threshold' && (
                <label className="block text-[11px] font-mono space-y-1">
                  <span className="text-text-muted">Threshold τ (zero if |w| &lt; τ)</span>
                  <input type="number" step="0.01" min="0" {...bulkInputProps('pruneThresh')} />
                </label>
              )}
              {bulkKind === 'prune_percent' && (
                <label className="block text-[11px] font-mono space-y-1">
                  <span className="text-text-muted">Sparsity Target (%)</span>
                  <input type="number" min="1" max="99" {...bulkInputProps('prunePct')} />
                </label>
              )}
              {bulkKind === 'gaussian_noise' && (
                <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
                  <label className="space-y-1">
                    <span className="text-text-muted">Sigma (σ)</span>
                    <input type="number" step="0.005" {...bulkInputProps('noiseSigma')} />
                  </label>
                  <label className="space-y-1">
                    <span className="text-text-muted">PRNG Seed</span>
                    <input type="number" {...bulkInputProps('noiseSeed')} />
                  </label>
                </div>
              )}
              {bulkKind === 'set' && (
                <label className="block text-[11px] font-mono space-y-1">
                  <span className="text-text-muted">Constant Value</span>
                  <input type="number" step="0.01" {...bulkInputProps('setVal')} />
                </label>
              )}

              {bulkError && (
                <InlineAlert
                  id="bulk-transform-error"
                  severity="error"
                  announceMode="live"
                  data-testid="bulk-transform-error"
                  className="px-2 py-1 text-[11px] font-mono"
                >
                  {bulkError}
                </InlineAlert>
              )}

              <button
                type="button"
                disabled={isReadOnly||ownCurrent===undefined||wide}
                onClick={handleBulkApply}
                className="w-full py-1.5 rounded bg-accent-cyan hover:bg-accent-cyan-bright text-text-inverse text-xs font-semibold disabled:opacity-40"
              >
                Apply Transform
              </button>
            </div>
          </div>
        )}

        {/* TAB 3: PRECISION PROMOTION & HEX SUMMARY */}
        {tab === 'precision' && (
          <div className="space-y-4">
            <div className="bg-surface-elevated border border-border-subtle rounded p-3 space-y-2.5">
              <h3 className="flex items-center gap-1.5 text-xs font-semibold text-text-bright">
                <Sparkles className="w-3.5 h-3.5 text-accent-cyan" aria-hidden="true" />
                Mode 3: Precision Promotion
              </h3>
              <p className="text-[11px] text-text-muted leading-relaxed">
                Promote this quantized tensor to higher precision before surgical edits so streaming export writes exact float values without block re-quantization drift.
              </p>
              <div className="grid grid-cols-3 gap-1.5 pt-1">
                {(['F16', 'Q8_0', 'F32'] as const).map((target) => (
                  <button
                    key={target}
                    type="button"
                    disabled={isReadOnly||wide||resolvedDtype===target}
                    onClick={() => onPromotePrecision(tensor.name, target)}
                    className={`py-1.5 rounded font-mono text-xs border transition-colors ${
                      resolvedDtype === target
                        ? 'bg-accent-cyan/20 border-accent-cyan text-accent-cyan-bright'
                        : 'bg-obsidian border-control-border text-text-primary hover:border-accent-cyan disabled:opacity-40'
                    }`}
                  >
                    → {target}
                  </button>
                ))}
              </div>
            </div>

            {stats && (
              <div className="bg-surface-elevated border border-border-subtle rounded p-3 space-y-1.5 text-[11px] font-mono tabular-nums">
                <h3 className="text-text-muted font-semibold font-mono mb-1">Tensor Telemetry</h3>
                <div className="flex justify-between">
                  <span className="text-text-muted">RMS / L2</span>
                  <span className="text-text-primary">
                    {formatNumber(stats.rms, 4)} · {formatNumber(stats.l2Norm, 3)}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-text-muted">Range</span>
                  <span className="text-text-primary">
                    [{formatNumber(stats.min, 3)}, {formatNumber(stats.max, 3)}]
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-text-muted">Sparsity</span>
                  <span className="text-text-primary">{(stats.sparsity * 100).toFixed(2)}%</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-text-muted">Original Dtype</span>
                  <span className="text-text-primary">{tensor.dtype}</span>
                </div>
              </div>
            )}

            {blockInspection && (
              <div className="bg-surface-elevated border border-border-subtle rounded p-3 space-y-1.5">
                <h3 className="text-[10px] font-mono uppercase tracking-wider text-text-muted">
                  Raw Block Bytes (Hex)
                </h3>
                <div className="font-mono text-[10px] text-text-muted break-all leading-relaxed bg-obsidian p-2 rounded border border-border-subtle max-h-32 overflow-y-auto">
                  {Array.from(blockInspection.blockBytes.subarray(0, 64))
                    .map((b) => b.toString(16).padStart(2, '0'))
                    .join(' ')}
                  {blockInspection.blockBytes.byteLength > 64 ? ' …' : ''}
                </div>
              </div>
            )}
          </div>
        )}
      </TabPanel>
    </aside>
  );
};
