import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { AlertTriangle, ArrowLeft, ChevronLeft, ChevronRight, Layers, RotateCcw, Undo2 } from 'lucide-react';
import {
  availableStackModes, binary, binaryRows, canFlipByte, EDIT_BYTES,
  resolveRelativeByteOffset, scopedByteLength, slicePagerBounds, STACK_SIZE, stackStart,
  type BinaryStackMode,
  getBitPlaneLockReason, hasExpertSliceOverlayForTensor, resolveSyncedBitCursor,
  previewBitFlip, type NonFiniteKind,
} from '../core/binaryStack';
import { byteIndexForPhysicalCell, describeTensorByte } from '../core/tensorEditor3DLayout';
import { physicalStorageGroups, STORED_ROLE_ORDER } from '../core/storageTopology';
import { buildPhysicalMoEIndex, type PhysicalMoERow } from '../core/physicalMoEInventory';
import type { TensorRecord } from '../core/types';
import { formatBytes } from '../core/colormaps';
import {
  type ProvenanceState,
  provenanceToEncodingKey,
  resolveTensorByteProvenance,
} from '../core/provenance';
import { getEncodingToken } from '../core/visualEncoding';
import { getBitFieldInfo, getBitLegendForDtype } from '../core/bitFieldLayout';
import { resolveGlossaryTerm } from '../core/glossary';
import type { WeightLabStore } from '../state/useWeightLabStore';
import { InlineAlert } from './InlineAlert';
import { AccessibleStatusBadge, EncodingLegend } from './EncodingLegend';
import { TermPopover } from './TermPopover';
import './binaryStack.css';

type Style = CSSProperties & Record<`--${string}`, number | string>;
type Props = { store: WeightLabStore; synthetic: boolean; initialOpened?: string | null };

const hex = (value: number) => '0x' + value.toString(16).toUpperCase().padStart(2, '0');
const nonFiniteLabel = (kind: NonFiniteKind) =>
  kind === 'NaN' ? 'NaN' : kind === 'Infinity' ? '±Infinity' : 'NaN / ±Infinity';
const PROV_VARS: Record<ProvenanceState, Style> = {
  loaded_real_bytes: { '--pc': '#10b981', '--pf': '#a7f3d0', '--pb': '#06251c', '--ps': 'solid' },
  sampled_bytes: { '--pc': '#38bdf8', '--pf': '#bae6fd', '--pb': '#092136', '--ps': 'dotted' },
  synthetic_demo: { '--pc': '#f59e0b', '--pf': '#fde68a', '--pb': '#2a1b05', '--ps': 'dashed', '--ph': 'repeating-linear-gradient(-45deg,rgba(245,158,11,.15) 0 6px,transparent 6px 12px)' },
  structural_inference: { '--pc': '#22d3ee', '--pf': '#a5f3fc', '--pb': '#082530', '--ps': 'dashed' },
  measured_runtime_telemetry: { '--pc': '#34d399', '--pf': '#a7f3d0', '--pb': '#06251c', '--ps': 'solid' },
  unavailable_bytes: { '--pc': '#64748b', '--pf': '#e2e8f0', '--pb': '#161f2e', '--ps': 'dashed', '--ph': 'repeating-linear-gradient(-45deg,rgba(148,163,184,.16) 0 6px,transparent 6px 12px)' },
};

export default function BinaryStack({ store, synthetic, initialOpened = null }: Props) {
  const { model, activeTensor, selectTensor, getResolvedDtype, getResolvedRawBytes, modifiedTensorNames, windowedTensors } = store;
  const groups = useMemo(() => physicalStorageGroups(model?.tensors ?? []), [model]);
  const expertIndex = useMemo(() => (model ? buildPhysicalMoEIndex(model) : null), [model]);
  const hasExperts = (expertIndex?.layers.length ?? 0) > 0;
  const modes = availableStackModes(hasExperts);
  const [mode, setMode] = useState<BinaryStackMode>(groups.length > 1 ? 'Layers' : 'Tensors');
  const [layerKey, setLayerKey] = useState('');
  const [slot, setSlot] = useState(0);
  const [projection, setProjection] = useState<PhysicalMoERow>();
  const tensorByName = useMemo(() => {
    const map = new Map<string, TensorRecord>();
    if (model) {
      for (let i = 0; i < model.tensors.length; i++) {
        const t = model.tensors[i];
        map.set(t.name, t);
      }
    }
    return map;
  }, [model]);
  const [opened, setOpened] = useState<string | null>(initialOpened);
  const [angle, setAngle] = useState(-26);
  const [pitch, setPitch] = useState(58);
  const [hover, setHover] = useState<string>();
  const root = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; angle: number; pitch: number; moved: boolean } | null>(null);
  const isolated = !!activeTensor && opened === activeTensor.name;
  const currentLayer = activeTensor ? groups.find(g => g.members.includes(activeTensor)) : undefined;
  const scoped = mode === 'Tensors' && !!currentLayer && currentLayer.key === layerKey;
  const focusActive = () => requestAnimationFrame(() => root.current?.querySelector<HTMLButtonElement>('.bs-label.is-active')?.focus());
  const isBlocked = () => !!document.querySelector('dialog[open]') || !!root.current?.closest('[inert]');
  function close() { setOpened(null); focusActive(); }
  function leave(nextMode: BinaryStackMode = 'Layers') {
    setOpened(null); setLayerKey(''); setProjection(undefined); setHover(undefined);
    setMode(nextMode); focusActive();
  }
  function stepOut() { if (isolated) close(); else if (scoped) leave('Layers'); }
  useEffect(() => {
    if (!isolated) setOpened(null);
  }, [isolated]);
  useEffect(() => {
    if (!isolated && !scoped) return;
    const onEscape = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !e.defaultPrevented && !isBlocked()) { e.preventDefault(); stepOut(); }
    };
    window.addEventListener('keydown', onEscape);
    return () => window.removeEventListener('keydown', onEscape);
  }, [isolated, scoped]);
  if (!model || !activeTensor || !currentLayer) return <p className="p-6">No tensors in this file.</p>;

  const tensors = scoped ? currentLayer.members : model.tensors;
  const whole = mode === 'Layers';
  const experts = mode === 'Experts' && hasExperts;
  const expertLayer = experts && expertIndex
    ? ((currentLayer.ordinal !== null ? expertIndex.getLayerSummary(currentLayer.ordinal) : undefined) ?? expertIndex.layers[0])
    : undefined;
  const clampedSlot = expertLayer ? Math.min(slot, Math.max(0, expertLayer.slots - 1)) : slot;
  const available = expertLayer ? expertIndex!.getSlotRows(expertLayer.ordinal, clampedSlot) : [];
  const entries = whole ? groups.map(g => g.members[0]) : experts ?
    available.map(row => tensorByName.get(row.name)!).filter(Boolean) : tensors;
  const selected = whole ? groups.indexOf(currentLayer) : Math.max(0,
    experts ? available.findIndex(r => r.name === activeTensor.name && (!projection || r.role === projection.role))
      : entries.indexOf(activeTensor));
  const start = stackStart(selected, entries.length);
  const group = entries.slice(start, start + STACK_SIZE);
  const previous = () => selectTensor(entries[Math.max(0, start - 3)].name);
  const next = () => selectTensor(entries[Math.min(entries.length - 1, start + STACK_SIZE + 2)].name);
  const inspect = (i: number) => {
    const tensor = entries[i];
    if (whole) {
      const layer = groups[i];
      setLayerKey(layer.key);
      setMode('Tensors');
      if (layer !== currentLayer) selectTensor(tensor.name);
      setHover(undefined);
    } else {
      setProjection(experts ? available[i] : undefined);
      open(tensor.name);
    }
  };
  const open = (name: string) => {
    if (name !== activeTensor.name) selectTensor(name);
    setHover(undefined);
    setOpened(name);
    requestAnimationFrame(() => root.current?.querySelector<HTMLButtonElement>('.bs-back')?.focus());
  };

  const displayByteSize = scoped ? scopedByteLength(currentLayer.members) : model.byteSize;
  const headingTitle = isolated ? activeTensor.name : scoped ? currentLayer.label : model.fileName;
  const parentCrumb = isolated
    ? experts && projection
      ? { label: `Layer ${projection.layer} · ${projection.slot === null ? 'shared' : 'expert ' + projection.slot}`, onClick: close }
      : groups.length > 1
        ? { label: currentLayer.label, onClick: () => { setOpened(null); setProjection(undefined); setMode('Tensors'); setLayerKey(currentLayer.key); setHover(undefined); focusActive(); } }
        : null
    : null;

  const activeDtype = getResolvedDtype(activeTensor.name);
  const headingGlossaryTerm = isolated
    ? resolveGlossaryTerm(activeDtype)
    : resolveGlossaryTerm(model.formatVersion) ?? resolveGlossaryTerm(activeDtype);

  const activeRaw = getResolvedRawBytes(activeTensor.name);
  const activeLower = isolated ? (projection?.address.firstByte ?? 0) : 0;
  const activeSliceLength = isolated
    ? Math.max(0, (projection ? Math.min(activeRaw.length, activeLower + projection.byteLength) : activeRaw.length) - activeLower)
    : activeRaw.length;
  const headerProvenance: ProvenanceState = resolveTensorByteProvenance({
    synthetic,
    rawLength: activeSliceLength,
    expectedByteLength: isolated && projection ? projection.byteLength : activeTensor.byteLength,
    hasPreviewBytes: !isolated && Boolean(activeTensor.previewBytes?.length),
    isWindowed: windowedTensors.has(activeTensor.name),
    allowPreviewAsSample: !isolated,
  });

  return (
    <div ref={root} className="bs-view" data-isolated={isolated} data-scoped={scoped} data-provenance={headerProvenance} style={PROV_VARS[headerProvenance]} data-testid="binary-stack"
      onKeyDown={e => {
        if (e.key === 'Escape' && !e.defaultPrevented && (isolated || scoped) && !isBlocked()) {
          e.preventDefault(); stepOut();
        }
      }}>
      <div className="bs-heading">
        {(isolated || scoped) && (
          <button type="button" className="bs-back" onClick={stepOut}
            title={isolated ? 'Return to stack (Esc)' : 'Return to layers (Esc)'}>
            <ArrowLeft size={16} /> {isolated ? 'Stack' : 'Layers'}
          </button>
        )}
        <div>
          {(isolated || scoped) && (
            <nav className="bs-breadcrumbs" aria-label="Breadcrumb">
              <button type="button" onClick={() => leave(groups.length > 1 ? 'Layers' : 'Tensors')}>{model.fileName}</button>
              <span className="bs-crumb-sep" aria-hidden="true">/</span>
              {parentCrumb && <>
                <button type="button" onClick={parentCrumb.onClick}>{parentCrumb.label}</button>
                <span className="bs-crumb-sep" aria-hidden="true">/</span>
              </>}
              <span aria-current="location">{headingTitle}</span>
            </nav>
          )}
          <div className="bs-title-row">
            <h2 title={headingTitle}>
              {headingTitle}
            </h2>
            <AccessibleStatusBadge
              tokenKey={provenanceToEncodingKey(headerProvenance)}
              className="bs-prov-badge"
            />
          </div>
          <p className="bs-subtitle">
            <span>
              {isolated ? [activeDtype, activeTensor.logicalShape.join(' × ') || 'Scalar',
                projection ? projection.role + ' · ' + (projection.slot ?? 'shared') : formatBytes(activeRaw.length) + ' loaded',
                getEncodingToken(provenanceToEncodingKey(headerProvenance)).label].join('  ·  ')
                : [model.formatVersion, tensors.length.toLocaleString() + ' tensors', formatBytes(displayByteSize),
                  synthetic ? 'Synthetic offline fixture' : model.isReadOnly ? 'Read only' : model.isDiskBacked ? 'Streamed' : 'Local file'].join('  ·  ')}
            </span>
            {headingGlossaryTerm && <TermPopover term={headingGlossaryTerm.id} />}
          </p>
        </div>
      </div>
      {!isolated && <div className="bs-modes">
        {modes.map(value => <button key={value} type="button"
          aria-pressed={mode === value} onClick={() => {
            if (value === mode) return;
            setMode(value); setLayerKey(''); setSlot(0); setProjection(undefined); setHover(undefined);
          }}>
          {value}</button>)}
        {scoped && <>
          <span className="bs-scope-label">{currentLayer.label}</span>
          <button type="button" className="bs-clear-scope"
            onClick={() => { setLayerKey(''); setHover(undefined); }}
            title="Clear layer filter and show all tensors">
            All tensors ×
          </button>
        </>}
        {experts && expertLayer && <>
          <select aria-label="Expert layer" value={expertLayer.ordinal} onChange={e => {
            const nextOrdinal = Number(e.target.value);
            const firstRow = expertIndex!.getSlotRows(nextOrdinal, 0)[0] ?? expertIndex!.getLayerRows(nextOrdinal)[0];
            if (firstRow) selectTensor(firstRow.name);
            setSlot(0);
          }}>{expertIndex!.layers.map(l => <option key={l.ordinal} value={l.ordinal}>Layer {l.ordinal}</option>)}</select>
          <input aria-label="Expert slot" type="number" min="0" max={expertLayer.slots - 1} value={clampedSlot}
            onChange={e => {if (e.target.validity.valid) setSlot(Number(e.target.value));}} />
          <span>of {expertLayer.slots} slots</span>
        </>}
      </div>}
      {!isolated && experts && !entries.length && <div className="bs-empty">
        {expertLayer ? 'No stored projections for this slot.' : 'No supported expert tensors in this checkpoint.'}
      </div>}
      <div className="bs-stage" aria-label="3D tensor stack" role="group" inert={isolated}
        style={{ '--angle': angle + 'deg', '--pitch': pitch + 'deg', '--planes': group.length } as Style}
        onPointerDown={e => {
          if (e.button !== 0 || !e.isPrimary) return;
          drag.current = { x: e.clientX, y: e.clientY, angle, pitch, moved: false };
        }}
        onPointerMove={e => {
          const d = drag.current;
          if (!d || !e.buttons || !e.isPrimary) return;
          const dx = e.clientX - d.x, dy = e.clientY - d.y;
          if (!d.moved && Math.hypot(dx, dy) < 5) return;
          d.moved = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          setAngle(Math.max(-52, Math.min(52, d.angle + dx * 0.32)));
          setPitch(Math.max(34, Math.min(76, d.pitch + dy * 0.2)));
        }}
        onPointerCancel={() => { drag.current = null; }}
        onPointerUp={e => {
          if (drag.current && !drag.current.moved && e.isPrimary && e.button === 0) {
            const index = (e.target as HTMLElement).closest<HTMLElement>('[data-plane]')?.dataset.index;
            if (index !== undefined) inspect(Number(index));
          }
          drag.current = null;
        }}>
        {group.map((t, i) => {
          const index = i + start;
          const layer = whole ? groups[index] : null;
          const row = experts ? available[index] : null;
          const active = index === selected;
          const label = layer ? layer.label : row ? row.role + ' · ' + (row.slot === null ? 'shared' : 'expert ' + clampedSlot) : t.name;
          const highlighted = hover ? hover === label : active;
          const raw = getResolvedRawBytes(t.name);
          const td = getResolvedDtype(t.name);
          const rows = row && t.dtype !== td ? [] : row ? binaryRows(expertPreview(t, raw, row)) : binaryRows(raw, t.previewBytes);
          const planeProvenance: ProvenanceState = layer
            ? resolveLayerPlaneProvenance(layer.members, synthetic, getResolvedRawBytes, windowedTensors)
            : resolveTensorByteProvenance({
                synthetic,
                rawLength: raw.length,
                expectedByteLength: t.byteLength,
                hasPreviewBytes: Boolean(t.previewBytes?.length),
                isWindowed: windowedTensors.has(t.name),
              });
          const level = i - (group.length - 1) / 2;
          const focusLabel = () => setHover(label);
          const clearLabel = () => setHover(undefined);
          return (
            <div className={'bs-level' + (highlighted ? ' is-lit' : '')} key={label}
              style={{ '--i': i, '--level': level, '--away': i < selected - start ? -1 : 1 } as Style}>
              <div className={'bs-plane' + (active ? ' is-active' : '')} aria-hidden="true" data-plane={t.name} data-index={index} data-provenance={planeProvenance} data-p={planeProvenance !== 'loaded_real_bytes' ? '' : undefined} style={PROV_VARS[planeProvenance]}
                onPointerEnter={focusLabel} onPointerLeave={clearLabel}>
                {layer ? <div className="bs-lanes">{STORED_ROLE_ORDER.map((role, lane) => {
                  const members = layer.byRole.get(role);
                  if (!members) return null;
                  const first = members[0];
                  const prefix = getResolvedRawBytes(first.name);
                  const sample = prefix.length ? prefix : first.previewBytes;
                  return <div key={role} data-role={role} style={{ '--lane': [188,154,43,30,277,283,18,260,201,11,220][lane] } as Style}>
                    <b>{role}</b><span>{sample?.length ? Array.from(sample.subarray(0,36), binary).join(' ') : 'No preview'}</span>
                  </div>;
                })}</div> : <div className="bs-surface" style={{ '--columns': rows[0]?.length || 15 } as Style}>
                  {rows.length ? rows.map((row, k) => <span key={k}>{row}</span>) : <span>No preview</span>}
                </div>}
              </div>
              <button type="button" className={'bs-label' + (active ? ' is-active' : '')}
                onPointerEnter={focusLabel} onPointerLeave={clearLabel}
                onFocus={focusLabel} onBlur={clearLabel}
                aria-label={(layer ? 'Inspect ' : 'Isolate ') + label} title={label} onClick={() => inspect(index)}>
                <strong>{label}</strong>
                <small>{layer ? layer.members.length + ' tensors · ' + formatBytes(layer.members.reduce((n,t) => n + t.byteLength, 0)) : td + ' · ' + ((row?.shape ?? t.logicalShape).join(' × ') || 'Scalar')}
                  {(layer ? layer.members.some(member => modifiedTensorNames.has(member.name)) : modifiedTensorNames.has(t.name)) && <em> Edited</em>}
                </small>
                <ChevronRight size={16} />
              </button>
            </div>
          );
        })}
      </div>
      {!isolated ? (
        <>
          <div className="bs-controls">
            <button title="Rotate left" aria-label="Rotate left" onClick={() => setAngle(Math.max(-52, angle - 12))}>↶</button>
            <button title="Reset view" aria-label="Reset stack view" onClick={() => { setAngle(-26); setPitch(58); }}><RotateCcw size={15} /></button>
            <button title="Rotate right" aria-label="Rotate right" onClick={() => setAngle(Math.min(52, angle + 12))}>↷</button>
          </div>
          <div className="bs-footer">
            <div><b>{whole ? 'Pick a layer to see its tensors' : 'Pick a tensor to edit its bits'}</b>
              <small>{whole ? 'One binary sample per stored role' : 'Drag to rotate · Byte previews'}</small></div>
            <div className="bs-pager">
              <button disabled={start === 0} aria-label="Previous tensors" onClick={previous}><ChevronLeft size={16} /></button>
              <span>{group.length ? start + 1 : 0}–{start + group.length} / {entries.length}</span>
              <button disabled={start + group.length >= entries.length} aria-label="Next tensors" onClick={next}><ChevronRight size={16} /></button>
            </div>
            <button className="bs-primary" disabled={!entries.length} onClick={() => inspect(selected)}><Layers size={15} /> {whole ? "Inspect layer" : "Isolate tensor"}</button>
          </div>
        </>
      ) : <BitPlanes key={activeTensor.name + ':' + getResolvedDtype(activeTensor.name) + ':' + (projection ? projection.role + ':' + (projection.slot ?? 'shared') : '')} store={store} synthetic={synthetic} projection={projection} conflict={expertLayer?.conflicting} />}
    </div>
  );
}

function resolveLayerPlaneProvenance(
  members: TensorRecord[],
  synthetic: boolean,
  getResolvedRawBytes: (name: string) => Uint8Array,
  windowedTensors: Set<string>,
): ProvenanceState {
  let hasLoaded = false;
  let hasSampled = false;
  for (const m of members) {
    const raw = getResolvedRawBytes(m.name);
    const p = resolveTensorByteProvenance({
      synthetic,
      rawLength: raw.length,
      expectedByteLength: m.byteLength,
      hasPreviewBytes: Boolean(m.previewBytes?.length),
      isWindowed: windowedTensors.has(m.name),
    });
    if (p === 'synthetic_demo') return 'synthetic_demo';
    if (p === 'loaded_real_bytes') hasLoaded = true;
    else if (p === 'sampled_bytes') hasSampled = true;
  }
  if (hasLoaded) return 'loaded_real_bytes';
  if (hasSampled) return 'sampled_bytes';
  return 'unavailable_bytes';
}

function expertPreview(t: TensorRecord, raw: Uint8Array, row: PhysicalMoERow) {
  const bytes = raw.length ? raw : t.previewBytes;
  const {firstByte, byteLength, kind} = row.address;
  if (!bytes || kind !== 'contiguous') return new Uint8Array();
  return bytes.subarray(firstByte, firstByte + byteLength);
}

function BitPlanes({ store, synthetic, projection, conflict }: Pick<Props, 'store' | 'synthetic'> & {projection?: PhysicalMoERow; conflict?: boolean}) {
  const { model, activeTensor, getResolvedDtype, getResolvedRawBytes, getBaseRawBytes,
    selectedCell, selectedRegion, activeFloats, windowedTensors, hydratingTensorName } = store;
  const t = activeTensor!;
  const dtype = getResolvedDtype(t.name);
  const raw = getResolvedRawBytes(t.name);
  const base = dtype === t.dtype ? getBaseRawBytes(t.name) : undefined;
  const lower = projection?.address.firstByte ?? 0;
  const length = projection ? Math.min(raw.length, lower + projection.byteLength) : raw.length;
  const detailProvenance: ProvenanceState = resolveTensorByteProvenance({
    synthetic,
    rawLength: Math.max(0, length - lower),
    expectedByteLength: projection ? projection.byteLength : t.byteLength,
    hasPreviewBytes: false,
    isWindowed: windowedTensors.has(t.name),
    allowPreviewAsSample: false,
  });
  const detailToken = getEncodingToken(provenanceToEncodingKey(detailProvenance));
  const initial = byteIndexForPhysicalCell(t, dtype, selectedCell.row, selectedCell.col, selectedRegion.outerIndex, length);
  const [cursor, setCursor] = useState((projection ? lower : initial ?? 0) * 8);
  const [hover, setHover] = useState<number>();
  const [flat, setFlat] = useState(false);
  const pad = useRef<HTMLDivElement>(null);
  const token = `${selectedRegion.outerIndex}:${selectedCell.row}:${selectedCell.col}`;
  const emittedCell = useRef<string | null>(projection ? token : null);
  useEffect(() => {
    const prev = emittedCell.current;
    emittedCell.current = null;
    if (prev === token) return;
    const nextCursor = resolveSyncedBitCursor(initial, lower, length);
    if (nextCursor !== null) {
      setHover(undefined);
      setCursor(nextCursor);
    }
  }, [token, initial, lower, length]);
  const current = cursor >= lower * 8 && cursor < length * 8 ? cursor : lower * 8;
  const offset = Math.floor(current / 8);
  const { start, end, relStart, relEnd, relOffset, sliceLength } = slicePagerBounds(offset, lower, length);
  const lockReason = getBitPlaneLockReason(
    !!conflict,
    !!model?.isReadOnly,
    store.layerBinaryOverrides.has(t.name),
    hasExpertSliceOverlayForTensor(store.expertSliceOverlays.keys(), t.name),
    !!t.isRawOnly,
    !!t.wmapTile,
    hydratingTensorName === t.name,
  );
  const locked = lockReason !== null;
  if (projection && (projection.address.kind !== 'contiguous' || dtype !== t.dtype)) {
    return <div className="bs-empty" data-provenance="unavailable_bytes" data-p="" style={PROV_VARS.unavailable_bytes}>
      <AccessibleStatusBadge tokenKey="provenance_unavailable_bytes" className="bs-prov-badge" />
      <p>Non-contiguous or converted layout. Inspect the source in MoE 3D.</p>
    </div>;
  }
  if (length <= lower) return <div className="bs-empty" role="status" data-provenance="unavailable_bytes" data-p="" style={PROV_VARS.unavailable_bytes}>
    <AccessibleStatusBadge tokenKey="provenance_unavailable_bytes" className="bs-prov-badge" />
    <p>{hydratingTensorName === t.name ? 'Loading tensor bytes…' : 'No loaded weight bytes for this tensor. Return to the stack or inspect its metadata.'}</p>
  </div>;
  const describe = (index: number) => describeTensorByte(t, dtype, raw, base, activeFloats, index);
  const focus = hover !== undefined && hover >= start * 8 && hover < end * 8 ? hover : current;
  const byte = Math.floor(focus / 8);
  const msbBitIndex = focus % 8;
  const bit = 7 - msbBitIndex;
  const info = describe(byte);
  const focusedField = getBitFieldInfo(dtype, byte, msbBitIndex);
  const legendConfig = getBitLegendForDtype(dtype);
  const editable = (i: number) => canFlipByte(i, length, info.blockBytes, locked);
  const canEditFocused = editable(byte);
  const preview = previewBitFlip(
    t, dtype, raw, byte, bit, canEditFocused, info.elementIndex, info.isHeaderByte,
  );
  const cursorBit = 7 - (current % 8);
  const cursorInfo = offset === byte ? info : describe(offset);
  const cursorPreview = focus === current
    ? preview
    : previewBitFlip(
        t, dtype, raw, offset, cursorBit, editable(offset), cursorInfo.elementIndex, cursorInfo.isHeaderByte,
      );
  const activeNonFinite = preview.currentNonFinite ?? cursorPreview.currentNonFinite;
  const activeNonFiniteByte = preview.currentNonFinite ? byte : offset;
  const select = (position: number) => {
    setCursor(position);
    const d = describe(Math.floor(position / 8));
    if (d.decodedAvailable) {
      emittedCell.current = `${d.outerIndex}:${d.row}:${d.col}`;
      store.setSelectedRegion(prev => ({ ...prev, outerIndex: d.outerIndex }));
      store.setSelectedCell({ row: d.row, col: d.col });
    }
  };
  function go(index: number) {
    const next = resolveSyncedBitCursor(index, lower, length);
    if (next === null) return;
    setHover(undefined);
    select(next);
  }
  return (
    <div className="bs-detail" data-testid="binary-detail" data-provenance={detailProvenance} style={PROV_VARS[detailProvenance]}>
      <button className="bs-flat" aria-pressed={flat} onClick={() => setFlat(!flat)}>{flat ? '3D view' : 'Flat view'}</button>
      <div className="bs-readout" role="status" data-testid="binary-readout">
        <span>{projection ? `Byte ${byte} (slice +${byte - lower}) · b${bit}` : `Byte ${byte} · b${bit}`}{focusedField ? ' · ' + focusedField.label : ''}</span>
        <strong>{hex(raw[byte])}{canEditFocused && <> → {hex(raw[byte] ^ (1 << bit))}</>}</strong>
        <span data-testid="binary-role">{info.roleLabel}</span>
        <span className="bs-blast" data-testid="binary-blast-radius">
          Affects {info.blastRadiusCount} {info.blastRadiusCount === 1 ? 'weight' : 'weights'}
        </span>
        {preview.available ? (
          <span className="bs-preview" data-testid="binary-decoded-preview">
            {preview.entries.map((entry, idx) => (
              <span key={entry.label} className={entry.targeted ? 'is-targeted' : undefined}>
                {idx > 0 && <span className="bs-sep" aria-hidden="true"> · </span>}
                {entry.label} {entry.beforeText}
                {entry.afterText !== null && (entry.changed || entry.targeted) && <> → {entry.afterText}</>}
              </span>
            ))}
          </span>
        ) : info.decodedAvailable ? (
          <span>Value {info.decodedLabel}</span>
        ) : null}
        {preview.currentNonFinite && (
          <span className="bs-readout-warn is-error" data-testid="binary-readout-nonfinite">
            <AlertTriangle size={14} aria-hidden="true" />
            Non-finite {nonFiniteLabel(preview.currentNonFinite)}
          </span>
        )}
        {!preview.currentNonFinite && preview.projectedNonFinite && (
          <span className="bs-readout-warn is-warning" data-testid="binary-readout-projected-nonfinite">
            <AlertTriangle size={14} aria-hidden="true" />
            Warning: flip produces {nonFiniteLabel(preview.projectedNonFinite)}
          </span>
        )}
        <span className="bs-readout-prov" data-provenance={detailProvenance}>{detailToken.glyph} {detailToken.label}</span>
      </div>
      {activeNonFinite && (
        <InlineAlert
          severity="error"
          announceMode="live"
          data-testid="binary-nonfinite-alert"
          className="bs-alert"
        >
          <div className="bs-alert-body">
            <AlertTriangle size={15} aria-hidden="true" className="bs-alert-icon" />
            <span>
              Non-finite {nonFiniteLabel(activeNonFinite)} detected at Byte {activeNonFiniteByte}. Export guard will warn.
            </span>
          </div>
          {store.journal.length > 0 && (
            <button
              type="button"
              className="bs-alert-undo"
              data-testid="binary-nonfinite-undo"
              onClick={() => store.undo()}
            >
              <Undo2 size={14} aria-hidden="true" />
              Undo
            </button>
          )}
        </InlineAlert>
      )}
      {legendConfig && (
        <div className="bs-legend-bar" data-testid="binary-bit-legend">
          <span className="bs-legend-title">
            <span>{legendConfig.title}</span>
            {legendConfig.glossaryTerms[0] && <TermPopover term={legendConfig.glossaryTerms[0]} />}
          </span>
          <EncodingLegend
            items={legendConfig.items}
            ariaLabel={`${legendConfig.title} bit group legend`}
            compact
          />
          {legendConfig.glossaryTerms.length > 1 && (
            <span className="bs-legend-terms">
              {legendConfig.glossaryTerms.slice(1).map((termId) => (
                <span key={termId} className="bs-legend-term-item">
                  <span>{termId}</span>
                  <TermPopover term={termId} />
                </span>
              ))}
            </span>
          )}
        </div>
      )}
      <div className="bs-board" ref={pad} data-flat={flat} onPointerLeave={() => setHover(undefined)}
        onKeyDown={e => {
          const moves: Record<string, number> = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -8, ArrowDown: 8 };
          if (!(e.key in moves)) return;
          e.preventDefault();
          const target = current + moves[e.key];
          if (target < lower * 8 || target >= length * 8) return;
          setHover(undefined);
          select(target);
          requestAnimationFrame(() => pad.current?.querySelector<HTMLButtonElement>('[tabindex="0"]')?.focus());
        }}>
        {Array.from({ length: end - start }, (_, index) => {
          const address = start + index;
          const bits = binary(raw[address]);
          const byteField = getBitFieldInfo(dtype, address, 0);
          const isNibbleByte = byteField?.role === 'nibble';
          return <div key={address} className="bs-byte" data-provenance={detailProvenance} data-p={detailProvenance !== 'loaded_real_bytes' ? '' : undefined} data-byte-role={byteField?.role}
            style={{ ...PROV_VARS[detailProvenance], '--delay': Math.floor(index / 2) * 30 + 'ms' } as Style}>
            <div className="bs-byte-head">
              <span className="bs-byte-addr">+{address}</span>
              {byteField && <span className="bs-byte-tag" data-field={byteField.role}>{byteField.byteTag}</span>}
              <span className="bs-byte-hex">{hex(raw[address])}</span>
            </div>
            <div className="bs-bits" data-nibble={isNibbleByte || undefined}>
              {Array.from(bits, (value, i) => {
                const position = address * 8 + i;
                const changed = base && address < base.length && ((base[address] ^ raw[address]) & (128 >> i)) !== 0;
                const bitField = getBitFieldInfo(dtype, address, i);
                return <button key={i} className="bs-bit" data-on={value} data-changed={!!changed}
                  data-field={bitField?.role}
                  data-cursor={position === current} data-address={address} data-bit={7 - i}
                  tabIndex={position === current ? 0 : -1} aria-disabled={!editable(address)}
                  aria-label={'Byte ' + address + ', bit ' + (7 - i) + (bitField ? ', ' + bitField.label : '') + ', ' + value + (changed ? ', changed' : '')}
                  title={bitField ? `${bitField.label} bit (byte +${address}, b${7 - i})` : undefined}
                  onPointerEnter={() => setHover(position)}
                  onFocus={() => { setHover(undefined); setCursor(position); }}
                  onClick={() => {
                    select(position);
                    if (editable(address)) store.flipRawTensorBit(t.name, address, i);
                  }}>{value}</button>;
              })}
            </div>
          </div>;
        })}
      </div>
      {(focusedField || legendConfig) && (
        <p className="bs-tip" aria-live="polite" data-testid="binary-bit-tip">
          {focusedField?.tip ?? legendConfig?.defaultTip}
        </p>
      )}
      <div className="bs-footer">
        <div><b>{locked ? 'Read only' : 'Click a digit to flip it'}</b>
          <small>{windowedTensors.has(t.name) ? 'Loaded window only · ' : ''}{lockReason ?? 'Changes stay local until export'}</small>
        </div>
        <div className="bs-pager">
          <button aria-label="Previous bytes" disabled={start === lower} onClick={() => go(start - EDIT_BYTES)}><ChevronLeft size={16} /></button>
          <span>{relStart}–{relEnd} / {sliceLength.toLocaleString()} B</span>
          <button aria-label="Next bytes" disabled={end === length} onClick={() => go(end)}><ChevronRight size={16} /></button>
        </div>
        <form onSubmit={e => {
          e.preventDefault();
          const target = resolveRelativeByteOffset(Number(new FormData(e.currentTarget).get('byte')), lower, length);
          if (target !== null) go(target);
        }}>
          <input key={lower + ':' + offset} name="byte" type="number" aria-label={projection ? 'Slice byte offset' : 'Byte offset'} required min={0} max={Math.max(0, sliceLength - 1)} defaultValue={relOffset} />
          <button type="submit">Go</button>
        </form>
      </div>
    </div>
  );
}
