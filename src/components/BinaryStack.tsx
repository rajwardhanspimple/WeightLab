import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { ArrowLeft, ChevronLeft, ChevronRight, Layers, RotateCcw } from 'lucide-react';
import {
  binary, binaryRows, canFlipByte, EDIT_BYTES, pageStart, STACK_SIZE, stackStart,
} from '../core/binaryStack';
import { byteIndexForPhysicalCell, describeTensorByte } from '../core/tensorEditor3DLayout';
import { physicalStorageGroups, STORED_ROLE_ORDER } from '../core/storageTopology';
import { buildPhysicalMoEInventory, type PhysicalMoERow } from '../core/physicalMoEInventory';
import type { TensorRecord } from '../core/types';
import { formatBytes } from '../core/colormaps';
import {
  type ProvenanceState,
  provenanceToEncodingKey,
  resolveTensorByteProvenance,
} from '../core/provenance';
import { getEncodingToken } from '../core/visualEncoding';
import type { WeightLabStore } from '../state/useWeightLabStore';
import { AccessibleStatusBadge } from './EncodingLegend';
import './binaryStack.css';

type Style = CSSProperties & Record<`--${string}`, number | string>;
type Props = { store: WeightLabStore; synthetic: boolean; initialOpened?: string | null };

const hex = (value: number) => '0x' + value.toString(16).toUpperCase().padStart(2, '0');

export default function BinaryStack({ store, synthetic, initialOpened = null }: Props) {
  const { model, activeTensor, selectTensor, getResolvedDtype, getResolvedRawBytes, modifiedTensorNames, windowedTensors } = store;
  const groups = useMemo(() => physicalStorageGroups(model?.tensors ?? []), [model]);
  const [mode, setMode] = useState<'Layers' | 'Tensors' | 'Experts'>(groups.length > 1 ? 'Layers' : 'Tensors');
  const [layerKey, setLayerKey] = useState('');
  const [slot, setSlot] = useState(0);
  const [projection, setProjection] = useState<PhysicalMoERow>();
  const inventory = useMemo(() => mode === 'Experts' && model ? buildPhysicalMoEInventory(model) : null, [mode, model]);
  const [opened, setOpened] = useState<string | null>(initialOpened);
  const [angle, setAngle] = useState(-26);
  const [pitch, setPitch] = useState(58);
  const [hover, setHover] = useState<string>();
  const root = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; angle: number; pitch: number; moved: boolean } | null>(null);
  const isolated = !!activeTensor && opened === activeTensor.name;
  useEffect(() => {
    if (!isolated) setOpened(null);
  }, [isolated]);
  useEffect(() => {
    if (!isolated) return;
    const escape = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !e.defaultPrevented && !document.querySelector('dialog[open]') &&
          !root.current?.closest('[inert]')) close();
    };
    window.addEventListener('keydown', escape);
    return () => window.removeEventListener('keydown', escape);
  }, [isolated]);
  if (!model || !activeTensor) return <p className="p-6">No tensors in this file.</p>;

  const currentLayer = groups.find(g => g.members.includes(activeTensor))!;
  const scoped = mode === 'Tensors' && currentLayer.key === layerKey;
  const tensors = scoped ? currentLayer.members : model.tensors;
  const whole = mode === 'Layers';
  const experts = mode === 'Experts';
  const expertLayer = inventory?.layers.find(l => l.ordinal === currentLayer.ordinal) ?? inventory?.layers[0];
  const available = expertLayer?.rows.filter(r => r.slot === slot || r.slot === null) ?? [];
  const entries = whole ? groups.map(g => g.members[0]) : experts ?
    available.map(row => model.tensors.find(t => t.name === row.name)!) : tensors;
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
  function close() {
    setOpened(null);
    requestAnimationFrame(() => root.current?.querySelector<HTMLButtonElement>('.bs-label.is-active')?.focus());
  };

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
    <div ref={root} className="bs-view" data-isolated={isolated} data-provenance={headerProvenance} data-testid="binary-stack"
      onKeyDown={e => {
        if (e.key === 'Escape' && isolated) { e.preventDefault(); close(); }
      }}>
      <div className="bs-heading">
        {isolated && <button className="bs-back" onClick={close} title="Return to stack (Esc)">
          <ArrowLeft size={16} /> Stack
        </button>}
        <div>
          <div className="bs-title-row">
            <h2 title={isolated ? activeTensor.name : model.fileName}>
              {isolated ? activeTensor.name : model.fileName}
            </h2>
            <AccessibleStatusBadge
              tokenKey={provenanceToEncodingKey(headerProvenance)}
              className="bs-prov-badge"
            />
          </div>
          <p>
            {isolated ? [getResolvedDtype(activeTensor.name), activeTensor.logicalShape.join(' × ') || 'Scalar',
              projection ? projection.role + ' · ' + (projection.slot ?? 'shared') : formatBytes(activeRaw.length) + ' loaded',
              getEncodingToken(provenanceToEncodingKey(headerProvenance)).label].join('  ·  ')
              : [model.formatVersion, tensors.length.toLocaleString() + ' tensors', formatBytes(model.byteSize),
                synthetic ? 'Synthetic offline fixture' : model.isReadOnly ? 'Read only' : model.isDiskBacked ? 'Streamed' : 'Local file'].join('  ·  ')}
          </p>
        </div>
      </div>
      {!isolated && <div className="bs-modes">
        {(['Layers', 'Tensors', 'Experts'] as const).map(value => <button key={value}
          aria-pressed={mode === value} onClick={() => {setMode(value); setLayerKey(''); setSlot(0); setProjection(undefined); setHover(undefined);}}>
          {value}</button>)}
        {scoped && <span>{currentLayer.label}</span>}
        {experts && expertLayer && <>
          <select aria-label="Expert layer" value={expertLayer.ordinal} onChange={e => {
            const layer = inventory!.layers.find(l => l.ordinal === Number(e.target.value))!;
            if (layer.rows.length) selectTensor(layer.rows[0].name);
            setSlot(0);
          }}>{inventory!.layers.map(l => <option key={l.ordinal} value={l.ordinal}>Layer {l.ordinal}</option>)}</select>
          <input aria-label="Expert slot" type="number" min="0" max={expertLayer.slots - 1} value={slot}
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
          const label = layer ? layer.label : row ? row.role + ' · ' + (row.slot === null ? 'shared' : 'expert ' + slot) : t.name;
          const highlighted = hover ? hover === label : active;
          const raw = getResolvedRawBytes(t.name);
          const rows = row && t.dtype !== getResolvedDtype(t.name) ? [] : row ? binaryRows(expertPreview(t, raw, row)) : binaryRows(raw, t.previewBytes);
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
          return (
            <div className={'bs-level' + (highlighted ? ' is-lit' : '')} key={label}
              style={{ '--i': i, '--level': level, '--away': i < selected - start ? -1 : 1 } as Style}>
              <div className={'bs-plane' + (active ? ' is-active' : '')} aria-hidden="true" data-plane={t.name} data-index={index} data-provenance={planeProvenance}
                onPointerEnter={() => setHover(label)} onPointerLeave={() => setHover(undefined)}>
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
                onPointerEnter={() => setHover(label)} onPointerLeave={() => setHover(undefined)}
                onFocus={() => setHover(label)} onBlur={() => setHover(undefined)}
                aria-label={(layer ? 'Inspect ' : 'Isolate ') + label} title={label} onClick={() => inspect(index)}>
                <strong>{label}</strong>
                <small>{layer ? layer.members.length + ' tensors · ' + formatBytes(layer.members.reduce((n,t) => n + t.byteLength, 0)) : getResolvedDtype(t.name) + ' · ' + ((row?.shape ?? t.logicalShape).join(' × ') || 'Scalar')}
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
      ) : <BitPlanes key={activeTensor.name + ':' + getResolvedDtype(activeTensor.name)} store={store} synthetic={synthetic} projection={projection} conflict={expertLayer?.conflicting} />}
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
  const current = cursor < length * 8 ? cursor : lower * 8;
  const offset = Math.floor(current / 8);
  const start = lower + pageStart(offset - lower, length - lower);
  const end = Math.min(length, start + EDIT_BYTES);
  const locked = !!conflict || !!model?.isReadOnly || store.layerBinaryOverrides.has(t.name) || store.expertSliceOverlays.size > 0 || t.isRawOnly || !!t.wmapTile || hydratingTensorName === t.name;
  if (projection && (projection.address.kind !== 'contiguous' || dtype !== t.dtype)) {
    return <div className="bs-empty" data-provenance="unavailable_bytes">
      <AccessibleStatusBadge tokenKey="provenance_unavailable_bytes" className="bs-prov-badge" />
      <p>Non-contiguous or converted layout. Inspect the source in MoE 3D.</p>
    </div>;
  }
  if (length <= lower) return <div className="bs-empty" role="status" data-provenance="unavailable_bytes">
    <AccessibleStatusBadge tokenKey="provenance_unavailable_bytes" className="bs-prov-badge" />
    <p>{hydratingTensorName === t.name ? 'Loading tensor bytes…' : 'No loaded weight bytes for this tensor. Return to the stack or inspect its metadata.'}</p>
  </div>;
  const describe = (index: number) => describeTensorByte(t, dtype, raw, base, activeFloats, index);
  const focus = hover !== undefined && hover >= start * 8 && hover < end * 8 ? hover : current;
  const byte = Math.floor(focus / 8);
  const bit = 7 - (focus % 8);
  const info = describe(byte);
  const editable = (i: number) => canFlipByte(i, length, info.blockBytes, locked);
  const select = (position: number) => {
    setCursor(position);
    const d = describe(Math.floor(position / 8));
    if (d.decodedAvailable) {
      store.setSelectedRegion(prev => ({ ...prev, outerIndex: d.outerIndex }));
      store.setSelectedCell({ row: d.row, col: d.col });
    }
  };
  function go(index: number) {
    if (!Number.isInteger(index) || index < lower || index >= length) return;
    setHover(undefined);
    select(index * 8);
  }
  return (
    <div className="bs-detail" data-testid="binary-detail" data-provenance={detailProvenance}>
      <button className="bs-flat" aria-pressed={flat} onClick={() => setFlat(!flat)}>{flat ? '3D view' : 'Flat view'}</button>
      <div className="bs-readout" role="status">
        <span>Byte {byte} · b{bit}</span>
        <strong>{hex(raw[byte])}{editable(byte) && <> → {hex(raw[byte] ^ (1 << bit))}</>}</strong>
        <span>{info.representativeSharedBlock ? 'Shared block ' + info.blockIndex : info.roleLabel}</span>
        {info.decodedAvailable && <span>Value {info.decodedLabel}</span>}
        <span className="bs-readout-prov" data-provenance={detailProvenance}>{detailToken.glyph} {detailToken.label}</span>
      </div>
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
          return <div key={address} className="bs-byte" data-provenance={detailProvenance} style={{ '--delay': Math.floor(index / 2) * 30 + 'ms' } as Style}>
            <div><span>+{address}</span><span>{hex(raw[address])}</span></div>
            <div className="bs-bits">
              {Array.from(bits, (value, i) => {
                const position = address * 8 + i;
                const changed = base && address < base.length && ((base[address] ^ raw[address]) & (128 >> i)) !== 0;
                return <button key={i} className="bs-bit" data-on={value} data-changed={!!changed}
                  data-cursor={position === current} data-address={address} data-bit={7 - i}
                  tabIndex={position === current ? 0 : -1} aria-disabled={!editable(address)}
                  aria-label={'Byte ' + address + ', bit ' + (7 - i) + ', ' + value + (changed ? ', changed' : '')}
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
      <div className="bs-footer">
        <div><b>{locked ? 'Read only' : 'Click a digit to flip it'}</b>
          <small>{windowedTensors.has(t.name) ? 'Loaded window only · ' : ''}{locked ? 'Inspect stored bytes' : 'Changes stay local until export'}</small>
        </div>
        <div className="bs-pager">
          <button aria-label="Previous bytes" disabled={start === lower} onClick={() => go(start - EDIT_BYTES)}><ChevronLeft size={16} /></button>
          <span>{start}–{end - 1} / {(length-lower).toLocaleString()} B</span>
          <button aria-label="Next bytes" disabled={end === length} onClick={() => go(end)}><ChevronRight size={16} /></button>
        </div>
        <form onSubmit={e => {
          e.preventDefault();
          go(Number(new FormData(e.currentTarget).get('byte')));
        }}>
          <input key={start} name="byte" type="number" aria-label="Byte offset" required min={lower} max={length - 1} defaultValue={offset} />
          <button type="submit">Go</button>
        </form>
      </div>
    </div>
  );
}
