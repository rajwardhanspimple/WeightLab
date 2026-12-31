import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Binary,
  Box,
  Columns2,
  ExternalLink,
  Grid3X3,
  Pin,
  X,
} from 'lucide-react';
import {
  buildPhysicalMoEIndex,
  type PhysicalMoEIndex,
  type PhysicalMoELayer,
  type PhysicalMoERole,
  type PhysicalMoERow,
} from '../../core/storage/physicalMoEInventory';
import {
  comparePhysicalRows,
  computeOrbitBankRange,
  formatPhysicalAddress,
  MAX_PHYSICAL_PREVIEW_BYTES,
  ORBIT_BANK_SIZE,
  type PhysicalBytePreview,
  type PhysicalExpertPin,
  physicalRoleLabel,
  readPhysicalRowPreview,
  ROUTED_ROLES,
} from '../../core/storage/physicalMoEPreview';
import type { UnifiedModel } from '../../core/types';
import { formatBytes } from '../../core/visualization/colormaps';
import { Scene3DPhysicalMoEOrbit } from '../spatial/Scene3DPhysicalMoEOrbit';

const fmt = (x: number) => x.toLocaleString('en-US');

function findPinRow(
  inventory: PhysicalMoEIndex,
  pin: PhysicalExpertPin,
): PhysicalMoERow | undefined {
  return inventory.getLayerRows(pin.layer).find(
    (row) => row.slot === pin.slot && row.role === pin.role,
  );
}

function pinLabel(pin: PhysicalExpertPin): string {
  return pin.slot === null
    ? `L${pin.layer} · ${physicalRoleLabel(pin.role)} (Shared)`
    : `L${pin.layer} · E${pin.slot} · ${physicalRoleLabel(pin.role)}`;
}

function HexByteGrid({
  preview,
  loading,
  diffIndices,
  testId,
}: {
  preview: PhysicalBytePreview | null;
  loading: boolean;
  diffIndices?: Set<number>;
  testId?: string;
}) {
  if (loading) {
    return (
      <div className="p-2.5 rounded bg-obsidian border border-border-subtle text-[11px] font-mono text-text-muted">
        Reading bounded {MAX_PHYSICAL_PREVIEW_BYTES}-byte slice…
      </div>
    );
  }
  if (!preview || preview.bytes.byteLength === 0) {
    return (
      <div className="p-2.5 rounded bg-obsidian border border-border-subtle text-[11px] font-mono text-accent-amber-soft/90">
        {preview?.unavailableReason ?? 'No local byte preview available for this descriptor.'}
      </div>
    );
  }

  const bytes = preview.bytes;
  const rowCount = Math.ceil(bytes.byteLength / 16);

  return (
    <div
      className="rounded bg-obsidian border border-border-subtle p-2 font-mono text-[10px] leading-5 overflow-x-auto"
      data-testid={testId}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-text-muted pb-1.5 mb-1.5 border-b border-border-subtle">
        <span>
          {preview.kind === 'strided'
            ? `Strided sample: ${preview.sampledWords ?? 0}/${preview.totalWords ?? 0} words (${preview.wordBytes}B @ stride ${preview.strideBytes}B)`
            : `Contiguous slice: ${bytes.byteLength} / ${fmt(preview.totalByteLength)} B (bounded ≤ ${MAX_PHYSICAL_PREVIEW_BYTES} B)`}
        </span>
        <span className="text-accent-cyan-bright">
          0x{preview.startByte.toString(16).toUpperCase()}
        </span>
      </div>
      <div className="space-y-0.5 tabular-nums">
        {Array.from({ length: rowCount }, (_, rIdx) => {
          const offset = rIdx * 16;
          const slice = bytes.subarray(offset, Math.min(bytes.byteLength, offset + 16));
          return (
            <div key={rIdx} className="flex items-center gap-2">
              <span className="text-text-muted w-8 shrink-0">
                +{offset.toString(16).toUpperCase().padStart(2, '0')}
              </span>
              <div className="flex flex-wrap gap-1">
                {Array.from(slice, (b, cIdx) => {
                  const byteIdx = offset + cIdx;
                  const isDiff = diffIndices?.has(byteIdx) ?? false;
                  return (
                    <span
                      key={cIdx}
                      className={
                        isDiff
                          ? 'px-1 rounded bg-accent-amber/20 text-accent-amber-soft border border-accent-amber font-semibold'
                          : 'px-0.5 text-text-primary'
                      }
                    >
                      {b.toString(16).toUpperCase().padStart(2, '0')}
                    </span>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function PhysicalMoEWorkspace({
  model,
  inventory,
  name,
  openOther,
  onOpenTensorInStudio,
}: {
  model: UnifiedModel;
  inventory: PhysicalMoEIndex;
  name: string;
  openOther: () => void;
  onOpenTensorInStudio?: (tensorName: string) => void;
}) {
  const [viewMode, setViewMode] = useState<'orbit' | 'table'>('orbit');
  const [layer, setLayer] = useState(inventory.layers[0].ordinal);
  const [slot, setSlot] = useState<number | null>(0);
  const [picked, setPicked] = useState<PhysicalMoERole>('gate');
  const [copyStatus, setCopyStatus] = useState('');
  const [drawerOpen, setDrawerOpen] = useState(true);

  // Bounded 64-byte preview state for selected descriptor
  const [preview, setPreview] = useState<PhysicalBytePreview | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);

  // Side-by-side comparison state
  const [compareOpen, setCompareOpen] = useState(false);
  const [pinA, setPinA] = useState<PhysicalExpertPin | null>(null);
  const [pinB, setPinB] = useState<PhysicalExpertPin | null>(null);
  const [previewA, setPreviewA] = useState<PhysicalBytePreview | null>(null);
  const [previewB, setPreviewB] = useState<PhysicalBytePreview | null>(null);
  const [compareLoading, setCompareLoading] = useState(false);

  const allLayers = inventory.layers;
  const summary = inventory.getLayerSummary(layer) ?? allLayers[0];
  const current = useMemo<PhysicalMoELayer>(
    () => ({ ...summary, rows: inventory.getLayerRows(summary.ordinal) }),
    [inventory, summary],
  );
  const clampedSlot =
    slot === null ? null : Math.max(0, Math.min(slot, current.slots - 1));
  const numericSlotForNav = clampedSlot ?? 0;

  const slotMap = useMemo(() => {
    const result = new Map<number, Set<string>>();
    for (const r of current.rows) {
      if (r.slot === null) continue;
      const k = result.get(r.slot) ?? new Set<string>();
      k.add(r.role);
      result.set(r.slot, k);
    }
    return result;
  }, [current]);

  const sharedRows = useMemo(
    () => current.rows.filter((r) => r.slot === null),
    [current],
  );

  const routedRows = useMemo(
    () =>
      clampedSlot === null
        ? []
        : current.rows.filter((r) => r.slot === clampedSlot),
    [current, clampedSlot],
  );

  const selected: PhysicalMoERow | undefined = useMemo(() => {
    if (clampedSlot === null) {
      return sharedRows.find((r) => r.role === picked) ?? sharedRows[0];
    }
    return routedRows.find((r) => r.role === picked);
  }, [clampedSlot, sharedRows, routedRows, picked]);

  const bankIndex = Math.floor(numericSlotForNav / ORBIT_BANK_SIZE);
  const bank = computeOrbitBankRange(current.slots, bankIndex, ORBIT_BANK_SIZE);
  const from64 = Math.floor(numericSlotForNav / 64) * 64;
  const to64 = Math.min(current.slots, from64 + 64);

  // Load bounded 64-byte preview on demand for selected row
  useEffect(() => {
    let cancelled = false;
    if (!selected) {
      setPreview(null);
      setPreviewLoading(false);
      return;
    }
    setPreviewLoading(true);
    readPhysicalRowPreview(model, selected, MAX_PHYSICAL_PREVIEW_BYTES)
      .then((res) => {
        if (!cancelled) {
          setPreview(res);
          setPreviewLoading(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setPreview(null);
          setPreviewLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [model, selected]);

  // Comparison rows & synchronized bounded byte previews
  const rowA = useMemo(
    () => (pinA ? findPinRow(inventory, pinA) : undefined),
    [inventory, pinA],
  );
  const rowB = useMemo(
    () => (pinB ? findPinRow(inventory, pinB) : undefined),
    [inventory, pinB],
  );

  useEffect(() => {
    let cancelled = false;
    if (!compareOpen || (!rowA && !rowB)) {
      setPreviewA(null);
      setPreviewB(null);
      setCompareLoading(false);
      return;
    }
    setCompareLoading(true);
    Promise.all([
      rowA ? readPhysicalRowPreview(model, rowA, MAX_PHYSICAL_PREVIEW_BYTES) : Promise.resolve(null),
      rowB ? readPhysicalRowPreview(model, rowB, MAX_PHYSICAL_PREVIEW_BYTES) : Promise.resolve(null),
    ])
      .then(([resA, resB]) => {
        if (!cancelled) {
          setPreviewA(resA);
          setPreviewB(resB);
          setCompareLoading(false);
        }
      })
      .catch(() => {
        if (!cancelled) setCompareLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [model, compareOpen, rowA, rowB]);

  const comparison = useMemo(
    () => comparePhysicalRows(rowA, rowB, previewA?.bytes, previewB?.bytes),
    [rowA, rowB, previewA, previewB],
  );
  const diffSet = useMemo(
    () => new Set(comparison.differingByteIndices),
    [comparison.differingByteIndices],
  );

  const handleSelectOrbit = (nextSlot: number | null, nextRole: PhysicalMoERole) => {
    setSlot(nextSlot);
    setPicked(nextRole);
    setDrawerOpen(true);
  };

  const handlePinPrimary = () => {
    const nextPin: PhysicalExpertPin = {
      layer: current.ordinal,
      slot: clampedSlot,
      role: selected?.role ?? picked,
    };
    setPinA(nextPin);
    if (!pinB) {
      // Pre-populate a helpful default comparison target (next slot or first shared expert)
      const fallbackSlot =
        clampedSlot !== null && clampedSlot + 1 < current.slots
          ? clampedSlot + 1
          : clampedSlot !== null && sharedRows.length > 0
            ? null
            : 0;
      const fallbackRole: PhysicalMoERole =
        fallbackSlot === null ? (sharedRows[0]?.role ?? 'shared_gate_projection') : 'gate';
      setPinB({ layer: current.ordinal, slot: fallbackSlot, role: fallbackRole });
    }
    setCompareOpen(true);
  };

  const handlePinTarget = () => {
    const nextPin: PhysicalExpertPin = {
      layer: current.ordinal,
      slot: clampedSlot,
      role: selected?.role ?? picked,
    };
    if (!pinA) {
      setPinA(nextPin);
    } else {
      setPinB(nextPin);
    }
    setCompareOpen(true);
  };

  async function copy() {
    const value = {
      ...inventory,
      sourceFile: name,
      selectedLayer: current.ordinal,
      selectedSlot: clampedSlot,
      selectedRole: selected?.role ?? picked,
    };
    try {
      await navigator.clipboard.writeText(JSON.stringify(value, null, 2));
      setCopyStatus('Descriptor receipt copied');
    } catch {
      setCopyStatus('Clipboard not available');
    }
  }

  return (
    <div
      role="region"
      aria-label="Physical MoE Atlas"
      className="flex-1 min-w-0 overflow-y-auto bg-obsidian text-text-primary p-4"
      data-testid="physical-moe-inventory"
    >
      <div className="max-w-6xl mx-auto grid gap-4">
        {/* Header & Read-Only Safety Boundary */}
        <header className="border border-border-strong rounded-xl bg-surface p-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="min-w-0">
              <p className="text-[11px] uppercase tracking-[.2em] text-accent-cyan-bright font-semibold">
                Physical expert storage atlas
              </p>
              <h1 className="text-xl font-semibold break-all mt-1">{name}</h1>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setCompareOpen((v) => !v)}
                aria-pressed={compareOpen}
                data-testid="physical-moe-compare-toggle"
                className={`inline-flex items-center gap-1.5 px-3 py-2 border rounded-md text-xs cursor-pointer ${
                  compareOpen
                    ? 'border-accent-cyan-bright bg-surface-cyan text-accent-cyan-soft'
                    : 'border-control-border bg-surface text-text-primary hover:border-control-border-hover'
                }`}
              >
                <Columns2 className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Compare Experts</span>
              </button>
              <button
                type="button"
                onClick={openOther}
                className="px-3 py-2 border rounded-md border-control-border text-xs hover:bg-surface-elevated cursor-pointer"
              >
                Open other file
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mt-4 font-mono text-xs">
            <div className="bg-surface rounded p-2">
              <span className="text-text-muted">Layer descriptors</span>
              <b className="block text-lg">{allLayers.length}</b>
            </div>
            <div className="bg-surface rounded p-2">
              <span className="text-text-muted">Exact ranges</span>
              <b className="block text-lg">{fmt(inventory.totalRows)}</b>
            </div>
            <div className="bg-surface rounded p-2">
              <span className="text-text-muted">Gate/up/down sets</span>
              <b className="block text-lg">
                {fmt(allLayers.reduce((s, l) => s + l.completeProjectionSlots, 0))}
              </b>
            </div>
            <div className="bg-surface rounded p-2">
              <span className="text-text-muted">Runtime top-K</span>
              <b className="block text-base text-accent-amber-soft">Unknown</b>
            </div>
          </div>

          <p className="text-xs leading-relaxed text-text-on-tint mt-3">
            Original descriptor ranges only. Payload verification, token routing, expert scores, model completeness and edit compatibility are not established by this atlas.
          </p>
          <p className="text-xs mt-2 border-l-2 border-accent-amber pl-3 text-accent-amber-soft">
            Read-only original descriptor inventory. No whole-slot edits, target binding, or export authority is granted here.
          </p>
          <div className="flex flex-wrap gap-2 mt-3">
            <button
              type="button"
              onClick={() => void copy()}
              className="px-3 py-1.5 border border-accent-cyan/50 rounded-md text-accent-cyan-bright text-xs hover:bg-surface-cyan cursor-pointer"
            >
              Copy descriptor receipt
            </button>
            <span role="status" className="self-center text-xs text-accent-cyan-soft">
              {copyStatus}
            </span>
          </div>
        </header>

        {/* Main Navigation Toolbar + 3D Orbit / 2D Coverage Toggle */}
        <section className="border border-border-strong rounded-xl p-4 bg-surface-deep space-y-3">
          <div className="flex flex-wrap justify-between gap-3 items-end">
            <div className="flex flex-wrap gap-3 items-end">
              <label className="text-xs text-text-on-tint">
                Physical layer
                <select
                  aria-label="Physical MoE layer"
                  value={current.ordinal}
                  onChange={(e) => {
                    setLayer(+e.target.value);
                    setSlot(0);
                    setPicked('gate');
                  }}
                  className="block bg-surface border border-control-border rounded p-2 mt-1 text-white min-w-28"
                >
                  {allLayers.map((l) => (
                    <option key={l.ordinal} value={l.ordinal}>
                      Layer {l.ordinal}
                    </option>
                  ))}
                </select>
              </label>

              <label className="text-xs text-text-on-tint">
                Expert slot
                <input
                  aria-label="Physical expert slot"
                  type="number"
                  min={0}
                  max={current.slots - 1}
                  value={numericSlotForNav}
                  onChange={(e) => {
                    const n = e.target.valueAsNumber;
                    if (Number.isInteger(n) && n >= 0 && n < current.slots) {
                      setSlot(n);
                      if (picked.startsWith('shared_')) setPicked('gate');
                    }
                  }}
                  className="block w-24 bg-surface border border-control-border rounded p-2 mt-1 text-white"
                />
              </label>

              <div className="text-xs text-text-on-tint pb-1">
                Slots:{' '}
                {current.extent === 'observed-lower-bound'
                  ? 'at least '
                  : current.extent === 'conflicting-descriptors'
                    ? 'conflicting extent, observed '
                    : ''}
                <b>{current.slots}</b>
                {sharedRows.length > 0 && (
                  <span className="text-accent-violet-soft">
                    {' '}
                    · {sharedRows.length} shared (separate)
                  </span>
                )}
                <br />
                Complete gate/up/down: {current.completeProjectionSlots} · with router:{' '}
                {current.completeWithRouterSlots}
              </div>
            </div>

            {/* 3D Orbit / 2D Coverage Table Toggle */}
            <div
              role="group"
              aria-label="Physical MoE view mode"
              className="inline-flex rounded-lg border border-control-border bg-obsidian p-0.5 text-xs font-mono"
            >
              <button
                type="button"
                aria-pressed={viewMode === 'orbit'}
                data-testid="physical-moe-view-orbit"
                onClick={() => setViewMode('orbit')}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md cursor-pointer ${
                  viewMode === 'orbit'
                    ? 'bg-accent-cyan/20 text-accent-cyan-soft border border-accent-cyan-bright'
                    : 'text-text-muted hover:text-text-primary'
                }`}
              >
                <Box className="w-3.5 h-3.5" aria-hidden="true" />
                <span>3D Orbit</span>
              </button>
              <button
                type="button"
                aria-pressed={viewMode === 'table'}
                data-testid="physical-moe-view-table"
                onClick={() => setViewMode('table')}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md cursor-pointer ${
                  viewMode === 'table'
                    ? 'bg-accent-cyan/20 text-accent-cyan-soft border border-accent-cyan-bright'
                    : 'text-text-muted hover:text-text-primary'
                }`}
              >
                <Grid3X3 className="w-3.5 h-3.5" aria-hidden="true" />
                <span>2D Table</span>
              </button>
            </div>
          </div>

          {viewMode === 'orbit' ? (
            <>
              <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
                <button
                  type="button"
                  disabled={bank.bankIndex === 0}
                  onClick={() => {
                    setSlot(Math.max(0, bank.startSlot - ORBIT_BANK_SIZE));
                    if (picked.startsWith('shared_')) setPicked('gate');
                  }}
                  className="border border-control-border rounded py-1 px-2.5 disabled:opacity-30 hover:bg-surface-elevated cursor-pointer"
                >
                  ‹ Bank
                </button>
                <span className="text-text-on-tint">
                  Bank {bank.bankIndex + 1}/{bank.totalBanks} · Slots {bank.startSlot}–{bank.endSlot}
                </span>
                <button
                  type="button"
                  disabled={bank.bankIndex + 1 >= bank.totalBanks}
                  onClick={() => {
                    setSlot(Math.min(current.slots - 1, bank.startSlot + ORBIT_BANK_SIZE));
                    if (picked.startsWith('shared_')) setPicked('gate');
                  }}
                  className="border border-control-border rounded py-1 px-2.5 disabled:opacity-30 hover:bg-surface-elevated cursor-pointer"
                >
                  Bank ›
                </button>
                <span className="ml-auto text-text-muted">
                  Click any ring sector or central shared pillar to inspect raw bytes
                </span>
              </div>

              <Scene3DPhysicalMoEOrbit
                layer={current}
                selectedSlot={clampedSlot}
                selectedRole={picked}
                bankIndex={bank.bankIndex}
                onSelect={handleSelectOrbit}
                onOpenSelected={() => setDrawerOpen(true)}
              />
            </>
          ) : (
            <>
              <div className="flex flex-wrap items-center gap-2 text-[11px]">
                <button
                  type="button"
                  disabled={from64 === 0}
                  onClick={() => setSlot(from64 - 64)}
                  className="border border-control-border rounded py-1 px-2 disabled:opacity-30 cursor-pointer"
                >
                  Previous 64
                </button>
                <span>
                  {from64}–{to64 - 1}
                </span>
                <button
                  type="button"
                  disabled={to64 === current.slots}
                  onClick={() => setSlot(to64)}
                  className="border border-control-border rounded py-1 px-2 disabled:opacity-30 cursor-pointer"
                >
                  Next 64
                </button>
                <span className="ml-auto">4 stripes: gate · up · down · router</span>
              </div>
              <div
                className="grid grid-cols-8 sm:grid-cols-16 gap-1.5"
                aria-label="Physical slot role coverage"
                data-testid="physical-moe-2d-grid"
              >
                {Array.from({ length: to64 - from64 }, (_, i) => {
                  const e = i + from64;
                  const present = slotMap.get(e) ?? new Set<string>();
                  const title =
                    'Expert ' +
                    e +
                    ': ' +
                    ROUTED_ROLES.map(
                      (r) => r + ' ' + (present.has(r) ? 'descriptor present' : 'unestablished'),
                    ).join(', ');
                  return (
                    <button
                      type="button"
                      key={e}
                      title={title}
                      aria-label={title}
                      aria-pressed={e === clampedSlot}
                      onClick={() => handleSelectOrbit(e, picked.startsWith('shared_') ? 'gate' : picked)}
                      className={
                        'min-w-0 rounded border p-1.5 text-[10px] font-mono cursor-pointer ' +
                        (e === clampedSlot
                          ? 'border-accent-cyan-soft ring-1 ring-accent-cyan-bright bg-surface-hover'
                          : 'border-border-strong bg-surface hover:border-control-border-hover')
                      }
                    >
                      <span className="block">{e}</span>
                      <span className="grid grid-cols-4 gap-px mt-1">
                        {ROUTED_ROLES.map((r) => (
                          <span
                            key={r}
                            className={
                              'h-2 rounded-sm ' +
                              (present.has(r)
                                ? 'bg-accent-cyan-bright'
                                : 'bg-surface-hover border border-control-border')
                            }
                          />
                        ))}
                      </span>
                    </button>
                  );
                })}
              </div>
            </>
          )}

          {/* Shared-expert quick-access core pillar chips */}
          {sharedRows.length > 0 && (
            <div className="pt-2 border-t border-border-subtle flex flex-wrap items-center gap-2">
              <span className="text-[11px] font-mono uppercase tracking-wider text-accent-violet-soft">
                Shared core pillars (slot = null):
              </span>
              {sharedRows.map((r) => {
                const isSelected = clampedSlot === null && selected?.role === r.role;
                return (
                  <button
                    type="button"
                    key={r.role}
                    aria-pressed={isSelected}
                    data-testid={`physical-shared-btn-${r.role}`}
                    onClick={() => handleSelectOrbit(null, r.role)}
                    className={`border rounded px-2.5 py-1 text-xs font-mono cursor-pointer ${
                      isSelected
                        ? 'border-accent-violet-soft bg-surface-violet text-white'
                        : 'border-accent-violet/50 bg-surface-violet text-accent-violet-soft hover:bg-surface-violet'
                    }`}
                  >
                    {physicalRoleLabel(r.role)} · {formatBytes(r.byteLength)}
                  </button>
                );
              })}
            </div>
          )}
        </section>

        {/* Read-Only Binary Slice Drill-Down Drawer */}
        {drawerOpen && (
          <section
            className="border border-border-strong rounded-xl p-4 bg-surface"
            data-testid="physical-binary-drawer"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Binary className="w-4 h-4 text-accent-cyan-bright" aria-hidden="true" />
                <h2 className="font-semibold text-base">
                  Layer {current.ordinal} ·{' '}
                  {clampedSlot === null
                    ? `${physicalRoleLabel(selected?.role ?? picked)} (Shared Core)`
                    : `Expert ${clampedSlot}`}
                </h2>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handlePinPrimary}
                  data-testid="physical-pin-primary"
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-accent-cyan/60 bg-surface-cyan hover:bg-surface-cyan text-accent-cyan-soft text-xs font-mono cursor-pointer"
                >
                  <Pin className="w-3 h-3" aria-hidden="true" />
                  <span>Pin as A</span>
                </button>
                <button
                  type="button"
                  onClick={handlePinTarget}
                  data-testid="physical-pin-target"
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-accent-violet/60 bg-surface-violet hover:bg-surface-violet text-accent-violet-soft text-xs font-mono cursor-pointer"
                >
                  <Columns2 className="w-3 h-3" aria-hidden="true" />
                  <span>Compare as B</span>
                </button>
                {selected && onOpenTensorInStudio && (
                  <button
                    type="button"
                    onClick={() => onOpenTensorInStudio(selected.name)}
                    data-testid="physical-open-in-studio"
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-accent-cyan bg-surface-cyan hover:bg-surface-cyan text-accent-cyan-soft text-xs font-mono cursor-pointer"
                  >
                    <ExternalLink className="w-3 h-3" aria-hidden="true" />
                    <span>Open in Studio</span>
                  </button>
                )}
              </div>
            </div>

            {/* Routed role selector cards */}
            {clampedSlot !== null && (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mt-3">
                {ROUTED_ROLES.map((role) => {
                  const r = routedRows.find((x) => x.role === role);
                  const active = selected?.role === role;
                  return (
                    <button
                      type="button"
                      key={role}
                      aria-label={role + ' physical range' + (r ? '' : ' unavailable')}
                      aria-pressed={active}
                      disabled={!r}
                      onClick={() => r && setPicked(r.role)}
                      className={
                        'text-left p-3 border rounded-lg cursor-pointer disabled:cursor-not-allowed ' +
                        (active
                          ? 'border-accent-cyan-bright bg-surface-cyan'
                          : r
                            ? 'border-control-border bg-surface hover:border-control-border-hover'
                            : 'border-border-subtle bg-surface text-text-muted')
                      }
                    >
                      <span className="uppercase text-[11px] font-mono">{role}</span>
                      <span className="block text-sm mt-1">
                        {r ? formatBytes(r.byteLength) : 'Unestablished'}
                      </span>
                      <span className="text-[10px]">
                        {r ? r.shape.join(' × ') : 'No local descriptor range'}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}

            {selected ? (
              <div className="grid lg:grid-cols-2 gap-4 mt-3 border-t border-border-strong pt-3">
                <dl
                  className="text-xs space-y-2 font-mono"
                  data-testid="physical-expert-range-detail"
                >
                  <div>
                    <dt className="text-text-muted">Original tensor descriptor</dt>
                    <dd
                      className="select-text break-all text-text-bright"
                      data-testid="physical-expert-tensor-name"
                    >
                      {selected.name}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-text-muted">Source file</dt>
                    <dd className="select-text break-all text-text-primary">{selected.source}</dd>
                  </div>
                  <div>
                    <dt className="text-text-muted">Physical shape / storage dtype</dt>
                    <dd className="text-text-primary">
                      {selected.shape.join(' × ')} · {selected.dtype}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-text-muted">Absolute file byte address</dt>
                    <dd
                      className="break-all text-accent-cyan-soft"
                      data-testid="physical-expert-byte-address"
                    >
                      {formatPhysicalAddress(selected)}
                    </dd>
                  </div>
                  <dd className="text-text-muted">
                    Read-only original tensor identity and bounded slice preview.
                  </dd>
                </dl>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[11px] font-mono text-text-on-tint">
                    <span>Bounded Raw Hex Preview (≤ {MAX_PHYSICAL_PREVIEW_BYTES} B)</span>
                    <span className="text-text-muted uppercase">{selected.address.kind}</span>
                  </div>
                  <HexByteGrid
                    preview={preview}
                    loading={previewLoading}
                    testId="physical-hex-preview"
                  />
                </div>
              </div>
            ) : (
              <p className="text-xs text-accent-amber-soft mt-3">
                No local stored range for this role. Other shards and missing descriptors are unknown here.
              </p>
            )}
          </section>
        )}

        {/* Side-by-Side Expert Comparison Drawer */}
        {compareOpen && (
          <section
            className="border border-accent-violet/50 rounded-xl p-4 bg-surface space-y-3"
            aria-label="Side-by-side expert comparison"
            data-testid="physical-compare-drawer"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Columns2 className="w-4 h-4 text-accent-violet-soft" aria-hidden="true" />
                <h2 className="font-semibold text-base text-text-bright">
                  Side-by-Side Physical Expert Comparison
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setCompareOpen(false)}
                aria-label="Close comparison drawer"
                className="p-1 rounded border border-border-strong hover:bg-surface-elevated text-text-on-tint cursor-pointer"
              >
                <X className="w-4 h-4" aria-hidden="true" />
              </button>
            </div>

            {/* Parity Summary Strip */}
            {rowA && rowB && (
              <div
                className="flex flex-wrap gap-2 text-[11px] font-mono"
                data-testid="physical-compare-parity"
              >
                <span
                  className={`px-2 py-0.5 rounded border ${
                    comparison.shapeMatch
                      ? 'border-status-nominal/60 bg-surface-nominal text-status-nominal-soft'
                      : 'border-accent-amber/60 bg-surface-amber text-accent-amber-soft'
                  }`}
                >
                  Shape: {comparison.shapeMatch ? 'Match' : 'Diff'}
                </span>
                <span
                  className={`px-2 py-0.5 rounded border ${
                    comparison.dtypeMatch
                      ? 'border-status-nominal/60 bg-surface-nominal text-status-nominal-soft'
                      : 'border-accent-amber/60 bg-surface-amber text-accent-amber-soft'
                  }`}
                >
                  Dtype: {comparison.dtypeMatch ? 'Match' : 'Diff'}
                </span>
                <span
                  className={`px-2 py-0.5 rounded border ${
                    comparison.byteLengthMatch
                      ? 'border-status-nominal/60 bg-surface-nominal text-status-nominal-soft'
                      : 'border-accent-amber/60 bg-surface-amber text-accent-amber-soft'
                  }`}
                >
                  Size: {comparison.byteLengthMatch ? 'Match' : 'Diff'}
                </span>
                <span className="px-2 py-0.5 rounded border border-control-border bg-surface text-text-primary">
                  Leading bytes diff: {comparison.differingByteIndices.length} /{' '}
                  {comparison.comparedBytes}
                </span>
              </div>
            )}

            <div className="grid md:grid-cols-2 gap-4">
              {(
                [
                  { label: 'Primary (A)', pin: pinA, setPin: setPinA, row: rowA, pv: previewA, id: 'a' },
                  { label: 'Target (B)', pin: pinB, setPin: setPinB, row: rowB, pv: previewB, id: 'b' },
                ] as const
              ).map((side) => {
                const sideLayer =
                  allLayers.find((l) => l.ordinal === side.pin?.layer) ?? current;
                const sideShared = inventory.getLayerRows(sideLayer.ordinal).filter((r) => r.slot === null);
                return (
                  <div
                    key={side.id}
                    className="rounded-lg border border-border-strong bg-surface-deep p-3 space-y-2.5"
                    data-testid={`physical-compare-side-${side.id}`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-mono font-semibold text-accent-cyan-bright">
                        {side.label}: {side.pin ? pinLabel(side.pin) : 'Unpinned'}
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          side.setPin({
                            layer: current.ordinal,
                            slot: clampedSlot,
                            role: selected?.role ?? picked,
                          })
                        }
                        className="text-[10px] font-mono px-2 py-0.5 rounded border border-control-border hover:bg-surface-elevated text-text-primary cursor-pointer"
                      >
                        Use current
                      </button>
                    </div>

                    {/* Inline selector for any layer, slot/shared, and role */}
                    <div className="grid grid-cols-3 gap-1.5 text-[11px] font-mono">
                      <select
                        aria-label={`${side.label} layer`}
                        value={side.pin?.layer ?? current.ordinal}
                        onChange={(e) => {
                          const nextL = +e.target.value;
                          side.setPin({
                            layer: nextL,
                            slot: side.pin?.slot ?? 0,
                            role: side.pin?.role ?? 'gate',
                          });
                        }}
                        className="bg-surface border border-border-strong rounded px-1.5 py-1 text-text-bright"
                      >
                        {allLayers.map((l) => (
                          <option key={l.ordinal} value={l.ordinal}>
                            L{l.ordinal}
                          </option>
                        ))}
                      </select>

                      <select
                        aria-label={`${side.label} expert or shared`}
                        value={side.pin?.slot === null ? 'shared' : String(side.pin?.slot ?? 0)}
                        onChange={(e) => {
                          const val = e.target.value;
                          if (val === 'shared') {
                            side.setPin({
                              layer: sideLayer.ordinal,
                              slot: null,
                              role: sideShared[0]?.role ?? 'shared_gate_projection',
                            });
                          } else {
                            side.setPin({
                              layer: sideLayer.ordinal,
                              slot: +val,
                              role:
                                side.pin && !side.pin.role.startsWith('shared_')
                                  ? side.pin.role
                                  : 'gate',
                            });
                          }
                        }}
                        className="bg-surface border border-border-strong rounded px-1.5 py-1 text-text-bright"
                      >
                        {sideShared.length > 0 && <option value="shared">Shared Core</option>}
                        {Array.from({ length: Math.min(sideLayer.slots, 256) }, (_, idx) => (
                          <option key={idx} value={String(idx)}>
                            E{idx}
                          </option>
                        ))}
                      </select>

                      <select
                        aria-label={`${side.label} role`}
                        value={side.pin?.role ?? 'gate'}
                        onChange={(e) => {
                          side.setPin({
                            layer: sideLayer.ordinal,
                            slot: side.pin?.slot ?? 0,
                            role: e.target.value as PhysicalMoERole,
                          });
                        }}
                        className="bg-surface border border-border-strong rounded px-1.5 py-1 text-text-bright"
                      >
                        {side.pin?.slot === null
                          ? sideShared.map((r) => (
                              <option key={r.role} value={r.role}>
                                {physicalRoleLabel(r.role)}
                              </option>
                            ))
                          : ROUTED_ROLES.map((r) => (
                              <option key={r} value={r}>
                                {physicalRoleLabel(r)}
                              </option>
                            ))}
                      </select>
                    </div>

                    {side.row ? (
                      <>
                        <div className="text-[11px] font-mono space-y-1 text-text-on-tint">
                          <div className="truncate" title={side.row.name}>
                            <span className="text-text-muted">Tensor:</span> {side.row.name}
                          </div>
                          <div>
                            <span className="text-text-muted">Shape/Dtype:</span>{' '}
                            {side.row.shape.join(' × ')} · {side.row.dtype} ·{' '}
                            {formatBytes(side.row.byteLength)}
                          </div>
                          <div className="break-all text-accent-cyan-soft">
                            <span className="text-text-muted">Addr:</span>{' '}
                            {formatPhysicalAddress(side.row)}
                          </div>
                        </div>
                        <HexByteGrid
                          preview={side.pv}
                          loading={compareLoading}
                          diffIndices={diffSet}
                          testId={`physical-compare-hex-${side.id}`}
                        />
                      </>
                    ) : (
                      <p className="text-xs font-mono text-accent-amber-soft">
                        Unestablished descriptor for this layer/slot/role.
                      </p>
                    )}
                  </div>
                );
              })}
            </div>
          </section>
        )}

        <details className="text-xs text-text-on-tint p-3 border border-border-strong rounded-lg">
          <summary className="cursor-pointer">Evidence limits and supported workflows</summary>
          <ul className="list-disc ml-4 mt-2 space-y-1">
            {inventory.limitations.map((v) => (
              <li key={v}>{v}</li>
            ))}
          </ul>
        </details>
      </div>
    </div>
  );
}

/** Fresh read-only local entry. No model operation, patch, writer, legacy export or activation metric is invoked here. */
export function LocalPhysicalMoEEntry({
  model,
  onOpenFiles,
  onReturn,
  onOpenTensorInStudio,
}: {
  model: UnifiedModel;
  onOpenFiles: (files: FileList) => void;
  onReturn: () => void;
  onOpenTensorInStudio?: (tensorName: string) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const inventory = useMemo(() => buildPhysicalMoEIndex(model), [model]);
  return (
    <div className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
      <input
        ref={input}
        type="file"
        multiple
        accept=".safetensors,.gguf"
        className="hidden"
        onChange={(e) => {
          if (e.target.files?.length) onOpenFiles(e.target.files);
          e.target.value = '';
        }}
      />
      {inventory ? (
        <PhysicalMoEWorkspace
          key={model.id}
          model={model}
          name={model.fileName}
          inventory={inventory}
          openOther={() => input.current?.click()}
          onOpenTensorInStudio={onOpenTensorInStudio}
        />
      ) : (
        <section className="flex-1 min-w-0 overflow-auto bg-obsidian p-5 text-text-primary">
          <div className="max-w-2xl mx-auto border border-border-strong rounded-xl p-5 bg-surface">
            <p className="text-accent-cyan-bright uppercase tracking-[.14em] text-xs">
              Read-only local source
            </p>
            <h1 className="font-semibold text-xl mt-2 break-all">{model.fileName}</h1>
            <p className="mt-3 text-sm text-text-on-tint">
              No recognized routed expert descriptor inventory for this source. This does not establish that the model is dense. Unknown layouts and absent ranges remain unknown. No model execution, synthetic router score, or edit authority is inferred.
            </p>
            <div className="flex flex-wrap gap-2 mt-4">
              <button
                type="button"
                onClick={() => input.current?.click()}
                className="border border-accent-cyan/60 rounded px-3 py-2 text-xs text-accent-cyan-soft cursor-pointer"
              >
                Open local model
              </button>
              <button
                type="button"
                onClick={onReturn}
                className="border border-control-border rounded px-3 py-2 text-xs cursor-pointer"
              >
                Return to Studio
              </button>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
