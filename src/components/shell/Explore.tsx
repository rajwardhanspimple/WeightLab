import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  BarChart3,
  Box,
  ChevronDown,
  CircleHelp,
  Compass,
  Crosshair,
  Download,
  FolderOpen,
  Grid2x2,
  Hash,
  History,
  Layers,
  Lightbulb,
  LockKeyhole,
  Pencil,
  Redo2,
  Search,
  SlidersHorizontal,
  Table2,
  Undo2,
  X,
} from 'lucide-react';
import { formatBytes, formatNumber, formatParams } from '../../core/visualization/colormaps';
import { DEMO_FIXTURES } from '../../data/demoModels';
import {
  decodeTensorBytesToFloat32,
  encodeScalarFloatBytes,
  isWideSourceScalar,
} from '../../core/formats/quantCodecs';
import { wideWeights } from '../../core/storage/tensorValues';
import { getMatrixDims, TensorRecord, TensorStats, WeightLocation } from '../../core/types';
import { WeightLabStore } from '../../state/useWeightLabStore';
import { weightColor, WeightMap } from '../inspection/WeightMap';
import './explore.css';

const WeightTools = lazy(() => import('../inspection/WeightTools'));

type Props = {
  onTranslate: () => void;
  onInspect: () => void;
  store: WeightLabStore;
  onStudio: () => void;
  onExport: () => void;
  onOpen: (files: FileList) => void;
};

const labels: Record<string, string> = {
  'patch_embed.proj': 'Patch embedding',
  'self_attn.q_proj': 'Attention query',
  'self_attn.k_proj': 'Attention key',
  'self_attn.v_proj': 'Attention value',
  'self_attn.o_proj': 'Attention output',
  'mlp.fc1': 'Feedforward input',
  'mlp.fc2': 'Feedforward output',
  'head.classifier': 'Classifier',
};

function tensorTitle(t: TensorRecord) {
  const key = t.name.replace(/^(?:model\.)?layers\.\d+\./, '').replace(/\.weight$/, '');
  return Object.hasOwn(labels, key) ? labels[key] : t.name;
}

function tensorLabel(t: TensorRecord) {
  const layer = t.layerIndex;
  return tensorTitle(t) + (layer != null && layer >= 0 && layer < 9998 ? `, layer ${layer}` : '');
}

function TensorList({ store, onPick }: { store: WeightLabStore; onPick?: () => void }) {
  const { model, selectTensor, selectedTensorName, modifiedTensorNames } = store;
  const [query, setQuery] = useState('');
  const [limit, setLimit] = useState(100);
  const tensors = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (model?.tensors ?? []).filter(
      (t) =>
        !q || [t.name, tensorTitle(t), t.dtype, t.group].some((s) => s.toLowerCase().includes(q)),
    );
  }, [model, query]);

  return (
    <section className="wx-list">
      <h2>
        <Layers /> Tensors <small>{tensors.length.toLocaleString()}</small>
      </h2>
      <label className="wx-search">
        <Search />
        <input
          aria-label="Search tensors"
          placeholder="Search tensors…"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setLimit(100);
          }}
        />
        {query && (
          <button aria-label="Clear search" onClick={() => setQuery('')}>
            <X />
          </button>
        )}
      </label>
      <div className="wx-results">
        {!tensors.length && (
          <p role="status">
            {query
              ? 'No matches. Try a shorter name or clear the search.'
              : 'No tensors in this file.'}
          </p>
        )}
        {tensors.slice(0, limit).map((t, i) => (
          <div key={t.name}>
            {t.layerIndex != null && t.layerIndex !== tensors[i - 1]?.layerIndex && (
              <h3>
                {t.layerIndex < 0 || t.layerIndex >= 9998 ? t.group : 'Layer ' + t.layerIndex}
              </h3>
            )}
            <button
              aria-current={selectedTensorName === t.name}
              title={t.name}
              aria-label={tensorLabel(t)}
              onClick={() => {
                selectTensor(t.name);
                onPick?.();
              }}
            >
              <Grid2x2 />
              <span>{tensorTitle(t)}</span>
              {modifiedTensorNames.has(t.name) && <b aria-label="Modified">•</b>}
              <code>{t.logicalShape.join('×') || '1'}</code>
            </button>
          </div>
        ))}
        {tensors.length > limit && (
          <button onClick={() => setLimit(limit + 100)}>Show more tensors</button>
        )}
      </div>
    </section>
  );
}

function Summary({ stats, preview }: { stats: TensorStats; preview: boolean }) {
  const { histBins, histMin, histMax, min, max, mean } = stats;
  const peak = Math.max(1, ...histBins);
  return (
    <section className="wx-card wx-stats">
      <h2>
        <BarChart3 /> {preview ? '32-bit preview' : 'Tensor summary'}
      </h2>
      <div
        className="wx-bars"
        role="img"
        aria-label="Weight distribution from smallest to largest. Taller bars mean more values in that range."
      >
        {histBins.map((n, i) => {
          const v = histMin + ((i + 0.5) * (histMax - histMin)) / histBins.length;
          return (
            <i
              key={i}
              title={n + ' near ' + formatNumber(v, 4)}
              style={{
                height: (100 * n) / peak + '%',
                background: weightColor(v, Math.max(Math.abs(min), Math.abs(max), 1e-30) / 3),
              }}
            />
          );
        })}
      </div>
      <dl>
        <dt>Minimum</dt>
        <dd>{formatNumber(min)}</dd>
        <dt>Average</dt>
        <dd>{formatNumber(mean)}</dd>
        <dt>Maximum</dt>
        <dd>{formatNumber(max)}</dd>
        {stats.nanCount + stats.infCount > 0 && (
          <>
            <dt>{preview ? 'Invalid or out of range' : 'Invalid values'}</dt>
            <dd>{stats.nanCount + stats.infCount}</dd>
          </>
        )}
      </dl>
    </section>
  );
}

function ValueEditor({
  value,
  dtype,
  apply,
}: {
  value: number;
  dtype: string;
  apply: (n: number) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  if (draft === null) {
    return (
      <button
        className="wx-edit"
        onClick={() => setDraft(Object.is(value, -0) ? '-0' : String(value))}
      >
        <Pencil />
        Edit value
      </button>
    );
  }
  const n = Number(draft);
  const stored = decodeTensorBytesToFloat32(encodeScalarFloatBytes(n, dtype), dtype, 1)[0];
  const valid = draft.trim() !== '' && Number.isFinite(n) && Number.isFinite(stored);
  const canApply = valid && !Object.is(stored, value);
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (canApply) {
          apply(n);
          setDraft(null);
        }
      }}
      onKeyDown={(e) => {
        if (e.key === 'Escape') setDraft(null);
      }}
    >
      <input
        autoFocus
        aria-label="New weight"
        type="number"
        step="any"
        required
        value={draft}
        onFocus={(e) => e.target.select()}
        onChange={(e) => setDraft(e.target.value)}
      />
      <p aria-live="polite">
        {!valid
          ? 'Enter a number that fits in ' + dtype + '.'
          : canApply
            ? 'Stored as ' + (Object.is(stored, -0) ? '-0' : stored)
            : 'This matches the current value.'}
      </p>
      <div className="flex gap-2">
        <button className="wx-primary" disabled={!canApply}>
          Apply
        </button>
        <button type="button" onClick={() => setDraft(null)}>
          Cancel
        </button>
      </div>
    </form>
  );
}

function Inspector({
  store,
  onStudio,
  onInspect,
  onJump,
}: Pick<Props, 'store' | 'onStudio' | 'onInspect'> & { onJump: () => void }) {
  const {
    activeTensor: t,
    model,
    selectedCell: cell,
    activeFloats: values,
    selectedRegion,
    activeStats: stats,
    setSelectedCell,
    setSelectedRegion,
    getResolvedDtype,
    editSingleCellFloat,
  } = store;
  const [numbers, setNumbers] = useState(false);
  const reading = useRef<HTMLElement>(null);
  const { rows, cols } = getMatrixDims(t?.logicalShape ?? []);
  const dtype = t ? getResolvedDtype(t.name) : '';
  const raw = t && isWideSourceScalar(dtype) ? store.getResolvedRawBytes(t.name) : undefined;
  const original = raw && t && t.dtype === dtype ? store.getBaseRawBytes(t.name) : undefined;
  const wide = useMemo(() => raw && wideWeights(dtype, raw, original), [dtype, raw, original]);
  const slices = t && rows && cols ? t.elementCount / (rows * cols) : 1;
  const offset = selectedRegion.outerIndex * rows * cols;
  const index = offset + cell.row * cols + cell.col;
  const value = values[index];
  const partial = t && (store.windowedTensors.has(t.name) || values.length < t.elementCount);
  const unavailable =
    !model ||
    !t ||
    !stats ||
    !rows ||
    !cols ||
    cell.col >= cols ||
    cell.row >= rows ||
    !values.length ||
    t.isRawOnly ||
    t.wmapTile ||
    partial ||
    value === undefined;
  if (unavailable) {
    return (
      <section className="wx-card wx-empty">
        <h2>{t ? tensorTitle(t) : 'No weights available'}</h2>
        <p role="status">
          {store.hydratingTensorName
            ? 'Reading weights…'
            : t?.wmapTile
              ? 'This snapshot shows patterns. Open it in the studio to view the 3D model.'
              : partial && values.length
                ? 'Only part of this tensor is loaded. Inspect the available data in the studio.'
                : 'No numeric preview is available. Try another tensor or inspect the file in the studio.'}
        </p>
        <button onClick={onStudio}>
          Advanced studio <ArrowRight />
        </button>
      </section>
    );
  }
  const base = store.activeBaseFloats;
  const changed = wide
    ? wide.changed(index)
    : index < base.length && !Object.is(base[index], value);
  const label = wide?.label(index) ?? (Object.is(value, -0) ? '-0' : formatNumber(value, 6));
  const scale = Math.max(Math.abs(stats.min), Math.abs(stats.max)) || 1;
  const editable =
    !model.isReadOnly &&
    ['F32', 'F16', 'BF16'].includes(dtype) &&
    store.getResolvedRawBytes(t.name).length >= t.elementCount * (dtype === 'F32' ? 4 : 2);
  return (
    <>
      <section className="wx-card wx-matrix">
        <div className="wx-matrix-heading">
          <div className="min-w-0">
            <h2 title={t.name}>{tensorTitle(t)}</h2>
            <p title={t.name}>
              {t.logicalShape.join(' × ') || 1} <span>·</span> {dtype} <span>·</span> {t.name}
            </p>
          </div>
          <div className="wx-switch" role="group" aria-label="Display weights">
            <button aria-pressed={!numbers} onClick={() => setNumbers(false)}>
              <Grid2x2 /> Heatmap
            </button>
            <button aria-pressed={numbers} onClick={() => setNumbers(true)}>
              <Hash /> Numbers
            </button>
          </div>
        </div>
        {slices > 1 && (
          <label>
            Slice{' '}
            <input
              aria-label="Slice"
              type="number"
              min="0"
              max={slices - 1}
              key={selectedRegion.outerIndex}
              defaultValue={selectedRegion.outerIndex}
              onKeyDown={(e) => {
                if (e.key === 'Enter') e.currentTarget.blur();
              }}
              onBlur={(e) => {
                const outerIndex = e.target.valueAsNumber;
                if (Number.isInteger(outerIndex) && outerIndex >= 0 && outerIndex < slices)
                  setSelectedRegion({ ...selectedRegion, outerIndex });
                else e.target.value = String(selectedRegion.outerIndex);
              }}
            />{' '}
            of {slices} (starts at 0)
          </label>
        )}
        <WeightMap
          values={values}
          base={base}
          wide={wide}
          rows={rows}
          cols={cols}
          offset={offset}
          scale={scale}
          cell={cell}
          select={(next) => {
            setSelectedCell(next);
            if (window.matchMedia('(max-width: 740px)').matches) {
              requestAnimationFrame(() => reading.current?.scrollIntoView({ block: 'nearest' }));
            }
          }}
          numbers={numbers}
        />
        {wide && <p className="wx-preview">Colors use a 32-bit preview</p>}
        <div className="wx-legend" title="Darker squares are closer to zero">
          <span>Negative</span>
          <i
            style={{
              background:
                'linear-gradient(to right,' +
                Array.from({ length: 25 }, (_, i) => weightColor(i - 12, 12)).join(',') +
                ')',
            }}
          />
          <span>Positive</span>
        </div>
      </section>
      <aside className="wx-details">
        <section className="wx-card wx-reading" ref={reading}>
          <h2>
            <Crosshair /> Selected weight
            <button className="wx-jump" aria-label="Go to weight" onClick={onJump}>
              Go to
            </button>
          </h2>
          <div id="weight-reading" aria-live="polite" aria-atomic="true">
            <strong
              title={wide ? label : String(value)}
              className={wide ? 'wx-wide' : undefined}
              style={{ color: label.startsWith('-') ? 'var(--purple)' : 'var(--mint)' }}
            >
              {label}
            </strong>
            <p>
              Row <b>{cell.row}</b> <span>·</span> Column <b>{cell.col}</b>
              {slices > 1 && (
                <>
                  {' '}
                  <span>·</span> Slice <b>{selectedRegion.outerIndex}</b>
                </>
              )}
            </p>
          </div>
          {changed && (
            <div className="wx-original">
              <p>
                Original{' '}
                {wide
                  ? wide.original(index)
                  : Object.is(base[index], -0)
                    ? '-0'
                    : String(base[index])}
              </p>
              {editable && dtype === t.dtype && Number.isFinite(base[index]) && (
                <button onClick={() => editSingleCellFloat(cell.row, cell.col, base[index])}>
                  <Undo2 /> Restore original
                </button>
              )}
            </div>
          )}
          {editable ? (
            <ValueEditor
              key={index + '/' + value}
              value={value}
              dtype={dtype}
              apply={(n) => editSingleCellFloat(cell.row, cell.col, n)}
            />
          ) : (
            <p>
              {model.isReadOnly
                ? 'Read-only model'
                : 'Preview only. Check editing options in Advanced studio.'}
            </p>
          )}
        </section>
        <button className="wx-edit" style={{margin:0,flexShrink:0}} onClick={onInspect}>
          <Crosshair /> Check factuality
        </button>
        <Summary stats={stats} preview={!!wide} />
        <div className="wx-hint">
          <Lightbulb />
          <p>
            {wide
              ? 'Numbers show stored values. The 32-bit preview can round them or lose values outside its range.'
              : store.modifiedTensorNames.has(t.name)
                ? 'Amber corners mark changed values. Select the edit count to revisit a weight.'
                : 'Each square is one weight. Select a square or use the arrow keys to explore.'}
          </p>
        </div>
      </aside>
    </>
  );
}

export default function Explore({ store, onTranslate, onInspect, onStudio, onExport, onOpen }: Props) {
  const { model, activeDemoId, journal, redoStack, undo, redo } = store;
  const file = useRef<HTMLInputElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const [panel, setPanel] = useState<'guide' | 'models' | 'list' | 'history' | 'jump' | null>(null);
  const [listVersion, setListVersion] = useState(0);
  const [drag, setDrag] = useState(false);
  const sample = activeDemoId !== 'custom' && model?.formatVersion !== 'SafeTensors · Live HF';
  const close = () => dialog.current?.close();
  const visit = (name: string, { row, col, outerIndex }: WeightLocation) => {
    if (name !== store.selectedTensorName) {
      store.selectTensor(name);
      setListVersion((v) => v + 1);
    }
    store.setSelectedRegion((region) => ({ ...region, outerIndex }));
    store.setSelectedCell({ row, col });
    const root = dialog.current?.parentElement;
    close();
    requestAnimationFrame(() => {
      root?.querySelector('canvas')?.focus();
      root?.querySelector('.wx-reading')?.scrollIntoView({ block: 'nearest' });
    });
  };
  useEffect(() => {
    if (panel) {
      dialog.current?.showModal();
      if (panel === 'list' || panel === 'jump') dialog.current?.querySelector('input')?.focus();
    }
  }, [panel]);
  if (!model) return null;
  return (
    <div
      className="wx"
      onDragOver={(e) => {
        if (!e.dataTransfer.types.includes('Files')) return;
        e.preventDefault();
        setDrag(true);
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) setDrag(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        if (e.dataTransfer.files.length) onOpen(e.dataTransfer.files);
      }}
    >
      {drag && <div className="wx-drop">Drop model files here</div>}
      <header>
        <div className="wx-wrap wx-top">
          <div className="wx-brand">
            <svg viewBox="0 0 32 32" aria-hidden="true">
              <path fill="#a18aff" d="M1 22 16 14 31 22 16 30Z" />
              <path fill="#5dabeb" stroke="#11151f" strokeWidth="1.5" d="M0 16 16 7 32 16 16 25Z" />
              <path fill="#63f1d3" stroke="#11151f" strokeWidth="1.5" d="M0 10 16 1 32 10 16 19Z" />
            </svg>
            WeightLab
          </div>
          <nav aria-label="View">
            <span aria-current="page">
              <Compass />
              Explore
            </span>
            <button onClick={onTranslate}>Translate expert</button>
            <button onClick={onStudio}>
              <SlidersHorizontal />
              Advanced studio
            </button>
          </nav>
          <button className="wx-help" aria-label="Quick guide" onClick={() => setPanel('guide')}>
            <CircleHelp />
            <span>Quick guide</span>
          </button>
          <input
            type="file"
            ref={file}
            multiple
            hidden
            accept=".safetensors,.gguf,.onnx,.npy,.wmap,.moex,.json"
            onChange={(e) => {
              if (e.target.files?.length) onOpen(e.target.files);
              e.target.value = '';
            }}
          />
          <button className="wx-primary" onClick={() => file.current?.click()}>
            <FolderOpen />
            Open model
          </button>
        </div>
      </header>
      <div className="wx-wrap wx-body">
        <div className="wx-actions">
          <div className="wx-cube">
            <Box />
          </div>
          <div className="min-w-0">
            <h1>
              <button
                title={model.fileName}
                aria-label={model.fileName + ' — Choose a sample model'}
                onClick={() => setPanel('models')}
              >
                <span>{model.fileName.replace(/\.[^.]+$/, '')}</span>
                <ChevronDown />
              </button>
              {sample && <small>Layer 0</small>}
            </h1>
            <p>
              {model.formatVersion} <span>·</span> {formatParams(model.totalParams)} weights{' '}
              <span>·</span> {formatBytes(model.byteSize)}
            </p>
          </div>
          <div className="wx-history">
            <button className="wx-picker" onClick={() => setPanel('list')}>
              <Table2 /> Tensors
            </button>
            {(journal.length > 0 || redoStack.length > 0) && (
              <button
                className="wx-review"
                aria-label="Review edits"
                aria-description={journal.length + (journal.length === 1 ? ' edit' : ' edits')}
                title="Review edits"
                onClick={() => setPanel('history')}
              >
                <History /> {journal.length}
                <span>{journal.length === 1 ? 'edit' : 'edits'}</span>
              </button>
            )}
            <button
              disabled={!journal.length}
              aria-label="Undo edit"
              title="Undo edit"
              onClick={undo}
            >
              <Undo2 />
            </button>
            <button
              disabled={!redoStack.length}
              aria-label="Redo edit"
              title="Redo edit"
              onClick={redo}
            >
              <Redo2 />
            </button>
            <button className="wx-save" aria-label="Export copy" onClick={onExport}>
              <Download />
              <span>Export copy</span>
            </button>
          </div>
        </div>
        <div className="wx-grid">
          <div className="wx-card wx-sidebar">
            <TensorList store={store} key={listVersion} />
          </div>
          <Inspector
            onInspect={onInspect}
            store={store}
            onStudio={onStudio}
            onJump={() => setPanel('jump')}
            key={store.selectedTensorName}
          />
        </div>
        <footer>
          <LockKeyhole /> Local files stay on this device. Edits only affect your working copy.
        </footer>
      </div>
      <dialog
        ref={dialog}
        onClose={() => setPanel(null)}
        aria-label={
          (panel &&
            {
              guide: 'Quick guide',
              models: 'Model excerpt',
              list: 'Tensors',
              history: 'Edit history',
              jump: 'Go to weight',
            }[panel]) ||
          undefined
        }
      >
        <button className="wx-close" aria-label="Close" onClick={close}>
          <X />
        </button>
        {(panel === 'history' || panel === 'jump') && (
          <Suspense fallback={<p role="status">Loading…</p>}>
            <WeightTools store={store} mode={panel} visit={visit} tensorLabel={tensorLabel} />
          </Suspense>
        )}
        {panel === 'guide' && (
          <>
            <h2>Quick guide</h2>
            <p>
              A weight is a number a model uses to make decisions. A tensor groups numbers together.
              This view lets you inspect them without running the model.
            </p>
            <h3>Explore a tensor</h3>
            <p>
              Choose a tensor, then select a square. Brighter colors mean values farther from zero.
              Rows and columns start at 0. Choose Go to for an exact position or Numbers to read
              nearby values.
            </p>
            {activeDemoId === 'qwen25_excerpt' && (
              <>
                <h3>What do these names mean?</h3>
                <p>
                  These trained weights come from Qwen2.5-0.5B. Each matrix shows the first 64
                  rows and columns from layer 0. Attention compares queries and keys to decide how
                  to combine values. This excerpt cannot run the full model.
                </p>
              </>
            )}
            <h3>Try a change</h3>
            <p>
              Choose Edit value on a weight in the sample. Enter a number and check how it rounds
              before applying it. Amber marks show numbers that differ from the original. Choose the
              edit count to review your changes. Restore original puts just one weight back. Undo
              reverses the latest edit. Export copy checks the file before you save it.
            </p>
            <h3>Open your own model</h3>
            <p>
              Use Open model or drop a SafeTensors, GGUF, ONNX or NumPy file onto the explorer. For
              split SafeTensors models, select all parts and their index together. Advanced studio
              also supports .wmap and .moex.
            </p>
            <button className="wx-primary" onClick={close}>
              Got it
            </button>
          </>
        )}
        {panel === 'models' && (
          <>
            <h2>Model excerpt</h2>
            <p>
              Inspect original BF16 weights from Qwen2.5-0.5B. Export saves just the excerpt.
              Use Open model for a complete checkpoint.
            </p>
            {DEMO_FIXTURES.filter((f) => f.group === 'compact').map((f) => (
              <button
                key={f.id}
                className="wx-example"
                aria-current={activeDemoId === f.id}
                onClick={() => {
                  close();
                  if (activeDemoId !== f.id) void store.switchDemo(f.id);
                }}
              >
                <Box />
                {f.label}
              </button>
            ))}
          </>
        )}
        {panel === 'list' && <TensorList store={store} onPick={close} />}
      </dialog>
    </div>
  );
}
