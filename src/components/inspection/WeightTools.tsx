import { useState } from 'react';
import { ArrowRight, History, Redo2, Undo2 } from 'lucide-react';
import { getMatrixDims, type TensorRecord, type WeightLocation } from '../../core/types';
import type { WeightLabStore } from '../../state/useWeightLabStore';

type Props = {
  mode: 'history' | 'jump';
  store: WeightLabStore;
  tensorLabel: (tensor: TensorRecord) => string;
  visit: (name: string, location: WeightLocation) => void;
};

function JumpForm({
  store,
  visit,
  tensor,
}: Pick<Props, 'store' | 'visit'> & { tensor: TensorRecord }) {
  const { rows, cols, outerDims } = getMatrixDims(tensor.logicalShape);
  const slices = outerDims.reduce((n, size) => n * size, 1);
  const [fields, setFields] = useState({
    row: String(store.selectedCell.row),
    col: String(store.selectedCell.col),
    outerIndex: String(store.selectedRegion.outerIndex),
  });
  const axes = [
    ['row', 'Row', rows],
    ['col', 'Column', cols],
    ['outerIndex', 'Slice', slices],
  ] as const;
  const invalid = axes.find(
    ([key, , size]) =>
      !/^\d+$/.test(fields[key]) ||
      !Number.isSafeInteger(Number(fields[key])) ||
      Number(fields[key]) >= size,
  );

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        if (!invalid)
          visit(tensor.name, {
            row: Number(fields.row),
            col: Number(fields.col),
            outerIndex: Number(fields.outerIndex),
          });
      }}
    >
      <h2>Go to weight</h2>
      <p>Positions start at zero. Enter a whole number in each range.</p>
      <div className="wx-coordinates">
        {axes.map(
          ([key, label, size]) =>
            (key !== 'outerIndex' || slices > 1) && (
              <label key={key}>
                {label}
                <input
                  autoFocus={key === 'row'}
                  aria-label={label}
                  aria-describedby={'range-' + key}
                  aria-invalid={invalid?.[0] === key}
                  inputMode="numeric"
                  value={fields[key]}
                  onFocus={(e) => e.target.select()}
                  onChange={(e) => setFields({ ...fields, [key]: e.target.value })}
                />
                <span id={'range-' + key}>{size === 1 ? '0 only' : '0–' + (size - 1)}</span>
              </label>
            ),
        )}
      </div>
      <p role="status">{invalid && `Check the ${invalid[1].toLowerCase()} range.`}</p>
      <button className="wx-primary" disabled={!!invalid}>
        Go to weight <ArrowRight />
      </button>
    </form>
  );
}

const numberText = (n: number) => (Object.is(n, -0) ? '-0' : String(n));

export default function WeightTools({ mode, store, visit, tensorLabel }: Props) {
  const { journal, undo, redo, redoStack } = store;
  const [limit, setLimit] = useState(30);
  if (mode === 'jump')
    return (
      store.activeTensor && <JumpForm store={store} tensor={store.activeTensor} visit={visit} />
    );

  return (
    <>
      <h2>
        <History /> Edit history
      </h2>
      <p>
        Newest first. Select a weight to see its current value. Undo always reverses the latest
        edit.
      </p>
      <div className="wx-log-actions">
        <span role="status">
          {journal.length} {journal.length === 1 ? 'edit' : 'edits'}
        </span>
        <button onClick={undo} disabled={!journal.length}>
          <Undo2 />
          Undo
        </button>
        <button onClick={redo} disabled={!redoStack.length}>
          <Redo2 />
          Redo
        </button>
      </div>
      {!journal.length && <p>All edits undone. Redo brings them back one at a time.</p>}
      <ol className="wx-log">
        {journal.slice(0, limit).map(({ id, tensorName, cellEdit, summary }) => {
          const tensor = store.getTensor(tensorName);
          return (
            <li key={id}>
              {cellEdit && tensor ? (
                <button title={tensorName} onClick={() => visit(tensorName, cellEdit)}>
                  <span>
                    {tensorLabel(tensor)}
                    <span>
                      Row {cellEdit.row} · Column {cellEdit.col}
                      {tensor.logicalShape.length > 2 && ` · Slice ${cellEdit.outerIndex}`}
                    </span>
                    <code>
                      {numberText(cellEdit.before)} → <b>{numberText(cellEdit.after)}</b>
                    </code>
                  </span>
                  <ArrowRight />
                </button>
              ) : (
                <div>
                  {tensorName}
                  <span>{summary}</span>
                </div>
              )}
            </li>
          );
        })}
      </ol>
      {journal.length > limit && (
        <button onClick={() => setLimit(limit + 30)}>Show older edits</button>
      )}
    </>
  );
}
