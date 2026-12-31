import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { Scene3DHeightmap } from '../../../src/components/spatial/Scene3DHeightmap';
import type { TensorRecord, WmapTileData } from '../../../src/core/types';

// Small in-memory display fixtures; static rendering does not run WebGL,
// edit a checkpoint, or perform a real keyboard/assistive-technology action.
function renderHeightmap(values: number[], row = 1, wmapTile?: WmapTileData): string {
  const tensor: TensorRecord = {
    name: 'fixture.heightmap', dtype: 'F32', physicalShape: [128, 1],
    logicalShape: [128, 1], elementCount: 128, byteOffset: 0, relativeOffset: 0,
    byteLength: 512, layerIndex: null, role: 'weight', group: 'fixture',
    isRawOnly: false, wmapTile,
  };
  const unexpectedAction = () => { throw new Error('Static read-only render must not invoke actions'); };
  return renderToStaticMarkup(createElement(Scene3DHeightmap, {
    tensor, values: Float32Array.from(values), gradValues: null, heightSource: 'weights',
    outerIndex: 0, onChangeHeightSource: unexpectedAction, colormap: 'cyan_amber',
    selectedCell: { row, col: 0 }, blastRadiusCoords: [], onSelectCell: unexpectedAction,
  }));
}

test('selected original coordinate identifies pooled mean, not an exact value', () => {
  // Rows 0 and 1 pool into the same display tile: the actual row 1 value is
  // 3, while the displayed mean is 2.
  const complete = renderHeightmap([1, 3]);
  assert.match(complete, /Selected cell \[1, 0\]; pooled mean 2\.00000; 2 finite, 2 of 2 observed/);
  assert.doesNotMatch(complete, /Selected cell \[1, 0\] value/);
  assert.match(complete, /Arrow keys orbit; Shift plus Arrow keys pan; Plus or Minus zoom; Home or 0 reset; Left or Right Bracket step cells; Enter or Space inspect cell; Escape moves focus to the camera toolbar/);

  // Row 1 has no stored observation, even though row 0 supplies the tile mean.
  const partial = renderHeightmap([1]);
  assert.match(partial, /Selected cell \[1, 0\]; pooled mean 1\.00000; 1 finite, 1 of 2 observed/);
  assert.doesNotMatch(partial, /Selected cell \[1, 0\] value/);
});

test('unavailable and all-nonfinite LOD tiles retain distinct observed evidence', () => {
  const missing = renderHeightmap([]);
  assert.match(missing, /pooled mean Unavailable; 0 finite, 0 of 2 observed/);
  const nonfinite = renderHeightmap([NaN, Infinity]);
  assert.match(nonfinite, /pooled mean NaN; 0 finite, 2 of 2 observed/);
});

test('legacy derived WMAP readout does not fabricate coverage counts', () => {
  const derived: WmapTileData = {
    rows: 1, cols: 1, signedMean: Float32Array.of(7), absMax: Float32Array.of(7),
    stdDev: Float32Array.of(0), minVal: 7, maxVal: 7,
    patternScope: { kind: 'legacy-unknown' },
  };
  const legacy = renderHeightmap([], 0, derived);
  assert.match(legacy, /Legacy snapshot · coverage\/outer scope unestablished/);
  assert.match(legacy, /Selected cell \[0, 0\]; pooled mean 7\.00000/);
  assert.doesNotMatch(legacy, /pooled mean 7\.00000; \d+ finite/);
  const unavailable = renderHeightmap([], 0, { ...derived, patternScope: { kind: 'unavailable' } });
  assert.match(unavailable, /Selected cell \[0, 0\]; pooled mean Unavailable/);
  assert.doesNotMatch(unavailable, /Selected cell \[0, 0\]; pooled mean 7/);
});

test('static source wiring shares displayed evidence with live and inspect announcements', () => {
  // Source assertions complement SSR markup; event handlers are not executed here.
  const source = readFileSync(new URL('../../../src/components/spatial/Scene3DHeightmap.tsx', import.meta.url), 'utf8');
  assert.match(source, /liveAnnouncement: liveCellAnnouncement/);
  assert.match(source, /liveCellAnnouncement = `\$\{displaySource\.sourceLabel\}\. \$\{selectedCellReadout\}\.`;/);
  assert.match(source, /onActivateItem: \(\) => \{\s*onSelectCellRef\.current\(selectedCell\.row, selectedCell\.col\);\s*return selectedCellReadout;/);
});
