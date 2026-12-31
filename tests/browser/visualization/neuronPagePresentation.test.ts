import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { Scene3DNeurons } from '../../../src/components/spatial/Scene3DNeurons';
import type { TensorRecord, UnifiedModel } from '../../../src/core/types';

// Synthetic in-memory display fixtures only; no checkpoint, model export,
// editing, or WebGL calls. Server rendering exercises the lens's actual markup.
function renderPage(values: number[], declareMatrix = true): string {
  const raw = new Uint8Array(Float32Array.from(values).buffer);
  const tensor: TensorRecord = {
    name: 'fixture.matrix', dtype: 'F32', physicalShape: [2, 2], logicalShape: [2, 2],
    elementCount: 4, byteOffset: 0, relativeOffset: 0, byteLength: 16,
    layerIndex: null, role: 'weight', group: 'fixture', isRawOnly: false, rawBytes: raw,
  };
  const model: UnifiedModel = {
    id: 'synthetic-ui', fileName: 'synthetic UI fixture', format: 'safetensors',
    formatVersion: 'fixture', byteSize: raw.byteLength, arch: 'fixture', alignment: 1,
    endianness: 'le', isReadOnly: true, warnings: [], layoutFlags: [], metadata: [],
    tensors: declareMatrix ? [tensor] : [], byteMapSegments: [],
    graph: { nodes: [], edges: [] }, totalParams: declareMatrix ? 4 : 0,
  };
  const unexpectedAction = () => { throw new Error('Static read-only render must not invoke actions'); };
  return renderToStaticMarkup(createElement(Scene3DNeurons, {
    model, selectedTensorName: declareMatrix ? tensor.name : '',
    modifiedTensorNames: new Set<string>(), colormap: 'cyan_amber', editRevision: 0,
    getResolvedFloats: () => new Float32Array(0),
    getResolvedRawBytes: () => raw, getResolvedDtype: () => 'F32', selectedOuterIndex: 0,
    onSelectTensor: unexpectedAction, onSelectCell: unexpectedAction,
    onOpenTensor3DEditor: unexpectedAction,
  }));
}

test('finite page count is explicitly prefilter evidence, not a visible-link count', () => {
  const html = renderPage([1, -2, 0, 4]);
  assert.match(html, /4 finite stored coefficients on page before display filters/);
  assert.match(html, /<span[^>]*>4<\/span> finite stored coefficients on page before display filters/);
  assert.match(html, /filter: all, user magnitude cutoff: 0%/);
  assert.match(html, /Display filter and selected axis affect drawn links/);
  assert.match(html, /Arrow keys orbit; Shift plus Arrow keys pan; Plus or Minus zoom; Home or 0 reset; Left or Right Bracket step axes; Enter or Space select or focus axis; Escape moves focus to the camera toolbar/);
  assert.doesNotMatch(html, /data-testid="stored-matrix-availability"/);
});

test('a complete nonfinite-only page is observed, not unavailable', () => {
  const html = renderPage([NaN, Infinity, -Infinity, NaN]);
  assert.match(html, /0 finite stored coefficients on page before display filters; 4 of 4 positions observed, 0 unavailable, 4 nonfinite omitted/);
  assert.match(html, /Fully observed; all coefficients nonfinite/);
  assert.match(html, /data-testid="stored-matrix-availability">Fully observed; all coefficients nonfinite/);
  assert.doesNotMatch(html, /Page coefficients unavailable|Select an original tensor to hydrate/);
});

test('unavailable, mixed missing and nonfinite, and no eligible matrix remain distinct', () => {
  const missing = renderPage([]);
  assert.match(missing, /0 of 4 positions observed, 4 unavailable, 0 nonfinite omitted/);
  assert.match(missing, /Page coefficients unavailable/);
  assert.match(missing, /data-testid="stored-matrix-availability">Page coefficients unavailable/);
  const mixed = renderPage([NaN, Infinity]);
  assert.match(mixed, /2 of 4 positions observed, 2 unavailable, 2 nonfinite omitted/);
  assert.match(mixed, /All observations nonfinite; other positions unavailable/);
  assert.match(mixed, /data-testid="stored-matrix-availability">All observations nonfinite; other positions unavailable/);
  const partialFinite = renderPage([1, NaN]);
  assert.match(partialFinite, /1 finite stored coefficient on page before display filters; 2 of 4 positions observed, 2 unavailable, 1 nonfinite omitted/);
  assert.doesNotMatch(partialFinite, /data-testid="stored-matrix-availability"/);
  const noMatrix = renderPage([], false);
  assert.match(noMatrix, /No eligible stored matrix/);
  assert.match(noMatrix, /data-testid="stored-matrix-availability">No eligible stored matrix/);
  assert.doesNotMatch(noMatrix, /Page coefficients unavailable/);
});

test('stored-axis navigation describes selecting first, then focusing, not runtime activation', () => {
  const html = renderPage([1, -2, 0, 4]);
  assert.match(html, /Left or Right Bracket step axes; Enter or Space select or focus axis/);
  assert.doesNotMatch(html, /step neurons; Enter or Space focus neuron/);

  // The camera toolbar is collapsed on initial SSR, and the event callback is
  // not executed by SSR. These source checks guard the presentation wiring,
  // not an interactive screen-reader, keyboard, or WebGL test.
  const source = readFileSync(new URL('../../../src/components/spatial/Scene3DNeurons.tsx', import.meta.url), 'utf8');
  assert.match(source, /activateLabel:\s*selectedNode \? 'Focus' : 'Select'/);
  assert.match(source, /itemNoun:\s*'axis'/);
  assert.match(source, /pickPeakNeuron\(\);\s*return 'Selected stored axis';/);
  assert.doesNotMatch(source, /Selected peak activation neuron/);
});
