import test from 'node:test';
import assert from 'node:assert/strict';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import {
  formatAccessibleStateSuffix,
  getGroupTokens,
  getNamespacedPatternId,
  VISUAL_ENCODING_TOKENS,
  VisualEncodingGroup,
} from '../../../src/core/visualization/visualEncoding';
import { NumericGrid } from '../../../src/components/inspection/NumericGrid';
import { ArchitectureGraph } from '../../../src/components/inspection/ArchitectureGraph';
import { DistributionView } from '../../../src/components/inspection/DistributionView';
import { AccessibleStatusBadge } from '../../../src/components/a11y/AccessibleStatusBadge';
import { EncodingLegend } from '../../../src/components/a11y/EncodingLegend';
import type { TensorRecord, TensorStats, UnifiedModel } from '../../../src/core/types';

test('visualEncoding token registry is complete and well-formed', () => {
  const entries = Object.entries(VISUAL_ENCODING_TOKENS);
  assert.ok(entries.length >= 30, 'expected all diagnostic states and categories');

  for (const [key, token] of entries) {
    assert.equal(token.key, key);
    assert.ok(token.label.trim().length > 0, `${key} missing label`);
    assert.ok(token.shortCode.trim().length > 0, `${key} missing shortCode`);
    assert.match(token.color, /^#[0-9A-Fa-f]{6}$/, `${key} invalid hex color`);
    assert.equal(token.rgb.length, 3, `${key} invalid rgb tuple`);
    assert.ok(token.svgPatternIdBase.startsWith('wl-pat-'), `${key} invalid svgPatternIdBase`);
    assert.ok(token.glyph.trim().length > 0, `${key} missing glyph`);
    assert.ok(token.cueDescription.trim().length > 0, `${key} missing cueDescription`);
  }
});

test('non-color cues are unique within each semantic visual encoding group', () => {
  const groupsWithUniquePattern: VisualEncodingGroup[] = [
    'matrix_state',
    'neuron_edge',
    'moe_health',
    'moe_state',
    'kl_series',
    'kl_marker',
    'alignment_suitability',
    'alignment_verdict',
    'provenance',
    'bit_field',
  ];

  for (const group of groupsWithUniquePattern) {
    const tokens = getGroupTokens(group);
    assert.ok(tokens.length >= 2, `group ${group} should contain at least 2 tokens`);
    const patterns = new Set(tokens.map((t) => t.patternKind));
    assert.equal(
      patterns.size,
      tokens.length,
      `group ${group} must have unique non-color patternKind per token`,
    );
    const glyphs = new Set(tokens.map((t) => t.glyph));
    assert.equal(
      glyphs.size,
      tokens.length,
      `group ${group} must have unique glyph per token`,
    );
  }

  // Neuron edges must differ by line dash (solid vs dashed)
  assert.equal(VISUAL_ENCODING_TOKENS.nonnegative_edge.dashArray.length, 0);
  assert.ok(VISUAL_ENCODING_TOKENS.negative_edge.dashArray.length >= 2);

  // KL series must have distinct dash styles
  const klSeriesDashes = new Set(
    getGroupTokens('kl_series').map((t) => t.dashArray.join(',')),
  );
  assert.equal(klSeriesDashes.size, 3);

  // Distribution baseline vs active must differ by patternKind and markerShape
  assert.notEqual(
    VISUAL_ENCODING_TOKENS.dist_baseline.patternKind,
    VISUAL_ENCODING_TOKENS.dist_active.patternKind,
  );
  assert.notEqual(
    VISUAL_ENCODING_TOKENS.dist_baseline.markerShape,
    VISUAL_ENCODING_TOKENS.dist_active_modified.markerShape,
  );
});

test('getNamespacedPatternId sanitizes React useId colons and avoids collisions across instances', () => {
  const idA = getNamespacedPatternId(':r1:', 'dist_baseline');
  const idB = getNamespacedPatternId(':r2:', 'dist_baseline');
  assert.notEqual(idA, idB);
  assert.ok(!idA.includes(':'), 'SVG pattern ID should not contain colons');
  assert.ok(idA.startsWith('wl-pat-dist-baseline-'));
});

test('formatAccessibleStateSuffix produces concise, deterministic state strings', () => {
  assert.equal(formatAccessibleStateSuffix({}), '');
  assert.equal(formatAccessibleStateSuffix({ isModified: true }), 'modified');
  assert.equal(formatAccessibleStateSuffix({ isBlastRadius: true }), 'blast radius');
  assert.equal(
    formatAccessibleStateSuffix({ isModified: true, isBlastRadius: true }),
    'modified, blast radius',
  );
  assert.equal(
    formatAccessibleStateSuffix({ isNonFinite: true, isBlastRadius: true }),
    'non-finite, blast radius',
  );
});

test('AccessibleStatusBadge and EncodingLegend pair aria-hidden SVG cues with plain text', () => {
  const badgeHtml = renderToStaticMarkup(
    createElement(AccessibleStatusBadge, { tokenKey: 'nonfinite' }),
  );
  assert.ok(badgeHtml.includes('aria-hidden="true"'));
  assert.ok(badgeHtml.includes('Non-finite (NaN/Inf)'));

  const legendHtml = renderToStaticMarkup(
    createElement(EncodingLegend, {
      items: ['nonnegative_edge', 'negative_edge'],
      ariaLabel: 'Sign legend',
    }),
  );
  assert.ok(legendHtml.includes('role="list"'));
  assert.ok(legendHtml.includes('aria-label="Sign legend"'));
  assert.ok(legendHtml.includes('Nonnegative stored coefficient (solid)'));
  assert.ok(legendHtml.includes('Negative stored coefficient (dashed)'));
});

test('NumericGrid exposes visible glyphs and aria-label state strings for modified and blast-radius cells', () => {
  const tensor: TensorRecord = {
    name: 'test.weight',
    dtype: 'F32',
    physicalShape: [2, 2],
    logicalShape: [2, 2],
    elementCount: 4,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: 16,
    layerIndex: 0,
    role: 'Other',
    group: 'Layer 0',
    isRawOnly: false,
  };
  const baseValues = Float32Array.from([0.1, 0.2, 0.3, 0.4]);
  const values = Float32Array.from([0.9, 0.2, 0.3, 0.4]); // (0,0) modified

  // Read-only mode
  const roMarkup = renderToStaticMarkup(
    createElement(NumericGrid, {
      tensor,
      values,
      baseValues,
      outerIndex: 0,
      selectedCell: { row: 0, col: 1 },
      blastRadiusCoords: [[1, 0]],
      isReadOnly: true,
      onSelectCell: () => {},
      onCommitCellEdit: () => {},
    }),
  );
  const roButtons = [
    ...roMarkup.matchAll(/<button\b[^>]*data-testid="readonly-grid-cell"[^>]*>[\s\S]*?<\/button>/g),
  ].map((m) => m[0]);
  assert.equal(roButtons.length, 4);
  assert.ok(roButtons[0].includes('modified'), 'modified read-only cell should include modified in aria-label');
  assert.ok(roButtons[0].includes(VISUAL_ENCODING_TOKENS.modified.glyph), 'modified read-only cell should render delta glyph');
  assert.ok(roButtons[2].includes('blast radius'), 'blast-radius read-only cell should include blast radius in aria-label');
  assert.ok(roButtons[2].includes(VISUAL_ENCODING_TOKENS.blast_radius.glyph), 'blast-radius read-only cell should render bracket glyph');

  // Editable mode
  const editMarkup = renderToStaticMarkup(
    createElement(NumericGrid, {
      tensor,
      values,
      baseValues,
      outerIndex: 0,
      selectedCell: { row: 0, col: 1 },
      blastRadiusCoords: [[1, 0]],
      isReadOnly: false,
      onSelectCell: () => {},
      onCommitCellEdit: () => {},
    }),
  );
  const editCells = [
    ...editMarkup.matchAll(/<div\b[^>]*data-testid="editable-grid-cell"[^>]*>[\s\S]*?<\/div>/g),
  ].map((m) => m[0]);
  assert.equal(editCells.length, 4);
  assert.ok(editCells[0].includes('aria-label="Outer 0, row 0, column 0; Value 0.9000; modified"'));
  assert.ok(editCells[0].includes(VISUAL_ENCODING_TOKENS.modified.glyph));
  assert.ok(editCells[2].includes('aria-label="Outer 0, row 1, column 0; Value 0.3000; blast radius"'));
  assert.ok(editCells[2].includes(VISUAL_ENCODING_TOKENS.blast_radius.glyph));
});

test('ArchitectureGraph renders MOD badge and modified aria-label suffix on modified nodes', () => {
  const tensor: TensorRecord = {
    name: 'blk.0.attn_q.weight',
    dtype: 'F32',
    physicalShape: [4, 4],
    logicalShape: [4, 4],
    elementCount: 16,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: 64,
    layerIndex: 0,
    role: 'Attention',
    group: 'Layer 0',
    isRawOnly: false,
  };
  const model: UnifiedModel = {
    id: 'test-model',
    fileName: 'test.gguf',
    format: 'gguf',
    formatVersion: '3',
    byteSize: 128,
    totalParams: 16,
    arch: 'llama',
    alignment: 32,
    endianness: 'le',
    isReadOnly: false,
    warnings: [],
    layoutFlags: [],
    metadata: [],
    tensors: [tensor],
    byteMapSegments: [],
    graph: {
      evidence: 'stored-name-scope',
      nodes: [
        {
          id: 'n0',
          label: 'Layer 0 · Attention',
          group: 'Layer 0',
          layerIndex: 0,
          opType: 'Attention',
          tensorNames: ['blk.0.attn_q.weight'],
          paramCount: 16,
          storedBytes: 64,
          storageScope: 'Layer 0',
          storageRole: 'Attention',
          x: 0,
          y: 0,
        },
      ],
      edges: [],
    },
  };

  const html = renderToStaticMarkup(
    createElement(ArchitectureGraph, {
      model,
      selectedTensorName: 'blk.0.attn_q.weight',
      modifiedTensorNames: new Set(['blk.0.attn_q.weight']),
      onSelectTensor: () => {},
    }),
  );
  assert.ok(html.includes('data-testid="node-modified-badge"'));
  assert.ok(html.includes(`${VISUAL_ENCODING_TOKENS.modified.glyph} ${VISUAL_ENCODING_TOKENS.modified.shortCode}`));
  assert.ok(html.includes('aria-label="Layer 0 · Attention · 1 stored tensors · modified"'));
});

test('DistributionView renders namespaced diagonal-stripe pattern for baseline bars and series legend', () => {
  const tensor: TensorRecord = {
    name: 'blk.0.ffn_down.weight',
    dtype: 'F32',
    physicalShape: [4, 4],
    logicalShape: [4, 4],
    elementCount: 16,
    byteOffset: 0,
    relativeOffset: 0,
    byteLength: 64,
    layerIndex: 0,
    role: 'FFN',
    group: 'Layer 0',
    isRawOnly: false,
  };
  const stats: TensorStats = {
    count: 16,
    min: -1,
    max: 1,
    mean: 0,
    std: 0.5,
    rms: 0.5,
    l1Norm: 4,
    l2Norm: 2,
    sparsity: 0,
    zeroCount: 0,
    nanCount: 0,
    infCount: 0,
    histMin: -1,
    histMax: 1,
    histBins: [2, 6, 6, 2],
    baselineBins: [3, 5, 5, 3],
    quantiles: { p1: -0.9, p5: -0.8, p50: 0, p95: 0.8, p99: 0.9 },
    topOutliers: [[0, 0, 1]],
  };

  const html = renderToStaticMarkup(
    createElement(DistributionView, {
      tensor,
      stats,
      onJumpToCell: () => {},
    }),
  );
  assert.ok(html.includes('<pattern id="wl-pat-dist-baseline-'), 'should define namespaced baseline pattern');
  assert.ok(html.includes('fill="url(#wl-pat-dist-baseline-'), 'baseline bars should reference namespaced pattern');
  assert.ok(html.includes('Baseline (striped)'));
  assert.ok(html.includes('Modified weights (solid + cap)'));
});
