import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  computeUnsavedEditSummary,
  countModifiedMetadata,
  formatUnsavedEditSummary,
} from '../../../src/core/editing/unsavedEdits';
import type { MetadataEntry } from '../../../src/core/types';

test('computeUnsavedEditSummary reports clean state when no edits exist', () => {
  const metadata: MetadataEntry[] = [
    { key: 'general.architecture', valueType: 'STRING', value: 'llama' },
  ];
  const summary = computeUnsavedEditSummary({
    isReadOnly: false,
    modifiedTensorCount: 0,
    metadata,
    gradientOverlayCount: 0,
  });
  assert.equal(summary.hasUnsavedEdits, false);
  assert.equal(summary.totalCount, 0);
});

test('computeUnsavedEditSummary detects tensor, metadata, and gradient edits', () => {
  const metadata: MetadataEntry[] = [
    { key: 'a', valueType: 'STRING', value: '1' },
    { key: 'b', valueType: 'STRING', value: '2', isModified: true },
    { key: 'c', valueType: 'STRING', value: '3', isAdded: true },
    { key: 'd', valueType: 'STRING', value: '4', isDeleted: true },
  ];
  assert.equal(countModifiedMetadata(metadata), 3);

  const summary = computeUnsavedEditSummary({
    modifiedTensorCount: 2,
    metadata,
    gradientOverlayCount: 1,
  });
  assert.equal(summary.hasUnsavedEdits, true);
  assert.equal(summary.tensorCount, 2);
  assert.equal(summary.metadataCount, 3);
  assert.equal(summary.gradientCount, 1);
  assert.equal(summary.totalCount, 6);
  assert.equal(
    formatUnsavedEditSummary(summary),
    '6 unsaved edits (2 tensors, 3 metadata entries, 1 gradient overlay)',
  );
});

test('computeUnsavedEditSummary never blocks read-only standalone .wmap sessions', () => {
  const summary = computeUnsavedEditSummary({
    isReadOnly: true,
    modifiedTensorCount: 3,
    metadata: [{ key: 'k', valueType: 'STRING', value: 'v', isModified: true }],
    gradientOverlayCount: 2,
  });
  assert.equal(summary.hasUnsavedEdits, false);
  assert.equal(summary.totalCount, 0);
});

test('formatUnsavedEditSummary handles singular counts cleanly', () => {
  const summary = computeUnsavedEditSummary({
    modifiedTensorCount: 1,
    metadata: [],
    gradientOverlayCount: 0,
  });
  assert.equal(formatUnsavedEditSummary(summary), '1 unsaved edit (1 tensor)');
});
