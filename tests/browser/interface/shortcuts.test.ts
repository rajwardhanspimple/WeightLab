import assert from 'node:assert/strict';
import test from 'node:test';
import {
  filterPaletteCommands,
  formatKeyCombo,
  formatShortcutAllLabels,
  formatShortcutLabel,
  getShortcutById,
  getShortcutsByCategory,
  getWorkspaceShortcutId,
  isEditableTarget,
  isMacPlatform,
  resolveShortcutAction,
  SHORTCUT_REGISTRY,
  ShortcutResolutionContext,
} from '../../../src/core/interface/shortcuts';

const DEFAULT_CTX: ShortcutResolutionContext = {
  readOnlyLocalMoE: false,
  hasOpenDialog: false,
  isPaletteOpen: false,
  workspaceTab: 'studio',
};

test('isEditableTarget detects INPUT, TEXTAREA, SELECT, and contentEditable elements', () => {
  assert.equal(isEditableTarget({ tagName: 'INPUT' }), true);
  assert.equal(isEditableTarget({ tagName: 'textarea' }), true);
  assert.equal(isEditableTarget({ tagName: 'SELECT' }), true);
  assert.equal(isEditableTarget({ tagName: 'DIV', isContentEditable: true }), true);
  assert.equal(
    isEditableTarget({
      tagName: 'DIV',
      getAttribute: (name) => (name === 'contenteditable' ? 'true' : null),
    }),
    true,
  );
  assert.equal(
    isEditableTarget({
      tagName: 'SPAN',
      closest: (sel) => (sel.includes('contenteditable') ? {} : null),
    }),
    true,
  );

  assert.equal(isEditableTarget({ tagName: 'BUTTON' }), false);
  assert.equal(isEditableTarget({ tagName: 'DIV', isContentEditable: false }), false);
  assert.equal(isEditableTarget(null), false);
  assert.equal(isEditableTarget(undefined), false);
});

test('target-element guards block Ctrl+Z, Ctrl+Y, ?, /, Ctrl+O, Ctrl+S, Ctrl+K, and Alt+1..6 on focused inputs and selects', () => {
  const editableTargets = [
    { tagName: 'SELECT' },
    { tagName: 'INPUT' },
    { tagName: 'TEXTAREA' },
    { tagName: 'DIV', isContentEditable: true },
  ];

  const events = [
    { key: 'z', ctrlKey: true },
    { key: 'y', ctrlKey: true },
    { key: 'z', ctrlKey: true, shiftKey: true },
    { key: '?', shiftKey: true },
    { key: '/' },
    { key: 'o', ctrlKey: true },
    { key: 's', ctrlKey: true },
    { key: 'k', ctrlKey: true },
    { key: '1', altKey: true },
    { key: '5', altKey: true },
    { key: 'f', altKey: true },
    { key: 'Escape' },
  ];

  for (const target of editableTargets) {
    for (const ev of events) {
      assert.equal(
        resolveShortcutAction({ ...ev, target }, DEFAULT_CTX),
        null,
        `Expected ${JSON.stringify(ev)} on ${target.tagName} to be ignored`,
      );
    }
  }

  for (const ev of events) {
    assert.equal(
      resolveShortcutAction({ ...ev, isComposing: true }, DEFAULT_CTX),
      null,
      `Expected ${JSON.stringify(ev)} during IME composition to be ignored`,
    );
  }
});

test('readOnlyLocalMoE blocks undo, redo, and Ctrl+S export while allowing navigation and help', () => {
  const roCtx: ShortcutResolutionContext = {
    ...DEFAULT_CTX,
    readOnlyLocalMoE: true,
    workspaceTab: 'moe',
  };

  assert.equal(resolveShortcutAction({ key: 'z', ctrlKey: true }, roCtx), null);
  assert.equal(resolveShortcutAction({ key: 'y', ctrlKey: true }, roCtx), null);
  assert.equal(resolveShortcutAction({ key: 'z', ctrlKey: true, shiftKey: true }, roCtx), null);
  assert.equal(resolveShortcutAction({ key: 's', ctrlKey: true }, roCtx), null);

  assert.equal(resolveShortcutAction({ key: 'k', ctrlKey: true }, roCtx), 'open-command-palette');
  assert.equal(resolveShortcutAction({ key: '?', shiftKey: true }, roCtx), 'open-shortcut-help');
  assert.equal(resolveShortcutAction({ key: '/' }, roCtx), 'focus-tensor-search');
  assert.equal(resolveShortcutAction({ key: 'o', ctrlKey: true }, roCtx), 'open-files');
  assert.equal(resolveShortcutAction({ key: '1', altKey: true }, roCtx), 'workspace-studio');
  assert.equal(resolveShortcutAction({ key: '6', altKey: true }, roCtx), 'workspace-metadata');
});

test('open modal dialog suppresses global shortcuts except Ctrl+K palette toggle', () => {
  const modalCtx: ShortcutResolutionContext = {
    ...DEFAULT_CTX,
    hasOpenDialog: true,
    isPaletteOpen: false,
  };

  assert.equal(resolveShortcutAction({ key: '?', shiftKey: true }, modalCtx), null);
  assert.equal(resolveShortcutAction({ key: '/' }, modalCtx), null);
  assert.equal(resolveShortcutAction({ key: 'o', ctrlKey: true }, modalCtx), null);
  assert.equal(resolveShortcutAction({ key: 's', ctrlKey: true }, modalCtx), null);
  assert.equal(resolveShortcutAction({ key: 'z', ctrlKey: true }, modalCtx), null);
  assert.equal(resolveShortcutAction({ key: '2', altKey: true }, modalCtx), null);
  assert.equal(resolveShortcutAction({ key: 'Escape' }, modalCtx), null);

  // Ctrl+K toggles palette even when another dialog is open (if not in an input)
  assert.equal(resolveShortcutAction({ key: 'k', ctrlKey: true }, modalCtx), 'open-command-palette');

  // Ctrl+K toggles palette closed even when focus is inside the palette's search input
  const paletteCtx: ShortcutResolutionContext = {
    ...DEFAULT_CTX,
    hasOpenDialog: true,
    isPaletteOpen: true,
  };
  assert.equal(
    resolveShortcutAction({ key: 'k', ctrlKey: true, target: { tagName: 'INPUT' } }, paletteCtx),
    'open-command-palette',
  );
  assert.equal(
    resolveShortcutAction({ key: 'k', metaKey: true, target: { tagName: 'INPUT' } }, paletteCtx),
    'open-command-palette',
  );
});

test('resolves core direct shortcuts and Alt+1..6 across workspaces and studio-scoped panel shortcuts', () => {
  assert.equal(resolveShortcutAction({ key: 'k', ctrlKey: true }, DEFAULT_CTX), 'open-command-palette');
  assert.equal(resolveShortcutAction({ key: 'k', metaKey: true }, DEFAULT_CTX), 'open-command-palette');
  assert.equal(resolveShortcutAction({ key: '?', shiftKey: true }, DEFAULT_CTX), 'open-shortcut-help');
  assert.equal(resolveShortcutAction({ key: '/' }, DEFAULT_CTX), 'focus-tensor-search');
  assert.equal(resolveShortcutAction({ key: 'o', ctrlKey: true }, DEFAULT_CTX), 'open-files');
  assert.equal(resolveShortcutAction({ key: 's', ctrlKey: true }, DEFAULT_CTX), 'open-export');
  assert.equal(resolveShortcutAction({ key: 'z', ctrlKey: true }, DEFAULT_CTX), 'undo');
  assert.equal(resolveShortcutAction({ key: 'y', ctrlKey: true }, DEFAULT_CTX), 'redo');
  assert.equal(resolveShortcutAction({ key: 'z', ctrlKey: true, shiftKey: true }, DEFAULT_CTX), 'redo');
  assert.equal(resolveShortcutAction({ key: 'Escape' }, DEFAULT_CTX), 'close-overlay');

  assert.equal(resolveShortcutAction({ key: '1', altKey: true }, DEFAULT_CTX), 'workspace-studio');
  assert.equal(resolveShortcutAction({ key: '2', altKey: true }, DEFAULT_CTX), 'workspace-moe');
  assert.equal(resolveShortcutAction({ key: '3', altKey: true }, DEFAULT_CTX), 'workspace-gradients');
  assert.equal(resolveShortcutAction({ key: '4', altKey: true }, DEFAULT_CTX), 'workspace-ablation');
  assert.equal(resolveShortcutAction({ key: '5', altKey: true }, DEFAULT_CTX), 'workspace-diff');
  assert.equal(resolveShortcutAction({ key: '6', altKey: true }, DEFAULT_CTX), 'workspace-metadata');

  // Studio-scoped shortcuts work in Studio and are ignored in other workspaces
  assert.equal(resolveShortcutAction({ key: 'e', altKey: true }, DEFAULT_CTX), 'toggle-explorer');
  assert.equal(resolveShortcutAction({ key: 'i', altKey: true }, DEFAULT_CTX), 'toggle-inspector');
  assert.equal(resolveShortcutAction({ key: 'f', altKey: true }, DEFAULT_CTX), 'toggle-canvas-focus');

  const nonStudioCtx: ShortcutResolutionContext = { ...DEFAULT_CTX, workspaceTab: 'gradients' };
  assert.equal(resolveShortcutAction({ key: 'e', altKey: true }, nonStudioCtx), null);
  assert.equal(resolveShortcutAction({ key: 'i', altKey: true }, nonStudioCtx), null);
  assert.equal(resolveShortcutAction({ key: 'f', altKey: true }, nonStudioCtx), null);
  // Global shortcuts still work in other workspaces
  assert.equal(resolveShortcutAction({ key: '/' }, nonStudioCtx), 'focus-tensor-search');
  assert.equal(resolveShortcutAction({ key: '1', altKey: true }, nonStudioCtx), 'workspace-studio');
});

test('registry lookup, uniqueness, formatting, and category grouping stay consistent', () => {
  const ids = new Set(SHORTCUT_REGISTRY.map((d) => d.id));
  assert.equal(ids.size, SHORTCUT_REGISTRY.length);

  assert.equal(getWorkspaceShortcutId('studio'), 'workspace-studio');
  assert.equal(getWorkspaceShortcutId('metadata'), 'workspace-metadata');
  assert.equal(getShortcutById('open-command-palette').label, 'Command Palette');

  assert.equal(formatShortcutLabel('open-command-palette', false), 'Ctrl+K');
  assert.equal(formatShortcutLabel('open-command-palette', true), 'Cmd+K');
  assert.equal(formatShortcutLabel('open-shortcut-help', false), '?');
  assert.equal(formatShortcutLabel('workspace-studio', false), 'Alt+1');
  assert.equal(formatShortcutLabel('workspace-studio', true), 'Option+1');
  assert.deepEqual(formatShortcutAllLabels('redo', false), ['Ctrl+Y', 'Ctrl+Shift+Z']);
  assert.equal(formatKeyCombo({ key: 'Escape' }, false), 'Esc');

  assert.equal(isMacPlatform('MacIntel'), true);
  assert.equal(isMacPlatform('Linux x86_64'), false);

  const grouped = getShortcutsByCategory();
  const totalGrouped = grouped.reduce((sum, g) => sum + g.items.length, 0);
  assert.equal(totalGrouped, SHORTCUT_REGISTRY.length);
});

test('filterPaletteCommands filters by label, description, category, keywords, and shortcut key', () => {
  const sample = [
    {
      id: 'nav-moe',
      label: 'Go to MoE 3D',
      description: 'Switch to Mixture of Experts workspace',
      category: 'Navigation' as const,
      shortcutId: 'workspace-moe' as const,
      keywords: ['experts', 'router'],
    },
    {
      id: 'export',
      label: 'Export & Verify',
      description: 'Export patched weights with SHA-256 verification',
      category: 'Actions' as const,
      shortcutId: 'open-export' as const,
      keywords: ['save', 'download'],
    },
    {
      id: 'contrast',
      label: 'Toggle High Contrast',
      description: 'Switch between standard dark and high contrast mode',
      category: 'Actions' as const,
      keywords: ['theme', 'a11y'],
    },
  ];

  assert.equal(filterPaletteCommands(sample, '').length, 3);
  assert.deepEqual(
    filterPaletteCommands(sample, 'moe').map((c) => c.id),
    ['nav-moe'],
  );
  assert.deepEqual(
    filterPaletteCommands(sample, 'ctrl+s').map((c) => c.id),
    ['export'],
  );
  assert.deepEqual(
    filterPaletteCommands(sample, 'a11y').map((c) => c.id),
    ['contrast'],
  );
  assert.deepEqual(
    filterPaletteCommands(sample, 'nonexistent-xyz').map((c) => c.id),
    [],
  );
});
