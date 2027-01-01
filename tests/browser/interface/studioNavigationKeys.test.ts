import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { resolveShortcutAction } from '../../../src/core/interface/shortcuts';
import { shouldLeaveNavigationKeyToTarget } from '../../../src/core/interface/studioNavigationKeys';

test('compact Studio navigation leaves form and editable targets alone', () => {
  for (const tagName of ['INPUT', 'TEXTAREA', 'SELECT']) {
    assert.equal(shouldLeaveNavigationKeyToTarget(false, false, { tagName }), true);
  }
  assert.equal(shouldLeaveNavigationKeyToTarget(false, false, { tagName: 'DIV', isContentEditable: true }), true);
  for (const tagName of ['BUTTON', 'DIV', 'CANVAS']) {
    assert.equal(shouldLeaveNavigationKeyToTarget(false, false, { tagName }), false);
  }
  assert.equal(shouldLeaveNavigationKeyToTarget(false, false, null), false);
});

test('composition and previously handled keys retain ownership outside controls', () => {
  assert.equal(shouldLeaveNavigationKeyToTarget(true, false, { tagName: 'BUTTON' }), true);
  assert.equal(shouldLeaveNavigationKeyToTarget(false, true, { tagName: 'DIV' }), true);
  assert.equal(shouldLeaveNavigationKeyToTarget(true, true, null), true);
});

test('the actual compact drawer navigation listener guards before Escape', () => {
  // Source wiring complements the pure tests; it is not an interactive browser or IME test.
  const appSource = readFileSync(new URL('../../../src/App.tsx', import.meta.url), 'utf8');
  const listener = appSource.match(/const onKeyDown = \(e: KeyboardEvent\) => \{([\s\S]*?)window\.addEventListener\('keydown', onKeyDown\)/)?.[1];
  assert.ok(listener, 'Expected the centralized Studio navigation listener in App.tsx');
  assert.ok(listener.includes('resolveShortcutAction(e,'), 'Expected App.tsx listener to route through resolveShortcutAction');
  assert.ok(listener.includes("case 'close-overlay':"), 'Expected App.tsx listener to handle compact drawer Escape via close-overlay');

  const shortcutsSource = readFileSync(new URL('../../../src/core/interface/shortcuts.ts', import.meta.url), 'utf8');
  const guard = shortcutsSource.indexOf('shouldLeaveNavigationKeyToTarget(');
  assert.ok(guard >= 0, 'Expected resolveShortcutAction to invoke shouldLeaveNavigationKeyToTarget');
  assert.ok(shortcutsSource.indexOf("if (event.key === 'Escape')") > guard);
  assert.ok(shortcutsSource.indexOf('for (const def of SHORTCUT_REGISTRY)') > guard);

  const studioCtx = {
    readOnlyLocalMoE: false,
    hasOpenDialog: false,
    isPaletteOpen: false,
    workspaceTab: 'studio' as const,
  };
  assert.equal(resolveShortcutAction({ key: 'Escape', target: { tagName: 'INPUT' } }, studioCtx), null);
  assert.equal(resolveShortcutAction({ key: 'Escape', target: { tagName: 'SELECT' } }, studioCtx), null);
  assert.equal(resolveShortcutAction({ key: 'Escape', isComposing: true }, studioCtx), null);
  assert.equal(resolveShortcutAction({ key: 'Escape', defaultPrevented: true }, studioCtx), null);
  assert.equal(resolveShortcutAction({ key: 'f', altKey: true, isComposing: true }, studioCtx), null);
  assert.equal(resolveShortcutAction({ key: 'Escape', target: { tagName: 'BUTTON' } }, studioCtx), 'close-overlay');
});
