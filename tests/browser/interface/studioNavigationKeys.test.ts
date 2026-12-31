import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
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
  const source = readFileSync(new URL('../../../src/App.tsx', import.meta.url), 'utf8');
  const listener = source.match(/const keyboard=\(e:KeyboardEvent\)=>\{([\s\S]*?)window\.addEventListener\('keydown',keyboard\)/)?.[1];
  assert.ok(listener, 'Expected the compact Studio navigation listener');
  const guard = listener.indexOf('shouldLeaveNavigationKeyToTarget(e.defaultPrevented,e.isComposing,e.target as HTMLElement|null))return;');
  assert.ok(guard >= 0);
  assert.ok(listener.indexOf("if(e.key==='Escape'") > guard);
  assert.ok(listener.indexOf("if(e.altKey") > guard);
});
