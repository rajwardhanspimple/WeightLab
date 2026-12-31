import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import {
  ContainerNodeLike,
  FocusableNodeLike,
  LayoutSplit,
  resolveOverflowCloseFocusTarget,
  ResponsiveToolbar,
  ResponsiveToolbarItem,
  shouldCloseOverflowOnSplitChange,
} from '../../../src/components/ui/ResponsiveToolbar';
import { TopBar } from '../../../src/components/shell/TopBar';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');

function readRepoFile(relPath: string): string {
  return fs.readFileSync(path.join(ROOT_DIR, relPath), 'utf8');
}

function createFakeNode(
  name: string,
  connected = true,
): FocusableNodeLike & ContainerNodeLike<unknown> & { name: string; focused: boolean } {
  const node = {
    name,
    isConnected: connected,
    focused: false,
    focus() {
      node.focused = true;
    },
    contains(other: unknown) {
      return other === node;
    },
  };
  return node;
}

function createFakeContainer(
  children: unknown[],
  options?: { connected?: boolean; preferred?: FocusableNodeLike | null; first?: FocusableNodeLike | null },
): ContainerNodeLike<unknown> {
  const container: ContainerNodeLike<unknown> = {
    isConnected: options?.connected ?? true,
    contains(other: unknown) {
      return other === container || children.includes(other);
    },
    querySelector(selector: string) {
      if (selector.includes('aria-selected')) {
        return options?.preferred ?? null;
      }
      return options?.first ?? null;
    },
  };
  return container;
}

test('ResponsiveToolbar with listRole="tablist" has valid tablist -> tab ownership with no un-roled intervening divs', () => {
  const items: ResponsiveToolbarItem[] = [
    {
      id: '3d-model',
      label: '3D Model',
      active: true,
      renderInline: () =>
        React.createElement(
          'button',
          { type: 'button', role: 'tab', 'aria-selected': true },
          '3D Model',
        ),
      renderOverflow: ({ closeMenu }) =>
        React.createElement('button', { type: 'button', onClick: closeMenu }, '3D Model'),
    },
    {
      id: 'heatmap',
      label: 'Heatmap',
      active: false,
      renderInline: () =>
        React.createElement(
          'button',
          { type: 'button', role: 'tab', 'aria-selected': false },
          'Heatmap',
        ),
      renderOverflow: ({ closeMenu }) =>
        React.createElement('button', { type: 'button', onClick: closeMenu }, 'Heatmap'),
    },
  ];

  const html = renderToStaticMarkup(
    React.createElement(ResponsiveToolbar, {
      items,
      listRole: 'tablist',
      listAriaLabel: 'Studio visualization lenses',
    }),
  );

  // Extract the inner HTML of the role="tablist" container.
  const tablistMatch = html.match(/<div[^>]*role="tablist"[^>]*>([\s\S]*?)<\/div>\s*<\/div>$/);
  assert.ok(tablistMatch, 'Expected rendered role="tablist" container');

  // Every <div> directly wrapping a role="tab" inside role="tablist" must have role="presentation" or role="none".
  const innerDivTags = [...tablistMatch[1].matchAll(/<div\b[^>]*>/g)].map((m) => m[0]);
  assert.ok(innerDivTags.length >= 2, 'Expected wrapper elements for each tab');
  for (const tag of innerDivTags) {
    assert.match(
      tag,
      /\brole="(?:presentation|none)"/,
      `Intervening <div> inside role="tablist" must have role="presentation" or role="none", got: ${tag}`,
    );
  }

  // Ensure both tabs rendered with role="tab".
  const tabMatches = [...tablistMatch[1].matchAll(/role="tab"/g)];
  assert.equal(tabMatches.length, 2);
});

test('ResponsiveToolbar overflow popover uses a labeled disclosure group instead of role="menu" around form controls', () => {
  const toolbarSource = readRepoFile('src/components/ui/ResponsiveToolbar.tsx');
  assert.equal(
    /role=["']menu["']/.test(toolbarSource),
    false,
    'ResponsiveToolbar.tsx must not render role="menu" around overflow controls (which include <select>/<input>)',
  );
  assert.equal(
    /aria-haspopup=["']menu["']/.test(toolbarSource),
    false,
    'ResponsiveToolbar.tsx disclosure trigger must not declare aria-haspopup="menu"',
  );
  assert.match(
    toolbarSource,
    /role="group"/,
    'ResponsiveToolbar.tsx should render a labeled disclosure container (role="group")',
  );
  assert.match(
    toolbarSource,
    /aria-expanded=\{open\}/,
    'ResponsiveToolbar.tsx disclosure trigger must expose aria-expanded',
  );

  // Confirm no toolbar caller renders <select> or <input> inside any role="menu".
  const callerFiles = [
    'src/App.tsx',
    'src/components/shell/TopBar.tsx',
    'src/components/spatial/Scene3DModel.tsx',
    'src/components/spatial/Scene3DNeurons.tsx',
    'src/components/spatial/Scene3DMoE.tsx',
  ];
  for (const file of callerFiles) {
    const src = readRepoFile(file);
    assert.equal(
      /role=["']menu["']/.test(src),
      false,
      `${file} must not declare role="menu" around toolbar overflow form controls`,
    );
    assert.equal(
      /role=["']menuitem(?:radio|checkbox)?["']/.test(src),
      false,
      `${file} must not render orphaned role="menuitem*" inside disclosure popovers`,
    );
  }
});

test('TopBar has no invalid aria-pressed on role="menuitem" in rendered markup or source', () => {
  const topBarSource = readRepoFile('src/components/shell/TopBar.tsx');
  assert.equal(
    /role=["']menuitem["']/.test(topBarSource),
    false,
    'TopBar.tsx must not combine role="menuitem" with disclosure buttons or aria-pressed',
  );

  const html = renderToStaticMarkup(
    React.createElement(TopBar, {
      onExplore: () => {},
      onTranslate: () => {},
      activeTab: 'studio',
      onSelectTab: () => {},
      onOpenExport: () => {},
      onOpenFiles: () => {},
      editCount: 0,
      isHighContrast: true,
      onToggleContrast: () => {},
    }),
  );

  // Check rendered buttons: contrast toggle has aria-pressed="true" and no role="menuitem".
  assert.match(html, /data-testid="contrast-mode-toggle"[^>]*aria-pressed="true"/);
  assert.equal(/role="menuitem"/.test(html), false);
});

test('ResponsiveToolbar renderOverflow passes focus-restoring closeMenu', () => {
  const toolbarSource = readRepoFile('src/components/ui/ResponsiveToolbar.tsx');
  assert.equal(
    toolbarSource.includes('renderOverflow({ closeMenu: () => closeMenu(false) })'),
    false,
    'renderOverflow must not call closeMenu(false) and drop focus to document.body',
  );
  assert.match(
    toolbarSource,
    /renderOverflow\(\{\s*closeMenu:\s*\(\)\s*=>\s*closeMenu\(true\)\s*\}\)/,
  );
});

test('resolveOverflowCloseFocusTarget restores focus to trigger on Escape and item activation', () => {
  const body = { name: 'body' };
  const docEl = { name: 'html' };
  const trigger = createFakeNode('more-trigger', true);
  const overflowItem = createFakeNode('overflow-item', false);
  const popover = createFakeContainer([overflowItem]);
  const root = createFakeContainer([trigger]);

  // Escape or item activation: focus was inside popover, popover unmounted so activeElement fell to body.
  const targetOnEscapeOrActivate = resolveOverflowCloseFocusTarget({
    returnFocus: true,
    activeBeforeClose: overflowItem,
    currentActive: body,
    body,
    documentElement: docEl,
    popover,
    trigger,
    root,
  });
  assert.strictEqual(targetOnEscapeOrActivate, trigger);

  // If focus intentionally moved to an external target (e.g., modal dialog Close button), do not steal focus.
  const modalCloseButton = createFakeNode('modal-close', true);
  const targetWithExternalFocus = resolveOverflowCloseFocusTarget({
    returnFocus: true,
    activeBeforeClose: overflowItem,
    currentActive: modalCloseButton,
    body,
    documentElement: docEl,
    popover,
    trigger,
    root,
  });
  assert.strictEqual(targetWithExternalFocus, null);

  // Outside pointer click passes returnFocus=false and does not yank focus back.
  const targetOnOutsideClick = resolveOverflowCloseFocusTarget({
    returnFocus: false,
    activeBeforeClose: overflowItem,
    currentActive: body,
    body,
    documentElement: docEl,
    popover,
    trigger,
    root,
  });
  assert.strictEqual(targetOnOutsideClick, null);
});

test('resize while popover is open closes popover and restores focus to trigger or active toolbar control', () => {
  const narrowSplit: LayoutSplit = {
    visiblePrimaryIds: ['3d-model', '3d-neurons'],
    visibleTrailingIds: ['colormap'],
    overflowPrimaryIds: ['distribution', 'grid'],
    overflowTrailingIds: ['undo', 'redo'],
  };
  const mediumSplit: LayoutSplit = {
    visiblePrimaryIds: ['3d-model', '3d-neurons', 'distribution'],
    visibleTrailingIds: ['colormap', 'undo'],
    overflowPrimaryIds: ['grid'],
    overflowTrailingIds: ['redo'],
  };
  const wideSplit: LayoutSplit = {
    visiblePrimaryIds: ['3d-model', '3d-neurons', 'distribution', 'grid'],
    visibleTrailingIds: ['colormap', 'undo', 'redo'],
    overflowPrimaryIds: [],
    overflowTrailingIds: [],
  };

  // Unchanged split while open should NOT close.
  assert.equal(shouldCloseOverflowOnSplitChange(true, narrowSplit, narrowSplit), false);
  // Resize while closed is a no-op.
  assert.equal(shouldCloseOverflowOnSplitChange(false, narrowSplit, mediumSplit), false);
  // Resize while open that changes overflow items MUST close.
  assert.equal(shouldCloseOverflowOnSplitChange(true, narrowSplit, mediumSplit), true);
  // Resize while open that eliminates all overflow MUST close.
  assert.equal(shouldCloseOverflowOnSplitChange(true, narrowSplit, wideSplit), true);

  const body = { name: 'body' };
  const docEl = { name: 'html' };
  const overflowItem = createFakeNode('overflow-item', false);
  const popover = createFakeContainer([overflowItem]);

  // Case 1: Resize narrows/widens while trigger stays mounted -> focus returns to trigger.
  const connectedTrigger = createFakeNode('more-trigger', true);
  const rootWithTrigger = createFakeContainer([connectedTrigger]);
  const target1 = resolveOverflowCloseFocusTarget({
    returnFocus: true,
    activeBeforeClose: overflowItem,
    currentActive: body,
    body,
    documentElement: docEl,
    popover,
    trigger: connectedTrigger,
    root: rootWithTrigger,
  });
  assert.strictEqual(target1, connectedTrigger);

  // Case 2: Resize widens until overflowCount === 0 and trigger unmounts -> focus falls back to active tab, never body.
  const disconnectedTrigger = createFakeNode('more-trigger', false);
  const activeTab = createFakeNode('active-tab', true);
  const rootWithoutTrigger = createFakeContainer([activeTab], { preferred: activeTab });
  const target2 = resolveOverflowCloseFocusTarget({
    returnFocus: true,
    activeBeforeClose: overflowItem,
    currentActive: body,
    body,
    documentElement: docEl,
    popover,
    trigger: disconnectedTrigger,
    root: rootWithoutTrigger,
  });
  assert.strictEqual(target2, activeTab);
});
