import assert from 'node:assert/strict';
import test from 'node:test';
import { createElement, Fragment } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { TabList, TabPanel } from '../../../src/components/ui/TabList';

type TabId = 'alpha' | 'beta';
const items = [{ id: 'alpha', label: 'Alpha' }, { id: 'beta', label: 'Beta' }] as const;

function renderLazyGroup(activeId: TabId) {
  return renderToStaticMarkup(createElement(Fragment, null,
    createElement(TabList<TabId>, {
      items, activeId, onChange: () => {}, ariaLabel: 'Example tabs', idPrefix: 'example',
    }),
    ...items.map(item => createElement(TabPanel, {
      key: item.id, idPrefix: 'example', tabId: item.id, active: item.id === activeId,
    }, `Content for ${item.id}`)),
  ));
}

function tabTag(html: string, id: TabId) {
  const tag = html.match(/<button[^>]*>/g)?.find(value => value.includes(`id="example-tab-${id}"`));
  assert.ok(tag, `Tab ${id} is rendered`);
  return tag;
}

test('lazy tab controls identify only the mounted panel in either selected state', () => {
  for (const activeId of ['alpha', 'beta'] as const) {
    const inactiveId = activeId === 'alpha' ? 'beta' : 'alpha';
    const html = renderLazyGroup(activeId);
    assert.match(tabTag(html, activeId), /aria-selected="true"/);
    assert.match(tabTag(html, activeId), /tabindex="0"/i);
    assert.ok(tabTag(html, activeId).includes(`aria-controls="example-panel-${activeId}"`));
    assert.match(tabTag(html, inactiveId), /aria-selected="false"/);
    assert.match(tabTag(html, inactiveId), /tabindex="-1"/i);
    assert.doesNotMatch(tabTag(html, inactiveId), /aria-controls=/);
    assert.ok(html.includes(`id="example-panel-${activeId}"`));
    assert.ok(html.includes(`aria-labelledby="example-tab-${activeId}"`));
    assert.ok(!html.includes(`id="example-panel-${inactiveId}"`));
    assert.ok(!html.includes(`Content for ${inactiveId}`));
  }
});

test('a standalone tab list without an explicit panel group does not advertise missing controls', () => {
  const html = renderToStaticMarkup(createElement(TabList<TabId>, {
    items, activeId: 'alpha', onChange: () => {}, ariaLabel: 'Standalone tabs',
  }));
  assert.match(html, /role="tablist"/);
  assert.match(html, /aria-selected="true"/);
  assert.doesNotMatch(html, /aria-controls=/);
});
