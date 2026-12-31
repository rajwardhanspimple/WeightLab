import test from 'node:test';
import assert from 'node:assert/strict';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import {
  getGlossaryEntry,
  resolveGlossaryTerm,
  TECHNICAL_GLOSSARY,
  type GlossaryTermId,
} from '../../../src/core/interface/glossary';
import { TermPopover } from '../../../src/components/ui/TermPopover';

const REQUIRED_TERMS: GlossaryTermId[] = [
  'NVFP4',
  'MXFP4',
  'Q4_K',
  'Q6_K',
  'Virtual Stream',
  'UE4M3',
  'E2M1',
  'RMS',
  'κ',
  '>4σ',
  'IEEE-754',
  'SafeTensors',
];

test('glossary defines all 12 required WeightLab technical terms with concise definitions (<= 2 sentences)', () => {
  for (const id of REQUIRED_TERMS) {
    const entry = getGlossaryEntry(id);
    assert.ok(entry, `missing glossary entry for ${id}`);
    assert.equal(entry.id, id);
    assert.ok(entry.term.trim().length > 0);
    assert.ok(entry.shortLabel.trim().length > 0);
    const sentences = entry.definition
      .split(/(?<=[.!?])\s+/)
      .map((s) => s.trim())
      .filter(Boolean);
    assert.ok(
      sentences.length >= 1 && sentences.length <= 2,
      `glossary definition for ${id} should be 1-2 sentences, got ${sentences.length}`,
    );
  }
  assert.equal(Object.keys(TECHNICAL_GLOSSARY).length, REQUIRED_TERMS.length);
});

test('resolveGlossaryTerm maps dtypes, field labels, and format versions cleanly', () => {
  assert.equal(resolveGlossaryTerm('F32')?.id, 'IEEE-754');
  assert.equal(resolveGlossaryTerm('F16')?.id, 'IEEE-754');
  assert.equal(resolveGlossaryTerm('BF16')?.id, 'IEEE-754');
  assert.equal(resolveGlossaryTerm('Q4_K_M')?.id, 'Q4_K');
  assert.equal(resolveGlossaryTerm('UE4M3 Sub-Scale d[0]')?.id, 'UE4M3');
  assert.equal(resolveGlossaryTerm('E2M1 FP4 pair')?.id, 'E2M1');
  assert.equal(resolveGlossaryTerm('SafeTensors · Live HF')?.id, 'SafeTensors');
  assert.equal(resolveGlossaryTerm('Virtual Stream')?.id, 'Virtual Stream');
  assert.equal(resolveGlossaryTerm('κ')?.id, 'κ');
  assert.equal(resolveGlossaryTerm('>4σ')?.id, '>4σ');
  assert.equal(resolveGlossaryTerm('unrecognized_token'), null);
});

test('TermPopover renders keyboard-accessible help trigger with accessible name and aria-expanded', () => {
  const html = renderToStaticMarkup(createElement(TermPopover, { term: 'NVFP4' }));
  assert.ok(html.includes('type="button"'));
  assert.ok(html.includes('aria-label="Help: NVFP4"'));
  assert.ok(html.includes('aria-expanded="false"'));
  assert.ok(html.includes('data-testid="term-help-NVFP4"'));
});
