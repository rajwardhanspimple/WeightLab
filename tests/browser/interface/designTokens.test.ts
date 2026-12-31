import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  buildCssTokenBlock,
  buildNativeHeader,
  normalizeNewlines,
  replaceGeneratedCssBlock,
} from '../../../scripts/generate-tokens.mjs';
import {
  checkGeneratedParity,
  findTailwindHexViolations,
} from '../../../scripts/check-hex-tokens.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

test('canonical design-tokens manifest defines dark and high-contrast values for every semantic color', () => {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(ROOT, 'design-tokens', 'tokens.json'), 'utf8'),
  );
  assert.equal(manifest.$schema, 'weightlab.design-tokens/1');
  assert.equal(manifest.fonts.display.family, 'Plus Jakarta Sans');
  assert.equal(manifest.fonts.sans.family, 'IBM Plex Sans');
  assert.equal(manifest.fonts.mono.family, 'JetBrains Mono');

  const colorEntries = Object.entries(manifest.colors) as [
    string,
    { dark: string; highContrast: string },
  ][];
  assert.ok(colorEntries.length >= 25, 'expected full semantic token set');
  for (const [name, pair] of colorEntries) {
    assert.match(pair.dark, /^#[0-9A-Fa-f]{6}$/, `${name}.dark must be 6-digit hex`);
    assert.match(
      pair.highContrast,
      /^#[0-9A-Fa-f]{6}$/,
      `${name}.highContrast must be 6-digit hex`,
    );
  }
});

test('generated CSS and C++ token files stay in sync with design-tokens/tokens.json', () => {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(ROOT, 'design-tokens', 'tokens.json'), 'utf8'),
  );
  const indexCss = normalizeNewlines(
    fs.readFileSync(path.join(ROOT, 'src', 'index.css'), 'utf8'),
  );
  assert.equal(
    indexCss,
    replaceGeneratedCssBlock(indexCss, buildCssTokenBlock(manifest)),
    'src/index.css generated token block must match design-tokens/tokens.json',
  );
  const cssWithoutComments = indexCss.replace(/\/\*[\s\S]*?\*\//g, '');
  assert.ok(
    !/forced-color-adjust\s*:\s*none/i.test(cssWithoutComments),
    'src/index.css must preserve Windows Forced Colors Mode',
  );

  const nativeHeader = normalizeNewlines(
    fs.readFileSync(
      path.join(ROOT, 'studio-native', 'src', 'design-tokens.hpp'),
      'utf8',
    ),
  );
  assert.equal(
    nativeHeader,
    buildNativeHeader(manifest),
    'studio-native/src/design-tokens.hpp must match design-tokens/tokens.json',
  );
});

test('generated token parity check tolerates Windows CRLF checkouts', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'weightlab-crlf-tokens-'));
  try {
    const toCrlf = (content: string) => content.replace(/\r?\n/g, '\r\n');
    for (const rel of [
      'design-tokens/tokens.json',
      'src/index.css',
      'studio-native/src/design-tokens.hpp',
    ]) {
      const dst = path.join(tmpDir, rel);
      fs.mkdirSync(path.dirname(dst), { recursive: true });
      fs.writeFileSync(dst, toCrlf(fs.readFileSync(path.join(ROOT, rel), 'utf8')), 'utf8');
    }
    assert.deepEqual(checkGeneratedParity(tmpDir), []);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('static hex audit reports zero hardcoded Tailwind arbitrary hex classes across src/ and index.html', () => {
  const violations = findTailwindHexViolations(ROOT);
  assert.deepEqual(violations, []);
});

test('bundled self-hosted woff2 fonts exist locally with valid wOF2 headers', () => {
  const fontDir = path.join(ROOT, 'src', 'fonts');
  const files = fs.readdirSync(fontDir).filter((f) => f.endsWith('.woff2'));
  assert.ok(files.some((f) => f.startsWith('plus-jakarta-sans-')), 'Plus Jakarta Sans woff2 bundled');
  assert.ok(files.some((f) => f.startsWith('ibm-plex-sans-')), 'IBM Plex Sans woff2 bundled');
  assert.ok(files.some((f) => f.startsWith('jetbrains-mono-')), 'JetBrains Mono woff2 bundled');
  for (const file of files) {
    const header = fs.readFileSync(path.join(fontDir, file)).subarray(0, 4).toString('ascii');
    assert.equal(header, 'wOF2', `${file} must have valid wOF2 magic header`);
  }
});
