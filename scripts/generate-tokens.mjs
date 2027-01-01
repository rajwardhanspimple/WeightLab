#!/usr/bin/env node
/**
 * Generates unified browser CSS tokens (Tailwind v4 @theme + high-contrast overrides
 * in src/index.css) and native C++/Qt token constants (studio-native/src/design-tokens.hpp)
 * from the canonical manifest at design-tokens/tokens.json.
 *
 * Pass --check to verify outputs are up-to-date without modifying files.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MANIFEST_PATH = path.join(ROOT, 'design-tokens', 'tokens.json');
const INDEX_CSS_PATH = path.join(ROOT, 'src', 'index.css');
const NATIVE_HEADER_PATH = path.join(ROOT, 'studio-native', 'src', 'design-tokens.hpp');

const BEGIN_MARKER = '/* BEGIN GENERATED TOKENS */';
const END_MARKER = '/* END GENERATED TOKENS */';

function toPascalCase(tokenName) {
  return tokenName
    .split('-')
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join('');
}

function formatFontStack(font) {
  return [`"${font.family}"`, ...font.fallbacks].join(', ');
}

export function buildCssTokenBlock(manifest) {
  const fontLines = Object.entries(manifest.fonts).map(
    ([name, font]) => `  --font-${name}: ${formatFontStack(font)};`,
  );
  const colorLines = Object.entries(manifest.colors).map(
    ([name, value]) => `  --color-${name}: ${value.dark};`,
  );
  const highContrastMediaLines = Object.entries(manifest.colors).map(
    ([name, value]) => `    --color-${name}: ${value.highContrast};`,
  );
  const highContrastAttrLines = Object.entries(manifest.colors).map(
    ([name, value]) => `  --color-${name}: ${value.highContrast};`,
  );

  return [
    BEGIN_MARKER,
    '/* Generated from design-tokens/tokens.json via scripts/generate-tokens.mjs. Do not edit manually. */',
    '@theme {',
    ...fontLines,
    '',
    ...colorLines,
    '}',
    '',
    '/* High-contrast theme overrides (WCAG 2.2 SC 1.4.3 / G18 / G174).',
    ' * Preserves Windows Forced Colors Mode by not setting forced-color-adjust: none. */',
    '@media (prefers-contrast: more) {',
    '  :root:not([data-contrast="default"]) {',
    ...highContrastMediaLines,
    '  }',
    '}',
    '',
    ':root[data-contrast="high"] {',
    ...highContrastAttrLines,
    '}',
    END_MARKER,
  ].join('\n');
}

export function buildNativeHeader(manifest) {
  const fontDecls = Object.entries(manifest.fonts).map(
    ([name, font]) => `inline constexpr const char* kFont${toPascalCase(name)} = "${font.family}";`,
  );
  const darkDecls = Object.entries(manifest.colors).map(
    ([name, value]) => `inline constexpr const char* k${toPascalCase(name)} = "${value.dark}";`,
  );
  const hcDecls = Object.entries(manifest.colors).map(
    ([name, value]) => `inline constexpr const char* kHighContrast${toPascalCase(name)} = "${value.highContrast}";`,
  );

  return [
    '#pragma once',
    '// Generated from design-tokens/tokens.json via scripts/generate-tokens.mjs.',
    '// Do not edit manually.',
    '',
    'namespace wl::tokens {',
    '',
    ...fontDecls,
    '',
    ...darkDecls,
    '',
    ...hcDecls,
    '',
    '} // namespace wl::tokens',
    '',
  ].join('\n');
}

export function normalizeNewlines(text) {
  return text.replace(/\r\n/g, '\n');
}

export function replaceGeneratedCssBlock(cssContent, generatedBlock) {
  const startIdx = cssContent.indexOf(BEGIN_MARKER);
  const endIdx = cssContent.indexOf(END_MARKER);
  if (startIdx === -1 || endIdx === -1 || endIdx < startIdx) {
    throw new Error(
      `Missing ${BEGIN_MARKER} ... ${END_MARKER} markers in src/index.css`,
    );
  }
  return (
    cssContent.slice(0, startIdx) +
    generatedBlock +
    cssContent.slice(endIdx + END_MARKER.length)
  );
}

function main() {
  const checkOnly = process.argv.includes('--check');
  const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
  const cssBlock = buildCssTokenBlock(manifest);
  const currentCss = fs.readFileSync(INDEX_CSS_PATH, 'utf8');
  const expectedCss = replaceGeneratedCssBlock(currentCss, cssBlock);
  const expectedHeader = buildNativeHeader(manifest);
  const currentHeader = fs.existsSync(NATIVE_HEADER_PATH)
    ? fs.readFileSync(NATIVE_HEADER_PATH, 'utf8')
    : '';

  if (checkOnly) {
    const stale = [];
    if (normalizeNewlines(currentCss) !== normalizeNewlines(expectedCss)) {
      stale.push('src/index.css');
    }
    if (normalizeNewlines(currentHeader) !== normalizeNewlines(expectedHeader)) {
      stale.push('studio-native/src/design-tokens.hpp');
    }
    if (stale.length > 0) {
      console.error(
        `Design tokens out of sync for: ${stale.join(', ')}. Run "node scripts/generate-tokens.mjs".`,
      );
      process.exit(1);
    }
    console.log('Design token outputs are up to date.');
    return;
  }

  fs.writeFileSync(INDEX_CSS_PATH, expectedCss, 'utf8');
  fs.writeFileSync(NATIVE_HEADER_PATH, expectedHeader, 'utf8');
  console.log('Generated src/index.css token block and studio-native/src/design-tokens.hpp');
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
