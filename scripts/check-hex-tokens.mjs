#!/usr/bin/env node
/**
 * Static design-token lint gate.
 * 1. Fails if any Tailwind arbitrary hex utility class (e.g. bg-[#0E131D], text-[#94A3B8],
 *    border-[#1E293B], ring-offset-[#0B0F17]) appears in src/ or index.html.
 * 2. Verifies generated browser CSS and C++ token outputs match design-tokens/tokens.json.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  buildCssTokenBlock,
  buildNativeHeader,
  normalizeNewlines,
  replaceGeneratedCssBlock,
} from './generate-tokens.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const TAILWIND_ARBITRARY_HEX_RE =
  /(?:^|[\s"'`({])(?:[a-z0-9-]+:)*(?:bg|text|border(?:-[trblxy])?|ring(?:-offset)?|from|to|via|divide(?:-[xy])?|outline|fill|stroke|accent|caret|decoration|placeholder|shadow)-\[#[0-9A-Fa-f]{3,8}\](?:\/[0-9]{1,3})?/g;

function walk(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walk(full));
    } else if (/\.(tsx|ts|css|html)$/.test(entry.name)) {
      out.push(full);
    }
  }
  return out;
}

export function findTailwindHexViolations(root = ROOT) {
  const files = [...walk(path.join(root, 'src')), path.join(root, 'index.html')];
  const violations = [];

  for (const file of files) {
    const rel = path.relative(root, file);
    const lines = fs.readFileSync(file, 'utf8').split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const matches = lines[i].match(TAILWIND_ARBITRARY_HEX_RE);
      if (matches) {
        for (const raw of matches) {
          violations.push({
            file: rel,
            line: i + 1,
            token: raw.trim().replace(/^["'`({]/, ''),
          });
        }
      }
    }
  }
  return violations;
}

export function checkGeneratedParity(root = ROOT) {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(root, 'design-tokens', 'tokens.json'), 'utf8'),
  );
  const indexCss = normalizeNewlines(
    fs.readFileSync(path.join(root, 'src', 'index.css'), 'utf8'),
  );
  const expectedCss = replaceGeneratedCssBlock(indexCss, buildCssTokenBlock(manifest));
  const nativeHeaderPath = path.join(root, 'studio-native', 'src', 'design-tokens.hpp');
  const currentHeader = fs.existsSync(nativeHeaderPath)
    ? normalizeNewlines(fs.readFileSync(nativeHeaderPath, 'utf8'))
    : '';
  const expectedHeader = buildNativeHeader(manifest);

  const stale = [];
  if (indexCss !== expectedCss) stale.push('src/index.css');
  if (currentHeader !== expectedHeader) stale.push('studio-native/src/design-tokens.hpp');
  return stale;
}

function main() {
  const violations = findTailwindHexViolations(ROOT);
  const stale = checkGeneratedParity(ROOT);

  if (violations.length > 0) {
    console.error(
      `Found ${violations.length} hardcoded Tailwind arbitrary hex class(es) in src/ or index.html:`,
    );
    for (const v of violations.slice(0, 40)) {
      console.error(`  ${v.file}:${v.line}  ${v.token}`);
    }
    if (violations.length > 40) {
      console.error(`  ... and ${violations.length - 40} more`);
    }
    console.error('Use semantic @theme token utilities from design-tokens/tokens.json instead.');
    process.exit(1);
  }

  if (stale.length > 0) {
    console.error(
      `Generated design token outputs out of sync: ${stale.join(', ')}. Run "npm run tokens:generate".`,
    );
    process.exit(1);
  }

  console.log('Design token lint PASSED (0 Tailwind arbitrary hex classes, generated outputs in sync).');
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
