#!/usr/bin/env node
/**
 * Phase 5 (WP 5.5) bundle-size budget gate.
 * Scans emitted JavaScript and CSS in dist/assets, measures raw and gzip sizes, and fails
 * with exit code 1 if any budget is breached.
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { CSS_MAX_GZIP_BYTES, cssBudgetBreaches, measureCssAssets } from './css-bundle-budget.mjs';

const ASSETS_DIR = path.resolve(import.meta.dirname, '..', 'dist', 'assets');

const BUDGETS = {
  // Production entry chunk index-*.js must stay below 315 kB raw (no secondary engines / lenses;
  // raised from 300 kB after Waves 1-3 shared a11y primitives added ~15 kB raw to entry)
  entryMaxRawKb: 315,
  // Entry, vendors, Explore and the original 3D model lens.
  firstLoadMaxGzipKb: 700,
  // Any individual lazy workspace / modal / secondary-lens chunk
  lazyChunkMaxGzipKb: 150,
  // Preserve the existing workbench budgets (+5 KiB headroom for atomic batch journal,
  // undoable gradient edits, workspace header Undo/Redo, and paired demo flows).
  // Track the new Explore view separately.
  workbenchMaxGzipKb: 675,
  exploreMaxGzipKb: 8,
  exploreCssMaxBytes: 4 * 1024,
};

const REQUIRED_DEFERRED_CHUNK_PREFIXES = [
  'DistributionView-',
  'HeatmapCanvas-',
  'NumericGrid-',
  'moeEngine-',
  'moexCodec-',
  'hfLiveLoader-',
  'wmapCodec-',
  'structureVerifier-',
];

if (!fs.existsSync(ASSETS_DIR)) {
  console.error(`Bundle check failed: ${ASSETS_DIR} does not exist. Run "npm run build" first.`);
  process.exit(1);
}

const assetNames = fs.readdirSync(ASSETS_DIR);
const files = assetNames.filter((f) => f.endsWith('.js')).sort();

if (files.length === 0) {
  console.error(`Bundle check failed: no JS chunks found in ${ASSETS_DIR}.`);
  process.exit(1);
}

const chunks = files.map((file) => {
  const buf = fs.readFileSync(path.join(ASSETS_DIR, file));
  const gz = zlib.gzipSync(buf, { level: 9 });
  return {
    file,
    rawKb: buf.byteLength / 1024,
    gzipKb: gz.byteLength / 1024,
  };
});

chunks.sort((a, b) => b.gzipKb - a.gzipKb);

console.log('WeightLab JS Bundle Report (Phase 5 WP 5.5):');
console.log('─'.repeat(72));
for (const c of chunks) {
  console.log(
    `  ${c.file.padEnd(44)} ${c.rawKb.toFixed(1).padStart(8)} kB raw | ${c.gzipKb.toFixed(1).padStart(7)} kB gzip`,
  );
}
console.log('─'.repeat(72));

const totalRawKb = chunks.reduce((s, c) => s + c.rawKb, 0);
const totalGzipKb = chunks.reduce((s, c) => s + c.gzipKb, 0);

const isFirstLoadChunk = (name) =>
  /^index-/.test(name) ||
  /^Explore-/.test(name) ||
  /^vendor-react-/.test(name) ||
  /^vendor-three-/.test(name) ||
  /^vendor-icons-/.test(name) ||
  /^Scene3DModel-/.test(name);

const firstLoadGzipKb = chunks.filter((c) => isFirstLoadChunk(c.file)).reduce((s, c) => s + c.gzipKb, 0);
const lazyChunks = chunks.filter((c) => !isFirstLoadChunk(c.file));

console.log(`  Total JS (${chunks.length} chunks): ${totalRawKb.toFixed(1)} kB raw | ${totalGzipKb.toFixed(1)} kB gzip`);
console.log(`  First-load budget:     ${firstLoadGzipKb.toFixed(1)} kB / ${BUDGETS.firstLoadMaxGzipKb} kB gzip`);
console.log(`  Lazy chunks:           ${lazyChunks.length} chunk(s), max ${Math.max(0, ...lazyChunks.map((c) => c.gzipKb)).toFixed(1)} kB / ${BUDGETS.lazyChunkMaxGzipKb} kB gzip`);

const cssReport = measureCssAssets(assetNames, (file) => fs.readFileSync(path.join(ASSETS_DIR, file)));
console.log('\nWeightLab emitted CSS (all initial and deferred stylesheets):');
for (const sheet of cssReport.files) {
  console.log(`  ${sheet.name}: ${(sheet.rawBytes / 1024).toFixed(2)} KiB raw | ${(sheet.gzipBytes / 1024).toFixed(2)} KiB gzip`);
}
console.log(`  Total CSS (${cssReport.files.length} sheets): ${cssReport.gzipBytes} / ${CSS_MAX_GZIP_BYTES + BUDGETS.exploreCssMaxBytes} bytes gzip`);

const entryChunk = chunks.find((c) => /^index-/.test(c.file));
const workbenchCss = measureCssAssets(
  assetNames.filter(name => !name.startsWith('Explore-')),
  file => fs.readFileSync(path.join(ASSETS_DIR, file)),
);
const breaches = cssBudgetBreaches(workbenchCss);
const exploreCss = cssReport.gzipBytes - workbenchCss.gzipBytes;
if (exploreCss > BUDGETS.exploreCssMaxBytes) {
  breaches.push(`Explore CSS gzip ${exploreCss} bytes exceeds budget ${BUDGETS.exploreCssMaxBytes} bytes`);
}
if (chunks.length < 4) {
  breaches.push(`Expected code-split output (>= 4 JS chunks), found only ${chunks.length}`);
}
if (!entryChunk) {
  breaches.push('Expected production entry chunk index-*.js in dist/assets');
} else if (entryChunk.rawKb > BUDGETS.entryMaxRawKb) {
  breaches.push(
    `Entry chunk ${entryChunk.file} (${entryChunk.rawKb.toFixed(1)} kB raw) exceeds budget ${BUDGETS.entryMaxRawKb} kB raw`,
  );
}
for (const prefix of REQUIRED_DEFERRED_CHUNK_PREFIXES) {
  if (!lazyChunks.some((c) => c.file.startsWith(prefix))) {
    breaches.push(
      `Expected deferred non-entry chunk "${prefix}*.js" (did an eager import pull it back into index-*.js?)`,
    );
  }
}
if (firstLoadGzipKb > BUDGETS.firstLoadMaxGzipKb) {
  breaches.push(
    `First-load gzip ${firstLoadGzipKb.toFixed(1)} kB exceeds budget ${BUDGETS.firstLoadMaxGzipKb} kB`,
  );
}
const exploreKb = chunks.filter(c => c.file.startsWith('Explore-')).reduce((sum,c) => sum + c.gzipKb, 0);
if (exploreKb > BUDGETS.exploreMaxGzipKb) {
  breaches.push(`Explore JS gzip ${exploreKb.toFixed(1)} KiB exceeds budget ${BUDGETS.exploreMaxGzipKb} KiB`);
}
const workbenchKb = totalGzipKb - exploreKb;
if (workbenchKb > BUDGETS.workbenchMaxGzipKb) {
  breaches.push(`Workbench JS gzip ${workbenchKb.toFixed(1)} KiB exceeds budget ${BUDGETS.workbenchMaxGzipKb} KiB`);
}
for (const c of lazyChunks) {
  if (c.gzipKb > BUDGETS.lazyChunkMaxGzipKb) {
    breaches.push(
      `Lazy chunk ${c.file} (${c.gzipKb.toFixed(1)} kB gzip) exceeds budget ${BUDGETS.lazyChunkMaxGzipKb} kB`,
    );
  }
}

if (breaches.length > 0) {
  console.error('\nBundle budget BREACHED:');
  for (const b of breaches) console.error(`  - ${b}`);
  process.exit(1);
}

console.log('\nBundle budgets PASSED.');
