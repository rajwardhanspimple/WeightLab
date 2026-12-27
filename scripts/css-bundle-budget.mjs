import { gzipSync } from 'node:zlib';

// Compressed CSS is a separate asset budget, not part of the existing JS gates.
export const CSS_MAX_GZIP_BYTES = 20 * 1024;

/**
 * Sum separately compressed emitted stylesheets, including deferred CSS.
 * @param {string[]} names
 * @param {(name: string) => Buffer} readAsset
 */
export function measureCssAssets(names, readAsset) {
  const files = names.filter((name) => name.endsWith('.css')).sort().map((name) => {
    const bytes = readAsset(name);
    return { name, rawBytes: bytes.byteLength, gzipBytes: gzipSync(bytes, { level: 9 }).byteLength };
  });
  return {
    files,
    rawBytes: files.reduce((sum, file) => sum + file.rawBytes, 0),
    gzipBytes: files.reduce((sum, file) => sum + file.gzipBytes, 0),
  };
}

/** @param {ReturnType<typeof measureCssAssets>} report */
export function cssBudgetBreaches(report) {
  if (report.files.length === 0 || report.rawBytes === 0) {
    return ['Expected nonempty generated CSS in dist/assets'];
  }
  if (report.gzipBytes > CSS_MAX_GZIP_BYTES) {
    return [`Total CSS gzip ${report.gzipBytes} bytes exceeds budget ${CSS_MAX_GZIP_BYTES} bytes (20 KiB)`];
  }
  return [];
}
