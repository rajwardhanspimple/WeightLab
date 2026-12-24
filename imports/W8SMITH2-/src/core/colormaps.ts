export type ColormapName = 'coolwarm' | 'viridis' | 'cyan_amber';

export interface RGB {
  r: number; // 0..255
  g: number;
  b: number;
}

const COOLWARM_STOPS: [number, number, number][] = [
  [59, 76, 192],
  [98, 130, 234],
  [141, 176, 254],
  [184, 208, 249],
  [221, 221, 221],
  [245, 196, 173],
  [244, 154, 123],
  [222, 96, 77],
  [180, 4, 38],
];

const VIRIDIS_STOPS: [number, number, number][] = [
  [68, 1, 84],
  [72, 40, 120],
  [62, 73, 137],
  [49, 104, 142],
  [38, 130, 142],
  [31, 158, 137],
  [53, 183, 121],
  [109, 205, 89],
  [180, 222, 44],
  [253, 231, 37],
];

const CYAN_AMBER_STOPS: [number, number, number][] = [
  [34, 211, 238],
  [6, 182, 212],
  [8, 145, 178],
  [22, 78, 99],
  [36, 48, 68],
  [120, 53, 15],
  [180, 83, 9],
  [245, 158, 11],
  [252, 211, 77],
];

function lerpStops(stops: [number, number, number][], t: number): RGB {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0.5));
  const pos = clamped * (stops.length - 1);
  const idx = Math.floor(pos);
  const frac = pos - idx;
  const a = stops[Math.min(stops.length - 1, idx)];
  const b = stops[Math.min(stops.length - 1, idx + 1)];
  return {
    r: Math.round(a[0] + (b[0] - a[0]) * frac),
    g: Math.round(a[1] + (b[1] - a[1]) * frac),
    b: Math.round(a[2] + (b[2] - a[2]) * frac),
  };
}

export function sampleColormap(t: number, cmap: ColormapName): RGB {
  if (cmap === 'viridis') return lerpStops(VIRIDIS_STOPS, t);
  if (cmap === 'cyan_amber') return lerpStops(CYAN_AMBER_STOPS, t);
  return lerpStops(COOLWARM_STOPS, t);
}

export function valueToNormalized(v: number, minVal: number, maxVal: number, diverging = true): number {
  if (!Number.isFinite(v)) return 0.5;
  if (diverging) {
    const absMax = Math.max(Math.abs(minVal), Math.abs(maxVal), 1e-6);
    return 0.5 + (v / (2 * absMax));
  }
  const span = Math.max(maxVal - minVal, 1e-6);
  return (v - minVal) / span;
}

export function formatNumber(v: number, digits = 5): string {
  if (Number.isNaN(v)) return 'NaN';
  if (v === Infinity) return '+Inf';
  if (v === -Infinity) return '-Inf';
  if (v === 0) return (0).toFixed(digits);
  const abs = Math.abs(v);
  if (abs >= 10000 || (abs > 0 && abs < 1e-4)) {
    return v.toExponential(3);
  }
  return v.toFixed(digits);
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function formatParams(n: number): string {
  if (n < 1000) return String(n);
  if (n < 1_000_000) return `${(n / 1000).toFixed(1)}K`;
  if (n < 1_000_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  return `${(n / 1_000_000_000).toFixed(2)}B`;
}
