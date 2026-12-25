export function makeExpertSliceKey(tensorName: string, expertIndex: number): string {
  return `${tensorName}::expert::${expertIndex}`;
}

export function parseExpertSliceKey(key: string): { tensorName: string; expertIndex: number } | null {
  const idx = key.lastIndexOf('::expert::');
  if (idx < 0) return null;
  const tensorName = key.slice(0, idx);
  const expertIndex = Number.parseInt(key.slice(idx + 10), 10);
  if (!Number.isFinite(expertIndex) || expertIndex < 0) return null;
  return { tensorName, expertIndex };
}

export function makeExpertIdKey(layerIndex: number, expertIndex: number): string {
  return `L${layerIndex}:E${expertIndex}`;
}
