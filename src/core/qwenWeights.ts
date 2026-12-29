// See docs/QWEN.md for checkpoint revision, extraction and byte digests.
export async function readQwenWeights(): Promise<Uint8Array> {
  const url = new URL('./Qwen2.5-0.5B-excerpt.safetensors', import.meta.url);
  let bytes: Uint8Array;
  if (url.protocol === 'data:') {
    // Offline builds have a network-denying content security policy.
    bytes = Uint8Array.from(atob(url.href.split(',')[1]), (ch) => ch.charCodeAt(0));
  } else if (typeof window === 'undefined' && url.protocol === 'file:') {
    bytes = process.getBuiltinModule('node:fs').readFileSync(url);
  } else {
    const response = await fetch(url);
    if (!response.ok) throw new Error('Unable to load the Qwen excerpt.');
    bytes = new Uint8Array(await response.arrayBuffer());
  }
  if (bytes.length !== 25120) throw new Error('Incomplete Qwen excerpt.');
  return bytes;
}
