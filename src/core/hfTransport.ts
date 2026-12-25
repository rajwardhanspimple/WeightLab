/** Bounded HTTP transport for the optional local-only Hugging Face browser inspector. */
export const HF_ORIGIN = "https://huggingface.co";
export type HfFetch = (input: string, init?: RequestInit) => Promise<Response>;
const MAX_REDIRECTS = 5;

function allowedDestination(next: URL): boolean {
  return next.protocol === "https:" && !next.username && !next.password && !next.port &&
    (next.hostname === "huggingface.co" || next.hostname.endsWith(".huggingface.co") ||
      next.hostname.endsWith(".hf.co"));
}

export async function fetchHfRedirects(
  initial: string, headers: Record<string, string>, signal: AbortSignal, fetcher: HfFetch = fetch,
): Promise<Response> {
  let url = new URL(initial);
  if (url.origin !== HF_ORIGIN) throw new Error("Hugging Face request must start at the official origin");
  for (let i = 0; i <= MAX_REDIRECTS; i++) {
    if (!allowedDestination(url)) throw new Error("Refused unsafe Hugging Face redirect");
    const requestHeaders = new Headers(headers);
    // Signed CDN URLs authorize themselves. Never forward the Hub token outside the exact Hub origin.
    if (url.origin !== HF_ORIGIN) requestHeaders.delete("Authorization");
    requestHeaders.set("Accept-Encoding", "identity");
    const res = await fetcher(url.href, { headers: requestHeaders, signal, redirect: "manual" });
    if (![301, 302, 303, 307, 308].includes(res.status)) return res;
    const location = res.headers.get("location");
    await res.body?.cancel();
    if (!location || i === MAX_REDIRECTS) throw new Error("Invalid or excessive Hugging Face redirect");
    url = new URL(location, url);
  }
  throw new Error("Excessive Hugging Face redirect");
}

export async function readBoundedBody(
  res: Response, max: number, onProgress?: (received: number, total: number) => void,
): Promise<Uint8Array> {
  const raw = res.headers.get("content-length");
  const advertised = raw === null ? null : Number(raw);
  if (advertised !== null && (!Number.isSafeInteger(advertised) || advertised < 0 || advertised > max)) {
    await res.body?.cancel();
    throw new Error("Upstream body exceeds safety limit or has invalid length");
  }
  if (!res.body) throw new Error("Missing upstream response body");
  const reader = res.body.getReader();
  let size = 0, stamp = 0;
  const chunks: Uint8Array[] = [];
  try {
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      if (!value) continue;
      size += value.byteLength;
      if (!Number.isSafeInteger(size) || size > max) {
        await reader.cancel();
        throw new Error("Upstream body exceeds safety limit");
      }
      chunks.push(value);
      if (Date.now() - stamp >= 120) { stamp = Date.now(); onProgress?.(size, advertised ?? 0); }
    }
  } finally { reader.releaseLock(); }
  if (advertised !== null && size !== advertised) throw new Error("Upstream content length mismatch");
  const out = new Uint8Array(size);
  let cursor = 0;
  for (const chunk of chunks) { out.set(chunk,cursor); cursor += chunk.length; }
  onProgress?.(size, advertised ?? size);
  return out;
}

export async function readExactRange(res: Response, start: number, endExclusive: number, expectedTotal?: number) {
  const match = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(res.headers.get("content-range") ?? "");
  const total = match ? Number(match[3]) : NaN;
  const encoding = res.headers.get("content-encoding")?.toLowerCase();
  if (res.status !== 206 || !match || Number(match[1]) !== start || Number(match[2]) !== endExclusive - 1 ||
      !Number.isSafeInteger(total) || total < endExclusive ||
      (expectedTotal !== undefined && total !== expectedTotal) || (encoding && encoding !== "identity")) {
    await res.body?.cancel();
    throw new Error("Upstream did not return the exact requested HTTP 206 Content-Range");
  }
  const bytes = await readBoundedBody(res, endExclusive - start);
  if (bytes.length !== endExclusive - start) throw new Error("Truncated exact HTTP 206 slice");
  return { bytes, total };
}

export async function readBoundedRangePrefix(res: Response, probeEndInclusive: number) {
  const match = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(res.headers.get("content-range") ?? "");
  const start = match ? Number(match[1]) : NaN;
  const end = match ? Number(match[2]) : NaN;
  const total = match ? Number(match[3]) : NaN;
  const encoding = res.headers.get("content-encoding")?.toLowerCase();
  const expectedEnd = Number.isSafeInteger(total) && total >= 8 ? Math.min(probeEndInclusive, total - 1) : -1;
  if (
    !Number.isSafeInteger(probeEndInclusive) ||
    probeEndInclusive < 0 ||
    res.status !== 206 ||
    !match ||
    start !== 0 ||
    !Number.isSafeInteger(total) ||
    total < 8 ||
    end !== expectedEnd ||
    (encoding && encoding !== "identity")
  ) {
    await res.body?.cancel();
    throw new Error("Upstream did not return a valid bounded HTTP 206 prefix Content-Range");
  }
  const expectedLength = expectedEnd + 1;
  const bytes = await readBoundedBody(res, expectedLength);
  if (bytes.length !== expectedLength) throw new Error("Truncated bounded HTTP 206 prefix");
  return { bytes, total };
}
