export class ByteBudgetedFloatLru {
  private readonly cache = new Map<string, Float32Array>();
  private _totalBytes = 0;
  readonly maxBytes: number;

  constructor(maxBytes: number) {
    this.maxBytes = Math.max(0, maxBytes);
  }

  get size(): number {
    return this.cache.size;
  }

  get totalBytes(): number {
    return this._totalBytes;
  }

  has(key: string): boolean {
    return this.cache.has(key);
  }

  get(key: string): Float32Array | undefined {
    const v = this.cache.get(key);
    if (!v) return undefined;
    this.cache.delete(key);
    this.cache.set(key, v);
    return v;
  }

  set(key: string, value: Float32Array, protectedKey?: string): boolean {
    const prev = this.cache.get(key);
    if (prev) {
      this._totalBytes = Math.max(0, this._totalBytes - prev.byteLength);
      this.cache.delete(key);
    }
    if (value.byteLength > this.maxBytes) return false;
    this.cache.set(key, value);
    this._totalBytes += value.byteLength;

    let scanned = 0;
    while (this._totalBytes > this.maxBytes && this.cache.size > 0) {
      const oldest = this.cache.keys().next().value as string | undefined;
      if (oldest === undefined) break;
      if (oldest === protectedKey && this.cache.size > 1 && scanned < this.cache.size) {
        const val = this.cache.get(oldest)!;
        this.cache.delete(oldest);
        this.cache.set(oldest, val);
        scanned++;
        continue;
      }
      const evicted = this.cache.get(oldest);
      if (evicted) this._totalBytes = Math.max(0, this._totalBytes - evicted.byteLength);
      this.cache.delete(oldest);
      scanned = 0;
    }
    return this.cache.has(key);
  }

  delete(key: string): boolean {
    const prev = this.cache.get(key);
    if (!prev) return false;
    this._totalBytes = Math.max(0, this._totalBytes - prev.byteLength);
    return this.cache.delete(key);
  }

  clear(): void {
    this.cache.clear();
    this._totalBytes = 0;
  }
}
