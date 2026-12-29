// Minimal UTF-8 interface for the shared codecs in the embedded runtime.
globalThis.TextEncoder = class {
  encode(s = '') { return new Uint8Array(encodeUtf8(String(s))); }
};
globalThis.TextDecoder = class {
  constructor(label, options) { this.options = options || {}; }
  decode(bytes = new Uint8Array()) {
    const buffer = bytes instanceof ArrayBuffer ? bytes :
      bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    const text = decodeUtf8(buffer, !!this.options.fatal);
    return this.options.ignoreBOM ? text : text.replace(/^\uFEFF/, '');
  }
};
