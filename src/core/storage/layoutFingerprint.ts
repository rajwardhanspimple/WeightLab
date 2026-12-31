import { getDtypeSpecForName } from '../formats/quantCodecs';
import { sha256BytesHex } from '../sha256';
import { getGGMLTypeSpec } from '../types';

/**
 * Layout fingerprint for a single `.moex` tensor blob.
 *
 * Two tiers share every field except the content hash:
 * - {@link LogicalTensorFingerprint}: layout-only. Its digest
 *   ({@link layoutDigest}) is recomputable from the stored manifest fields
 *   alone, without touching the payload bytes.
 * - {@link PhysicalTensorFingerprint}: logical fields plus `contentSha256`
 *   over the raw bytes. Its digest ({@link fingerprintDigest}) changes when
 *   any byte changes, even when the layout is identical.
 */

export type TensorStorageOrder = 'row-major' | 'gguf-ne' | 'column-major';

export type TensorTransposeState = 'none' | 'transposed-router' | 'gguf-ne-reversed';

/**
 * Scale / super-block layout descriptor for the dtype, or `null` when the
 * dtype stores no per-block scales (plain float/int dtypes).
 * Examples: `'ue4m3-per-16'` (NVFP4), `'e8m0-per-32'` (MXFP4).
 */
export type ScaleLayout = string | null;

export interface TensorBlockShape {
  blockElements: number;
  bytesPerBlock: number;
}

export interface LogicalTensorFingerprint {
  tensorName: string;
  archRole: string;
  logicalShape: number[];
  storageOrder: TensorStorageOrder;
  dtype: string;
  quantizationScheme: string;
  blockShape: TensorBlockShape;
  scaleLayout: ScaleLayout;
  transposeState: TensorTransposeState;
  byteLength: number;
}

export interface PhysicalTensorFingerprint extends LogicalTensorFingerprint {
  contentSha256: string;
}

/** Combined fingerprint shape (the physical tier). */
export type TensorFingerprint = PhysicalTensorFingerprint;

/**
 * Minimal input for fingerprint computation. A `TensorRecord` satisfies this
 * structurally (`name`, `dtype`, `logicalShape`, `role`, `ggmlTypeId`,
 * `physicalShape`, `byteLength` are all read when present).
 */
export interface LayoutFingerprintInput {
  name: string;
  dtype: string;
  logicalShape: number[];
  role?: string;
  archRole?: string;
  ggmlTypeId?: number;
  physicalShape?: number[];
  byteLength?: number;
  storageOrder?: TensorStorageOrder;
  transposeState?: TensorTransposeState;
  quantizationScheme?: string;
  scaleLayout?: ScaleLayout;
  /** Aliases accepted for callers that already use fingerprint field names. */
  tensorName?: string;
  shape?: number[];
}

export interface PhysicalFingerprintVerification {
  ok: boolean;
  expected: string;
  actual: string;
}

const TEXT_ENCODER = new TextEncoder();

/**
 * Describes how per-block scales are laid out for `dtype`, reusing the
 * exported {@link getDtypeSpecForName} spec table instead of duplicating it.
 * Returns `null` for unquantized float/int dtypes with no block scales.
 */
export function describeScaleLayout(dtype: string): ScaleLayout {
  const spec = getDtypeSpecForName(dtype);
  const name = spec.name.toUpperCase();
  if (name === 'NVFP4') return 'ue4m3-per-16';
  if (name === 'MXFP4') return 'e8m0-per-32';
  if (spec.blockElements <= 1) return null;
  switch (name) {
    case 'Q4_1':
    case 'Q5_1':
    case 'Q8_1':
      return 'f16-scale-min-per-32';
    case 'Q4_0':
    case 'Q5_0':
    case 'Q8_0':
      return 'f16-scale-per-32';
    case 'Q2_K':
    case 'Q3_K':
    case 'Q4_K':
    case 'Q5_K':
      return 'f16-scale-min-per-256';
    case 'Q6_K':
    case 'Q8_K':
      return 'f16-scale-per-256';
    default:
      break;
  }
  if (spec.category === 'k_quant') return `k-quant-superblock-per-${spec.blockElements}`;
  if (spec.category === 'i_quant') {
    return spec.blockElements >= 256
      ? 'i-quant-superblock-per-256'
      : `i-quant-per-${spec.blockElements}`;
  }
  if (spec.category === 'legacy_quant') return `f16-scale-per-${spec.blockElements}`;
  if (spec.category === 'fp4_ternary') return `superblock-scale-per-${spec.blockElements}`;
  return `block-scale-per-${spec.blockElements}`;
}

function describeQuantizationScheme(spec: ReturnType<typeof getDtypeSpecForName>): string {
  if (spec.blockElements <= 1) return 'none';
  const name = spec.name.toUpperCase();
  if (name === 'NVFP4') return 'nvfp4';
  if (name === 'MXFP4') return 'mxfp4';
  switch (spec.category) {
    case 'k_quant':
      return 'k-quant';
    case 'legacy_quant':
      return 'legacy-quant';
    case 'i_quant':
      return 'i-quant';
    case 'fp4_ternary':
      return 'fp4-ternary';
    default:
      return spec.category;
  }
}

function isReversedShape(physicalShape: number[], logicalShape: number[]): boolean {
  if (physicalShape.length !== logicalShape.length || physicalShape.length < 2) return false;
  const reversed = physicalShape.every((d, i) => d === logicalShape[logicalShape.length - 1 - i]);
  const identical = physicalShape.every((d, i) => d === logicalShape[i]);
  return reversed && !identical;
}

function deriveByteLength(
  logicalShape: number[],
  blockElements: number,
  bytesPerBlock: number,
): number {
  const elements = logicalShape.length === 0 ? 1 : logicalShape.reduce((acc, d) => acc * d, 1);
  const effectiveBlock = Math.max(1, blockElements);
  const effectiveBytes = Math.max(1, bytesPerBlock);
  return Math.max(1, Math.ceil(elements / effectiveBlock) * effectiveBytes);
}

/**
 * Computes the payload-free (logical) fingerprint for a tensor.
 * `byteLength` is taken from the input when present, otherwise derived from
 * `logicalShape` and the dtype spec — either way it is part of the layout
 * digest, so a validator can recompute the digest without the raw bytes.
 */
export function computeLogicalFingerprint(input: LayoutFingerprintInput): LogicalTensorFingerprint {
  const tensorName = input.name || input.tensorName || 'unknown';
  const archRole = input.archRole ?? input.role ?? 'unknown';
  const rawShape = input.logicalShape ?? input.shape ?? [];
  const logicalShape = rawShape.length === 0 ? [1] : [...rawShape];

  const dtypeInput =
    input.dtype && input.dtype.length > 0
      ? input.dtype
      : input.ggmlTypeId !== undefined
        ? getGGMLTypeSpec(input.ggmlTypeId).name
        : 'F32';
  const spec = getDtypeSpecForName(dtypeInput);
  const dtype = spec.name.toUpperCase();
  const blockShape: TensorBlockShape = {
    blockElements: Math.max(1, spec.blockElements),
    bytesPerBlock: Math.max(1, spec.bytesPerBlock),
  };

  const storageOrder: TensorStorageOrder =
    input.storageOrder ??
    (input.physicalShape && isReversedShape(input.physicalShape, logicalShape)
      ? 'gguf-ne'
      : 'row-major');

  const transposeState: TensorTransposeState =
    input.transposeState ??
    (archRole.includes('router')
      ? 'transposed-router'
      : storageOrder === 'gguf-ne'
        ? 'gguf-ne-reversed'
        : 'none');

  const scaleLayout: ScaleLayout =
    input.scaleLayout !== undefined ? input.scaleLayout : describeScaleLayout(dtype);

  return {
    tensorName,
    archRole,
    logicalShape,
    storageOrder,
    dtype,
    quantizationScheme: input.quantizationScheme ?? describeQuantizationScheme(spec),
    blockShape,
    scaleLayout,
    transposeState,
    byteLength:
      input.byteLength !== undefined
        ? input.byteLength
        : deriveByteLength(logicalShape, blockShape.blockElements, blockShape.bytesPerBlock),
  };
}

/**
 * Computes the physical fingerprint: the logical layout (with `byteLength`
 * pinned to the actual raw length) plus the SHA-256 of the raw bytes.
 */
export function computePhysicalFingerprint(
  input: LayoutFingerprintInput,
  rawBytes: Uint8Array,
): PhysicalTensorFingerprint {
  const logical = computeLogicalFingerprint({ ...input, byteLength: rawBytes.byteLength });
  return { ...logical, contentSha256: sha256BytesHex(rawBytes) };
}

/** Canonical JSON: object keys sorted recursively, array order preserved. */
export function canonicalStringify(value: unknown): string {
  if (value === null || value === undefined) return 'null';
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalStringify(item)).join(',')}]`;
  }
  if (typeof value === 'object') {
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj)
      .filter((k) => obj[k] !== undefined)
      .sort();
    return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalStringify(obj[k])}`).join(',')}}`;
  }
  return JSON.stringify(value) ?? 'null';
}

/**
 * Hex SHA-256 digest over the canonical JSON of the fingerprint exactly as
 * given — for a physical fingerprint this covers the layout fields plus
 * `contentSha256`, so any single-byte change flips the digest.
 */
export function fingerprintDigest(fp: LogicalTensorFingerprint | PhysicalTensorFingerprint): string {
  return sha256BytesHex(TEXT_ENCODER.encode(canonicalStringify(fp)));
}

/**
 * Layout-only digest: SHA-256 over the logical fields plus `byteLength`,
 * excluding `contentSha256` when present. Recomputable from a stored
 * `layoutFingerprint` object in a `.moex` manifest without the payload.
 */
export function layoutDigest(fp: LogicalTensorFingerprint | PhysicalTensorFingerprint): string {
  const logical: Record<string, unknown> = { ...(fp as unknown as Record<string, unknown>) };
  delete logical.contentSha256;
  return sha256BytesHex(TEXT_ENCODER.encode(canonicalStringify(logical)));
}

/** Alias for {@link layoutDigest}. */
export function computeLayoutDigest(
  fp: LogicalTensorFingerprint | PhysicalTensorFingerprint,
): string {
  return layoutDigest(fp);
}

/**
 * Verifies raw bytes against a physical fingerprint's content hash.
 * `expected` is the stored `contentSha256`; `actual` is the SHA-256 of the
 * supplied bytes. Also requires the byte length to match the fingerprint.
 */
export function verifyPhysicalFingerprint(
  fp: PhysicalTensorFingerprint,
  rawBytes: Uint8Array,
): PhysicalFingerprintVerification {
  const actual = sha256BytesHex(rawBytes);
  const expected = fp.contentSha256;
  const ok = actual === expected && rawBytes.byteLength === fp.byteLength;
  return { ok, expected, actual };
}
