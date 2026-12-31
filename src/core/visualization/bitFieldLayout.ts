import type { GlossaryTermId } from '../interface/glossary';
import type { VisualEncodingKey } from './visualEncoding';

export type BitFieldRole = 'sign' | 'exponent' | 'mantissa' | 'scale' | 'nibble';

export interface BitFieldInfo {
  role: BitFieldRole;
  label: string;
  shortLabel: string;
  byteTag: string;
  tokenKey: VisualEncodingKey;
  tip: string;
}

export interface BitLegendConfig {
  title: string;
  items: { tokenKey: VisualEncodingKey; label: string }[];
  glossaryTerms: GlossaryTermId[];
  defaultTip: string;
}

const ROLE_META: Record<BitFieldRole, { label: string; shortLabel: string; tokenKey: VisualEncodingKey }> = {
  sign: { label: 'Sign', shortLabel: 'S', tokenKey: 'bit_sign' },
  exponent: { label: 'Exponent', shortLabel: 'E', tokenKey: 'bit_exponent' },
  mantissa: { label: 'Mantissa', shortLabel: 'F', tokenKey: 'bit_mantissa' },
  scale: { label: 'Scale', shortLabel: 'SC', tokenKey: 'bit_scale' },
  nibble: { label: 'Nibble', shortLabel: 'Q4', tokenKey: 'bit_nibble' },
};

const FLOAT_TIPS: Record<'sign' | 'exponent' | 'mantissa', string> = {
  sign: 'Sign bit: flips positive and negative without changing magnitude. The other bits stay the same.',
  exponent: 'Exponent bit: shifts the scale by powers of two. All ones represent Infinity or NaN, depending on the fraction.',
  mantissa: 'Fraction (mantissa) bit: tunes fine steps within one exponent. Lower bits make smaller adjustments.',
};

function makeInfo(role: BitFieldRole, byteTag: string, tip: string): BitFieldInfo {
  const meta = ROLE_META[role];
  return { role, label: meta.label, shortLabel: meta.shortLabel, byteTag, tokenKey: meta.tokenKey, tip };
}

/**
 * Maps a raw byte offset and MSB-first bit position (0 = bit 7, 7 = bit 0)
 * to its semantic bit-field role for supported float and quantized dtypes.
 */
export function getBitFieldInfo(
  dtype: string,
  byteIndex: number,
  msbBitIndex: number,
): BitFieldInfo | null {
  if (!Number.isInteger(byteIndex) || byteIndex < 0 || msbBitIndex < 0 || msbBitIndex > 7) {
    return null;
  }
  const upper = dtype.toUpperCase();

  if (upper === 'F32') {
    const off = byteIndex % 4;
    if (off === 3) {
      const role = msbBitIndex === 0 ? 'sign' : 'exponent';
      return makeInfo(role, 'hi · S+E', FLOAT_TIPS[role]);
    }
    if (off === 2) {
      const role = msbBitIndex === 0 ? 'exponent' : 'mantissa';
      return makeInfo(role, 'b2 · E+F', FLOAT_TIPS[role]);
    }
    return makeInfo('mantissa', off === 1 ? 'b1 · F' : 'lo · F', FLOAT_TIPS.mantissa);
  }

  if (upper === 'F16') {
    const off = byteIndex % 2;
    if (off === 1) {
      const role = msbBitIndex === 0 ? 'sign' : msbBitIndex <= 5 ? 'exponent' : 'mantissa';
      return makeInfo(role, 'hi · S+E+F', FLOAT_TIPS[role]);
    }
    return makeInfo('mantissa', 'lo · F', FLOAT_TIPS.mantissa);
  }

  if (upper === 'BF16') {
    const off = byteIndex % 2;
    if (off === 1) {
      const role = msbBitIndex === 0 ? 'sign' : 'exponent';
      return makeInfo(role, 'hi · S+E', FLOAT_TIPS[role]);
    }
    const role = msbBitIndex === 0 ? 'exponent' : 'mantissa';
    return makeInfo(role, 'lo · E+F', FLOAT_TIPS[role]);
  }

  if (upper === 'NVFP4') {
    const off = byteIndex % 36;
    if (off < 4) {
      return makeInfo(
        'scale',
        `UE4M3 scale d[${off}]`,
        'UE4M3 micro-scale byte: scales a shared group of 16 E2M1 weights at once.',
      );
    }
    return makeInfo(
      'nibble',
      `E2M1 nibbles qs[${off - 4}]`,
      'E2M1 4-bit nibble: bits 7–4 and 3–0 each encode one weight multiplied by the UE4M3 micro-scale.',
    );
  }

  if (upper === 'MXFP4') {
    const off = byteIndex % 17;
    if (off === 0) {
      return makeInfo(
        'scale',
        'E8M0 scale',
        'E8M0 shared exponent byte: sets the power-of-two scale for all 32 weights in this block.',
      );
    }
    return makeInfo(
      'nibble',
      `E2M1 nibbles qs[${off - 1}]`,
      'E2M1 4-bit nibble: bits 7–4 and 3–0 each encode one weight multiplied by the shared E8M0 scale.',
    );
  }

  if (upper === 'Q4_0') {
    const off = byteIndex % 18;
    if (off < 2) {
      return makeInfo(
        'scale',
        `FP16 scale d[${off}]`,
        'FP16 block scale byte: multiplies all 32 quantized 4-bit weights in this Q4_0 block.',
      );
    }
    return makeInfo(
      'nibble',
      `Q4 nibbles qs[${off - 2}]`,
      'Q4_0 4-bit nibble: bits 7–4 and 3–0 each store an unsigned 4-bit weight code centered around 8.',
    );
  }

  if (upper === 'Q4_K') {
    const off = byteIndex % 144;
    if (off < 4) {
      return makeInfo(
        'scale',
        off < 2 ? `FP16 d[${off}]` : `FP16 dmin[${off - 2}]`,
        'Superblock FP16 scale/min header: scales every sub-block across all 256 weights in this Q4_K superblock.',
      );
    }
    if (off < 16) {
      return makeInfo(
        'scale',
        `scales[${off - 4}]`,
        'Packed 6-bit sub-block scale/min byte: adjusts groups of 32 weights inside this Q4_K superblock.',
      );
    }
    return makeInfo(
      'nibble',
      `Q4_K nibbles qs[${off - 16}]`,
      'Q4_K 4-bit nibble: bits 7–4 and 3–0 each store a quantized weight scaled by its sub-block header.',
    );
  }

  if (upper === 'Q6_K') {
    const off = byteIndex % 210;
    if (off >= 208) {
      return makeInfo(
        'scale',
        `FP16 d[${off - 208}]`,
        'Superblock FP16 scale byte: scales all 256 weights in this Q6_K superblock.',
      );
    }
    if (off >= 192) {
      return makeInfo(
        'scale',
        `int8 scale[${off - 192}]`,
        'Signed 8-bit sub-block scale byte: multiplies a 16-weight group inside this Q6_K superblock.',
      );
    }
    if (off >= 128) {
      return makeInfo(
        'nibble',
        `qh hi-2b[${off - 128}]`,
        'Q6_K high-2-bit payload: supplies the top 2 bits for 4 interleaved 6-bit weights.',
      );
    }
    return makeInfo(
      'nibble',
      `ql nibbles[${off}]`,
      'Q6_K low-4-bit nibble: bits 7–4 and 3–0 hold the low 4 bits of two 6-bit quantized weights.',
    );
  }

  return null;
}

/**
 * Returns the compact legend configuration, inline glossary term IDs,
 * and default educational tip for a dtype in BinaryStack.
 */
export function getBitLegendForDtype(dtype: string): BitLegendConfig | null {
  const upper = dtype.toUpperCase();

  if (upper === 'F32') {
    return {
      title: 'IEEE-754 F32',
      items: [
        { tokenKey: 'bit_sign', label: 'Sign · 1' },
        { tokenKey: 'bit_exponent', label: 'Exponent · 8' },
        { tokenKey: 'bit_mantissa', label: 'Fraction · 23' },
      ],
      glossaryTerms: ['IEEE-754'],
      defaultTip: 'Sign flips ±, Exponent shifts the scale, and Fraction tunes fine steps (stored little-endian).',
    };
  }
  if (upper === 'F16') {
    return {
      title: 'IEEE-754 F16',
      items: [
        { tokenKey: 'bit_sign', label: 'Sign · 1' },
        { tokenKey: 'bit_exponent', label: 'Exponent · 5' },
        { tokenKey: 'bit_mantissa', label: 'Fraction · 10' },
      ],
      glossaryTerms: ['IEEE-754'],
      defaultTip: 'Sign flips ±, Exponent shifts the scale, and Fraction tunes fine steps (stored little-endian).',
    };
  }
  if (upper === 'BF16') {
    return {
      title: 'IEEE-754 BF16',
      items: [
        { tokenKey: 'bit_sign', label: 'Sign · 1' },
        { tokenKey: 'bit_exponent', label: 'Exponent · 8' },
        { tokenKey: 'bit_mantissa', label: 'Fraction · 7' },
      ],
      glossaryTerms: ['IEEE-754'],
      defaultTip: 'Sign flips ±, Exponent shifts the scale, and Fraction tunes fine steps (stored little-endian).',
    };
  }
  if (upper === 'NVFP4') {
    return {
      title: 'NVFP4 Block (36 B · 64w)',
      items: [
        { tokenKey: 'bit_scale', label: 'Scale · UE4M3 (4 B)' },
        { tokenKey: 'bit_nibble', label: 'Nibble · E2M1 (32 B)' },
      ],
      glossaryTerms: ['NVFP4', 'UE4M3', 'E2M1'],
      defaultTip: 'Each 36-byte NVFP4 block starts with 4 UE4M3 micro-scale bytes followed by 32 E2M1 nibble pairs.',
    };
  }
  if (upper === 'MXFP4') {
    return {
      title: 'MXFP4 Block (17 B · 32w)',
      items: [
        { tokenKey: 'bit_scale', label: 'Scale · E8M0 (1 B)' },
        { tokenKey: 'bit_nibble', label: 'Nibble · E2M1 (16 B)' },
      ],
      glossaryTerms: ['MXFP4', 'E2M1'],
      defaultTip: 'Each 17-byte MXFP4 block starts with 1 E8M0 shared exponent byte followed by 16 E2M1 nibble pairs.',
    };
  }
  if (upper === 'Q4_0') {
    return {
      title: 'Q4_0 Block (18 B · 32w)',
      items: [
        { tokenKey: 'bit_scale', label: 'Scale · FP16 d (2 B)' },
        { tokenKey: 'bit_nibble', label: 'Nibble · Q4 pairs (16 B)' },
      ],
      glossaryTerms: [],
      defaultTip: 'Each 18-byte Q4_0 block pairs a 2-byte FP16 scale with 16 bytes of 4-bit quantized weight nibbles.',
    };
  }
  if (upper === 'Q4_K') {
    return {
      title: 'Q4_K Superblock (144 B · 256w)',
      items: [
        { tokenKey: 'bit_scale', label: 'Scale · d/dmin/scales (16 B)' },
        { tokenKey: 'bit_nibble', label: 'Nibble · Q4_K pairs (128 B)' },
      ],
      glossaryTerms: ['Q4_K'],
      defaultTip: 'Q4_K superblocks pack 16 bytes of scale/min headers ahead of 128 bytes of 4-bit weight nibbles.',
    };
  }
  if (upper === 'Q6_K') {
    return {
      title: 'Q6_K Superblock (210 B · 256w)',
      items: [
        { tokenKey: 'bit_nibble', label: 'Nibble · ql+qh (192 B)' },
        { tokenKey: 'bit_scale', label: 'Scale · int8+d (18 B)' },
      ],
      glossaryTerms: ['Q6_K'],
      defaultTip: 'Q6_K superblocks store 192 bytes of split 6-bit weight codes followed by 18 bytes of sub-block and FP16 scales.',
    };
  }

  return null;
}
