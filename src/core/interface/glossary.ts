export type GlossaryTermId =
  | 'NVFP4'
  | 'MXFP4'
  | 'Q4_K'
  | 'Q6_K'
  | 'Virtual Stream'
  | 'UE4M3'
  | 'E2M1'
  | 'RMS'
  | 'κ'
  | '>4σ'
  | 'IEEE-754'
  | 'SafeTensors';

export interface GlossaryEntry {
  id: GlossaryTermId;
  term: string;
  shortLabel: string;
  definition: string;
}

export const TECHNICAL_GLOSSARY: Record<GlossaryTermId, GlossaryEntry> = {
  NVFP4: {
    id: 'NVFP4',
    term: 'NVFP4 (NVIDIA 4-bit Float)',
    shortLabel: 'NVFP4',
    definition:
      'A 4-bit floating-point block format pairing 4 UE4M3 micro-scales with 64 E2M1 weights per 36-byte block. Editing a scale byte shifts all 16 weights in its group at once.',
  },
  MXFP4: {
    id: 'MXFP4',
    term: 'MXFP4 (Microscaling FP4)',
    shortLabel: 'MXFP4',
    definition:
      'An OCP microscaling 4-bit format storing one shared E8M0 power-of-two exponent per 32 E2M1 weights. Changing the leading scale byte rescales the entire 32-weight block.',
  },
  Q4_K: {
    id: 'Q4_K',
    term: 'Q4_K (4-bit K-Quant)',
    shortLabel: 'Q4_K',
    definition:
      'A GGUF 256-weight superblock combining FP16 scale/min headers, packed 6-bit sub-block scales, and 4-bit weight nibbles. Header edits affect 32–256 weights while nibble edits affect 1 weight.',
  },
  Q6_K: {
    id: 'Q6_K',
    term: 'Q6_K (6-bit K-Quant)',
    shortLabel: 'Q6_K',
    definition:
      'A higher-precision GGUF 256-weight superblock splitting 6-bit weights across low 4-bit (ql) and high 2-bit (qh) arrays with int8 sub-scales. Editing qh bytes modifies up to 4 interleaved weights.',
  },
  'Virtual Stream': {
    id: 'Virtual Stream',
    term: 'Virtual Stream',
    shortLabel: 'Virtual Stream',
    definition:
      'An offline synthetic checkpoint that streams tensor byte windows on demand without downloading gigabytes of weights. It lets you practice bit and block inspection safely in the browser.',
  },
  UE4M3: {
    id: 'UE4M3',
    term: 'UE4M3 Micro-Scale',
    shortLabel: 'UE4M3',
    definition:
      'An unsigned 7-bit floating-point scale (4 exponent bits, 3 mantissa bits) used in NVFP4 blocks. Each UE4M3 byte multiplies 16 E2M1 weights together.',
  },
  E2M1: {
    id: 'E2M1',
    term: 'E2M1 (FP4 Nibble)',
    shortLabel: 'E2M1',
    definition:
      'A 4-bit floating-point value (1 sign, 2 exponent, 1 mantissa bit) representing 16 discrete magnitudes from −6 to +6. Two E2M1 nibbles share each data byte in NVFP4 and MXFP4.',
  },
  RMS: {
    id: 'RMS',
    term: 'RMS (Root Mean Square)',
    shortLabel: 'RMS',
    definition:
      'The square root of the mean squared weight value, measuring typical magnitude across a tensor. Large RMS jumps after an edit signal strong amplification.',
  },
  κ: {
    id: 'κ',
    term: 'κ (Excess Kurtosis)',
    shortLabel: 'κ (Excess Kurtosis)',
    definition:
      'Measures how heavy-tailed a tensor distribution is relative to a normal curve (0 = Gaussian). High κ (>6) indicates sharp outlier spikes that are sensitive to quantization.',
  },
  '>4σ': {
    id: '>4σ',
    term: '>4σ Outlier Share',
    shortLabel: '>4σ outliers',
    definition:
      'Percentage of weights lying more than four standard deviations from the tensor mean. Tracking >4σ helps spot extreme values created by exponent or scale flips.',
  },
  'IEEE-754': {
    id: 'IEEE-754',
    term: 'IEEE-754 Floating Point',
    shortLabel: 'IEEE-754',
    definition:
      'Standard binary float layout splitting each scalar into Sign, Exponent, and Fraction (mantissa) bits. Flipping the sign negates the value, while all-ones exponents produce Infinity or NaN.',
  },
  SafeTensors: {
    id: 'SafeTensors',
    term: 'SafeTensors Format',
    shortLabel: 'SafeTensors',
    definition:
      'A zero-copy tensor container pairing a JSON metadata header with contiguous little-endian raw weight buffers. WeightLab verifies offsets and untouched bytes before exporting edits.',
  },
};

export function getGlossaryEntry(id: GlossaryTermId): GlossaryEntry {
  return TECHNICAL_GLOSSARY[id];
}

/**
 * Resolves a UI label, dtype name, or field name to its matching glossary entry.
 */
export function resolveGlossaryTerm(label: string | undefined | null): GlossaryEntry | null {
  if (!label) return null;
  const trimmed = label.trim();
  if (trimmed in TECHNICAL_GLOSSARY) {
    return TECHNICAL_GLOSSARY[trimmed as GlossaryTermId];
  }
  const upper = trimmed.toUpperCase();
  if (upper.includes('NVFP4')) return TECHNICAL_GLOSSARY.NVFP4;
  if (upper.includes('MXFP4')) return TECHNICAL_GLOSSARY.MXFP4;
  if (upper.includes('Q4_K')) return TECHNICAL_GLOSSARY.Q4_K;
  if (upper.includes('Q6_K')) return TECHNICAL_GLOSSARY.Q6_K;
  if (upper.includes('UE4M3')) return TECHNICAL_GLOSSARY.UE4M3;
  if (upper.includes('E2M1')) return TECHNICAL_GLOSSARY.E2M1;
  if (upper.includes('VIRTUAL STREAM')) return TECHNICAL_GLOSSARY['Virtual Stream'];
  if (upper.includes('SAFETENSORS')) return TECHNICAL_GLOSSARY.SafeTensors;
  if (upper.includes('IEEE-754') || upper === 'F32' || upper === 'F16' || upper === 'BF16') {
    return TECHNICAL_GLOSSARY['IEEE-754'];
  }
  if (upper === 'RMS') return TECHNICAL_GLOSSARY.RMS;
  if (trimmed === 'κ') return TECHNICAL_GLOSSARY['κ'];
  if (trimmed === '>4σ') return TECHNICAL_GLOSSARY['>4σ'];
  return null;
}
