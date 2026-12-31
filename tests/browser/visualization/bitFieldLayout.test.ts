import test from 'node:test';
import assert from 'node:assert/strict';
import { getBitFieldInfo, getBitLegendForDtype, type BitFieldRole } from '../../../src/core/visualization/bitFieldLayout';

function countRolesInScalar(dtype: string, bytesPerScalar: number): Record<BitFieldRole, number> {
  const counts: Record<BitFieldRole, number> = {
    sign: 0,
    exponent: 0,
    mantissa: 0,
    scale: 0,
    nibble: 0,
  };
  for (let b = 0; b < bytesPerScalar; b++) {
    for (let bit = 0; bit < 8; bit++) {
      const info = getBitFieldInfo(dtype, b, bit);
      assert.ok(info, `expected bit field info for ${dtype} byte ${b} bit ${bit}`);
      counts[info.role]++;
    }
  }
  return counts;
}

test('IEEE-754 float dtypes map exact little-endian bit counts for sign, exponent, and mantissa', () => {
  assert.deepEqual(countRolesInScalar('F32', 4), {
    sign: 1,
    exponent: 8,
    mantissa: 23,
    scale: 0,
    nibble: 0,
  });
  assert.deepEqual(countRolesInScalar('F16', 2), {
    sign: 1,
    exponent: 5,
    mantissa: 10,
    scale: 0,
    nibble: 0,
  });
  assert.deepEqual(countRolesInScalar('BF16', 2), {
    sign: 1,
    exponent: 8,
    mantissa: 7,
    scale: 0,
    nibble: 0,
  });

  // Verify MSB of highest byte is sign
  assert.equal(getBitFieldInfo('F32', 3, 0)?.role, 'sign');
  assert.equal(getBitFieldInfo('F32', 2, 0)?.role, 'exponent');
  assert.equal(getBitFieldInfo('F32', 2, 1)?.role, 'mantissa');
  assert.equal(getBitFieldInfo('F16', 1, 0)?.role, 'sign');
  assert.equal(getBitFieldInfo('F16', 1, 5)?.role, 'exponent');
  assert.equal(getBitFieldInfo('F16', 1, 6)?.role, 'mantissa');
  assert.equal(getBitFieldInfo('BF16', 1, 0)?.role, 'sign');
  assert.equal(getBitFieldInfo('BF16', 0, 0)?.role, 'exponent');
  assert.equal(getBitFieldInfo('BF16', 0, 1)?.role, 'mantissa');
});

test('NVFP4 distinguishes 4 UE4M3 micro-scale bytes from 32 E2M1 nibble pairs per 36-byte block', () => {
  for (let b = 0; b < 4; b++) {
    const info = getBitFieldInfo('NVFP4', b, 0);
    assert.equal(info?.role, 'scale');
    assert.ok(info?.byteTag.includes('UE4M3'));
  }
  for (let b = 4; b < 36; b++) {
    const info = getBitFieldInfo('NVFP4', b, 4);
    assert.equal(info?.role, 'nibble');
    assert.ok(info?.byteTag.includes('E2M1'));
  }
  // Wraps cleanly at next block (byte 36)
  assert.equal(getBitFieldInfo('NVFP4', 36, 0)?.role, 'scale');
  assert.equal(getBitFieldInfo('NVFP4', 40, 0)?.role, 'nibble');
});

test('MXFP4, Q4_0, Q4_K, and Q6_K map scale headers and nibble payloads accurately', () => {
  // MXFP4: 17 B (1 scale + 16 nibbles)
  assert.equal(getBitFieldInfo('MXFP4', 0, 0)?.role, 'scale');
  assert.equal(getBitFieldInfo('MXFP4', 1, 0)?.role, 'nibble');
  assert.equal(getBitFieldInfo('MXFP4', 17, 0)?.role, 'scale');

  // Q4_0: 18 B (2 scale + 16 nibbles)
  assert.equal(getBitFieldInfo('Q4_0', 0, 0)?.role, 'scale');
  assert.equal(getBitFieldInfo('Q4_0', 1, 7)?.role, 'scale');
  assert.equal(getBitFieldInfo('Q4_0', 2, 0)?.role, 'nibble');
  assert.equal(getBitFieldInfo('Q4_0', 18, 0)?.role, 'scale');

  // Q4_K: 144 B (0..15 scale headers, 16..143 nibbles)
  assert.equal(getBitFieldInfo('Q4_K', 0, 0)?.role, 'scale');
  assert.equal(getBitFieldInfo('Q4_K', 3, 0)?.role, 'scale');
  assert.equal(getBitFieldInfo('Q4_K', 15, 7)?.role, 'scale');
  assert.equal(getBitFieldInfo('Q4_K', 16, 0)?.role, 'nibble');
  assert.equal(getBitFieldInfo('Q4_K', 143, 7)?.role, 'nibble');
  assert.equal(getBitFieldInfo('Q4_K', 144, 0)?.role, 'scale');

  // Q6_K: 210 B (0..191 ql+qh nibbles, 192..209 int8+FP16 scales)
  assert.equal(getBitFieldInfo('Q6_K', 0, 0)?.role, 'nibble');
  assert.equal(getBitFieldInfo('Q6_K', 128, 0)?.role, 'nibble');
  assert.equal(getBitFieldInfo('Q6_K', 191, 7)?.role, 'nibble');
  assert.equal(getBitFieldInfo('Q6_K', 192, 0)?.role, 'scale');
  assert.equal(getBitFieldInfo('Q6_K', 209, 7)?.role, 'scale');
  assert.equal(getBitFieldInfo('Q6_K', 210, 0)?.role, 'nibble');
});

test('getBitLegendForDtype returns legends and glossary links for all 8 supported dtypes', () => {
  for (const dtype of ['F32', 'F16', 'BF16']) {
    const legend = getBitLegendForDtype(dtype);
    assert.ok(legend, `missing legend for ${dtype}`);
    assert.equal(legend.items.length, 3);
    assert.ok(legend.glossaryTerms.includes('IEEE-754'));
  }
  const nvfp4Legend = getBitLegendForDtype('NVFP4');
  assert.ok(nvfp4Legend);
  assert.deepEqual(nvfp4Legend.glossaryTerms, ['NVFP4', 'UE4M3', 'E2M1']);

  for (const dtype of ['MXFP4', 'Q4_0', 'Q4_K', 'Q6_K']) {
    const legend = getBitLegendForDtype(dtype);
    assert.ok(legend, `missing legend for ${dtype}`);
    assert.equal(legend.items.length, 2);
  }
  assert.equal(getBitFieldInfo('F32', -1, 0), null);
  assert.equal(getBitLegendForDtype('UNKNOWN_DTYPE'), null);
});
