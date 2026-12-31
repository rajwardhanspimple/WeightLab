import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildPhysicalMoEInventory } from '../../../src/core/storage/physicalMoEInventory';
import {
  comparePhysicalRows,
  computeOrbitBankRange,
  formatPhysicalAddress,
  MAX_PHYSICAL_PREVIEW_BYTES,
  readPhysicalRowPreview,
} from '../../../src/core/storage/physicalMoEPreview';
import { parseSafetensors } from '../../../src/core/formats/formatsCodec';
import { buildMoE3DSceneData, extractMoEArchitecture } from '../../../src/engines/moe/moeEngine';
import type { ByteSliceSource } from '../../../src/core/types';

function makeLocalSafetensors(specs: [string, number[]][], fillFn?: (byteIndex: number) => number) {
  const header: Record<string, unknown> = {};
  let offset = 0;
  for (const [name, shape] of specs) {
    const bytes = shape.reduce((a, b) => a * b, 1) * 4;
    header[name] = { dtype: 'F32', shape, data_offsets: [offset, offset + bytes] };
    offset += bytes;
  }
  const raw = new TextEncoder().encode(JSON.stringify(header));
  const hlen = Math.ceil(raw.length / 8) * 8;
  const buf = new Uint8Array(8 + hlen + offset);
  new DataView(buf.buffer).setBigUint64(0, BigInt(hlen), true);
  buf.fill(32, 8, 8 + hlen);
  buf.set(raw, 8);
  const dataStart = 8 + hlen;
  for (let i = 0; i < offset; i++) {
    buf[dataStart + i] = fillFn ? fillFn(i) & 0xff : (i * 7 + 13) & 0xff;
  }
  return { buf, model: parseSafetensors(buf, 'local-moe.safetensors') };
}

test('readPhysicalRowPreview reads strictly bounded <=64 bytes via ByteSliceSource.readSlice for contiguous rows', async () => {
  const p = 'model.language_model.layers.0.mlp.';
  // 2 experts, fused gate_up [2, 16, 8] -> each gate/up half is [8, 8] F32 = 256 bytes (> 64 bytes)
  const { buf, model } = makeLocalSafetensors([
    [p + 'experts.gate_up_proj', [2, 16, 8]],
    [p + 'experts.down_proj', [2, 8, 8]],
    [p + 'gate.weight', [2, 8]],
    [p + 'shared_expert.gate_proj.weight', [8, 8]],
  ]);

  const readCalls: [number, number][] = [];
  const spySource: ByteSliceSource = {
    name: 'local-moe.safetensors',
    size: buf.byteLength,
    async readSlice(start: number, end: number) {
      readCalls.push([start, end]);
      return buf.slice(start, end);
    },
    sliceBlob(start: number, end: number) {
      return new Blob([buf.slice(start, end)]);
    },
  };
  for (const t of model.tensors) {
    t.source = spySource;
    t.rawBytes = undefined;
  }

  const inv = buildPhysicalMoEInventory(model)!;
  const gateRow = inv.rows.find((r) => r.slot === 1 && r.role === 'gate')!;
  assert.equal(gateRow.byteLength, 256);

  const preview = await readPhysicalRowPreview(model, gateRow, 128); // even if caller asks for >64, clamped to 64
  assert.equal(preview.kind, 'contiguous');
  assert.equal(preview.bytes.byteLength, MAX_PHYSICAL_PREVIEW_BYTES);
  assert.equal(preview.truncated, true);
  assert.equal(readCalls.length, 1);
  assert.equal(readCalls[0][1] - readCalls[0][0], MAX_PHYSICAL_PREVIEW_BYTES);
  assert.equal(readCalls[0][0], gateRow.byteStart);
  assert.deepEqual(
    preview.bytes,
    buf.slice(gateRow.byteStart, gateRow.byteStart + MAX_PHYSICAL_PREVIEW_BYTES),
  );

  // Shared expert row (slot === null) also reads bounded <=64 bytes
  const sharedRow = inv.rows.find((r) => r.slot === null && r.role === 'shared_gate_projection')!;
  const sharedPreview = await readPhysicalRowPreview(model, sharedRow);
  assert.equal(sharedPreview.kind, 'contiguous');
  assert.equal(sharedPreview.bytes.byteLength, MAX_PHYSICAL_PREVIEW_BYTES);
  assert.deepEqual(
    sharedPreview.bytes,
    buf.slice(sharedRow.byteStart, sharedRow.byteStart + MAX_PHYSICAL_PREVIEW_BYTES),
  );
});

test('readPhysicalRowPreview reads strided transposed router word-by-word without coalescing into contiguous slice', async () => {
  const p = 'model.language_model.layers.2.mlp.';
  // Transposed router [3, 2] F32: 3 hidden words, 2 experts -> stride = 8 bytes, wordBytes = 4
  const { buf, model } = makeLocalSafetensors(
    [
      [p + 'experts.gate_proj', [2, 2, 3]],
      [p + 'experts.up_proj', [2, 2, 3]],
      [p + 'experts.down_proj', [2, 3, 2]],
      [p + 'gate.weight', [3, 2]],
    ],
    (i) => i & 0xff,
  );

  const readCalls: [number, number][] = [];
  const spySource: ByteSliceSource = {
    name: 'local-moe.safetensors',
    size: buf.byteLength,
    async readSlice(start: number, end: number) {
      readCalls.push([start, end]);
      return buf.slice(start, end);
    },
    sliceBlob(start: number, end: number) {
      return new Blob([buf.slice(start, end)]);
    },
  };
  for (const t of model.tensors) {
    t.source = spySource;
    t.rawBytes = undefined;
  }

  const inv = buildPhysicalMoEInventory(model)!;
  const routerRow = inv.rows.find((r) => r.slot === 1 && r.role === 'router')!;
  assert.equal(routerRow.address.kind, 'strided');
  assert.match(formatPhysicalAddress(routerRow), /strided/);

  const preview = await readPhysicalRowPreview(model, routerRow);
  assert.equal(preview.kind, 'strided');
  assert.equal(preview.sampledWords, 3);
  assert.equal(preview.strideBytes, 8);
  assert.equal(preview.wordBytes, 4);
  assert.equal(preview.bytes.byteLength, 12);
  // Must issue 3 separate 4-byte reads at stride 8, never a single contiguous read!
  assert.equal(readCalls.length, 3);
  assert.deepEqual(readCalls, [
    [routerRow.byteStart, routerRow.byteStart + 4],
    [routerRow.byteStart + 8, routerRow.byteStart + 12],
    [routerRow.byteStart + 16, routerRow.byteStart + 20],
  ]);
});

test('comparePhysicalRows reports shape/dtype parity and differing byte indices', async () => {
  const p = 'model.language_model.layers.0.mlp.';
  const { model } = makeLocalSafetensors([
    [p + 'experts.gate_up_proj', [2, 4, 2]],
    [p + 'experts.down_proj', [2, 2, 2]],
    [p + 'gate.weight', [2, 2]],
    [p + 'shared_expert.gate_proj.weight', [2, 2]],
  ]);
  const inv = buildPhysicalMoEInventory(model)!;
  const e0Gate = inv.rows.find((r) => r.slot === 0 && r.role === 'gate')!;
  const e1Gate = inv.rows.find((r) => r.slot === 1 && r.role === 'gate')!;
  const sharedGate = inv.rows.find((r) => r.slot === null && r.role === 'shared_gate_projection')!;

  const pv0 = await readPhysicalRowPreview(model, e0Gate);
  const pv1 = await readPhysicalRowPreview(model, e1Gate);
  const pvS = await readPhysicalRowPreview(model, sharedGate);

  const cmpSame = comparePhysicalRows(e0Gate, e0Gate, pv0.bytes, pv0.bytes);
  assert.equal(cmpSame.shapeMatch, true);
  assert.equal(cmpSame.dtypeMatch, true);
  assert.equal(cmpSame.differingByteIndices.length, 0);

  const cmpDiff = comparePhysicalRows(e0Gate, e1Gate, pv0.bytes, pv1.bytes);
  assert.equal(cmpDiff.shapeMatch, true);
  assert.equal(cmpDiff.dtypeMatch, true);
  assert.equal(cmpDiff.sameTensor, true);
  assert.ok(cmpDiff.differingByteIndices.length > 0);

  const cmpRoutedVsShared = comparePhysicalRows(e0Gate, sharedGate, pv0.bytes, pvS.bytes);
  assert.equal(cmpRoutedVsShared.shapeMatch, true);
  assert.equal(cmpRoutedVsShared.sameTensor, false);
  assert.ok(cmpRoutedVsShared.comparedBytes > 0);
});

test('computeOrbitBankRange paginates slots cleanly in 12-slot banks', () => {
  assert.deepEqual(computeOrbitBankRange(32, 0), {
    bankIndex: 0,
    totalBanks: 3,
    startSlot: 0,
    endSlot: 11,
    count: 12,
  });
  assert.deepEqual(computeOrbitBankRange(32, 2), {
    bankIndex: 2,
    totalBanks: 3,
    startSlot: 24,
    endSlot: 31,
    count: 8,
  });
});

test('extractMoEArchitecture and buildMoE3DSceneData emit shared core pillars without counting them as routed slots', () => {
  const p = 'model.layers.0.mlp.';
  const { model } = makeLocalSafetensors([
    [p + 'experts.gate_proj', [4, 2, 2]],
    [p + 'experts.up_proj', [4, 2, 2]],
    [p + 'experts.down_proj', [4, 2, 2]],
    [p + 'gate.weight', [4, 2]],
    [p + 'shared_expert.gate_proj.weight', [2, 2]],
    [p + 'shared_expert.up_proj.weight', [2, 2]],
    [p + 'shared_expert.down_proj.weight', [2, 2]],
    [p + 'shared_expert_gate.weight', [1, 2]],
  ]);

  const arch = extractMoEArchitecture(model);
  assert.ok(arch);
  assert.equal(arch.expertsPerLayer, 4);
  assert.equal(arch.totalExperts, 4);
  assert.equal(arch.layers[0].sharedExpertTensors?.length, 4);

  const scene = buildMoE3DSceneData(arch, {
    layoutMode: 'stack',
    colorMode: 'router',
    modifiedExperts: new Map(),
  });
  assert.equal(scene.visibleExperts, 4);
  assert.equal(scene.sharedPillarLayers.length, 4);
  assert.equal(scene.sharedPillarPositions.length, 12);
  assert.deepEqual(
    [...scene.sharedPillarRoles].sort(),
    ['shared_down', 'shared_gate_projection', 'shared_router_gate', 'shared_up'],
  );
});
