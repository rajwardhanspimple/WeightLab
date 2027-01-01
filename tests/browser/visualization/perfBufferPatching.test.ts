import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  buildTensorEditor3DData,
  collectDirtyEditorByteIndices,
  computeTensorEditorSelectionBoxes,
  patchTensorEditorByteGlyphs,
  TensorEditorViewMode,
} from '../../../src/core/visualization/tensorEditor3DLayout';
import {
  buildNeuron3DSceneData,
  computeConnectedPath,
  getEdgeExactValue,
  getNeuronMeta,
} from '../../../src/core/visualization/neuron3DLayout';
import { parseSafetensors, serializeSafetensors } from '../../../src/core/formats/formatsCodec';
import type { TensorRecord } from '../../../src/core/types';

function makeEditorTensor(byteLength: number, dtype: string, logicalShape: [number, number]): {
  tensor: TensorRecord;
  rawBytes: Uint8Array;
  baseRawBytes: Uint8Array;
  floats: Float32Array;
} {
  const rawBytes = new Uint8Array(byteLength);
  for (let i = 0; i < byteLength; i++) rawBytes[i] = (i * 53 + 17) & 0xff;
  const baseRawBytes = rawBytes.slice();
  const elementCount = logicalShape[0] * logicalShape[1];
  const floats = new Float32Array(elementCount);
  const tensor: TensorRecord = {
    name: `blk.0.test_${dtype.toLowerCase()}.weight`,
    dtype,
    physicalShape: logicalShape,
    logicalShape,
    elementCount,
    byteOffset: 4096,
    relativeOffset: 0,
    byteLength,
    layerIndex: 0,
    role: 'attention',
    group: 'blk.0',
    isRawOnly: false,
    rawBytes,
  };
  return { tensor, rawBytes, baseRawBytes, floats };
}

test('patchTensorEditorByteGlyphs and computeTensorEditorSelectionBoxes match full buildTensorEditor3DData byte-for-byte', () => {
  const modes: TensorEditorViewMode[] = ['all-binary-hex', 'binary-only', 'hex-code'];

  // 1. F32 12,288-byte tensor (96 slices, 122,880 glyphs in all-binary-hex)
  for (const viewMode of modes) {
    const { tensor, rawBytes, baseRawBytes, floats } = makeEditorTensor(12_288, 'F32', [64, 48]);

    const baseScene = buildTensorEditor3DData({
      tensor,
      dtype: 'F32',
      rawBytes,
      baseRawBytes,
      floats,
      selectedByteIndex: 0,
      selectedBitIndex: 0,
      viewMode,
      includeSelectionHighlight: false,
    });

    // Initial selection at byte 10, bit 3
    let prevByte = -1;
    let dirty = collectDirtyEditorByteIndices({
      sceneData: baseScene,
      dtype: 'F32',
      prevByteIndex: prevByte,
      nextByteIndex: 10,
    });
    let ranges = patchTensorEditorByteGlyphs({
      sceneData: baseScene,
      dtype: 'F32',
      rawBytes,
      baseRawBytes,
      viewMode,
      selectedByteIndex: 10,
      selectedBitIndex: 3,
      dirtyByteIndices: dirty,
    });
    assert.equal(ranges.reduce((s, r) => s + r.count, 0), baseScene.glyphsPerByte);
    prevByte = 10;

    // Move selection within same slice to byte 42, bit 6 AND flip bit 6
    rawBytes[42] ^= 1 << (7 - 6);
    dirty = collectDirtyEditorByteIndices({
      sceneData: baseScene,
      dtype: 'F32',
      prevByteIndex: prevByte,
      nextByteIndex: 42,
      editedByteIndices: [42],
    });
    ranges = patchTensorEditorByteGlyphs({
      sceneData: baseScene,
      dtype: 'F32',
      rawBytes,
      baseRawBytes,
      viewMode,
      selectedByteIndex: 42,
      selectedBitIndex: 6,
      dirtyByteIndices: dirty,
    });

    // Only 2 bytes (prev=10, next=42) should be patched out of 12,288!
    assert.equal(dirty.length, 2);
    assert.equal(ranges.reduce((s, r) => s + r.count, 0), 2 * baseScene.glyphsPerByte);

    const fullScene = buildTensorEditor3DData({
      tensor,
      dtype: 'F32',
      rawBytes,
      baseRawBytes,
      floats,
      selectedByteIndex: 42,
      selectedBitIndex: 6,
      viewMode,
    });

    assert.deepEqual(baseScene.colorsU8, fullScene.colorsU8);
    assert.deepEqual(baseScene.scaleChar, fullScene.scaleChar);
    assert.deepEqual(baseScene.positions, fullScene.positions);

    const boxes = computeTensorEditorSelectionBoxes({
      sceneData: baseScene,
      viewMode,
      selectedByteIndex: 42,
      selectedBitIndex: 6,
    });
    assert.deepEqual(boxes.selectedByteBox, fullScene.selectedByteBox);
    assert.deepEqual(boxes.selectedBitBox, fullScene.selectedBitBox);
  }

  // 2. Quantized Q8_0 tensor (34 bytes per block -> tests block blast-radius highlight transitions)
  const { tensor, rawBytes, baseRawBytes, floats } = makeEditorTensor(34 * 16, 'Q8_0', [16, 32]);
  const qScene = buildTensorEditor3DData({
    tensor,
    dtype: 'Q8_0',
    rawBytes,
    baseRawBytes,
    floats,
    selectedByteIndex: 0,
    selectedBitIndex: 0,
    viewMode: 'all-binary-hex',
    includeSelectionHighlight: false,
  });

  // Select byte 5 (block 0)
  let dirty = collectDirtyEditorByteIndices({
    sceneData: qScene,
    dtype: 'Q8_0',
    prevByteIndex: -1,
    nextByteIndex: 5,
  });
  patchTensorEditorByteGlyphs({
    sceneData: qScene,
    dtype: 'Q8_0',
    rawBytes,
    baseRawBytes,
    viewMode: 'all-binary-hex',
    selectedByteIndex: 5,
    selectedBitIndex: 2,
    dirtyByteIndices: dirty,
  });

  // Move to byte 40 (block 1) and edit byte 40
  rawBytes[40] ^= 0x10;
  dirty = collectDirtyEditorByteIndices({
    sceneData: qScene,
    dtype: 'Q8_0',
    prevByteIndex: 5,
    nextByteIndex: 40,
    editedByteIndices: [40],
  });
  patchTensorEditorByteGlyphs({
    sceneData: qScene,
    dtype: 'Q8_0',
    rawBytes,
    baseRawBytes,
    viewMode: 'all-binary-hex',
    selectedByteIndex: 40,
    selectedBitIndex: 5,
    dirtyByteIndices: dirty,
  });

  const fullQ = buildTensorEditor3DData({
    tensor,
    dtype: 'Q8_0',
    rawBytes,
    baseRawBytes,
    floats,
    selectedByteIndex: 40,
    selectedBitIndex: 5,
    viewMode: 'all-binary-hex',
  });
  assert.deepEqual(qScene.colorsU8, fullQ.colorsU8);
  assert.deepEqual(qScene.scaleChar, fullQ.scaleChar);
  assert.deepEqual(qScene.positions, fullQ.positions);
});

test('buildNeuron3DSceneData scopes observedCount, formats exactValue lazily, and handles partial wrap-around pages', () => {
  // Build a 24-tensor model to verify observedCount never scans unrelated tensors in exact-matrix / exact-neuron scopes
  const specs: Array<{ name: string; dtype: 'F32'; logicalShape: number[]; rawBytes: Uint8Array }> = [];
  for (let t = 0; t < 24; t++) {
    const vals = new Float32Array([t + 1, -(t + 2), t + 3, -(t + 4)]);
    specs.push({
      name: `blk.${t}.attn_q.weight`,
      dtype: 'F32',
      logicalShape: [2, 2],
      rawBytes: new Uint8Array(vals.buffer),
    });
  }
  const model = parseSafetensors(serializeSafetensors([], specs), 'multi-tensor.safetensors');
  const rawMap = new Map(model.tensors.map((t) => [t.name, t.rawBytes!]));

  for (const scope of ['exact-matrix', 'exact-neuron'] as const) {
    const queried = new Set<string>();
    const targetName = 'blk.7.attn_q.weight';
    const sc = buildNeuron3DSceneData({
      model,
      layoutMode: 'stack',
      synapseScope: scope,
      selectedTensorName: targetName,
      modifiedTensorNames: new Set(),
      colormap: 'cyan_amber',
      getResolvedFloats: () => new Float32Array(0),
      getResolvedRawBytes: (name) => {
        queried.add(name);
        return rawMap.get(name) ?? new Uint8Array(0);
      },
    });
    assert.deepEqual([...queried], [targetName], `Scope ${scope} must only inspect active tensor`);

    // edgeExactValue must be a lazy getter, not an eagerly populated string[]
    const desc = Object.getOwnPropertyDescriptor(sc, 'edgeExactValue');
    assert.ok(desc && typeof desc.get === 'function', 'edgeExactValue must be defined as a lazy getter');

    // computeConnectedPath formats exactValue lazily only for incident edges
    const trace = computeConnectedPath(sc, 0)!;
    assert.ok(trace && trace.incomingEdges.length + trace.outgoingEdges.length > 0);
    for (const edge of [...trace.incomingEdges, ...trace.outgoingEdges]) {
      assert.equal(edge.exactValue, getEdgeExactValue(sc, edge.index));
    }
  }

  // Test two-row partial-column wrap-around segment: [3, 100001] on page 1 (start=200000 -> row 1 cols 99999..100000 + row 2 cols 0..3)
  const wrapVals = new Float32Array(300_003);
  for (let i = 0; i < wrapVals.length; i++) wrapVals[i] = i % 2 === 0 ? i + 1 : -(i + 1);
  const wrapModel = parseSafetensors(
    serializeSafetensors([], [
      { name: 'wrap.weight', dtype: 'F32', logicalShape: [3, 100001], rawBytes: new Uint8Array(wrapVals.buffer) },
    ]),
    'wrap.safetensors',
  );
  const wrapFullRaw = wrapModel.tensors[0].rawBytes!;
  const wrapScene = buildNeuron3DSceneData({
    model: wrapModel,
    layoutMode: 'stack',
    synapseScope: 'exact-matrix',
    synapsePage: 1,
    selectedTensorName: 'wrap.weight',
    modifiedTensorNames: new Set(),
    colormap: 'cyan_amber',
    getResolvedFloats: () => new Float32Array(0),
    getResolvedRawBytes: () => wrapFullRaw.subarray(0, 200_006 * 4),
  });
  assert.equal(wrapScene.edgeCount, 6);
  for (let i = 0; i < wrapScene.edgeCount; i++) {
    const fMeta = getNeuronMeta(wrapScene, wrapScene.edgeFrom[i])!;
    const tMeta = getNeuronMeta(wrapScene, wrapScene.edgeTo[i])!;
    assert.equal(fMeta.axis, 'column');
    assert.equal(tMeta.axis, 'row');
    assert.equal(fMeta.neuronIndex, wrapScene.edgeCol[i]);
    assert.equal(tMeta.neuronIndex, wrapScene.edgeRow[i]);
  }
});

test('regression guards: Scene3DTensorEditor, Scene3DNeurons, and neuron3DLayout preserve zero-teardown & typed-array invariants', () => {
  const editorSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/components/spatial/Scene3DTensorEditor.tsx'), 'utf8');
  const editorMemoMatch = editorSrc.match(/const sceneData = useMemo\(([\s\S]*?)\n  \);/);
  assert.ok(editorMemoMatch, 'Expected sceneData useMemo in Scene3DTensorEditor.tsx');
  const editorDepLine = editorMemoMatch[1].slice(editorMemoMatch[1].lastIndexOf('['));
  assert.ok(!editorDepLine.includes('activeByteIndex'), `Scene3DTensorEditor sceneData must not depend on activeByteIndex: ${editorDepLine}`);
  assert.ok(!editorDepLine.includes('selectedBitIndex'), `Scene3DTensorEditor sceneData must not depend on selectedBitIndex: ${editorDepLine}`);
  assert.ok(!editorDepLine.includes('editRevision'), `Scene3DTensorEditor sceneData must not depend on editRevision: ${editorDepLine}`);
  assert.ok(editorSrc.includes('aColorAttr.clearUpdateRanges()'), 'Scene3DTensorEditor must clearUpdateRanges on aColor');
  assert.ok(editorSrc.includes('aColorAttr.addUpdateRange('), 'Scene3DTensorEditor must call addUpdateRange on aColor');
  assert.ok(editorSrc.includes('aScaleCharAttr.addUpdateRange('), 'Scene3DTensorEditor must call addUpdateRange on aScaleChar');

  const neuronsSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/components/spatial/Scene3DNeurons.tsx'), 'utf8');
  const neuronMemoMatch = neuronsSrc.match(/const sceneData = useMemo\(([\s\S]*?)\n  \);/);
  assert.ok(neuronMemoMatch, 'Expected sceneData useMemo in Scene3DNeurons.tsx');
  const neuronDepLine = neuronMemoMatch[1].slice(neuronMemoMatch[1].lastIndexOf('['));
  assert.ok(!neuronDepLine.includes('selectedAxis'), `Scene3DNeurons sceneData must not directly depend on selectedAxis: ${neuronDepLine}`);
  assert.ok(neuronDepLine.includes('focusedAxisForScene'), 'Scene3DNeurons sceneData must depend on focusedAxisForScene');
  assert.ok(!neuronsSrc.includes('computeLineDistances('), 'Scene3DNeurons must not call CPU computeLineDistances()');
  assert.ok(neuronsSrc.includes('SYNAPSE_EDGE_VERT'), 'Scene3DNeurons must use GPU synapse edge shader');

  const structuralEffectMatch = neuronsSrc.match(/\/\/ 1\. Structural WebGL geometry sync[\s\S]*?\}, \[([^\]]+)\]\);/);
  assert.ok(structuralEffectMatch, 'Expected structural WebGL sync useEffect in Scene3DNeurons.tsx');
  for (const forbidden of ['pathTrace', 'selectedNode', 'connFilter', 'weightCutoff', 'pulseActive']) {
    assert.ok(
      !structuralEffectMatch[1].includes(forbidden),
      `Scene3DNeurons structural effect must not depend on ${forbidden}, got: [${structuralEffectMatch[1]}]`,
    );
  }

  const layoutSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/core/visualization/neuron3DLayout.ts'), 'utf8');
  assert.ok(!layoutSrc.includes('Float32Array.from(positions)'), 'neuron3DLayout must not convert boxed positions number[]');
  assert.ok(!layoutSrc.includes('Int32Array.from(from)'), 'neuron3DLayout must not convert boxed from number[]');
  assert.ok(!layoutSrc.includes('Float64Array.from(weights)'), 'neuron3DLayout must not convert boxed weights number[]');
  assert.ok(!layoutSrc.includes('exactValues:string[]=[]'), 'neuron3DLayout must not eagerly allocate exactValues: string[]');
});
