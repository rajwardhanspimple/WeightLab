import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  BinaryGlyphMode,
  BinaryLayoutMode,
  buildBinary3DSceneData,
  buildTensorMacroKeyMap,
  patchBinary3DGlyphSelection,
  restoreBinary3DGlyphSelection,
} from '../../../src/core/visualization/binary3DLayout';
import { loadDemoModel } from '../fixtures/testModelFixtures';
import {
  buildMoE3DSceneData,
  buildMoERoutingLines,
  extractMoEArchitecture,
  getMoESelectedScaleXZ,
  makeExpertIdKey,
  MoEExpertStatus,
} from '../../../src/engines/moe/moeEngine';
import { decodeTensorBytesToFloat32 } from '../../../src/core/formats/quantCodecs';
import { UnifiedModel } from '../../../src/core/types';

function makeAccessors(model: UnifiedModel) {
  const tensorMap = new Map(model.tensors.map((t) => [t.name, t]));
  const floatCache = new Map<string, Float32Array>();
  return {
    getResolvedRawBytes: (name: string): Uint8Array => tensorMap.get(name)?.rawBytes ?? new Uint8Array(0),
    getResolvedFloats: (name: string): Float32Array => {
      const cached = floatCache.get(name);
      if (cached) return cached;
      const rec = tensorMap.get(name);
      if (!rec || !rec.rawBytes || rec.rawBytes.byteLength === 0) return new Float32Array(0);
      const decoded = decodeTensorBytesToFloat32(rec.rawBytes, rec.dtype, rec.elementCount);
      floatCache.set(name, decoded);
      return decoded;
    },
  };
}

test('patchBinary3DGlyphSelection matches full buildBinary3DSceneData selection byte-for-byte and restores cleanly', async () => {
  const model = await loadDemoModel('microllama_gguf');
  const { getResolvedRawBytes, getResolvedFloats } = makeAccessors(model);
  const targetA = model.tensors[3].name;
  const targetB = model.tensors[7].name;
  const modifiedSet = new Set<string>([targetB]);

  const cases: Array<{
    layoutMode: BinaryLayoutMode;
    glyphMode: BinaryGlyphMode;
    selectedName: string;
    modified: Set<string>;
    blastRadiusCoords?: [number, number][];
  }> = [
    { layoutMode: 'architecture', glyphMode: 'bits', selectedName: targetA, modified: new Set() },
    { layoutMode: 'architecture', glyphMode: 'hex', selectedName: targetA, modified: new Set() },
    { layoutMode: 'architecture', glyphMode: 'float', selectedName: targetA, modified: new Set() },
    { layoutMode: 'exploded', glyphMode: 'bits', selectedName: targetA, modified: new Set() },
    { layoutMode: 'bytestream', glyphMode: 'bits', selectedName: targetA, modified: new Set() },
    { layoutMode: 'architecture', glyphMode: 'bits', selectedName: targetB, modified: modifiedSet },
    {
      layoutMode: 'architecture',
      glyphMode: 'bits',
      selectedName: targetA,
      modified: new Set(),
      blastRadiusCoords: [
        [0, 0],
        [0, 3],
        [1, 2],
      ],
    },
  ];

  for (const tc of cases) {
    const baseScene = buildBinary3DSceneData({
      model,
      selectedTensorName: '',
      modifiedTensorNames: tc.modified,
      glyphMode: tc.glyphMode,
      layoutMode: tc.layoutMode,
      lodScope: 'all',
      colorMode: 'role',
      colormap: 'cyan_amber',
      highlightSelection: false,
      getResolvedRawBytes,
      getResolvedFloats,
    });

    const fullScene = buildBinary3DSceneData({
      model,
      selectedTensorName: tc.selectedName,
      modifiedTensorNames: tc.modified,
      glyphMode: tc.glyphMode,
      layoutMode: tc.layoutMode,
      lodScope: 'all',
      colorMode: 'role',
      colormap: 'cyan_amber',
      blastRadiusCoords: tc.blastRadiusCoords,
      highlightSelection: true,
      getResolvedRawBytes,
      getResolvedFloats,
    });

    const baseColorsSnapshot = baseScene.colorsU8.slice();
    const baseScaleSnapshot = baseScene.scaleChar.slice();

    const vol = baseScene.volumes.find((v) => v.tensor.name === tc.selectedName);
    assert.ok(vol, `Expected volume for ${tc.selectedName}`);
    assert.ok(vol.glyphCount > 0, `Expected glyphs for ${tc.selectedName}`);

    const backup = patchBinary3DGlyphSelection({
      colorsU8: baseScene.colorsU8,
      scaleChar: baseScene.scaleChar,
      volume: vol,
      layoutMode: tc.layoutMode,
      glyphMode: tc.glyphMode,
      isModified: tc.modified.has(tc.selectedName),
      blastRadiusCoords: tc.blastRadiusCoords,
    });
    assert.ok(backup);

    assert.equal(baseScene.colorsU8.length, fullScene.colorsU8.length);
    for (let i = 0; i < fullScene.colorsU8.length; i++) {
      assert.ok(
        Math.abs(baseScene.colorsU8[i] - fullScene.colorsU8[i]) <= 1,
        `Color mismatch at ${i} for ${tc.layoutMode}/${tc.glyphMode}: got ${baseScene.colorsU8[i]} vs ${fullScene.colorsU8[i]}`,
      );
    }

    assert.equal(baseScene.scaleChar.length, fullScene.scaleChar.length);
    for (let i = 0; i < fullScene.scaleChar.length; i++) {
      assert.ok(
        Math.abs(baseScene.scaleChar[i] - fullScene.scaleChar[i]) < 1e-5,
        `Scale/char mismatch at ${i} for ${tc.layoutMode}/${tc.glyphMode}: got ${baseScene.scaleChar[i]} vs ${fullScene.scaleChar[i]}`,
      );
    }

    // Restore must recover original base arrays byte-for-byte
    restoreBinary3DGlyphSelection(baseScene.colorsU8, baseScene.scaleChar, backup);
    assert.deepEqual(baseScene.colorsU8, baseColorsSnapshot);
    assert.deepEqual(baseScene.scaleChar, baseScaleSnapshot);
  }
});

test('buildBinary3DSceneData populates layerTag metadata on labels/plates and buildTensorMacroKeyMap groups layers', async () => {
  const model = await loadDemoModel('microllama_gguf');
  const { getResolvedRawBytes, getResolvedFloats } = makeAccessors(model);

  const exploded = buildBinary3DSceneData({
    model,
    selectedTensorName: '',
    modifiedTensorNames: new Set(),
    glyphMode: 'bits',
    layoutMode: 'exploded',
    lodScope: 'all',
    colorMode: 'role',
    colormap: 'cyan_amber',
    highlightSelection: false,
    getResolvedRawBytes,
    getResolvedFloats,
  });

  assert.ok(exploded.plateFrames.length > 0);
  for (const pf of exploded.plateFrames) {
    assert.ok(pf.layerTag.length > 0);
    assert.equal(pf.isHighlight, false);
    assert.equal(pf.accentHex, pf.baseAccentHex);
  }

  const layerLabels = exploded.labels.filter((l) => Boolean(l.layerTag));
  assert.ok(layerLabels.length > 0);
  assert.ok(layerLabels.every((l) => !l.isHighlight));

  const macroMap = buildTensorMacroKeyMap(model);
  assert.equal(macroMap.size, model.tensors.length);
  const blk0Tensors = model.tensors.filter((t) => t.name.startsWith('blk.0.'));
  assert.ok(blk0Tensors.length >= 2);
  const firstKey = macroMap.get(blk0Tensors[0].name);
  assert.ok(firstKey);
  for (const t of blk0Tensors) {
    assert.equal(macroMap.get(t.name), firstKey);
  }
});

test('buildMoE3DSceneData decoupled base + getMoESelectedScaleXZ + buildMoERoutingLines matches full build', async () => {
  const model = await loadDemoModel('qwen4_35b_a3b_nvfp4');
  const arch = extractMoEArchitecture(model)!;
  const modified = new Map<string, MoEExpertStatus>([[makeExpertIdKey(0, 3), 'edited']]);

  for (const layoutMode of ['stack', 'cylinder'] as const) {
    const baseScene = buildMoE3DSceneData(arch, {
      layoutMode,
      colorMode: 'router',
      selectedLayer: -1,
      selectedExpert: -1,
      showRoutingArcs: false,
      modifiedExperts: modified,
    });
    assert.equal(baseScene.routeLinePositions.length, 0);
    assert.equal(baseScene.expertInstanceLookup.size, baseScene.visibleExperts);

    const selLayer = 5;
    const selExpert = arch.layers[selLayer].topKIndices[0] ?? 0;
    const fullScene = buildMoE3DSceneData(arch, {
      layoutMode,
      colorMode: 'router',
      selectedLayer: selLayer,
      selectedExpert: selExpert,
      showRoutingArcs: true,
      modifiedExperts: modified,
    });

    const instIdx = baseScene.expertInstanceLookup.get(makeExpertIdKey(selLayer, selExpert));
    assert.ok(instIdx !== undefined);
    assert.equal(baseScene.layerIndices[instIdx], selLayer);
    assert.equal(baseScene.expertIndices[instIdx], selExpert);

    // Selected scale helper matches full rebuild exactly
    const expectedSelXZ = getMoESelectedScaleXZ(
      layoutMode,
      baseScene.scales[instIdx * 3],
      baseScene.isActiveTopK[instIdx] === 1,
    );
    assert.ok(Math.abs(expectedSelXZ - fullScene.scales[instIdx * 3]) < 1e-5);
    assert.ok(Math.abs(expectedSelXZ - fullScene.scales[instIdx * 3 + 2]) < 1e-5);

    // Routing line helper matches full rebuild exactly
    const routing = buildMoERoutingLines(baseScene, selLayer, selExpert, true);
    assert.deepEqual(routing.positions, fullScene.routeLinePositions);
    assert.deepEqual(routing.colors, fullScene.routeLineColors);
  }
});

test('store getBaseFloats and Scene3DHeightmap terrain effect do not depend on volatile selection state', () => {
  const storeSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/state/useWeightLabStore.ts'), 'utf8');
  const getBaseMatch = storeSrc.match(/const getBaseFloats = useCallback\(([\s\S]*?)\n  \);/);
  assert.ok(getBaseMatch, 'Expected getBaseFloats useCallback in useWeightLabStore.ts');
  assert.ok(
    getBaseMatch[1].includes('selectedTensorNameRef.current'),
    'getBaseFloats should read selectedTensorName from ref',
  );
  const depLine = getBaseMatch[1].slice(getBaseMatch[1].lastIndexOf('['));
  assert.ok(
    !depLine.includes('selectedTensorName'),
    `getBaseFloats dependency array must not include selectedTensorName, got: ${depLine}`,
  );

  const hmSrc = fs.readFileSync(path.resolve(process.cwd(), 'src/components/spatial/Scene3DHeightmap.tsx'), 'utf8');
  const terrainEffectMatch = hmSrc.match(/\/\/ Rebuild heightmap geometry[\s\S]*?\[([^\]]+)\]\);/);
  assert.ok(terrainEffectMatch, 'Expected terrain build useEffect in Scene3DHeightmap.tsx');
  assert.ok(
    !terrainEffectMatch[1].includes('selectedCell'),
    `Scene3DHeightmap terrain effect must not depend on selectedCell, got: [${terrainEffectMatch[1]}]`,
  );
});
