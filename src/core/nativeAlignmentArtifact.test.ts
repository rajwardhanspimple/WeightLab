import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import {
  NATIVE_BASIS_ALIGNMENT_SCHEMA,
  parseNativeBasisAlignmentArtifact,
  type NativeBasisAlignmentArtifact,
} from './nativeAlignmentArtifact';
import { parseSafetensors, serializeSafetensors } from './formatsCodec';
import { extractMoEArchitecture, transplantCrossArchExpert } from './moeEngine';
import {
  checkMoexInjectionCompatibility,
  moexArchiveToUnifiedModel,
  parseMoex,
} from './moexCodec';
import { decodeTensorBytesToFloat32 } from './quantCodecs';
import type { SerializableTensor } from './ggufCodec';

function encodeF32LE(values: number[]): Uint8Array {
  const buf = new Uint8Array(values.length * 4);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < values.length; i++) dv.setFloat32(i * 4, values[i]!, true);
  return buf;
}

function toBase64(bytes: Uint8Array): string {
  return Buffer.from(bytes).toString('base64');
}

function sha256(bytes: Uint8Array): string {
  return createHash('sha256').update(bytes).digest('hex');
}

function buildMoEModel(
  name: string,
  hidden: number,
  intermediate: number,
  gate: number[],
  up: number[],
  down: number[],
) {
  const router = new Array<number>(2 * hidden).fill(0.1);
  // Stacked 2-expert 3D MoE tensors [2, F, H] / [2, H, F] with expert 0 holding our weights
  const zerosG = new Array<number>(intermediate * hidden).fill(0.01);
  const zerosD = new Array<number>(hidden * intermediate).fill(0.01);
  const tensors: SerializableTensor[] = [
    { name: 'model.layers.0.mlp.gate.weight', dtype: 'F32', logicalShape: [2, hidden], rawBytes: encodeF32LE(router) },
    { name: 'model.layers.0.mlp.experts.gate_proj.weight', dtype: 'F32', logicalShape: [2, intermediate, hidden], rawBytes: encodeF32LE([...gate, ...zerosG]) },
    { name: 'model.layers.0.mlp.experts.up_proj.weight', dtype: 'F32', logicalShape: [2, intermediate, hidden], rawBytes: encodeF32LE([...up, ...zerosG]) },
    { name: 'model.layers.0.mlp.experts.down_proj.weight', dtype: 'F32', logicalShape: [2, hidden, intermediate], rawBytes: encodeF32LE([...down, ...zerosD]) },
  ];
  const raw = serializeSafetensors([], tensors);
  return parseSafetensors(raw, name);
}

test('parseNativeBasisAlignmentArtifact rejects malformed schema, bad SHA-256, duplicate neuronMap, and non-finite entries', async () => {
  const matBytes = encodeF32LE([1, 0, 0, 1]);
  const base: NativeBasisAlignmentArtifact = {
    schema: NATIVE_BASIS_ALIGNMENT_SCHEMA,
    mode: 'whitened_ridge',
    basisCorrespondence: 'verified-whitened-ridge',
    calibrated: true,
    srcHidden: 2,
    tgtHidden: 2,
    srcIntermediate: 2,
    tgtIntermediate: 2,
    representation: 'dense',
    rank: 2,
    matrixDtype: 'F32',
    neuronMap: [1, 0],
    operators: {
      inputMapB64: toBase64(matBytes),
      outputMapB64: toBase64(matBytes),
      inputMapSHA256: sha256(matBytes),
      outputMapSHA256: sha256(matBytes),
    },
  };

  const ok = await parseNativeBasisAlignmentArtifact(base);
  assert.equal(ok.srcHidden, 2);
  assert.deepEqual(Array.from(ok.neuronMap), [1, 0]);

  await assert.rejects(
    () => parseNativeBasisAlignmentArtifact({ ...base, schema: 'wrong/1' as unknown as typeof NATIVE_BASIS_ALIGNMENT_SCHEMA }),
    /Unsupported native alignment artifact schema/,
  );

  await assert.rejects(
    () => parseNativeBasisAlignmentArtifact({
      ...base,
      operators: { ...base.operators, inputMapSHA256: '0'.repeat(64) },
    }),
    /SHA-256 mismatch/,
  );

  await assert.rejects(
    () => parseNativeBasisAlignmentArtifact({ ...base, neuronMap: [0, 0] }),
    /duplicate source neuron/,
  );

  const nanBytes = encodeF32LE([1, Number.NaN, 0, 1]);
  await assert.rejects(
    () => parseNativeBasisAlignmentArtifact({
      ...base,
      operators: {
        ...base.operators,
        inputMapB64: toBase64(nanBytes),
        inputMapSHA256: sha256(nanBytes),
      },
    }),
    /non-finite/,
  );
});

test('transplantCrossArchExpert requires artifact for native_basis_alignment and applies dense/low_rank artifacts accurately', async () => {
  // Donor [H=4, F=3], Target [H=2, F=2]
  const srcGate = [
    1, 2, 3, 4,
    5, 6, 7, 8,
    -1, 0.5, -2, 1.5,
  ];
  const srcUp = [
    0.5, -1, 2, 0.25,
    1, 1, -1, 0.5,
    2, -0.5, 1, -1,
  ];
  // srcDown [4 x 3]
  const srcDown = [
    1, 0, -1,
    2, 1, 0.5,
    -1, 2, 1,
    0.5, -0.5, 2,
  ];
  const tgtGate = [0, 0, 0, 0];
  const tgtUp = [0, 0, 0, 0];
  const tgtDown = [0, 0, 0, 0];

  const donorModel = buildMoEModel('donor.safetensors', 4, 3, srcGate, srcUp, srcDown);
  const targetModel = buildMoEModel('target.safetensors', 2, 2, tgtGate, tgtUp, tgtDown);
  const targetMoe = extractMoEArchitecture(targetModel)!;
  assert.ok(targetMoe && targetMoe.layers.length === 1);

  await assert.rejects(
    () => transplantCrossArchExpert({
      donorModel,
      donorLayerIndex: 0,
      donorSlotIndex: 0,
      targetLayer: targetMoe.layers[0]!,
      targetExpertIndex: 0,
      alignmentMethod: 'native_basis_alignment',
      blendAlpha: 1.0,
      rmsEnergyMatch: false,
    }),
    /requires a precomputed nativeAlignmentArtifact/,
  );

  // Dense operator P [4 x 2]: selects coordinates 1 and 3
  const P = [
    0, 0,
    1, 0,
    0, 0,
    0, 1,
  ];
  const pBytes = encodeF32LE(P);
  const denseArtifact: NativeBasisAlignmentArtifact = {
    schema: NATIVE_BASIS_ALIGNMENT_SCHEMA,
    mode: 'whitened_ridge',
    basisCorrespondence: 'verified-whitened-ridge',
    calibrated: true,
    srcHidden: 4,
    tgtHidden: 2,
    srcIntermediate: 3,
    tgtIntermediate: 2,
    representation: 'dense',
    rank: 2,
    matrixDtype: 'F32',
    neuronMap: [2, 0], // target neuron 0 <- source neuron 2; target neuron 1 <- source neuron 0
    operators: {
      inputMapB64: toBase64(pBytes),
      outputMapB64: toBase64(pBytes),
      inputMapSHA256: sha256(pBytes),
      outputMapSHA256: sha256(pBytes),
    },
  };

  const res = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer: targetMoe.layers[0]!,
    targetExpertIndex: 0,
    alignmentMethod: 'native_basis_alignment',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
    nativeAlignmentArtifact: denseArtifact,
  });

  const outGate = decodeTensorBytesToFloat32(res.nextProjectionBytes.gate!, 'F32', 4);
  const outUp = decodeTensorBytesToFloat32(res.nextProjectionBytes.up!, 'F32', 4);
  const outDown = decodeTensorBytesToFloat32(res.nextProjectionBytes.down!, 'F32', 4);

  // neuron 0 <- src neuron 2 cols [1, 3] => [0.5, 1.5]; neuron 1 <- src neuron 0 cols [1, 3] => [2, 4]
  assert.deepEqual(Array.from(outGate), [0.5, 1.5, 2, 4]);
  assert.deepEqual(Array.from(outUp), [-0.5, -1, -1, 0.25]);
  // outDown [2 x 2]: row 0 = srcDown row 1 cols [2, 0] = [0.5, 2]; row 1 = srcDown row 3 cols [2, 0] = [2, 0.5]
  assert.deepEqual(Array.from(outDown), [0.5, 2, 2, 0.5]);
  assert.ok(res.bridgeLabel.includes('verified-whitened-ridge'));
});

test('End-to-end native C++ -> browser workbench artifact parity within float32 tolerance', async (t) => {
  const nativeBin = resolve(process.cwd(), 'build-native/weightlab-studio');
  if (!existsSync(nativeBin)) {
    t.skip('Native binary build-native/weightlab-studio not built in this environment');
    return;
  }

  const workDir = mkdtempSync(join(tmpdir(), 'weightlab-native-align-parity-'));
  try {
    const Hsrc = 16;
    const Fsrc = 6;
    const Htgt = 8;
    const Ftgt = 4;

    // Orthogonal rotation Q [16 x 8]
    const Q: number[][] = Array.from({ length: Hsrc }, () => new Array<number>(Htgt).fill(0));
    for (let j = 0; j < Htgt; j++) {
      const ang = (j + 1) * 0.43;
      Q[2 * j]![j] = Math.cos(ang);
      Q[2 * j + 1]![j] = Math.sin(ang);
    }

    const tgtGate: number[] = [];
    const tgtUp: number[] = [];
    const tgtDown: number[] = new Array<number>(Htgt * Ftgt).fill(0);
    for (let i = 0; i < Ftgt; i++) {
      for (let j = 0; j < Htgt; j++) {
        tgtGate.push(Math.sin(((i + 1) * 5 + j * 3) * 0.37) * 0.6);
        tgtUp.push(Math.cos(((i + 2) * 7 + j * 2) * 0.29) * 0.6);
        tgtDown[j * Ftgt + i] = Math.sin(((i + 3) * 4 + j * 5) * 0.31) * 0.5;
      }
    }

    const srcGate = new Array<number>(Fsrc * Hsrc).fill(0);
    const srcUp = new Array<number>(Fsrc * Hsrc).fill(0);
    const srcDown = new Array<number>(Hsrc * Fsrc).fill(0);
    const perm = [4, 1, 5, 2];
    for (let k = 0; k < Ftgt; k++) {
      const sk = perm[k]!;
      for (let s = 0; s < Hsrc; s++) {
        let g = 0;
        let u = 0;
        let d = 0;
        for (let j = 0; j < Htgt; j++) {
          const q = Q[s]![j]!;
          g += tgtGate[k * Htgt + j]! * q;
          u += tgtUp[k * Htgt + j]! * q;
          d += q * tgtDown[j * Ftgt + k]!;
        }
        srcGate[sk * Hsrc + s] = g;
        srcUp[sk * Hsrc + s] = u;
        srcDown[s * Fsrc + sk] = d;
      }
    }

    // Write standalone source & target expert SafeTensors for native CLI
    const srcPath = join(workDir, 'src.safetensors');
    const tgtPath = join(workDir, 'tgt.safetensors');
    writeFileSync(srcPath, serializeSafetensors([], [
      { name: 'gate.weight', dtype: 'F32', logicalShape: [Fsrc, Hsrc], rawBytes: encodeF32LE(srcGate) },
      { name: 'up.weight', dtype: 'F32', logicalShape: [Fsrc, Hsrc], rawBytes: encodeF32LE(srcUp) },
      { name: 'down.weight', dtype: 'F32', logicalShape: [Hsrc, Fsrc], rawBytes: encodeF32LE(srcDown) },
    ]));
    writeFileSync(tgtPath, serializeSafetensors([], [
      { name: 'gate.weight', dtype: 'F32', logicalShape: [Ftgt, Htgt], rawBytes: encodeF32LE(tgtGate) },
      { name: 'up.weight', dtype: 'F32', logicalShape: [Ftgt, Htgt], rawBytes: encodeF32LE(tgtUp) },
      { name: 'down.weight', dtype: 'F32', logicalShape: [Htgt, Ftgt], rawBytes: encodeF32LE(tgtDown) },
    ]));

    // Write full-rank paired activations JSON
    const srcActs: number[][] = [];
    const tgtActs: number[][] = [];
    for (let n = 0; n < 24; n++) {
      const xt: number[] = [];
      for (let j = 0; j < Htgt; j++) {
        xt.push(Math.sin(((n + 1) * (j + 1) * 7 + n * 3 + j * 13) * 0.23) + 0.3 * Math.cos(((n + 2) * (j + 3)) * 0.41));
      }
      const xs = new Array<number>(Hsrc).fill(0);
      for (let s = 0; s < Hsrc; s++) {
        let sum = 0;
        for (let j = 0; j < Htgt; j++) sum += Q[s]![j]! * xt[j]!;
        xs[s] = sum;
      }
      tgtActs.push(xt);
      srcActs.push(xs);
    }
    const actPath = join(workDir, 'activations.json');
    writeFileSync(actPath, JSON.stringify({ src: srcActs, tgt: tgtActs, probes: tgtActs.slice(0, 6) }));

    const outExpertPath = join(workDir, 'aligned-native.safetensors');
    const outArtifactPath = join(workDir, 'aligned-artifact.json');
    const receiptRaw = execFileSync(nativeBin, [
      '--align-expert',
      srcPath,
      tgtPath,
      outExpertPath,
      outArtifactPath,
      '--mode', 'whitened-ridge',
      '--activations', actPath,
      '--lambda', '1e-6',
      '--dtype', 'F32',
    ], { encoding: 'utf8', env: { ...process.env, QT_QPA_PLATFORM: 'offscreen' } });
    const receipt = JSON.parse(receiptRaw);
    assert.equal(receipt.schema, 'weightlab.align-expert-receipt/1');
    assert.equal(receipt.calibrated, true);
    assert.equal(receipt.basisCorrespondence, 'verified-whitened-ridge');
    assert.equal(receipt.ridge.whitened, true);
    assert.equal(receipt.ridge.whiteningMethod, 'diagonal_rms');
    assert.ok(receipt.verification.alignedRelativeL2 < 1e-3);

    // Also verify native MOEX v7 export + --inspect readback contract via CLI
    const outMoexPath = join(workDir, 'aligned-native.moex');
    const outMoexArtifactPath = join(workDir, 'aligned-moex-artifact.json');
    const moexReceiptRaw = execFileSync(nativeBin, [
      '--align-expert',
      srcPath,
      tgtPath,
      outMoexPath,
      outMoexArtifactPath,
      '--mode', 'whitened-ridge',
      '--activations', actPath,
      '--lambda', '1e-6',
      '--dtype', 'F32',
    ], { encoding: 'utf8', env: { ...process.env, QT_QPA_PLATFORM: 'offscreen' } });
    const moexReceipt = JSON.parse(moexReceiptRaw);
    assert.equal(moexReceipt.exportedTarget.format, 'MOEX v7');
    const inspectMoexRaw = execFileSync(nativeBin, ['--inspect', outMoexPath, 'gate.weight'], {
      encoding: 'utf8',
      env: { ...process.env, QT_QPA_PLATFORM: 'offscreen' },
    });
    const inspectMoex = JSON.parse(inspectMoexRaw);
    assert.equal(inspectMoex.format, 'MOEX v7');
    assert.equal(inspectMoex.tensorCount, 3);

    // Load native-exported F32 expert weights
    const nativeAligned = parseSafetensors(readFileSync(outExpertPath), outExpertPath);
    const nativeGate = decodeTensorBytesToFloat32(nativeAligned.tensors.find((x) => x.name === 'gate.weight')!.rawBytes!, 'F32', Ftgt * Htgt);
    const nativeUp = decodeTensorBytesToFloat32(nativeAligned.tensors.find((x) => x.name === 'up.weight')!.rawBytes!, 'F32', Ftgt * Htgt);
    const nativeDown = decodeTensorBytesToFloat32(nativeAligned.tensors.find((x) => x.name === 'down.weight')!.rawBytes!, 'F32', Htgt * Ftgt);

    // Import the exact native artifact JSON into browser transplantCrossArchExpert
    const artifactJson = readFileSync(outArtifactPath, 'utf8');
    const donorModel = buildMoEModel('donor.safetensors', Hsrc, Fsrc, srcGate, srcUp, srcDown);
    const targetModel = buildMoEModel('target.safetensors', Htgt, Ftgt, tgtGate, tgtUp, tgtDown);
    const targetMoe = extractMoEArchitecture(targetModel)!;

    const browserRes = await transplantCrossArchExpert({
      donorModel,
      donorLayerIndex: 0,
      donorSlotIndex: 0,
      targetLayer: targetMoe.layers[0]!,
      targetExpertIndex: 0,
      alignmentMethod: 'native_basis_alignment',
      blendAlpha: 1.0,
      rmsEnergyMatch: false,
      nativeAlignmentArtifact: artifactJson,
    });

    const browserGate = decodeTensorBytesToFloat32(browserRes.nextProjectionBytes.gate!, 'F32', Ftgt * Htgt);
    const browserUp = decodeTensorBytesToFloat32(browserRes.nextProjectionBytes.up!, 'F32', Ftgt * Htgt);
    const browserDown = decodeTensorBytesToFloat32(browserRes.nextProjectionBytes.down!, 'F32', Htgt * Ftgt);

    const maxDiff = (a: Float32Array, b: Float32Array): number => {
      assert.equal(a.length, b.length);
      let m = 0;
      for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!));
      return m;
    };

    assert.ok(maxDiff(browserGate, nativeGate) < 1e-5, `gate maxDiff=${maxDiff(browserGate, nativeGate)}`);
    assert.ok(maxDiff(browserUp, nativeUp) < 1e-5, `up maxDiff=${maxDiff(browserUp, nativeUp)}`);
    assert.ok(maxDiff(browserDown, nativeDown) < 1e-5, `down maxDiff=${maxDiff(browserDown, nativeDown)}`);

    // Also verify low-rank weight-svd artifact parity
    const outSvdExpert = join(workDir, 'aligned-svd.safetensors');
    const outSvdArtifact = join(workDir, 'aligned-svd.json');
    execFileSync(nativeBin, [
      '--align-expert',
      srcPath,
      tgtPath,
      outSvdExpert,
      outSvdArtifact,
      '--mode', 'weight-svd',
      '--max-rank', '6',
      '--dtype', 'F32',
    ], { encoding: 'utf8', env: { ...process.env, QT_QPA_PLATFORM: 'offscreen' } });

    const svdAligned = parseSafetensors(readFileSync(outSvdExpert), outSvdExpert);
    const svdNativeGate = decodeTensorBytesToFloat32(svdAligned.tensors.find((x) => x.name === 'gate.weight')!.rawBytes!, 'F32', Ftgt * Htgt);
    const svdBrowserRes = await transplantCrossArchExpert({
      donorModel,
      donorLayerIndex: 0,
      donorSlotIndex: 0,
      targetLayer: targetMoe.layers[0]!,
      targetExpertIndex: 0,
      alignmentMethod: 'native_basis_alignment',
      blendAlpha: 1.0,
      rmsEnergyMatch: false,
      nativeAlignmentArtifact: readFileSync(outSvdArtifact, 'utf8'),
    });
    const svdBrowserGate = decodeTensorBytesToFloat32(svdBrowserRes.nextProjectionBytes.gate!, 'F32', Ftgt * Htgt);
    assert.ok(maxDiff(svdBrowserGate, svdNativeGate) < 1e-5, `svd gate maxDiff=${maxDiff(svdBrowserGate, svdNativeGate)}`);

    // Verify native MOEX v7 read-only alignment in browser moexCodec.ts (v2-v7 read-only, staging blocked)
    const moexBytes = new Uint8Array(readFileSync(outMoexPath));
    const parsedMoexV7 = await parseMoex(moexBytes, 'aligned-native.moex');
    assert.equal(parsedMoexV7.majorVersion, 7);
    assert.equal(parsedMoexV7.readOnly, true);
    assert.equal(parsedMoexV7.canStage, false);
    assert.equal(parsedMoexV7.nativeFormat?.version, 7);
    assert.equal(parsedMoexV7.nativeFormat?.schema, 'weightlab.moex/7');
    assert.equal(parsedMoexV7.nativeFormat?.readOnly, true);
    assert.equal(parsedMoexV7.verification.valid, true);
    assert.equal(parsedMoexV7.verification.bitExactVerified, true);
    const moexModelV7 = moexArchiveToUnifiedModel(parsedMoexV7);
    assert.equal(moexModelV7.isReadOnly, true);
    assert.equal(moexModelV7.tensors.length, 3);
    const moexCompat = checkMoexInjectionCompatibility(
      parsedMoexV7,
      parsedMoexV7.manifest.experts[0]!,
      targetMoe,
      0,
    );
    assert.equal(moexCompat.bitExactPossible, false);
    assert.equal(moexCompat.mode, 'incompatible');
    assert.match(moexCompat.reason, /read-only|canStage: false/i);

    // Verify MOEX v8+ is rejected
    const v8Bytes = new Uint8Array(moexBytes);
    v8Bytes[4] = 8;
    await assert.rejects(() => parseMoex(v8Bytes, 'unsupported-v8.moex'), /Unsupported \.moex specification version 8/);
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
});

test('parseNativeBasisAlignmentArtifact and applyNativeBasisAlignmentToExpert support asymmetric outputRank=6, inputRank=4 without signal truncation', async () => {
  const Hsrc = 8;
  const Htgt = 8;
  const Fsrc = 4;
  const Ftgt = 4;
  const outRank = 6;
  const inRank = 4;

  // Build exact asymmetric low-rank factors:
  // inputMap  = inputLeft  [8 x 4] * inputRight^T  [4 x 8] -> identity on coordinates 0..3
  // outputMap = outputLeft [8 x 6] * outputRight^T [6 x 8] -> identity on coordinates 0..5
  const inLeft = new Array<number>(Hsrc * inRank).fill(0);
  const inRight = new Array<number>(Htgt * inRank).fill(0);
  for (let r = 0; r < inRank; r++) {
    inLeft[r * inRank + r] = 1;
    inRight[r * inRank + r] = 1;
  }
  const outLeft = new Array<number>(Hsrc * outRank).fill(0);
  const outRight = new Array<number>(Htgt * outRank).fill(0);
  for (let r = 0; r < outRank; r++) {
    outLeft[r * outRank + r] = 1;
    outRight[r * outRank + r] = 1;
  }

  const inLeftBytes = encodeF32LE(inLeft);
  const inRightBytes = encodeF32LE(inRight);
  const outLeftBytes = encodeF32LE(outLeft);
  const outRightBytes = encodeF32LE(outRight);

  const asymArtifact: NativeBasisAlignmentArtifact = {
    schema: NATIVE_BASIS_ALIGNMENT_SCHEMA,
    mode: 'whitened_ridge',
    basisCorrespondence: 'verified-tikhonov-ridge',
    calibrated: true,
    srcHidden: Hsrc,
    tgtHidden: Htgt,
    srcIntermediate: Fsrc,
    tgtIntermediate: Ftgt,
    representation: 'low_rank',
    rank: Math.min(outRank, inRank),
    outputRank: outRank,
    inputRank: inRank,
    matrixDtype: 'F32',
    neuronMap: [0, 1, 2, 3],
    operators: {
      inputLeftB64: toBase64(inLeftBytes),
      inputRightB64: toBase64(inRightBytes),
      outputLeftB64: toBase64(outLeftBytes),
      outputRightB64: toBase64(outRightBytes),
      inputLeftSHA256: sha256(inLeftBytes),
      inputRightSHA256: sha256(inRightBytes),
      outputLeftSHA256: sha256(outLeftBytes),
      outputRightSHA256: sha256(outRightBytes),
    },
  };

  const parsed = await parseNativeBasisAlignmentArtifact(JSON.stringify(asymArtifact));
  assert.equal(parsed.rank, 4);
  assert.equal(parsed.outputRank, 6);
  assert.equal(parsed.inputRank, 4);

  // Source weights with distinct non-zero signal on coordinates 0..7
  const srcGate = new Array<number>(Fsrc * Hsrc).fill(0);
  const srcUp = new Array<number>(Fsrc * Hsrc).fill(0);
  const srcDown = new Array<number>(Hsrc * Fsrc).fill(0);
  for (let f = 0; f < Fsrc; f++) {
    for (let h = 0; h < Hsrc; h++) {
      srcGate[f * Hsrc + h] = (f + 1) * 10 + (h + 1);
      srcUp[f * Hsrc + h] = -((f + 1) * 10 + (h + 1));
      srcDown[h * Fsrc + f] = (h + 1) * 100 + (f + 1);
    }
  }
  const zeros = new Array<number>(Ftgt * Htgt).fill(0);
  const donorModel = buildMoEModel('asym-donor.safetensors', Hsrc, Fsrc, srcGate, srcUp, srcDown);
  const targetModel = buildMoEModel('asym-target.safetensors', Htgt, Ftgt, zeros, zeros, zeros);
  const targetMoe = extractMoEArchitecture(targetModel)!;

  const res = await transplantCrossArchExpert({
    donorModel,
    donorLayerIndex: 0,
    donorSlotIndex: 0,
    targetLayer: targetMoe.layers[0]!,
    targetExpertIndex: 0,
    alignmentMethod: 'native_basis_alignment',
    blendAlpha: 1.0,
    rmsEnergyMatch: false,
    nativeAlignmentArtifact: parsed,
  });

  const outGate = decodeTensorBytesToFloat32(res.nextProjectionBytes.gate!, 'F32', Ftgt * Htgt);
  const outDown = decodeTensorBytesToFloat32(res.nextProjectionBytes.down!, 'F32', Htgt * Ftgt);

  // inputRank = 4 -> gate preserves coordinates 0..3 and zeros 4..7
  assert.deepEqual(Array.from(outGate.slice(0, 8)), [11, 12, 13, 14, 0, 0, 0, 0]);
  // outputRank = 6 -> down preserves rows 0..5 (including rows 4 and 5, ZERO truncation!) and zeros rows 6..7
  assert.equal(outDown[4 * Ftgt + 0], 501);
  assert.equal(outDown[5 * Ftgt + 0], 601);
  assert.equal(outDown[6 * Ftgt + 0], 0);
  assert.equal(outDown[7 * Ftgt + 0], 0);

  // Reject mismatched outputRank byte lengths
  await assert.rejects(
    () => parseNativeBasisAlignmentArtifact({ ...asymArtifact, outputRank: 5 }),
    /outputLeft byte length/,
  );

  // Backward compatibility: omitting outputRank/inputRank falls back to rank
  const legacySymArtifact: NativeBasisAlignmentArtifact = {
    ...asymArtifact,
    outputRank: undefined,
    inputRank: undefined,
    rank: inRank,
    operators: {
      inputLeftB64: toBase64(inLeftBytes),
      inputRightB64: toBase64(inRightBytes),
      outputLeftB64: toBase64(inLeftBytes),
      outputRightB64: toBase64(inRightBytes),
      inputLeftSHA256: sha256(inLeftBytes),
      inputRightSHA256: sha256(inRightBytes),
      outputLeftSHA256: sha256(inLeftBytes),
      outputRightSHA256: sha256(inRightBytes),
    },
  };
  const parsedLegacy = await parseNativeBasisAlignmentArtifact(legacySymArtifact);
  assert.equal(parsedLegacy.rank, 4);
  assert.equal(parsedLegacy.outputRank, 4);
  assert.equal(parsedLegacy.inputRank, 4);
});

test('Browser UI and store wire native_basis_alignment bridge and weightlab.basis-alignment/1 import handler', async () => {
  const workspaceSrc = readFileSync(resolve(process.cwd(), 'src/components/MoEWorkspace.tsx'), 'utf8');
  const strategySrc = readFileSync(resolve(process.cwd(), 'src/components/MoEStrategyPanel.tsx'), 'utf8');
  const storeSrc = readFileSync(resolve(process.cwd(), 'src/state/useWeightLabStore.ts'), 'utf8');

  assert.match(workspaceSrc, /id:\s*'native_basis_alignment'/);
  assert.match(workspaceSrc, /native-alignment-artifact-panel/);
  assert.match(workspaceSrc, /importNativeAlignmentArtifactFile/);
  assert.match(strategySrc, /id:\s*'native_basis_alignment'/);
  assert.match(storeSrc, /parseNativeBasisAlignmentArtifact/);
  assert.match(storeSrc, /importNativeAlignmentArtifactFile/);
  assert.match(storeSrc, /importNativeAlignmentArtifactJson/);

  // Render MoEStrategyPanel with a parsed asymmetric artifact and verify native_basis_alignment option renders
  const React = await import('react');
  const { renderToStaticMarkup } = await import('react-dom/server');
  const { MoEStrategyPanel } = await import('../components/MoEStrategyPanel');
  const targetModel = buildMoEModel(
    'ui-target.safetensors',
    8,
    4,
    new Array<number>(32).fill(0.1),
    new Array<number>(32).fill(0.1),
    new Array<number>(32).fill(0.1),
  );
  const moeArch = extractMoEArchitecture(targetModel)!;
  const matBytes = encodeF32LE(new Array<number>(64).fill(0.25));
  const parsedArt = await parseNativeBasisAlignmentArtifact({
    schema: NATIVE_BASIS_ALIGNMENT_SCHEMA,
    mode: 'whitened_ridge',
    basisCorrespondence: 'verified-whitened-ridge',
    calibrated: true,
    srcHidden: 8,
    tgtHidden: 8,
    srcIntermediate: 4,
    tgtIntermediate: 4,
    representation: 'dense',
    rank: 4,
    outputRank: 6,
    inputRank: 4,
    matrixDtype: 'F32',
    neuronMap: [0, 1, 2, 3],
    operators: {
      inputMapB64: toBase64(matBytes),
      outputMapB64: toBase64(matBytes),
      inputMapSHA256: sha256(matBytes),
      outputMapSHA256: sha256(matBytes),
    },
  });
  const html = renderToStaticMarkup(
    React.createElement(MoEStrategyPanel, {
      moeArchitecture: moeArch,
      moeHealthReport: null,
      selectedLayer: 0,
      selectedExpert: 0,
      editRevision: 0,
      isReadOnly: false,
      busyLabel: null,
      nativeAlignmentArtifact: { fileName: 'asym-align.json', parsed: parsedArt },
      onSelectExpert: () => {},
      buildMoeLayerAlignmentMap: async () => null,
      evaluateMoeAlignedLayerExperts: async () => [],
      onExecuteStrategy: async () => {},
    }),
  );
  assert.match(html, /value="native_basis_alignment"/);
  assert.match(html, /Native Basis Alignment \(weightlab\.basis-alignment\/1\)/);
});
