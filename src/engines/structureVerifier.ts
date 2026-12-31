import { extractMoEArchitecture, type MoEArchitectureInfo, type MoELayerRecord } from './moe/moeEngine';
import { getDtypeSpecForName } from '../core/formats/quantCodecs';
import type { TensorRecord, UnifiedModel } from '../core/types';

export interface StructureCheck {
  id: string;
  label: string;
  severity: 'error' | 'warn' | 'info';
  passed: boolean;
  detail: string;
}

export interface StructureReport {
  ok: boolean;
  checks: StructureCheck[];
  expertsPerLayer: number;
  layerCount: number;
}

type Severity = StructureCheck['severity'];
type ProjectionKey = 'gate' | 'up' | 'down';
const PROJECTIONS: ProjectionKey[] = ['gate', 'up', 'down'];

interface Issue {
  severity: Exclude<Severity, 'info'>;
  message: string;
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function fmtShape(shape: readonly number[]): string {
  return `[${shape.join(',')}]`;
}

function fmtExamples(examples: string[], cap = 5): string {
  const shown = examples.slice(0, cap).join('; ');
  return examples.length > cap ? `${shown}; … (+${examples.length - cap} more)` : shown;
}

function shapesEqual(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/**
 * Severity on a check is the highest severity among its issues; a passing check
 * carries the check's nominal severity (the severity it *would* fail at).
 * `ok` only counts failed error-severity checks, so a passing nominal-error
 * check (or failing warn check) never flips `ok` by itself.
 */
function makeCheck(
  id: string,
  label: string,
  nominalSeverity: Severity,
  issues: Issue[],
  passDetail: string,
): StructureCheck {
  if (issues.length === 0) {
    return { id, label, severity: nominalSeverity, passed: true, detail: passDetail };
  }
  const severity: Severity = issues.some((i) => i.severity === 'error')
    ? 'error'
    : issues.some((i) => i.severity === 'warn')
      ? 'warn'
      : 'info';
  return {
    id,
    label,
    severity,
    passed: false,
    detail: issues.map((i) => i.message).join('; '),
  };
}

function runCheck(id: string, label: string, fn: () => StructureCheck): StructureCheck {
  try {
    return fn();
  } catch (err) {
    return {
      id,
      label,
      severity: 'error',
      passed: false,
      detail: `${label} check threw: ${errorMessage(err)}`,
    };
  }
}

function packedTensor(layer: MoELayerRecord, proj: ProjectionKey): TensorRecord | undefined {
  return proj === 'gate' ? layer.gateTensor : proj === 'up' ? layer.upTensor : layer.downTensor;
}

function splitMap(layer: MoELayerRecord, proj: ProjectionKey): Map<number, TensorRecord> | undefined {
  return proj === 'gate'
    ? layer.perExpertGateTensors
    : proj === 'up'
      ? layer.perExpertUpTensors
      : layer.perExpertDownTensors;
}

function representativeTensor(layer: MoELayerRecord, proj: ProjectionKey): TensorRecord | undefined {
  const packed = packedTensor(layer, proj);
  if (packed) return packed;
  const split = splitMap(layer, proj);
  if (!split || split.size === 0) return undefined;
  const firstIndex = Math.min(...split.keys());
  return split.get(firstIndex);
}

function archShape(layer: MoELayerRecord, proj: ProjectionKey): [number, number] {
  return proj === 'gate' ? layer.expertGateShape : proj === 'up' ? layer.expertUpShape : layer.expertDownShape;
}

function hasArchShape(layer: MoELayerRecord, proj: ProjectionKey): boolean {
  const s = archShape(layer, proj);
  return Array.isArray(s) && s.length >= 2 && s[0] > 0 && s[1] > 0;
}

/** Last-two-dims slice shape of a (packed or split) projection tensor. */
function sliceShapeOf(tensor: TensorRecord): number[] {
  const shape = tensor.logicalShape ?? [];
  if (shape.length >= 3) return [shape[shape.length - 2], shape[shape.length - 1]];
  if (shape.length === 2) return [shape[0], shape[1]];
  if (shape.length === 1) return [1, shape[0]];
  return [];
}

function projectionPresent(layer: MoELayerRecord, proj: ProjectionKey): boolean {
  return representativeTensor(layer, proj) !== undefined || hasArchShape(layer, proj);
}

/** Effective [rows, cols] slice shape, preferring the tensor itself over the arch cache. */
function effectiveShape(layer: MoELayerRecord, proj: ProjectionKey): number[] | undefined {
  const tensor = representativeTensor(layer, proj);
  if (tensor) {
    const slice = sliceShapeOf(tensor);
    if (slice.length === 2 && slice[0] > 0 && slice[1] > 0) return slice;
  }
  if (hasArchShape(layer, proj)) return [...archShape(layer, proj)];
  if (tensor) return sliceShapeOf(tensor);
  return undefined;
}

function parseLayerFromName(name: string): number | null {
  const m = name.match(/(?:blk|layers?|blocks?)[._-](\d+)/i) ?? name.match(/\.(\d+)\./);
  if (!m) return null;
  const n = Number.parseInt(m[1], 10);
  return Number.isFinite(n) ? n : null;
}

function tensorLayerIndex(tensor: TensorRecord): number | null {
  if (typeof tensor.layerIndex === 'number' && Number.isFinite(tensor.layerIndex)) return tensor.layerIndex;
  return parseLayerFromName(tensor.name);
}

/** Mirrors the scale-sidecar naming in tensorIO.linkPackedFp4Record / moeEngine. */
const SCALE_SUFFIX_RE =
  /(?:\.(?:weight_scale_2|weight_scale_inv|weight_scale|input_scale|scale_inv|scale_2|scale)|_scale_2|_scale_inv|_scale|scale2)$/i;

function isScaleName(name: string): boolean {
  return SCALE_SUFFIX_RE.test(name);
}

function scaleBaseCandidates(scaleName: string): string[] {
  const base = scaleName.replace(SCALE_SUFFIX_RE, '');
  return [base, `${base}.weight`];
}

function hasScaleSidecar(tensor: TensorRecord, names: Set<string>): boolean {
  const base = tensor.name.replace(/\.weight$/i, '');
  const candidates = [
    `${tensor.name}_scale`,
    `${base}.weight_scale`,
    `${base}.weight_scale_inv`,
    `${base}.scale`,
    `${base}.scale_inv`,
    `${tensor.name}_scale_2`,
    `${base}.weight_scale_2`,
    `${base}.scale_2`,
    `${base}.input_scale`,
  ];
  return candidates.some((c) => names.has(c));
}

export function verifyModelStructure(
  model: UnifiedModel,
  arch?: MoEArchitectureInfo | null,
): StructureReport {
  let resolved: MoEArchitectureInfo | null | undefined = arch;
  if (arch === undefined) {
    try {
      resolved = extractMoEArchitecture(model);
    } catch (err) {
      return {
        ok: false,
        expertsPerLayer: 0,
        layerCount: 0,
        checks: [
          {
            id: 'arch-extraction',
            label: 'MoE architecture extraction',
            severity: 'error',
            passed: false,
            detail: `failed to extract MoE architecture: ${errorMessage(err)}`,
          },
        ],
      };
    }
  }

  if (!resolved) {
    const archName = model?.arch ?? 'unknown';
    return {
      ok: true,
      expertsPerLayer: 0,
      layerCount: 0,
      checks: [
        {
          id: 'not-an-moe-model',
          label: 'Not an MoE model',
          severity: 'info',
          passed: true,
          detail: `no MoE architecture detected (arch=${archName}); structure checks skipped for this dense/non-MoE model`,
        },
      ],
    };
  }

  const expertsPerLayer = resolved.expertsPerLayer ?? 0;
  const layers: MoELayerRecord[] = Array.isArray(resolved.layers) ? resolved.layers : [];
  const layerCount = resolved.layerCount ?? layers.length;

  const checkRouterExpertCount = (): StructureCheck => {
    const missing: string[] = [];
    const badShape: string[] = [];
    for (const layer of layers) {
      const router = layer.routerTensor;
      if (!router) {
        missing.push(`layer ${layer.layerIndex}`);
      } else if (!(router.logicalShape ?? []).includes(expertsPerLayer)) {
        badShape.push(
          `layer ${layer.layerIndex} router ${router.name} shape ${fmtShape(router.logicalShape ?? [])} has no dim == ${expertsPerLayer} experts`,
        );
      }
    }
    const issues: Issue[] = [];
    if (missing.length > 0) {
      issues.push({
        severity: 'warn',
        message: `${missing.length}/${layers.length} MoE layers have no router tensor (${fmtExamples(missing)})`,
      });
    }
    if (badShape.length > 0) {
      issues.push({
        severity: 'error',
        message: `${badShape.length} router(s) disagree with expertsPerLayer=${expertsPerLayer}: ${fmtExamples(badShape)}`,
      });
    }
    return makeCheck(
      'router-expert-count',
      'Router expert count',
      'error',
      issues,
      `all ${layers.length} layer router(s) have a dim == ${expertsPerLayer} experts`,
    );
  };

  const checkTopkSane = (): StructureCheck => {
    const issues: Issue[] = [];
    const used = resolved.expertsUsed;
    if (!(used >= 1)) {
      issues.push({ severity: 'error', message: `expertsUsed=${used} is < 1` });
    }
    if (used > expertsPerLayer) {
      issues.push({
        severity: 'error',
        message: `expertsUsed=${used} exceeds expertsPerLayer=${expertsPerLayer}`,
      });
    }
    const badLayers: string[] = [];
    for (const layer of layers) {
      const cap = layer.expertCount ?? expertsPerLayer;
      if (!(layer.expertsUsed >= 1) || layer.expertsUsed > cap) {
        badLayers.push(
          `layer ${layer.layerIndex} expertsUsed=${layer.expertsUsed} outside 1..${cap}`,
        );
      }
    }
    if (badLayers.length > 0) {
      issues.push({
        severity: 'error',
        message: `${badLayers.length} layer(s) with insane top-k: ${fmtExamples(badLayers)}`,
      });
    }
    return makeCheck(
      'topk-sane',
      'Top-k sanity',
      'error',
      issues,
      `expertsUsed=${used} is within 1..${expertsPerLayer} across ${layers.length} layers`,
    );
  };

  const checkProjectionShapeTriple = (): StructureCheck => {
    const missing: string[] = [];
    const mismatched: string[] = [];
    for (const layer of layers) {
      const effective = new Map<ProjectionKey, number[] | undefined>();
      for (const proj of PROJECTIONS) {
        if (!projectionPresent(layer, proj)) {
          missing.push(`layer ${layer.layerIndex} ${proj}`);
        }
        effective.set(proj, effectiveShape(layer, proj));
        const tensor = representativeTensor(layer, proj);
        if (tensor && hasArchShape(layer, proj)) {
          const tensorSlice = sliceShapeOf(tensor);
          const cached = archShape(layer, proj);
          if (
            tensorSlice.length === 2 &&
            tensorSlice[0] > 0 &&
            tensorSlice[1] > 0 &&
            !shapesEqual(tensorSlice, cached)
          ) {
            mismatched.push(
              `layer ${layer.layerIndex} ${proj} arch shape ${fmtShape(cached)} != tensor ${tensor.name} slice ${fmtShape(tensorSlice)}`,
            );
          }
        }
      }
      const gate = effective.get('gate');
      const up = effective.get('up');
      const down = effective.get('down');
      const anchor = gate ?? up;
      const anchorName = gate ? 'gate' : up ? 'up' : null;
      if (gate && up && !shapesEqual(gate, up)) {
        mismatched.push(
          `layer ${layer.layerIndex} gate ${fmtShape(gate)} != up ${fmtShape(up)} (expected equal [ffn,hidden])`,
        );
      }
      if (down && anchor && anchorName) {
        const expectedDown = [anchor[1], anchor[0]];
        if (!shapesEqual(down, expectedDown)) {
          mismatched.push(
            `layer ${layer.layerIndex} down ${fmtShape(down)} != transpose(${anchorName}) ${fmtShape(expectedDown)} (expected [hidden,ffn])`,
          );
        }
      }
    }
    const issues: Issue[] = [];
    if (missing.length > 0) {
      issues.push({
        severity: 'warn',
        message: `${missing.length} missing projection(s): ${fmtExamples(missing)}`,
      });
    }
    if (mismatched.length > 0) {
      issues.push({
        severity: 'error',
        message: `${mismatched.length} projection shape mismatch(es): ${fmtExamples(mismatched)}`,
      });
    }
    return makeCheck(
      'projection-shape-triple',
      'Projection shape triple (gate/up/down)',
      'error',
      issues,
      `gate/up agree on [ffn,hidden] and down is the transpose [hidden,ffn] in all ${layers.length} layers`,
    );
  };

  const checkPackedVsSplit = (): StructureCheck => {
    const mixed: string[] = [];
    const gaps: string[] = [];
    const packedBad: string[] = [];
    for (const layer of layers) {
      const kinds: Record<ProjectionKey, string> = { gate: 'missing', up: 'missing', down: 'missing' };
      for (const proj of PROJECTIONS) {
        if (packedTensor(layer, proj)) kinds[proj] = 'packed';
        else if ((splitMap(layer, proj)?.size ?? 0) > 0) kinds[proj] = 'split';
      }
      const kindValues = Object.values(kinds);
      if (kindValues.includes('packed') && kindValues.includes('split')) {
        mixed.push(
          `layer ${layer.layerIndex} mixes packed/split (gate=${kinds.gate}, up=${kinds.up}, down=${kinds.down})`,
        );
      }
      for (const proj of PROJECTIONS) {
        const packed = packedTensor(layer, proj);
        if (packed) {
          const head = (packed.logicalShape ?? [])[0];
          if (head !== expertsPerLayer) {
            packedBad.push(
              `layer ${layer.layerIndex} ${proj} ${packed.name} packed shape[0]=${head} != expertsPerLayer=${expertsPerLayer}`,
            );
          }
        }
        const split = splitMap(layer, proj);
        if (split && split.size > 0) {
          const indices = [...split.keys()].sort((a, b) => a - b);
          const present = new Set(indices);
          const missingIdx: number[] = [];
          for (let e = 0; e < expertsPerLayer; e++) {
            if (!present.has(e)) missingIdx.push(e);
          }
          const extraIdx = indices.filter((e) => e < 0 || e >= expertsPerLayer);
          if (missingIdx.length > 0 || extraIdx.length > 0 || indices.length !== expertsPerLayer) {
            gaps.push(
              `layer ${layer.layerIndex} ${proj} split experts not contiguous 0..${expertsPerLayer - 1} (have ${indices.length}, missing [${missingIdx.slice(0, 8).join(',')}]${missingIdx.length > 8 ? ',…' : ''}${extraIdx.length ? `, extra [${extraIdx.slice(0, 8).join(',')}]` : ''})`,
            );
          }
        }
      }
    }
    const issues: Issue[] = [];
    if (mixed.length > 0) {
      issues.push({
        severity: 'warn',
        message: `${mixed.length} layer(s) mix packed and split experts: ${fmtExamples(mixed)}`,
      });
    }
    if (gaps.length > 0) {
      issues.push({
        severity: 'error',
        message: `${gaps.length} split projection(s) with expert-index gaps: ${fmtExamples(gaps)}`,
      });
    }
    if (packedBad.length > 0) {
      issues.push({
        severity: 'error',
        message: `${packedBad.length} packed tensor(s) disagree with expertsPerLayer: ${fmtExamples(packedBad)}`,
      });
    }
    return makeCheck(
      'packed-vs-split',
      'Packed vs split experts',
      'error',
      issues,
      `no layer mixes packed/split projections; packed shape[0] and split indices align with ${expertsPerLayer} experts/layer`,
    );
  };

  const checkSharedExpertSidecars = (): StructureCheck => {
    const shared = (model.tensors ?? []).filter((t) => /shared_experts|shared_expert|shexp/i.test(t.name));
    const byLayer = new Map<string, string[]>();
    for (const t of shared) {
      const key = String(tensorLayerIndex(t) ?? 'global');
      const list = byLayer.get(key) ?? [];
      list.push(t.name);
      byLayer.set(key, list);
    }
    const unpaired: string[] = [];
    for (const [key, names] of byLayer) {
      const has = (re: RegExp) => names.some((n) => re.test(n));
      const hasGate = has(/gate|w1/i);
      if (hasGate) {
        const missingParts: string[] = [];
        if (!has(/up|w3/i)) missingParts.push('up');
        if (!has(/down|w2/i)) missingParts.push('down');
        if (missingParts.length > 0) {
          unpaired.push(
            `${key === 'global' ? 'global' : `layer ${key}`} shared gate without ${missingParts.join('/')} pair`,
          );
        }
      }
    }
    const issues: Issue[] = [];
    if (unpaired.length > 0) {
      issues.push({
        severity: 'warn',
        message: `${unpaired.length} unpaired shared-expert gate(s): ${fmtExamples(unpaired)}`,
      });
    }
    return makeCheck(
      'shared-expert-sidecars',
      'Shared-expert sidecars',
      'info',
      issues,
      `${shared.length} shared-expert tensor(s) found by name (shared_experts|shared_expert|shexp); gates paired with up/down where present`,
    );
  };

  const checkRouterBias = (): StructureCheck => {
    const archName = model?.arch || resolved.arch || '';
    if (!/deepseek|qwen/i.test(archName)) {
      return makeCheck(
        'router-bias',
        'Router correction bias',
        'warn',
        [],
        `not applicable: arch=${archName || 'unknown'} is not deepseek/qwen-like, no e_score_correction_bias expected`,
      );
    }
    const biasLayers = new Set<number>();
    let anyBias = false;
    for (const t of model.tensors ?? []) {
      if (/e_score_correction_bias|exp_probs_b/i.test(t.name)) {
        anyBias = true;
        const li = tensorLayerIndex(t);
        if (li !== null) biasLayers.add(li);
      }
    }
    const missingLayers = layers
      .map((l) => l.layerIndex)
      .filter((li) => !biasLayers.has(li))
      .map((li) => `layer ${li}`);
    const issues: Issue[] = [];
    if (missingLayers.length > 0) {
      issues.push({
        severity: 'warn',
        message: `${missingLayers.length}/${layers.length} layers of ${archName} have no e_score_correction_bias/exp_probs_b router-bias tensor (${fmtExamples(missingLayers)})`,
      });
    }
    return makeCheck(
      'router-bias',
      'Router correction bias',
      'warn',
      issues,
      anyBias
        ? `e_score_correction_bias/exp_probs_b present for all ${layers.length} layers of ${archName}`
        : `arch=${archName} does not expect a router bias; ${layers.length} layers checked`,
    );
  };

  const checkScaleSidecars = (): StructureCheck => {
    const tensors = model.tensors ?? [];
    const names = new Set(tensors.map((t) => t.name));
    const scaleTensors = tensors.filter((t) => isScaleName(t.name));
    const u8Weights = tensors.filter(
      (t) =>
        t.dtype?.toUpperCase() === 'U8' &&
        !isScaleName(t.name) &&
        /weight|proj|gate|down|exps|w1|w2|w3|ffn|expert|mlp/i.test(t.name),
    );
    const missingSidecar = u8Weights
      .filter((t) => !hasScaleSidecar(t, names))
      .map((t) => t.name);
    const orphans = scaleTensors
      .filter((t) => !scaleBaseCandidates(t.name).some((base) => names.has(base)))
      .map((t) => t.name);
    const issues: Issue[] = [];
    if (missingSidecar.length > 0) {
      issues.push({
        severity: 'warn',
        message: `${missingSidecar.length} U8 weight-like tensor(s) have no scale sidecar in model: ${fmtExamples(missingSidecar)}`,
      });
    }
    if (orphans.length > 0) {
      issues.push({
        severity: 'warn',
        message: `${orphans.length} orphan scale tensor(s) whose base weight is missing: ${fmtExamples(orphans)}`,
      });
    }
    return makeCheck(
      'scale-sidecars',
      'Quantization scale sidecars',
      'warn',
      issues,
      `${u8Weights.length} U8 weight-like tensor(s), ${scaleTensors.length} scale sidecar(s); no missing or orphan scale sidecars`,
    );
  };

  const checkDtypeConsistency = (): StructureCheck => {
    const mixed: string[] = [];
    const routerBlocked: string[] = [];
    for (const layer of layers) {
      const dtypes = new Map<ProjectionKey, string>();
      for (const proj of PROJECTIONS) {
        const tensor = representativeTensor(layer, proj);
        if (tensor?.dtype) dtypes.set(proj, tensor.dtype);
      }
      if (new Set(dtypes.values()).size > 1) {
        mixed.push(
          `layer ${layer.layerIndex} projection dtypes differ (gate=${dtypes.get('gate') ?? '∅'}, up=${dtypes.get('up') ?? '∅'}, down=${dtypes.get('down') ?? '∅'})`,
        );
      }
      const router = layer.routerTensor;
      if (router?.dtype) {
        const spec = getDtypeSpecForName(router.dtype);
        if (spec.blockElements > 1) {
          routerBlocked.push(
            `layer ${layer.layerIndex} router ${router.name} dtype=${router.dtype} is block-quantized (blockElements=${spec.blockElements})`,
          );
        }
      }
    }
    const issues: Issue[] = [];
    if (mixed.length > 0) {
      issues.push({
        severity: 'warn',
        message: `${mixed.length} layer(s) mix gate/up/down dtypes: ${fmtExamples(mixed)}`,
      });
    }
    if (routerBlocked.length > 0) {
      issues.push({
        severity: 'error',
        message: `${routerBlocked.length} router(s) use a block-quantized dtype: ${fmtExamples(routerBlocked)}`,
      });
    }
    return makeCheck(
      'dtype-consistency',
      'Dtype consistency',
      'error',
      issues,
      `gate/up/down dtypes uniform per layer and no router is block-quantized across ${layers.length} layers`,
    );
  };

  const checks: StructureCheck[] = [
    runCheck('router-expert-count', 'Router expert count', checkRouterExpertCount),
    runCheck('topk-sane', 'Top-k sanity', checkTopkSane),
    runCheck('projection-shape-triple', 'Projection shape triple (gate/up/down)', checkProjectionShapeTriple),
    runCheck('packed-vs-split', 'Packed vs split experts', checkPackedVsSplit),
    runCheck('shared-expert-sidecars', 'Shared-expert sidecars', checkSharedExpertSidecars),
    runCheck('router-bias', 'Router correction bias', checkRouterBias),
    runCheck('scale-sidecars', 'Quantization scale sidecars', checkScaleSidecars),
    runCheck('dtype-consistency', 'Dtype consistency', checkDtypeConsistency),
  ];

  return {
    ok: !checks.some((c) => !c.passed && c.severity === 'error'),
    checks,
    expertsPerLayer,
    layerCount,
  };
}

export function summarizeStructureFailures(report: StructureReport): string[] {
  if (!report || !Array.isArray(report.checks)) return [];
  return report.checks
    .filter((c) => !c.passed && (c.severity === 'error' || c.severity === 'warn'))
    .map((c) => c.detail);
}
