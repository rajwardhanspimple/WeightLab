import { ChangeEvent, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Archive,
  ArrowRightLeft,
  BarChart3,
  Binary,
  CheckCircle2,
  ClipboardCopy,
  ClipboardPaste,
  Cpu,
  Download,
  ExternalLink,
  FileArchive,
  FolderOpen,
  GitCompareArrows,
  GitMerge,
  Globe,
  Layers,
  Redo2,
  RotateCcw,
  Scissors,
  Search,
  ShieldCheck,
  Sliders,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Undo2,
  X,
  ZapOff,
} from 'lucide-react';
import { formatBytes } from '../core/colormaps';
import { SelectableRosterRow } from './a11y/SelectableRosterRow';
import { ModalDialog } from './ModalDialog';
import { DEMO_FIXTURES, DemoModelId } from '../core/demoModels';
import { ChipButton } from './ui';
import { WorkspaceHeader } from './WorkspaceHeader';
import {
  CrossArchAlignmentMethod,
  CrossArchDonorSummary,
  CrossArchRouterCalibrationInput,
  CrossArchRouterCalibrationReceipt,
  evaluateClipboardCompatibility,
  getExpertSliceByteRange,
  makeExpertIdKey,
  makeExpertSliceKey,
  MoEColorMode,
  MoEProjectionKey,
  resolveMoEProjectionTensor,
} from '../core/moeEngine';
import type { ByotPairedActivations } from '../core/byotTelemetry';
import { loadByotTelemetry } from '../core/lazyEngines';
import { ExpertStrategyRule } from '../core/expertStrategy';
import { MoEWmapValidationReport } from '../core/wmapCodec';
import { WeightLabStore } from '../state/useWeightLabStore';
import { ComparativeExpertProfileView } from './ComparativeExpertProfileView';
import { InlineAlert } from './InlineAlert';
import { useAnnounce } from './LiveAnnouncer';
import { MoEExpertEvaluatorPanel } from './MoEExpertEvaluatorPanel';
import { MoEHealthPanel } from './MoEHealthPanel';
import { MoEXExtractorPanel } from './MoEXExtractorPanel';
import { MoEStrategyPanel } from './MoEStrategyPanel';
import { Scene3DMoE } from './Scene3DMoE';
import { FormField } from './ui/FormField';
import { TabList, TabPanel, useTabGroup } from './ui/TabList';
import { ToggleChip, ToggleGroup } from './ui/ToggleChip';

interface MoEWorkspaceProps {
  store: WeightLabStore;
  onOpenExport: () => void;
  onOpenTensorInStudio: (tensorName: string) => void;
}

type MoEPanelTab = 'edit' | 'transfer' | 'strategy' | 'profile' | 'eval' | 'health' | 'moex' | 'roster';

const ALL_PROJECTIONS: { id: MoEProjectionKey; label: string }[] = [
  { id: 'gate', label: 'Gate' },
  { id: 'up', label: 'Up' },
  { id: 'down', label: 'Down' },
  { id: 'router', label: 'Router' },
];

const CROSS_ARCH_DONOR_OPTIONS: { id: DemoModelId; label: string; archTag: string }[] = [
  {
    id: 'inkling_26b_nvfp4',
    label: 'Inkling-2-Mini 26B · NVFP4',
    archTag: 'Dense SwiGLU 29440×5120',
  },
  {
    id: 'bigllm_26b_stream',
    label: 'Inkling-2-Mini 26B · Q4_K_M',
    archTag: 'Dense SwiGLU 29440×5120',
  },
  {
    id: 'deepseek_v4_1_flash_nvfp4',
    label: 'DeepSeek-V4.1-Flash · NVFP4 [Live HF]',
    archTag: '40L CED 384E+Shared · h=5120',
  },
  {
    id: 'kimi_k3_1_pro_nvfp4',
    label: 'Kimi-K3.1-Pro · NVFP4 [Live HF]',
    archTag: '93L KDA/DSA 896E+Shared · h=7168',
  },
  {
    id: 'glm_5_3_nvfp4',
    label: 'GLM-5.3 · NVFP4 [Live HF]',
    archTag: '78L DSA 256E+Shared · h=6144',
  },
  {
    id: 'qwen4_nvfp4',
    label: 'Qwen4-35B-A3B · NVFP4 [Live HF]',
    archTag: '40L Qwen4 MoE 256E · h=2048',
  },
  {
    id: 'ergo_1_nvfp4',
    label: 'Amazon Ergo-1.0 · NVFP4 [Live HF]',
    archTag: '64L Ergo MoE 256E · h=8192',
  },
  {
    id: 'qwen4_35b_a3b_coder_nvfp4',
    label: 'Qwen4-35B-A3B-Coder · NVFP4',
    archTag: 'Sparse MoE 128E · 896×2048',
  },
  {
    id: 'qwen4_35b_a3b_nvfp4',
    label: 'Qwen4-35B-A3B · NVFP4',
    archTag: 'Sparse MoE 128E · 896×2048',
  },
];

const ALIGNMENT_BRIDGES: { id: CrossArchAlignmentMethod; label: string; note: string }[] = [
  {
    id: 'native_basis_alignment',
    label: 'Native Basis Alignment (weightlab.basis-alignment/1)',
    note: 'Applies a precomputed native C++ whitened Ridge or weight-space SVD projection artifact + coupled SwiGLU neuron map with zero browser SVD/inversion.',
  },
  {
    id: 'coupled_svd_procrustes',
    label: 'Coupled SwiGLU + Tap-Fold Sign Align (Unaligned Stride Fold)',
    note: 'Legacy unaligned 4-tap stride fold of paired (gate, up, down) neurons + coupled sign alignment vs target rows & RMS match. (Id is historical, kept for saved strategies — not an SVD/Procrustes solve.)',
  },
  {
    id: 'ties_sign_consensus',
    label: 'TIES Sign-Consensus Trim',
    note: 'Single-donor TIES-style trim: keeps only the top-k% donor-delta magnitudes before blending.',
  },
  {
    id: 'salience_subspace_fold',
    label: 'Salience Subspace Fold',
    note: 'Disjoint block fold across hidden channels (e.g. 5120d → 2048d) with RMS match.',
  },
];

function triggerBinaryDownload(bytes: Uint8Array, fileName: string) {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export function MoEWorkspace({ store, onOpenExport, onOpenTensorInStudio }: MoEWorkspaceProps) {
  const {
    model,
    activeDemoId,
    moeArchitecture,
    moeHealthReport,
    modifiedExperts,
    expertBinaryDiffs,
    moeTransfers,
    expertSliceOverlays,
    layerBinaryOverrides,
    moeClipboard,
    journal,
    redoStack,
    hydrationRevision,
    switchDemo,
    loadHuggingFaceRepo,
    loadLocalFiles,
    readMoeExpertBytes,
    editMoeExpert,
    copyMoeExpertBinary,
    copyMoeLayerBinary,
    pasteMoeClipboard,
    loadCrossArchDonorSummary,
    mixCrossArchExpert,
    evaluateMoeLayerKL,
    evaluateMoeCrossLayerKLTrend,
    checkMoeStructuralCompatibility,
    generateMoeSwapConfidence,
    buildMoeLayerAlignmentMap,
    evaluateMoeAlignedLayerExperts,
    executeMoeExpertStrategy,
    compareMoeExpertProfiles,
    findBestProfileDonorSlot,
    moexSessionVault,
    nativeAlignmentArtifact,
    importNativeAlignmentArtifactFile,
    clearNativeAlignmentArtifact,
    extractMoeExpertsToMoex,
    importLocalMoexFile,
    openMoexArchiveInStudio,
    injectMoexExpertIntoActiveModel,
    validateMoePatches,
    exportMoeWmap,
    revertMoeExpert,
    clearMoeClipboard,
    inspectMoeExpertDeepHealth,
    scanMoeLayerDeepHealth,
    undo,
    redo,
  } = store;

  const announce = useAnnounce();
  const [panelTab, setPanelTab] = useState<MoEPanelTab>(() => (moeClipboard ? 'transfer' : 'edit'));
  const moeTabs = useTabGroup();
  const [queuedStrategyRule, setQueuedStrategyRule] = useState<ExpertStrategyRule | null>(null);
  const [colorMode, setColorMode] = useState<MoEColorMode>('router');
  const [selectedLayer, setSelectedLayer] = useState<number>(0);
  const [selectedExpert, setSelectedExpert] = useState<number>(0);
  const [busyLabel, setBusyLabel] = useState<string | null>(null);
  const [hfRepoInput, setHfRepoInput] = useState<string>('');

  // Edit controls
  const [editProjections, setEditProjections] = useState<Record<MoEProjectionKey, boolean>>({
    gate: true,
    up: true,
    down: true,
    router: false,
  });
  const [scaleFactor, setScaleFactor] = useState<string>('1.25');
  const [prunePercent, setPrunePercent] = useState<string>('25');
  const [clampLimit, setClampLimit] = useState<string>('0.35');
  const [noiseSigma, setNoiseSigma] = useState<string>('0.015');

  // Raw binary hex inspector state
  const [hexProj, setHexProj] = useState<MoEProjectionKey>('gate');
  const [hexPreview, setHexPreview] = useState<Uint8Array | null>(null);
  const [hexLoading, setHexLoading] = useState<boolean>(false);
  const [hexByteOffset, setHexByteOffset] = useState<number>(0);
  const [hexPatchByteIdx, setHexPatchByteIdx] = useState<string>('0');
  const [hexPatchValue, setHexPatchValue] = useState<string>('7F');

  // Cross-model same-arch paste controls
  const [pasteTargetLayer, setPasteTargetLayer] = useState<number>(0);
  const [pasteTargetExpert, setPasteTargetExpert] = useState<number>(0);
  const [pasteTargetExpertEnd, setPasteTargetExpertEnd] = useState<number>(0);
  const [pasteUseRange, setPasteUseRange] = useState<boolean>(false);
  const [pasteBlendAlpha, setPasteBlendAlpha] = useState<number>(1.0);
  const [pasteProjections, setPasteProjections] = useState<Record<MoEProjectionKey, boolean>>({
    gate: true,
    up: true,
    down: true,
    router: true,
  });

  // Native Cross-Architecture Specific-Expert Mixer (Inkling <-> Qwen, No MergeKit)
  const [donorDemoId, setDonorDemoId] = useState<import('../core/expertStrategy').StrategyDonorId>('inkling_26b_nvfp4');
  const [donorSummary, setDonorSummary] = useState<CrossArchDonorSummary | null>(null);
  const [donorLayerIdx, setDonorLayerIdx] = useState<number>(0);
  const [donorSlotIdx, setDonorSlotIdx] = useState<number>(0);
  const [alignmentMethod, setAlignmentMethod] = useState<CrossArchAlignmentMethod>('coupled_svd_procrustes');
  const [crossArchAlpha, setCrossArchAlpha] = useState<number>(0.65);

  // Activation-Calibrated Router Staging controls (Cross-Arch Mixer)
  const [routerCalEnabled, setRouterCalEnabled] = useState<boolean>(false);
  const [routerCalTargetAct, setRouterCalTargetAct] = useState<{
    activations: ByotPairedActivations;
    provenance: string;
    fileName: string;
  } | null>(null);
  const [routerCalDonorAct, setRouterCalDonorAct] = useState<{
    activations: ByotPairedActivations;
    fileName: string;
  } | null>(null);
  const [routerCalError, setRouterCalError] = useState<string | null>(null);
  const [routerCalRidgeLambda, setRouterCalRidgeLambda] = useState<string>('0.01');
  const [routerCalMaxOcc, setRouterCalMaxOcc] = useState<string>('');
  const [routerCalMaxMass, setRouterCalMaxMass] = useState<string>('');
  const [lastRouterCalReceipt, setLastRouterCalReceipt] = useState<CrossArchRouterCalibrationReceipt | null>(null);

  const effectiveTargetActivations = useMemo(() => {
    if (routerCalTargetAct) return routerCalTargetAct;
    const storePaired = store.byotTelemetry?.pairedActivations;
    if (storePaired) {
      return {
        activations: storePaired,
        provenance: store.byotTelemetry?.source?.trim() || storePaired.tensorName,
        fileName: 'loaded store BYOT telemetry',
      };
    }
    return null;
  }, [routerCalTargetAct, store.byotTelemetry]);

  const handleLoadRouterCalByotFile = async (
    e: ChangeEvent<HTMLInputElement>,
    role: 'target' | 'donor',
  ) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setRouterCalError(null);
    try {
      const [text, byotMod] = await Promise.all([file.text(), loadByotTelemetry()]);
      const parsed = byotMod.parseByotTelemetry(JSON.parse(text));
      if (!parsed.pairedActivations) {
        setRouterCalError(
          `${file.name} does not contain a pairedActivations payload (needed for authentic router calibration).`,
        );
        return;
      }
      if (role === 'target') {
        setRouterCalTargetAct({
          activations: parsed.pairedActivations,
          provenance: parsed.source?.trim() || parsed.pairedActivations.tensorName,
          fileName: file.name,
        });
      } else {
        setRouterCalDonorAct({
          activations: parsed.pairedActivations,
          fileName: file.name,
        });
      }
    } catch (err) {
      setRouterCalError(err instanceof Error ? err.message : String(err));
    }
  };

  // Validated .wmap v2 Export Modal state
  const [wmapModalOpen, setWmapModalOpen] = useState<boolean>(false);
  const [wmapValidation, setWmapValidation] = useState<MoEWmapValidationReport | null>(null);
  const [wmapExportResult, setWmapExportResult] = useState<{
    fileName: string;
    byteLength: number;
    patchCount: number;
    compressionRatio: number;
  } | null>(null);
  const [wmapError, setWmapError] = useState<string | null>(null);

  // All Experts Roster filter & sort
  const [rosterFilter, setRosterFilter] = useState<'all' | 'changed' | 'topk' | 'bad'>('all');
  const [rosterSearch, setRosterSearch] = useState<string>('');
  const [rosterSort, setRosterSort] = useState<'index' | 'quality_asc' | 'quality_desc' | 'router_desc'>('index');

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Keep selected indices and active projection valid when switching MoE checkpoints
  useEffect(() => {
    if (!moeArchitecture) return;
    const validLayer = moeArchitecture.layers.some((l) => l.layerIndex === selectedLayer)
      ? selectedLayer
      : moeArchitecture.layers[0].layerIndex;
    const clampedExpert = Math.max(0, Math.min(moeArchitecture.expertsPerLayer - 1, selectedExpert));
    if (validLayer !== selectedLayer) setSelectedLayer(validLayer);
    if (clampedExpert !== selectedExpert) setSelectedExpert(clampedExpert);
    setPasteTargetLayer(validLayer);
    setPasteTargetExpert(clampedExpert);
    setPasteTargetExpertEnd(clampedExpert);

    const layerRec =
      moeArchitecture.layers.find((l) => l.layerIndex === validLayer) ?? moeArchitecture.layers[0];
    if (layerRec) {
      const availProjs = ALL_PROJECTIONS.map((p) => p.id).filter(
        (id) => layerRec.bytesPerExpertProjection[id] > 0,
      );
      if (availProjs.length > 0 && layerRec.bytesPerExpertProjection[hexProj] <= 0) {
        setHexProj(availProjs[0]);
      }
      setEditProjections({
        gate: layerRec.bytesPerExpertProjection.gate > 0,
        up: layerRec.bytesPerExpertProjection.up > 0,
        down: layerRec.bytesPerExpertProjection.down > 0,
        router: false,
      });
    }
  }, [moeArchitecture?.modelId]);

  // Inspect selected Cross-Architecture donor model metadata (zero-RAM)
  useEffect(() => {
    if (!moeArchitecture) return;
    let alive = true;
    loadCrossArchDonorSummary(donorDemoId)
      .then((summary) => {
        if (!alive) return;
        setDonorSummary(summary);
        if (summary) {
          setDonorLayerIdx((prev) => Math.min(prev, Math.max(0, summary.layerCount - 1)));
          setDonorSlotIdx((prev) => Math.min(prev, Math.max(0, summary.slotsPerLayer - 1)));
        }
      })
      .catch(() => {
        if (alive) setDonorSummary(null);
      });
    return () => {
      alive = false;
    };
  }, [donorDemoId, moeArchitecture?.modelId, loadCrossArchDonorSummary]);

  const handleSelectExpert = (layerIndex: number, expertIndex: number) => {
    setSelectedLayer(layerIndex);
    setSelectedExpert(expertIndex);
    setPasteTargetLayer(layerIndex);
    setPasteTargetExpert(expertIndex);
    if (!pasteUseRange || pasteTargetExpertEnd < expertIndex) {
      setPasteTargetExpertEnd(expertIndex);
    }
  };

  // Load first 64 raw bytes of the currently inspected expert projection
  useEffect(() => {
    let cancelled = false;
    if (!moeArchitecture) {
      setHexPreview(null);
      setHexLoading(false);
      return;
    }
    const layerRec =
      moeArchitecture.layers.find((l) => l.layerIndex === selectedLayer) ?? moeArchitecture.layers[0];
    if (layerRec && layerRec.bytesPerExpertProjection[hexProj] <= 0) {
      const fallback = ALL_PROJECTIONS.map((p) => p.id).find(
        (id) => layerRec.bytesPerExpertProjection[id] > 0,
      );
      if (fallback && fallback !== hexProj) {
        setHexProj(fallback);
        return;
      }
      setHexPreview(null);
      setHexLoading(false);
      return;
    }
    setHexLoading(true);
    const resolved = layerRec ? resolveMoEProjectionTensor(layerRec, hexProj, selectedExpert) : null;
    const canFastSlice =
      Boolean(resolved?.tensor.source) &&
      !expertSliceOverlays.has(makeExpertSliceKey(resolved!.tensor.name, selectedExpert)) &&
      !layerBinaryOverrides.has(resolved!.tensor.name);

    const fetchPreview = async () => {
      if (canFastSlice && resolved && layerRec) {
        const range = getExpertSliceByteRange(
          resolved.tensor,
          selectedExpert,
          resolved.isPacked ? layerRec.expertCount : 1,
        );
        const start = resolved.tensor.byteOffset + range.relativeByteOffset;
        const previewLen = Math.min(64, range.byteLength);
        if (previewLen <= 0) return null;
        const bytes = await resolved.tensor.source!.readSlice(start, start + previewLen);
        return { bytes, offset: start };
      }
      const res = await readMoeExpertBytes(selectedLayer, selectedExpert, hexProj);
      if (!res) return null;
      return {
        bytes: res.rawBytes.slice(0, 64),
        offset: res.tensor.byteOffset + res.relativeByteOffset,
      };
    };

    fetchPreview()
      .then((res) => {
        if (cancelled) return;
        setHexLoading(false);
        if (!res) {
          setHexPreview(null);
          return;
        }
        setHexPreview(res.bytes);
        setHexByteOffset(res.offset);
      })
      .catch(() => {
        if (!cancelled) {
          setHexLoading(false);
          setHexPreview(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [
    moeArchitecture,
    selectedLayer,
    selectedExpert,
    hexProj,
    readMoeExpertBytes,
    expertSliceOverlays,
    layerBinaryOverrides,
    hydrationRevision,
  ]);

  const activeLayerRec = useMemo(() => {
    if (!moeArchitecture) return null;
    return moeArchitecture.layers.find((l) => l.layerIndex === selectedLayer) ?? moeArchitecture.layers[0];
  }, [moeArchitecture, selectedLayer]);

  const compatibility = useMemo(
    () => evaluateClipboardCompatibility(moeClipboard, moeArchitecture, pasteTargetLayer),
    [moeClipboard, moeArchitecture, pasteTargetLayer],
  );

  const selectedEditProjs = useMemo(
    () => ALL_PROJECTIONS.map((p) => p.id).filter((id) => editProjections[id]),
    [editProjections],
  );

  const selectedPasteProjs = useMemo(
    () => ALL_PROJECTIONS.map((p) => p.id).filter((id) => pasteProjections[id]),
    [pasteProjections],
  );

  const handleLocalFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : [];
    if (files.length > 0) {
      void loadLocalFiles(files);
    }
    e.target.value = '';
  };

  const runAsyncAction = async (label: string, fn: () => Promise<unknown>) => {
    setBusyLabel(label);
    announce(label, 'polite');
    try {
      await fn();
    } finally {
      setBusyLabel(null);
    }
  };

  const openValidatedWmapModal = async () => {
    setWmapModalOpen(true);
    setWmapExportResult(null);
    setWmapError(null);
    setWmapValidation(null);
    announce('Validating SHA-256 and finite weights across binary patches.', 'polite');
    try {
      const report = await validateMoePatches();
      setWmapValidation(report);
      if (report?.passed) {
        announce('MoE binary patch validation passed.', 'polite');
      } else if (report) {
        announce('MoE binary patch validation failed.', 'assertive');
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setWmapError(msg);
      announce(msg, 'assertive');
    }
  };

  const handleDownloadMoeWmap = async () => {
    setWmapError(null);
    await runAsyncAction('Validating & encoding .wmap v2…', async () => {
      try {
        const bundle = await exportMoeWmap();
        setWmapValidation(bundle.validation);
        setWmapExportResult({
          fileName: bundle.fileName,
          byteLength: bundle.bytes.byteLength,
          patchCount: bundle.patchCount,
          compressionRatio: bundle.compressionRatio,
        });
        announce(
          `Exported ${bundle.fileName} (${formatBytes(bundle.bytes.byteLength)}, ${bundle.patchCount} binary patches).`,
          'polite',
        );
        triggerBinaryDownload(bundle.bytes, bundle.fileName);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setWmapError(msg);
        announce(msg, 'assertive');
      }
    });
  };

  const moePresets = useMemo(
    () =>
      DEMO_FIXTURES.filter((f) => Boolean(f.isMoE)).sort(
        (a, b) => Number(Boolean(b.isLiveHf)) - Number(Boolean(a.isLiveHf)),
      ),
    [],
  );

  // Roster list for current layer (unconditional hook above early return)
  const rosterEntries = useMemo(() => {
    if (!activeLayerRec) return [];
    const topKSet = new Set(activeLayerRec.topKIndices);
    const q = rosterSearch.trim().toLowerCase();
    const list: {
      e: number;
      score: number;
      rms: number;
      isTopK: boolean;
      status?: string;
      byteDiffPct?: number;
      qualityScore?: number | null;
      grade?: string;
    }[] = [];
    for (let e = 0; e < activeLayerRec.expertCount; e++) {
      const isTopK = topKSet.has(e);
      const idKey = makeExpertIdKey(activeLayerRec.layerIndex, e);
      const status = modifiedExperts.get(idKey);
      const diff = expertBinaryDiffs.get(idKey);
      const health = moeHealthReport?.expertMap.get(idKey);
      if (rosterFilter === 'topk' && !isTopK) continue;
      if (rosterFilter === 'changed' && !status) continue;
      if (rosterFilter === 'bad' && health?.grade !== 'degrading' && health?.grade !== 'redundant') continue;
      if (
        q &&
        !`e${e}`.includes(q) &&
        !`${e}`.includes(q) &&
        !(status && status.includes(q)) &&
        !(health?.grade && health.grade.includes(q))
      ) {
        continue;
      }
      list.push({
        e,
        score: activeLayerRec.routerScores[e] ?? 0,
        rms: activeLayerRec.expertRms[e] ?? 0,
        isTopK,
        status,
        byteDiffPct: diff?.byteDiffPct,
        qualityScore: health?.qualityScore ?? null,
        grade: health?.grade,
      });
    }
    if (rosterSort === 'quality_asc') {
      list.sort((a, b) => {
        if (a.qualityScore == null && b.qualityScore == null) return a.e - b.e;
        if (a.qualityScore == null) return 1;
        if (b.qualityScore == null) return -1;
        return a.qualityScore - b.qualityScore || a.e - b.e;
      });
    } else if (rosterSort === 'quality_desc') {
      list.sort((a, b) => {
        if (a.qualityScore == null && b.qualityScore == null) return a.e - b.e;
        if (a.qualityScore == null) return 1;
        if (b.qualityScore == null) return -1;
        return b.qualityScore - a.qualityScore || a.e - b.e;
      });
    } else if (rosterSort === 'router_desc') {
      list.sort((a, b) => b.score - a.score || a.e - b.e);
    }
    return list;
  }, [activeLayerRec, modifiedExperts, expertBinaryDiffs, moeHealthReport, rosterFilter, rosterSearch, rosterSort]);

  // If the active checkpoint is a dense (non-MoE) model, present a crisp MoE Launcher
  if (!moeArchitecture) {
    return (
      <section className="flex-1 min-w-0 flex flex-col bg-[#07090E] overflow-y-auto p-5">
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".gguf,.safetensors,.onnx,.npy,.moex"
          onChange={handleLocalFileChange}
          className="hidden"
        />

        <div className="max-w-5xl w-full mx-auto my-auto">
          <div className="border border-border-subtle bg-[#0E131D] rounded-lg p-5">
            <WorkspaceHeader
              title="Mixture of Experts 3D Studio"
              className="border-b-0 pb-0 items-start"
              subtitle={
                <span className="block max-w-3xl">
                  Current checkpoint <span className="font-mono text-[#E2E8F0]">{model?.fileName}</span> is a dense
                  architecture without routed expert tensors. Stream real open-weight NVFP4 SafeTensors checkpoints
                  directly from Hugging Face Hub via HTTP Range requests (DeepSeek-V4.1-Flash, Kimi-K3.1-Pro, GLM-5.3,
                  Qwen4-35B-A3B, Amazon Ergo-1.0) or open any local checkpoint. Note: GLM-5.4 weights are not yet
                  publicly released on Hugging Face, so <span className="font-mono text-[#CBD5E1]">nvidia/GLM-5.3-NVFP4</span>{' '}
                  is connected as the newest open GLM-5 NVFP4 release.
                </span>
              }
              actions={<Cpu className="w-5 h-5 text-[#06B6D4] shrink-0 mt-0.5" aria-hidden="true" />}
            />

            {moeClipboard && (
              <div className="mt-3 px-3 py-2 rounded border border-[#E879F9]/40 bg-[#E879F9]/10 flex items-center justify-between gap-3 text-xs font-mono">
                <div className="text-[#F5D0FE] truncate">
                  Clipboard ready:{' '}
                  <strong>
                    {moeClipboard.kind === 'full_layer'
                      ? `Full Layer blk.${moeClipboard.sourceLayerIndex} (${moeClipboard.expertCount} experts)`
                      : `L${moeClipboard.sourceLayerIndex} · E${moeClipboard.sourceExpertIndex}`}
                  </strong>{' '}
                  from {moeClipboard.sourceModelFileName} · {formatBytes(moeClipboard.totalBytes)} · SHA{' '}
                  {moeClipboard.fingerprintSha256.slice(0, 8)}
                </div>
                <button
                  type="button"
                  onClick={clearMoeClipboard}
                  className="text-[#F5D0FE] hover:text-white shrink-0 cursor-pointer"
                >
                  Clear
                </button>
              </div>
            )}

            <div className="mt-4 grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
              {moePresets.map((preset) => {
                const cleanTitle = preset.label
                  .replace(/\s*\[Live HF\]/i, '')
                  .replace(/\s*\(Offline Fixture\)/i, '');
                const cleanBadge = (preset.moeSummaryBadge ?? 'Packed 3D MoE')
                  .replace(/\s*·\s*Live HF$/i, '')
                  .replace(/\s*·\s*Offline Demo$/i, '');
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => switchDemo(preset.id)}
                    className={`text-left p-3.5 rounded-md border transition-colors cursor-pointer group flex flex-col justify-between ${
                      preset.isLiveHf
                        ? 'border-[#10B981]/35 bg-[#0F1A20] hover:border-[#34D399]/80 hover:bg-[#13232B]'
                        : 'border-control-border bg-[#111827] hover:border-[#06B6D4]/70 hover:bg-[#141E30]'
                    }`}
                  >
                    <div>
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[13px] font-semibold text-[#F8FAFC] group-hover:text-[#22D3EE] transition-colors truncate">
                          {cleanTitle}
                        </span>
                        <span
                          className={`font-mono text-[10px] shrink-0 px-1.5 py-0.5 rounded border ${
                            preset.isLiveHf
                              ?'text-[#34D399] border-[#10B981]/45 bg-[#10B981]/10'
                              : 'text-[#94A3B8] border-[#334155] bg-[#1E293B]/60'
                          }`}
                        >
                          {preset.isLiveHf ? 'LIVE HF' : 'OFFLINE'}
                        </span>
                      </div>
                      <p className="text-[11px] text-[#94A3B8] mt-1.5 leading-relaxed line-clamp-3">{preset.summary}</p>
                    </div>
                    <div className="mt-2.5 pt-2 border-t border-border-subtle flex items-center justify-between gap-2 font-mono text-[11px] text-[#CBD5E1]">
                      <span className="truncate">{cleanBadge}</span>
                      <span className={preset.isLiveHf ? 'text-[#34D399] shrink-0' : 'text-[#22D3EE] shrink-0'}>
                        {preset.isLiveHf ? 'Stream Live →' : 'Load Demo →'}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="mt-4 pt-3.5 border-t border-border-subtle flex flex-col md:flex-row md:items-center justify-between gap-3">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (hfRepoInput.trim()) {
                    void loadHuggingFaceRepo(hfRepoInput.trim());
                  }
                }}
                className="flex items-center gap-2 flex-1 max-w-xl"
              >
                <div className="relative flex-1 min-w-0">
                  <Globe
                    className="w-3.5 h-3.5 text-[#34D399] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
                    aria-hidden="true"
                  />
                  <input
                    type="text"
                    value={hfRepoInput}
                    onChange={(e) => setHfRepoInput(e.target.value)}
                    placeholder="Stream any public HF SafeTensors repo (e.g. Amazon-FMR/Ergo)"
                    aria-label="Stream any public Hugging Face SafeTensors repository"
                    className="w-full bg-[#07090E] border border-control-border hover:border-control-border-hover rounded pl-8 pr-2.5 py-1.5 text-xs font-mono text-[#E2E8F0] placeholder:text-text-muted focus:border-[#34D399]"
                  />
                </div>
                <button
                  type="submit"
                  disabled={!hfRepoInput.trim()}
                  className="px-3 py-1.5 rounded bg-[#10B981]/15 hover:bg-[#10B981]/25 border border-[#10B981]/50 text-xs font-mono text-[#34D399] disabled:opacity-40 shrink-0 cursor-pointer"
                >
                  Stream Live
                </button>
              </form>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-medium text-[#E2E8F0] shrink-0 cursor-pointer"
              >
                <FolderOpen className="w-3.5 h-3.5 text-[#22D3EE]" aria-hidden="true" />
                <span>Open Local MoE File</span>
              </button>
            </div>
          </div>
        </div>
      </section>
    );
  }

  const selectedIdKey = makeExpertIdKey(selectedLayer, selectedExpert);
  const expertStatus = modifiedExperts.get(selectedIdKey);
  const selectedDiff = expertBinaryDiffs.get(selectedIdKey);
  const selectedHealth = moeHealthReport?.expertMap.get(selectedIdKey);
  const isSelectedTopK = activeLayerRec ? activeLayerRec.topKIndices.includes(selectedExpert) : false;
  const routerRank = activeLayerRec ? activeLayerRec.topKIndices.indexOf(selectedExpert) : -1;

  const minLayer = moeArchitecture.layers[0]?.layerIndex ?? 0;
  const maxLayer = moeArchitecture.layers[moeArchitecture.layers.length - 1]?.layerIndex ?? 0;
  const changedCount = modifiedExperts.size;
  const activeBridgeMeta = ALIGNMENT_BRIDGES.find((b) => b.id === alignmentMethod) ?? ALIGNMENT_BRIDGES[0];

  return (
    <div className="flex-1 min-w-0 flex overflow-hidden bg-[#07090E] relative">
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept=".gguf,.safetensors,.onnx,.npy,.moex"
        onChange={handleLocalFileChange}
        className="hidden"
      />

      {/* Left/Center Main Column: Compact MoE Switcher Strip + 3D All-Experts Canvas */}
      <section className="flex-1 min-w-0 flex flex-col overflow-hidden">
        <WorkspaceHeader visuallyHidden title="Mixture of Experts 3D Studio" />
        <div className="h-11 shrink-0 px-3.5 border-b border-border-subtle bg-[#0E131D] flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <label htmlFor="moe-model-select" className="text-[11px] font-mono text-text-muted shrink-0">
              Active MoE
            </label>
            <select
              id="moe-model-select"
              value={activeDemoId}
              onChange={(e) => {
                const val = e.target.value;
                if (val !== 'custom') switchDemo(val as DemoModelId);
              }}
              className="bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-[#F8FAFC] focus:border-[#06B6D4] max-w-[270px]"
            >
              {moePresets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
              {!moePresets.some((p) => p.id === activeDemoId) && (
                <option value={activeDemoId}>{model?.fileName ?? 'Local MoE Model'}</option>
              )}
            </select>

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-2 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[11px] font-mono text-[#CBD5E1] shrink-0 cursor-pointer"
            >
              <FolderOpen className="w-3 h-3 text-[#22D3EE]" aria-hidden="true" />
              <span>Open</span>
            </button>

            {model?.formatVersion === 'SafeTensors · Live HF' && (
              <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border border-[#10B981]/50 bg-[#10B981]/10 text-[10px] font-mono text-[#34D399] shrink-0">
                <Globe className="w-2.5 h-2.5" aria-hidden="true" />
                <span>LIVE HF</span>
              </span>
            )}

            <span className="hidden 2xl:inline text-[11px] font-mono text-text-muted whitespace-nowrap shrink-0 tabular-nums">
              {moeArchitecture.dtype} · {formatBytes(moeArchitecture.totalMoEBytes)}
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {moeClipboard && (
              <button
                type="button"
                onClick={() => setPanelTab('transfer')}
                className="inline-flex items-center gap-1.5 px-2 py-1 rounded bg-[#E879F9]/15 border border-[#E879F9]/45 text-[11px] font-mono text-[#F5D0FE] hover:bg-[#E879F9]/25 transition-colors cursor-pointer"
              >
                <ClipboardPaste className="w-3 h-3" aria-hidden="true" />
                <span>
                  Clip:{' '}
                  {moeClipboard.kind === 'full_layer'
                    ? `L${moeClipboard.sourceLayerIndex} (${moeClipboard.expertCount}E)`
                    : `L${moeClipboard.sourceLayerIndex}·E${moeClipboard.sourceExpertIndex}`}
                </span>
              </button>
            )}

            {/* Visual Binary-Changed vs Base Indicator */}
            <button
              type="button"
              onClick={() => {
                setColorMode('edits');
                setPanelTab('roster');
                setRosterFilter(changedCount > 0 ? 'changed' : 'all');
              }}
              title="Highlight experts with binary weight changes vs. original base"
              className={`inline-flex items-center gap-1.5 px-2 py-1 rounded border text-[11px] font-mono tabular-nums transition-colors cursor-pointer ${
                changedCount > 0
                  ? 'bg-[#F59E0B]/15 border-[#F59E0B]/55 text-[#FDE68A] hover:bg-[#F59E0B]/25'
                  : 'bg-[#141B29] border-control-border hover:border-control-border-hover text-text-muted hover:text-[#CBD5E1]'
              }`}
            >
              <Binary className="w-3 h-3" aria-hidden="true" />
              <span>{changedCount > 0 ? `Δ ${changedCount} Changed` : '0 Base Δ'}</span>
            </button>

            {/* Quick Extract Lossless .moex Button */}
            <button
              type="button"
              onClick={() => setPanelTab('moex')}
              data-testid="btn-topbar-open-moex"
              title="Extract MoE experts losslessly into standalone .moex archives"
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-[#10B981]/15 hover:bg-[#10B981]/25 border border-[#10B981]/50 text-[#34D399] text-[11px] font-mono font-semibold transition-colors cursor-pointer"
            >
              <Archive className="w-3.5 h-3.5" aria-hidden="true" />
              <span>.moex</span>
            </button>

            {/* Export Validated .wmap Button */}
            <button
              type="button"
              onClick={() => void openValidatedWmapModal()}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-[11px] font-mono font-semibold transition-colors cursor-pointer"
            >
              <FileArchive className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Export .wmap</span>
            </button>

            <button
              type="button"
              onClick={undo}
              disabled={journal.length === 0}
              title="Undo (Ctrl+Z)"
              aria-label="Undo MoE edit"
              className="p-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] disabled:opacity-35 cursor-pointer"
            >
              <Undo2 className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={redo}
              disabled={redoStack.length === 0}
              title="Redo (Ctrl+Y)"
              aria-label="Redo MoE edit"
              className="p-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] disabled:opacity-35 cursor-pointer"
            >
              <Redo2 className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* 3D All-Experts Viewport */}
        <Scene3DMoE
          architecture={moeArchitecture}
          selectedLayer={selectedLayer}
          selectedExpert={selectedExpert}
          modifiedExperts={modifiedExperts}
          expertBinaryDiffs={expertBinaryDiffs}
          healthReport={moeHealthReport}
          colorMode={colorMode}
          onColorModeChange={setColorMode}
          editRevision={journal.length + hydrationRevision}
          onSelectExpert={handleSelectExpert}
        />
      </section>

      {/* Right Docked MoE Surgical Editor, Cross-Arch Mixer, Strategy Builder, Profile, Evaluator & Health */}
      <aside aria-label="MoE Expert Inspector" className="w-[488px] shrink-0 border-l border-border-subtle bg-[#0E131D] flex flex-col overflow-hidden">
        {/* Selected Expert Header */}
        <div className="px-4 py-3 border-b border-border-subtle bg-[#0B0F17]">
          <div className="flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 flex-wrap">
                <h2 className="text-sm font-mono font-bold text-[#F8FAFC] tabular-nums">
                  blk.{selectedLayer} · E{selectedExpert}
                </h2>
                {expertStatus ? (
                  <span
                    className={`text-[10px] font-mono uppercase px-1.5 py-0.5 rounded border ${
                      expertStatus ==='cross_arch_mixed'
                        ? 'text-[#E9D5FF] border-[#A855F7]/60 bg-[#A855F7]/20'
                        : expertStatus === 'pasted'
                          ? 'text-[#F5D0FE] border-[#E879F9]/50 bg-[#E879F9]/15'
                          : expertStatus === 'ablated'
                            ? 'text-[#FDA4AF] border-[#F43F5E]/50 bg-[#F43F5E]/15'
                            : 'text-[#FDE68A] border-[#F59E0B]/50 bg-[#F59E0B]/15'
                    }`}
                  >
                    {expertStatus === 'cross_arch_mixed' ? 'Cross-Arch' : expertStatus}
                  </span>
                ) : isSelectedTopK ? (
                  <span className="text-[10px] font-mono text-[#34D399]">
                    {moeArchitecture.metricsSource === 'synthetic_demo' ? `Sim Top-${routerRank + 1}` : `Prior Top-${routerRank + 1}`}
                  </span>
                ) : (
                  <span className="text-[10px] font-mono text-text-muted">
                    {moeArchitecture.metricsSource === 'synthetic_demo' ? 'Sim Dormant' : 'Lower Prior'}
                  </span>
                )}
                {selectedHealth && (
                  <span
                    className={`text-[10px] font-mono px-1.5 py-0.5 rounded border tabular-nums ${
                      selectedHealth.grade ==='best'
                        ? 'text-[#34D399] border-[#10B981]/50 bg-[#10B981]/12'
                        : selectedHealth.grade === 'degrading'
                          ? 'text-[#FDA4AF] border-[#F43F5E]/50 bg-[#F43F5E]/12'
                          : selectedHealth.grade === 'redundant'
                            ? 'text-[#FDE68A] border-[#F59E0B]/45 bg-[#F59E0B]/12'
                            : selectedHealth.grade === 'n-a'
                              ? 'text-[#94A3B8] border-[#475569]/40 bg-[#1E293B]/40'
                              : 'text-[#7DD3FC] border-[#38BDF8]/40 bg-[#38BDF8]/10'
                    }`}
                  >
                    {selectedHealth.qualityScore !== null
                      ? `${moeArchitecture.metricsSource === 'synthetic_demo' ? 'Sim ' : ''}Q${selectedHealth.qualityScore} · ${selectedHealth.grade}`
                      : 'Q n-a'}
                  </span>
                )}
              </div>
              <div className="text-[11px] font-mono text-[#94A3B8] tabular-nums mt-0.5">
                {activeLayerRec
                  ? `${activeLayerRec.dtype} · ${formatBytes(activeLayerRec.totalBytesPerExpert)}/E · ${
                      moeArchitecture.metricsSource === 'synthetic_demo' ? 'Sim Prior' : 'Static Prior'
                    } ${(activeLayerRec.routerScores[selectedExpert] ?? 0).toFixed(3)}`
                  : ''}
              </div>
            </div>

            <button
              type="button"
              title="Copy this expert's binary slice"
              onClick={() =>
                void runAsyncAction('Copying expert binary…', async () => {
                  await copyMoeExpertBinary(selectedLayer, selectedExpert);
                })
              }
              className="p-2 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#22D3EE] shrink-0 cursor-pointer"
            >
              <ClipboardCopy className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Metrics Provenance & Scientific Integrity Disclosure */}
          {moeArchitecture.metricsSource === 'synthetic_demo' ? (
            <div
              data-testid="moe-synthetic-demo-disclosure"
              className="mt-2 px-2.5 py-1.5 rounded border border-[#F59E0B]/45 bg-[#1C160D] text-[10px] text-[#FDE68A] leading-snug"
            >
              <strong className="font-mono uppercase tracking-wider text-[#FBBF24]">Synthetic Demo Fixture (Unmeasured):</strong>{' '}
              Router priors, expert RMS, REAP/HOPE scores, and pruning grades are procedural offline demo estimates—not measured from a trained checkpoint.
            </div>
          ) : (
            <div
              data-testid="moe-static-prior-disclosure"
              className="mt-2 px-2.5 py-1.5 rounded border border-[#06B6D4]/35 bg-[#0C1924] text-[10px] text-[#A5F3FC] leading-snug"
            >
              <strong className="font-mono uppercase tracking-wider text-[#22D3EE]">Static Gate-Norm / Bias Priors (Token-Free):</strong>{' '}
              Unstretched static router weights; actual token routing probabilities depend on runtime input tokens. REAP-labelled health scores are likewise a token-free static-prior heuristic (router saliency × static norm energy), not calibration REAP from routed-token activations.
            </div>
          )}

          {/* Visual Binary Diff vs Original Base Indicator */}
          {selectedDiff || expertStatus ? (
            <div className="mt-2.5 px-2.5 py-2 rounded border border-[#F59E0B]/45 bg-[#191512] font-mono text-[10px] space-y-1">
              <div className="flex items-center justify-between text-[#FDE68A]">
                <span className="font-semibold uppercase tracking-wider">Binary Changed vs Base</span>
                <span className="tabular-nums font-bold">
                  Δ {selectedDiff ? `${selectedDiff.byteDiffPct.toFixed(1)}%` : 'Modified'}
                </span>
              </div>
              <div className="w-full h-1.5 rounded-xs bg-[#27221B] overflow-hidden">
                <div
                  className={
                    expertStatus === 'cross_arch_mixed'
                      ? 'h-full bg-[#A855F7]'
                      : expertStatus === 'pasted'
                        ? 'h-full bg-[#E879F9]'
                        : expertStatus === 'ablated'
                          ? 'h-full bg-[#F43F5E]'
                          : 'h-full bg-[#F59E0B]'
                  }
                  style={{ width: `${Math.max(8, Math.min(100, selectedDiff?.byteDiffPct ?? 100))}%` }}
                />
              </div>
              {selectedDiff && (
                <div className="flex items-center justify-between text-[#CBD5E1] tabular-nums">
                  <span>
                    {formatBytes(selectedDiff.changedBytes)} · L2 Δ {selectedDiff.l2Delta.toFixed(4)}
                  </span>
                  <span className="text-[#94A3B8]">
                    {selectedDiff.baseSha256.slice(0, 6)}→{selectedDiff.currentSha256.slice(0, 6)}
                  </span>
                </div>
              )}
            </div>
          ) : (
            <div className="mt-2 px-2.5 py-1 rounded border border-border-subtle bg-[#101521] flex items-center justify-between font-mono text-[10px] text-text-muted">
              <span>Base Binary Parity</span>
              <span className="text-[#34D399]">Bit-Exact to Original (0 B Δ)</span>
            </div>
          )}

          {/* Quick Layer & Expert Numeric Steppers */}
          <div className="mt-2 grid grid-cols-2 gap-2 text-[11px] font-mono">
            <div className="control-shell flex items-center justify-between bg-[#141B29] border rounded px-2 py-1">
              <span className="text-text-muted">Layer</span>
              <input
                type="number"
                aria-label="Selected MoE layer index"
                min={minLayer}
                max={maxLayer}
                value={selectedLayer}
                onChange={(e) => {
                  const v = Number.parseInt(e.target.value, 10);
                  if (Number.isFinite(v)) {
                    handleSelectExpert(Math.max(minLayer, Math.min(maxLayer, v)), selectedExpert);
                  }
                }}
                className="w-14 bg-transparent text-right text-[#F8FAFC] tabular-nums"
              />
            </div>
            <div className="control-shell flex items-center justify-between bg-[#141B29] border rounded px-2 py-1">
              <span className="text-text-muted">Expert</span>
              <input
                type="number"
                aria-label="Selected MoE expert index"
                min={0}
                max={moeArchitecture.expertsPerLayer - 1}
                value={selectedExpert}
                onChange={(e) => {
                  const v = Number.parseInt(e.target.value, 10);
                  if (Number.isFinite(v)) {
                    handleSelectExpert(selectedLayer, Math.max(0, Math.min(moeArchitecture.expertsPerLayer - 1, v)));
                  }
                }}
                className="w-14 bg-transparent text-right text-[#F8FAFC] tabular-nums"
              />
            </div>
          </div>
        </div>

        {/* 8-Tab Proportional Single-Line Switcher */}
        <TabList
          idPrefix={moeTabs.idPrefix}
          ariaLabel="MoE inspector panels"
          activeId={panelTab}
          onChange={(nextTab) => {
            setPanelTab(nextTab);
            if (nextTab === 'health') setColorMode('health');
          }}
          className="flex items-stretch justify-between border-b border-border-subtle bg-[#0E131D] text-[10.5px] font-medium"
          items={(
            [
              { id: 'edit', label: 'Edit', title: 'Direct Binary Expert Editor', icon: Sliders },
              { id: 'transfer', label: 'Mix', title: 'Copy/Paste & Cross-Arch Mixer', icon: ArrowRightLeft },
              { id: 'strategy', label: 'Strat', title: 'Expert Strategy Builder & Alignment Map', icon: SlidersHorizontal },
              { id: 'profile', label: 'Prof', title: 'Comparative Expert Profile Overlay', icon: GitCompareArrows },
              { id: 'eval', label: 'Eval', title: 'KL-Divergence Evaluator & Swap Confidence', icon: BarChart3 },
              { id: 'health', label: 'Hlth', title: 'REAP + HOPE Expert Health Audit', icon: Activity },
              { id: 'moex', label: '.moex', title: 'Universal Lossless .moex Expert Extractor & Vault', icon: Archive },
              { id: 'roster', label: 'All', title: 'All Experts Roster', icon: Layers },
            ] as const
          ).map((t) => {
            const Icon = t.icon;
            return {
              id: t.id,
              title: t.title,
              testId: `moe-tab-${t.id}`,
              label: (
                <>
                  <Icon className="w-3 h-3 shrink-0" aria-hidden="true" />
                  <span>{t.label}</span>
                </>
              ),
            };
          })}
          tabClassName={(_item, active) =>
            `flex-auto py-2.5 px-1 flex items-center justify-center gap-1 border-b-2 transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
              active
                ? 'border-[#06B6D4] text-[#F8FAFC] bg-[#141B29]/60'
                : 'border-transparent text-[#94A3B8] hover:text-[#E2E8F0]'
            }`
          }
        />

        {busyLabel && (
          <InlineAlert
            severity="info"
            announceMode="none"
            className="px-4 py-1.5 rounded-none border-x-0 border-t-0 bg-[#06B6D4]/15 border-b-[#06B6D4]/40 text-[11px] font-mono text-[#22D3EE]"
          >
            {busyLabel}
          </InlineAlert>
        )}

        {/* Tab Body */}
        <TabPanel
          idPrefix={moeTabs.idPrefix}
          tabId={panelTab}
          className="flex-1 min-h-0 overflow-y-auto p-4 space-y-4"
        >
          {/* TAB 1: EDIT EXPERT */}
          {panelTab === 'edit' && activeLayerRec && (
            <>
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <span className="text-[11px] font-mono uppercase tracking-wider text-[#94A3B8]">
                    Target Projections
                  </span>
                  <span className="text-[10px] font-mono text-text-muted tabular-nums">
                    {(() => {
                      const sh =
                        activeLayerRec.expertGateShape[0] > 0
                          ? activeLayerRec.expertGateShape
                          : activeLayerRec.expertUpShape[0] > 0
                            ? activeLayerRec.expertUpShape
                            : activeLayerRec.expertDownShape;
                      return `${sh[0]}×${sh[1]}`;
                    })()}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {ALL_PROJECTIONS.map((proj) => {
                    const bytes = activeLayerRec.bytesPerExpertProjection[proj.id];
                    const checked = editProjections[proj.id];
                    return (
                      <label
                        key={proj.id}
                        className={`flex items-center justify-between px-2.5 py-1.5 rounded border text-xs font-mono cursor-pointer transition-colors ${
                          checked
                            ? 'bg-[#06B6D4]/12 border-[#06B6D4]/45 text-[#F8FAFC]'
                            : 'bg-[#141B29] border-border-subtle text-[#94A3B8]'
                        }`}
                      >
                        <span className="flex items-center gap-1.5">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={(e) =>
                              setEditProjections((prev) => ({ ...prev, [proj.id]: e.target.checked }))
                            }
                            className="accent-[#06B6D4]"
                          />
                          <span>{proj.label}</span>
                        </span>
                        <span className="text-[10px] text-text-muted tabular-nums">{formatBytes(bytes)}</span>
                      </label>
                    );
                  })}
                </div>
              </div>

              {/* Surgical Weight Operations */}
              <div className="space-y-2.5 pt-2 border-t border-border-subtle">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-mono uppercase tracking-wider text-[#94A3B8]">
                    Expert Weight Transforms
                  </span>
                  <span className="text-[10px] font-mono text-text-muted">One-click presets</span>
                </div>

                {/* Quick Surgical Presets */}
                <div className="grid grid-cols-4 gap-1 text-[10px] font-mono">
                  <ChipButton
                    disabled={selectedEditProjs.length === 0 || Boolean(busyLabel)}
                    onClick={() =>
                      void runAsyncAction('Dampening expert ×0.75…', () =>
                        editMoeExpert(selectedLayer, selectedExpert, selectedEditProjs, { kind: 'scale', factor: 0.75 }),
                      )
                    }
                    className="px-1 text-[#CBD5E1] hover:text-[#F8FAFC]"
                  >
                    ×0.75
                  </ChipButton>
                  <ChipButton
                    disabled={selectedEditProjs.length === 0 || Boolean(busyLabel)}
                    onClick={() =>
                      void runAsyncAction('Boosting expert ×1.25…', () =>
                        editMoeExpert(selectedLayer, selectedExpert, selectedEditProjs, { kind: 'scale', factor: 1.25 }),
                      )
                    }
                    className="px-1 text-[#22D3EE]"
                  >
                    ×1.25
                  </ChipButton>
                  <ChipButton
                    disabled={selectedEditProjs.length === 0 || Boolean(busyLabel)}
                    onClick={() =>
                      void runAsyncAction('Pruning bottom 20% weights…', () =>
                        editMoeExpert(selectedLayer, selectedExpert, selectedEditProjs, {
                          kind: 'prune_percent',
                          percent: 20,
                        }),
                      )
                    }
                    className="px-1 text-[#FDE68A]"
                  >
                    Prune 20%
                  </ChipButton>
                  <ChipButton
                    disabled={selectedEditProjs.length === 0 || Boolean(busyLabel)}
                    onClick={() =>
                      void runAsyncAction('Clamping outliers ±0.5…', () =>
                        editMoeExpert(selectedLayer, selectedExpert, selectedEditProjs, {
                          kind: 'clamp',
                          min: -0.5,
                          max: 0.5,
                        }),
                      )
                    }
                    className="px-1 text-[#CBD5E1] hover:text-[#F8FAFC]"
                  >
                    Clamp ±0.5
                  </ChipButton>
                </div>

                <div className="flex items-center gap-2">
                  <span className="text-xs font-mono text-[#CBD5E1] w-20 shrink-0">Scale ×</span>
                  <input
                    type="number"
                    step="0.05"
                    value={scaleFactor}
                    onChange={(e) => setScaleFactor(e.target.value)}
                    aria-label="Scale factor"
                    className="flex-1 min-w-0 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-[#F8FAFC] tabular-nums"
                  />
                  <button
                    type="button"
                    disabled={selectedEditProjs.length === 0 || Boolean(busyLabel)}
                    onClick={() => {
                      const factor = Number.parseFloat(scaleFactor);
                      if (!Number.isFinite(factor)) return;
                      void runAsyncAction('Applying expert scale…', () =>
                        editMoeExpert(selectedLayer, selectedExpert, selectedEditProjs, { kind: 'scale', factor }),
                      );
                    }}
                    className="px-3 py-1 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold disabled:opacity-40 cursor-pointer"
                  >
                    Scale
                  </button>
                </div>

                <div className="flex items-center gap-2">
                  <span className="text-xs font-mono text-[#CBD5E1] w-20 shrink-0">Prune %</span>
                  <input
                    type="number"
                    min={1}
                    max={99}
                    step={5}
                    value={prunePercent}
                    onChange={(e) => setPrunePercent(e.target.value)}
                    aria-label="Prune bottom percent"
                    className="flex-1 min-w-0 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-[#F8FAFC] tabular-nums"
                  />
                  <button
                    type="button"
                    disabled={selectedEditProjs.length === 0 || Boolean(busyLabel)}
                    onClick={() => {
                      const pct = Number.parseFloat(prunePercent);
                      if (!Number.isFinite(pct)) return;
                      void runAsyncAction('Pruning expert weights…', () =>
                        editMoeExpert(selectedLayer, selectedExpert, selectedEditProjs, {
                          kind: 'prune_percent',
                          percent: pct,
                        }),
                      );
                    }}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-medium text-[#E2E8F0] disabled:opacity-40 cursor-pointer"
                  >
                    <Scissors className="w-3 h-3 text-[#F59E0B]" aria-hidden="true" />
                    <span>Prune</span>
                  </button>
                </div>

                <div className="flex items-center gap-2">
                  <span className="text-xs font-mono text-[#CBD5E1] w-20 shrink-0">Clamp ±</span>
                  <input
                    type="number"
                    step="0.05"
                    min={0.01}
                    value={clampLimit}
                    onChange={(e) => setClampLimit(e.target.value)}
                    aria-label="Clamp absolute limit"
                    className="flex-1 min-w-0 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-[#F8FAFC] tabular-nums"
                  />
                  <button
                    type="button"
                    disabled={selectedEditProjs.length === 0 || Boolean(busyLabel)}
                    onClick={() => {
                      const lim = Math.abs(Number.parseFloat(clampLimit));
                      if (!Number.isFinite(lim) || lim <= 0) return;
                      void runAsyncAction('Clamping expert weights…', () =>
                        editMoeExpert(selectedLayer, selectedExpert, selectedEditProjs, {
                          kind: 'clamp',
                          min: -lim,
                          max: lim,
                        }),
                      );
                    }}
                    className="px-2.5 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-medium text-[#E2E8F0] disabled:opacity-40 cursor-pointer"
                  >
                    Clamp
                  </button>
                </div>

                <div className="flex items-center gap-2">
                  <span className="text-xs font-mono text-[#CBD5E1] w-20 shrink-0">Noise σ</span>
                  <input
                    type="number"
                    step="0.005"
                    min={0.0001}
                    value={noiseSigma}
                    onChange={(e) => setNoiseSigma(e.target.value)}
                    aria-label="Gaussian noise sigma"
                    className="flex-1 min-w-0 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-[#F8FAFC] tabular-nums"
                  />
                  <button
                    type="button"
                    disabled={selectedEditProjs.length === 0 || Boolean(busyLabel)}
                    onClick={() => {
                      const sigma = Number.parseFloat(noiseSigma);
                      if (!Number.isFinite(sigma) || sigma <= 0) return;
                      void runAsyncAction('Injecting expert noise…', () =>
                        editMoeExpert(selectedLayer, selectedExpert, selectedEditProjs, {
                          kind: 'gaussian_noise',
                          sigma,
                          seed: selectedLayer * 1009 + selectedExpert * 37 + 17,
                        }),
                      );
                    }}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-medium text-[#E2E8F0] disabled:opacity-40 cursor-pointer"
                  >
                    <Sparkles className="w-3 h-3 text-[#22D3EE]" aria-hidden="true" />
                    <span>Noise</span>
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-2 pt-1">
                  <button
                    type="button"
                    disabled={selectedEditProjs.length === 0 || Boolean(busyLabel)}
                    onClick={() =>
                      void runAsyncAction('Zero-ablating expert…', () =>
                        editMoeExpert(selectedLayer, selectedExpert, selectedEditProjs, { kind: 'ablate' }),
                      )
                    }
                    className="inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded bg-[#F43F5E]/15 hover:bg-[#F43F5E]/25 border border-[#F43F5E]/45 text-xs font-medium text-[#FDA4AF] disabled:opacity-40 cursor-pointer"
                  >
                    <ZapOff className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Zero-Ablate</span>
                  </button>
                  <button
                    type="button"
                    disabled={!expertStatus}
                    onClick={() => revertMoeExpert(selectedLayer, selectedExpert)}
                    className="inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-medium text-[#E2E8F0] disabled:opacity-35 cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Revert Expert</span>
                  </button>
                </div>
              </div>

              {/* Raw Binary Byte Hex Inspector & Surgical Patcher */}
              <div className="pt-3 border-t border-border-subtle space-y-2">
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-mono uppercase tracking-wider text-[#94A3B8]">
                    <Binary className="w-3.5 h-3.5 text-[#22D3EE]" aria-hidden="true" />
                    <span>Raw Binary Bytes</span>
                  </span>
                  <select
                    aria-label="Binary inspection projection"
                    value={hexProj}
                    onChange={(e) => setHexProj(e.target.value as MoEProjectionKey)}
                    className="bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-[11px] font-mono text-[#E2E8F0]"
                  >
                    {ALL_PROJECTIONS.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="text-[10px] font-mono text-text-muted tabular-nums">
                  Offset 0x{hexByteOffset.toString(16).toUpperCase()} · First 32 bytes (click byte to edit)
                </div>

                {hexPreview ? (
                  <ToggleGroup
                    ariaLabel="First 32 bytes of expert slice"
                    className="grid grid-cols-8 gap-1 p-2 rounded bg-[#07090E] border border-border-subtle font-mono text-[10px] tabular-nums"
                  >
                    {Array.from(hexPreview.subarray(0, 32)).map((b, idx) => {
                      const selectedByte = Number.parseInt(hexPatchByteIdx, 10) === idx;
                      const hex = b.toString(16).toUpperCase().padStart(2, '0');
                      return (
                        <ToggleChip
                          key={idx}
                          pressed={selectedByte}
                          onClick={() => {
                            setHexPatchByteIdx(String(idx));
                            setHexPatchValue(hex);
                          }}
                          className={`py-0.5 rounded text-center cursor-pointer ${
                            selectedByte
                              ?'bg-[#06B6D4] text-[#07090E] font-bold'
                              : 'text-[#CBD5E1] hover:bg-[#1E293B]'
                          }`}
                        >
                          {hex}
                        </ToggleChip>
                      );
                    })}
                  </ToggleGroup>
                ) : (
                  <div className="p-2 rounded bg-[#07090E] border border-border-subtle text-[11px] font-mono text-text-muted">
                    {hexLoading
                      ? 'Streaming raw slice bytes…'
                      : `No ${hexProj} projection tensor in this layer (0 B).`}
                  </div>
                )}

                <div className="flex items-center gap-1.5">
                  <input
                    type="number"
                    min={0}
                    value={hexPatchByteIdx}
                    onChange={(e) => setHexPatchByteIdx(e.target.value)}
                    aria-label="Byte index inside expert slice"
                    placeholder="Byte #"
                    className="w-20 bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-[#F8FAFC] tabular-nums"
                  />
                  <div className="control-shell flex items-center flex-1 bg-[#141B29] border rounded px-2 py-1">
                    <span className="text-[11px] font-mono text-text-muted mr-1">0x</span>
                    <input
                      type="text"
                      maxLength={2}
                      value={hexPatchValue}
                      onChange={(e) => setHexPatchValue(e.target.value.replace(/[^0-9a-fA-F]/g, '').toUpperCase())}
                      aria-label="New hex byte value"
                      className="w-full bg-transparent text-xs font-mono text-[#F8FAFC] uppercase"
                    />
                  </div>
                  <button
                    type="button"
                    disabled={Boolean(busyLabel)}
                    onClick={() => {
                      const byteIndex = Number.parseInt(hexPatchByteIdx, 10);
                      const newByteValue = Number.parseInt(hexPatchValue, 16);
                      if (!Number.isFinite(byteIndex) || !Number.isFinite(newByteValue)) return;
                      void runAsyncAction('Patching raw expert byte…', () =>
                        editMoeExpert(selectedLayer, selectedExpert, [hexProj], {
                          kind: 'patch_byte',
                          byteIndex,
                          newByteValue,
                        }),
                      );
                    }}
                    className="px-2.5 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#06B6D4]/50 text-xs font-mono text-[#22D3EE] cursor-pointer"
                  >
                    Patch
                  </button>
                </div>

                <button
                  type="button"
                  onClick={() => {
                    const resolved = resolveMoEProjectionTensor(activeLayerRec, hexProj, selectedExpert);
                    if (resolved) onOpenTensorInStudio(resolved.tensor.name);
                  }}
                  className="w-full mt-1 inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[11px] font-mono text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer"
                >
                  <ExternalLink className="w-3 h-3" aria-hidden="true" />
                  <span>Inspect Tensor in Studio</span>
                </button>
              </div>
            </>
          )}

          {/* TAB 2: CROSS-ARCHITECTURE SPECIFIC-EXPERT MIXER + BINARY COPY/PASTE */}
          {panelTab === 'transfer' && activeLayerRec && (
            <>
              {/* Native Cross-Architecture Specific-Expert Mixer (Inkling <-> Qwen, No MergeKit) */}
              <div className="p-3 rounded-md border border-[#A855F7]/45 bg-[#120F1C] space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-mono uppercase tracking-wider text-[#E9D5FF]">
                    <GitMerge className="w-3.5 h-3.5 text-[#C084FC]" aria-hidden="true" />
                    <span>Cross-Arch Expert Mixer</span>
                  </span>
                  <span className="text-[10px] font-mono text-[#C084FC]">Native · No MergeKit</span>
                </div>

                <p className="text-[11px] text-[#CBD5E1] leading-snug">
                  Extract a specific coupled SwiGLU neuron cluster from a different architecture (e.g., dense{' '}
                  <span className="font-mono text-[#E9D5FF]">Inkling 26B</span>) and transplant into{' '}
                  <span className="font-mono text-[#22D3EE]">
                    L{selectedLayer}·E{selectedExpert}
                  </span>
                  .
                </p>

                <label className="block space-y-1 text-[11px] font-mono">
                  <span className="text-[#94A3B8]">Donor Model (Different or Same Arch)</span>
                  <select
                    aria-label="Cross-architecture donor model"
                    value={donorDemoId}
                    onChange={(e) =>
                      setDonorDemoId(e.target.value as import('../core/expertStrategy').StrategyDonorId)
                    }
                    className="w-full bg-[#0B0F17] border border-control-border hover:border-control-border-hover rounded px-2 py-1.5 text-xs text-[#F8FAFC] focus:border-[#A855F7]"
                  >
                    {store.compareModel && (
                      <option value="custom_donor">
                        Loaded Local Donor · {store.compareModel.fileName} (Local Disk / Custom)
                      </option>
                    )}
                    {CROSS_ARCH_DONOR_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label} ({opt.archTag})
                      </option>
                    ))}
                  </select>
                </label>

                {donorSummary && (
                  <div className="px-2 py-1.5 rounded bg-[#0B0F17] border border-[#2D2545] font-mono text-[10px] text-[#CBD5E1] flex items-center justify-between gap-2 tabular-nums">
                    <span className="truncate">
                      {donorSummary.arch} {donorSummary.isDenseFFN ? 'Dense' : 'MoE'} [{donorSummary.ffnDim}×
                      {donorSummary.hiddenDim}]
                    </span>
                    <span className="text-[#C084FC] shrink-0">
                      → [{activeLayerRec.expertGateShape[0]}×{activeLayerRec.expertGateShape[1]}]
                    </span>
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2 text-[11px] font-mono">
                  <label className="space-y-1">
                    <span className="text-[10px] text-[#94A3B8]">
                      Donor Layer (0–{Math.max(0, (donorSummary?.layerCount ?? 48) - 1)})
                    </span>
                    <input
                      type="number"
                      aria-label="Donor layer index"
                      min={0}
                      max={Math.max(0, (donorSummary?.layerCount ?? 48) - 1)}
                      value={donorLayerIdx}
                      onChange={(e) => {
                        const v = Number.parseInt(e.target.value, 10);
                        if (Number.isFinite(v)) {
                          setDonorLayerIdx(Math.max(0, Math.min((donorSummary?.layerCount ?? 48) - 1, v)));
                        }
                      }}
                      className="w-full bg-[#0B0F17] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-[#F8FAFC] tabular-nums"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[10px] text-[#94A3B8]">
                      {donorSummary?.isDenseFFN ? 'SwiGLU Cluster #' : 'Donor Expert #'}{' '}
                      (0–{Math.max(0, (donorSummary?.slotsPerLayer ?? 32) - 1)})
                    </span>
                    <input
                      type="number"
                      aria-label="Donor slot or cluster index"
                      min={0}
                      max={Math.max(0, (donorSummary?.slotsPerLayer ?? 32) - 1)}
                      value={donorSlotIdx}
                      onChange={(e) => {
                        const v = Number.parseInt(e.target.value, 10);
                        if (Number.isFinite(v)) {
                          setDonorSlotIdx(Math.max(0, Math.min((donorSummary?.slotsPerLayer ?? 32) - 1, v)));
                        }
                      }}
                      className="w-full bg-[#0B0F17] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-[#F8FAFC] tabular-nums"
                    />
                  </label>
                </div>

                <label className="block space-y-1 text-[11px] font-mono">
                  <span className="text-[#94A3B8]">Subspace Alignment Bridge</span>
                  <select
                    aria-label="Cross-architecture alignment method"
                    value={alignmentMethod}
                    onChange={(e) => setAlignmentMethod(e.target.value as CrossArchAlignmentMethod)}
                    className="w-full bg-[#0B0F17] border border-control-border hover:border-control-border-hover rounded px-2 py-1.5 text-xs text-[#F8FAFC] focus:border-[#A855F7]"
                  >
                    {ALIGNMENT_BRIDGES.map((b) => (
                      <option key={b.id} value={b.id}>
                        {b.label}
                      </option>
                    ))}
                  </select>
                  <span className="block text-[10px] text-[#94A3B8] font-sans leading-snug">
                    {activeBridgeMeta.note}
                  </span>
                </label>

                {alignmentMethod === 'native_basis_alignment' && (
                  <div
                    className="rounded border border-[#06B6D4]/40 bg-[#0B0F17] p-2.5 space-y-2 text-[11px] font-mono"
                    data-testid="native-alignment-artifact-panel"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[#22D3EE] font-semibold">
                        weightlab.basis-alignment/1 Artifact
                      </span>
                      <label className="inline-flex items-center gap-1.5 px-2 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#06B6D4]/50 text-[10px] text-[#F8FAFC] cursor-pointer">
                        <FolderOpen className="w-3 h-3 text-[#22D3EE]" aria-hidden="true" />
                        <span>{nativeAlignmentArtifact ? 'Replace JSON' : 'Upload JSON'}</span>
                        <input
                          type="file"
                          accept=".json,application/json"
                          aria-label="Import native basis alignment artifact JSON"
                          className="sr-only"
                          onChange={(e: ChangeEvent<HTMLInputElement>) => {
                            const f = e.target.files?.[0];
                            if (f) {
                              void importNativeAlignmentArtifactFile(f);
                            }
                            e.target.value = '';
                          }}
                        />
                      </label>
                    </div>

                    {nativeAlignmentArtifact ? (
                      <div className="space-y-1 text-[10px] text-[#CBD5E1]">
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate text-[#F8FAFC]" title={nativeAlignmentArtifact.fileName}>
                            {nativeAlignmentArtifact.fileName}
                          </span>
                          <button
                            type="button"
                            onClick={clearNativeAlignmentArtifact}
                            className="text-[#94A3B8] hover:text-[#F87171] cursor-pointer shrink-0"
                            aria-label="Clear native alignment artifact"
                          >
                            <X className="w-3 h-3" aria-hidden="true" />
                          </button>
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="px-1.5 py-0.5 rounded bg-[#141B29] border border-border-subtle text-[#22D3EE]">
                            {nativeAlignmentArtifact.parsed.artifact.mode}
                          </span>
                          <span
                            className={`px-1.5 py-0.5 rounded border ${
                              nativeAlignmentArtifact.parsed.artifact.calibrated
                                ? 'bg-[#10B981]/15 border-[#10B981]/40 text-[#34D399]'
                                : 'bg-[#F59E0B]/15 border-[#F59E0B]/40 text-[#FBBF24]'
                            }`}
                          >
                            {nativeAlignmentArtifact.parsed.artifact.basisCorrespondence}
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-1 text-[#94A3B8] tabular-nums">
                          <span>
                            Hidden: {nativeAlignmentArtifact.parsed.srcHidden} → {nativeAlignmentArtifact.parsed.tgtHidden}
                          </span>
                          <span>
                            FFN: {nativeAlignmentArtifact.parsed.srcIntermediate} → {nativeAlignmentArtifact.parsed.tgtIntermediate}
                          </span>
                          <span>
                            outputRank: <strong className="text-[#F8FAFC]">{nativeAlignmentArtifact.parsed.outputRank}</strong>
                          </span>
                          <span>
                            inputRank: <strong className="text-[#F8FAFC]">{nativeAlignmentArtifact.parsed.inputRank}</strong>
                          </span>
                          <span>
                            Rep: {nativeAlignmentArtifact.parsed.representation} ({nativeAlignmentArtifact.parsed.artifact.matrixDtype})
                          </span>
                          <span>
                            minRank: {nativeAlignmentArtifact.parsed.rank}
                            {nativeAlignmentArtifact.parsed.artifact.rankIsLowerBound
                              ? ` (≥ cap ${nativeAlignmentArtifact.parsed.artifact.rankProbeCap ?? 64})`
                              : ''}
                          </span>
                        </div>
                      </div>
                    ) : (
                      <p className="text-[10px] text-[#94A3B8] font-sans leading-snug">
                        Upload a <code className="text-[#E2E8F0]">weightlab.basis-alignment/1</code> JSON generated by{' '}
                        <code className="text-[#E2E8F0]">weightlab-studio --align-expert</code> to inspect{' '}
                        <code className="text-[#E2E8F0]">outputRank</code>/<code className="text-[#E2E8F0]">inputRank</code> and correspondence before transplanting.
                      </p>
                    )}
                  </div>
                )}

                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="text-[#94A3B8]">Mix Strength α (RMS-Matched)</span>
                    <span className="text-[#E9D5FF] tabular-nums">{Math.round(crossArchAlpha * 100)}% Donor</span>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={1}
                    step={0.05}
                    value={crossArchAlpha}
                    onChange={(e) => setCrossArchAlpha(Number.parseFloat(e.target.value))}
                    aria-label="Cross-architecture mix alpha"
                    className="w-full accent-[#A855F7]"
                  />
                </div>

                {/* Activation-Calibrated Router Staging controls */}
                <div
                  className="p-2.5 rounded bg-[#0B0F17] border border-[#2D2545] space-y-2"
                  data-testid="router-calibration-controls"
                >
                  <label className="flex items-center justify-between gap-2 text-[11px] font-mono cursor-pointer">
                    <span className="text-[#E9D5FF]">Activation-Calibrated Router Row</span>
                    <input
                      type="checkbox"
                      checked={routerCalEnabled}
                      onChange={(e) => {
                        setRouterCalEnabled(e.target.checked);
                        setRouterCalError(null);
                      }}
                      aria-label="Enable activation-calibrated router staging"
                      data-testid="router-cal-toggle"
                      className="accent-[#A855F7]"
                    />
                  </label>

                  {routerCalEnabled && (
                    <div className="space-y-2 text-[10px] font-mono">
                      <label className="block space-y-1">
                        <span className="text-[#94A3B8]">
                          Target Activations BYOT JSON (required · fail-closed)
                        </span>
                        <input
                          type="file"
                          accept=".json,application/json"
                          aria-label="Target activations BYOT JSON"
                          data-testid="router-cal-target-byot-input"
                          onChange={(e) => void handleLoadRouterCalByotFile(e, 'target')}
                          className="block w-full text-[10px] text-[#CBD5E1] file:mr-2 file:px-2 file:py-1 file:rounded file:border-0 file:bg-[#1E293B] file:text-[#E9D5FF] file:cursor-pointer"
                        />
                        {effectiveTargetActivations ? (
                          <span className="block text-[#22D3EE] truncate">
                            Loaded: {effectiveTargetActivations.fileName} (
                            {effectiveTargetActivations.activations.samples.length}×
                            {effectiveTargetActivations.activations.samples[0]?.length ?? 0})
                          </span>
                        ) : (
                          <span className="block text-[#F59E0B]">
                            No target pairedActivations loaded — transplant will fail closed until supplied.
                          </span>
                        )}
                      </label>

                      {!donorSummary?.isDenseFFN && (
                        <label className="block space-y-1">
                          <span className="text-[#94A3B8]">
                            Donor Activations BYOT JSON (optional · Procrustes)
                          </span>
                          <input
                            type="file"
                            accept=".json,application/json"
                            aria-label="Donor activations BYOT JSON"
                            data-testid="router-cal-donor-byot-input"
                            onChange={(e) => void handleLoadRouterCalByotFile(e, 'donor')}
                            className="block w-full text-[10px] text-[#CBD5E1] file:mr-2 file:px-2 file:py-1 file:rounded file:border-0 file:bg-[#1E293B] file:text-[#E9D5FF] file:cursor-pointer"
                          />
                          {routerCalDonorAct && (
                            <span className="block text-[#22D3EE] truncate">
                              Donor: {routerCalDonorAct.fileName} (
                              {routerCalDonorAct.activations.samples.length}×
                              {routerCalDonorAct.activations.samples[0]?.length ?? 0})
                            </span>
                          )}
                        </label>
                      )}

                      <div className="grid grid-cols-3 gap-1.5">
                        <label className="space-y-0.5">
                          <span className="text-[#94A3B8]">Ridge λ</span>
                          <input
                            type="number"
                            step="any"
                            min={1e-6}
                            aria-label="Router calibration ridge lambda"
                            data-testid="router-cal-lambda-input"
                            value={routerCalRidgeLambda}
                            onChange={(e) => setRouterCalRidgeLambda(e.target.value)}
                            className="w-full bg-[#120F1C] border border-[#2D2545] rounded px-1.5 py-1 text-[#F8FAFC] tabular-nums"
                          />
                        </label>
                        <label className="space-y-0.5">
                          <span className="text-[#94A3B8]">Max Occ</span>
                          <input
                            type="number"
                            step="0.05"
                            min={0}
                            max={1}
                            placeholder="auto"
                            aria-label="Router calibration max top-k occupancy"
                            data-testid="router-cal-max-occ-input"
                            value={routerCalMaxOcc}
                            onChange={(e) => setRouterCalMaxOcc(e.target.value)}
                            className="w-full bg-[#120F1C] border border-[#2D2545] rounded px-1.5 py-1 text-[#F8FAFC] tabular-nums"
                          />
                        </label>
                        <label className="space-y-0.5">
                          <span className="text-[#94A3B8]">Max Mass</span>
                          <input
                            type="number"
                            step="0.05"
                            min={0.01}
                            max={0.99}
                            placeholder="auto"
                            aria-label="Router calibration max softmax mass"
                            data-testid="router-cal-max-mass-input"
                            value={routerCalMaxMass}
                            onChange={(e) => setRouterCalMaxMass(e.target.value)}
                            className="w-full bg-[#120F1C] border border-[#2D2545] rounded px-1.5 py-1 text-[#F8FAFC] tabular-nums"
                          />
                        </label>
                      </div>

                      {routerCalError && (
                        <div className="text-[#F87171] leading-snug" role="alert">
                          {routerCalError}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                <button
                  type="button"
                  disabled={
                    Boolean(busyLabel) ||
                    (alignmentMethod === 'native_basis_alignment' && !nativeAlignmentArtifact)
                  }
                  onClick={() =>
                    void runAsyncAction('Projecting & mixing cross-arch expert…', async () => {
                      let routerCalibration: CrossArchRouterCalibrationInput | undefined;
                      if (routerCalEnabled) {
                        const parsedLambda = Number.parseFloat(routerCalRidgeLambda);
                        const parsedMaxOcc =
                          routerCalMaxOcc.trim().length > 0 ? Number.parseFloat(routerCalMaxOcc) : undefined;
                        const parsedMaxMass =
                          routerCalMaxMass.trim().length > 0 ? Number.parseFloat(routerCalMaxMass) : undefined;
                        routerCalibration = {
                          targetActivations: effectiveTargetActivations?.activations ?? {
                            tensorName: activeLayerRec.routerTensor?.name ?? `blk.${selectedLayer}.ffn_gate_inp.weight`,
                            samples: [],
                          },
                          donorActivations: routerCalDonorAct?.activations,
                          activationProvenance: effectiveTargetActivations?.provenance,
                          ridgeLambda: Number.isFinite(parsedLambda) ? parsedLambda : undefined,
                          maxTopKOccupancy:
                            parsedMaxOcc !== undefined && Number.isFinite(parsedMaxOcc) ? parsedMaxOcc : undefined,
                          maxSoftmaxMass:
                            parsedMaxMass !== undefined && Number.isFinite(parsedMaxMass) ? parsedMaxMass : undefined,
                        };
                      }
                      const res = await mixCrossArchExpert({
                        donorDemoId,
                        donorLayerIndex: donorLayerIdx,
                        donorSlotIndex: donorSlotIdx,
                        targetLayerIndex: selectedLayer,
                        targetExpertIndex: selectedExpert,
                        alignmentMethod,
                        blendAlpha: crossArchAlpha,
                        nativeAlignmentArtifact:
                          alignmentMethod === 'native_basis_alignment'
                            ? nativeAlignmentArtifact?.parsed
                            : undefined,
                        routerCalibration,
                      });
                      if (res?.routerCalibration) {
                        setLastRouterCalReceipt(res.routerCalibration);
                      }
                    })
                  }
                  className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 rounded bg-[#A855F7] hover:bg-[#C084FC] text-[#07090E] text-xs font-semibold disabled:opacity-40 transition-colors cursor-pointer"
                >
                  <GitMerge className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>
                    Mix Donor L{donorLayerIdx}·#{donorSlotIdx} → L{selectedLayer}·E{selectedExpert}
                    {routerCalEnabled ? ' (+ Calibrated Router)' : ''}
                  </span>
                </button>

                {lastRouterCalReceipt && routerCalEnabled && (
                  <div
                    className={`p-2 rounded border font-mono text-[10px] space-y-1 ${
                      lastRouterCalReceipt.status === 'calibrated'
                        ? 'bg-[#071A15] border-[#10B981]/50 text-[#A7F3D0]'
                        : 'bg-[#1F0B10] border-[#EF4444]/50 text-[#FECACA]'
                    }`}
                    data-testid="router-cal-receipt"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="uppercase font-semibold">
                        Router: {lastRouterCalReceipt.status}
                      </span>
                      <span className="tabular-nums">
                        {lastRouterCalReceipt.routerUpdated ? 'staged' : 'unchanged'}
                      </span>
                    </div>
                    {lastRouterCalReceipt.postTopKOccupancy !== null &&
                      lastRouterCalReceipt.postMeanSoftmaxMass !== null && (
                        <div className="tabular-nums">
                          Occ: {((lastRouterCalReceipt.preTopKOccupancy ?? 0) * 100).toFixed(1)}% →{' '}
                          {(lastRouterCalReceipt.postTopKOccupancy * 100).toFixed(1)}% · Mass:{' '}
                          {((lastRouterCalReceipt.preMeanSoftmaxMass ?? 0) * 100).toFixed(1)}% →{' '}
                          {(lastRouterCalReceipt.postMeanSoftmaxMass * 100).toFixed(1)}%
                        </div>
                      )}
                    <div className="leading-snug opacity-90">{lastRouterCalReceipt.reason}</div>
                  </div>
                )}
              </div>

              {/* Same-Model / Same-Arch Binary Copy & Paste */}
              <div className="pt-3 border-t border-border-subtle space-y-2">
                <span className="text-[11px] font-mono uppercase tracking-wider text-[#94A3B8] block">
                  Same-Arch Binary Copy / Paste
                </span>
                <button
                  type="button"
                  disabled={Boolean(busyLabel)}
                  onClick={() =>
                    void runAsyncAction('Capturing expert binary…', () =>
                      copyMoeExpertBinary(selectedLayer, selectedExpert),
                    )
                  }
                  className="w-full inline-flex items-center justify-between px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#06B6D4]/50 text-xs font-mono text-[#F8FAFC] cursor-pointer"
                >
                  <span className="inline-flex items-center gap-2">
                    <ClipboardCopy className="w-3.5 h-3.5 text-[#22D3EE]" aria-hidden="true" />
                    <span>
                      Copy Expert L{selectedLayer} · E{selectedExpert}
                    </span>
                  </span>
                  <span className="text-[10px] text-[#94A3B8] tabular-nums">
                    {formatBytes(activeLayerRec.totalBytesPerExpert)}
                  </span>
                </button>

                <button
                  type="button"
                  disabled={Boolean(busyLabel)}
                  onClick={() =>
                    void runAsyncAction('Capturing full MoE layer binary…', () => copyMoeLayerBinary(selectedLayer))
                  }
                  className="w-full inline-flex items-center justify-between px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-mono text-[#E2E8F0] cursor-pointer"
                >
                  <span className="inline-flex items-center gap-2">
                    <Layers className="w-3.5 h-3.5 text-[#F59E0B]" aria-hidden="true" />
                    <span>Copy Full Layer blk.{selectedLayer}</span>
                  </span>
                  <span className="text-[10px] text-[#94A3B8] tabular-nums">{activeLayerRec.expertCount}E</span>
                </button>

                {moeClipboard ? (
                  <div className="p-2.5 rounded border border-[#E879F9]/45 bg-[#151120] space-y-1.5 text-[11px] font-mono">
                    <div className="flex items-center justify-between text-[#F5D0FE]">
                      <strong>
                        {moeClipboard.kind === 'full_layer'
                          ? `Full Layer blk.${moeClipboard.sourceLayerIndex} (${moeClipboard.expertCount}E)`
                          : `Expert L${moeClipboard.sourceLayerIndex} · E${moeClipboard.sourceExpertIndex}`}
                      </strong>
                      <button
                        type="button"
                        onClick={clearMoeClipboard}
                        className="text-[#94A3B8] hover:text-[#FDA4AF] inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" aria-hidden="true" />
                        <span>Clear</span>
                      </button>
                    </div>
                    <div className="text-[#CBD5E1] truncate">{moeClipboard.sourceModelFileName}</div>
                    <div
                      className={`pt-1 border-t border-[#E879F9]/25 flex items-center gap-1.5 ${
                        compatibility.mode ==='exact_binary'
                          ? 'text-[#34D399]'
                          : compatibility.mode === 'adapted_requant'
                            ? 'text-[#FDE68A]'
                            : 'text-[#FDA4AF]'
                      }`}
                    >
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      <span>{compatibility.summary}</span>
                    </div>

                    <div className="grid grid-cols-2 gap-1.5 pt-1">
                      <label className="flex flex-col gap-0.5">
                        <span className="text-[10px] text-[#94A3B8]">Target L</span>
                        <input
                          type="number"
                          min={minLayer}
                          max={maxLayer}
                          value={pasteTargetLayer}
                          onChange={(e) => {
                            const v = Number.parseInt(e.target.value, 10);
                            if (Number.isFinite(v)) setPasteTargetLayer(Math.max(minLayer, Math.min(maxLayer, v)));
                          }}
                          className="bg-[#0B0F17] border border-control-border hover:border-control-border-hover rounded px-2 py-0.5 text-[#F8FAFC] tabular-nums"
                        />
                      </label>
                      {moeClipboard.kind !== 'full_layer' && (
                        <label className="flex flex-col gap-0.5">
                          <span className="text-[10px] text-[#94A3B8]">Target E</span>
                          <input
                            type="number"
                            min={0}
                            max={moeArchitecture.expertsPerLayer - 1}
                            value={pasteTargetExpert}
                            onChange={(e) => {
                              const v = Number.parseInt(e.target.value, 10);
                              if (Number.isFinite(v)) {
                                const clamped = Math.max(0, Math.min(moeArchitecture.expertsPerLayer - 1, v));
                                setPasteTargetExpert(clamped);
                                if (pasteTargetExpertEnd < clamped) setPasteTargetExpertEnd(clamped);
                              }
                            }}
                            className="bg-[#0B0F17] border border-control-border hover:border-control-border-hover rounded px-2 py-0.5 text-[#F8FAFC] tabular-nums"
                          />
                        </label>
                      )}
                    </div>

                    {moeClipboard.kind !== 'full_layer' && (
                      <div className="flex items-center justify-between gap-2 text-[10px]">
                        <label className="inline-flex items-center gap-1.5 text-[#CBD5E1] cursor-pointer">
                          <input
                            type="checkbox"
                            checked={pasteUseRange}
                            onChange={(e) => setPasteUseRange(e.target.checked)}
                            className="accent-[#06B6D4]"
                          />
                          <span>Range to E#</span>
                        </label>
                        {pasteUseRange && (
                          <input
                            type="number"
                            min={pasteTargetExpert}
                            max={moeArchitecture.expertsPerLayer - 1}
                            value={pasteTargetExpertEnd}
                            onChange={(e) => {
                              const v = Number.parseInt(e.target.value, 10);
                              if (Number.isFinite(v)) {
                                setPasteTargetExpertEnd(
                                  Math.max(pasteTargetExpert, Math.min(moeArchitecture.expertsPerLayer - 1, v)),
                                );
                              }
                            }}
                            aria-label="Paste end expert index"
                            className="w-16 bg-[#0B0F17] border border-control-border hover:border-control-border-hover rounded px-1.5 py-0.5 text-right text-[#F8FAFC] tabular-nums"
                          />
                        )}
                      </div>
                    )}

                    <ToggleGroup ariaLabel="Paste target projections" className="grid grid-cols-4 gap-1">
                      {ALL_PROJECTIONS.map((p) => {
                        const on = pasteProjections[p.id];
                        return (
                          <ToggleChip
                            key={p.id}
                            pressed={on}
                            onClick={() => setPasteProjections((prev) => ({ ...prev, [p.id]: !prev[p.id] }))}
                            className={`py-0.5 rounded border text-[10px] cursor-pointer ${
                              on
                                ? 'bg-[#E879F9]/20 border-[#E879F9]/50 text-[#F5D0FE]'
                                : 'bg-[#0B0F17] border-control-border hover:border-control-border-hover text-text-muted'
                            }`}
                          >
                            {p.label}
                          </ToggleChip>
                        );
                      })}
                    </ToggleGroup>

                    {moeClipboard.kind !== 'full_layer' && (
                      <div className="space-y-0.5">
                        <div className="flex items-center justify-between text-[10px]">
                          <span className="text-[#94A3B8]">Splice Blend α</span>
                          <span className="text-[#22D3EE] tabular-nums">
                            {pasteBlendAlpha >= 0.999 ? '1.00 (Verbatim)' : pasteBlendAlpha.toFixed(2)}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0.05}
                          max={1}
                          step={0.05}
                          value={pasteBlendAlpha}
                          onChange={(e) => setPasteBlendAlpha(Number.parseFloat(e.target.value))}
                          aria-label="Paste blend alpha"
                          className="w-full accent-[#06B6D4]"
                        />
                      </div>
                    )}

                    <button
                      type="button"
                      disabled={selectedPasteProjs.length === 0 || Boolean(busyLabel)}
                      onClick={() =>
                        void runAsyncAction('Splicing binary weights into target…', async () => {
                          await pasteMoeClipboard(pasteTargetLayer, pasteTargetExpert, {
                            projections: selectedPasteProjs,
                            blendAlpha: moeClipboard.kind === 'full_layer' ? 1.0 : pasteBlendAlpha,
                            targetExpertEnd: pasteUseRange ? pasteTargetExpertEnd : pasteTargetExpert,
                          });
                          setSelectedLayer(pasteTargetLayer);
                          setSelectedExpert(pasteTargetExpert);
                        })
                      }
                      className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold disabled:opacity-40 cursor-pointer"
                    >
                      <ClipboardPaste className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>
                        {moeClipboard.kind === 'full_layer'
                          ? `Paste Full Layer → blk.${pasteTargetLayer}`
                          : pasteUseRange && pasteTargetExpertEnd > pasteTargetExpert
                            ? `Paste Binary → L${pasteTargetLayer}·E${pasteTargetExpert}–E${pasteTargetExpertEnd}`
                            : `Paste Binary → L${pasteTargetLayer}·E${pasteTargetExpert}`}
                      </span>
                    </button>
                  </div>
                ) : (
                  <div className="p-2.5 rounded border border-dashed border-border-subtle bg-[#0B0F17] text-[10px] font-mono text-text-muted">
                    Copy an expert or full layer above, switch to another Qwen MoE checkpoint below, and paste verbatim
                    binary bytes.
                  </div>
                )}

                {/* Quick Switch Same-Arch Destination Model */}
                <div className="grid grid-cols-1 gap-1 pt-1">
                  {moePresets.map((p) => {
                    const isCurrent = activeDemoId === p.id;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        disabled={isCurrent}
                        onClick={() => switchDemo(p.id)}
                        className={`flex items-center justify-between px-2.5 py-1 rounded border text-[11px] font-mono transition-colors ${
                          isCurrent
                            ? 'bg-[#06B6D4]/12 border-[#06B6D4]/45 text-[#22D3EE] cursor-default'
                            : 'bg-[#141B29] hover:bg-[#1E293B] border-control-border hover:border-control-border-hover text-[#E2E8F0] cursor-pointer'
                        }`}
                      >
                        <span className="truncate">{p.label}</span>
                        <span className="text-[10px] shrink-0 ml-2">{isCurrent ? 'Active' : 'Switch →'}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Export Section */}
              <div className="pt-3 border-t border-border-subtle space-y-1.5">
                <button
                  type="button"
                  onClick={() => void openValidatedWmapModal()}
                  className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded bg-[#06B6D4]/15 hover:bg-[#06B6D4]/25 border border-[#06B6D4]/55 text-xs font-mono text-[#22D3EE] cursor-pointer"
                >
                  <ShieldCheck className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Validate &amp; Export MoE .wmap ({expertSliceOverlays.size} patches)</span>
                </button>
                <button
                  type="button"
                  onClick={onOpenExport}
                  className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-mono text-[#CBD5E1] cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5 text-[#94A3B8]" aria-hidden="true" />
                  <span>Export Full Patched Checkpoint</span>
                </button>
              </div>
            </>
          )}

          {/* TAB 3: EXPERT STRATEGY BUILDER & LAYER ALIGNMENT MAP */}
          {panelTab === 'strategy' && (
            <MoEStrategyPanel
              moeArchitecture={moeArchitecture}
              moeHealthReport={moeHealthReport}
              selectedLayer={selectedLayer}
              selectedExpert={selectedExpert}
              editRevision={journal.length + hydrationRevision}
              isReadOnly={Boolean(model?.isReadOnly)}
              busyLabel={busyLabel}
              hasCustomDonor={Boolean(store.compareModel)}
              customDonorLabel={store.compareModel?.fileName}
              nativeAlignmentArtifact={nativeAlignmentArtifact}
              onImportNativeAlignmentArtifact={importNativeAlignmentArtifactFile}
              onClearNativeAlignmentArtifact={clearNativeAlignmentArtifact}
              onSelectExpert={handleSelectExpert}
              buildMoeLayerAlignmentMap={buildMoeLayerAlignmentMap}
              evaluateMoeAlignedLayerExperts={evaluateMoeAlignedLayerExperts}
              queuedExternalRule={queuedStrategyRule}
              onConsumeQueuedRule={() => setQueuedStrategyRule(null)}
              onExecuteStrategy={async (plan) => {
                await runAsyncAction(
                  `Executing strategy (${plan.uniqueExpertsCount} experts)…`,
                  async () => {
                    const res = await executeMoeExpertStrategy(plan);
                    if (res && plan.operations[0]) {
                      handleSelectExpert(
                        plan.operations[0].targetLayerIndex,
                        plan.operations[0].targetExpertIndex,
                      );
                    }
                  },
                );
              }}
            />
          )}

          {/* TAB 4: COMPARATIVE EXPERT PROFILE (DUAL-MODEL ACTIVATION OVERLAY) */}
          {panelTab === 'profile' && (
            <ComparativeExpertProfileView
              moeArchitecture={moeArchitecture}
              selectedLayer={selectedLayer}
              selectedExpert={selectedExpert}
              donorDemoId={donorDemoId}
              onDonorDemoIdChange={setDonorDemoId}
              hasCustomDonor={Boolean(store.compareModel)}
              customDonorLabel={store.compareModel?.fileName}
              editRevision={journal.length + hydrationRevision}
              isReadOnly={Boolean(model?.isReadOnly)}
              compareMoeExpertProfiles={compareMoeExpertProfiles}
              findBestProfileDonorSlot={findBestProfileDonorSlot}
              onSendToStrategy={({
                donorDemoId: nextDonor,
                donorLayerIndex: nextDonorLayer,
                donorSlotIndex: nextDonorSlot,
                targetLayerIndex: nextTargetLayer,
                targetExpertIndex: nextTargetExpert,
                gateRatio,
                upRatio,
                downRatio,
                rmsEnergyMatch,
                alignmentMethod: nextMethod,
              }) => {
                const donorTag = nextDonor.includes('inkling')
                  ? 'Inkling'
                  : nextDonor.includes('coder')
                    ? 'Qwen-Coder'
                    : 'Donor';
                setQueuedStrategyRule({
                  id: `rule_prof_${Date.now()}_${nextTargetLayer}_${nextTargetExpert}`,
                  label: `Profile-Calibrated ${donorTag} blk.${nextDonorLayer} #${nextDonorSlot} → blk.${nextTargetLayer} E${nextTargetExpert}`,
                  enabled: true,
                  donorDemoId: nextDonor,
                  targetLayerStart: nextTargetLayer,
                  targetLayerEnd: nextTargetLayer,
                  targetExperts: [nextTargetExpert],
                  donorLayerMapping: 'fixed_layer',
                  fixedDonorLayer: nextDonorLayer,
                  donorSlotMapping: 'fixed_cluster',
                  donorSlotStart: nextDonorSlot,
                  alignmentMethod: nextMethod,
                  gateRatio,
                  upRatio,
                  downRatio,
                  rmsEnergyMatch,
                  tiesTrimPercent: 30,
                });
                setPanelTab('strategy');
              }}
              onJumpToMixer={({
                donorDemoId: nextDonor,
                donorLayerIndex: nextDonorLayer,
                donorSlotIndex: nextDonorSlot,
                targetLayerIndex: nextTargetLayer,
                targetExpertIndex: nextTargetExpert,
                alignmentMethod: nextMethod,
                alpha: nextAlpha,
              }) => {
                setDonorDemoId(nextDonor);
                setDonorLayerIdx(nextDonorLayer);
                setDonorSlotIdx(nextDonorSlot);
                handleSelectExpert(nextTargetLayer, nextTargetExpert);
                setAlignmentMethod(nextMethod);
                setCrossArchAlpha(nextAlpha);
                setPanelTab('transfer');
              }}
            />
          )}

          {/* TAB 4: EXPERT EVALUATOR (KL-DIVERGENCE) & STRUCTURAL COMPATIBILITY CHECKER */}
          {panelTab === 'eval' && (
            <MoEExpertEvaluatorPanel
              activeDemoId={activeDemoId}
              moeArchitecture={moeArchitecture}
              selectedLayer={selectedLayer}
              selectedExpert={selectedExpert}
              editRevision={journal.length + hydrationRevision}
              isReadOnly={Boolean(model?.isReadOnly)}
              onSelectExpert={handleSelectExpert}
              evaluateMoeLayerKL={evaluateMoeLayerKL}
              evaluateMoeCrossLayerKLTrend={evaluateMoeCrossLayerKLTrend}
              checkMoeStructuralCompatibility={checkMoeStructuralCompatibility}
              generateMoeSwapConfidence={generateMoeSwapConfidence}
              onQuickAblateExpert={async (layerIdx, expertIdx) => {
                await runAsyncAction(`Ablating blk.${layerIdx} · E${expertIdx}…`, async () => {
                  await editMoeExpert(layerIdx, expertIdx, ['gate', 'up', 'down'], { kind: 'ablate' });
                });
              }}
              onQuickRevertExpert={(layerIdx, expertIdx) => {
                revertMoeExpert(layerIdx, expertIdx);
              }}
              onJumpToMixer={({
                donorDemoId: nextDonor,
                donorLayerIndex: nextDonorLayer,
                targetLayerIndex: nextTargetLayer,
                targetExpertIndex: nextTargetExpert,
                alignmentMethod: nextMethod,
                alpha: nextAlpha,
              }) => {
                setDonorDemoId(nextDonor);
                setDonorLayerIdx(nextDonorLayer);
                handleSelectExpert(nextTargetLayer, nextTargetExpert);
                if (nextMethod) setAlignmentMethod(nextMethod);
                if (nextAlpha !== undefined) setCrossArchAlpha(nextAlpha);
                setPanelTab('transfer');
              }}
            />
          )}

          {/* TAB: UNIVERSAL LOSSLESS .MOEX EXPERT EXTRACTOR & VAULT */}
          {panelTab === 'moex' && model && (
            <MoEXExtractorPanel
              model={model}
              moeArchitecture={moeArchitecture}
              selectedLayer={selectedLayer}
              selectedExpert={selectedExpert}
              vaultEntries={moexSessionVault}
              onExtractMoex={extractMoeExpertsToMoex}
              onImportMoexFile={importLocalMoexFile}
              onInjectMoexExpert={injectMoexExpertIntoActiveModel}
              onOpenArchiveInStudio={openMoexArchiveInStudio}
            />
          )}

          {/* TAB 6: RESEARCH-BACKED EXPERT HEALTH DIAGNOSTICS (HT-SR α + REAP + HOPE + MESA) */}
          {panelTab === 'health' && moeHealthReport && (
            <MoEHealthPanel
              moeArchitecture={moeArchitecture}
              moeHealthReport={moeHealthReport}
              selectedLayer={selectedLayer}
              selectedExpert={selectedExpert}
              modifiedExperts={modifiedExperts}
              editRevision={journal.length + hydrationRevision}
              busyLabel={busyLabel}
              isReadOnly={Boolean(model?.isReadOnly)}
              onSelectExpert={handleSelectExpert}
              onInspectDeepHealth={inspectMoeExpertDeepHealth}
              onScanLayerDeepHealth={scanMoeLayerDeepHealth}
              onCopyExpert={async (layerIdx, expertIdx) => {
                await runAsyncAction(`Copying L${layerIdx}·E${expertIdx}…`, () =>
                  copyMoeExpertBinary(layerIdx, expertIdx),
                );
              }}
              onAblateExpert={async (layerIdx, expertIdx) => {
                await runAsyncAction(`Zero-ablating L${layerIdx}·E${expertIdx}…`, () =>
                  editMoeExpert(layerIdx, expertIdx, ['gate', 'up', 'down'], { kind: 'ablate' }),
                );
              }}
              onRevertExpert={revertMoeExpert}
              onRepairWithDonor={async (layerIdx, expertIdx) => {
                await runAsyncAction(`Repairing L${layerIdx}·E${expertIdx} with Inkling 26B…`, () =>
                  mixCrossArchExpert({
                    donorDemoId: 'inkling_26b_nvfp4',
                    donorLayerIndex: Math.max(0, layerIdx),
                    donorSlotIndex: expertIdx % 32,
                    targetLayerIndex: layerIdx,
                    targetExpertIndex: expertIdx,
                    alignmentMethod: 'coupled_svd_procrustes',
                    blendAlpha: 0.7,
                  }),
                );
              }}
              onSendRemediationToStrategy={(rule) => {
                setQueuedStrategyRule(rule);
                setPanelTab('strategy');
              }}
              onJumpToMixer={({
                donorDemoId: nextDonor,
                donorLayerIndex: nextDonorLayer,
                targetLayerIndex: nextTargetLayer,
                targetExpertIndex: nextTargetExpert,
                alignmentMethod: nextMethod,
                alpha: nextAlpha,
              }) => {
                setDonorDemoId(nextDonor);
                setDonorLayerIdx(nextDonorLayer);
                handleSelectExpert(nextTargetLayer, nextTargetExpert);
                setAlignmentMethod(nextMethod);
                setCrossArchAlpha(nextAlpha);
                setPanelTab('transfer');
              }}
            />
          )}

          {/* TAB 4: ALL EXPERTS ROSTER FOR CURRENT LAYER */}
          {panelTab === 'roster' && activeLayerRec && (
            <div className="space-y-2.5">
              <div className="flex items-center gap-1.5">
                <FormField
                  label={`Search experts in layer ${selectedLayer}`}
                  srOnlyLabel
                  className="control-shell flex-1 flex items-center gap-1.5 bg-[#141B29] border rounded px-2 py-1"
                >
                  {(id) => (
                    <>
                      <Search className="w-3.5 h-3.5 text-text-muted" aria-hidden="true" />
                      <input
                        id={id}
                        type="text"
                        value={rosterSearch}
                        onChange={(e) => setRosterSearch(e.target.value)}
                        placeholder={`Search ${activeLayerRec.expertCount} experts in L${selectedLayer}…`}
                        className="w-full bg-transparent text-xs font-mono text-[#F8FAFC] placeholder:text-text-muted"
                      />
                    </>
                  )}
                </FormField>
                <select
                  aria-label="Sort experts roster"
                  value={rosterSort}
                  onChange={(e) =>
                    setRosterSort(e.target.value as 'index' | 'quality_asc' | 'quality_desc' | 'router_desc')
                  }
                  className="bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-[11px] font-mono text-[#CBD5E1] focus:border-[#06B6D4]"
                >
                  <option value="index">Idx ↑</option>
                  <option value="quality_asc">Q ↑</option>
                  <option value="quality_desc">Q ↓</option>
                  <option value="router_desc">Gate ↓</option>
                </select>
              </div>

              <ToggleGroup ariaLabel="Filter layer experts" className="grid grid-cols-4 gap-1 text-[10px] font-mono">
                {(
                  [
                    { id: 'all', label: `All (${activeLayerRec.expertCount})` },
                    { id: 'changed', label: `Δ Base (${changedCount})` },
                    { id: 'topk', label: `Top-K (${activeLayerRec.expertsUsed})` },
                    { id: 'bad', label: 'Bad' },
                  ] as const
                ).map((f) => (
                  <ToggleChip
                    key={f.id}
                    pressed={rosterFilter === f.id}
                    onClick={() => setRosterFilter(f.id)}
                    className={`py-1 rounded border cursor-pointer ${
                      rosterFilter === f.id
                        ? 'bg-[#06B6D4]/15 border-[#06B6D4]/50 text-[#22D3EE]'
                        : 'bg-[#141B29] border-control-border hover:border-control-border-hover text-[#94A3B8]'
                    }`}
                  >
                    {f.label}
                  </ToggleChip>
                ))}
              </ToggleGroup>

              <div
                role="list"
                aria-label="All experts roster"
                className="divide-y divide-[#1E293B] border border-border-subtle rounded bg-[#0B0F17]"
              >
                {rosterEntries.length === 0 ? (
                  <div className="p-4 text-center text-xs font-mono text-text-muted">No experts match filter.</div>
                ) : (
                  rosterEntries.map((item) => {
                    const isSel = item.e === selectedExpert;
                    const statusText = item.status
                      ? item.byteDiffPct !== undefined
                        ? `delta ${item.byteDiffPct.toFixed(0)} percent`
                        : item.status
                      : item.isTopK
                        ? 'Top-K'
                        : '';
                    const selectLabel = `Select layer ${activeLayerRec.layerIndex} expert E${item.e}${item.qualityScore != null ? `, quality ${item.qualityScore}` : ''}${statusText ? `, ${statusText}` : ''}`;
                    return (
                      <SelectableRosterRow
                        key={item.e}
                        selected={isSel}
                        onSelect={() => handleSelectExpert(activeLayerRec.layerIndex, item.e)}
                        selectAriaLabel={selectLabel}
                        className={`px-2 py-1 text-xs font-mono ${
                          isSel ? 'bg-[#06B6D4]/15 text-[#F8FAFC]' : 'hover:bg-[#141B29] text-[#CBD5E1]'
                        }`}
                        selectButtonClassName="px-0.5 py-0.5"
                        actions={
                          <button
                            type="button"
                            aria-label={`Copy layer ${activeLayerRec.layerIndex} expert E${item.e} binary`}
                            title={`Copy L${activeLayerRec.layerIndex}·E${item.e} binary`}
                            onClick={() => {
                              void runAsyncAction('Copying expert binary…', () =>
                                copyMoeExpertBinary(activeLayerRec.layerIndex, item.e),
                              );
                            }}
                            className="p-1 rounded hover:bg-[#1E293B] text-text-muted hover:text-[#22D3EE] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#22D3EE]"
                          >
                            <ClipboardCopy className="w-3 h-3" aria-hidden="true" />
                          </button>
                        }
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <span className={`tabular-nums w-9 ${isSel ?'text-[#22D3EE] font-bold' : ''}`}>
                            E{item.e}
                          </span>
                          <div className="w-12 h-1.5 rounded-full bg-[#1E293B] overflow-hidden shrink-0" aria-hidden="true">
                            <div
                              className={`h-full ${
                                item.status ==='cross_arch_mixed'
                                  ? 'bg-[#A855F7]'
                                  : item.status === 'pasted'
                                    ? 'bg-[#E879F9]'
                                    : item.status === 'edited'
                                      ? 'bg-[#F59E0B]'
                                      : item.status === 'ablated'
                                        ? 'bg-[#F43F5E]'
                                        : item.isTopK
                                          ? 'bg-[#34D399]'
                                          : 'bg-[#38BDF8]/60'
                              }`}
                              style={{ width: `${Math.max(4, Math.min(100, item.score * 100))}%` }}
                            />
                          </div>
                          {item.qualityScore != null ? (
                            <span
                              className={`text-[10px] tabular-nums ${
                                item.grade ==='best'
                                  ? 'text-[#34D399]'
                                  : item.grade === 'degrading'
                                    ? 'text-[#FDA4AF]'
                                    : 'text-text-muted'
                              }`}
                            >
                              Q{item.qualityScore}
                            </span>
                          ) : (
                            <span className="text-[10px] tabular-nums text-text-muted">n-a</span>
                          )}
                        </div>

                        <div className="flex items-center gap-1.5 shrink-0">
                          {item.status ? (
                            <span className="text-[10px] uppercase text-[#FDE68A] tabular-nums">
                              {item.byteDiffPct !== undefined ? `Δ${item.byteDiffPct.toFixed(0)}%` : item.status}
                            </span>
                          ) : item.isTopK ? (
                            <span className="text-[10px] text-[#34D399]">Top-K</span>
                          ) : null}
                        </div>
                      </SelectableRosterRow>
                    );
                  })
                )}
              </div>
            </div>
          )}
        </TabPanel>
      </aside>

      {/* Validated MoE .wmap v2 Export Modal */}
      <ModalDialog
        isOpen={wmapModalOpen}
        onClose={() => setWmapModalOpen(false)}
        ariaLabelledBy="moe-wmap-modal-title"
        testId="moe-wmap-modal"
        backdropClassName="backdrop:bg-[#05070C]/80"
      >
        <div className="w-[min(32rem,calc(100vw-2rem))] max-h-[calc(100vh-2rem)] overflow-y-auto rounded-lg border border-border-subtle bg-[#0E131D] shadow-2xl">
          <div className="px-5 py-3.5 border-b border-border-subtle bg-[#0B0F17] flex items-center justify-between">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-[#22D3EE]" aria-hidden="true" />
              <h3 id="moe-wmap-modal-title" className="text-sm font-semibold text-[#F8FAFC]">
                Validate &amp; Export MoE Configuration (.wmap v2)
              </h3>
            </div>
            <button
              type="button"
              aria-label="Close export modal"
              onClick={() => setWmapModalOpen(false)}
              className="p-1 rounded hover:bg-[#1E293B] text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

            <div className="p-5 space-y-4">
              <div className="grid grid-cols-3 gap-2 font-mono text-xs">
                <div className="p-2.5 rounded bg-[#0B0F17] border border-border-subtle">
                  <div className="text-[#94A3B8] text-[10px]">Changed Experts</div>
                  <div className="text-[#FDE68A] font-bold tabular-nums mt-0.5">{modifiedExperts.size}</div>
                </div>
                <div className="p-2.5 rounded bg-[#0B0F17] border border-border-subtle">
                  <div className="text-[#94A3B8] text-[10px]">Binary Patches</div>
                  <div className="text-[#22D3EE] font-bold tabular-nums mt-0.5">{expertSliceOverlays.size}</div>
                </div>
                <div className="p-2.5 rounded bg-[#0B0F17] border border-border-subtle">
                  <div className="text-[#94A3B8] text-[10px]">Cross-Model Ops</div>
                  <div className="text-[#E9D5FF] font-bold tabular-nums mt-0.5">
                    {moeTransfers.length + layerBinaryOverrides.size}
                  </div>
                </div>
              </div>

              {/* Validation Checks */}
              <div className="space-y-2">
                <div className="text-[11px] font-mono uppercase tracking-wider text-[#94A3B8]">
                  Cross-Model &amp; Binary Patch Validation
                </div>
                {wmapValidation ? (
                  <div className="divide-y divide-[#1E293B] border border-border-subtle rounded bg-[#0B0F17]">
                    {wmapValidation.checks.map((chk) => (
                      <div key={chk.id} className="px-3 py-2 flex items-start gap-2.5 text-xs">
                        {chk.passed ? (
                          <CheckCircle2 className="w-4 h-4 text-[#34D399] shrink-0 mt-0.5" aria-hidden="true" />
                        ) : (
                          <AlertTriangle className="w-4 h-4 text-[#F43F5E] shrink-0 mt-0.5" aria-hidden="true" />
                        )}
                        <div className="min-w-0">
                          <div className="font-mono font-semibold text-[#F8FAFC]">{chk.label}</div>
                          <div className="text-[11px] text-[#94A3B8] mt-0.5">{chk.detail}</div>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <InlineAlert
                    severity="info"
                    announceMode="none"
                    className="p-3 border-border-subtle bg-[#0B0F17] text-xs font-mono text-[#94A3B8]"
                  >
                    Running SHA-256 &amp; finite-weight validation across all binary patches…
                  </InlineAlert>
                )}

                {wmapValidation?.warnings.map((w, i) => (
                  <InlineAlert
                    key={i}
                    severity="warning"
                    announceMode="none"
                    className="px-3 py-2 text-[11px]"
                  >
                    {w}
                  </InlineAlert>
                ))}

                {wmapError && (
                  <InlineAlert severity="error" announceMode="none" className="px-3 py-2 text-[11px]">
                    {wmapError}
                  </InlineAlert>
                )}

                {wmapExportResult && (
                  <InlineAlert
                    severity="success"
                    announceMode="none"
                    className="px-3 py-2.5 font-mono text-[11px] text-[#A7F3D0] space-y-0.5"
                  >
                    <div className="font-semibold">Exported {wmapExportResult.fileName}</div>
                    <div>
                      Size {formatBytes(wmapExportResult.byteLength)} · {wmapExportResult.patchCount} SHA-256 binary
                      patches · {wmapExportResult.compressionRatio.toFixed(0)}× smaller than full checkpoint
                    </div>
                  </InlineAlert>
                )}
              </div>
            </div>

            <div className="px-5 py-3 border-t border-border-subtle bg-[#0B0F17] flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setWmapModalOpen(false)}
                className="px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-medium text-[#CBD5E1] cursor-pointer"
              >
                Close
              </button>
              <button
                type="button"
                disabled={!wmapValidation?.passed || Boolean(busyLabel)}
                onClick={() => void handleDownloadMoeWmap()}
                className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold disabled:opacity-40 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Download Validated .wmap</span>
              </button>
            </div>
          </div>
        </ModalDialog>
    </div>
  );
}
