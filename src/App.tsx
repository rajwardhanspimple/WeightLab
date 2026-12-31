import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  Box,
  Binary,
  PanelLeft,
  PanelRight,
  Maximize2,
  Minimize2,
  Grid2x2,
  Mountain,
  Network,
  Redo2,
  Share2,
  Table2,
  Undo2,
  X,
} from 'lucide-react';
import { InlineAlert } from './components/ui/InlineAlert';
import { LeftExplorer } from './components/shell/LeftExplorer';
import { LiveAnnouncer, useLiveAnnouncerControls } from './components/a11y/LiveAnnouncer';
import { getFocusableElements } from './components/ui/ModalDialog';
import { ProgressBar } from './components/ui/ProgressBar';
import { RightInspector } from './components/shell/RightInspector';
import { SkipLinks, SkipLinkTarget } from './components/a11y/SkipLinks';
import { TopBar } from './components/shell/TopBar';
import { UnsavedEditsDialog } from './components/editing/UnsavedEditsDialog';
import { TabList, TabPanel, useTabGroup } from './components/ui/TabList';
import { ActionButton, IconButton } from './components/ui';
import { WorkspaceHeader } from './components/shell/WorkspaceHeader';
import { ColormapName, formatBytes, formatParams } from './core/visualization/colormaps';
import { DEFAULT_STARTUP_DEMO_ID } from './data/demoModels';
import {
  formatShortcutLabel,
  resolveShortcutAction,
} from './core/interface/shortcuts';
import { useContrastMode } from './state/useContrastMode';
import { StudioLens, useWeightLabStore } from './state/useWeightLabStore';

// Phase 5 (WP 5.5): lazy-load non-core workspaces, 3D lenses, non-default 2D lenses, and export modal.
const FactualityInspector = lazy(() => import('./components/experts/FactualityInspector'));
const ExpertTranslation = lazy(() => import('./components/experts/ExpertTranslation'));
const DistributionView = lazy(() =>
  import('./components/inspection/DistributionView').then((m) => ({ default: m.DistributionView })),
);
const HeatmapCanvas = lazy(() =>
  import('./components/inspection/HeatmapCanvas').then((m) => ({ default: m.HeatmapCanvas })),
);
const NumericGrid = lazy(() =>
  import('./components/inspection/NumericGrid').then((m) => ({ default: m.NumericGrid })),
);
const LocalPhysicalMoEEntry=lazy(()=>import('./components/moe/PhysicalMoEWorkspace').then(m=>({default:m.LocalPhysicalMoEEntry})));
const MoEWorkspace = lazy(() =>
  import('./components/moe/MoEWorkspace').then((m) => ({ default: m.MoEWorkspace })),
);
const GradientsWorkspace = lazy(() =>
  import('./components/editing/GradientsWorkspace').then((m) => ({ default: m.GradientsWorkspace })),
);
const AblationWorkspace = lazy(() =>
  import('./components/editing/AblationWorkspace').then((m) => ({ default: m.AblationWorkspace })),
);
const DiffMergeWorkspace = lazy(() =>
  import('./components/editing/DiffMergeWorkspace').then((m) => ({ default: m.DiffMergeWorkspace })),
);
const MetadataLedgerWorkspace = lazy(() =>
  import('./components/editing/MetadataLedgerWorkspace').then((m) => ({ default: m.MetadataLedgerWorkspace })),
);
const ExportVerifyModal = lazy(() =>
  import('./components/editing/ExportVerifyModal').then((m) => ({ default: m.ExportVerifyModal })),
);
const CommandPalette = lazy(() =>
  import('./components/shell/CommandPalette').then((m) => ({ default: m.CommandPalette })),
);
const ShortcutHelpModal = lazy(() =>
  import('./components/shell/ShortcutHelpModal').then((m) => ({ default: m.ShortcutHelpModal })),
);
const BinaryStack = lazy(() => import('./components/inspection/BinaryStack'));
const Scene3DModel = lazy(() =>
  import('./components/spatial/Scene3DModel').then((m) => ({ default: m.Scene3DModel })),
);
const Scene3DNeurons = lazy(() =>
  import('./components/spatial/Scene3DNeurons').then((m) => ({ default: m.Scene3DNeurons })),
);
const Scene3DHeightmap = lazy(() =>
  import('./components/spatial/Scene3DHeightmap').then((m) => ({ default: m.Scene3DHeightmap })),
);
const Scene3DTensorEditor = lazy(() =>
  import('./components/spatial/Scene3DTensorEditor').then((m) => ({ default: m.Scene3DTensorEditor })),
);
const ArchitectureGraph = lazy(() =>
  import('./components/inspection/ArchitectureGraph').then((m) => ({ default: m.ArchitectureGraph })),
);

const Explore = lazy(() => import('./components/shell/Explore'));

const LENSES: { id: StudioLens; label: string; icon: typeof Mountain }[] = [
  { id: 'binary', label: 'Binary stack', icon: Binary },
  { id: '3d-model', label: '3D Model', icon: Box },
  { id: '3d-neurons', label: 'Neurons', icon: Share2 },
  { id: '3d-heightmap', label: 'Heightmap', icon: Mountain },
  { id: 'dag', label: 'DAG', icon: Network },
  { id: 'heatmap', label: 'Heatmap', icon: Grid2x2 },
  { id: 'distribution', label: 'Distribution', icon: BarChart3 },
  { id: 'grid', label: 'Grid', icon: Table2 },
];

function AppShell() {
  const store = useWeightLabStore();
  const [advanced, setAdvanced] = useState(false);
  const lensTabs = useTabGroup();
  const { announce, resetThrottle } = useLiveAnnouncerControls();
  const wasLoadingRef = useRef(false);
  const prevHydratingRef = useRef<string | null>(null);
  const { isHighContrast, toggleContrastMode } = useContrastMode();
  const [exportOpen, setExportOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [shortcutHelpOpen, setShortcutHelpOpen] = useState(false);
  const [editing3DTensorName, setEditing3DTensorName] = useState<string | null>(null);
  const [gradientLearningRate, setGradientLearningRate] = useState<number>(0.05);
  const [dismissedWarningModelId, setDismissedWarningModelId] = useState<string | null>(null);
  const missingShardsInputRef = useRef<HTMLInputElement>(null);
  // View-only panel preferences. The active model, tensor, editor selection,
  // and canvas instance remain owned by the existing Studio/store.
  const [compactStudio,setCompactStudio]=useState(()=>window.innerWidth<1180);
  const [leftPanel,setLeftPanel]=useState(true),[rightPanel,setRightPanel]=useState(false);
  const [compactPanel,setCompactPanel]=useState<'left'|'right'|null>(null);
  const [canvasFocus,setCanvasFocus]=useState(false);
  const explorerToggleRef = useRef<HTMLButtonElement>(null);
  const inspectorToggleRef = useRef<HTMLButtonElement>(null);
  const explorerPanelRef = useRef<HTMLDivElement>(null);
  const inspectorPanelRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const tensorSearchInputRef = useRef<HTMLInputElement>(null);
  const prevCompactPanelRef = useRef<'left' | 'right' | null>(null);
  useEffect(()=>{const resize=()=>setCompactStudio(window.innerWidth<1180);window.addEventListener('resize',resize);return()=>window.removeEventListener('resize',resize);},[]);
  const visibleLeft=!canvasFocus&&(compactStudio?compactPanel==='left':leftPanel),visibleRight=!canvasFocus&&(compactStudio?compactPanel==='right':rightPanel);
  const togglePane=(p:'left'|'right')=>{
    if(canvasFocus)setCanvasFocus(false);
    if(compactStudio)setCompactPanel(v=>canvasFocus?p:v===p?null:p);
    else if(p==='left')setLeftPanel(v=>canvasFocus?true:!v);
    else setRightPanel(v=>canvasFocus?true:!v);
  };


  const {
    model,
    activeDemoId,
    loadingMessage,
    loadingPercent,
    errorMessage,
    setErrorMessage,
    hasRetryableLoad,
    cancelActiveLoad,
    retryLastFailedLoad,
    toast,
    workspaceTab,
    setWorkspaceTab,
    studioLens,
    setStudioLens,
    colormap,
    setColormap,
    selectedTensorName,
    selectTensor,
    activeTensor,
    activeFloats,
    activeBaseFloats,
    activeStats,
    activeBlockInspection,
    selectedCell,
    setSelectedCell,
    selectedRegion,
    setSelectedRegion,
    blastRadiusCoords,
    setBlastRadiusCoords,
    heightSource,
    setHeightSource,
    modifiedTensorNames,
    hasUnsavedEdits,
    unsavedEditSummary,
    pendingDiscardAction,
    cancelPendingDiscard,
    confirmPendingDiscard,
    promotedDtypes,
    metadataState,
    journal,
    redoStack,
    hasAnyNonFinite,
    hydrationRevision,
    hydratingTensorName,
    windowedTensors,
    gradModel,
    gradOverlays,
    compareModel,
    getBaseRawBytes,
    getResolvedFloats,
    getResolvedRawBytes,
    getResolvedDtype,
    getGradientFloats,
    getCompareFloats,
    flipScalarBit,
    editBlockField,
    patchRawTensorByte,
    flipRawTensorBit,
    editSingleCellFloat,
    runBulkTransform,
    promoteTensorPrecision,
    runAblation,
    attachLocalGradientFile,
    editGradientTensor,
    commitOfflineGradientStep,
    exportPatchedGradients,
    loadLocalCompareFile,
    applyModelMerge,
    updateMetadataEntry,
    deleteMetadataEntry,
    undo,
    redo,
    revertTensor,
    buildVerifiedExport,
    generateWmapSnapshot,
    loadWmapBytesStandalone,
    addMissingShards,
  } = store;

  const openFiles = (files: FileList) => {
    void store.loadLocalFiles(files, false, () => {
      setWorkspaceTab('studio');
      setCompactPanel(null);
    });
  };
  useEffect(() => {
    if (!hasUnsavedEdits) return;
    const handleBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', handleBeforeUnload);
    return () => window.removeEventListener('beforeunload', handleBeforeUnload);
  }, [hasUnsavedEdits]);
  const [inspecting,setInspecting] = useState(false);
  const [translating, setTranslating] = useState(false);
  const readOnlyLocalMoE=workspaceTab==="moe"&&activeDemoId==="custom"&&!!model&&model.formatVersion!=="SafeTensors · Live HF"&&(model.format==="safetensors"||model.format==="gguf");
  useEffect(()=>{if(readOnlyLocalMoE)setExportOpen(false);},[readOnlyLocalMoE]);
  const activeGradFloats = activeTensor ? getGradientFloats(activeTensor.name) : null;

  useEffect(() => {
    setEditing3DTensorName(null);
  }, [model?.id]);

  const compactDrawerOpen = advanced && workspaceTab === 'studio' && compactStudio && !canvasFocus && compactPanel !== null;

  useEffect(() => {
    const prevPanel = prevCompactPanelRef.current;
    if (compactDrawerOpen && compactPanel) {
      const panelEl = compactPanel === 'left' ? explorerPanelRef.current : inspectorPanelRef.current;
      if (panelEl && prevPanel !== compactPanel) {
        const focusables = getFocusableElements(panelEl);
        if (focusables.length > 0) {
          focusables[0].focus();
        } else {
          panelEl.focus();
        }
      }
    } else if (prevPanel !== null && compactStudio && !canvasFocus && workspaceTab === 'studio') {
      const toggleEl = prevPanel === 'left' ? explorerToggleRef.current : inspectorToggleRef.current;
      if (toggleEl && toggleEl.isConnected) {
        toggleEl.focus();
      }
    }
    prevCompactPanelRef.current = compactDrawerOpen ? compactPanel : null;
  }, [compactDrawerOpen, compactPanel, compactStudio, canvasFocus, workspaceTab]);

  useEffect(() => {
    if (!compactDrawerOpen || !compactPanel) return;
    const panelEl = compactPanel === 'left' ? explorerPanelRef.current : inspectorPanelRef.current;
    if (!panelEl) return;

    const handleTab = (e: KeyboardEvent) => {
      if (e.key !== 'Tab') return;
      if (document.querySelector('dialog[open]')) return;
      const focusables = getFocusableElements(panelEl);
      if (focusables.length === 0) {
        e.preventDefault();
        panelEl.focus();
        return;
      }
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const active = document.activeElement as HTMLElement | null;
      if (e.shiftKey) {
        if (!active || active === first || active === panelEl || !panelEl.contains(active)) {
          e.preventDefault();
          last.focus();
        }
      } else if (!active || active === last || !panelEl.contains(active)) {
        e.preventDefault();
        first.focus();
      }
    };

    window.addEventListener('keydown', handleTab);
    return () => window.removeEventListener('keydown', handleTab);
  }, [compactDrawerOpen, compactPanel]);

  // Centralized assertive announcements for shell errors
  useEffect(() => {
    if (errorMessage) {
      announce(errorMessage, 'assertive');
    }
  }, [errorMessage, announce]);

  // Centralized polite/assertive announcements for toasts
  useEffect(() => {
    if (!toast) return;
    announce(toast.text, toast.kind === 'error' ? 'assertive' : 'polite');
  }, [toast, announce]);

  // Centralized milestone-throttled announcements for model loading progress
  useEffect(() => {
    if (loadingMessage) {
      if (!wasLoadingRef.current) {
        resetThrottle('model-load');
        wasLoadingRef.current = true;
        announce(
          loadingPercent !== null
            ? `${loadingMessage} (${loadingPercent}%)`
            : loadingMessage,
          {
            politeness: 'polite',
            throttleKey: 'model-load',
            progressPercent: loadingPercent ?? 0,
            milestoneStep: 25,
          },
        );
      } else if (loadingPercent !== null) {
        announce(`Loading model: ${loadingPercent}% — ${loadingMessage}`, {
          politeness: 'polite',
          throttleKey: 'model-load',
          progressPercent: loadingPercent,
          milestoneStep: 25,
        });
      }
    } else if (wasLoadingRef.current) {
      wasLoadingRef.current = false;
      resetThrottle('model-load');
      if (model && !errorMessage) {
        announce(`Loaded ${model.fileName}.`, 'polite');
      }
    }
  }, [loadingMessage, loadingPercent, model, errorMessage, announce, resetThrottle]);

  // Centralized throttled polite announcements for tensor hydration transitions
  useEffect(() => {
    if (hydratingTensorName && hydratingTensorName !== prevHydratingRef.current) {
      announce(`Hydrating tensor ${hydratingTensorName}.`, {
        politeness: 'polite',
        throttleKey: 'tensor-hydration',
        throttleMs: 800,
      });
    }
    prevHydratingRef.current = hydratingTensorName;
  }, [hydratingTensorName, announce]);

  const triggerOpenFiles = useCallback(() => {
    fileInputRef.current?.click();
  }, []);

  const focusTensorSearch = useCallback(() => {
    const inputEl = tensorSearchInputRef.current;
    if (advanced && workspaceTab === 'studio' && visibleLeft && inputEl) {
      inputEl.focus();
      inputEl.select();
      return;
    }
    if (!advanced) {
      setAdvanced(true);
    }
    if (workspaceTab !== 'studio') {
      setWorkspaceTab('studio');
    }
    setCanvasFocus(false);
    if (compactStudio) {
      setCompactPanel('left');
    } else {
      setLeftPanel(true);
    }
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        tensorSearchInputRef.current?.focus();
        tensorSearchInputRef.current?.select();
      });
    });
  }, [advanced, workspaceTab, visibleLeft, setWorkspaceTab, compactStudio]);

  const openExportModal = useCallback(() => {
    if (!readOnlyLocalMoE && model) {
      setExportOpen(true);
    }
  }, [readOnlyLocalMoE, model]);

  // Single centralized global keyboard shortcut listener backed by src/core/shortcuts.ts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const action = resolveShortcutAction(e, {
        readOnlyLocalMoE,
        hasOpenDialog: Boolean(document.querySelector('dialog[open]')),
        isPaletteOpen: paletteOpen,
        workspaceTab,
      });
      if (!action) return;

      switch (action) {
        case 'open-command-palette':
          e.preventDefault();
          setPaletteOpen((open) => {
            if (!open) {
              setShortcutHelpOpen(false);
              setExportOpen(false);
            }
            return !open;
          });
          break;
        case 'open-shortcut-help':
          e.preventDefault();
          setPaletteOpen(false);
          setShortcutHelpOpen(true);
          break;
        case 'focus-tensor-search':
          e.preventDefault();
          focusTensorSearch();
          break;
        case 'open-files':
          if (advanced) {
            e.preventDefault();
            triggerOpenFiles();
          }
          break;
        case 'open-export':
          e.preventDefault();
          openExportModal();
          break;
        case 'workspace-studio':
          e.preventDefault();
          setAdvanced(true);
          setWorkspaceTab('studio');
          break;
        case 'workspace-moe':
          e.preventDefault();
          setAdvanced(true);
          setWorkspaceTab('moe');
          break;
        case 'workspace-gradients':
          e.preventDefault();
          setAdvanced(true);
          setWorkspaceTab('gradients');
          break;
        case 'workspace-ablation':
          e.preventDefault();
          setAdvanced(true);
          setWorkspaceTab('ablation');
          break;
        case 'workspace-diff':
          e.preventDefault();
          setAdvanced(true);
          setWorkspaceTab('diff');
          break;
        case 'workspace-metadata':
          e.preventDefault();
          setAdvanced(true);
          setWorkspaceTab('metadata');
          break;
        case 'toggle-explorer':
          if (advanced) {
            e.preventDefault();
            togglePane('left');
          }
          break;
        case 'toggle-inspector':
          if (advanced) {
            e.preventDefault();
            togglePane('right');
          }
          break;
        case 'toggle-canvas-focus':
          if (advanced) {
            e.preventDefault();
            setCanvasFocus((v) => !v);
          }
          break;
        case 'undo':
          if (journal.length > 0) {
            e.preventDefault();
            undo();
          }
          break;
        case 'redo':
          if (redoStack.length > 0) {
            e.preventDefault();
            redo();
          }
          break;
        case 'close-overlay':
          if (advanced && workspaceTab === 'studio' && compactStudio && !canvasFocus && compactPanel !== null) {
            e.preventDefault();
            setCompactPanel(null);
          }
          break;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    advanced,
    readOnlyLocalMoE,
    paletteOpen,
    workspaceTab,
    compactStudio,
    compactPanel,
    canvasFocus,
    journal.length,
    redoStack.length,
    undo,
    redo,
    setWorkspaceTab,
    focusTensorSearch,
    triggerOpenFiles,
    openExportModal,
  ]);

  const skipTargets: SkipLinkTarget[] = [
    { id: 'main-content', label: 'Skip to main content' },
    ...(advanced && workspaceTab === 'studio' && !loadingMessage && model
      ? [
          { id: 'studio-canvas', label: 'Skip to visualization canvas' },
          ...(visibleRight ? [{ id: 'studio-inspector', label: 'Skip to tensor inspector' }] : []),
        ]
      : []),
  ];

  return (
    <div className="wl-shell h-dvh w-screen overflow-hidden flex flex-col bg-[#07090E] text-[#F8FAFC] antialiased">
      <SkipLinks targets={skipTargets} />
      {inspecting && <Suspense fallback={<p role="status">Opening inspector…</p>}>
        <FactualityInspector store={store} onClose={()=>setInspecting(false)}/>
      </Suspense>}
      {translating && <Suspense fallback={<p role="status">Opening translation…</p>}>
        <ExpertTranslation onClose={() => setTranslating(false)}/>
      </Suspense>}
      {advanced && <TopBar
        onTranslate={() => setTranslating(true)}
        onExplore={() => {
          setWorkspaceTab('studio');
          setEditing3DTensorName(null);
          setCompactPanel(null);
          setAdvanced(false);
        }}
        activeTab={workspaceTab}
        onOpenFiles={openFiles}
        onSelectTab={setWorkspaceTab}
        onOpenExport={openExportModal}
        onOpenShortcutHelp={() => setShortcutHelpOpen(true)}
        fileInputRef={fileInputRef}
        readOnlyAtlas={readOnlyLocalMoE}
        editCount={journal.length}
        isHighContrast={isHighContrast}
        onToggleContrast={toggleContrastMode}
      />}

      {/* Error Banner */}
      {errorMessage && (
        <InlineAlert
          severity="error"
          announceMode="none"
          data-testid="model-error-banner"
          className="max-h-36 overflow-auto px-5 py-2 rounded-none border-x-0 border-t-0 border-b-[#F43F5E]/40 flex items-center justify-between gap-4 text-xs font-mono"
        >
          <div className="flex items-start gap-2 min-w-0">
            <AlertTriangle className="w-3.5 h-3.5 text-[#F43F5E] shrink-0 mt-0.5" aria-hidden="true" />
            <span className="break-words leading-relaxed">{errorMessage}</span>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {hasRetryableLoad && (
              <ActionButton
                variant="danger"
                onClick={retryLastFailedLoad}
                className="px-2.5 text-[11px]"
              >
                Retry
              </ActionButton>
            )}
            <IconButton
              onClick={() => setErrorMessage(null)}
              aria-label="Dismiss error"
              className="text-[#FDA4AF] hover:text-[#F8FAFC] hover:bg-[#F43F5E]/20"
            >
              <X className="w-3.5 h-3.5" aria-hidden="true" />
            </IconButton>
          </div>
        </InlineAlert>
      )}

      {/* Persistent Model Warnings Banner */}
      {model && model.warnings.length > 0 && dismissedWarningModelId !== model.id && (
        <InlineAlert
          severity="warning"
          announceMode="none"
          data-testid="model-warning-banner"
          className="max-h-36 overflow-auto px-5 py-2 rounded-none border-x-0 border-t-0 border-b-[#F59E0B]/40 flex items-center justify-between gap-4 text-xs font-mono"
        >
          <div className="flex items-start gap-2 min-w-0">
            <AlertTriangle className="w-3.5 h-3.5 text-[#F59E0B] shrink-0 mt-0.5" aria-hidden="true" />
            <div className="min-w-0 space-y-0.5">
              {model.warnings.map((warning, idx) => (
                <div key={`${idx}-${warning}`} className="break-words leading-relaxed">
                  {warning}
                </div>
              ))}
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {model.missingShards && model.missingShards.length > 0 && (
              <>
                <input
                  hidden
                  ref={missingShardsInputRef}
                  type="file"
                  multiple
                  accept=".safetensors,.json"
                  data-testid="add-missing-shards-input"
                  onChange={(event) => {
                    const files = event.currentTarget.files;
                    if (files?.length) void addMissingShards(files);
                    event.currentTarget.value = '';
                  }}
                />
                <ActionButton
                  variant="warning"
                  data-testid="btn-add-missing-shards"
                  onClick={() => missingShardsInputRef.current?.click()}
                  className="px-2.5 text-[11px]"
                >
                  Add Missing Shards
                </ActionButton>
              </>
            )}
            <IconButton
              onClick={() => setDismissedWarningModelId(model.id)}
              aria-label="Dismiss warning"
              className="text-[#FDE68A] hover:text-[#F8FAFC] hover:bg-[#F59E0B]/20"
            >
              <X className="w-3.5 h-3.5" aria-hidden="true" />
            </IconButton>
          </div>
        </InlineAlert>
      )}

      {/* Main Content Shell */}
      <main id="main-content" tabIndex={-1} className="flex-1 min-h-0 flex overflow-hidden focus:outline-none">
        {!model && !loadingMessage ? (
          <button className="m-auto p-3 cursor-pointer" onClick={() => void store.switchDemo(DEFAULT_STARTUP_DEMO_ID)}>Retry sample model</button>
        ) : loadingMessage || !model ? (
          <div className="flex-1 flex items-center justify-center bg-[#07090E] px-6">
            <div className="w-full max-w-lg p-5 rounded bg-[#0E131D] border border-border-subtle space-y-3.5">
              <div className="flex items-center justify-between gap-3">
                <span className="text-xs font-semibold text-[#F8FAFC]">Opening model</span>
                {loadingPercent !== null && (
                  <span className="text-xs font-mono tabular-nums text-[#22D3EE]">{loadingPercent}%</span>
                )}
              </div>
              <p className="text-xs font-mono text-[#CBD5E1] leading-relaxed break-words">
                {loadingMessage ?? 'Initializing WeightLab...'}
              </p>
              <ProgressBar
                label="Streaming model weights"
                value={loadingPercent}
                valueText={
                  loadingPercent !== null
                    ? `${loadingPercent}% — ${loadingMessage ?? 'Streaming model weights'}`
                    : (loadingMessage ?? 'Initializing WeightLab...')
                }
                data-testid="model-loading-progressbar"
              />
              <div className="flex items-center justify-between gap-3 pt-1">
                <span className="text-[11px] text-[#94A3B8]">
                  Large files can take a little longer to open.
                </span>
                {model && (
                  <button
                    type="button"
                    onClick={cancelActiveLoad}
                    className="px-3 py-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-xs font-medium text-[#E2E8F0] cursor-pointer shrink-0 whitespace-nowrap"
                  >
                    Cancel
                  </button>
                )}
              </div>
            </div>
          </div>
        ) : !advanced ? (
          <Suspense fallback={<p role="status" className="m-auto">Opening explorer…</p>}>
            <Explore onInspect={()=>setInspecting(true)} onTranslate={() => setTranslating(true)} key={model.id} store={store} onStudio={() => setAdvanced(true)}
              onOpen={openFiles} onExport={() => setExportOpen(true)} />
          </Suspense>
        ) : (
          <>
            {/* Studio Workspace: Left Explorer + Central Multi-Lens Canvas + Right Surgical Inspector */}
            {workspaceTab === 'studio' && (
              <div className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden" data-testid="studio-pane-shell">
                <WorkspaceHeader visuallyHidden title="Studio Tensor Workbench" />
                <nav aria-label="Studio canvas and panels" className="wl-tools">
                  <button ref={explorerToggleRef} type="button" data-testid="studio-explorer-toggle" aria-label="Explorer"
                    aria-pressed={visibleLeft} title={`Toggle model explorer (${formatShortcutLabel('toggle-explorer')})`} onClick={() => togglePane('left')}>
                    <PanelLeft size={16} /><span>Explorer</span>
                  </button>
                    <TabList
                      idPrefix={lensTabs.idPrefix}
                      ariaLabel="Studio visualization lenses"
                      activeId={studioLens}
                      onChange={(lens) => { setCompactPanel(null); setStudioLens(lens); }}
                      className="flex items-center gap-1 overflow-x-auto no-scrollbar"
                      items={LENSES.map((lens) => {
                        const Icon = lens.icon;
                        return {
                          id: lens.id,
                          label: (
                            <>
                              <Icon className="w-3.5 h-3.5" aria-hidden="true" />
                              <span>{lens.label}</span>
                            </>
                          ),
                        };
                      })}
                      tabClassName={(_item, active) =>
                        `px-2 py-1.5 rounded text-xs font-medium flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                          active
                            ? 'bg-[#06B6D4]/18 text-[#22D3EE] border border-[#06B6D4]/50'
                            : 'text-[#94A3B8] hover:text-[#F8FAFC] border border-transparent hover:bg-[#141B29]'
                        }`
                      }
                    />

                    {/* Right-side compact Undo / Redo / Colormap */}
                    <div className="wl-history">
                      <select
                        hidden={studioLens === 'binary'}
                        aria-label="Colormap palette"
                        value={colormap}
                        onChange={(e) => setColormap(e.target.value as ColormapName)}
                        className="bg-[#141B29] border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-[11px] font-mono text-[#E2E8F0] focus:border-[#06B6D4]"
                      >
                        <option value="coolwarm">Coolwarm</option>
                        <option value="cyan_amber">Cyan-Amber</option>
                        <option value="viridis">Viridis</option>
                      </select>
                      <button
                        type="button"
                        onClick={undo}
                        disabled={readOnlyLocalMoE || journal.length === 0}
                        title={`Undo (${formatShortcutLabel('undo')})`}
                        aria-label="Undo edit"
                        className="p-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] disabled:opacity-35"
                      >
                        <Undo2 className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={redo}
                        disabled={readOnlyLocalMoE || redoStack.length === 0}
                        title={`Redo (${formatShortcutLabel('redo')})`}
                        aria-label="Redo edit"
                        className="p-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] disabled:opacity-35"
                      >
                        <Redo2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  <button ref={inspectorToggleRef} type="button" data-testid="studio-inspector-toggle" aria-label="Inspector"
                    aria-pressed={visibleRight} title={`Toggle tensor inspector (${formatShortcutLabel('toggle-inspector')})`} onClick={() => togglePane('right')}>
                    <PanelRight size={16} /><span>Inspector</span>
                  </button>
                  <button type="button" data-testid="studio-canvas-focus" aria-pressed={canvasFocus}
                    aria-label={canvasFocus ? 'Restore panels' : 'Focus canvas'} title={`Focus or restore canvas (${formatShortcutLabel('toggle-canvas-focus')})`}
                    onClick={() => setCanvasFocus(v => !v)}>
                    {canvasFocus ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
                  </button>
                </nav>
                <div className="flex-1 min-w-0 min-h-0 flex relative overflow-hidden" data-testid="studio-pane-stage">
                  <div ref={explorerPanelRef} tabIndex={-1} data-testid="studio-explorer-panel" aria-hidden={!visibleLeft} className={`${visibleLeft?'flex':'hidden'} ${compactStudio?'absolute left-0 inset-y-0 z-30 shadow-2xl':'shrink-0'} min-h-0 focus:outline-none`}>
                    <LeftExplorer store={store} onPick={() => setCompactPanel(null)} searchInputRef={tensorSearchInputRef} />
                  </div>
                <section
                  id="studio-canvas"
                  tabIndex={-1}
                  aria-label="Studio visualization canvas"
                  data-testid="studio-center-stage"
                  inert={compactDrawerOpen}
                  className="flex-1 min-w-0 flex flex-col bg-[#07090E] overflow-hidden focus:outline-none"
                >
                  {studioLens !== 'binary' && (
                  <div className="px-3.5 py-1.5 border-b border-border-subtle bg-[#0B0F17] flex items-center justify-between text-[11px] font-mono text-text-muted tabular-nums">
                    <div className="truncate">
                      <span className="text-[#E2E8F0]">{model.fileName}</span>
                      <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
                      <span>{model.formatVersion}</span>
                      <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
                      <span>{model.arch}</span>
                      <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
                      <span>{formatParams(model.totalParams)} params</span>
                      <span className="mx-1.5 text-text-muted" aria-hidden="true">·</span>
                      <span>{formatBytes(model.byteSize)}</span>
                    </div>
                    <div className="shrink-0 flex items-center gap-3">
                      {hydratingTensorName && (
                        <span className="text-[#22D3EE]">
                          Hydrating {hydratingTensorName}…
                        </span>
                      )}
                      {activeTensor && windowedTensors.has(activeTensor.name) && (
                        <span className="text-[#94A3B8]">
                          {formatBytes(getBaseRawBytes(activeTensor.name)?.byteLength ?? 4 * 1024 * 1024)} window
                        </span>
                      )}
                      {model.isDiskBacked && (
                        <span className="text-[#22D3EE]" data-testid="active-source-stream-label">{model.formatVersion==="SafeTensors · Live HF"?"HTTP Range":"Disk Stream"}</span>
                      )}
                      {modifiedTensorNames.size > 0 && (
                        <span className="text-[#F59E0B]">
                          {modifiedTensorNames.size} tensor{modifiedTensorNames.size === 1 ? '' : 's'} edited
                        </span>
                      )}
                      {model.isReadOnly && (
                        <span className="text-[#22D3EE]">Standalone .wmap (read-only)</span>
                      )}
                    </div>
                  </div>

                  )}
                  {/* Active Central Visualization */}
                  <TabPanel
                    idPrefix={lensTabs.idPrefix}
                    tabId={studioLens}
                    className="flex-1 min-h-0 relative"
                  >
                    <Suspense
                      fallback={
                        <div
                          data-testid="lens-loading"
                          className="w-full h-full flex items-center justify-center bg-[#07090E] text-xs font-mono text-[#94A3B8]"
                        >
                          Loading visualization lens...
                        </div>
                      }
                    >
                      {studioLens === 'binary' && (
                        <BinaryStack key={model.id} store={store} />
                      )}
                      {studioLens === '3d-model' &&
                        (editing3DTensorName && activeTensor ? (
                          <Scene3DTensorEditor
                            tensor={activeTensor}
                            resolvedDtype={getResolvedDtype(activeTensor.name)}
                            rawBytes={getResolvedRawBytes(activeTensor.name)}
                            baseRawBytes={getBaseRawBytes(activeTensor.name)}
                            floats={activeFloats}
                            selectedCell={selectedCell}
                            selectedOuterIndex={selectedRegion.outerIndex}
                            isReadOnly={model.isReadOnly}
                            editRevision={journal.length + hydrationRevision}
                            onSelectCell={(row,col,outerIndex)=>{setSelectedRegion(prev=>({...prev,outerIndex}));setSelectedCell({row,col});}}
                            onFlipRawBit={flipRawTensorBit}
                            onPatchRawByte={patchRawTensorByte}
                            onEditSingleCellFloat={editSingleCellFloat}
                            onBackToFullModel={() => setEditing3DTensorName(null)}
                          />
                        ) : (
                          <Scene3DModel
                            model={model}
                            selectedTensorName={selectedTensorName}
                            modifiedTensorNames={modifiedTensorNames}
                            colormap={colormap}
                            selectedCell={selectedCell}
                            blastRadiusCoords={blastRadiusCoords}
                            editRevision={journal.length + hydrationRevision}
                            getResolvedRawBytes={getResolvedRawBytes}
                            getResolvedFloats={getResolvedFloats}
                            getResolvedDtype={promotedDtypes.size?getResolvedDtype:undefined}
                            onSelectTensor={selectTensor}
                            onOpenTensor3DEditor={(name) => {
                              if(name!==selectedTensorName)selectTensor(name);
                              setEditing3DTensorName(name);
                            }}
                            onDrillToHeightmap={(name) => {
                              selectTensor(name);
                              setStudioLens('3d-heightmap');
                            }}
                          />
                        ))}

                      {studioLens === '3d-neurons' && (
                        <Scene3DNeurons
                          model={model}
                          selectedTensorName={selectedTensorName}
                          modifiedTensorNames={modifiedTensorNames}
                          colormap={colormap}
                          editRevision={journal.length + hydrationRevision}
                          getResolvedFloats={getResolvedFloats}
                          getResolvedRawBytes={getResolvedRawBytes}
                          getResolvedDtype={getResolvedDtype}
                          selectedOuterIndex={selectedRegion.outerIndex}
                          onSelectTensor={selectTensor}
                          onSelectCell={(row,col,outerIndex)=>{setSelectedRegion(prev=>({...prev,outerIndex}));setSelectedCell({row,col});}}
                          onOpenTensor3DEditor={(name) => {
                            if(name!==selectedTensorName)selectTensor(name);
                            setEditing3DTensorName(name);
                            setStudioLens('3d-model');
                          }}
                        />
                      )}

                      {studioLens === '3d-heightmap' && activeTensor && (
                        <Scene3DHeightmap
                          tensor={activeTensor}
                          values={activeFloats}
                          gradValues={activeGradFloats}
                          heightSource={heightSource}
                          outerIndex={selectedRegion.outerIndex}
                          learningRate={gradientLearningRate}
                          onChangeHeightSource={setHeightSource}
                          colormap={colormap}
                          selectedCell={selectedCell}
                          blastRadiusCoords={blastRadiusCoords}
                          onSelectCell={(row, col) => setSelectedCell({ row, col })}
                        />
                      )}

                      {studioLens === 'dag' && (
                        <ArchitectureGraph
                          model={model}
                          selectedTensorName={selectedTensorName}
                          modifiedTensorNames={modifiedTensorNames}
                          onSelectTensor={selectTensor}
                        />
                      )}

                      {studioLens === 'heatmap' && activeTensor && (
                        <HeatmapCanvas
                          tensor={activeTensor}
                          values={activeFloats}
                          baseValues={activeBaseFloats}
                          colormap={colormap}
                          selectedCell={selectedCell}
                          selectedRegion={selectedRegion}
                          blastRadiusCoords={blastRadiusCoords}
                          onSelectCell={(row, col) => setSelectedCell({ row, col })}
                          onSelectRegion={setSelectedRegion}
                        />
                      )}

                      {studioLens === 'distribution' && activeTensor && activeStats && (
                        <DistributionView
                          tensor={activeTensor}
                          stats={activeStats}
                          onJumpToCell={(row, col) => {
                            setSelectedCell({ row, col });
                            setStudioLens('heatmap');
                          }}
                        />
                      )}

                      {studioLens === 'grid' && activeTensor && (
                        <NumericGrid
                          tensor={activeTensor}
                          values={activeFloats}
                          baseValues={activeBaseFloats}
                          outerIndex={selectedRegion.outerIndex}
                          selectedCell={selectedCell}
                          blastRadiusCoords={blastRadiusCoords}
                          isReadOnly={model.isReadOnly}
                          onSelectCell={(row, col) => setSelectedCell({ row, col })}
                          onCommitCellEdit={editSingleCellFloat}
                        />
                      )}
                    </Suspense>
                  </TabPanel>
                </section>

                <div ref={inspectorPanelRef} tabIndex={-1} data-testid="studio-inspector-panel" aria-hidden={!visibleRight} className={`${visibleRight?'flex':'hidden'} ${compactStudio?'absolute right-0 inset-y-0 z-30 shadow-2xl':'shrink-0'} min-h-0 focus:outline-none`}>
                <RightInspector
                  onInspect={()=>setInspecting(true)}
                  tensor={activeTensor}
                  resolvedDtype={activeTensor ? getResolvedDtype(activeTensor.name) : 'F32'}
                  isPromoted={activeTensor ? promotedDtypes.has(activeTensor.name) : false}
                  isModified={activeTensor ? modifiedTensorNames.has(activeTensor.name) : false}
                  isReadOnly={model.isReadOnly}
                  values={activeFloats}
                  baseValues={activeBaseFloats}
                  baseRawBytes={activeTensor?getBaseRawBytes(activeTensor.name):undefined}
                  stats={activeStats}
                  blockInspection={activeBlockInspection}
                  selectedCell={selectedCell}
                  selectedRegion={selectedRegion}
                  blastRadiusCoords={blastRadiusCoords}
                  onSelectCell={(row, col) => setSelectedCell({ row, col })}
                  onSelectRegion={setSelectedRegion}
                  onSetBlastRadius={setBlastRadiusCoords}
                  onFlipScalarBit={flipScalarBit}
                  onEditBlockField={editBlockField}
                  onEditSingleCellFloat={editSingleCellFloat}
                  onRunBulkTransform={runBulkTransform}
                  onPromotePrecision={promoteTensorPrecision}
                  onRevertTensor={revertTensor}
                />
                </div>
                </div>
              </div>
            )}

            {/* Lazy-loaded secondary workspaces */}
            {workspaceTab !== 'studio' && (
              <Suspense
                fallback={
                  <div
                    data-testid="workspace-loading"
                    className="flex-1 flex items-center justify-center bg-[#07090E] text-xs font-mono text-[#94A3B8]"
                  >
                    Loading workspace module...
                  </div>
                }
              >
                {/* Mixture of Experts 3D & Cross-Model Binary Transfer Workspace */}
                {workspaceTab === 'moe' && (readOnlyLocalMoE?
                  <LocalPhysicalMoEEntry
                    model={model}
                    onOpenFiles={store.loadLocalFiles}
                    onReturn={()=>setWorkspaceTab('studio')}
                    onOpenTensorInStudio={(tensorName) => {
                      selectTensor(tensorName);
                      setWorkspaceTab('studio');
                      setStudioLens('3d-model');
                    }}
                  /> :
                  <MoEWorkspace
                    store={store}
                    onOpenExport={() => setExportOpen(true)}
                    onOpenTensorInStudio={(tensorName) => {
                      selectTensor(tensorName);
                      setWorkspaceTab('studio');
                      setStudioLens('3d-model');
                    }}
                  />
                )}

                {/* Offline Gradients Workspace */}
                {workspaceTab === 'gradients' && (
                  <GradientsWorkspace
                    model={model}
                    gradModel={gradModel}
                    gradOverlays={gradOverlays}
                    getResolvedFloats={getResolvedFloats}
                    getGradientFloats={getGradientFloats}
                    onAttachLocalGradientFile={attachLocalGradientFile}
                    onEditGradientTensor={editGradientTensor}
                    onCommitOfflineStep={commitOfflineGradientStep}
                    onExportPatchedGradients={exportPatchedGradients}
                    onReviewWeight={(name, { outerIndex, row, col }) => {
                      selectTensor(name);
                      setSelectedRegion(region => ({ ...region, outerIndex }));
                      setSelectedCell({ row, col });
                      setCompactPanel(null);
                      setWorkspaceTab('studio');
                      setStudioLens('grid');
                    }}
                    onInspectIn3D={(tensorName, src, eta) => {
                      selectTensor(tensorName);
                      if (eta !== undefined && Number.isFinite(eta)) {
                        setGradientLearningRate(eta);
                      }
                      setHeightSource(src);
                      setWorkspaceTab('studio');
                      setStudioLens('3d-heightmap');
                    }}
                  />
                )}

                {/* Attention-Head & Layer Ablation Workspace */}
                {workspaceTab === 'ablation' && (
                  <AblationWorkspace
                    model={model}
                    modifiedTensorNames={modifiedTensorNames}
                    getResolvedFloats={getResolvedFloats}
                    onRunAblation={runAblation}
                    onRevertTensor={revertTensor}
                  />
                )}

                {/* Two-Model Diff & Merge Workspace */}
                {workspaceTab === 'diff' && (
                  <DiffMergeWorkspace
                    modelA={model}
                    modelB={compareModel}
                    colormap={colormap}
                    getFloatsA={getResolvedFloats}
                    getFloatsB={getCompareFloats}
                    onLoadLocalB={loadLocalCompareFile}
                    onApplyMerge={applyModelMerge}
                  />
                )}

                {/* Metadata KV Editor & Overlay Journal Ledger */}
                {workspaceTab === 'metadata' && (
                  <MetadataLedgerWorkspace
                    model={model}
                    metadataState={metadataState}
                    journal={journal}
                    redoStack={redoStack}
                    modifiedTensorNames={modifiedTensorNames}
                    onUpdateMetadata={updateMetadataEntry}
                    onDeleteMetadata={deleteMetadataEntry}
                    onUndo={undo}
                    onRedo={redo}
                    onRevertTensor={revertTensor}
                  />
                )}
              </Suspense>
            )}
          </>
        )}
      </main>

      {/* Export, SHA-256 Verification, .wmap Recorder & 3D Mesh Modal */}
      {model && exportOpen && !readOnlyLocalMoE && (
        <Suspense fallback={null}>
          <ExportVerifyModal
            simple={!advanced && !model.isReadOnly && model.format !== 'moex' && model.format !== 'wmap'}
            key={model.id}
            isOpen={exportOpen}
            onClose={() => setExportOpen(false)}
            model={model}
            activeTensor={activeTensor}
            colormap={colormap}
            modifiedCount={modifiedTensorNames.size}
            promotedCount={promotedDtypes.size}
            hasAnyNonFinite={hasAnyNonFinite}
            getResolvedFloats={getResolvedFloats}
            onBuildVerifiedExport={buildVerifiedExport}
            onGenerateWmap={generateWmapSnapshot}
            onLoadWmapStandalone={loadWmapBytesStandalone}
          />
        </Suspense>
      )}

      {/* Command Palette (Ctrl/Cmd+K) & Keyboard Shortcuts Help Overlay (?) */}
      {paletteOpen && (
        <Suspense fallback={null}>
          <CommandPalette
            isOpen={paletteOpen}
            onClose={() => setPaletteOpen(false)}
            workspaceTab={workspaceTab}
            readOnlyLocalMoE={readOnlyLocalMoE}
            hasModel={Boolean(model)}
            isHighContrast={isHighContrast}
            canvasFocus={canvasFocus}
            canUndo={journal.length > 0}
            canRedo={redoStack.length > 0}
            onSelectTab={(tab) => {
              setAdvanced(true);
              setWorkspaceTab(tab);
            }}
            onOpenFiles={triggerOpenFiles}
            onOpenExport={openExportModal}
            onToggleContrast={toggleContrastMode}
            onOpenShortcutHelp={() => setShortcutHelpOpen(true)}
            onFocusTensorSearch={focusTensorSearch}
            onToggleCanvasFocus={() => setCanvasFocus((v) => !v)}
            onToggleExplorer={() => togglePane('left')}
            onToggleInspector={() => togglePane('right')}
            onUndo={undo}
            onRedo={redo}
          />
        </Suspense>
      )}
      {shortcutHelpOpen && (
        <Suspense fallback={null}>
          <ShortcutHelpModal
            isOpen={shortcutHelpOpen}
            onClose={() => setShortcutHelpOpen(false)}
            readOnlyLocalMoE={readOnlyLocalMoE}
          />
        </Suspense>
      )}

      {/* Unsaved edits confirmation dialog for destructive model replacements */}
      <UnsavedEditsDialog
        isOpen={Boolean(pendingDiscardAction)}
        actionDescription={pendingDiscardAction?.description ?? 'load another model'}
        summary={unsavedEditSummary}
        onCancel={cancelPendingDiscard}
        onExportFirst={() => {
          cancelPendingDiscard();
          if (readOnlyLocalMoE) setWorkspaceTab('studio');
          setExportOpen(true);
        }}
        onDiscardAndContinue={() => {
          setExportOpen(false);
          confirmPendingDiscard();
        }}
      />

      {/* Non-intrusive Toast notification (top on mobile to clear byte grid, bottom-right on desktop; announced via LiveAnnouncer) */}
      {toast && <AppToast toast={toast} />}
    </div>
  );
}

function AppToast({ toast }: { toast: { kind: 'info' | 'success' | 'warn' | 'error'; text: string } }) {
  const [dismissed, setDismissed] = useState<typeof toast | null>(null);
  if (dismissed === toast) return null;
  const tone =
    toast.kind === 'error'
      ? 'bg-[#1F0E14] border-[#F43F5E]/60 text-[#FDA4AF]'
      : toast.kind === 'warn'
        ? 'bg-[#1D160A] border-[#F59E0B]/60 text-[#FDE68A]'
        : toast.kind === 'success'
          ? 'bg-[#0A1C16] border-[#10B981]/60 text-[#6EE7B7]'
          : 'bg-[#0E131D] border-[#06B6D4]/50 text-[#E2E8F0]';

  return (
    <div
      data-testid="app-toast"
      className={`fixed top-14 inset-x-3 z-50 lg:top-auto lg:left-auto lg:bottom-4 lg:right-4 lg:max-w-md px-3.5 py-2 rounded border text-xs font-mono shadow-lg flex items-start justify-between gap-2 ${tone}`}
    >
      <span className="min-w-0 break-words">{toast.text}</span>
      <button
        type="button"
        aria-label="Dismiss notification"
        data-testid="app-toast-dismiss"
        onClick={() => setDismissed(toast)}
        className="shrink-0 p-0.5 rounded opacity-75 hover:opacity-100 cursor-pointer"
      >
        <X className="w-3.5 h-3.5" aria-hidden="true" />
      </button>
    </div>
  );
}

export default function App() {
  return (
    <LiveAnnouncer>
      <AppShell />
    </LiveAnnouncer>
  );
}
