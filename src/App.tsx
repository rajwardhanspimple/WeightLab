import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  Box,
  Grid2x2,
  Mountain,
  Network,
  Redo2,
  Share2,
  Table2,
  Undo2,
  X,
} from 'lucide-react';
import { AblationWorkspace } from './components/AblationWorkspace';
import { ArchitectureGraph } from './components/ArchitectureGraph';
import { DiffMergeWorkspace } from './components/DiffMergeWorkspace';
import { DistributionView } from './components/DistributionView';
import { ExportVerifyModal } from './components/ExportVerifyModal';
import { GradientsWorkspace } from './components/GradientsWorkspace';
import { HeatmapCanvas } from './components/HeatmapCanvas';
import { LeftExplorer } from './components/LeftExplorer';
import { MetadataLedgerWorkspace } from './components/MetadataLedgerWorkspace';
import { MoEWorkspace } from './components/MoEWorkspace';
import { NumericGrid } from './components/NumericGrid';
import { RightInspector } from './components/RightInspector';
import { Scene3DHeightmap } from './components/Scene3DHeightmap';
import { Scene3DModel } from './components/Scene3DModel';
import { Scene3DNeurons } from './components/Scene3DNeurons';
import { Scene3DTensorEditor } from './components/Scene3DTensorEditor';
import { TopBar } from './components/TopBar';
import { ColormapName, formatBytes, formatParams } from './core/colormaps';
import { StudioLens, useWeightLabStore } from './state/useWeightLabStore';

const LENSES: { id: StudioLens; label: string; icon: typeof Mountain }[] = [
  { id: '3d-model', label: '3D Model', icon: Box },
  { id: '3d-neurons', label: 'Neurons', icon: Share2 },
  { id: '3d-heightmap', label: 'Heightmap', icon: Mountain },
  { id: 'dag', label: 'DAG', icon: Network },
  { id: 'heatmap', label: 'Heatmap', icon: Grid2x2 },
  { id: 'distribution', label: 'Distribution', icon: BarChart3 },
  { id: 'grid', label: 'Grid', icon: Table2 },
];

export default function App() {
  const store = useWeightLabStore();
  const [exportOpen, setExportOpen] = useState(false);
  const [editing3DTensorName, setEditing3DTensorName] = useState<string | null>(null);

  const {
    model,
    loadingMessage,
    errorMessage,
    setErrorMessage,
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
    attachDemoGradients,
    attachLocalGradientFile,
    editGradientTensor,
    commitOfflineGradientStep,
    exportPatchedGradients,
    loadDemoCompareModel,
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
  } = store;

  const activeGradFloats = activeTensor ? getGradientFloats(activeTensor.name) : null;

  useEffect(() => {
    setEditing3DTensorName(null);
  }, [model?.id]);

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#07090E] text-[#F8FAFC] antialiased">
      {/* Strict 3-zone Top Navigation Bar */}
      <TopBar
        activeTab={workspaceTab}
        onSelectTab={setWorkspaceTab}
        onOpenExport={() => setExportOpen(true)}
        editCount={journal.length}
      />

      {/* Error Banner */}
      {errorMessage && (
        <div className="px-5 py-2 bg-[#F43F5E]/15 border-b border-[#F43F5E]/40 flex items-center justify-between text-xs font-mono text-[#FDA4AF]">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-3.5 h-3.5 text-[#F43F5E] shrink-0" />
            <span>{errorMessage}</span>
          </div>
          <button
            type="button"
            onClick={() => setErrorMessage(null)}
            aria-label="Dismiss error"
            className="text-[#FDA4AF] hover:text-[#F8FAFC]"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Main Content Shell */}
      <main className="flex-1 min-h-0 flex overflow-hidden">
        {loadingMessage || !model ? (
          <div className="flex-1 flex items-center justify-center bg-[#07090E] text-xs font-mono text-[#94A3B8]">
            {loadingMessage ?? 'Initializing WeightLab...'}
          </div>
        ) : (
          <>
            {/* Studio Workspace: Left Explorer + Central Multi-Lens Canvas + Right Surgical Inspector */}
            {workspaceTab === 'studio' && (
              <>
                <LeftExplorer store={store} />

                <section className="flex-1 min-w-0 flex flex-col bg-[#07090E] overflow-hidden">
                  {/* Studio Lens Bar */}
                  <div className="h-11 shrink-0 px-3 border-b border-[#1E293B] bg-[#0E131D] flex items-center justify-between gap-3">
                    <div className="flex items-center gap-1 overflow-x-auto no-scrollbar" role="tablist" aria-label="Studio visualization lenses">
                      {LENSES.map((lens) => {
                        const Icon = lens.icon;
                        const active = studioLens === lens.id;
                        return (
                          <button
                            key={lens.id}
                            type="button"
                            role="tab"
                            aria-selected={active}
                            onClick={() => setStudioLens(lens.id)}
                            className={`px-2 py-1.5 rounded text-xs font-medium flex items-center gap-1 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                              active
                                ? 'bg-[#06B6D4]/18 text-[#22D3EE] border border-[#06B6D4]/50'
                                : 'text-[#94A3B8] hover:text-[#F8FAFC] border border-transparent hover:bg-[#141B29]'
                            }`}
                          >
                            <Icon className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>{lens.label}</span>
                          </button>
                        );
                      })}
                    </div>

                    {/* Right-side compact Undo / Redo / Colormap */}
                    <div className="flex items-center gap-1.5 shrink-0">
                      <select
                        aria-label="Colormap palette"
                        value={colormap}
                        onChange={(e) => setColormap(e.target.value as ColormapName)}
                        className="bg-[#141B29] border border-[#1E293B] rounded px-2 py-1 text-[11px] font-mono text-[#E2E8F0] focus:outline-none focus:border-[#06B6D4]"
                      >
                        <option value="coolwarm">Coolwarm</option>
                        <option value="cyan_amber">Cyan-Amber</option>
                        <option value="viridis">Viridis</option>
                      </select>
                      <button
                        type="button"
                        onClick={undo}
                        disabled={journal.length === 0}
                        title="Undo (Ctrl+Z)"
                        aria-label="Undo edit"
                        className="p-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[#E2E8F0] disabled:opacity-35"
                      >
                        <Undo2 className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={redo}
                        disabled={redoStack.length === 0}
                        title="Redo (Ctrl+Y)"
                        aria-label="Redo edit"
                        className="p-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[#E2E8F0] disabled:opacity-35"
                      >
                        <Redo2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Subtle Zero-Pill Model Telemetry Strip */}
                  <div className="px-3.5 py-1.5 border-b border-[#1E293B] bg-[#0B0F17] flex items-center justify-between text-[11px] font-mono text-[#94A3B8] tabular-nums">
                    <div className="truncate">
                      <span className="text-[#E2E8F0]">{model.fileName}</span>
                      <span className="mx-1.5 text-[#475569]">·</span>
                      <span>{model.formatVersion}</span>
                      <span className="mx-1.5 text-[#475569]">·</span>
                      <span>{model.arch}</span>
                      <span className="mx-1.5 text-[#475569]">·</span>
                      <span>{formatParams(model.totalParams)} params</span>
                      <span className="mx-1.5 text-[#475569]">·</span>
                      <span>{formatBytes(model.byteSize)}</span>
                    </div>
                    <div className="shrink-0 flex items-center gap-3">
                      {hydratingTensorName && (
                        <span className="text-[#22D3EE]">
                          Hydrating {hydratingTensorName}…
                        </span>
                      )}
                      {activeTensor && windowedTensors.has(activeTensor.name) && (
                        <span className="text-[#94A3B8]">8 MB window</span>
                      )}
                      {model.isDiskBacked && (
                        <span className="text-[#22D3EE]">Disk Stream</span>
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

                  {/* Active Central Visualization */}
                  <div className="flex-1 min-h-0 relative">
                    {studioLens === '3d-model' &&
                      (editing3DTensorName && activeTensor ? (
                        <Scene3DTensorEditor
                          tensor={activeTensor}
                          resolvedDtype={getResolvedDtype(activeTensor.name)}
                          rawBytes={getResolvedRawBytes(activeTensor.name)}
                          baseRawBytes={getBaseRawBytes(activeTensor.name)}
                          floats={activeFloats}
                          selectedCell={selectedCell}
                          isReadOnly={model.isReadOnly}
                          editRevision={journal.length + hydrationRevision}
                          onSelectCell={(row, col) => setSelectedCell({ row, col })}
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
                          onSelectTensor={selectTensor}
                          onOpenTensor3DEditor={(name) => {
                            selectTensor(name);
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
                        onSelectTensor={selectTensor}
                        onSelectCell={(row, col) => setSelectedCell({ row, col })}
                        onOpenTensor3DEditor={(name) => {
                          selectTensor(name);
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
                  </div>
                </section>

                <RightInspector
                  tensor={activeTensor}
                  resolvedDtype={activeTensor ? getResolvedDtype(activeTensor.name) : 'F32'}
                  isPromoted={activeTensor ? promotedDtypes.has(activeTensor.name) : false}
                  isModified={activeTensor ? modifiedTensorNames.has(activeTensor.name) : false}
                  isReadOnly={model.isReadOnly}
                  values={activeFloats}
                  baseValues={activeBaseFloats}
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
              </>
            )}

            {/* Mixture of Experts 3D & Cross-Model Binary Transfer Workspace */}
            {workspaceTab === 'moe' && (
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
                onAttachDemoGradients={attachDemoGradients}
                onAttachLocalGradientFile={attachLocalGradientFile}
                onEditGradientTensor={editGradientTensor}
                onCommitOfflineStep={commitOfflineGradientStep}
                onExportPatchedGradients={exportPatchedGradients}
                onInspectIn3D={(tensorName, src) => {
                  selectTensor(tensorName);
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
                onLoadDemoB={loadDemoCompareModel}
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
          </>
        )}
      </main>

      {/* Export, SHA-256 Verification, .wmap Recorder & 3D Mesh Modal */}
      {model && (
        <ExportVerifyModal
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
      )}

      {/* Non-intrusive bottom-right Toast notification */}
      {toast && (
        <div
          role="status"
          className={`fixed bottom-4 right-4 z-50 max-w-md px-3.5 py-2 rounded border text-xs font-mono shadow-lg ${
            toast.kind === 'error'
              ? 'bg-[#1F0E14] border-[#F43F5E]/60 text-[#FDA4AF]'
              : toast.kind === 'warn'
                ? 'bg-[#1D160A] border-[#F59E0B]/60 text-[#FDE68A]'
                : toast.kind === 'success'
                  ? 'bg-[#0A1C16] border-[#10B981]/60 text-[#6EE7B7]'
                  : 'bg-[#0E131D] border-[#06B6D4]/50 text-[#E2E8F0]'
          }`}
        >
          {toast.text}
        </div>
      )}
    </div>
  );
}
