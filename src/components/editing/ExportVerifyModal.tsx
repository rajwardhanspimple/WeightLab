import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  Download,
  FileCheck2,
  MapPin,
  ShieldCheck,
  X,
} from 'lucide-react';
import * as THREE from 'three';
import { ColormapName, formatBytes } from '../../core/visualization/colormaps';
import {
  buildFullModel3DGroupAsync,
  buildTensorTerrainGeometry,
  exportGeometryToPLY,
  exportGroupToPLY,
  exportSceneToGLB,
} from '../../core/visualization/meshExport';
import { TensorRecord, UnifiedModel } from '../../core/types';
import { verifyModelStructure, summarizeStructureFailures } from '../../engines/structureVerifier';
import { ExportArtifactResult } from '../../state/useWeightLabStore';
import { InlineAlert } from '../ui/InlineAlert';
import { useAnnounce } from '../a11y/LiveAnnouncer';
import { ModalDialog } from '../ui/ModalDialog';
import { TabList, TabPanel, useTabGroup } from '../ui/TabList';
import { ToggleChip, ToggleGroup } from '../ui/ToggleChip';

interface ExportVerifyModalProps {
  simple?: boolean;
  isOpen: boolean;
  onClose: () => void;
  model: UnifiedModel;
  activeTensor: TensorRecord | null;
  colormap: ColormapName;
  modifiedCount: number;
  promotedCount: number;
  hasAnyNonFinite: boolean;
  getResolvedFloats: (name: string) => Float32Array;
  onBuildVerifiedExport: (
    targetFormat: 'gguf' | 'safetensors' | 'onnx' | 'npy',
    allowNonFinite: boolean,
  ) => Promise<ExportArtifactResult>;
  onCancelExportVerification?: () => void;
  onGenerateWmap: (
    resolution: 32 | 64 | 128,
    includeGradients: boolean,
  ) => Promise<{ bytes: Uint8Array; tensorCount: number; compressionRatio: number }>;
  onLoadWmapStandalone: (bytes: Uint8Array, fileName: string) => Promise<boolean | void>;
}

type ExportTab = 'checkpoint' | 'wmap' | 'mesh3d';

function downloadBytes(bytes: Uint8Array, fileName: string) {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

function downloadBlob(blob: Blob, fileName: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

interface SaveFilePickerWindow extends Window {
  showSaveFilePicker?: (opts?: { suggestedName?: string }) => Promise<{
    createWritable: () => Promise<{
      write: (chunk: BufferSource) => Promise<void>;
      close: () => Promise<void>;
      abort: () => Promise<void>;
    }>;
  }>;
}

async function streamArtifactToDisk(
  artifact: ExportArtifactResult,
  onProgress: (pct: number) => void,
): Promise<'picker' | 'blob'> {
  if(!artifact.report.passed)throw new Error('Save blocked: artifact verification did not pass.');
  const win = window as SaveFilePickerWindow;
  if (artifact.isStreamingExport && typeof win.showSaveFilePicker === 'function') {
    const handle = await win.showSaveFilePicker({ suggestedName: artifact.fileName });
    const writable = await handle.createWritable();
    const CHUNK = 4 * 1024 * 1024;
    const total = artifact.streamSource.size;
    try {
      for (let off = 0; off < total; off += CHUNK) {
        const end = Math.min(total, off + CHUNK);
        const slice = await artifact.streamSource.readSlice(off, end);
        const copy = new Uint8Array(slice.byteLength);
        copy.set(slice);
        await writable.write(copy.buffer);
        onProgress(Math.round((end / Math.max(1, total)) * 100));
      }
      await writable.close();
      return 'picker';
    } catch (err) {
      await writable.abort().catch(() => {});
      throw err;
    }
  }
  if (artifact.blob) {
    downloadBlob(artifact.blob, artifact.fileName);
    return 'blob';
  }
  if (artifact.bytes) {
    downloadBytes(artifact.bytes, artifact.fileName);
    return 'blob';
  }
  // BUG-023: Fallback to chunked Blob assembly when showSaveFilePicker is unavailable
  // (e.g., Firefox/Safari/cross-origin iframe) up to browser-safe 1.5 GB cap
  const MAX_FALLBACK_BLOB_BYTES = 1.5 * 1024 * 1024 * 1024;
  if (artifact.isStreamingExport && artifact.streamSource.size <= MAX_FALLBACK_BLOB_BYTES) {
    const CHUNK = 4 * 1024 * 1024;
    const total = artifact.streamSource.size;
    const parts: BlobPart[] = [];
    for (let off = 0; off < total; off += CHUNK) {
      const end = Math.min(total, off + CHUNK);
      const slice = await artifact.streamSource.readSlice(off, end);
      const copy = new Uint8Array(slice.byteLength);
      copy.set(slice);
      parts.push(copy.buffer);
      onProgress(Math.round((end / Math.max(1, total)) * 100));
    }
    const blob = new Blob(parts, { type: 'application/octet-stream' });
    downloadBlob(blob, artifact.fileName);
    return 'blob';
  }
  throw new Error(
    `Artifact (${formatBytes(artifact.streamSource.size)}) exceeds browser Blob fallback limit (1.5 GB) and File System Access API (showSaveFilePicker) is unavailable in this browser context.`,
  );
}

export const ExportVerifyModal: React.FC<ExportVerifyModalProps> = ({
  simple = false,
  isOpen,
  onClose,
  model,
  activeTensor,
  colormap,
  modifiedCount,
  promotedCount,
  hasAnyNonFinite,
  getResolvedFloats,
  onBuildVerifiedExport,
  onCancelExportVerification,
  onGenerateWmap,
  onLoadWmapStandalone,
}) => {
  const announce = useAnnounce();
  const [tab, setTab] = useState<ExportTab>(model.format === 'wmap' ? 'mesh3d' : 'checkpoint');
  const exportTabs = useTabGroup();
  const [targetFormat, setTargetFormat] = useState<'gguf' | 'safetensors' | 'onnx' | 'npy'>(
    model.format === 'wmap' || model.format === 'moex' ? 'safetensors' : model.format,
  );
  const [allowNonFinite, setAllowNonFinite] = useState(false);
  const [busy, setBusy] = useState(false);
  const [streamSavePct, setStreamSavePct] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [exportArtifact, setExportArtifact] = useState<ExportArtifactResult | null>(null);

  // Phase 1 structural consistency gate (exact, from checkpoint bytes).
  const structureReport = useMemo(() => (isOpen ? verifyModelStructure(model) : null), [isOpen, model]);
  const structureFailures = useMemo(
    () => (structureReport ? summarizeStructureFailures(structureReport) : []),
    [structureReport],
  );
  const structureBlocked = structureReport !== null && !structureReport.ok;

  // .wmap recorder state
  const [wmapRes, setWmapRes] = useState<32 | 64 | 128>(64);
  const [wmapArtifact, setWmapArtifact] = useState<{
    bytes: Uint8Array;
    fileName: string;
    tensorCount: number;
    compressionRatio: number;
  } | null>(null);

  // 3D mesh export state
  const [meshTarget, setMeshTarget] = useState<'tensor' | 'full_model'>('tensor');
  const [meshStatus, setMeshStatus] = useState<string | null>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!isOpen) {
      onCancelExportVerification?.();
      return;
    }
    setError(null);
    setStreamSavePct(null);
    setExportArtifact(null);
    setWmapArtifact(null);
    setMeshStatus(null);
    setBusy(false);
    setTargetFormat(model.format === 'wmap' || model.format === 'moex' ? 'safetensors' : model.format);
    setTab(model.format === 'wmap' ? 'mesh3d' : 'checkpoint');

  }, [isOpen,model.id,model.format,onCancelExportVerification]);

  if (!isOpen) return null;

  const handleRunVerifyExport = async () => {
    setBusy(true);
    setError(null);
    setExportArtifact(null);
    announce('Serializing and verifying SHA-256 export.', 'polite');
    try {
      const res = await onBuildVerifiedExport(targetFormat, allowNonFinite);
      setExportArtifact(res);
      if (res.report.passed) {
        announce(
          `Verification passed for ${res.fileName}. ${res.report.verifiedUntouchedCount} of ${res.report.untouchedTensorCount} untouched tensors verified.`,
          'polite',
        );
      } else {
        announce(`Verification failed for ${res.fileName}. Save blocked.`, 'assertive');
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        announce('Export verification cancelled.', 'polite');
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        setError(msg);
        announce(msg, 'assertive');
      }
    } finally {
      setBusy(false);
    }
  };

  const handleDownloadArtifact = async () => {
    if (!exportArtifact || !exportArtifact.report.passed) return;
    setError(null);
    setStreamSavePct(exportArtifact.isStreamingExport ? 0 : null);
    try {
      await streamArtifactToDisk(exportArtifact, (pct) => setStreamSavePct(pct));
      announce(`Saved ${exportArtifact.fileName}.`, 'polite');
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        // User canceled file picker
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        setError(msg);
        announce(msg, 'assertive');
      }
    } finally {
      setStreamSavePct(null);
    }
  };

  const handleRecordWmap = async () => {
    setBusy(true);
    setError(null);
    setWmapArtifact(null);
    announce('Recording .wmap pattern snapshot.', 'polite');
    try {
      const res = await onGenerateWmap(wmapRes, false);
      const base = model.fileName.replace(/\.[^.]+$/, '');
      const fileName = `${base}.wmap`;
      setWmapArtifact({
        bytes: res.bytes,
        fileName,
        tensorCount: res.tensorCount,
        compressionRatio: res.compressionRatio,
      });
      announce(
        `Recorded ${fileName} with ${res.tensorCount} tensors (${formatBytes(res.bytes.byteLength)}).`,
        'polite',
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      announce(msg, 'assertive');
    } finally {
      setBusy(false);
    }
  };

  const handleExportMesh = async (fmt: 'glb' | 'ply') => {
    setBusy(true);
    setError(null);
    setMeshStatus(null);
    try {
      const base = (meshTarget === 'tensor' && activeTensor ? activeTensor.name : model.fileName).replace(/[^a-zA-Z0-9._-]+/g, '_');
      if (meshTarget === 'tensor' && activeTensor) {
        const vals = activeTensor.wmapTile ? activeTensor.wmapTile.signedMean : getResolvedFloats(activeTensor.name);
        const shape = activeTensor.wmapTile
          ? [activeTensor.wmapTile.rows, activeTensor.wmapTile.cols]
          : activeTensor.logicalShape;
        const geo = buildTensorTerrainGeometry(vals, shape, colormap, 64, 2.4);
        if (fmt === 'ply') {
          const bytes = exportGeometryToPLY(geo);
          downloadBytes(bytes, `${base}.ply`);
          const msg = `Exported ${base}.ply (${formatBytes(bytes.byteLength)})`;
          setMeshStatus(msg);
          announce(msg, 'polite');
        } else {
          const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.45, metalness: 0.15 });
          const mesh = new THREE.Mesh(geo, mat);
          mesh.name = activeTensor.name;
          const bytes = await exportSceneToGLB(mesh);
          downloadBytes(bytes, `${base}.glb`);
          const msg = `Exported ${base}.glb (${formatBytes(bytes.byteLength)})`;
          setMeshStatus(msg);
          announce(msg, 'polite');
          mat.dispose();
        }
        geo.dispose();
      } else {
        // UB-021 & UB-029: Stream real tensor data for full-model stack and export full group for both GLB and PLY
        const { group } = await buildFullModel3DGroupAsync(model, getResolvedFloats, colormap);
        try {
          if (fmt === 'glb') {
            const bytes = await exportSceneToGLB(group);
            downloadBytes(bytes, `${base}.stack.glb`);
            const msg = `Exported full 3D model stack ${base}.stack.glb (${formatBytes(bytes.byteLength)})`;
            setMeshStatus(msg);
            announce(msg, 'polite');
          } else {
            const bytes = exportGroupToPLY(group);
            downloadBytes(bytes, `${base}.stack.ply`);
            const msg = `Exported full 3D model stack ${base}.stack.ply (${formatBytes(bytes.byteLength)})`;
            setMeshStatus(msg);
            announce(msg, 'polite');
          }
        } finally {
          group.traverse((obj: THREE.Object3D) => {
            if (obj instanceof THREE.Mesh) {
              obj.geometry?.dispose();
              if (Array.isArray(obj.material)) {
                obj.material.forEach((m) => m.dispose());
              } else {
                obj.material?.dispose();
              }
            }
          });
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      announce(msg, 'assertive');
    } finally {
      setBusy(false);
    }
  };

  return (
    <ModalDialog
      isOpen={isOpen}
      onClose={onClose}
      ariaLabelledBy="export-modal-title"
      testId="export-verify-modal"
      initialFocusRef={closeButtonRef}
      backdropClassName="backdrop:bg-[#07090E]/80"
    >
      <div className="w-[min(42rem,calc(100vw-2rem))] max-h-[calc(100vh-2rem)] overflow-y-auto bg-[#0E131D] border border-border-subtle rounded-lg shadow-2xl">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-border-subtle flex items-center justify-between">
          <div>
            <h2 id="export-modal-title" className="text-sm font-semibold text-[#F8FAFC] font-display flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-[#06B6D4]" />
              {simple ? 'Export a copy' : 'Export, Verify & Record'}
            </h2>
            <p className="text-[11px] font-mono text-[#94A3B8] mt-0.5 break-all">
              {model.fileName} {!simple && <>· {modifiedCount} modified · {promotedCount} promoted</>}
            </p>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            aria-label="Close export modal"
            className="p-1.5 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {!simple && (
        <TabList
          idPrefix={exportTabs.idPrefix}
          ariaLabel="Export and verification modes"
          activeId={tab}
          onChange={setTab}
          className="grid grid-cols-3 border-b border-border-subtle bg-[#0B0F17] text-xs font-mono"
          items={[
            {
              id: 'checkpoint',
              label: (
                <>
                  <FileCheck2 className="w-3.5 h-3.5" aria-hidden="true" />
                  Verified Binary
                </>
              ),
            },
            {
              id: 'wmap',
              label: (
                <>
                  <MapPin className="w-3.5 h-3.5" aria-hidden="true" />
                  .wmap Recorder
                </>
              ),
            },
            {
              id: 'mesh3d',
              label: (
                <>
                  <Box className="w-3.5 h-3.5" aria-hidden="true" />
                  3D Mesh (.glb/.ply)
                </>
              ),
            },
          ]}
          tabClassName={(_item, active) =>
            `py-2.5 flex items-center justify-center gap-1.5 border-b-2 ${
              active
                ? 'border-[#06B6D4] text-[#F8FAFC] bg-[#0E131D]'
                : 'border-transparent text-text-muted hover:text-[#CBD5E1]'
            }`
          }
        />
        )}

        {/* Body */}
        <TabPanel idPrefix={exportTabs.idPrefix} tabId={tab}
          {...(simple ? { role: undefined, 'aria-labelledby': undefined } : {})}
          className="p-5 space-y-4">
          {error && (
            <InlineAlert severity="error" announceMode="none" className="p-3 text-xs font-mono">
              {error}
            </InlineAlert>
          )}

          {/* TAB 1: VERIFIED CHECKPOINT EXPORT */}
          {tab === 'checkpoint' && (
            <div className="space-y-4">
              {model.format === 'wmap' ? (
                <div className="p-3 rounded bg-[#141B29] border border-[#F59E0B]/40 text-xs font-mono text-[#FDE68A]">
                  Active file is a read-only .wmap visual snapshot containing zero runnable weights. Switch to the 3D Mesh tab to export .glb/.ply geometry.
                </div>
              ) : (
                <>
                  {simple ? (
                    <p className="text-sm text-slate-300">
                      Check the file before saving a copy in its original format. Your original stays unchanged. Test the edited model separately to see how it performs.
                    </p>
                  ) : (
                  <div className="grid sm:grid-cols-2 gap-3 text-xs font-mono">
                    <label className="space-y-1">
                      <span className="text-[#94A3B8]">Output Binary Format</span>
                      <select
                        disabled={busy}
                        value={targetFormat}
                        onChange={(e) => {
                          setTargetFormat(e.target.value as 'gguf' | 'safetensors' | 'onnx' | 'npy');
                          setExportArtifact(null);
                        }}
                        className="w-full bg-[#07090E] border border-control-border hover:border-control-border-hover rounded px-2.5 py-2 text-[#F8FAFC]"
                      >
                        <option value="gguf">GGUF v3 (.gguf)</option>
                        <option value="safetensors">SafeTensors (.safetensors)</option>
                        <option value="onnx">ONNX Protobuf (.onnx)</option>
                        <option value="npy">NumPy Active Tensor (.npy)</option>
                      </select>
                    </label>
                    <div className="bg-[#141B29] border border-border-subtle rounded px-3 py-2 flex flex-col justify-center">
                      <span className="text-[10px] text-text-muted">
                        {model.isDiskBacked ? 'Zero-RAM Streaming Guarantee' : 'Integrity Guarantee'}
                      </span>
                      <span className="text-[#10B981] text-[11px] mt-0.5">
                        {model.isDiskBacked
                          ? 'Header re-parse + zero-copy disk slice SHA-256'
                          : 'Re-parse + SHA-256 on untouched tensors'}
                      </span>
                    </div>
                  </div>
                  )}
                  {hasAnyNonFinite && simple && <p role="alert">This copy contains invalid numbers. Undo the affected edits before exporting.</p>}
                  {hasAnyNonFinite && !simple && (
                    <div className="p-3 rounded bg-[#F43F5E]/15 border border-[#F43F5E]/50 space-y-2 text-xs font-mono text-[#FDA4AF]">
                      <div className="flex items-center gap-2 font-semibold">
                        <AlertTriangle className="w-4 h-4 text-[#F43F5E]" />
                        Non-Finite Weights (NaN / ±Inf) Detected
                      </div>
                      <label className="flex items-center gap-2 text-[11px] text-[#E2E8F0] cursor-pointer">
                        <input
                          type="checkbox"
                          checked={allowNonFinite}
                          onChange={(e) => {setAllowNonFinite(e.target.checked);setExportArtifact(null);}}
                          className="accent-[#F43F5E]"
                        />
                        Override NaN/Inf safety guard and allow export
                      </label>
                    </div>
                  )}

                  {structureReport && structureFailures.length > 0 && (
                    <div
                      className={`p-3 rounded border space-y-1 text-xs font-mono ${
                        structureBlocked
                          ?'bg-[#F43F5E]/15 border-[#F43F5E]/50 text-[#FDA4AF]'
                          : 'bg-[#F59E0B]/10 border-[#F59E0B]/40 text-[#FDE68A]'
                      }`}
                    >
                      <div className="flex items-center gap-2 font-semibold">
                        <AlertTriangle className={structureBlocked ? 'text-[#F43F5E]' : 'text-[#F59E0B]'} />
                        Model Structure {structureBlocked ? 'Errors — Export Blocked' : 'Warnings'}
                      </div>
                      {structureFailures.slice(0, 4).map((msg, i) => (
                        <div key={i}>• {msg}</div>
                      ))}
                      {structureFailures.length > 4 && <div>• +{structureFailures.length - 4} more</div>}
                    </div>
                  )}

                  <div className="flex flex-wrap items-center gap-2">
                    {(!simple || !exportArtifact?.report.passed) && (
                      <button
                        type="button"
                        disabled={busy || structureBlocked || (hasAnyNonFinite && !allowNonFinite)}
                        onClick={handleRunVerifyExport}
                        className="px-4 py-2 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold disabled:opacity-40 cursor-pointer"
                      >
                        {simple ? (busy ? 'Checking…' : 'Check copy') : busy ? 'Serializing & Verifying SHA-256...' : 'Build & Verify SHA-256'}
                      </button>
                    )}
                    {busy && onCancelExportVerification && (
                      <button
                        type="button"
                        onClick={onCancelExportVerification}
                        className="px-3 py-2 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#F43F5E]/50 text-[#FDA4AF] text-xs font-semibold cursor-pointer"
                      >
                        Cancel Verification
                      </button>
                    )}
                    {exportArtifact?.report.passed && (
                      <button
                        type="button"
                        disabled={streamSavePct !== null}
                        onClick={handleDownloadArtifact}
                        className="px-4 py-2 rounded bg-[#10B981] hover:bg-[#34D399] text-[#07090E] text-xs font-semibold flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                      >
                        <Download className="w-3.5 h-3.5" />
                        {streamSavePct !== null
                          ? `Streaming to disk (${streamSavePct}%)...`
                          : simple ? 'Save copy' : `Save ${exportArtifact.fileName} (${formatBytes(exportArtifact.report.exportedBytes)})`}
                      </button>
                    )}
                  </div>

                  {simple && exportArtifact?.report.passed && (
                    <p role="status" className="break-all text-sm text-emerald-300">Ready to save {exportArtifact.fileName} ({formatBytes(exportArtifact.report.exportedBytes)})</p>
                  )}
                  {exportArtifact && (!simple || !exportArtifact.report.passed) && (
                    <InlineAlert
                      severity={exportArtifact.report.passed ? 'success' : 'error'}
                      announceMode="none"
                      className="p-3.5 font-mono text-xs space-y-2"
                      data-testid="verification-report"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-semibold flex items-center gap-1.5 text-[#F8FAFC]">
                          <CheckCircle2
                            className={`w-4 h-4 ${exportArtifact.report.passed ?'text-[#10B981]' : 'text-[#F43F5E]'}`}
                          />
                          {exportArtifact.report.passed ? 'Verification Passed' : 'Verification Failed · Save blocked'}
                          {exportArtifact.report.isStreamingExport && (
                            <span className="text-[10px] font-normal text-[#22D3EE] ml-1">
                              (Zero-RAM Stream)
                            </span>
                          )}
                        </span>
                        <span className="text-[11px] text-[#94A3B8] tabular-nums">
                          {formatBytes(exportArtifact.report.exportedBytes)}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px] text-[#CBD5E1] tabular-nums">
                        <div>
                          Untouched SHA-256:{' '}
                          <span className={exportArtifact.report.untouchedSkipped ? 'text-[#F59E0B]' : 'text-[#10B981]'}>
                            {exportArtifact.report.verifiedUntouchedCount}/{exportArtifact.report.untouchedTensorCount}
                            {exportArtifact.report.untouchedSkipped
                              ? ` (${exportArtifact.report.untouchedSkipped} skipped)`
                              : ''}
                          </span>
                        </div>
                        <div className="flex items-center gap-4">
                          <div>
                            Modified: <span className="text-[#F59E0B]">{exportArtifact.report.modifiedTensorCount}</span>
                          </div>
                          <div>
                            Promoted:{' '}
                            <span className="text-[#22D3EE]">
                              {exportArtifact.report.tensorDigests.filter((d) => d.status === 'promoted').length}
                            </span>
                          </div>
                        </div>
                      </div>
                      <ul className="text-[11px] text-[#94A3B8] space-y-0.5 pt-1 border-t border-border-subtle">
                        {exportArtifact.report.invariantChecks.map((chk, i) => (
                          <li key={i} className={chk.passed ? 'text-[#CBD5E1]' : 'text-[#FDA4AF]'}>
                            · [{chk.passed ? 'OK' : 'FAIL'}] {chk.name}: {chk.detail}
                          </li>
                        ))}
                      </ul>
                    </InlineAlert>
                  )}
                </>
              )}
            </div>
          )}

          {/* TAB 2: PORTABLE .WMAP PATTERN RECORDER */}
          {tab === 'wmap' && (
            <div className="space-y-4">
              <p className="text-xs text-[#94A3B8] leading-relaxed">
                Records a compact, portable <span className="font-mono text-[#E2E8F0]">.wmap</span> v1 binary snapshot (32B header + SHA-256 prefix + JSON skeleton + pooled 3-channel <span className="font-mono">[abs_max, signed_mean, std_dev]</span> LOD grids). For a new complete source pattern, all outer slices are pooled, using a complete own scalar buffer or a verified bounded original read. Partial edited or unsupported inputs are refused; old snapshots keep their recorded provenance. Contains <strong className="text-[#F8FAFC]">zero runnable weights</strong> and reconstructs standalone in WeightLab 3D.
              </p>

              <ToggleGroup ariaLabel="LOD Grid Resolution" className="flex items-center gap-3 text-xs font-mono">
                <span className="text-[#94A3B8]">LOD Grid Resolution:</span>
                {([32, 64, 128] as const).map((r) => (
                  <ToggleChip
                    key={r}
                    pressed={wmapRes === r}
                    disabled={busy}
                    onClick={() => {
                      setWmapRes(r);
                      setWmapArtifact(null);
                    }}
                    className={`px-3 py-1 rounded border ${
                      wmapRes === r
                        ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#22D3EE]'
                        : 'bg-[#141B29] border-control-border hover:border-control-border-hover text-[#94A3B8]'
                    }`}
                  >
                    {r}×{r}
                  </ToggleChip>
                ))}
              </ToggleGroup>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleRecordWmap}
                  className="px-4 py-2 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold disabled:opacity-40"
                >
                  {busy ? 'Recording .wmap...' : 'Record .wmap Pattern Snapshot'}
                </button>
                {wmapArtifact && (
                  <>
                    <button
                      type="button"
                      onClick={() => downloadBytes(wmapArtifact.bytes, wmapArtifact.fileName)}
                      className="px-3.5 py-2 rounded bg-[#10B981] hover:bg-[#34D399] text-[#07090E] text-xs font-semibold flex items-center gap-1.5"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Download ({formatBytes(wmapArtifact.bytes.byteLength)})
                    </button>
                    <button
                      type="button"
                      onClick={async () => {
                        const loaded = await onLoadWmapStandalone(wmapArtifact.bytes, wmapArtifact.fileName);
                        if (loaded !== false) onClose();
                      }}
                      className="px-3.5 py-2 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#06B6D4]/50 text-[#22D3EE] text-xs font-mono"
                    >
                      Load .wmap Standalone in 3D
                    </button>
                  </>
                )}
              </div>

              {wmapArtifact && (
                <InlineAlert
                  severity="info"
                  announceMode="none"
                  className="p-3 bg-[#141B29] border-border-subtle text-[11px] font-mono text-[#CBD5E1] space-y-1"
                >
                  <div>
                    File: {wmapArtifact.fileName} · Size: {formatBytes(wmapArtifact.bytes.byteLength)} ·{' '}
                    {wmapArtifact.tensorCount} tensors
                  </div>
                  <div className="text-[#94A3B8]">
                    Zero runnable weights · Compression ratio: {wmapArtifact.compressionRatio.toFixed(1)}×
                  </div>
                </InlineAlert>
              )}
            </div>
          )}

          {/* TAB 3: 3D MESH EXPORTER (.GLB / .PLY) */}
          {tab === 'mesh3d' && (
            <div className="space-y-4">
              <p className="text-xs text-[#94A3B8] leading-relaxed">
                Export vertex-colored 3D weight topography directly to Blender, Unreal, or MeshLab as binary glTF 2.0 (<span className="font-mono text-[#E2E8F0]">.glb</span>) or Stanford <span className="font-mono text-[#E2E8F0]">.ply</span>.
              </p>

              <ToggleGroup ariaLabel="3D mesh export target" className="grid grid-cols-2 gap-2 text-xs font-mono">
                <ToggleChip
                  pressed={meshTarget === 'tensor'}
                  onClick={() => setMeshTarget('tensor')}
                  className={`p-3 rounded border text-left ${
                    meshTarget ==='tensor'
                      ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#F8FAFC]'
                      : 'bg-[#141B29] border-control-border hover:border-control-border-hover text-[#94A3B8]'
                  }`}
                >
                  <div className="font-semibold">Active Tensor Terrain</div>
                  <div className="text-[10px] text-[#94A3B8] truncate mt-0.5">{activeTensor?.name ?? 'None'}</div>
                </ToggleChip>
                <ToggleChip
                  pressed={meshTarget === 'full_model'}
                  onClick={() => setMeshTarget('full_model')}
                  className={`p-3 rounded border text-left ${
                    meshTarget ==='full_model'
                      ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#F8FAFC]'
                      : 'bg-[#141B29] border-control-border hover:border-control-border-hover text-[#94A3B8]'
                  }`}
                >
                  <div className="font-semibold">Full 3D Model Stack</div>
                  <div className="text-[10px] text-[#94A3B8] mt-0.5">{model.tensors.length} layered meshes</div>
                </ToggleChip>
              </ToggleGroup>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => handleExportMesh('glb')}
                  className="px-4 py-2 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold flex items-center gap-1.5 disabled:opacity-40"
                >
                  <Download className="w-3.5 h-3.5" />
                  Export Binary .glb
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => handleExportMesh('ply')}
                  className="px-4 py-2 rounded bg-[#141B29] hover:bg-[#1E293B] border border-control-border hover:border-control-border-hover text-[#E2E8F0] text-xs font-semibold flex items-center gap-1.5 disabled:opacity-40"
                >
                  <Download className="w-3.5 h-3.5" />
                  Export Vertex-Colored .ply
                </button>
              </div>

              {meshStatus && (
                <InlineAlert severity="success" announceMode="none" className="p-2.5 text-xs font-mono">
                  {meshStatus}
                </InlineAlert>
              )}
            </div>
          )}
        </TabPanel>
      </div>
    </ModalDialog>
  );
};
