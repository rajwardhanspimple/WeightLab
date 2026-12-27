import React, { useId, useState } from 'react';
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  ChevronLeft,
  ChevronRight,
  CornerDownLeft,
  Move,
  RotateCcw,
  RotateCw,
  SlidersHorizontal,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type { AccessibleOrbitActions } from './useAccessibleOrbitControls';

export interface Accessible3DViewportProps {
  children: React.ReactNode;
  summary: string;
  controlsApi: AccessibleOrbitActions;
  className?: string;
  dataTestId?: string;
  controlsOffsetClassName?: string;
  canStepItems?: boolean;
  canActivateItem?: boolean;
  activateLabel?: string;
  itemNoun?: string;
}

const CTRL_BTN_CLS =
  'min-w-7 min-h-7 px-1.5 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[#E2E8F0] hover:text-[#F8FAFC] flex items-center justify-center gap-1 cursor-pointer transition-colors disabled:opacity-35 disabled:cursor-not-allowed focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-[#22D3EE]';

export const Accessible3DViewport: React.FC<Accessible3DViewportProps> = ({
  children,
  summary,
  controlsApi,
  className = 'relative w-full h-full bg-[#07090E] overflow-hidden select-none',
  dataTestId,
  controlsOffsetClassName = 'bottom-14 right-3',
  canStepItems = true,
  canActivateItem = true,
  activateLabel = 'Activate Item',
  itemNoun = 'item',
}) => {
  const [expanded, setExpanded] = useState(false);
  const panelId = useId();

  return (
    <div className={className} data-testid={dataTestId}>
      {children}

      {/* Visually hidden dynamic scene summary linked via aria-describedby on the WebGL canvas */}
      <div id={controlsApi.descriptionId} className="sr-only" data-testid="accessible-3d-summary">
        {summary}
      </div>

      {/* Throttled / debounced polite live region for camera & selection announcements */}
      <div
        role="status"
        aria-live="polite"
        aria-atomic="true"
        className="sr-only"
        data-testid="accessible-3d-live"
      >
        {controlsApi.liveMessage}
      </div>

      {/* Collapsible single-pointer camera & item navigation control bar (WCAG 2.2 SC 2.5.7 G219) */}
      <div
        className={`absolute ${controlsOffsetClassName} z-30 flex flex-col items-end gap-1.5 pointer-events-none`}
        data-testid="accessible-3d-controls"
      >
        {expanded && (
          <div
            id={panelId}
            role="toolbar"
            aria-label="3D viewport camera and selection controls"
            className="pointer-events-auto bg-[#0E131D]/95 border border-[#1E293B] rounded-md p-2 shadow-xl text-[10px] font-mono text-[#CBD5E1] flex flex-col gap-2 max-w-[272px]"
          >
            {/* Orbit & Pan Grids */}
            <div className="flex items-start gap-2.5">
              <div className="flex flex-col items-center gap-1" role="group" aria-label="Orbit camera">
                <span className="text-[9px] uppercase tracking-wider text-[#94A3B8]">Orbit</span>
                <div className="grid grid-cols-3 gap-1">
                  <span />
                  <button
                    type="button"
                    aria-label="Orbit Up"
                    title="Orbit Up (Arrow Up)"
                    onClick={controlsApi.orbitUp}
                    className={CTRL_BTN_CLS}
                  >
                    <ArrowUp className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                  <span />
                  <button
                    type="button"
                    aria-label="Orbit Left"
                    title="Orbit Left (Arrow Left)"
                    onClick={controlsApi.orbitLeft}
                    className={CTRL_BTN_CLS}
                  >
                    <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    aria-label="Reset View"
                    title="Reset View (Home or 0)"
                    onClick={controlsApi.resetView}
                    className={`${CTRL_BTN_CLS} text-[#22D3EE]`}
                  >
                    <span className="text-[10px] font-bold leading-none">0</span>
                  </button>
                  <button
                    type="button"
                    aria-label="Orbit Right"
                    title="Orbit Right (Arrow Right)"
                    onClick={controlsApi.orbitRight}
                    className={CTRL_BTN_CLS}
                  >
                    <RotateCw className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                  <span />
                  <button
                    type="button"
                    aria-label="Orbit Down"
                    title="Orbit Down (Arrow Down)"
                    onClick={controlsApi.orbitDown}
                    className={CTRL_BTN_CLS}
                  >
                    <ArrowDown className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                  <span />
                </div>
              </div>

              <div className="w-px self-stretch bg-[#1E293B]" />

              <div className="flex flex-col items-center gap-1" role="group" aria-label="Pan camera">
                <span className="text-[9px] uppercase tracking-wider text-[#94A3B8] flex items-center gap-0.5">
                  <Move className="w-2.5 h-2.5" aria-hidden="true" />
                  Pan
                </span>
                <div className="grid grid-cols-3 gap-1">
                  <span />
                  <button
                    type="button"
                    aria-label="Pan Up"
                    title="Pan Up (Shift + Arrow Up)"
                    onClick={controlsApi.panUp}
                    className={CTRL_BTN_CLS}
                  >
                    <ArrowUp className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                  <span />
                  <button
                    type="button"
                    aria-label="Pan Left"
                    title="Pan Left (Shift + Arrow Left)"
                    onClick={controlsApi.panLeft}
                    className={CTRL_BTN_CLS}
                  >
                    <ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                  <span className="min-w-7 min-h-7 flex items-center justify-center text-[#475569]">·</span>
                  <button
                    type="button"
                    aria-label="Pan Right"
                    title="Pan Right (Shift + Arrow Right)"
                    onClick={controlsApi.panRight}
                    className={CTRL_BTN_CLS}
                  >
                    <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                  <span />
                  <button
                    type="button"
                    aria-label="Pan Down"
                    title="Pan Down (Shift + Arrow Down)"
                    onClick={controlsApi.panDown}
                    className={CTRL_BTN_CLS}
                  >
                    <ArrowDown className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                  <span />
                </div>
              </div>
            </div>

            {/* Zoom & Reset Row */}
            <div className="flex items-center gap-1 pt-1.5 border-t border-[#1E293B]" role="group" aria-label="Zoom controls">
              <button
                type="button"
                aria-label="Zoom In"
                title="Zoom In (+ or =)"
                onClick={controlsApi.zoomIn}
                className={`${CTRL_BTN_CLS} flex-1`}
              >
                <ZoomIn className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Zoom +</span>
              </button>
              <button
                type="button"
                aria-label="Zoom Out"
                title="Zoom Out (-)"
                onClick={controlsApi.zoomOut}
                className={`${CTRL_BTN_CLS} flex-1`}
              >
                <ZoomOut className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Zoom −</span>
              </button>
            </div>

            {/* Item Stepping & Activation Row */}
            <div className="flex items-center gap-1 pt-1.5 border-t border-[#1E293B]" role="group" aria-label="Item navigation">
              <button
                type="button"
                aria-label={`Previous Item (${itemNoun})`}
                title={`Previous ${itemNoun} ([)`}
                disabled={!canStepItems}
                onClick={controlsApi.stepPrev}
                className={CTRL_BTN_CLS}
              >
                <ChevronLeft className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Prev</span>
              </button>
              <button
                type="button"
                aria-label={`Next Item (${itemNoun})`}
                title={`Next ${itemNoun} (])`}
                disabled={!canStepItems}
                onClick={controlsApi.stepNext}
                className={CTRL_BTN_CLS}
              >
                <span>Next</span>
                <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
              <button
                type="button"
                aria-label={`Activate Item (${activateLabel})`}
                title={`${activateLabel} (Enter or Space)`}
                disabled={!canActivateItem}
                onClick={controlsApi.activateItem}
                className={`${CTRL_BTN_CLS} flex-1 bg-[#06B6D4]/15 hover:bg-[#06B6D4]/25 border-[#06B6D4]/45 text-[#22D3EE]`}
              >
                <CornerDownLeft className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span className="truncate">{activateLabel}</span>
              </button>
            </div>
          </div>
        )}

        <button
          ref={controlsApi.toolbarFocusRef}
          type="button"
          aria-expanded={expanded}
          aria-controls={panelId}
          aria-label={expanded ? 'Hide 3D camera controls' : 'Show 3D camera controls'}
          onClick={() => setExpanded((prev) => !prev)}
          className="pointer-events-auto min-w-7 min-h-7 px-2.5 py-1 rounded bg-[#0E131D]/95 hover:bg-[#141B29] border border-[#1E293B] hover:border-[#06B6D4]/60 text-[10px] font-mono text-[#E2E8F0] flex items-center gap-1.5 shadow-lg cursor-pointer transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#22D3EE]"
        >
          <SlidersHorizontal className="w-3.5 h-3.5 text-[#22D3EE]" aria-hidden="true" />
          <span>3D Nav</span>
        </button>
      </div>
    </div>
  );
};
