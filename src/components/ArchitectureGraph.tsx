import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Maximize2, ZoomIn, ZoomOut } from 'lucide-react';
import { formatBytes, formatParams } from '../core/colormaps';
import { UnifiedModel } from '../core/types';
import { layoutGraph } from '../core/graphLayout.js';
import { formatAccessibleStateSuffix, VISUAL_ENCODING_TOKENS } from '../core/visualEncoding';
import { EncodingLegend } from './EncodingLegend';

interface ArchitectureGraphProps {
  model: UnifiedModel;
  selectedTensorName: string;
  modifiedTensorNames: Set<string>;
  onSelectTensor: (name: string) => void;
}

export const ArchitectureGraph: React.FC<ArchitectureGraphProps> = ({
  model,
  selectedTensorName,
  modifiedTensorNames,
  onSelectTensor,
}) => {
  const declaredGraph=model.graph.evidence==="declared-onnx";
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 40, y: 28 });
  const dragRef = useRef<{ active: boolean; startX: number; startY: number; origX: number; origY: number }>({
    active: false,
    startX: 0,
    startY: 0,
    origX: 0,
    origY: 0,
  });

  const svgRef=useRef<SVGSVGElement>(null);
  const {nodes,edges,headings,width:canvasW,height:canvasH}=useMemo(()=>layoutGraph(model.graph.nodes,model.graph.edges,declaredGraph),[model,declaredGraph]);
  const maxFootprint=nodes.reduce((m,n)=>Math.max(m,declaredGraph?n.node.paramCount:n.node.storedBytes??n.node.paramCount),1);
  const fit=()=>{const box=svgRef.current?.getBoundingClientRect();if(!box)return;const z=Math.max(.12,Math.min(1,(box.width-30)/canvasW,(box.height-30)/canvasH));setZoom(z);setPan({x:15,y:15});};
  useEffect(()=>{const box=svgRef.current?.getBoundingClientRect();const active=nodes.find(n=>n.node.tensorNames.includes(selectedTensorName));if(!box||!active)return;const margin=15;setPan(old=>{let x=old.x,y=old.y;const left=active.x*zoom+x,right=(active.x+active.w)*zoom+x,top=active.y*zoom+y,bottom=(active.y+active.h)*zoom+y;if(left<margin)x+=margin-left;else if(right>box.width-margin)x-=right-(box.width-margin);if(top<margin)y+=margin-top;else if(bottom>box.height-margin)y-=bottom-(box.height-margin);return x===old.x&&y===old.y?old:{x,y};});},[nodes,selectedTensorName,zoom]);
  const onMouseDown = (e: React.MouseEvent<SVGSVGElement>) => {
    if ((e.target as HTMLElement).closest('g[data-node]')) return;
    dragRef.current = { active: true, startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y };
  };

  const onMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!dragRef.current.active) return;
    setPan({
      x: dragRef.current.origX + (e.clientX - dragRef.current.startX),
      y: dragRef.current.origY + (e.clientY - dragRef.current.startY),
    });
  };

  const onMouseUp = () => {
    dragRef.current.active = false;
  };

  const activeNode = nodes.find((n) => n.node.tensorNames.includes(selectedTensorName));

  return (
    <div className="relative w-full h-full bg-[#07090E] overflow-hidden flex flex-col" data-testid="architecture-graph">
      {/* Top toolbar inside graph */}
      <div className="flex items-center justify-between px-3 py-2 border-b border-border-subtle bg-[#0E131D] text-[11px] font-mono">
        <div className="text-[#94A3B8]">
          <span className="text-[#F8FAFC] font-semibold">
            {declaredGraph ? 'Declared ONNX computation graph' : 'Stored tensor groups · execution unknown'}
          </span>
          <span className="mx-1.5 text-text-muted">·</span>
          <span>{nodes.length} nodes</span>
          <span className="mx-1.5 text-text-muted">·</span>
          <span>{declaredGraph? edges.length+" declared edges" : "Execution edges unavailable"}</span>
        </div>
        <div className="flex items-center gap-3">
          <EncodingLegend
            compact
            ariaLabel="Graph node state legend"
            items={[{ tokenKey: 'modified', label: `${VISUAL_ENCODING_TOKENS.modified.glyph} ${VISUAL_ENCODING_TOKENS.modified.shortCode} Modified` }]}
          />
          <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.12, z - 0.15))}
            className="p-1 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0]"
            aria-label="Zoom out graph"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="px-1.5 text-[#94A3B8] tabular-nums">{Math.round(zoom * 100)}%</span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2.2, z + 0.15))}
            className="p-1 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0]"
            aria-label="Zoom in graph"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              fit();
            }}
            className="p-1 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0]"
            aria-label="Fit graph viewport"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
          </div>
        </div>
      </div>

      {/* Interactive SVG Canvas */}
      <div className="relative flex-1 overflow-hidden">
        <svg ref={svgRef}
          className="w-full h-full cursor-grab active:cursor-grabbing"
          onMouseDown={onMouseDown}
          onMouseMove={onMouseMove}
          onMouseUp={onMouseUp}
          onMouseLeave={onMouseUp}
        >
          <defs>
            <marker id="wl-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
            </marker>
          </defs>

          <g transform={`translate(${pan.x}, ${pan.y}) scale(${zoom})`}>
            {/* Subtle background grid */}
            <rect x={0} y={0} width={canvasW} height={canvasH} fill="transparent" />

            {/* Edges */}
            {headings.map(h=><text key={h.label} x={h.x} y={h.y} fill="#5EEAD4" fontSize="12" fontWeight="600">{h.label}</text>)}
            {edges.map(e=>(
              <g key={e.id} data-edge-from={e.edge.from} data-edge-to={e.edge.to} data-edge-label={e.edge.label??""}>
                <title>{e.edge.from} → {e.edge.to} · {e.edge.label??"Declared value"}</title>
                <path d={e.path} fill="none" stroke="#64748B" strokeWidth={1.6} markerEnd="url(#wl-arrow)" />
                {e.edge.label&&<text x={e.labelX} y={e.labelY} fill="#94A3B8" fontSize="10" textAnchor="middle" stroke="#0B0F17" strokeWidth="0.7" paintOrder="stroke">{e.edge.label.length>24?e.edge.label.slice(0,23)+"…":e.edge.label}</text>}
              </g>
            ))}
            {/* Nodes */}
            {nodes.map(({ node, x, y, w, h }) => {
              const isSelected = node.tensorNames.includes(selectedTensorName);
              const isModified = node.tensorNames.some((n) => modifiedTensorNames.has(n));
              const fillRatio = Math.max(0.04, Math.min(1, (declaredGraph?node.paramCount:node.storedBytes??node.paramCount) / maxFootprint));
              const primaryTensor = node.tensorNames[0];
              const displayLabel=declaredGraph?node.label:node.group+" · "+(node.storageRole==="Other"?"Other (unknown)":node.storageRole??"Unclassified");

              const modifiedToken = VISUAL_ENCODING_TOKENS.modified;
              const modSuffix = isModified ? ` · ${formatAccessibleStateSuffix({ isModified: true })}` : '';

              return (
                <g
                  key={node.id}
                  data-node={node.id}
                  data-scope={node.storageScope}
                  data-role={node.storageRole}
                  aria-label={`${node.label} · ${node.tensorNames.length} stored tensors${modSuffix}`}
                  role={primaryTensor?"button":undefined} tabIndex={primaryTensor?0:undefined}
                  aria-pressed={primaryTensor?isSelected:undefined}
                  onKeyDown={e=>{if(primaryTensor&&(e.key==="Enter"||e.key===" ")){e.preventDefault();onSelectTensor(primaryTensor);}}}
                  transform={`translate(${x}, ${y})`}
                  className={primaryTensor ? 'cursor-pointer' : 'cursor-default'}
                  onClick={() => {
                    if (primaryTensor) onSelectTensor(primaryTensor);
                  }}
                >
                  <title>{node.label} · {node.tensorNames.length} tensor(s){modSuffix} · {declaredGraph?"declared operator":((node.storedBytes??0).toLocaleString()+" exact stored bytes, "+node.paramCount.toLocaleString()+" stored elements; no execution evidence")}</title>
                  <rect
                    width={w}
                    height={h}
                    rx={6}
                    fill={isSelected ? '#122233' : '#0E131D'}
                    stroke={isSelected ? '#06B6D4' : isModified ? modifiedToken.color : '#1E293B'}
                    strokeWidth={isSelected ? 1.8 : isModified ? 1.5 : 1.2}
                    strokeDasharray={isModified && !isSelected ? modifiedToken.dashArray.join(' ') : undefined}
                  />
                  {/* Parameter footprint bar */}
                  <rect x={10} y={h - 10} width={w - 20} height={3} rx={1.5} fill="#1E293B" />
                  <rect
                    x={10}
                    y={h - 10}
                    width={(w - 20) * fillRatio}
                    height={3}
                    rx={1.5}
                    fill={isModified ? modifiedToken.color : '#06B6D4'}
                  />

                  <text x={12} y={22} fill="#F8FAFC" fontSize={12} fontFamily="IBM Plex Sans, sans-serif" fontWeight={600}>
                    {displayLabel.length>(isModified?28:35)?displayLabel.slice(0,isModified?27:34)+"…":displayLabel}
                  </text>
                  <text x={12} y={40} fill="#94A3B8" fontSize={10} fontFamily="JetBrains Mono, monospace">
                    {declaredGraph?node.opType:"Stored bytes"} · {declaredGraph?formatParams(node.paramCount):formatBytes(node.storedBytes??0)} · {node.tensorNames.length} tensor
                    {node.tensorNames.length === 1 ? '' : 's'}
                  </text>

                  {isModified && (
                    <g data-testid="node-modified-badge" aria-hidden="true">
                      <rect
                        x={w - 50}
                        y={8}
                        width={42}
                        height={16}
                        rx={3}
                        fill="#1A150B"
                        stroke={modifiedToken.color}
                        strokeWidth={1.1}
                      />
                      <text
                        x={w - 29}
                        y={19}
                        textAnchor="middle"
                        fill="#FEF3C7"
                        fontSize={9}
                        fontFamily="JetBrains Mono, monospace"
                        fontWeight={700}
                      >
                        {`${modifiedToken.glyph} ${modifiedToken.shortCode}`}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}
          </g>
        </svg>

      </div>
        {/* Bottom tensor selector strip when selected node owns multiple tensors */}
        {activeNode && activeNode.node.tensorNames.length > 1 && (
          <div className="shrink-0 mx-3 mb-2 mt-1 bg-[#0E131D] border border-border-subtle rounded px-3 py-2 flex items-center gap-2 overflow-x-auto text-[11px] font-mono">
            <span className="text-[#94A3B8] shrink-0">{activeNode.node.label}:</span>
            {activeNode.node.tensorNames.map((tName) => {
              const active = tName === selectedTensorName;
              const mod = modifiedTensorNames.has(tName);
              return (
                <button
                  key={tName}
                  type="button"
                  aria-label={mod ? `${tName} (modified)` : tName}
                  onClick={() => onSelectTensor(tName)}
                  className={`px-2 py-0.5 rounded shrink-0 border ${
                    active
                      ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#F8FAFC]'
                      : 'bg-[#141B29] border-border-subtle text-[#94A3B8] hover:text-[#F8FAFC]'
                  }`}
                >
                  {tName}
                  {mod && (
                    <span className="ml-1.5 text-[#FEF3C7] font-semibold">
                      {VISUAL_ENCODING_TOKENS.modified.glyph} {VISUAL_ENCODING_TOKENS.modified.shortCode}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        )}
    </div>
  );
};
