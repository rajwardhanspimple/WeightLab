import React, { useMemo, useRef, useState } from 'react';
import { Maximize2, ZoomIn, ZoomOut } from 'lucide-react';
import { formatParams } from '../core/colormaps';
import { GraphNode, UnifiedModel } from '../core/types';

interface ArchitectureGraphProps {
  model: UnifiedModel;
  selectedTensorName: string;
  modifiedTensorNames: Set<string>;
  onSelectTensor: (name: string) => void;
}

interface PositionedNode {
  node: GraphNode;
  x: number;
  y: number;
  w: number;
  h: number;
}

export const ArchitectureGraph: React.FC<ArchitectureGraphProps> = ({
  model,
  selectedTensorName,
  modifiedTensorNames,
  onSelectTensor,
}) => {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 40, y: 28 });
  const dragRef = useRef<{ active: boolean; startX: number; startY: number; origX: number; origY: number }>({
    active: false,
    startX: 0,
    startY: 0,
    origX: 0,
    origY: 0,
  });

  const { nodes, edges, maxParams, canvasW, canvasH } = useMemo(() => {
    const rawNodes = model.graph.nodes;
    const rawEdges = model.graph.edges;
    const nodeW = 248;
    const nodeH = 68;
    const rowGap = 96;
    const colGap = 290;

    // Organize nodes cleanly into layered columns or vertical sequence
    const positioned: PositionedNode[] = [];
    const byId = new Map<string, PositionedNode>();
    let maxP = 1;

    rawNodes.forEach((n, idx) => {
      if (n.paramCount > maxP) maxP = n.paramCount;
      const col = rawNodes.length > 10 ? idx % 2 : 0;
      const row = rawNodes.length > 10 ? Math.floor(idx / 2) : idx;
      const p: PositionedNode = {
        node: n,
        x: 60 + col * colGap,
        y: 36 + row * rowGap,
        w: nodeW,
        h: nodeH,
      };
      positioned.push(p);
      byId.set(n.id, p);
    });

    const maxX = positioned.reduce((m, n) => Math.max(m, n.x + n.w), 500) + 80;
    const maxY = positioned.reduce((m, n) => Math.max(m, n.y + n.h), 400) + 80;

    const resolvedEdges = rawEdges
      .map((e) => {
        const s = byId.get(e.from);
        const t = byId.get(e.to);
        if (!s || !t) return null;
        return { id: `${e.from}->${e.to}`, s, t, label: e.label };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);

    return { nodes: positioned, edges: resolvedEdges, maxParams: maxP, canvasW: maxX, canvasH: maxY };
  }, [model]);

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
      <div className="flex items-center justify-between px-3 py-2 border-b border-[#1E293B] bg-[#0E131D] text-[11px] font-mono">
        <div className="text-[#94A3B8]">
          <span className="text-[#F8FAFC] font-semibold">
            {model.format === 'onnx' ? 'Native ONNX Computation DAG' : 'Inferred Layer Architecture DAG'}
          </span>
          <span className="mx-1.5 text-[#475569]">·</span>
          <span>{nodes.length} nodes</span>
          <span className="mx-1.5 text-[#475569]">·</span>
          <span>{edges.length} edges</span>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.45, z - 0.15))}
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
              setZoom(1);
              setPan({ x: 40, y: 28 });
            }}
            className="p-1 rounded bg-[#141B29] hover:bg-[#1E293B] text-[#E2E8F0]"
            aria-label="Reset graph viewport"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Interactive SVG Canvas */}
      <div className="relative flex-1 overflow-hidden">
        <svg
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
            {edges.map((e) => {
              const x1 = e.s.x + e.s.w / 2;
              const y1 = e.s.y + e.s.h;
              const x2 = e.t.x + e.t.w / 2;
              const y2 = e.t.y;
              const midY = (y1 + y2) / 2;
              const d = `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`;
              return (
                <path
                  key={e.id}
                  d={d}
                  fill="none"
                  stroke="#334155"
                  strokeWidth={1.5}
                  markerEnd="url(#wl-arrow)"
                />
              );
            })}

            {/* Nodes */}
            {nodes.map(({ node, x, y, w, h }) => {
              const isSelected = node.tensorNames.includes(selectedTensorName);
              const isModified = node.tensorNames.some((n) => modifiedTensorNames.has(n));
              const fillRatio = Math.max(0.04, Math.min(1, node.paramCount / maxParams));
              const primaryTensor = node.tensorNames[0];

              return (
                <g
                  key={node.id}
                  data-node={node.id}
                  transform={`translate(${x}, ${y})`}
                  className={primaryTensor ? 'cursor-pointer' : 'cursor-default'}
                  onClick={() => {
                    if (primaryTensor) onSelectTensor(primaryTensor);
                  }}
                >
                  <rect
                    width={w}
                    height={h}
                    rx={6}
                    fill={isSelected ? '#122233' : '#0E131D'}
                    stroke={isSelected ? '#06B6D4' : isModified ? '#F59E0B' : '#1E293B'}
                    strokeWidth={isSelected ? 1.8 : 1.2}
                  />
                  {/* Parameter footprint bar */}
                  <rect x={10} y={h - 10} width={w - 20} height={3} rx={1.5} fill="#1E293B" />
                  <rect
                    x={10}
                    y={h - 10}
                    width={(w - 20) * fillRatio}
                    height={3}
                    rx={1.5}
                    fill={isModified ? '#F59E0B' : '#06B6D4'}
                  />

                  <text x={12} y={22} fill="#F8FAFC" fontSize={12} fontFamily="IBM Plex Sans, sans-serif" fontWeight={600}>
                    {node.label.length > 26 ? `${node.label.slice(0, 25)}…` : node.label}
                  </text>
                  <text x={12} y={40} fill="#94A3B8" fontSize={10} fontFamily="JetBrains Mono, monospace">
                    {node.opType} · {formatParams(node.paramCount)} · {node.tensorNames.length} tensor
                    {node.tensorNames.length === 1 ? '' : 's'}
                  </text>

                  {isModified && <circle cx={w - 14} cy={16} r={4} fill="#F59E0B" />}
                </g>
              );
            })}
          </g>
        </svg>

        {/* Bottom tensor selector strip when selected node owns multiple tensors */}
        {activeNode && activeNode.node.tensorNames.length > 1 && (
          <div className="absolute bottom-3 left-3 right-3 bg-[#0E131D] border border-[#1E293B] rounded px-3 py-2 flex items-center gap-2 overflow-x-auto text-[11px] font-mono">
            <span className="text-[#94A3B8] shrink-0">{activeNode.node.label}:</span>
            {activeNode.node.tensorNames.map((tName) => {
              const active = tName === selectedTensorName;
              const mod = modifiedTensorNames.has(tName);
              return (
                <button
                  key={tName}
                  type="button"
                  onClick={() => onSelectTensor(tName)}
                  className={`px-2 py-0.5 rounded shrink-0 border ${
                    active
                      ? 'bg-[#06B6D4]/20 border-[#06B6D4] text-[#F8FAFC]'
                      : 'bg-[#141B29] border-[#1E293B] text-[#94A3B8] hover:text-[#F8FAFC]'
                  }`}
                >
                  {tName}
                  {mod && <span className="ml-1 text-[#F59E0B]">*</span>}
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
