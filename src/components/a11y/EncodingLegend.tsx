import React from 'react';
import {
  getEncodingToken,
  getNamespacedPatternId,
  VisualEncodingKey,
} from '../../core/visualization/visualEncoding';
import { AccessibleStatusBadge, EncodingSwatch } from './AccessibleStatusBadge';
export { AccessibleStatusBadge };

export interface EncodingLegendItem {
  tokenKey: VisualEncodingKey;
  label?: string;
}

export interface EncodingLegendProps {
  items: readonly (VisualEncodingKey | EncodingLegendItem)[];
  ariaLabel?: string;
  compact?: boolean;
  className?: string;
}

/**
 * Shared accessible legend rendering both a non-color visual cue (aria-hidden)
 * and plain text label per WCAG 2.2 SC 1.4.1 (G14, G111).
 */
export const EncodingLegend: React.FC<EncodingLegendProps> = ({
  items,
  ariaLabel = 'Visual encoding legend',
  compact = false,
  className = '',
}) => {
  if (items.length === 0) return null;

  return (
    <div
      role="list"
      aria-label={ariaLabel}
      data-testid="encoding-legend"
      className={`flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[#CBD5E1] ${
        compact ? 'text-[9.5px]' : 'text-[10px]'
      } ${className}`}
    >
      {items.map((item) => {
        const tokenKey = typeof item === 'string' ? item : item.tokenKey;
        const token = getEncodingToken(tokenKey);
        const text = typeof item === 'string' ? token.label : (item.label ?? token.label);
        return (
          <span
            key={tokenKey}
            role="listitem"
            className="inline-flex items-center gap-1.5 whitespace-nowrap"
          >
            <EncodingSwatch tokenKey={tokenKey} size={compact ? 10 : 12} />
            <span>{text}</span>
          </span>
        );
      })}
    </div>
  );
};

export interface EncodingSvgPatternDefsProps {
  namespace: string;
  tokenKeys: readonly VisualEncodingKey[];
}

/**
 * Renders namespaced SVG <pattern> definitions inside an SVG <defs> block
 * so mounted tabs never collide on duplicate pattern IDs.
 */
export const EncodingSvgPatternDefs: React.FC<EncodingSvgPatternDefsProps> = ({
  namespace,
  tokenKeys,
}) => {
  return (
    <>
      {tokenKeys.map((key) => {
        const { color, patternKind: pk } = getEncodingToken(key);
        const id = getNamespacedPatternId(namespace, key);
        const diag = pk === 'diagonal-hatch' || pk === 'diagonal-stripe';
        const op = diag ? '0.32' : pk === 'crosshatch' ? '0.38' : pk === 'dot-grid' ? '0.45' : pk === 'horizontal-stripe' ? '0.42' : '0.65';
        return (
          <pattern key={id} id={id} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform={diag ? 'rotate(45)' : undefined}>
            <rect width="6" height="6" fill={color} fillOpacity={op} />
            {diag && <line x1="0" y1="0" x2="0" y2="6" stroke="#F8FAFC" strokeOpacity="0.78" strokeWidth="1.6" />}
            {pk === 'crosshatch' && <path d="M 0 6 L 6 0 M 0 0 L 6 6" stroke="#F8FAFC" strokeOpacity="0.82" strokeWidth="1" />}
            {pk === 'dot-grid' && <circle cx="3" cy="3" r="1.15" fill="#F8FAFC" fillOpacity="0.82" />}
            {pk === 'horizontal-stripe' && <line x1="0" y1="3" x2="6" y2="3" stroke="#F8FAFC" strokeOpacity="0.82" strokeWidth="1.3" />}
          </pattern>
        );
      })}
    </>
  );
};
