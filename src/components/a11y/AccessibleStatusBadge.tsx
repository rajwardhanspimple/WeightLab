import React from 'react';
import { getEncodingToken, VisualEncodingKey } from '../../core/visualization/visualEncoding';

export interface AccessibleStatusBadgeProps {
  tokenKey: VisualEncodingKey;
  label?: string;
  compact?: boolean;
  className?: string;
}

/**
 * Renders a non-color visual cue (shape, pattern, or line swatch) paired with plain text
 * per WCAG 2.2 SC 1.4.1 (G14, G111) and SC 1.3.1 (G117).
 */
export const EncodingSwatch: React.FC<{ tokenKey: VisualEncodingKey; size?: number }> = ({
  tokenKey,
  size = 12,
}) => {
  const token = getEncodingToken(tokenKey);
  const s = size;

  return (
    <svg
      width={s}
      height={s}
      viewBox="0 0 12 12"
      aria-hidden="true"
      focusable="false"
      className="shrink-0 inline-block"
    >
      {token.markerShape === 'line-solid' && (
        <line x1="1" y1="6" x2="11" y2="6" stroke={token.color} strokeWidth="2.2" strokeLinecap="round" />
      )}
      {token.markerShape === 'line-dashed' && (
        <line
          x1="1"
          y1="6"
          x2="11"
          y2="6"
          stroke={token.color}
          strokeWidth="2.2"
          strokeDasharray="3.5 2"
        />
      )}
      {token.markerShape === 'line-dotted' && (
        <line
          x1="1"
          y1="6"
          x2="11"
          y2="6"
          stroke={token.color}
          strokeWidth="2"
          strokeDasharray="1.5 2"
        />
      )}
      {token.markerShape === 'hatch' && (
        <>
          <rect x="1" y="1" width="10" height="10" rx="1.5" fill={token.color} fillOpacity="0.45" stroke={token.color} strokeWidth="1" />
          <path d="M 1.5 7.5 L 7.5 1.5 M 4.5 10.5 L 10.5 4.5" stroke="#F8FAFC" strokeWidth="1.2" />
        </>
      )}
      {token.markerShape === 'crosshatch' && (
        <>
          <rect x="1" y="1" width="10" height="10" rx="1.5" fill={token.color} fillOpacity="0.45" stroke={token.color} strokeWidth="1" />
          <path d="M 2 2 L 10 10 M 10 2 L 2 10" stroke="#F8FAFC" strokeWidth="1.2" />
        </>
      )}
      {token.markerShape === 'bracket' && (
        <>
          <rect
            x="1.25"
            y="1.25"
            width="9.5"
            height="9.5"
            rx="1"
            fill={token.color}
            fillOpacity="0.28"
            stroke={token.color}
            strokeWidth="1.3"
            strokeDasharray="2 1.5"
          />
          <path d="M 3 5 L 3 3 L 5 3 M 9 7 L 9 9 L 7 9" fill="none" stroke="#F8FAFC" strokeWidth="1.1" />
        </>
      )}
      {token.markerShape === 'stripe' && (
        <>
          <rect x="1" y="1" width="10" height="10" rx="1.5" fill={token.color} fillOpacity="0.35" stroke={token.color} strokeWidth="1" />
          <path d="M 1.5 4.5 L 4.5 1.5 M 1.5 9.5 L 9.5 1.5 M 5.5 10.5 L 10.5 5.5" stroke="#F8FAFC" strokeWidth="1.1" />
        </>
      )}
      {token.markerShape === 'solid-cap' && (
        <>
          <rect x="1.5" y="2.5" width="9" height="8" rx="1" fill={token.color} fillOpacity="0.85" />
          <line x1="1" y1="2" x2="11" y2="2" stroke="#F8FAFC" strokeWidth="1.6" />
        </>
      )}
      {token.markerShape === 'star' && (
        <polygon
          points="6,1 7.5,4.2 11,4.6 8.3,7 9.1,10.5 6,8.7 2.9,10.5 3.7,7 1,4.6 4.5,4.2"
          fill={token.color}
          stroke="#F8FAFC"
          strokeWidth="0.7"
        />
      )}
      {token.markerShape === 'circle' && (
        <circle cx="6" cy="6" r="4.2" fill={token.color} stroke="#F8FAFC" strokeWidth="0.9" />
      )}
      {token.markerShape === 'triangle' && (
        <polygon points="6,1.3 10.8,10.2 1.2,10.2" fill={token.color} stroke="#F8FAFC" strokeWidth="0.85" />
      )}
      {token.markerShape === 'cross' && (
        <path d="M 2.2 2.2 L 9.8 9.8 M 9.8 2.2 L 2.2 9.8" stroke={token.color} strokeWidth="2.2" strokeLinecap="round" />
      )}
      {token.markerShape === 'diamond' && (
        <polygon points="6,1.2 10.8,6 6,10.8 1.2,6" fill={token.color} stroke="#F8FAFC" strokeWidth="0.85" />
      )}
      {token.markerShape === 'square' && (
        <rect x="2" y="2" width="8" height="8" rx="1" fill={token.color} stroke="#F8FAFC" strokeWidth="0.9" />
      )}
      {token.markerShape === 'ring' && (
        <circle cx="6" cy="6" r="4.1" fill="none" stroke={token.color} strokeWidth="2" />
      )}
      {token.markerShape === 'none' && (
        <rect x="2" y="2" width="8" height="8" rx="1" fill={token.color} />
      )}
    </svg>
  );
};

export const AccessibleStatusBadge: React.FC<AccessibleStatusBadgeProps> = ({
  tokenKey,
  label,
  compact = false,
  className = '',
}) => {
  const token = getEncodingToken(tokenKey);
  const displayLabel = label ?? (compact ? token.shortCode : token.label);

  return (
    <span
      data-testid={`status-badge-${token.key}`}
      className={`inline-flex items-center gap-1 rounded border border-border-strong bg-surface font-mono text-text-primary whitespace-nowrap ${
        compact ? 'px-1.5 py-0.5 text-[9.5px]' : 'px-2 py-0.5 text-[10.5px]'
      } ${className}`}
    >
      <EncodingSwatch tokenKey={tokenKey} size={compact ? 10 : 12} />
      <span>{displayLabel}</span>
    </span>
  );
};
