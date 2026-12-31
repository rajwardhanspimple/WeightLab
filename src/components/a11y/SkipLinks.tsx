import React from 'react';

export interface SkipLinkTarget {
  id: string;
  label: string;
}

interface SkipLinksProps {
  targets: SkipLinkTarget[];
}

export const SkipLinks: React.FC<SkipLinksProps> = ({ targets }) => {
  if (targets.length === 0) return null;

  return (
    <div className="fixed top-2 left-2 z-50 pointer-events-none">
      <nav
        aria-label="Skip links"
        data-testid="skip-links"
        className="sr-only focus-within:not-sr-only pointer-events-auto"
      >
        <div className="flex flex-wrap items-center gap-2 rounded-md border border-accent-cyan-bright bg-obsidian/95 p-2 shadow-2xl">
          {targets.map((target) => (
            <a
              key={target.id}
              href={`#${target.id}`}
              onClick={(e) => {
                const el = document.getElementById(target.id);
                if (el) {
                  e.preventDefault();
                  el.focus();
                }
              }}
              className="rounded border border-accent-cyan/70 bg-surface px-3 py-1.5 text-xs font-semibold text-text-bright transition-colors hover:bg-surface-elevated focus:bg-accent-cyan focus:text-text-inverse focus:outline-none focus:ring-2 focus:ring-text-bright whitespace-nowrap"
            >
              {target.label}
            </a>
          ))}
        </div>
      </nav>
    </div>
  );
};
