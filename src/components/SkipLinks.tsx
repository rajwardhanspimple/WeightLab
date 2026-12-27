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
        <div className="flex flex-wrap items-center gap-2 rounded-md border border-[#22D3EE] bg-[#07090E]/95 p-2 shadow-2xl">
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
              className="rounded border border-[#06B6D4]/70 bg-[#0E131D] px-3 py-1.5 text-xs font-semibold text-[#F8FAFC] transition-colors hover:bg-[#141B29] focus:bg-[#06B6D4] focus:text-[#07090E] focus:outline-none focus:ring-2 focus:ring-[#F8FAFC] whitespace-nowrap"
            >
              {target.label}
            </a>
          ))}
        </div>
      </nav>
    </div>
  );
};
