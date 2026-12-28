import React, { useEffect, useMemo, useState } from 'react';
import { BookOpen, FileText } from 'lucide-react';

const documentUrls = {
  progress: new URL('../../docs/history/weightsmith-browser/Progress.md', import.meta.url).href,
  development: new URL('../../docs/history/weightsmith-browser/Development.md', import.meta.url).href,
};

interface ProjectDocsViewerProps {
  docKind: 'progress' | 'development';
}

type DocBlock =
  | { type: 'h1'; text: string }
  | { type: 'h2'; text: string }
  | { type: 'h3'; text: string }
  | { type: 'hr' }
  | { type: 'p'; text: string }
  | { type: 'ul'; items: string[] }
  | { type: 'ol'; items: string[] }
  | { type: 'table'; headers: string[]; rows: string[][] };

function parseMarkdownToBlocks(raw: string): DocBlock[] {
  const lines = raw.replace(/\r\n/g, '\n').split('\n');
  const blocks: DocBlock[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i].trim();
    if (!line) {
      i++;
      continue;
    }

    if (line === '---' || line === '***') {
      blocks.push({ type: 'hr' });
      i++;
      continue;
    }

    if (line.startsWith('### ')) {
      blocks.push({ type: 'h3', text: line.slice(4).trim() });
      i++;
      continue;
    }
    if (line.startsWith('## ')) {
      blocks.push({ type: 'h2', text: line.slice(3).trim() });
      i++;
      continue;
    }
    if (line.startsWith('# ')) {
      blocks.push({ type: 'h1', text: line.slice(2).trim() });
      i++;
      continue;
    }

    // Markdown table
    if (line.startsWith('|') && i + 1 < lines.length && lines[i + 1].trim().startsWith('|')) {
      const parseRow = (rowLine: string) =>
        rowLine
          .trim()
          .replace(/^\|/, '')
          .replace(/\|$/, '')
          .split('|')
          .map((cell) => cell.trim());

      const headers = parseRow(line);
      i += 2; // skip header + separator line
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        rows.push(parseRow(lines[i]));
        i++;
      }
      blocks.push({ type: 'table', headers, rows });
      continue;
    }

    // Unordered list (supports indented sub-bullets merged smoothly)
    if (/^[-*]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length) {
        const cur = lines[i].trim();
        if (/^[-*]\s+/.test(cur)) {
          items.push(cur.replace(/^[-*]\s+/, '').trim());
          i++;
        } else {
          break;
        }
      }
      blocks.push({ type: 'ul', items });
      continue;
    }

    // Ordered list (also fold indented child bullets and continue across single blank lines)
    if (/^\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length) {
        const rawCur = lines[i];
        const cur = rawCur.trim();
        if (/^\d+\.\s+/.test(cur)) {
          items.push(cur.replace(/^\d+\.\s+/, '').trim());
          i++;
        } else if (/^\s+[-*]\s+/.test(rawCur) && items.length > 0) {
          items[items.length - 1] += `\n• ${cur.replace(/^[-*]\s+/, '').trim()}`;
          i++;
        } else if (cur === '') {
          // Look ahead to see if the ordered list continues after blank line(s)
          let look = i + 1;
          while (look < lines.length && lines[look].trim() === '') look++;
          if (look < lines.length && (/^\d+\.\s+/.test(lines[look].trim()) || /^\s+[-*]\s+/.test(lines[look]))) {
            i = look;
          } else {
            break;
          }
        } else {
          break;
        }
      }
      blocks.push({ type: 'ol', items });
      continue;
    }

    // Paragraph
    const paraLines: string[] = [line];
    i++;
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !lines[i].trim().startsWith('#') &&
      !lines[i].trim().startsWith('|') &&
      !/^[-*]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim()) &&
      lines[i].trim() !== '---'
    ) {
      paraLines.push(lines[i].trim());
      i++;
    }
    blocks.push({ type: 'p', text: paraLines.join(' ') });
  }

  return blocks;
}

function renderInlineBold(text: string): React.ReactNode {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={idx} className="font-semibold text-[#F8FAFC]">
          {part.slice(2, -2)}
        </strong>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

export const ProjectDocsViewer: React.FC<ProjectDocsViewerProps> = ({ docKind }) => {
  const [raw, setRaw] = useState<string>();
  const [failed, setFailed] = useState(false);
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setFailed(false);
    setRaw(undefined);
    fetch(documentUrls[docKind], { signal: controller.signal })
      .then(response => {
        if (!response.ok || response.headers.get('content-type')?.includes('text/html')) {
          throw new Error('Local document unavailable');
        }
        return response.text();
      })
      .then(text => { if (!controller.signal.aborted) setRaw(text); })
      .catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [docKind, attempt]);

  if (failed) return (
    <div role="alert" className="p-4 text-sm">
      Could not open the local document.{' '}
      <button type="button" className="underline" onClick={() => retry(n => n + 1)}>Retry</button>
    </div>
  );
  if (raw === undefined) return <div role="status" className="p-4 text-sm">Loading document…</div>;
  return <DocumentContent raw={raw} docKind={docKind} />;
};

function DocumentContent({ docKind, raw }: ProjectDocsViewerProps & { raw: string }) {
  const filename = docKind === 'progress' ? 'Progress.md' : 'Development.md';
  const subtitle =
    docKind === 'progress'
      ? 'Complete user requirements, milestone ledger, built-in checkpoints, and roadmap — 100% plain words'
      : 'Complete software structure, binary codecs, 3D scenes, and MoE research engines — 100% plain words';

  const blocks = useMemo(() => parseMarkdownToBlocks(raw), [raw]);
  const wordCount = useMemo(() => raw.trim().split(/\s+/).filter(Boolean).length, [raw]);

  return (
    <article
      className="bg-[#0E131D] border border-border-subtle rounded-md overflow-hidden"
      data-testid={`project-doc-${docKind}`}
    >
      <header className="px-5 py-3.5 border-b border-border-subtle bg-[#141B29]/60 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-[#F8FAFC] font-display flex items-center gap-2">
            {docKind === 'progress' ? (
              <FileText className="w-4 h-4 text-[#06B6D4]" />
            ) : (
              <BookOpen className="w-4 h-4 text-[#A78BFA]" />
            )}
            {filename}
          </h2>
          <p className="text-[11px] text-[#94A3B8] mt-0.5">{subtitle}</p>
        </div>
        <div className="flex items-center gap-3 text-[11px] font-mono text-[#94A3B8] tabular-nums">
          <span>{wordCount.toLocaleString()} words</span>
          <span className="text-[#10B981]">Plain-Language Spec · Zero Code</span>
        </div>
      </header>

      <div className="px-6 py-5 space-y-4 text-[13px] leading-relaxed text-[#CBD5E1] max-w-4xl">
        {blocks.map((block, idx) => {
          if (block.type === 'h1') {
            return (
              <h1
                key={idx}
                className="text-xl font-bold text-[#F8FAFC] font-display tracking-tight pb-2 border-b border-border-subtle"
              >
                {block.text}
              </h1>
            );
          }
          if (block.type === 'h2') {
            return (
              <h2
                key={idx}
                className="text-[15px] font-semibold text-[#22D3EE] font-display pt-3 pb-1 border-b border-border-subtle/70"
              >
                {block.text}
              </h2>
            );
          }
          if (block.type === 'h3') {
            return (
              <h3 key={idx} className="text-[13.5px] font-semibold text-[#F8FAFC] pt-2">
                {block.text}
              </h3>
            );
          }
          if (block.type === 'hr') {
            return <hr key={idx} className="border-border-subtle my-2" />;
          }
          if (block.type === 'p') {
            return <p key={idx}>{renderInlineBold(block.text)}</p>;
          }
          if (block.type === 'ul') {
            return (
              <ul key={idx} className="space-y-1.5 pl-4 list-disc marker:text-[#06B6D4]">
                {block.items.map((item, li) => (
                  <li key={li}>{renderInlineBold(item)}</li>
                ))}
              </ul>
            );
          }
          if (block.type === 'ol') {
            return (
              <ol key={idx} className="space-y-2.5 pl-5 list-decimal marker:text-[#22D3EE] marker:font-mono">
                {block.items.map((item, li) => {
                  const subLines = item.split('\n');
                  return (
                    <li key={li} className="space-y-1">
                      <div>{renderInlineBold(subLines[0])}</div>
                      {subLines.slice(1).map((sub, si) => (
                        <div key={si} className="pl-3 text-[#94A3B8] text-[12.5px]">
                          {renderInlineBold(sub)}
                        </div>
                      ))}
                    </li>
                  );
                })}
              </ol>
            );
          }
          if (block.type === 'table') {
            return (
              <div key={idx} className="overflow-x-auto border border-border-subtle rounded">
                <table className="w-full text-left text-xs border-collapse">
                  <thead className="bg-[#141B29] text-[#94A3B8] font-mono uppercase text-[10px]">
                    <tr>
                      {block.headers.map((h, hi) => (
                        <th key={hi} className="px-3 py-2 border-b border-border-subtle font-medium">
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1E293B]">
                    {block.rows.map((row, ri) => (
                      <tr key={ri} className="hover:bg-[#141B29]/40">
                        {row.map((cell, ci) => (
                          <td
                            key={ci}
                            className={`px-3 py-2 align-top ${
                              ci === 0
                                ?'font-mono text-[#22D3EE] whitespace-nowrap'
                                : cell === 'Complete'
                                ? 'font-mono text-[#10B981] whitespace-nowrap'
                                : 'text-[#CBD5E1]'
                            }`}
                          >
                            {renderInlineBold(cell)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          }
          return null;
        })}
      </div>
    </article>
  );
}
