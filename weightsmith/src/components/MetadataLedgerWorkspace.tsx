import React, { useMemo, useState } from 'react';
import { BookOpen, FileText, History, KeyRound, Plus, Redo2, RotateCcw, Search, Trash2, Undo2 } from 'lucide-react';
import { JournalEntry, MetadataEntry, UnifiedModel } from '../core/types';
import { ProjectDocsViewer } from './ProjectDocsViewer';

interface MetadataLedgerWorkspaceProps {
  model: UnifiedModel;
  metadataState: MetadataEntry[];
  journal: JournalEntry[];
  redoStack: JournalEntry[];
  modifiedTensorNames: Set<string>;
  onUpdateMetadata: (key: string, value: string | number | boolean | (string | number | boolean)[], valueType?: string) => void;
  onDeleteMetadata: (key: string) => void;
  onUndo: () => void;
  onRedo: () => void;
  onRevertTensor: (tensorName: string) => void;
}

export const MetadataLedgerWorkspace: React.FC<MetadataLedgerWorkspaceProps> = ({
  model,
  metadataState,
  journal,
  redoStack,
  modifiedTensorNames,
  onUpdateMetadata,
  onDeleteMetadata,
  onUndo,
  onRedo,
  onRevertTensor,
}) => {
  const [activeView, setActiveView] = useState<'ledger' | 'progress' | 'development'>('ledger');
  const [search, setSearch] = useState('');
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState('');
  const [newKey, setNewKey] = useState('');
  const [newType, setNewType] = useState<'STRING' | 'UINT32' | 'FLOAT32' | 'BOOL'>('STRING');
  const [newValue, setNewValue] = useState('');
  const [metaError, setMetaError] = useState<string | null>(null);

  const visibleMeta = useMemo(() => {
    const q = search.trim().toLowerCase();
    return metadataState.filter(
      (m) =>
        !m.isDeleted &&
        (!q || m.key.toLowerCase().includes(q) || String(m.value).toLowerCase().includes(q)),
    );
  }, [metadataState, search]);

  const validateAndCoerce = (key: string, valueType: string, raw: string): string | number | boolean | null => {
    setMetaError(null);
    if (key === 'general.alignment') {
      const n = Number(raw);
      if (!Number.isInteger(n) || n <= 0 || (n & (n - 1)) !== 0) {
        setMetaError('GGUF C-reader rule: general.alignment must be a positive power of two (e.g. 32, 64).');
        return null;
      }
      return n;
    }
    if (valueType.startsWith('UINT') || valueType.startsWith('INT')) {
      const n = Number(raw);
      if (!Number.isInteger(n)) {
        setMetaError(`Key "${key}" requires an integer value (${valueType}).`);
        return null;
      }
      return n;
    }
    if (valueType.startsWith('FLOAT')) {
      const n = Number(raw);
      if (!Number.isFinite(n)) {
        setMetaError(`Key "${key}" requires a finite float value (${valueType}).`);
        return null;
      }
      return n;
    }
    if (valueType === 'BOOL') {
      return raw.trim().toLowerCase() === 'true' || raw.trim() === '1';
    }
    return raw;
  };

  const handleSaveEdit = (entry: MetadataEntry) => {
    const coerced = validateAndCoerce(entry.key, entry.valueType, editDraft);
    if (coerced === null) return;
    onUpdateMetadata(entry.key, coerced, entry.valueType);
    setEditingKey(null);
  };

  const handleAddKey = (e: React.FormEvent) => {
    e.preventDefault();
    const k = newKey.trim();
    if (!k) return;
    const coerced = validateAndCoerce(k, newType, newValue);
    if (coerced === null) return;
    onUpdateMetadata(k, coerced, newType);
    setNewKey('');
    setNewValue('');
  };

  return (
    <div className="flex-1 h-full overflow-y-auto bg-[#07090E] p-5" data-testid="metadata-ledger-workspace">
      <div className="max-w-6xl mx-auto space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1E293B] pb-3">
          <div className="flex items-center gap-1 bg-[#0E131D] border border-[#1E293B] rounded p-1">
            <button
              type="button"
              onClick={() => setActiveView('ledger')}
              data-testid="tab-metadata-ledger"
              className={`px-3 py-1.5 rounded text-xs font-mono transition-colors flex items-center gap-1.5 ${
                activeView === 'ledger'
                  ? 'bg-[#141B29] text-[#22D3EE] border border-[#06B6D4]/40'
                  : 'text-[#94A3B8] hover:text-[#F8FAFC] border border-transparent'
              }`}
            >
              <KeyRound className="w-3.5 h-3.5" />
              Metadata & Ledger
            </button>
            <button
              type="button"
              onClick={() => setActiveView('progress')}
              data-testid="tab-doc-progress"
              className={`px-3 py-1.5 rounded text-xs font-mono transition-colors flex items-center gap-1.5 ${
                activeView === 'progress'
                  ? 'bg-[#141B29] text-[#22D3EE] border border-[#06B6D4]/40'
                  : 'text-[#94A3B8] hover:text-[#F8FAFC] border border-transparent'
              }`}
            >
              <FileText className="w-3.5 h-3.5" />
              Progress.md
            </button>
            <button
              type="button"
              onClick={() => setActiveView('development')}
              data-testid="tab-doc-development"
              className={`px-3 py-1.5 rounded text-xs font-mono transition-colors flex items-center gap-1.5 ${
                activeView === 'development'
                  ? 'bg-[#141B29] text-[#A78BFA] border border-[#8B5CF6]/40'
                  : 'text-[#94A3B8] hover:text-[#F8FAFC] border border-transparent'
              }`}
            >
              <BookOpen className="w-3.5 h-3.5" />
              Development.md
            </button>
          </div>
          <span className="text-[11px] font-mono text-[#64748B]">
            Plain-language architecture & progress specifications synced with workspace root
          </span>
        </div>

        {activeView === 'progress' ? (
          <ProjectDocsViewer docKind="progress" />
        ) : activeView === 'development' ? (
          <ProjectDocsViewer docKind="development" />
        ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Typed Metadata KV Editor */}
        <section className="lg:col-span-7 bg-[#0E131D] border border-[#1E293B] rounded-md flex flex-col overflow-hidden">
          <div className="px-4 py-3 border-b border-[#1E293B] flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-[#F8FAFC] font-display flex items-center gap-2">
                <KeyRound className="w-4 h-4 text-[#06B6D4]" />
                Model Metadata & Architecture Keys
              </h2>
              <p className="text-[11px] font-mono text-[#94A3B8] mt-0.5">
                {visibleMeta.length} keys · {model.formatVersion} · GGUF C-reader invariants enforced
              </p>
            </div>
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[#64748B] absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter keys..."
                className="bg-[#07090E] border border-[#1E293B] rounded pl-8 pr-2.5 py-1 text-xs font-mono text-[#F8FAFC] w-48 focus:outline-none focus:border-[#06B6D4]"
              />
            </div>
          </div>

          {metaError && (
            <div className="mx-4 mt-3 px-3 py-2 rounded bg-[#F43F5E]/15 border border-[#F43F5E]/50 text-xs font-mono text-[#FDA4AF]">
              {metaError}
            </div>
          )}

          {/* Add new metadata key form */}
          {!model.isReadOnly && (
            <form onSubmit={handleAddKey} className="p-3 border-b border-[#1E293B] bg-[#141B29]/60 flex flex-wrap gap-2">
              <input
                type="text"
                value={newKey}
                onChange={(e) => setNewKey(e.target.value)}
                placeholder="new.metadata.key"
                aria-label="New metadata key"
                className="flex-1 min-w-[140px] bg-[#07090E] border border-[#1E293B] rounded px-2 py-1 text-xs font-mono text-[#F8FAFC]"
              />
              <select
                value={newType}
                onChange={(e) => setNewType(e.target.value as 'STRING' | 'UINT32' | 'FLOAT32' | 'BOOL')}
                aria-label="New metadata value type"
                className="bg-[#07090E] border border-[#1E293B] rounded px-2 py-1 text-xs font-mono text-[#22D3EE]"
              >
                <option value="STRING">STRING</option>
                <option value="UINT32">UINT32</option>
                <option value="FLOAT32">FLOAT32</option>
                <option value="BOOL">BOOL</option>
              </select>
              <input
                type="text"
                value={newValue}
                onChange={(e) => setNewValue(e.target.value)}
                placeholder="value"
                aria-label="New metadata value"
                className="w-36 bg-[#07090E] border border-[#1E293B] rounded px-2 py-1 text-xs font-mono text-[#F8FAFC]"
              />
              <button
                type="submit"
                className="px-2.5 py-1 rounded bg-[#06B6D4] hover:bg-[#22D3EE] text-[#07090E] text-xs font-semibold flex items-center gap-1"
              >
                <Plus className="w-3.5 h-3.5" />
                Add
              </button>
            </form>
          )}

          <div className="max-h-[480px] overflow-y-auto divide-y divide-[#1E293B]">
            {visibleMeta.map((entry) => {
              const isEditing = editingKey === entry.key;
              const isArray = Array.isArray(entry.value);
              const displayVal = isArray
                ? `[${(entry.value as (string | number | boolean)[]).length} items: ${(entry.value as (string | number | boolean)[]).slice(0, 4).join(', ')}…]`
                : String(entry.value);

              return (
                <div
                  key={entry.key}
                  className={`px-4 py-2.5 flex items-center justify-between gap-3 text-xs font-mono ${
                    entry.isModified ? 'bg-[#F59E0B]/8' : 'hover:bg-[#141B29]/50'
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="text-[#F8FAFC] truncate font-medium">{entry.key}</span>
                      <span className="text-[10px] text-[#64748B]">{entry.valueType}</span>
                      {entry.isModified && <span className="text-[10px] text-[#F59E0B]">modified</span>}
                    </div>
                    {isEditing ? (
                      <div className="mt-1.5 flex items-center gap-1.5">
                        <input
                          type="text"
                          value={editDraft}
                          onChange={(e) => setEditDraft(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') handleSaveEdit(entry);
                            else if (e.key === 'Escape') setEditingKey(null);
                          }}
                          autoFocus
                          className="flex-1 bg-[#07090E] border border-[#06B6D4] rounded px-2 py-1 text-xs text-[#F8FAFC]"
                        />
                        <button
                          type="button"
                          onClick={() => handleSaveEdit(entry)}
                          className="px-2 py-1 rounded bg-[#06B6D4] text-[#07090E] text-[11px] font-semibold"
                        >
                          Save
                        </button>
                      </div>
                    ) : (
                      <div className="text-[11px] text-[#94A3B8] truncate mt-0.5">{displayVal}</div>
                    )}
                  </div>

                  {!model.isReadOnly && !isEditing && (
                    <div className="flex items-center gap-1.5 shrink-0">
                      {!isArray && (
                        <button
                          type="button"
                          onClick={() => {
                            setEditingKey(entry.key);
                            setEditDraft(String(entry.value));
                            setMetaError(null);
                          }}
                          className="px-2 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-[10px] text-[#CBD5E1]"
                        >
                          Edit
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => onDeleteMetadata(entry.key)}
                        className="p-1 rounded bg-[#141B29] hover:bg-[#F43F5E]/20 border border-[#1E293B] text-[#94A3B8] hover:text-[#FDA4AF]"
                        aria-label={`Delete metadata key ${entry.key}`}
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* Right: Copy-on-Write Overlay Journal Ledger */}
        <section className="lg:col-span-5 bg-[#0E131D] border border-[#1E293B] rounded-md flex flex-col overflow-hidden">
          <div className="px-4 py-3 border-b border-[#1E293B] flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-[#F8FAFC] font-display flex items-center gap-2">
                <History className="w-4 h-4 text-[#F59E0B]" />
                Overlay Journal Ledger
              </h2>
              <p className="text-[11px] font-mono text-[#94A3B8] mt-0.5">
                {journal.length} edit{journal.length === 1 ? '' : 's'} · {modifiedTensorNames.size} dirty tensor
                {modifiedTensorNames.size === 1 ? '' : 's'}
              </p>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={journal.length === 0}
                onClick={onUndo}
                className="px-2.5 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-xs font-mono text-[#E2E8F0] disabled:opacity-35 flex items-center gap-1"
              >
                <Undo2 className="w-3.5 h-3.5" />
                Undo
              </button>
              <button
                type="button"
                disabled={redoStack.length === 0}
                onClick={onRedo}
                className="px-2.5 py-1 rounded bg-[#141B29] hover:bg-[#1E293B] border border-[#1E293B] text-xs font-mono text-[#E2E8F0] disabled:opacity-35 flex items-center gap-1"
              >
                <Redo2 className="w-3.5 h-3.5" />
                Redo
              </button>
            </div>
          </div>

          <div className="flex-1 max-h-[540px] overflow-y-auto divide-y divide-[#1E293B]">
            {journal.length === 0 ? (
              <div className="p-6 text-center text-xs font-mono text-[#64748B]">
                No edits recorded yet. Original checkpoint buffer remains 100% untouched.
              </div>
            ) : (
              journal.map((item) => (
                <div key={item.id} className="p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="text-[#22D3EE] truncate max-w-[200px]">
                      #{item.seq} · {item.tensorName}
                    </span>
                    <span className="text-[10px] text-[#94A3B8] uppercase">{item.editMode}</span>
                  </div>
                  <div className="text-xs text-[#E2E8F0] leading-snug">{item.summary}</div>
                  <div className="flex items-center justify-between text-[10px] font-mono text-[#64748B] tabular-nums">
                    <span>
                      {item.affectedCount.toLocaleString()} affected · max |Δ|{' '}
                      {Number.isFinite(item.maxAbsDelta) ? item.maxAbsDelta.toExponential(2) : 'Non-finite'}
                    </span>
                    {item.tensorName !== '(metadata)' && modifiedTensorNames.has(item.tensorName) && (
                      <button
                        type="button"
                        onClick={() => onRevertTensor(item.tensorName)}
                        className="text-[#F59E0B] hover:underline flex items-center gap-1"
                      >
                        <RotateCcw className="w-3 h-3" />
                        Revert
                      </button>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
        </section>
      </div>
        )}
      </div>
    </div>
  );
};
