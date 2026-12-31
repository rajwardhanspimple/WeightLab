import React, { useMemo, useState } from 'react';
import { BookOpen, Download, FileText, History, KeyRound, Plus, Redo2, RotateCcw, Search, Trash2, Undo2 } from 'lucide-react';
import { JournalEntry, MetadataEntry, UnifiedModel } from '../../core/types';
import { ProjectDocsViewer } from '../shell/ProjectDocsViewer';
import { ExpertEvidenceWorkspace } from '../experts/ExpertEvidenceWorkspace';
import { InlineAlert } from '../ui/InlineAlert';
import { useAnnounce } from '../a11y/LiveAnnouncer';
import { ActionButton, IconButton } from '../ui';
import { FormField } from '../ui/FormField';
import { TabList, TabPanel, useTabGroup } from '../ui/TabList';
import { ToggleChip, ToggleGroup } from '../ui/ToggleChip';
import { WorkspaceHeader } from '../shell/WorkspaceHeader';

const META_ERROR_ID = 'metadata-ledger-validation-error';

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
  const announce = useAnnounce();
  const [activeView, setActiveView] = useState<'ledger' | 'progress' | 'development' | 'research'>('ledger');
  const viewTabs = useTabGroup();
  const [search, setSearch] = useState('');
  const [metaCategory, setMetaCategory] = useState<'all' | 'arch' | 'attn_moe' | 'quant' | 'modified'>('all');
  const [journalSearch, setJournalSearch] = useState('');
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState('');
  const [newKey, setNewKey] = useState('');
  const [newType, setNewType] = useState<'STRING' | 'UINT32' | 'FLOAT32' | 'BOOL'>('STRING');
  const [newValue, setNewValue] = useState('');
  const [metaError, setMetaError] = useState<string | null>(null);
  const [invalidField, setInvalidField] = useState<'newKey' | 'newValue' | 'editDraft' | null>(null);

  const visibleMeta = useMemo(() => {
    const q = search.trim().toLowerCase();
    return metadataState.filter((m) => {
      if (m.isDeleted) return false;
      const kl = m.key.toLowerCase();
      if (metaCategory === 'modified' && !m.isModified && !m.isAdded) return false;
      if (metaCategory === 'arch' && !/general\.|architecture|block_count|embedding|context_length|vocab/i.test(kl)) {
        return false;
      }
      if (metaCategory === 'attn_moe' && !/attention|expert|rope|feed_forward|head_count/i.test(kl)) {
        return false;
      }
      if (metaCategory === 'quant' && !/quant|file_type|alignment|dtype|fp4|nvfp4/i.test(kl)) {
        return false;
      }
      if (q && !kl.includes(q) && !String(m.value).toLowerCase().includes(q)) return false;
      return true;
    });
  }, [metadataState, search, metaCategory]);

  const visibleJournal = useMemo(() => {
    const q = journalSearch.trim().toLowerCase();
    if (!q) return journal;
    return journal.filter(
      (item) =>
        item.tensorName.toLowerCase().includes(q) ||
        item.summary.toLowerCase().includes(q) ||
        item.editMode.toLowerCase().includes(q),
    );
  }, [journal, journalSearch]);

  const handleExportLedgerJson = () => {
    const payload = {
      schema: 'weightlab.ledger.v1',
      exportedAt: new Date().toISOString(),
      model: {
        fileName: model.fileName,
        format: model.format,
        formatVersion: model.formatVersion,
        arch: model.arch,
        totalParams: model.totalParams,
      },
      modifiedTensors: Array.from(modifiedTensorNames),
      modifiedMetadata: metadataState
        .filter((m) => m.isModified || m.isAdded || m.isDeleted)
        .map((m) => ({ key: m.key, valueType: m.valueType, value: m.value, deleted: Boolean(m.isDeleted) })),
      journal: journal.map((j) => ({
        seq: j.seq,
        timestamp: new Date(j.timestamp).toISOString(),
        tensorName: j.tensorName,
        editMode: j.editMode,
        summary: j.summary,
        affectedCount: j.affectedCount,
        maxAbsDelta: j.maxAbsDelta,
        hasNonFinite: j.hasNonFinite,
        ...(j.quantCertificateSummary ? { quantCertificateSummary: j.quantCertificateSummary } : {}),
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${model.fileName.replace(/\.[^.]+$/, '')}.ledger.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 4000);
  };

  const reportValidationError = (field: 'newKey' | 'newValue' | 'editDraft', message: string) => {
    setMetaError(message);
    setInvalidField(field);
    announce(message, 'assertive');
  };

  const validateAndCoerce = (
    key: string,
    valueType: string,
    raw: string,
    field: 'newValue' | 'editDraft',
  ): string | number | boolean | null => {
    setMetaError(null);
    setInvalidField(null);
    if (key === 'general.alignment') {
      const trimmed = raw.trim();
      const n = Number(trimmed);
      if (!trimmed || !Number.isInteger(n) || n <= 0 || (n & (n - 1)) !== 0) {
        reportValidationError(
          field,
          'GGUF C-reader rule: general.alignment must be a positive power of two (e.g. 32, 64).',
        );
        return null;
      }
      return n;
    }
    if (valueType.startsWith('UINT') || valueType.startsWith('INT')) {
      const trimmed = raw.trim();
      if((model.format==='gguf'||(model.format==='onnx'&&key==='onnx.model_version')) && /^(?:U?INT)(?:8|16|32|64)$/.test(valueType)){
        if(!/^-?\d+$/.test(trimmed)){reportValidationError(field, 'Enter an exact decimal integer.');return null;}
        const bits=Number(valueType.match(/\d+$/)![0]);const signed=valueType.startsWith('INT');
        const num=BigInt(trimmed),limit=1n<<BigInt(signed?bits-1:bits);
        if(num<(signed?-limit:0n)||num>=limit){reportValidationError(field, valueType+' value is outside its stored range.');return null;}
        return num>=BigInt(Number.MIN_SAFE_INTEGER)&&num<=BigInt(Number.MAX_SAFE_INTEGER)?Number(num):num.toString();
      }
      const n = Number(trimmed);
      if (!trimmed || !Number.isSafeInteger(n)) {
        reportValidationError(field, `Key "${key}" requires an integer value (${valueType}).`);
        return null;
      }
      if (valueType.startsWith('UINT') && n < 0) {
        reportValidationError(field, `Key "${key}" requires a non-negative integer (${valueType}).`);
        return null;
      }
      return n;
    }
    if (valueType.startsWith('FLOAT')) {
      const trimmed = raw.trim();
      const n = Number(trimmed);
      if (!trimmed || !Number.isFinite(n) || (model.format==='gguf'&&valueType==='FLOAT32'&&!Number.isFinite(Math.fround(n)))) {
        reportValidationError(field, `Key "${key}" requires a finite float value (${valueType}).`);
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
    const coerced = validateAndCoerce(entry.key, entry.valueType, editDraft, 'editDraft');
    if (coerced === null) return;
    onUpdateMetadata(entry.key, coerced, entry.valueType);
    setEditingKey(null);
    setInvalidField(null);
  };

  const handleAddKey = (e: React.FormEvent) => {
    e.preventDefault();
    const k = newKey.trim();
    if (!k) {
      reportValidationError('newKey', 'Metadata key name is required.');
      return;
    }
    const coerced = validateAndCoerce(k, newType, newValue, 'newValue');
    if (coerced === null) return;
    onUpdateMetadata(k, coerced, newType);
    setNewKey('');
    setNewValue('');
    setInvalidField(null);
  };

  return (
    <div className="flex-1 h-full overflow-y-auto bg-obsidian p-5" data-testid="metadata-ledger-workspace">
      <div className="max-w-6xl mx-auto space-y-4">
        <WorkspaceHeader
          title="Metadata & Ledger"
          icon={<KeyRound className="w-4 h-4 text-accent-cyan" aria-hidden="true" />}
          subtitle="Local ledger, project documentation and read-only research evidence"
          className="pb-3"
          actions={
            <TabList
              idPrefix={viewTabs.idPrefix}
              ariaLabel="Metadata and documentation views"
              activeId={activeView}
              onChange={setActiveView}
              className="flex flex-wrap items-center gap-1 bg-surface border border-border-subtle rounded p-1"
              tabClassName="px-3 py-1.5 rounded text-xs font-mono transition-colors flex items-center gap-1.5"
              items={[
                {
                  id: 'ledger',
                  testId: 'tab-metadata-ledger',
                  activeClassName: 'bg-surface-elevated text-accent-cyan-bright border border-accent-cyan/40',
                  inactiveClassName: 'text-text-muted hover:text-text-bright border border-transparent',
                  label: (
                    <>
                      <KeyRound className="w-3.5 h-3.5" aria-hidden="true" />
                      Metadata & Ledger
                    </>
                  ),
                },
                {
                  id: 'progress',
                  testId: 'tab-doc-progress',
                  activeClassName: 'bg-surface-elevated text-accent-cyan-bright border border-accent-cyan/40',
                  inactiveClassName: 'text-text-muted hover:text-text-bright border border-transparent',
                  label: (
                    <>
                      <FileText className="w-3.5 h-3.5" aria-hidden="true" />
                      QWEN.md
                    </>
                  ),
                },
                {
                  id: 'development',
                  testId: 'tab-doc-development',
                  activeClassName: 'bg-surface-elevated text-accent-violet-soft border border-accent-violet/40',
                  inactiveClassName: 'text-text-muted hover:text-text-bright border border-transparent',
                  label: (
                    <>
                      <BookOpen className="w-3.5 h-3.5" aria-hidden="true" />
                      BROWSER-WORKBENCH.md
                    </>
                  ),
                },
                {
                  id: 'research',
                  testId: 'tab-expert-evidence',
                  activeClassName: 'bg-surface-elevated text-accent-cyan-bright border border-accent-cyan/40',
                  inactiveClassName: 'text-text-muted hover:text-text-bright border border-transparent',
                  label: (
                    <>
                      <BookOpen className="w-3.5 h-3.5" aria-hidden="true" />
                      Expert evidence
                    </>
                  ),
                },
              ]}
            />
          }
        />

        <TabPanel idPrefix={viewTabs.idPrefix} tabId={activeView}>
        {activeView === 'progress' ? (
          <ProjectDocsViewer docKind="progress" />
        ) : activeView === 'development' ? (
          <ProjectDocsViewer docKind="development" />
        ) : activeView === 'research' ? (
          <ExpertEvidenceWorkspace />
        ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Typed Metadata KV Editor */}
        <section className="lg:col-span-7 bg-surface border border-border-subtle rounded-md flex flex-col overflow-hidden">
          <div className="px-4 py-3 border-b border-border-subtle flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-text-bright font-display flex items-center gap-2">
                <KeyRound className="w-4 h-4 text-accent-cyan" />
                Model Metadata & Architecture Keys
              </h2>
              <p className="text-[11px] font-mono text-text-muted mt-0.5">
                {visibleMeta.length} keys · {model.formatVersion} · GGUF C-reader invariants enforced
              </p>
            </div>
            <FormField label="Filter metadata keys" srOnlyLabel className="relative">
              {(id) => (
                <>
                  <Search
                    className="w-3.5 h-3.5 text-text-muted absolute left-2.5 top-1/2 -translate-y-1/2"
                    aria-hidden="true"
                  />
                  <input
                    id={id}
                    type="text"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="Filter keys..."
                    className="bg-obsidian border border-control-border hover:border-control-border-hover rounded pl-8 pr-2.5 py-1 text-xs font-mono text-text-bright w-48 focus:border-accent-cyan"
                  />
                </>
              )}
            </FormField>
          </div>

          {/* Metadata Category Filter Bar */}
          <ToggleGroup
            ariaLabel="Filter metadata by category"
            className="px-4 py-2 border-b border-border-subtle bg-surface-deep flex flex-wrap items-center gap-1.5 text-[10px] font-mono"
          >
            {(
              [
                { id: 'all', label: 'All' },
                { id: 'arch', label: 'Arch' },
                { id: 'attn_moe', label: 'Attn / MoE' },
                { id: 'quant', label: 'Quant' },
                { id: 'modified', label: 'Modified' },
              ] as const
            ).map((cat) => (
              <ToggleChip
                key={cat.id}
                pressed={metaCategory === cat.id}
                data-testid={`meta-cat-${cat.id}`}
                onClick={() => setMetaCategory(cat.id)}
                className={`px-2 py-1 rounded border text-[10px] font-mono transition-colors cursor-pointer whitespace-nowrap ${
                  metaCategory === cat.id
                    ? 'bg-accent-cyan/15 border-accent-cyan/55 text-accent-cyan-bright'
                    : 'bg-surface-elevated border-control-border hover:border-control-border-hover text-text-muted hover:text-text-bright hover:bg-surface-hover'
                }`}
              >
                {cat.label}
              </ToggleChip>
            ))}
          </ToggleGroup>

          {metaError && (
            <InlineAlert
              id={META_ERROR_ID}
              severity="error"
              announceMode="none"
              className="mx-4 mt-3 px-3 py-2 text-xs font-mono"
              data-testid="metadata-validation-error"
            >
              {metaError}
            </InlineAlert>
          )}

          {/* Add new metadata key form */}
          {!model.isReadOnly && (
            <form onSubmit={handleAddKey} className="p-3 border-b border-border-subtle bg-surface-elevated/60 flex flex-wrap gap-2">
              <input
                type="text"
                value={newKey}
                onChange={(e) => {
                  setNewKey(e.target.value);
                  if (invalidField === 'newKey') {
                    setInvalidField(null);
                    setMetaError(null);
                  }
                }}
                placeholder="new.metadata.key"
                aria-label="New metadata key"
                aria-invalid={invalidField === 'newKey' ? 'true' : undefined}
                aria-describedby={invalidField === 'newKey' && metaError ? META_ERROR_ID : undefined}
                className="flex-1 min-w-[140px] bg-obsidian border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright"
              />
              <select
                value={newType}
                onChange={(e) => setNewType(e.target.value as 'STRING' | 'UINT32' | 'FLOAT32' | 'BOOL')}
                aria-label="New metadata value type"
                className="bg-obsidian border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-accent-cyan-bright"
              >
                <option value="STRING">STRING</option>
                <option value="UINT32">UINT32</option>
                <option value="FLOAT32">FLOAT32</option>
                <option value="BOOL">BOOL</option>
              </select>
              <input
                type="text"
                value={newValue}
                onChange={(e) => {
                  setNewValue(e.target.value);
                  if (invalidField === 'newValue') {
                    setInvalidField(null);
                    setMetaError(null);
                  }
                }}
                placeholder="value"
                aria-label="New metadata value"
                aria-invalid={invalidField === 'newValue' ? 'true' : undefined}
                aria-describedby={invalidField === 'newValue' && metaError ? META_ERROR_ID : undefined}
                className="w-36 bg-obsidian border border-control-border hover:border-control-border-hover rounded px-2 py-1 text-xs font-mono text-text-bright"
              />
              <button
                type="submit"
                className="px-2.5 py-1 rounded bg-accent-cyan hover:bg-accent-cyan-bright text-text-inverse text-xs font-semibold flex items-center gap-1"
              >
                <Plus className="w-3.5 h-3.5" />
                Add
              </button>
            </form>
          )}

          <div className="max-h-[480px] overflow-y-auto divide-y divide-border-subtle">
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
                    entry.isModified ?'bg-accent-amber/8' : 'hover:bg-surface-elevated/50'
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="text-text-bright truncate font-medium">{entry.key}</span>
                      <span className="text-[10px] text-text-muted">{entry.valueType}</span>
                      {entry.isModified && <span className="text-[10px] text-accent-amber">modified</span>}
                    </div>
                    {isEditing ? (
                      <div className="mt-1.5 flex items-center gap-1.5">
                        <FormField
                          label={`Edit value for ${entry.key}`}
                          srOnlyLabel
                          className="flex-1 min-w-0 flex"
                        >
                          {(id) => (
                            <input
                              id={id}
                              type="text"
                              value={editDraft}
                              aria-invalid={invalidField === 'editDraft' ? 'true' : undefined}
                              aria-describedby={invalidField === 'editDraft' && metaError ? META_ERROR_ID : undefined}
                              onChange={(e) => {
                                setEditDraft(e.target.value);
                                if (invalidField === 'editDraft') {
                                  setInvalidField(null);
                                  setMetaError(null);
                                }
                              }}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter') handleSaveEdit(entry);
                                else if (e.key === 'Escape') {
                                  setEditingKey(null);
                                  if (invalidField === 'editDraft') {
                                    setInvalidField(null);
                                    setMetaError(null);
                                  }
                                }
                              }}
                              autoFocus
                              className="flex-1 bg-obsidian border border-accent-cyan rounded px-2 py-1 text-xs text-text-bright"
                            />
                          )}
                        </FormField>
                        <ActionButton
                          variant="primary"
                          onClick={() => handleSaveEdit(entry)}
                          className="text-[11px]"
                        >
                          Save
                        </ActionButton>
                      </div>
                    ) : (
                      <div className="text-[11px] text-text-muted truncate mt-0.5">{displayVal}</div>
                    )}
                  </div>

                  {!model.isReadOnly && !isEditing && (
                    <div className="flex items-center gap-1.5 shrink-0">
                      {!isArray && (
                        <ActionButton
                          onClick={() => {
                            setEditingKey(entry.key);
                            setEditDraft(String(entry.value));
                            setMetaError(null);
                            setInvalidField(null);
                          }}
                          className="text-[10px] font-mono"
                        >
                          Edit
                        </ActionButton>
                      )}
                      <IconButton
                        onClick={() => onDeleteMetadata(entry.key)}
                        className="bg-surface-elevated hover:bg-status-hazard/20 border border-control-border hover:border-control-border-hover text-text-muted hover:text-status-hazard-soft"
                        aria-label={`Delete metadata key ${entry.key}`}
                      >
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                      </IconButton>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* Right: Copy-on-Write Overlay Journal Ledger */}
        <section className="lg:col-span-5 bg-surface border border-border-subtle rounded-md flex flex-col overflow-hidden">
          <div className="px-4 py-3 border-b border-border-subtle flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-text-bright font-display flex items-center gap-2">
                <History className="w-4 h-4 text-accent-amber" />
                Overlay Journal Ledger
              </h2>
              <p className="text-[11px] font-mono text-text-muted mt-0.5">
                {journal.length} edit{journal.length === 1 ? '' : 's'} · {modifiedTensorNames.size} dirty tensor
                {modifiedTensorNames.size === 1 ? '' : 's'}
              </p>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={journal.length === 0}
                onClick={onUndo}
                className="px-2.5 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-xs font-mono text-text-primary disabled:opacity-35 flex items-center gap-1"
              >
                <Undo2 className="w-3.5 h-3.5" />
                Undo
              </button>
              <button
                type="button"
                disabled={redoStack.length === 0}
                onClick={onRedo}
                className="px-2.5 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-xs font-mono text-text-primary disabled:opacity-35 flex items-center gap-1 cursor-pointer"
              >
                <Redo2 className="w-3.5 h-3.5" />
                Redo
              </button>
              <button
                type="button"
                onClick={handleExportLedgerJson}
                data-testid="btn-export-ledger-json"
                title="Download Copy-on-Write Edit Ledger as JSON"
                className="px-2 py-1 rounded bg-surface-elevated hover:bg-surface-hover border border-control-border hover:border-control-border-hover text-xs font-mono text-accent-cyan-bright flex items-center gap-1 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                JSON
              </button>
            </div>
          </div>

          {/* Journal Search */}
          <div className="px-3.5 py-2 border-b border-border-subtle bg-surface-deep">
            <div className="relative">
              <Search className="w-3 h-3 text-text-muted absolute left-2.5 top-1/2 -translate-y-1/2" aria-hidden="true" />
              <input
                type="text"
                value={journalSearch}
                onChange={(e) => setJournalSearch(e.target.value)}
                placeholder="Search edit journal by tensor or action..."
                aria-label="Search overlay edit journal"
                className="w-full bg-obsidian border border-control-border hover:border-control-border-hover rounded pl-7 pr-2.5 py-1 text-[11px] font-mono text-text-bright placeholder:text-text-muted focus:border-accent-cyan"
              />
            </div>
          </div>

          <div className="flex-1 max-h-[500px] overflow-y-auto divide-y divide-border-subtle">
            {visibleJournal.length === 0 ? (
              <div className="p-6 text-center text-xs font-mono text-text-muted">
                {journal.length === 0
                  ? 'No edits recorded yet. Original checkpoint buffer remains 100% untouched.'
                  : 'No journal entries match the active search query.'}
              </div>
            ) : (
              visibleJournal.map((item) => (
                <div key={item.id} className="p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="text-accent-cyan-bright truncate max-w-[200px]">
                      #{item.seq} · {item.tensorName}
                    </span>
                    <span className="text-[10px] text-text-muted uppercase">{item.editMode}</span>
                  </div>
                  <div className="text-xs text-text-primary leading-snug">{item.summary}</div>
                  {item.quantCertificateSummary && (
                    <div
                      data-testid="journal-cert-chip"
                      className="inline-flex flex-wrap items-center gap-x-2 gap-y-0.5 px-2 py-0.5 rounded bg-obsidian border border-accent-cyan/30 text-[10px] font-mono text-accent-cyan-soft tabular-nums"
                    >
                      <span>{item.quantCertificateSummary.blocks} blk</span>
                      <span aria-hidden="true">·</span>
                      <span>MSE {item.quantCertificateSummary.mseAgg.toExponential(2)}</span>
                      <span aria-hidden="true">·</span>
                      <span>
                        {item.quantCertificateSummary.clipCount} clip
                        {item.quantCertificateSummary.clipCount === 1 ? '' : 's'}
                      </span>
                      {item.quantCertificateSummary.searchTier && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="text-accent-amber">{item.quantCertificateSummary.searchTier}</span>
                        </>
                      )}
                      {item.quantCertificateSummary.objective && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span>{item.quantCertificateSummary.objective}</span>
                        </>
                      )}
                      {item.quantCertificateSummary.adaroundFlips !== undefined && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span>{item.quantCertificateSummary.adaroundFlips} flips</span>
                        </>
                      )}
                    </div>
                  )}
                  <div className="flex items-center justify-between text-[10px] font-mono text-text-muted tabular-nums">
                    <span>
                      {item.affectedCount.toLocaleString()} affected · max |Δ|{' '}
                      {Number.isFinite(item.maxAbsDelta) ? item.maxAbsDelta.toExponential(2) : 'Non-finite'}
                    </span>
                    {item.tensorName !== '(metadata)' && modifiedTensorNames.has(item.tensorName) && (
                      <ActionButton
                        variant="ghost"
                        onClick={() => onRevertTensor(item.tensorName)}
                        className="px-1.5 text-[10px] font-mono text-accent-amber hover:text-accent-amber hover:underline gap-1"
                      >
                        <RotateCcw className="w-3 h-3" aria-hidden="true" />
                        Revert
                      </ActionButton>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>
        </section>
      </div>
        )}
        </TabPanel>
      </div>
    </div>
  );
};
