import type { WorkspaceTab } from '../../state/useWeightLabStore';
import { shouldLeaveNavigationKeyToTarget } from './studioNavigationKeys';

export type ShortcutId =
  | 'open-command-palette'
  | 'open-shortcut-help'
  | 'focus-tensor-search'
  | 'open-files'
  | 'open-export'
  | 'undo'
  | 'redo'
  | 'workspace-studio'
  | 'workspace-moe'
  | 'workspace-gradients'
  | 'workspace-ablation'
  | 'workspace-diff'
  | 'workspace-metadata'
  | 'toggle-explorer'
  | 'toggle-inspector'
  | 'toggle-canvas-focus'
  | 'close-overlay';

export type ShortcutCategory = 'Actions' | 'Navigation' | 'Studio' | 'Editing';

export type ShortcutScope = 'global' | 'studio' | 'editing' | 'overlay';

export interface KeyCombo {
  key: string;
  code?: string;
  mod?: boolean;
  alt?: boolean;
  shift?: boolean;
}

export interface ShortcutDefinition {
  id: ShortcutId;
  label: string;
  description: string;
  category: ShortcutCategory;
  scope: ShortcutScope;
  scopeLabel: string;
  combos: readonly KeyCombo[];
  blockedInReadOnlyLocalMoE?: boolean;
  workspaceTab?: WorkspaceTab;
}

export const SHORTCUT_REGISTRY: readonly ShortcutDefinition[] = [
  {
    id: 'open-command-palette',
    label: 'Command Palette',
    description: 'Search and run workspace, file, export, and view commands',
    category: 'Actions',
    scope: 'global',
    scopeLabel: 'Any workspace (toggles open/closed)',
    combos: [{ key: 'k', mod: true }],
  },
  {
    id: 'open-shortcut-help',
    label: 'Keyboard Shortcuts',
    description: 'Open the keyboard shortcut reference overlay',
    category: 'Actions',
    scope: 'global',
    scopeLabel: 'Any workspace (outside inputs)',
    combos: [{ key: '?' }],
  },
  {
    id: 'open-files',
    label: 'Open File(s)',
    description: 'Open local model checkpoints, shards, or index files',
    category: 'Actions',
    scope: 'global',
    scopeLabel: 'Any workspace',
    combos: [{ key: 'o', mod: true }],
  },
  {
    id: 'open-export',
    label: 'Export & Verify',
    description: 'Open binary export, SHA-256 verification, and snapshot modal',
    category: 'Actions',
    scope: 'editing',
    scopeLabel: 'Disabled in read-only local MoE',
    combos: [{ key: 's', mod: true }],
    blockedInReadOnlyLocalMoE: true,
  },
  {
    id: 'focus-tensor-search',
    label: 'Focus Tensor Search',
    description: 'Jump to the Model Explorer tensor search filter',
    category: 'Studio',
    scope: 'global',
    scopeLabel: 'Any workspace (switches to Studio)',
    combos: [{ key: '/' }],
  },
  {
    id: 'workspace-studio',
    label: 'Studio Workspace',
    description: 'Switch to Studio tensor workbench',
    category: 'Navigation',
    scope: 'global',
    scopeLabel: 'Any workspace',
    combos: [{ key: '1', code: 'Digit1', alt: true }],
    workspaceTab: 'studio',
  },
  {
    id: 'workspace-moe',
    label: 'MoE 3D Workspace',
    description: 'Switch to Mixture of Experts 3D workspace',
    category: 'Navigation',
    scope: 'global',
    scopeLabel: 'Any workspace',
    combos: [{ key: '2', code: 'Digit2', alt: true }],
    workspaceTab: 'moe',
  },
  {
    id: 'workspace-gradients',
    label: 'Gradients Workspace',
    description: 'Switch to Offline Gradients workspace',
    category: 'Navigation',
    scope: 'global',
    scopeLabel: 'Any workspace',
    combos: [{ key: '3', code: 'Digit3', alt: true }],
    workspaceTab: 'gradients',
  },
  {
    id: 'workspace-ablation',
    label: 'Ablation Workspace',
    description: 'Switch to Attention-Head & Layer Ablation workspace',
    category: 'Navigation',
    scope: 'global',
    scopeLabel: 'Any workspace',
    combos: [{ key: '4', code: 'Digit4', alt: true }],
    workspaceTab: 'ablation',
  },
  {
    id: 'workspace-diff',
    label: 'Diff & Merge Workspace',
    description: 'Switch to Two-Model Diff & Merge workspace',
    category: 'Navigation',
    scope: 'global',
    scopeLabel: 'Any workspace',
    combos: [{ key: '5', code: 'Digit5', alt: true }],
    workspaceTab: 'diff',
  },
  {
    id: 'workspace-metadata',
    label: 'Metadata & Ledger Workspace',
    description: 'Switch to Metadata KV Editor & Overlay Journal Ledger',
    category: 'Navigation',
    scope: 'global',
    scopeLabel: 'Any workspace',
    combos: [{ key: '6', code: 'Digit6', alt: true }],
    workspaceTab: 'metadata',
  },
  {
    id: 'toggle-explorer',
    label: 'Toggle Explorer',
    description: 'Show or hide the left Model Explorer panel',
    category: 'Studio',
    scope: 'studio',
    scopeLabel: 'Studio workspace',
    combos: [{ key: 'e', code: 'KeyE', alt: true }],
  },
  {
    id: 'toggle-inspector',
    label: 'Toggle Inspector',
    description: 'Show or hide the right Tensor Inspector panel',
    category: 'Studio',
    scope: 'studio',
    scopeLabel: 'Studio workspace',
    combos: [{ key: 'i', code: 'KeyI', alt: true }],
  },
  {
    id: 'toggle-canvas-focus',
    label: 'Focus / Restore Canvas',
    description: 'Maximize or restore the Studio visualization canvas',
    category: 'Studio',
    scope: 'studio',
    scopeLabel: 'Studio workspace',
    combos: [{ key: 'f', code: 'KeyF', alt: true }],
  },
  {
    id: 'undo',
    label: 'Undo Edit',
    description: 'Revert the most recent tensor or metadata edit',
    category: 'Editing',
    scope: 'editing',
    scopeLabel: 'Disabled in inputs and read-only local MoE',
    combos: [{ key: 'z', mod: true }],
    blockedInReadOnlyLocalMoE: true,
  },
  {
    id: 'redo',
    label: 'Redo Edit',
    description: 'Re-apply the last undone edit',
    category: 'Editing',
    scope: 'editing',
    scopeLabel: 'Disabled in inputs and read-only local MoE',
    combos: [
      { key: 'y', mod: true },
      { key: 'z', mod: true, shift: true },
    ],
    blockedInReadOnlyLocalMoE: true,
  },
  {
    id: 'close-overlay',
    label: 'Close Dialog / Panel',
    description: 'Close the topmost open dialog or compact side drawer',
    category: 'Actions',
    scope: 'overlay',
    scopeLabel: 'Active dialog or compact Studio drawer',
    combos: [{ key: 'Escape' }],
  },
] as const;

export const SHORTCUT_BY_ID: Readonly<Record<ShortcutId, ShortcutDefinition>> = Object.fromEntries(
  SHORTCUT_REGISTRY.map((def) => [def.id, def]),
) as Record<ShortcutId, ShortcutDefinition>;

export const WORKSPACE_SHORTCUT_IDS: Readonly<Record<WorkspaceTab, ShortcutId>> = {
  studio: 'workspace-studio',
  moe: 'workspace-moe',
  gradients: 'workspace-gradients',
  ablation: 'workspace-ablation',
  diff: 'workspace-diff',
  metadata: 'workspace-metadata',
};

const CATEGORY_ORDER: readonly ShortcutCategory[] = ['Actions', 'Navigation', 'Studio', 'Editing'];

export function isMacPlatform(platform?: string): boolean {
  const value =
    platform ??
    (typeof navigator !== 'undefined' ? navigator.platform || navigator.userAgent : '');
  return /mac|iphone|ipad|ipod/i.test(value);
}

export function formatKeyCombo(combo: KeyCombo, mac = isMacPlatform()): string {
  const parts: string[] = [];
  if (combo.mod) parts.push(mac ? 'Cmd' : 'Ctrl');
  if (combo.alt) parts.push(mac ? 'Option' : 'Alt');
  if (combo.shift) parts.push('Shift');
  const keyLabel =
    combo.key === 'Escape'
      ? 'Esc'
      : combo.key.length === 1
        ? combo.key.toUpperCase()
        : combo.key;
  parts.push(keyLabel);
  return parts.join('+');
}

export function formatShortcutLabel(id: ShortcutId, mac = isMacPlatform()): string {
  const def = SHORTCUT_BY_ID[id];
  return formatKeyCombo(def.combos[0], mac);
}

export function formatShortcutAllLabels(id: ShortcutId, mac = isMacPlatform()): string[] {
  return SHORTCUT_BY_ID[id].combos.map((combo) => formatKeyCombo(combo, mac));
}

export function getShortcutById(id: ShortcutId): ShortcutDefinition {
  return SHORTCUT_BY_ID[id];
}

export function getWorkspaceShortcutId(tab: WorkspaceTab): ShortcutId {
  return WORKSPACE_SHORTCUT_IDS[tab];
}

export function getShortcutsByCategory(): { category: ShortcutCategory; items: ShortcutDefinition[] }[] {
  return CATEGORY_ORDER.map((category) => ({
    category,
    items: SHORTCUT_REGISTRY.filter((item) => item.category === category),
  })).filter((group) => group.items.length > 0);
}

export interface ShortcutTargetLike {
  tagName?: string;
  isContentEditable?: boolean;
  getAttribute?: (name: string) => string | null;
  closest?: (selector: string) => unknown;
}

export interface KeyEventLike {
  key: string;
  code?: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
  shiftKey?: boolean;
  defaultPrevented?: boolean;
  isComposing?: boolean;
  target?: ShortcutTargetLike | EventTarget | null;
}

export interface ShortcutResolutionContext {
  readOnlyLocalMoE: boolean;
  hasOpenDialog: boolean;
  isPaletteOpen: boolean;
  workspaceTab: WorkspaceTab;
}

const EDITABLE_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT']);

export function isEditableTarget(target: ShortcutTargetLike | EventTarget | null | undefined): boolean {
  if (!target || typeof target !== 'object') return false;
  const el = target as ShortcutTargetLike;
  if (typeof el.tagName === 'string' && EDITABLE_TAGS.has(el.tagName.toUpperCase())) {
    return true;
  }
  if (el.isContentEditable === true) return true;
  const ce = el.getAttribute?.('contenteditable');
  if (ce === '' || ce === 'true') return true;
  if (el.closest?.('[contenteditable="true"], [contenteditable=""]')) return true;
  return false;
}

export function matchesKeyCombo(event: KeyEventLike, combo: KeyCombo): boolean {
  const modPressed = Boolean(event.ctrlKey || event.metaKey);
  const altPressed = Boolean(event.altKey);
  const shiftPressed = Boolean(event.shiftKey);

  if (Boolean(combo.mod) !== modPressed) return false;
  if (Boolean(combo.alt) !== altPressed) return false;

  if (combo.key === '?') {
    return event.key === '?';
  }

  if (Boolean(combo.shift) !== shiftPressed) return false;

  if (event.key.toLowerCase() === combo.key.toLowerCase()) {
    return true;
  }
  if (combo.code && event.code === combo.code) {
    return true;
  }
  return false;
}

export function resolveShortcutAction(
  event: KeyEventLike,
  context: ShortcutResolutionContext,
): ShortcutId | null {
  if (event.defaultPrevented || event.isComposing) return null;

  const editable = isEditableTarget(event.target);

  // Ctrl+K / Cmd+K is allowed to toggle the command palette open or closed,
  // including when the palette is open and focus is inside its search input.
  const paletteDef = SHORTCUT_BY_ID['open-command-palette'];
  if (paletteDef.combos.some((combo) => matchesKeyCombo(event, combo))) {
    if (context.isPaletteOpen || !editable) {
      return 'open-command-palette';
    }
    return null;
  }

  // Do not hijack browser or dialog shortcuts when a modal dialog is open;
  // ModalDialog handles Escape via its native cancel event.
  if (context.hasOpenDialog) {
    return null;
  }

  // Respect native control, IME, and earlier handler ownership before Escape
  // or any other navigation/editing shortcuts.
  if (
    shouldLeaveNavigationKeyToTarget(
      Boolean(event.defaultPrevented),
      Boolean(event.isComposing),
      (event.target as ShortcutTargetLike | null) ?? null,
    ) ||
    editable
  ) {
    return null;
  }

  if (event.key === 'Escape') {
    return 'close-overlay';
  }

  for (const def of SHORTCUT_REGISTRY) {
    if (def.id === 'open-command-palette' || def.id === 'close-overlay') continue;
    if (def.blockedInReadOnlyLocalMoE && context.readOnlyLocalMoE) continue;
    if (def.scope === 'studio' && context.workspaceTab !== 'studio') continue;
    if (def.combos.some((combo) => matchesKeyCombo(event, combo))) {
      return def.id;
    }
  }

  return null;
}

export interface PaletteCommand {
  id: string;
  label: string;
  description: string;
  category: ShortcutCategory;
  shortcutId?: ShortcutId;
  keywords?: readonly string[];
  disabled?: boolean;
  disabledReason?: string;
  onExecute: () => void;
}

export function filterPaletteCommands<T extends Omit<PaletteCommand, 'onExecute'>>(
  commands: readonly T[],
  query: string,
): T[] {
  const normalized = query.trim().toLowerCase();
  if (!normalized) return [...commands];
  const terms = normalized.split(/\s+/).filter(Boolean);
  return commands.filter((cmd) => {
    const shortcutText = cmd.shortcutId
      ? formatShortcutAllLabels(cmd.shortcutId, false).join(' ').toLowerCase()
      : '';
    const haystack = [
      cmd.label,
      cmd.description,
      cmd.category,
      shortcutText,
      ...(cmd.keywords ?? []),
    ]
      .join(' ')
      .toLowerCase();
    return terms.every((term) => haystack.includes(term));
  });
}
