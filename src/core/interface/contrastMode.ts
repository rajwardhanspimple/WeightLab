export const CONTRAST_STORAGE_KEY = 'weightlab.contrast-mode';

export type ContrastPreference = 'high' | 'default' | null;

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export function readStoredContrastPreference(storage: StorageLike | null | undefined): ContrastPreference {
  if (!storage) return null;
  try {
    const raw = storage.getItem(CONTRAST_STORAGE_KEY);
    if (raw === 'high' || raw === 'default') return raw;
    return null;
  } catch {
    return null;
  }
}

export function writeStoredContrastPreference(
  storage: StorageLike | null | undefined,
  preference: 'high' | 'default',
): boolean {
  if (!storage) return false;
  try {
    storage.setItem(CONTRAST_STORAGE_KEY, preference);
    return true;
  } catch {
    return false;
  }
}

export function resolveEffectiveHighContrast(
  storedPreference: ContrastPreference,
  osPrefersMoreContrast: boolean,
): boolean {
  if (storedPreference === 'high') return true;
  if (storedPreference === 'default') return false;
  return osPrefersMoreContrast;
}

export function applyContrastAttribute(
  root: HTMLElement | null | undefined,
  storedPreference: ContrastPreference,
): void {
  if (!root) return;
  if (storedPreference === 'high' || storedPreference === 'default') {
    root.dataset.contrast = storedPreference;
  } else {
    delete root.dataset.contrast;
  }
}

export function getCssColorToken(tokenName: string, fallback: string): string {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return fallback;
  }
  try {
    const value = window.getComputedStyle(document.documentElement).getPropertyValue(tokenName).trim();
    return value || fallback;
  } catch {
    return fallback;
  }
}
