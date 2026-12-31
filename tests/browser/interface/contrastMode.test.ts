import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CONTRAST_STORAGE_KEY,
  getCssColorToken,
  readStoredContrastPreference,
  resolveEffectiveHighContrast,
  StorageLike,
  writeStoredContrastPreference,
} from '../../../src/core/interface/contrastMode';

function createMemoryStorage(initial: Record<string, string> = {}): StorageLike {
  const map = new Map<string, string>(Object.entries(initial));
  return {
    getItem(key: string) {
      return map.has(key) ? map.get(key)! : null;
    },
    setItem(key: string, value: string) {
      map.set(key, value);
    },
  };
}

test('resolveEffectiveHighContrast honors explicit stored preference over OS setting', () => {
  assert.equal(resolveEffectiveHighContrast('high', false), true);
  assert.equal(resolveEffectiveHighContrast('high', true), true);
  assert.equal(resolveEffectiveHighContrast('default', true), false);
  assert.equal(resolveEffectiveHighContrast('default', false), false);
});

test('resolveEffectiveHighContrast falls back to OS prefers-contrast when unset', () => {
  assert.equal(resolveEffectiveHighContrast(null, true), true);
  assert.equal(resolveEffectiveHighContrast(null, false), false);
});

test('read/writeStoredContrastPreference persists valid values and ignores invalid entries', () => {
  const storage = createMemoryStorage();
  assert.equal(readStoredContrastPreference(storage), null);

  assert.equal(writeStoredContrastPreference(storage, 'high'), true);
  assert.equal(readStoredContrastPreference(storage), 'high');

  assert.equal(writeStoredContrastPreference(storage, 'default'), true);
  assert.equal(readStoredContrastPreference(storage), 'default');

  const invalid = createMemoryStorage({ [CONTRAST_STORAGE_KEY]: 'unexpected' });
  assert.equal(readStoredContrastPreference(invalid), null);
});

test('storage helpers handle throwing storage safely', () => {
  const broken: StorageLike = {
    getItem() {
      throw new Error('blocked');
    },
    setItem() {
      throw new Error('blocked');
    },
  };
  assert.equal(readStoredContrastPreference(broken), null);
  assert.equal(writeStoredContrastPreference(broken, 'high'), false);
});

test('getCssColorToken returns fallback outside browser environments', () => {
  assert.equal(getCssColorToken('--color-text-muted', '#94A3B8'), '#94A3B8');
});
