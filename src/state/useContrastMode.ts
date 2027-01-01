import { useCallback, useEffect, useState } from 'react';
import {
  applyContrastAttribute,
  ContrastPreference,
  readStoredContrastPreference,
  resolveEffectiveHighContrast,
  writeStoredContrastPreference,
} from '../core/interface/contrastMode';

const PREFERS_CONTRAST_QUERY = '(prefers-contrast: more)';

function getSafeLocalStorage(): Storage | null {
  if (typeof window === 'undefined') return null;
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

function getOsPrefersMoreContrast(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  try {
    return window.matchMedia(PREFERS_CONTRAST_QUERY).matches;
  } catch {
    return false;
  }
}

export function useContrastMode(): {
  isHighContrast: boolean;
  toggleContrastMode: () => void;
} {
  const [storedPreference, setStoredPreference] = useState<ContrastPreference>(() => {
    const pref = readStoredContrastPreference(getSafeLocalStorage());
    if (typeof document !== 'undefined') {
      applyContrastAttribute(document.documentElement, pref);
    }
    return pref;
  });

  const [osPrefersMore, setOsPrefersMore] = useState<boolean>(getOsPrefersMoreContrast);

  useEffect(() => {
    applyContrastAttribute(document.documentElement, storedPreference);
  }, [storedPreference]);

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return undefined;
    const mq = window.matchMedia(PREFERS_CONTRAST_QUERY);
    const onChange = (event: MediaQueryListEvent) => {
      setOsPrefersMore(event.matches);
    };
    setOsPrefersMore(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  const isHighContrast = resolveEffectiveHighContrast(storedPreference, osPrefersMore);

  const toggleContrastMode = useCallback(() => {
    const next: 'high' | 'default' = isHighContrast ? 'default' : 'high';
    writeStoredContrastPreference(getSafeLocalStorage(), next);
    applyContrastAttribute(document.documentElement, next);
    setStoredPreference(next);
  }, [isHighContrast]);

  return { isHighContrast, toggleContrastMode };
}

/**
 * Triggers a re-render whenever `data-contrast` on `document.documentElement`
 * or the OS `prefers-contrast: more` media query changes, allowing Canvas 2D
 * renderers to re-read semantic CSS tokens and redraw immediately.
 */
export function useContrastRevision(): number {
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    if (typeof window === 'undefined' || typeof document === 'undefined') return undefined;
    const bump = () => setRevision((v) => v + 1);

    let observer: MutationObserver | null = null;
    if (typeof MutationObserver !== 'undefined') {
      observer = new MutationObserver(bump);
      observer.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['data-contrast'],
      });
    }

    let mq: MediaQueryList | null = null;
    if (typeof window.matchMedia === 'function') {
      mq = window.matchMedia(PREFERS_CONTRAST_QUERY);
      mq.addEventListener('change', bump);
    }

    return () => {
      observer?.disconnect();
      mq?.removeEventListener('change', bump);
    };
  }, []);

  return revision;
}

/**
 * Increments a revision counter once `document.fonts.ready` resolves (and when
 * any subsequent font faces finish loading), allowing WebGL/Canvas 2D glyph
 * atlases and text sprites to redraw with self-hosted fonts like JetBrains Mono.
 */
export function useFontReadyRevision(): number {
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    if (typeof document === 'undefined' || !('fonts' in document) || !document.fonts) {
      return undefined;
    }
    let active = true;
    const bump = () => {
      if (active) setRevision((v) => v + 1);
    };

    void document.fonts.ready.then(bump);
    document.fonts.addEventListener?.('loadingdone', bump);

    return () => {
      active = false;
      document.fonts.removeEventListener?.('loadingdone', bump);
    };
  }, []);

  return revision;
}
