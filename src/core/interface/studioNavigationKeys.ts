/** Preserve native control, IME and earlier handler ownership of navigation keys. */
export function shouldLeaveNavigationKeyToTarget(
  defaultPrevented: boolean,
  isComposing: boolean,
  target: { tagName?: string; isContentEditable?: boolean } | null,
): boolean {
  return defaultPrevented || isComposing || !!target && (
    target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' ||
    target.tagName === 'SELECT' || !!target.isContentEditable
  );
}
