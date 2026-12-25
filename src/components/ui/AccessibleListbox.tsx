import React, { useEffect, useRef, useState } from 'react';

export interface AccessibleListboxProps<T> {
  items: readonly T[];
  getItemId: (item: T) => string;
  selectedId: string | null;
  onSelect: (item: T) => void;
  ariaLabel: string;
  renderOption: (item: T, state: { selected: boolean; focused: boolean }) => React.ReactNode;
  getOptionClassName?: (item: T, state: { selected: boolean; focused: boolean }) => string;
  getOptionProps?: (
    item: T,
  ) => React.ButtonHTMLAttributes<HTMLButtonElement> & Record<`data-${string}`, string | undefined>;
  className?: string;
  emptyState?: React.ReactNode;
  pageSize?: number;
}

export function AccessibleListbox<T>({
  items,
  getItemId,
  selectedId,
  onSelect,
  ariaLabel,
  renderOption,
  getOptionClassName,
  getOptionProps,
  className,
  emptyState,
  pageSize = 10,
}: AccessibleListboxProps<T>) {
  const optionRefs = useRef<Map<string, HTMLButtonElement>>(new Map());
  const selectedIndex =
    selectedId !== null ? items.findIndex((item) => getItemId(item) === selectedId) : -1;

  const [focusedIndex, setFocusedIndex] = useState<number>(() =>
    selectedIndex >= 0 ? selectedIndex : 0,
  );

  useEffect(() => {
    if (selectedIndex >= 0) {
      setFocusedIndex(selectedIndex);
    } else if (items.length === 0) {
      setFocusedIndex(0);
    } else {
      setFocusedIndex((prev) => Math.max(0, Math.min(items.length - 1, prev)));
    }
  }, [selectedIndex, items.length]);

  const activeFocusIndex =
    items.length === 0
      ? -1
      : Math.max(0, Math.min(items.length - 1, focusedIndex));

  const moveFocus = (nextIdx: number) => {
    if (items.length === 0) return;
    const clamped = Math.max(0, Math.min(items.length - 1, nextIdx));
    setFocusedIndex(clamped);
    const id = getItemId(items[clamped]);
    const el = optionRefs.current.get(id);
    if (el) {
      el.focus();
      el.scrollIntoView({ block: 'nearest' });
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (items.length === 0) return;
    const current = activeFocusIndex >= 0 ? activeFocusIndex : 0;

    switch (e.key) {
      case 'ArrowDown':
        e.preventDefault();
        moveFocus(current + 1);
        break;
      case 'ArrowUp':
        e.preventDefault();
        moveFocus(current - 1);
        break;
      case 'Home':
        e.preventDefault();
        moveFocus(0);
        break;
      case 'End':
        e.preventDefault();
        moveFocus(items.length - 1);
        break;
      case 'PageDown':
        e.preventDefault();
        moveFocus(current + pageSize);
        break;
      case 'PageUp':
        e.preventDefault();
        moveFocus(current - pageSize);
        break;
      case 'Enter':
      case ' ':
        e.preventDefault();
        if (items[current]) {
          onSelect(items[current]);
        }
        break;
      default:
        break;
    }
  };

  return (
    <div
      role="listbox"
      aria-label={ariaLabel}
      className={className}
      onKeyDown={handleKeyDown}
    >
      {items.length === 0
        ? emptyState
        : items.map((item, idx) => {
            const id = getItemId(item);
            const selected = selectedId !== null && id === selectedId;
            const focused = idx === activeFocusIndex;
            const extraProps = getOptionProps ? getOptionProps(item) : undefined;
            const optionClass = getOptionClassName
              ? getOptionClassName(item, { selected, focused })
              : undefined;

            return (
              <button
                key={id}
                ref={(el) => {
                  if (el) optionRefs.current.set(id, el);
                  else optionRefs.current.delete(id);
                }}
                type="button"
                role="option"
                aria-selected={selected}
                tabIndex={focused ? 0 : -1}
                onFocus={() => setFocusedIndex(idx)}
                onClick={() => {
                  setFocusedIndex(idx);
                  onSelect(item);
                }}
                {...extraProps}
                className={optionClass ?? extraProps?.className}
              >
                {renderOption(item, { selected, focused })}
              </button>
            );
          })}
    </div>
  );
}
