import React, { useId, useRef } from 'react';

export interface TabItem<T extends string> {
  id: T;
  label: React.ReactNode;
  disabled?: boolean;
  title?: string;
  testId?: string;
  className?: string;
  activeClassName?: string;
  inactiveClassName?: string;
}

export interface TabGroupIds {
  idPrefix: string;
  getTabId: (tabId: string) => string;
  getPanelId: (tabId: string) => string;
}

export function useTabGroup(): TabGroupIds {
  const idPrefix = useId();
  return {
    idPrefix,
    getTabId: (tabId: string) => `${idPrefix}-tab-${tabId}`,
    getPanelId: (tabId: string) => `${idPrefix}-panel-${tabId}`,
  };
}

export interface TabListProps<T extends string> {
  items: readonly TabItem<T>[];
  activeId: T;
  onChange: (id: T) => void;
  ariaLabel: string;
  idPrefix?: string;
  className?: string;
  tabClassName?: string | ((item: TabItem<T>, active: boolean) => string);
}

export function TabList<T extends string>({
  items,
  activeId,
  onChange,
  ariaLabel,
  idPrefix,
  className,
  tabClassName,
}: TabListProps<T>) {
  const fallbackId = useId();
  const prefix = idPrefix ?? fallbackId;
  const buttonRefs = useRef<Map<T, HTMLButtonElement>>(new Map());

  const enabledItems = items.filter((item) => !item.disabled);
  const activeIsEnabled = enabledItems.some((item) => item.id === activeId);
  const tabStopId = activeIsEnabled ? activeId : enabledItems[0]?.id;

  const activateTab = (nextItem: TabItem<T> | undefined) => {
    if (!nextItem || nextItem.disabled) return;
    onChange(nextItem.id);
    buttonRefs.current.get(nextItem.id)?.focus();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (enabledItems.length === 0) return;

    const focusedEl = document.activeElement;
    let currentEnabledIdx = enabledItems.findIndex(
      (item) => buttonRefs.current.get(item.id) === focusedEl,
    );
    if (currentEnabledIdx < 0) {
      currentEnabledIdx = enabledItems.findIndex((item) => item.id === activeId);
    }
    if (currentEnabledIdx < 0) currentEnabledIdx = 0;

    let nextIdx: number | null = null;
    if (e.key === 'ArrowRight') {
      nextIdx = (currentEnabledIdx + 1) % enabledItems.length;
    } else if (e.key === 'ArrowLeft') {
      nextIdx = (currentEnabledIdx - 1 + enabledItems.length) % enabledItems.length;
    } else if (e.key === 'Home') {
      nextIdx = 0;
    } else if (e.key === 'End') {
      nextIdx = enabledItems.length - 1;
    }

    if (nextIdx !== null) {
      e.preventDefault();
      activateTab(enabledItems[nextIdx]);
    }
  };

  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={className}
      onKeyDown={handleKeyDown}
    >
      {items.map((item) => {
        const active = item.id === activeId;
        const isTabStop = item.id === tabStopId;
        const resolvedClassName =
          typeof tabClassName === 'function'
            ? tabClassName(item, active)
            : [
                tabClassName,
                item.className,
                active ? item.activeClassName : item.inactiveClassName,
              ]
                .filter(Boolean)
                .join(' ');

        return (
          <button
            key={item.id}
            ref={(el) => {
              if (el) buttonRefs.current.set(item.id, el);
              else buttonRefs.current.delete(item.id);
            }}
            type="button"
            role="tab"
            id={`${prefix}-tab-${item.id}`}
            aria-selected={active}
            aria-controls={active && idPrefix !== undefined ? `${prefix}-panel-${item.id}` : undefined}
            tabIndex={isTabStop ? 0 : -1}
            disabled={item.disabled}
            title={item.title}
            data-testid={item.testId}
            onClick={() => {
              if (!item.disabled) onChange(item.id);
            }}
            className={resolvedClassName}
          >
            {item.label}
          </button>
        );
      })}
    </div>
  );
}

export interface TabPanelProps extends React.HTMLAttributes<HTMLDivElement> {
  idPrefix: string;
  tabId: string;
  active?: boolean;
}

export const TabPanel: React.FC<TabPanelProps> = ({
  idPrefix,
  tabId,
  active = true,
  children,
  ...rest
}) => {
  if (!active) return null;
  return (
    <div
      role="tabpanel"
      id={`${idPrefix}-panel-${tabId}`}
      aria-labelledby={`${idPrefix}-tab-${tabId}`}
      {...rest}
    >
      {children}
    </div>
  );
};
