import React from 'react';
import {
  Tabs as UiTabs,
  TabsList as UiTabsList,
  TabsTab as UiTabsTab,
} from '@ui-sdk/react/tabs';

export interface StudioTabItem<T extends string> {
  value: T;
  label: string;
  icon?: React.ReactNode;
}

interface StudioTabsProps<T extends string> {
  value: T;
  onValueChange: (value: T) => void;
  items: StudioTabItem<T>[];
  ariaLabel?: string;
  size?: 'sm' | 'md';
  className?: string;
}

export function StudioTabs<T extends string>({
  value,
  onValueChange,
  items,
  ariaLabel,
  size = 'md',
  className = '',
}: StudioTabsProps<T>) {
  return (
    <UiTabs
      value={value}
      onValueChange={(next) => {
        if (next) onValueChange(next as T);
      }}
    >
      <UiTabsList
        aria-label={ariaLabel}
        className={`inline-flex items-center rounded-lg bg-white/[0.04] p-0.5 border border-white/[0.08] ${className}`}
      >
        {items.map((item) => {
          const active = item.value === value;
          return (
            <UiTabsTab
              key={item.value}
              value={item.value}
              className={`inline-flex items-center gap-1.5 rounded-md font-medium transition-colors cursor-pointer select-none outline-none focus-visible:ring-1 focus-visible:ring-sky-400/70 ${
                size === 'sm' ? 'px-2.5 py-1 text-[11px]' : 'px-3 py-1.5 text-xs'
              } ${
                active
                  ? 'bg-sky-500/20 text-sky-200 shadow-[inset_0_0_0_1px_rgba(56,189,248,0.35)]'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.04]'
              }`}
            >
              {item.icon}
              <span>{item.label}</span>
            </UiTabsTab>
          );
        })}
      </UiTabsList>
    </UiTabs>
  );
}
