import React from 'react';
import {
  Select as UiSelect,
  SelectContent as UiSelectContent,
  SelectItem as UiSelectItem,
  SelectItemText as UiSelectItemText,
  SelectList as UiSelectList,
  SelectTrigger as UiSelectTrigger,
  SelectValue as UiSelectValue,
} from '@ui-sdk/react/select';
import { Check, ChevronDown } from 'lucide-react';

export interface StudioSelectOption<T extends string> {
  value: T;
  label: string;
  hint?: string;
}

interface StudioSelectProps<T extends string> {
  value: T;
  onValueChange: (value: T) => void;
  options: StudioSelectOption<T>[];
  ariaLabel: string;
  className?: string;
}

export function StudioSelect<T extends string>({
  value,
  onValueChange,
  options,
  ariaLabel,
  className = '',
}: StudioSelectProps<T>) {
  const selected = options.find((o) => o.value === value);
  return (
    <UiSelect<T>
      value={value}
      onValueChange={(next) => {
        if (typeof next === 'string') {
          onValueChange(next as T);
        }
      }}
    >
      <UiSelectTrigger
        aria-label={ariaLabel}
        className={`inline-flex items-center justify-between gap-2 rounded-lg bg-white/[0.05] hover:bg-white/[0.08] border border-white/[0.09] px-2.5 py-1.5 text-xs text-slate-200 cursor-pointer outline-none focus-visible:ring-1 focus-visible:ring-sky-400/70 transition-colors ${className}`}
      >
        <UiSelectValue className="truncate">{selected?.label ?? value}</UiSelectValue>
        <ChevronDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
      </UiSelectTrigger>
      <UiSelectContent className="z-50 min-w-[170px] rounded-xl bg-[#141821] border border-white/[0.12] p-1 shadow-2xl">
        <UiSelectList className="max-h-64 overflow-y-auto studio-scrollbar">
          {options.map((opt) => (
            <UiSelectItem
              key={opt.value}
              value={opt.value}
              className="flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 hover:bg-white/[0.08] data-[highlighted]:bg-white/[0.08] cursor-pointer outline-none"
            >
              <div className="flex flex-col min-w-0">
                <UiSelectItemText className="truncate font-medium">{opt.label}</UiSelectItemText>
                {opt.hint && <span className="text-[10px] text-slate-500">{opt.hint}</span>}
              </div>
              {opt.value === value && <Check className="w-3.5 h-3.5 text-sky-400 shrink-0" />}
            </UiSelectItem>
          ))}
        </UiSelectList>
      </UiSelectContent>
    </UiSelect>
  );
}
