import React from 'react';
import {
  Popover as UiPopover,
  PopoverContent as UiPopoverContent,
  PopoverTrigger as UiPopoverTrigger,
} from '@ui-sdk/react/popover';

interface StudioPopoverProps {
  trigger: React.ReactNode;
  children: React.ReactNode;
  triggerLabel?: string;
  align?: 'start' | 'center' | 'end';
  contentClassName?: string;
}

export function StudioPopover({
  trigger,
  children,
  triggerLabel,
  contentClassName = '',
}: StudioPopoverProps) {
  return (
    <UiPopover>
      <UiPopoverTrigger
        aria-label={triggerLabel}
        className="inline-flex items-center gap-1.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.09] border border-white/[0.08] px-2.5 py-1.5 text-xs text-slate-200 cursor-pointer outline-none focus-visible:ring-1 focus-visible:ring-sky-400/70 transition-colors"
      >
        {trigger}
      </UiPopoverTrigger>
      <UiPopoverContent
        className={`z-50 rounded-xl bg-[#131720]/95 backdrop-blur-xl border border-white/[0.12] p-3 shadow-2xl text-slate-200 ${contentClassName}`}
      >
        {children}
      </UiPopoverContent>
    </UiPopover>
  );
}
