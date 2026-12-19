import React from 'react';
import {
  Tooltip as UiTooltip,
  TooltipContent as UiTooltipContent,
  TooltipTrigger as UiTooltipTrigger,
} from '@ui-sdk/react/tooltip';

interface StudioTooltipProps {
  label: string;
  shortcut?: string;
  children: React.ReactNode;
  onClick?: () => void;
  className?: string;
  ariaLabel?: string;
  active?: boolean;
}

export function StudioTooltipButton({
  label,
  shortcut,
  children,
  onClick,
  className = '',
  ariaLabel,
  active = false,
}: StudioTooltipProps) {
  return (
    <UiTooltip>
      <UiTooltipTrigger
        type="button"
        aria-label={ariaLabel ?? label}
        onClick={onClick}
        className={`inline-flex items-center justify-center rounded-lg border transition-colors cursor-pointer outline-none focus-visible:ring-1 focus-visible:ring-sky-400/70 ${
          active
            ? 'bg-sky-500/20 border-sky-400/40 text-sky-200'
            : 'bg-white/[0.04] hover:bg-white/[0.09] border-white/[0.08] text-slate-300 hover:text-white'
        } ${className}`}
      >
        {children}
      </UiTooltipTrigger>
      <UiTooltipContent className="z-50 rounded-lg bg-[#161B25] border border-white/[0.12] px-2.5 py-1 text-[11px] text-slate-200 shadow-xl flex items-center gap-2 pointer-events-none">
        <span>{label}</span>
        {shortcut && (
          <kbd className="rounded bg-white/[0.08] px-1.5 py-0.5 text-[10px] font-mono text-slate-400">
            {shortcut}
          </kbd>
        )}
      </UiTooltipContent>
    </UiTooltip>
  );
}
