import React from 'react';
import { Switch as UiSwitch, SwitchThumb as UiSwitchThumb } from '@ui-sdk/react/switch';

interface StudioSwitchProps {
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  label: string;
  description?: string;
  badge?: string;
  disabled?: boolean;
}

export function StudioSwitch({
  checked,
  onCheckedChange,
  label,
  description,
  badge,
  disabled = false,
}: StudioSwitchProps) {
  return (
    <div className="flex items-center justify-between gap-3 py-1.5">
      <div className="min-w-0">
        <div className="flex items-center gap-1.5">
          <span className="text-xs font-medium text-slate-200 truncate">{label}</span>
          {badge && (
            <span className="text-[10px] px-1.5 py-0.2 rounded bg-white/[0.06] text-slate-400 font-mono">
              {badge}
            </span>
          )}
        </div>
        {description && <p className="text-[11px] text-slate-500 truncate">{description}</p>}
      </div>
      <UiSwitch
        checked={checked}
        disabled={disabled}
        aria-label={label}
        onCheckedChange={(next) => onCheckedChange(next)}
        className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors cursor-pointer outline-none focus-visible:ring-1 focus-visible:ring-sky-400/70 disabled:opacity-40 disabled:cursor-not-allowed ${
          checked ? 'bg-sky-500/80' : 'bg-white/[0.12]'
        }`}
      >
        <UiSwitchThumb
          className={`pointer-events-none block h-3.5 w-3.5 rounded-full bg-white shadow transition-transform ${
            checked ? 'translate-x-4.5' : 'translate-x-1'
          }`}
        />
      </UiSwitch>
    </div>
  );
}
