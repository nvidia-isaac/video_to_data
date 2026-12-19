import React, { useEffect } from 'react';
import {
  Command as UiCommand,
  CommandEmpty as UiCommandEmpty,
  CommandGroup as UiCommandGroup,
  CommandGroupLabel as UiCommandGroupLabel,
  CommandInput as UiCommandInput,
  CommandItem as UiCommandItem,
  CommandItemText as UiCommandItemText,
  CommandList as UiCommandList,
} from '@ui-sdk/react/command';
import { Search } from 'lucide-react';
import { StudioDialog } from './Dialog';

export interface StudioCommandAction {
  id: string;
  group: string;
  label: string;
  shortcut?: string;
  onSelect: () => void;
}

interface StudioCommandMenuProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  actions: StudioCommandAction[];
}

export function StudioCommandMenu({ open, onOpenChange, actions }: StudioCommandMenuProps) {
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        onOpenChange(!open);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onOpenChange]);

  const groups = Array.from(new Set(actions.map((a) => a.group)));

  return (
    <StudioDialog
      open={open}
      onOpenChange={onOpenChange}
      title="Studio Command Palette"
      description="Jump to modes, camera presets, layers, and renderer controls"
      maxWidthClass="max-w-md"
    >
      <UiCommand
        onAction={(value) => {
          const found = actions.find((a) => a.id === value);
          if (found) {
            found.onSelect();
            onOpenChange(false);
          }
        }}
        className="flex flex-col gap-2"
      >
        <div className="flex items-center gap-2 rounded-lg bg-white/[0.05] border border-white/[0.09] px-3 py-2">
          <Search className="w-3.5 h-3.5 text-slate-400 shrink-0" />
          <UiCommandInput
            placeholder="Type a command (e.g. EgoCam, Spark, Contacts)..."
            className="w-full bg-transparent text-xs text-slate-100 placeholder:text-slate-500 outline-none"
          />
        </div>
        <UiCommandList className="max-h-72 overflow-y-auto studio-scrollbar flex flex-col gap-2 py-1">
          <UiCommandEmpty className="py-6 text-center text-xs text-slate-500">
            No matching studio commands.
          </UiCommandEmpty>
          {groups.map((group) => (
            <UiCommandGroup key={group} className="flex flex-col gap-0.5">
              <UiCommandGroupLabel className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                {group}
              </UiCommandGroupLabel>
              {actions
                .filter((a) => a.group === group)
                .map((action) => (
                  <UiCommandItem
                    key={action.id}
                    value={action.id}
                    onClick={() => {
                      action.onSelect();
                      onOpenChange(false);
                    }}
                    className="flex items-center justify-between rounded-lg px-2.5 py-2 text-xs text-slate-200 hover:bg-white/[0.08] data-[highlighted]:bg-sky-500/20 data-[highlighted]:text-sky-100 cursor-pointer outline-none"
                  >
                    <UiCommandItemText>{action.label}</UiCommandItemText>
                    {action.shortcut && (
                      <kbd className="rounded bg-white/[0.07] px-1.5 py-0.5 text-[10px] font-mono text-slate-400">
                        {action.shortcut}
                      </kbd>
                    )}
                  </UiCommandItem>
                ))}
            </UiCommandGroup>
          ))}
        </UiCommandList>
      </UiCommand>
    </StudioDialog>
  );
}
